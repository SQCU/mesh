# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Composable SM120 Tensor-Core (``mma.sync`` + ``cp.async``) Single-Kernel NVRTC JIT Compiler.

Lowers ``TileMonoidProgram`` IR nodes directly into minimal, specialized Blackwell
SM120 Tensor-Core CUDA kernels compiled on-demand via ``libnvrtc.so`` -> PTX ->
``cuModuleLoadDataEx`` (with automatic ``nvcc --ptx -arch=sm_120`` fallback and
SHA-256 content-hashed caching), eliminating AOT C++ template Cartesian products:

  1. **Tensor-Core BF16 GEMM (``lower_tc_gemm_to_sm120_cuda``)**:
     - Multi-stage double-buffered ``cp.async.cg.shared.global`` (16B aligned) with
       bank-conflict-free XOR swizzle for ``A[B, M, K]`` and ``B[B, N, K]`` (NT layout),
     - ``ldmatrix.sync.aligned.m8n8.x4.shared.b16`` +
       ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` Tensor-Core loop,
     - Composable fused epilogues (``bias``, ``scale``, ``softcap``, ``silu``,
       ``gelu``, ``relu``, ``residual_add``) emitted directly from IR ops with zero
       dead runtime branches.

  2. **Tensor-Core BF16 FlashAttention (``lower_tc_fa_to_sm120_cuda``)**:
     - ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` for BOTH
       ``S = Q @ K^T`` and ``O += P @ V`` (zero SMEM round-trip for ``P``),
     - Double-buffered ``cp.async`` K/V streaming with 128B XOR-swizzled SMEM +
       ``ldmatrix.x4`` / ``ldmatrix.x4.trans``,
     - Exact base-2 online-softmax ``(m, l, o)`` rescaling + ``LSE`` output,
     - Specialized causal / sliding-window / softcap guards emitted directly from
       ``MapCoordNode`` + ``AffineGuard`` with zero dead template branches.

Pure Python stdlib + ``tile_monoid_ir`` / ``contract_ir`` (ZERO ``numpy`` imports).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .basis_gauge_types import type_check_program
from .vreg_verifier import KernelLaunchContract
from .codec_algebra import ATOM_FP4_E2M1, CodecExpr
from .codec_micro_ir import (
    BufferSpec,
    CodecMicroProgram,
    emit_codec_cuda,
    lower_codec_expr,
)
from .contract_ir import TensorAtom
from .tile_monoid_ir import (
    AffineGuard,
    ContractNode,
    LayoutMorphism,
    MapCoordNode,
    MonoidFoldNode,
    SM120TileBackend,
    TileMonoidProgram,
    derive_row_reduce_xor_masks_from_morphism,
)

# Public AST alias matching the compositional TileMonoidIR vocabulary.
ReduceNode = MonoidFoldNode

_SM120_BACKEND = SM120TileBackend()
_SM120_WARP_SIZE = _SM120_BACKEND.node.primary_cu.warp_size
_SM120_QUAD_XOR_MASKS: tuple[int, ...] = _SM120_BACKEND.derive_row_reduce_xor_masks(
    _SM120_BACKEND.node.primary_cu.mma_units[0]
)
_SM120_FULL_WARP_XOR_MASKS_ASC: tuple[int, ...] = (
    derive_row_reduce_xor_masks_from_morphism(
        _SM120_WARP_SIZE,
        lambda lane: ((0, lane),),
    )
)
_SM120_FULL_WARP_XOR_MASKS_DESC: tuple[int, ...] = tuple(
    reversed(_SM120_FULL_WARP_XOR_MASKS_ASC)
)


def _make_smem_layout_morphism(
    rows: int,
    cols: int,
    elem_bytes: int,
    *,
    swizzle_base: int = 4,
) -> LayoutMorphism:
    """Construct an SM120 bank-conflict-free ``LayoutMorphism`` for a 2D SMEM tile."""
    row_bytes = cols * elem_bytes
    if row_bytes < 16 or (row_bytes & (row_bytes - 1)) != 0:
        return LayoutMorphism(
            shape=(rows, cols),
            strides=(cols, 1),
            elem_bytes=elem_bytes,
            swizzle_bits=0,
            swizzle_base=swizzle_base,
            swizzle_shift=7,
        )
    row_log2 = int(round(math.log2(row_bytes)))
    if row_bytes >= 128:
        swizzle_bits = 3
        swizzle_shift = row_log2
    elif row_bytes == 64:
        swizzle_bits = 2
        swizzle_shift = 7
    else:
        swizzle_bits = max(0, row_log2 - swizzle_base)
        swizzle_shift = row_log2
    return LayoutMorphism(
        shape=(rows, cols),
        strides=(cols, 1),
        elem_bytes=elem_bytes,
        swizzle_bits=swizzle_bits,
        swizzle_base=swizzle_base,
        swizzle_shift=swizzle_shift,
    )


def _emit_smem_swizzle_fn(fn_name: str, layout: LayoutMorphism) -> tuple[str, str]:
    """Emit a 16B-vector SMEM XOR swizzle helper directly from ``LayoutMorphism``."""
    if layout.swizzle_bits <= 0:
        return (
            f"__device__ __forceinline__ int {fn_name}(int r, int c16) {{ (void)r; return c16; }}",
            "swz_none",
        )
    row_bytes = int(layout.strides[0]) * int(layout.elem_bytes)
    mask = (1 << int(layout.swizzle_bits)) - 1
    base = int(layout.swizzle_base)
    shift = int(layout.swizzle_shift)
    is_pow2 = row_bytes >= 16 and (row_bytes & (row_bytes - 1)) == 0
    row_log2 = int(round(math.log2(row_bytes))) if is_pow2 else -1
    if is_pow2 and base == 4 and shift >= row_log2:
        r_shift = shift - row_log2
        row_term = f"(r & {mask})" if r_shift == 0 else f"((r >> {r_shift}) & {mask})"
        fn_str = (
            f"__device__ __forceinline__ int {fn_name}(int r, int c16) "
            f"{{ return c16 ^ {row_term}; }}"
        )
    else:
        fn_str = (
            f"__device__ __forceinline__ int {fn_name}(int r, int c16) {{\n"
            f"    const int byte_off = r * {row_bytes} + (c16 << {base});\n"
            f"    const int swz_off = byte_off ^ (((byte_off >> {shift}) & {mask}) << {base});\n"
            f"    return (swz_off - r * {row_bytes}) >> {base};\n"
            f"}}"
        )
    tag = f"swz{16 << int(layout.swizzle_bits)}_xor"
    return fn_str, tag


def _emit_xor_reduce_stmts(
    var: str,
    op: str,
    masks: Sequence[int],
    *,
    indent: str = "        ",
) -> list[str]:
    """Emit warp butterfly reduction lines driven by ``derive_row_reduce_xor_masks_from_morphism``."""
    lines: list[str] = []
    for mask in masks:
        im = int(mask)
        if op == "sum":
            lines.append(f"{indent}{var} += __shfl_xor_sync(0xFFFFFFFFU, {var}, {im});")
        elif op == "max":
            lines.append(
                f"{indent}{var} = fmaxf({var}, __shfl_xor_sync(0xFFFFFFFFU, {var}, {im}));"
            )
        elif op == "min":
            lines.append(
                f"{indent}{var} = fminf({var}, __shfl_xor_sync(0xFFFFFFFFU, {var}, {im}));"
            )
        else:
            raise ValueError(f"Unsupported XOR reduce op: {op!r}")
    return lines

_CUDA_SUCCESS = 0
_NVRTC_SUCCESS = 0
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_SUPPORTED_TC_EPILOGUES = frozenset(
    {"bias", "scale", "softcap", "silu", "gelu", "relu", "residual_add"}
)


def _fmt_f32(val: float) -> str:
    """Format a finite Python float as a valid CUDA float32 literal."""
    v = float(val)
    if math.isnan(v):
        return "__uint_as_float(0x7FC00000U)"
    if math.isinf(v):
        return (
            "__uint_as_float(0x7F800000U)"
            if v > 0.0
            else "__uint_as_float(0xFF800000U)"
        )
    s = f"{v:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "k_" + cleaned
    return cleaned


@dataclass(frozen=True)
class TcEpilogueOp:
    """Composable register-level epilogue op fused directly into Tensor-Core stores."""

    kind: str
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _SUPPORTED_TC_EPILOGUES:
            raise ValueError(
                f"Unsupported TC epilogue op kind={self.kind!r}; "
                f"expected one of {sorted(_SUPPORTED_TC_EPILOGUES)}"
            )

    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)


def normalize_tc_epilogue_ops(epilogue_ops: Sequence[Any]) -> tuple[TcEpilogueOp, ...]:
    """Normalize heterogeneous epilogue specs into canonical ``TcEpilogueOp`` tuples."""
    out: list[TcEpilogueOp] = []
    for item in epilogue_ops:
        if isinstance(item, TcEpilogueOp):
            out.append(item)
        elif hasattr(item, "kind") and hasattr(item, "params"):
            kind = str(item.kind).strip().lower()
            if kind in ("", "none", "id", "identity"):
                continue
            out.append(TcEpilogueOp(kind=kind, params=tuple(item.params)))
        elif isinstance(item, str):
            kind = item.strip().lower()
            if kind in ("", "none", "id", "identity"):
                continue
            out.append(TcEpilogueOp(kind=kind))
        elif isinstance(item, dict):
            kind = str(item["kind"]).strip().lower()
            params = tuple(sorted((k, v) for k, v in item.items() if k != "kind"))
            out.append(TcEpilogueOp(kind=kind, params=params))
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            kind = str(item[0]).strip().lower()
            if len(item) == 1:
                out.append(TcEpilogueOp(kind=kind))
            elif len(item) == 2 and isinstance(item[1], dict):
                params = tuple(sorted(item[1].items()))
                out.append(TcEpilogueOp(kind=kind, params=params))
            elif len(item) == 2:
                key = {
                    "softcap": "cap",
                    "scale": "alpha",
                    "residual_add": "beta",
                }.get(kind, "value")
                out.append(TcEpilogueOp(kind=kind, params=((key, item[1]),)))
            else:
                raise ValueError(f"Cannot parse TC epilogue tuple: {item!r}")
        else:
            raise TypeError(f"Unsupported TC epilogue op spec: {item!r}")
    return tuple(out)


@dataclass(frozen=True)
class Sm120TcKernelSource:
    """Generated specialized SM120 Tensor-Core CUDA source and launch ABI metadata."""

    kernel_name: str
    cuda_source: str
    source_sha256: str
    kernel_kind: str  # "tc_gemm" | "tc_fa"
    tile_config: tuple[tuple[str, Any], ...]
    epilogue_ops: tuple[TcEpilogueOp, ...]
    param_names: tuple[str, ...]
    param_ctypes: tuple[str, ...]
    default_block: tuple[int, int, int]
    smem_bytes: int
    features: tuple[str, ...]
    launch_contract: KernelLaunchContract | None = None

    def __post_init__(self) -> None:
        if self.launch_contract is None:
            object.__setattr__(
                self,
                "launch_contract",
                KernelLaunchContract(
                    kernel_name=self.kernel_name,
                    required_block_dim=self.default_block,
                    min_smem_bytes=max(0, int(self.smem_bytes)),
                    min_ptr_align_bytes=16,
                ),
            )


# ---------------------------------------------------------------------------
# Header-Free NVRTC SM120 Tensor-Core PTX Prelude
# ---------------------------------------------------------------------------

_TC_NVRTC_PRELUDE = """\
#if defined(__CUDACC_RTC__)
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned long long uintptr_t;
#else
#include <stdint.h>
#endif

struct __align__(16) u128_t {
    uint32_t x, y, z, w;
};

__device__ __forceinline__ uint32_t cvta_shared_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16B_u32(uint32_t smem_addr, const void* gmem_src) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\\n"
        :: "r"(smem_addr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_16B_zfill_u32(
    uint32_t smem_addr, const void* gmem_src, int valid_bytes) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\\n"
        :: "r"(smem_addr), "l"(gmem_src), "r"(valid_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* gmem_src) {
    cp_async_16B_u32(cvta_shared_u32(smem_dst), gmem_src);
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    ldmatrix_x4_u32(r0, r1, r2, r3, cvta_shared_u32(p));
}

__device__ __forceinline__ void ldmatrix_x4_trans_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_m16n8k16_zero(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    float z = 0.0f;
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_fp8_e4m3_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_e4m3_m16n8k32_zero(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    float z = 0.0f;
    asm(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16U);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\\n" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    return static_cast<uint16_t>(pack_bf16x2(x, 0.0f) & 0xFFFFU);
}
"""

_TC_NVRTC_FP16_HELPERS = """\
#if defined(__CUDACC_RTC__)
struct __half { uint16_t __x; };
__device__ __forceinline__ __half __ushort_as_half(uint16_t bits) {
    __half h;
    h.__x = bits;
    return h;
}
__device__ __forceinline__ uint16_t __half_as_ushort(__half h) {
    return h.__x;
}
__device__ __forceinline__ float __half2float(__half h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h.__x));
    return f;
}
#else
#include <cuda_fp16.h>
#endif
"""


def _tc_codec_spec_type(spec: BufferSpec) -> tuple[str, int]:
    """Map ``BufferSpec.dtype`` to ``(cuda_c_type, elem_bytes)``."""
    dt_map = {
        "u8": ("uint8_t", 1),
        "u16": ("uint16_t", 2),
        "bf16": ("uint16_t", 2),
        "u32": ("uint32_t", 4),
        "u32_scalar": ("uint32_t", 4),
        "f16": ("__half", 2),
        "f32": ("float", 4),
    }
    if spec.dtype not in dt_map:
        raise ValueError(
            f"Unsupported CodecMicroIR BufferSpec dtype for SM120 TC CUDA: {spec.dtype!r}"
        )
    return dt_map[spec.dtype]


def _tc_codec_params_and_call_args(
    micro: CodecMicroProgram,
    arg_prefix: str,
    blk_idx_expr: str,
    k_blk_expr: str,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Derive SM120 TC kernel params and block-offset call args from ``CodecMicroProgram.inputs``."""
    params: list[tuple[str, str, str]] = []
    call_args: list[str] = []
    for spec in micro.inputs:
        pname = f"{arg_prefix}{spec.name}"
        cty, eb = _tc_codec_spec_type(spec)
        if spec.is_scalar:
            params.append((f"uint32_t {pname}", pname, "u32"))
            call_args.append(pname)
            continue
        params.append((f"const {cty}* __restrict__ {pname}", pname, "ptr"))
        elems_per_blk = max(1, spec.block_bytes // eb)
        if spec.role in ("global_scale", "lut"):
            call_args.append(pname)
        else:
            idx_expr = k_blk_expr if spec.role == "diag" else blk_idx_expr
            if elems_per_blk == 1:
                call_args.append(f"{pname} + ({idx_expr})")
            else:
                call_args.append(f"{pname} + ({idx_expr}) * {elems_per_blk}LL")
    return params, call_args


def _collect_prog_epilogues(
    prog: TileMonoidProgram | None,
    epilogue_ops: Sequence[Any],
) -> tuple[TcEpilogueOp, ...]:
    merged: list[TcEpilogueOp] = []
    explicit = normalize_tc_epilogue_ops(epilogue_ops)
    explicit_kinds = {op.kind for op in explicit}

    if prog is not None and prog.epilogue.expr_kind == "linear_epilogue":
        ep_params = dict(prog.epilogue.params)
        alpha = float(ep_params.get("alpha", 1.0))
        if alpha != 1.0 and "scale" not in explicit_kinds:
            merged.append(TcEpilogueOp("scale", (("alpha", alpha),)))
        beta = float(ep_params.get("beta", 0.0))
        if beta != 0.0 and "residual_add" not in explicit_kinds:
            merged.append(TcEpilogueOp("residual_add", (("beta", beta),)))
        cap = float(ep_params.get("softcap", 0.0))
        if cap > 0.0 and "softcap" not in explicit_kinds:
            merged.append(TcEpilogueOp("softcap", (("cap", cap),)))
        act = str(ep_params.get("act", "")).strip().lower()
        if act in ("silu", "gelu", "relu") and act not in explicit_kinds:
            merged.append(TcEpilogueOp(act))

    merged.extend(explicit)
    return tuple(merged)


def _emit_epilogue_fn(
    ep_ops: tuple[TcEpilogueOp, ...],
    *,
    res_is_bf16: bool,
) -> tuple[list[str], list[tuple[str, str, str]], list[str], str]:
    """Build specialized inline device epilogue snippet with ZERO dead branches.

    Returns ``(fn_lines, extra_params, features, call_args_suffix)``.
    """
    extra_params: list[tuple[str, str, str]] = []
    features: list[str] = []
    seen_params: set[str] = set()
    body: list[str] = []
    fn_sig_extras: list[str] = []
    call_extras: list[str] = []

    for op in ep_ops:
        pd = op.param_dict()
        if op.kind == "scale":
            alpha = float(pd.get("alpha", pd.get("value", 1.0)))
            if alpha != 1.0:
                body.append(f"    v *= {_fmt_f32(alpha)};")
                features.append(f"ep:scale({alpha:g})")
        elif op.kind == "bias":
            if "bias" not in seen_params:
                extra_params.append(("const float* __restrict__ bias", "bias", "ptr"))
                fn_sig_extras.append("const float* __restrict__ bias")
                call_extras.append("bias")
                seen_params.add("bias")
            body.append("    v += bias[col];")
            features.append("ep:bias")
        elif op.kind == "softcap":
            cap = float(pd.get("cap", pd.get("softcap", pd.get("value", 0.0))))
            if cap > 0.0:
                inv_cap = 1.0 / cap
                body.append(
                    f"    v = {_fmt_f32(cap)} * tanhf(v * {_fmt_f32(inv_cap)});"
                )
                features.append(f"ep:softcap({cap:g})")
        elif op.kind == "silu":
            body.append("    v = v / (1.0f + expf(-v));")
            features.append("ep:silu")
        elif op.kind == "gelu":
            body.append(
                "    v = 0.5f * v * (1.0f + tanhf(0.7978845608f * "
                "(v + 0.044715f * v * v * v)));"
            )
            features.append("ep:gelu")
        elif op.kind == "relu":
            body.append("    v = fmaxf(v, 0.0f);")
            features.append("ep:relu")
        elif op.kind == "residual_add":
            beta = float(pd.get("beta", pd.get("value", 1.0)))
            if "residual" not in seen_params:
                r_ty = "uint16_t" if res_is_bf16 else "float"
                extra_params.append(
                    (f"const {r_ty}* __restrict__ residual", "residual", "ptr")
                )
                fn_sig_extras.append(f"const {r_ty}* __restrict__ residual")
                call_extras.append("residual")
                seen_params.add("residual")
            r_expr = (
                "bf16_to_f32(residual[out_idx])" if res_is_bf16 else "residual[out_idx]"
            )
            if beta == 1.0:
                body.append(f"    v += {r_expr};")
            else:
                body.append(f"    v = fmaf({_fmt_f32(beta)}, {r_expr}, v);")
            features.append(f"ep:residual_add({beta:g})")

    if not body:
        return [], extra_params, features, ""

    extra_sig = (", " + ", ".join(fn_sig_extras)) if fn_sig_extras else ""
    call_suffix = (", " + ", ".join(call_extras)) if call_extras else ""
    fn_lines = [
        f"__device__ __forceinline__ float apply_tc_epilogue("
        f"float v, int32_t col, int64_t out_idx{extra_sig}) {{",
        "    (void)col; (void)out_idx;",
        *body,
        "    return v;",
        "}",
    ]
    return fn_lines, extra_params, features, call_suffix


def _extract_guard_bounds(guard: AffineGuard) -> tuple[bool, int, int]:
    """Extract ``(has_causal, causal_diag, window_size)`` from an ``AffineGuard``."""
    has_causal = False
    causal_diag = 1
    window_size = 0

    def _walk(g: AffineGuard) -> None:
        nonlocal has_causal, causal_diag, window_size
        if g.kind == "causal":
            has_causal = True
            causal_diag = int(g.diag)
        elif g.kind == "window":
            window_size = int(g.window_size)
        elif g.kind == "and":
            for child in g.children:
                _walk(child)

    _walk(guard)
    return has_causal, causal_diag, window_size


# ---------------------------------------------------------------------------
# 1. Composable SM120 Tensor-Core BF16 GEMM Lowering (mma.sync + cp.async)
# ---------------------------------------------------------------------------


def lower_tc_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    bm: int = 64,
    bn: int = 64,
    bk: int | None = None,
    stages: int = 2,
    epilogue_ops: Sequence[Any] = (),
    out_bf16: bool | None = None,
    weight_codec: CodecExpr | None = None,
    skip_fwht: bool = False,
    kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    """Lower a ``TileMonoidProgram`` ``ContractNode`` into a specialized SM120 TC BF16 GEMM.

    Computes ``O[b, m, n] = Epilogue(sum_k A[b, m, k] * B[b, n, k])`` (NT layout:
    ``A`` is ``[batch, M, K]`` BF16, ``B`` is ``[batch, N, K]`` BF16 or a
    ``CodecExpr``-compressed weight decoded on-the-fly via ``CodecMicroIR`` into
    XOR-swizzled SMEM, ``O`` is ``[batch, M, N]`` BF16 or FP32) using:
      - Multi-stage ``cp.async.cg.shared.global`` (16B aligned) with XOR-swizzled SMEM,
      - Optional spliced ``codec_micro_ir.emit_codec_cuda()`` warp-cooperative decode
        into BF16 SMEM (NVFP4 / MXFP8 / Had8 / BlockSplitSum(INT8+INT4) / any CodecExpr),
      - ``ldmatrix.sync.aligned.m8n8.x4.shared.b16``,
      - ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``,
      - Inline register-fused epilogues with zero dead branches.
    """
    eff_bk = (64 if weight_codec is not None else 32) if bk is None else int(bk)
    if bm not in (64, 128) or bn not in (64, 128):
        raise ValueError(f"bm and bn must be in {{64, 128}}, got bm={bm}, bn={bn}")
    if eff_bk not in (32, 64):
        raise ValueError(f"bk must be in {{32, 64}}, got bk={eff_bk}")
    if weight_codec is not None and eff_bk != 64:
        raise ValueError(
            f"Codec-staged TC GEMM requires bk=64 (matching 64-elem CodecMicroIR blocks), got bk={eff_bk}"
        )
    if stages < 2 or stages > 4:
        raise ValueError(f"stages must be in [2, 4], got stages={stages}")

    weight_micro: CodecMicroProgram | None = (
        lower_codec_expr(weight_codec, direction="decode", skip_fwht=skip_fwht)
        if weight_codec is not None
        else None
    )

    if prog is not None:
        type_check_program(prog, skip_fwht=skip_fwht, weight_codec=weight_codec)
        c_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
        if c_node is None:
            raise ValueError(
                f"TileMonoidProgram {prog.name!r} has no ContractNode in fold.body"
            )
        if out_bf16 is None:
            o_atom = (
                prog.epilogue.out_type.primary_atom
                if prog.epilogue.out_type is not None
                else TensorAtom.BF16
            )
            out_bf16 = o_atom == TensorAtom.BF16
    elif out_bf16 is None:
        out_bf16 = True

    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=out_bf16
    )

    if bm >= 128 and bn >= 128:
        warps_m, warps_n = 4, 2
    elif bm >= 128:
        warps_m, warps_n = 4, 1
    else:
        warps_m, warps_n = 2, 2
    total_warps = warps_m * warps_n
    threads = total_warps * 32
    warp_m16 = (bm // warps_m) // 16
    warp_n16 = (bn // warps_n) // 16
    bk_v4 = eff_bk // 8
    k_steps = eff_bk // 16
    stage_a_v4 = bm * bk_v4
    stage_b_v4 = bn * bk_v4
    smem_bytes = stages * (stage_a_v4 + stage_b_v4) * 16

    smem_layout = _make_smem_layout_morphism(bm, eff_bk, elem_bytes=2)
    swz_fn_decl, swz_tag = _emit_smem_swizzle_fn("tc_gemm_swz", smem_layout)

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    codec_sig = (
        f"_wc{int(round(weight_micro.effective_bpe * 100))}"
        if weight_micro is not None
        else ""
    )
    base_name = prog.name if prog is not None else "gemm"
    kname = _sanitize_ident(
        kernel_name
        or f"sm120_tc_gemm_{base_name}_{bm}x{bn}x{eff_bk}_s{stages}{codec_sig}_{ep_sig}"
    )

    o_ty = "uint16_t" if out_bf16 else "float"
    codec_fn_src: list[str] = []
    codec_call_str = ""
    if weight_micro is not None:
        codec_params, codec_call_args = _tc_codec_params_and_call_args(
            weight_micro, "W_", "blk_idx", "static_cast<int64_t>(kb)"
        )
        codec_fn_name = f"{kname}_decode_w"
        codec_fn_src = [_TC_NVRTC_FP16_HELPERS, emit_codec_cuda(weight_micro, codec_fn_name)]
        codec_call_str = ", ".join([*codec_call_args, "static_cast<uint32_t>(lane)", "wa", "wb"])
        params: list[tuple[str, str, str]] = [
            ("const uint16_t* __restrict__ A", "A", "ptr"),
            *codec_params,
            (f"{o_ty}* __restrict__ O", "O", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t N", "N", "i32"),
            ("int32_t K", "K", "i32"),
        ]
    else:
        codec_fn_name = ""
        params = [
            ("const uint16_t* __restrict__ A", "A", "ptr"),
            ("const uint16_t* __restrict__ B", "B", "ptr"),
            (f"{o_ty}* __restrict__ O", "O", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t N", "N", "i32"),
            ("int32_t K", "K", "i32"),
        ]
    params.extend(ep_params)
    sig_params = ",\n    ".join(p[0] for p in params)

    has_ep = bool(ep_fn_lines)

    def _ep_wrap(val_expr: str, col_expr: str, idx_expr: str) -> str:
        if not has_ep:
            return val_expr
        return f"apply_tc_epilogue({val_expr}, {col_expr}, {idx_expr}{ep_call_suffix})"

    if out_bf16:
        store_pair_lines = [
            "    auto store_pair = [&](int32_t r, int32_t c0, float v0, float v1) {",
            "        if (r >= M || c0 >= N) return;",
            "        const int64_t idx0 = o_batch + static_cast<int64_t>(r) * N + c0;",
            f"        const float e0 = {_ep_wrap('v0', 'c0', 'idx0')};",
            "        if (c0 + 1 < N) {",
            f"            const float e1 = {_ep_wrap('v1', 'c0 + 1', 'idx0 + 1')};",
            "            if (vec_o) {",
            "                *reinterpret_cast<uint32_t*>(O + idx0) = pack_bf16x2(e0, e1);",
            "            } else {",
            "                O[idx0] = f32_to_bf16_rn(e0);",
            "                O[idx0 + 1] = f32_to_bf16_rn(e1);",
            "            }",
            "        } else {",
            "            O[idx0] = f32_to_bf16_rn(e0);",
            "        }",
            "    };",
        ]
    else:
        store_pair_lines = [
            "    auto store_pair = [&](int32_t r, int32_t c0, float v0, float v1) {",
            "        if (r >= M || c0 >= N) return;",
            "        const int64_t idx0 = o_batch + static_cast<int64_t>(r) * N + c0;",
            f"        O[idx0] = {_ep_wrap('v0', 'c0', 'idx0')};",
            "        if (c0 + 1 < N) {",
            f"            O[idx0 + 1] = {_ep_wrap('v1', 'c0 + 1', 'idx0 + 1')};",
            "        }",
            "    };",
        ]

    # Wait-group logic for general stages >= 2 (compile-time constant N)
    if stages == 2:
        loop_wait_lines = [
            "        cp_async_wait<0>();",
            "        __syncthreads();",
        ]
    else:
        wait_rem = stages - 2
        loop_wait_lines = [
            f"        if (kt_blk + {stages - 1} < num_k_tiles) {{",
            f"            cp_async_wait<{wait_rem}>();",
            "        } else {",
            "            cp_async_wait<0>();",
            "        }",
            "        __syncthreads();",
        ]

    if weight_micro is not None:
        b_setup_lines = [
            "    const int32_t n_blocks = K >> 6;",
            "    auto decode_b_tile = [&](u128_t* __restrict__ sB_dst, int32_t kb) {",
            f"        #pragma unroll",
            f"        for (int r = warp; r < BN; r += {total_warps}) {{",
            "            const int32_t rg = n0 + r;",
            "            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sB_dst[r * BK_V4 + tc_gemm_swz(r, lane >> 2)]);",
            "            if (rg < N && kb < n_blocks) {",
            "                const int64_t blk_idx = (static_cast<int64_t>(b) * N + rg) * n_blocks + kb;",
            "                float wa = 0.0f;",
            "                float wb = 0.0f;",
            f"                {codec_fn_name}({codec_call_str});",
            "                dst_u32[lane & 3] = pack_bf16x2(wa, wb);",
            "            } else {",
            "                dst_u32[lane & 3] = 0U;",
            "            }",
            "        }",
            "    };",
        ]
        prologue_lines = [
            "    // Prologue: async prefetch A stages + warp-cooperative CodecMicroIR decode for B stages",
            "    #pragma unroll",
            "    for (int st = 0; st < STAGES - 1; ++st) {",
            "        if (st < num_k_tiles) {",
            f"            tc_load_tile_bf16_{bm}_{eff_bk}(sA_all + st * STAGE_A_V4, A_b, M, K, m0, st * BK, tid, BM);",
            "            cp_async_commit();",
            "            decode_b_tile(sB_all + st * STAGE_B_V4, st);",
            "        }",
            "    }",
        ]
        next_prefetch_a_lines = [
            "        const int32_t next_kt = kt_blk + (STAGES - 1);",
            "        if (next_kt < num_k_tiles) {",
            "            const int nxt_st = next_kt % STAGES;",
            f"            tc_load_tile_bf16_{bm}_{eff_bk}(sA_all + nxt_st * STAGE_A_V4, A_b, M, K, m0, next_kt * BK, tid, BM);",
            "            cp_async_commit();",
            "        }",
        ]
        next_decode_b_lines = [
            "        if (next_kt < num_k_tiles) {",
            "            const int nxt_st = next_kt % STAGES;",
            "            decode_b_tile(sB_all + nxt_st * STAGE_B_V4, next_kt);",
            "        }",
        ]
    else:
        b_setup_lines = [
            "    const uint16_t* B_b = B + static_cast<int64_t>(b) * N * K;",
        ]
        prologue_lines = [
            "    // Prologue: prefetch first min(STAGES - 1, num_k_tiles) K-tiles asynchronously",
            "    #pragma unroll",
            "    for (int st = 0; st < STAGES - 1; ++st) {",
            "        if (st < num_k_tiles) {",
            f"            tc_load_tile_bf16_{bm}_{eff_bk}(sA_all + st * STAGE_A_V4, A_b, M, K, m0, st * BK, tid, BM);",
            f"            tc_load_tile_bf16_{bm}_{eff_bk}(sB_all + st * STAGE_B_V4, B_b, N, K, n0, st * BK, tid, BN);",
            "            cp_async_commit();",
            "        }",
            "    }",
        ]
        next_prefetch_a_lines = [
            "        const int32_t next_kt = kt_blk + (STAGES - 1);",
            "        if (next_kt < num_k_tiles) {",
            "            const int nxt_st = next_kt % STAGES;",
            f"            tc_load_tile_bf16_{bm}_{eff_bk}(sA_all + nxt_st * STAGE_A_V4, A_b, M, K, m0, next_kt * BK, tid, BM);",
            f"            tc_load_tile_bf16_{bm}_{eff_bk}(sB_all + nxt_st * STAGE_B_V4, B_b, N, K, n0, next_kt * BK, tid, BN);",
            "            cp_async_commit();",
            "        }",
        ]
        next_decode_b_lines = []

    body_lines = [
        _TC_NVRTC_PRELUDE,
        *codec_fn_src,
        swz_fn_decl,
        *ep_fn_lines,
        f"__device__ __forceinline__ void tc_load_tile_bf16_{bm}_{eff_bk}(",
        "    u128_t* __restrict__ smem, const uint16_t* __restrict__ src,",
        "    int32_t max_rows, int32_t K, int32_t r0, int32_t k0, int tid, int rows) {",
        f"    constexpr int BK_V4 = {bk_v4};",
        f"    constexpr int THREADS = {threads};",
        "    const bool fast = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);",
        "    const int total_v4 = rows * BK_V4;",
        "    #pragma unroll",
        "    for (int idx = tid; idx < total_v4; idx += THREADS) {",
        "        const int r = idx / BK_V4;",
        "        const int c16 = idx - r * BK_V4;",
        "        const int32_t rg = r0 + r;",
        "        const int32_t kg = k0 + c16 * 8;",
        "        u128_t* dst = &smem[r * BK_V4 + tc_gemm_swz(r, c16)];",
        "        if (fast && rg < max_rows && kg + 7 < K) {",
        "            cp_async_16B(dst, src + static_cast<int64_t>(rg) * K + kg);",
        "        } else if (rg >= max_rows || kg >= K) {",
        "            cp_async_16B_zfill_u32(cvta_shared_u32(dst), src, 0);",
        "        } else {",
        "            uint16_t tmp[8];",
        "            #pragma unroll",
        "            for (int u = 0; u < 8; ++u) {",
        "                tmp[u] = (kg + u < K) ? src[static_cast<int64_t>(rg) * K + kg + u] : 0U;",
        "            }",
        "            *dst = *reinterpret_cast<const u128_t*>(tmp);",
        "        }",
        "    }",
        "}",
        f'extern "C" __global__ void __launch_bounds__({threads})',
        f"{kname}(",
        f"    {sig_params}) {{",
        f"    constexpr int BM = {bm};",
        f"    constexpr int BN = {bn};",
        f"    constexpr int BK = {eff_bk};",
        f"    constexpr int STAGES = {stages};",
        f"    constexpr int BK_V4 = {bk_v4};",
        f"    constexpr int K_STEPS = {k_steps};",
        f"    constexpr int WARPS_N = {warps_n};",
        f"    constexpr int WARP_M16 = {warp_m16};",
        f"    constexpr int WARP_N16 = {warp_n16};",
        f"    constexpr int STAGE_A_V4 = {stage_a_v4};",
        f"    constexpr int STAGE_B_V4 = {stage_b_v4};",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sA_all = smem_raw;",
        "    u128_t* sB_all = smem_raw + STAGES * STAGE_A_V4;",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch) return;",
        "    const int32_t gm = static_cast<int32_t>(gridDim.y);",
        "    const int32_t gn = static_cast<int32_t>(gridDim.x);",
        "    const int32_t linear = static_cast<int32_t>(blockIdx.y) * gn + static_cast<int32_t>(blockIdx.x);",
        "    const int32_t grp_sz = 8 * gn;",
        "    const int32_t grp_id = linear / grp_sz;",
        "    const int32_t first_m = grp_id * 8;",
        "    const int32_t grp_m = (gm - first_m < 8) ? (gm - first_m) : 8;",
        "    const int32_t in_grp = linear % grp_sz;",
        "    const int32_t bm_id = first_m + (in_grp % grp_m);",
        "    const int32_t bn_id = in_grp / grp_m;",
        "    const int32_t m0 = bm_id * BM;",
        "    const int32_t n0 = bn_id * BN;",
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int warp_m = warp / WARPS_N;",
        "    const int warp_n = warp - warp_m * WARPS_N;",
        "    const int m_off = warp_m * (WARP_M16 * 16);",
        "    const int n_off = warp_n * (WARP_N16 * 16);",
        "    const uint16_t* A_b = A + static_cast<int64_t>(b) * M * K;",
        *b_setup_lines,
        "    const int64_t o_batch = static_cast<int64_t>(b) * M * N;",
        "    float acc[WARP_M16][WARP_N16 * 2][4];",
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        "            acc[mi][nj][0] = 0.0f; acc[mi][nj][1] = 0.0f;",
        "            acc[mi][nj][2] = 0.0f; acc[mi][nj][3] = 0.0f;",
        "        }",
        "    }",
        "    const int32_t num_k_tiles = (K + BK - 1) / BK;",
        "    const int a_r = lane & 15;",
        "    const int a_c = lane >> 4;",
        "    const int b_mat = lane >> 3;",
        "    const int b_r = (b_mat >> 1) * 8 + (lane & 7);",
        "    const int b_c = b_mat & 1;",
        *prologue_lines,
        "    for (int32_t kt_blk = 0; kt_blk < num_k_tiles; ++kt_blk) {",
        "        const int cur_st = kt_blk % STAGES;",
        *loop_wait_lines,
        *next_prefetch_a_lines,
        "        const u128_t* sA = sA_all + cur_st * STAGE_A_V4;",
        "        const u128_t* sB = sB_all + cur_st * STAGE_B_V4;",
        "        #pragma unroll",
        "        for (int ks = 0; ks < K_STEPS; ++ks) {",
        "            uint32_t ra[WARP_M16][4];",
        "            #pragma unroll",
        "            for (int mi = 0; mi < WARP_M16; ++mi) {",
        "                const int r = m_off + mi * 16 + a_r;",
        "                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],",
        "                            &sA[r * BK_V4 + tc_gemm_swz(r, ks * 2 + a_c)]);",
        "            }",
        "            #pragma unroll",
        "            for (int np = 0; np < WARP_N16; ++np) {",
        "                const int r = n_off + np * 16 + b_r;",
        "                uint32_t b0, b1, b2, b3;",
        "                ldmatrix_x4(b0, b1, b2, b3,",
        "                            &sB[r * BK_V4 + tc_gemm_swz(r, ks * 2 + b_c)]);",
        "                #pragma unroll",
        "                for (int mi = 0; mi < WARP_M16; ++mi) {",
        "                    mma_bf16_m16n8k16(",
        "                        acc[mi][2 * np][0], acc[mi][2 * np][1], acc[mi][2 * np][2], acc[mi][2 * np][3],",
        "                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
        "                    mma_bf16_m16n8k16(",
        "                        acc[mi][2 * np + 1][0], acc[mi][2 * np + 1][1], acc[mi][2 * np + 1][2], acc[mi][2 * np + 1][3],",
        "                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
        "                }",
        "            }",
        "        }",
        *next_decode_b_lines,
        "    }",
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const int32_t m_base = m0 + m_off;",
        "    const int32_t n_base = n0 + n_off;",
        "    const bool vec_o = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(O) & 3ULL) == 0ULL);",
        "    (void)vec_o;",
        *store_pair_lines,
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        const int32_t r0 = m_base + mi * 16 + gid;",
        "        const int32_t r1 = r0 + 8;",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        "            const int32_t c0 = n_base + nj * 8 + tid4 * 2;",
        "            store_pair(r0, c0, acc[mi][nj][0], acc[mi][nj][1]);",
        "            store_pair(r1, c0, acc[mi][nj][2], acc[mi][nj][3]);",
        "        }",
        "    }",
        "}",
    ]

    cuda_source = "\n".join(body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    feat_list = [
        "mma.sync.m16n8k16.bf16",
        "ldmatrix.m8n8.x4",
        f"cp.async.stages={stages}",
        swz_tag,
        f"tile={bm}x{bn}x{eff_bk}",
        "out:bf16" if out_bf16 else "out:f32",
    ]
    if weight_micro is not None:
        feat_list.extend(
            [
                "codec_micro_ir_staged_tc",
                f"codec_bpe:{weight_micro.effective_bpe:.3f}",
            ]
        )
    feat_list.extend(ep_feats)
    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=sha,
        kernel_kind="tc_gemm_codec" if weight_micro is not None else "tc_gemm",
        tile_config=(
            ("bm", bm),
            ("bn", bn),
            ("bk", eff_bk),
            ("stages", stages),
            ("warps_m", warps_m),
            ("warps_n", warps_n),
            ("has_weight_codec", weight_micro is not None),
        ),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(threads, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(feat_list),
    )


# ---------------------------------------------------------------------------
# 1b. Composable SM120 Native FP8 E4M3 Tensor-Core GEMM (mma.sync.m16n8k32)
# ---------------------------------------------------------------------------


def lower_tc_fp8_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
    stages: int = 2,
    epilogue_ops: Sequence[Any] = (),
    scale_mode: str = "per_tensor",
    out_bf16: bool | None = None,
    kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    """Lower a FP8 E4M3 contraction into SM120 native ``mma.sync.m16n8k32`` CUDA.

    Computes ``O[b, m, n] = Epilogue(scale * sum_k A_e4m3[b, m, k] * B_e4m3[b, n, k])``
    (NT layout: ``A`` is ``[batch, M, K]`` FP8 E4M3 ``uint8_t``, ``B`` is
    ``[batch, N, K]`` FP8 E4M3 ``uint8_t``, ``O`` is ``[batch, M, N]`` BF16 or FP32)
    using:
      - Multi-stage ``cp.async.cg.shared.global`` (16B = 16 FP8 elems) with XOR-swizzled SMEM,
      - ``ldmatrix.sync.aligned.m8n8.x4.shared.b16``,
      - ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``,
      - ``scale_mode`` in ``{"none", "per_tensor", "per_block"}``,
      - Composable zero-dead-branch epilogues (``bias``, ``scale``, ``softcap``,
        ``silu``, ``gelu``, ``relu``, ``residual_add``).
    """
    if bm not in (64, 128) or bn not in (64, 128):
        raise ValueError(f"bm and bn must be in {{64, 128}}, got bm={bm}, bn={bn}")
    if bk not in (64, 128):
        raise ValueError(f"FP8 TC GEMM bk must be in {{64, 128}}, got bk={bk}")
    if stages < 2 or stages > 4:
        raise ValueError(f"stages must be in [2, 4], got stages={stages}")
    s_mode = str(scale_mode).strip().lower()
    if s_mode not in ("none", "per_tensor", "per_block"):
        raise ValueError(
            f"scale_mode must be in {{'none', 'per_tensor', 'per_block'}}, got {scale_mode!r}"
        )

    if prog is not None:
        type_check_program(prog)
        c_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
        if c_node is None:
            raise ValueError(
                f"TileMonoidProgram {prog.name!r} has no ContractNode in fold.body"
            )
        if out_bf16 is None:
            o_atom = (
                prog.epilogue.out_type.primary_atom
                if prog.epilogue.out_type is not None
                else TensorAtom.BF16
            )
            out_bf16 = o_atom == TensorAtom.BF16
    elif out_bf16 is None:
        out_bf16 = True

    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=out_bf16
    )

    if bm >= 128 and bn >= 128:
        warps_m, warps_n = 4, 2
    elif bm >= 128:
        warps_m, warps_n = 4, 1
    else:
        warps_m, warps_n = 2, 2
    threads = warps_m * warps_n * 32
    warp_m16 = (bm // warps_m) // 16
    warp_n16 = (bn // warps_n) // 16
    bk_v4 = bk // 16  # 16 FP8 bytes per u128_t (4 for bk=64, 8 for bk=128)
    k_steps = bk // 32  # 32 FP8 elems per m16n8k32 (2 for bk=64, 4 for bk=128)
    stage_a_v4 = bm * bk_v4
    stage_b_v4 = bn * bk_v4
    smem_bytes = stages * (stage_a_v4 + stage_b_v4) * 16

    smem_layout = _make_smem_layout_morphism(bm, bk, elem_bytes=1)
    swz_fn_decl, swz_tag = _emit_smem_swizzle_fn("tc_fp8_swz", smem_layout)

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    base_name = prog.name if prog is not None else "fp8_gemm"
    kname = _sanitize_ident(
        kernel_name
        or f"sm120_tc_fp8_{base_name}_{bm}x{bn}x{bk}_s{stages}_{s_mode}_{ep_sig}"
    )

    o_ty = "uint16_t" if out_bf16 else "float"
    params: list[tuple[str, str, str]] = [
        ("const uint8_t* __restrict__ A", "A", "ptr"),
        ("const uint8_t* __restrict__ B", "B", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
    ]
    if s_mode == "per_tensor":
        params.append(("float scale_a", "scale_a", "f32"))
        params.append(("float scale_b", "scale_b", "f32"))
    elif s_mode == "per_block":
        params.append(("const float* __restrict__ scale_a", "scale_a", "ptr"))
        params.append(("const float* __restrict__ scale_b", "scale_b", "ptr"))
    params.extend(ep_params)
    sig_params = ",\n    ".join(p[0] for p in params)

    has_ep = bool(ep_fn_lines)

    def _ep_wrap(val_expr: str, col_expr: str, idx_expr: str) -> str:
        if not has_ep:
            return val_expr
        return f"apply_tc_epilogue({val_expr}, {col_expr}, {idx_expr}{ep_call_suffix})"

    scale_v0 = "v0 * scale_ab" if s_mode == "per_tensor" else "v0"
    scale_v1 = "v1 * scale_ab" if s_mode == "per_tensor" else "v1"

    if out_bf16:
        store_pair_lines = [
            "    auto store_pair = [&](int32_t r, int32_t c0, float v0, float v1) {",
            "        if (r >= M || c0 >= N) return;",
            "        const int64_t idx0 = o_batch + static_cast<int64_t>(r) * N + c0;",
            f"        const float e0 = {_ep_wrap(scale_v0, 'c0', 'idx0')};",
            "        if (c0 + 1 < N) {",
            f"            const float e1 = {_ep_wrap(scale_v1, 'c0 + 1', 'idx0 + 1')};",
            "            if (vec_o) {",
            "                *reinterpret_cast<uint32_t*>(O + idx0) = pack_bf16x2(e0, e1);",
            "            } else {",
            "                O[idx0] = f32_to_bf16_rn(e0);",
            "                O[idx0 + 1] = f32_to_bf16_rn(e1);",
            "            }",
            "        } else {",
            "            O[idx0] = f32_to_bf16_rn(e0);",
            "        }",
            "    };",
        ]
    else:
        store_pair_lines = [
            "    auto store_pair = [&](int32_t r, int32_t c0, float v0, float v1) {",
            "        if (r >= M || c0 >= N) return;",
            "        const int64_t idx0 = o_batch + static_cast<int64_t>(r) * N + c0;",
            f"        O[idx0] = {_ep_wrap(scale_v0, 'c0', 'idx0')};",
            "        if (c0 + 1 < N) {",
            f"            O[idx0 + 1] = {_ep_wrap(scale_v1, 'c0 + 1', 'idx0 + 1')};",
            "        }",
            "    };",
        ]

    if stages == 2:
        loop_wait_lines = [
            "        cp_async_wait<0>();",
            "        __syncthreads();",
        ]
    else:
        wait_rem = stages - 2
        loop_wait_lines = [
            f"        if (kt_blk + {stages - 1} < num_k_tiles) {{",
            f"            cp_async_wait<{wait_rem}>();",
            "        } else {",
            "            cp_async_wait<0>();",
            "        }",
            "        __syncthreads();",
        ]

    scale_setup_lines: list[str] = []
    if s_mode == "per_tensor":
        scale_setup_lines = ["    const float scale_ab = scale_a * scale_b;"]
    elif s_mode == "per_block":
        scale_setup_lines = [
            "    const float* scale_a_b = scale_a + static_cast<int64_t>(b) * M * num_k_tiles;",
            "    const float* scale_b_b = scale_b + static_cast<int64_t>(b) * N * num_k_tiles;",
        ]

    if s_mode == "per_block":
        mma_loop_lines = [
            "        float tile_acc[WARP_M16][WARP_N16 * 2][4];",
            "        #pragma unroll",
            "        for (int ks = 0; ks < K_STEPS; ++ks) {",
            "            uint32_t ra[WARP_M16][4];",
            "            #pragma unroll",
            "            for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                const int r = m_off + mi * 16 + a_r;",
            "                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],",
            "                            &sA[r * BK_V4 + tc_fp8_swz(r, ks * 2 + a_c)]);",
            "            }",
            "            #pragma unroll",
            "            for (int np = 0; np < WARP_N16; ++np) {",
            "                const int r = n_off + np * 16 + b_r;",
            "                uint32_t b0, b1, b2, b3;",
            "                ldmatrix_x4(b0, b1, b2, b3,",
            "                            &sB[r * BK_V4 + tc_fp8_swz(r, ks * 2 + b_c)]);",
            "                #pragma unroll",
            "                for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                    if (ks == 0) {",
            "                        mma_fp8_e4m3_m16n8k32_zero(",
            "                            tile_acc[mi][2 * np][0], tile_acc[mi][2 * np][1], tile_acc[mi][2 * np][2], tile_acc[mi][2 * np][3],",
            "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
            "                        mma_fp8_e4m3_m16n8k32_zero(",
            "                            tile_acc[mi][2 * np + 1][0], tile_acc[mi][2 * np + 1][1], tile_acc[mi][2 * np + 1][2], tile_acc[mi][2 * np + 1][3],",
            "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
            "                    } else {",
            "                        mma_fp8_e4m3_m16n8k32(",
            "                            tile_acc[mi][2 * np][0], tile_acc[mi][2 * np][1], tile_acc[mi][2 * np][2], tile_acc[mi][2 * np][3],",
            "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
            "                        mma_fp8_e4m3_m16n8k32(",
            "                            tile_acc[mi][2 * np + 1][0], tile_acc[mi][2 * np + 1][1], tile_acc[mi][2 * np + 1][2], tile_acc[mi][2 * np + 1][3],",
            "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
            "                    }",
            "                }",
            "            }",
            "        }",
            "        #pragma unroll",
            "        for (int mi = 0; mi < WARP_M16; ++mi) {",
            "            const int32_t r0 = m_base + mi * 16 + gid;",
            "            const int32_t r1 = r0 + 8;",
            "            const float sa0 = (r0 < M) ? scale_a_b[static_cast<int64_t>(r0) * num_k_tiles + kt_blk] : 0.0f;",
            "            const float sa1 = (r1 < M) ? scale_a_b[static_cast<int64_t>(r1) * num_k_tiles + kt_blk] : 0.0f;",
            "            #pragma unroll",
            "            for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
            "                const int32_t c0 = n_base + nj * 8 + tid4 * 2;",
            "                const float sb0 = (c0 < N) ? scale_b_b[static_cast<int64_t>(c0) * num_k_tiles + kt_blk] : 0.0f;",
            "                const float sb1 = (c0 + 1 < N) ? scale_b_b[static_cast<int64_t>(c0 + 1) * num_k_tiles + kt_blk] : 0.0f;",
            "                acc[mi][nj][0] = fmaf(tile_acc[mi][nj][0], sa0 * sb0, acc[mi][nj][0]);",
            "                acc[mi][nj][1] = fmaf(tile_acc[mi][nj][1], sa0 * sb1, acc[mi][nj][1]);",
            "                acc[mi][nj][2] = fmaf(tile_acc[mi][nj][2], sa1 * sb0, acc[mi][nj][2]);",
            "                acc[mi][nj][3] = fmaf(tile_acc[mi][nj][3], sa1 * sb1, acc[mi][nj][3]);",
            "            }",
            "        }",
        ]
    else:
        mma_loop_lines = [
            "        #pragma unroll",
            "        for (int ks = 0; ks < K_STEPS; ++ks) {",
            "            uint32_t ra[WARP_M16][4];",
            "            #pragma unroll",
            "            for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                const int r = m_off + mi * 16 + a_r;",
            "                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],",
            "                            &sA[r * BK_V4 + tc_fp8_swz(r, ks * 2 + a_c)]);",
            "            }",
            "            #pragma unroll",
            "            for (int np = 0; np < WARP_N16; ++np) {",
            "                const int r = n_off + np * 16 + b_r;",
            "                uint32_t b0, b1, b2, b3;",
            "                ldmatrix_x4(b0, b1, b2, b3,",
            "                            &sB[r * BK_V4 + tc_fp8_swz(r, ks * 2 + b_c)]);",
            "                #pragma unroll",
            "                for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                    mma_fp8_e4m3_m16n8k32(",
            "                        acc[mi][2 * np][0], acc[mi][2 * np][1], acc[mi][2 * np][2], acc[mi][2 * np][3],",
            "                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
            "                    mma_fp8_e4m3_m16n8k32(",
            "                        acc[mi][2 * np + 1][0], acc[mi][2 * np + 1][1], acc[mi][2 * np + 1][2], acc[mi][2 * np + 1][3],",
            "                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
            "                }",
            "            }",
            "        }",
        ]

    body_lines = [
        _TC_NVRTC_PRELUDE,
        swz_fn_decl,
        *ep_fn_lines,
        f"__device__ __forceinline__ void tc_load_tile_fp8_{bm}_{bk}(",
        "    u128_t* __restrict__ smem, const uint8_t* __restrict__ src,",
        "    int32_t max_rows, int32_t K, int32_t r0, int32_t k0, int tid, int rows) {",
        f"    constexpr int BK_V4 = {bk_v4};",
        f"    constexpr int THREADS = {threads};",
        "    const bool fast = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);",
        "    const int total_v4 = rows * BK_V4;",
        "    #pragma unroll",
        "    for (int idx = tid; idx < total_v4; idx += THREADS) {",
        "        const int r = idx / BK_V4;",
        "        const int c16 = idx - r * BK_V4;",
        "        const int32_t rg = r0 + r;",
        "        const int32_t kg = k0 + c16 * 16;",
        "        u128_t* dst = &smem[r * BK_V4 + tc_fp8_swz(r, c16)];",
        "        if (fast && rg < max_rows && kg + 15 < K) {",
        "            cp_async_16B(dst, src + static_cast<int64_t>(rg) * K + kg);",
        "        } else if (rg >= max_rows || kg >= K) {",
        "            cp_async_16B_zfill_u32(cvta_shared_u32(dst), src, 0);",
        "        } else {",
        "            uint8_t tmp[16];",
        "            #pragma unroll",
        "            for (int u = 0; u < 16; ++u) {",
        "                tmp[u] = (kg + u < K) ? src[static_cast<int64_t>(rg) * K + kg + u] : 0U;",
        "            }",
        "            *dst = *reinterpret_cast<const u128_t*>(tmp);",
        "        }",
        "    }",
        "}",
        f'extern "C" __global__ void __launch_bounds__({threads})',
        f"{kname}(",
        f"    {sig_params}) {{",
        f"    constexpr int BM = {bm};",
        f"    constexpr int BN = {bn};",
        f"    constexpr int BK = {bk};",
        f"    constexpr int STAGES = {stages};",
        f"    constexpr int BK_V4 = {bk_v4};",
        f"    constexpr int K_STEPS = {k_steps};",
        f"    constexpr int WARPS_N = {warps_n};",
        f"    constexpr int WARP_M16 = {warp_m16};",
        f"    constexpr int WARP_N16 = {warp_n16};",
        f"    constexpr int STAGE_A_V4 = {stage_a_v4};",
        f"    constexpr int STAGE_B_V4 = {stage_b_v4};",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sA_all = smem_raw;",
        "    u128_t* sB_all = smem_raw + STAGES * STAGE_A_V4;",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch) return;",
        "    const int32_t gm = static_cast<int32_t>(gridDim.y);",
        "    const int32_t gn = static_cast<int32_t>(gridDim.x);",
        "    const int32_t linear = static_cast<int32_t>(blockIdx.y) * gn + static_cast<int32_t>(blockIdx.x);",
        "    const int32_t grp_sz = 8 * gn;",
        "    const int32_t grp_id = linear / grp_sz;",
        "    const int32_t first_m = grp_id * 8;",
        "    const int32_t grp_m = (gm - first_m < 8) ? (gm - first_m) : 8;",
        "    const int32_t in_grp = linear % grp_sz;",
        "    const int32_t bm_id = first_m + (in_grp % grp_m);",
        "    const int32_t bn_id = in_grp / grp_m;",
        "    const int32_t m0 = bm_id * BM;",
        "    const int32_t n0 = bn_id * BN;",
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const int warp_m = warp / WARPS_N;",
        "    const int warp_n = warp - warp_m * WARPS_N;",
        "    const int m_off = warp_m * (WARP_M16 * 16);",
        "    const int n_off = warp_n * (WARP_N16 * 16);",
        "    const int32_t m_base = m0 + m_off;",
        "    const int32_t n_base = n0 + n_off;",
        "    const uint8_t* A_b = A + static_cast<int64_t>(b) * M * K;",
        "    const uint8_t* B_b = B + static_cast<int64_t>(b) * N * K;",
        "    const int64_t o_batch = static_cast<int64_t>(b) * M * N;",
        "    const int32_t num_k_tiles = (K + BK - 1) / BK;",
        *scale_setup_lines,
        "    float acc[WARP_M16][WARP_N16 * 2][4];",
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        "            acc[mi][nj][0] = 0.0f; acc[mi][nj][1] = 0.0f;",
        "            acc[mi][nj][2] = 0.0f; acc[mi][nj][3] = 0.0f;",
        "        }",
        "    }",
        "    const int a_r = lane & 15;",
        "    const int a_c = lane >> 4;",
        "    const int b_mat = lane >> 3;",
        "    const int b_r = (b_mat >> 1) * 8 + (lane & 7);",
        "    const int b_c = b_mat & 1;",
        "    #pragma unroll",
        "    for (int st = 0; st < STAGES - 1; ++st) {",
        "        if (st < num_k_tiles) {",
        f"            tc_load_tile_fp8_{bm}_{bk}(sA_all + st * STAGE_A_V4, A_b, M, K, m0, st * BK, tid, BM);",
        f"            tc_load_tile_fp8_{bm}_{bk}(sB_all + st * STAGE_B_V4, B_b, N, K, n0, st * BK, tid, BN);",
        "            cp_async_commit();",
        "        }",
        "    }",
        "    for (int32_t kt_blk = 0; kt_blk < num_k_tiles; ++kt_blk) {",
        "        const int cur_st = kt_blk % STAGES;",
        *loop_wait_lines,
        "        const int32_t next_kt = kt_blk + (STAGES - 1);",
        "        if (next_kt < num_k_tiles) {",
        "            const int nxt_st = next_kt % STAGES;",
        f"            tc_load_tile_fp8_{bm}_{bk}(sA_all + nxt_st * STAGE_A_V4, A_b, M, K, m0, next_kt * BK, tid, BM);",
        f"            tc_load_tile_fp8_{bm}_{bk}(sB_all + nxt_st * STAGE_B_V4, B_b, N, K, n0, next_kt * BK, tid, BN);",
        "            cp_async_commit();",
        "        }",
        "        const u128_t* sA = sA_all + cur_st * STAGE_A_V4;",
        "        const u128_t* sB = sB_all + cur_st * STAGE_B_V4;",
        *mma_loop_lines,
        "    }",
        "    const bool vec_o = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(O) & 3ULL) == 0ULL);",
        "    (void)vec_o;",
        *store_pair_lines,
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        const int32_t r0 = m_base + mi * 16 + gid;",
        "        const int32_t r1 = r0 + 8;",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        "            const int32_t c0 = n_base + nj * 8 + tid4 * 2;",
        "            store_pair(r0, c0, acc[mi][nj][0], acc[mi][nj][1]);",
        "            store_pair(r1, c0, acc[mi][nj][2], acc[mi][nj][3]);",
        "        }",
        "    }",
        "}",
    ]

    cuda_source = "\n".join(body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    features = tuple(
        [
            "mma.sync.m16n8k32.e4m3.e4m3",
            "ldmatrix.m8n8.x4",
            f"cp.async.stages={stages}",
            swz_tag,
            f"tile={bm}x{bn}x{bk}",
            f"scale_mode:{s_mode}",
            "out:bf16" if out_bf16 else "out:f32",
        ]
        + ep_feats
    )
    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=sha,
        kernel_kind="tc_fp8_gemm",
        tile_config=(
            ("bm", bm),
            ("bn", bn),
            ("bk", bk),
            ("stages", stages),
            ("warps_m", warps_m),
            ("warps_n", warps_n),
            ("scale_mode", s_mode),
        ),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(threads, 1, 1),
        smem_bytes=smem_bytes,
        features=features,
    )


# ---------------------------------------------------------------------------
# 2. Composable SM120 Tensor-Core BF16 FlashAttention Lowering (mma.sync + cp.async)
# ---------------------------------------------------------------------------


def lower_tc_fa_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    bq: int = 64,
    bkv: int = 64,
    head_dim: int | None = None,
    causal: bool | None = None,
    softcap: float | None = None,
    window_size: int | None = None,
    scale: float | None = None,
    causal_diag: int | None = None,
    save_lse: bool | None = None,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    """Lower a ``TileMonoidProgram`` ``ReduceNode(online_softmax)`` into SM120 TC FlashAttention.

    Uses ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` for BOTH
    ``S = Q @ K^T`` and ``O += P @ V``, double-buffered ``cp.async`` K/V streaming
    with bank-conflict-free 128B XOR swizzle, exact base-2 online-softmax ``(m, l, o)``
    rescaling + ``LSE`` output, and specialized causal / sliding-window / softcap code
    emitted directly from ``MapCoordNode`` with ZERO dead branches.
    """
    if bq != 64:
        raise ValueError(f"bq must be 64 (4 warps x 16 Q-rows), got bq={bq}")
    if bkv not in (32, 64):
        raise ValueError(f"bkv must be in {{32, 64}}, got bkv={bkv}")
    if prog is not None:
        type_check_program(prog)

    # Extract IR attributes from TileMonoidProgram when provided; explicit kwargs override
    ir_hd = 64
    ir_causal = True
    ir_causal_diag = 1
    ir_window = 0
    ir_softcap = 0.0
    ir_scale: float | None = None
    ir_save_lse = True

    if prog is not None:
        meta = dict(prog.metadata)
        ep_pd = dict(prog.epilogue.params)
        if "D_k" in meta:
            ir_hd = int(meta["D_k"])
        elif prog.inputs:
            ir_hd = int(prog.inputs[0].shape[-1])
        score_node = next(
            (n for n in prog.fold.body if isinstance(n, MapCoordNode)), None
        )
        if score_node is not None:
            g_causal, g_diag, g_win = _extract_guard_bounds(score_node.guard)
            sm_pd = dict(score_node.params)
            ir_causal = bool(sm_pd.get("causal", g_causal))
            ir_causal_diag = int(sm_pd.get("causal_diag", g_diag))
            ir_window = int(sm_pd.get("window_size", g_win))
            ir_softcap = float(sm_pd.get("softcap", meta.get("softcap", 0.0)))
            if "scale" in sm_pd:
                ir_scale = float(sm_pd["scale"])
        else:
            ir_causal = bool(meta.get("causal", True))
            ir_window = int(meta.get("window_size", 0))
            ir_softcap = float(meta.get("softcap", 0.0))
        ir_save_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", True)))

    eff_hd = int(ir_hd if head_dim is None else head_dim)
    if eff_hd not in (64, 128):
        raise ValueError(f"head_dim must be in {{64, 128}}, got head_dim={eff_hd}")
    eff_causal = bool(ir_causal if causal is None else causal)
    eff_diag = int(ir_causal_diag if causal_diag is None else causal_diag)
    eff_window = int(ir_window if window_size is None else window_size)
    eff_softcap = float(ir_softcap if softcap is None else softcap)
    eff_scale = float(
        (1.0 / math.sqrt(eff_hd))
        if (scale is None and ir_scale is None)
        else (ir_scale if scale is None else scale)
    )
    eff_save_lse = bool(ir_save_lse if save_lse is None else save_lse)
    has_softcap = eff_softcap > 0.0
    has_window = eff_window > 0

    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=True
    )
    has_ep = bool(ep_fn_lines)

    d16 = eff_hd // 8  # u128_t per row (8 for D=64, 16 for D=128)
    k_tiles = eff_hd // 16  # 4 for D=64, 8 for D=128
    d_n8 = eff_hd // 8  # 8 for D=64, 16 for D=128
    kv_n8 = bkv // 8  # 8 for bkv=64, 4 for bkv=32
    kv_k16 = bkv // 16  # 4 for bkv=64, 2 for bkv=32
    rows_per_it = 128 // d16  # 16 for D=64, 8 for D=128
    load_iters = bkv // rows_per_it
    smem_it_bytes = rows_per_it * d16 * 16
    row16_bytes = 16 * d16 * 16
    smem_bytes = 2 * bkv * d16 * 16  # sK + sV double-buffered K/V tiles

    log2e = 1.4426950408889634074
    ln2 = 0.6931471805599453094
    scale_l2 = eff_scale * log2e

    tag_parts = [f"d{eff_hd}", f"q{bq}kv{bkv}"]
    if eff_causal:
        tag_parts.append("causal")
    if has_window:
        tag_parts.append(f"win{eff_window}")
    if has_softcap:
        tag_parts.append(f"cap{eff_softcap:g}".replace(".", "p"))
    if eff_save_lse:
        tag_parts.append("lse")
    if eff_eps:
        tag_parts.append("_".join(op.kind for op in eff_eps))

    base_name = prog.name if prog is not None else "fa"
    kname = _sanitize_ident(
        kernel_name or f"sm120_tc_fa_{base_name}_{'_'.join(tag_parts)}"
    )

    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"),
        ("const uint16_t* __restrict__ K", "K", "ptr"),
        ("const uint16_t* __restrict__ V", "V", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"),
    ]
    if eff_save_lse:
        params.append(("float* __restrict__ LSE", "LSE", "ptr"))
    params.extend(
        [
            ("int32_t batch", "batch", "i32"),
            ("int32_t Q_len", "Q_len", "i32"),
            ("int32_t KV_len", "KV_len", "i32"),
        ]
    )
    params.extend(ep_params)
    sig_params = ",\n    ".join(p[0] for p in params)

    # Specialized KV tile bounds computation (ZERO dead branches!)
    bounds_lines: list[str] = [
        "    int32_t k_beg = 0;",
        "    int32_t k_end = KV_len;",
    ]
    if eff_causal:
        bounds_lines.extend(
            [
                f"    const int32_t c_end = q0 + {bq - 1 + eff_diag};",
                "    if (c_end < k_end) k_end = (c_end > 0) ? c_end : 0;",
            ]
        )
    if has_window:
        bounds_lines.extend(
            [
                f"    const int32_t w_lo = q0 - {eff_window - 1};",
                "    if (w_lo > k_beg) k_beg = w_lo;",
            ]
        )
        if not eff_causal:
            bounds_lines.extend(
                [
                    f"    const int32_t w_hi = q0 + {bq - 1 + eff_window};",
                    "    if (w_hi < k_end) k_end = w_hi;",
                ]
            )
    bounds_lines.extend(
        [
            f"    const int32_t t_beg = k_beg / {bkv};",
            f"    const int32_t t_end = (k_end + {bkv - 1}) / {bkv};",
            f"    int32_t inner_beg = t_beg;",
            f"    int32_t k_full_end = (KV_len / {bkv}) * {bkv};",
        ]
    )
    if eff_causal:
        bounds_lines.extend(
            [
                f"    const int32_t c_full = q0 + {eff_diag};",
                f"    const int32_t c_full_al = (c_full > 0) ? (c_full & ~({bkv} - 1)) : 0;",
                "    if (c_full_al < k_full_end) k_full_end = c_full_al;",
            ]
        )
    if has_window:
        bounds_lines.extend(
            [
                f"    const int32_t w_inner_k = q0 + {bq - 1} - {eff_window - 1};",
                f"    if (w_inner_k > 0) {{",
                f"        const int32_t wb = (w_inner_k + {bkv - 1}) / {bkv};",
                "        if (wb > inner_beg) inner_beg = wb;",
                "    }",
            ]
        )
        if not eff_causal:
            bounds_lines.extend(
                [
                    f"    const int32_t w_full_hi = q0 + {eff_window};",
                    f"    const int32_t w_full_al = (w_full_hi > 0) ? (w_full_hi & ~({bkv} - 1)) : 0;",
                    "    if (w_full_al < k_full_end) k_full_end = w_full_al;",
                ]
            )
    bounds_lines.extend(
        [
            f"    int32_t inner_end = k_full_end / {bkv};",
            "    if (inner_end > t_end) inner_end = t_end;",
            "    if (inner_end < inner_beg) inner_end = inner_beg;",
        ]
    )

    # Specialized logit transformation & mask snippet generator (NO runtime dead branches!)
    def _emit_softmax_step(is_inner: bool) -> list[str]:
        lines: list[str] = [
            "        float rm0 = -1.0e30f, rm1 = -1.0e30f;",
            "        #pragma unroll",
            f"        for (int n = 0; n < {kv_n8}; ++n) {{",
        ]
        if is_inner and not has_softcap:
            lines.extend(
                [
                    "            rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));",
                    "            rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));",
                ]
            )
        else:
            if not is_inner:
                lines.append("            const int32_t kg_a = k0 + n * 8 + tid4 * 2;")
                lines.append("            const int32_t kg_b = kg_a + 1;")

            def _logit_expr(s_expr: str, q_expr: str, k_expr: str) -> str:
                if has_softcap:
                    cap_l2_lit = _fmt_f32(eff_softcap * log2e)
                    scale_inv_cap_lit = _fmt_f32(eff_scale / eff_softcap)
                    val_expr = f"(tanhf({s_expr} * {scale_inv_cap_lit}) * {cap_l2_lit})"
                else:
                    val_expr = f"({s_expr} * {_fmt_f32(scale_l2)})"
                if is_inner:
                    return val_expr
                conds = [f"{k_expr} >= KV_len"]
                if eff_causal:
                    conds.append(f"{k_expr} >= {q_expr} + {eff_diag}")
                if has_window:
                    conds.append(f"{q_expr} - {k_expr} >= {eff_window}")
                    if not eff_causal:
                        conds.append(f"{k_expr} - {q_expr} >= {eff_window}")
                return f"(({' || '.join(conds)}) ? -1.0e30f : {val_expr})"

            lines.extend(
                [
                    f"            sp.s[n][0] = {_logit_expr('sp.s[n][0]', 'qg0', 'kg_a')};",
                    f"            sp.s[n][1] = {_logit_expr('sp.s[n][1]', 'qg0', 'kg_b')};",
                    f"            sp.s[n][2] = {_logit_expr('sp.s[n][2]', 'qg1', 'kg_a')};",
                    f"            sp.s[n][3] = {_logit_expr('sp.s[n][3]', 'qg1', 'kg_b')};",
                    "            rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));",
                    "            rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));",
                ]
            )

        lines.extend(
            [
                "        }",
                *_emit_xor_reduce_stmts("rm0", "max", _SM120_QUAD_XOR_MASKS),
                *_emit_xor_reduce_stmts("rm1", "max", _SM120_QUAD_XOR_MASKS),
            ]
        )
        if is_inner and not has_softcap:
            lines.extend(
                [
                    f"        rm0 *= {_fmt_f32(scale_l2)};",
                    f"        rm1 *= {_fmt_f32(scale_l2)};",
                ]
            )

        # Exact online-softmax rescaling (guarding fully-masked tiles!)
        lines.extend(
            [
                "        if (rm0 > -1.0e20f) {",
                "            if (m0 <= -1.0e20f) {",
                "                m0 = rm0;",
                "            } else if (rm0 > m0) {",
                "                const float a0 = exp2f(m0 - rm0);",
                "                l0 *= a0;",
                "                #pragma unroll",
                f"                for (int d = 0; d < {d_n8}; ++d) {{ rO[d][0] *= a0; rO[d][1] *= a0; }}",
                "                m0 = rm0;",
                "            }",
                "        }",
                "        if (rm1 > -1.0e20f) {",
                "            if (m1 <= -1.0e20f) {",
                "                m1 = rm1;",
                "            } else if (rm1 > m1) {",
                "                const float a1 = exp2f(m1 - rm1);",
                "                l1 *= a1;",
                "                #pragma unroll",
                f"                for (int d = 0; d < {d_n8}; ++d) {{ rO[d][2] *= a1; rO[d][3] *= a1; }}",
                "                m1 = rm1;",
                "            }",
                "        }",
                "        const float nm0 = -m0, nm1 = -m1;",
                "        float rs0 = 0.0f, rs1 = 0.0f;",
                "        #pragma unroll",
                f"        for (int ks = 0; ks < {kv_k16}; ++ks) {{",
                "            const int n0 = 2 * ks, n1 = 2 * ks + 1;",
            ]
        )

        def _prob_expr(s_expr: str, m_expr: str, nm_expr: str) -> str:
            if is_inner and not has_softcap:
                return f"exp2f(fmaf({s_expr}, {_fmt_f32(scale_l2)}, {nm_expr}))"
            if is_inner:
                return f"exp2f({s_expr} - {m_expr})"
            return f"(({s_expr} <= -1.0e20f) ? 0.0f : exp2f({s_expr} - {m_expr}))"

        lines.extend(
            [
                f"            const float p00 = {_prob_expr('sp.s[n0][0]', 'm0', 'nm0')};",
                f"            const float p01 = {_prob_expr('sp.s[n0][1]', 'm0', 'nm0')};",
                f"            const float p02 = {_prob_expr('sp.s[n0][2]', 'm1', 'nm1')};",
                f"            const float p03 = {_prob_expr('sp.s[n0][3]', 'm1', 'nm1')};",
                f"            const float p10 = {_prob_expr('sp.s[n1][0]', 'm0', 'nm0')};",
                f"            const float p11 = {_prob_expr('sp.s[n1][1]', 'm0', 'nm0')};",
                f"            const float p12 = {_prob_expr('sp.s[n1][2]', 'm1', 'nm1')};",
                f"            const float p13 = {_prob_expr('sp.s[n1][3]', 'm1', 'nm1')};",
                "            rs0 += (p00 + p01) + (p10 + p11);",
                "            rs1 += (p02 + p03) + (p12 + p13);",
                "            sp.p[ks][0] = pack_bf16x2(p00, p01);",
                "            sp.p[ks][1] = pack_bf16x2(p02, p03);",
                "            sp.p[ks][2] = pack_bf16x2(p10, p11);",
                "            sp.p[ks][3] = pack_bf16x2(p12, p13);",
                "        }",
                *_emit_xor_reduce_stmts("rs0", "sum", _SM120_QUAD_XOR_MASKS),
                *_emit_xor_reduce_stmts("rs1", "sum", _SM120_QUAD_XOR_MASKS),
                "        l0 += rs0;",
                "        l1 += rs1;",
            ]
        )
        return lines

    def _emit_tile_body(is_inner: bool) -> list[str]:
        load_v = (
            "        load_kv_inner(sV_base_u32, gV_cur, kv_row_step);"
            if is_inner
            else "        load_kv_bound(sV_base_u32, gV_cur, kv_row_step, k0, KV_len);"
        )
        return [
            f"        const int32_t k0 = tile * {bkv};",
            "        cp_async_wait<0>();",
            "        __syncthreads();",
            load_v,
            "        cp_async_commit();",
            "        gV_cur += kv_tile_step;",
            "        union { float s[KV_N8][4]; uint32_t p[KV_K16][4]; } sp;",
            "        if (warp_active) {",
            "            tc_fa_qk_mma(sp.s, rQ, sK_ld_base);",
            *_emit_softmax_step(is_inner=is_inner),
            "        }",
            "        cp_async_wait<0>();",
            "        __syncthreads();",
            "        if (tile + 1 < t_end) {",
            "            if (tile + 1 >= inner_beg && tile + 1 < inner_end) {",
            "                load_kv_inner(sK_base_u32, gK_cur, kv_row_step);",
            "            } else {",
            f"                load_kv_bound(sK_base_u32, gK_cur, kv_row_step, (tile + 1) * {bkv}, KV_len);",
            "            }",
            "            cp_async_commit();",
            "            gK_cur += kv_tile_step;",
            "        }",
            "        if (warp_active) {",
            "            tc_fa_pv_mma(rO, sp.p, sV_ld_base);",
            "        }",
        ]

    # Output store & LSE epilogue
    def _fa_ep(v_expr: str, col_expr: str, idx_expr: str) -> str:
        if not has_ep:
            return v_expr
        return f"apply_tc_epilogue({v_expr}, {col_expr}, {idx_expr}{ep_call_suffix})"

    lse_store_0: list[str] = []
    lse_store_1: list[str] = []
    if eff_save_lse:
        lse_store_0 = [
            "        if (LSE != nullptr && tid4 == 0) {",
            f"            LSE[static_cast<int64_t>(b) * Q_len + qg0] = (l0 > 0.0f) ? (m0 * {_fmt_f32(ln2)} + logf(l0)) : -__uint_as_float(0x7F800000U);",
            "        }",
        ]
        lse_store_1 = [
            "        if (LSE != nullptr && tid4 == 0) {",
            f"            LSE[static_cast<int64_t>(b) * Q_len + qg1] = (l1 > 0.0f) ? (m1 * {_fmt_f32(ln2)} + logf(l1)) : -__uint_as_float(0x7F800000U);",
            "        }",
        ]

    fa_smem_layout = _make_smem_layout_morphism(bkv, eff_hd, elem_bytes=2)
    fa_swz_fn_decl, fa_swz_tag = _emit_smem_swizzle_fn("tc_fa_swz16", fa_smem_layout)

    body_lines = [
        _TC_NVRTC_PRELUDE,
        fa_swz_fn_decl,
        *ep_fn_lines,
        f"__device__ __forceinline__ void tc_fa_qk_mma(",
        f"    float (&s)[{kv_n8}][4], const uint32_t (&rQ)[{k_tiles}][4], const uint32_t (&sK_ld_base)[4]) {{",
        f"    constexpr int NP_CNT = {kv_n8 // 2};",
        f"    constexpr int QK_STEPS = {k_tiles * (kv_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_u32(b0, b1, b2, b3, sK_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < QK_STEPS; ++step) {",
        "        const int kt = step / NP_CNT;",
        "        const int np = step - kt * NP_CNT;",
        "        if (step + 1 < QK_STEPS) {",
        "            const int nkt = (step + 1) / NP_CNT;",
        "            const int nnp = (step + 1) - nkt * NP_CNT;",
        "            ldmatrix_x4_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sK_ld_base[nkt & 3] + static_cast<uint32_t>((nkt >> 2) * 128U + nnp * ROW16_BYTES));",
        "        }",
        "        if (kt == 0) {",
        "            mma_bf16_m16n8k16_zero(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                                   rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b0, b1);",
        "            mma_bf16_m16n8k16_zero(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                                   rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b2, b3);",
        "        } else {",
        "            mma_bf16_m16n8k16(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                              rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);",
        "            mma_bf16_m16n8k16(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                              rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);",
        "        }",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        f"__device__ __forceinline__ void tc_fa_pv_mma(",
        f"    float (&rO)[{d_n8}][4], const uint32_t (&p)[{kv_k16}][4], const uint32_t (&sV_ld_base)[4]) {{",
        f"    constexpr int DP_CNT = {d_n8 // 2};",
        f"    constexpr int PV_STEPS = {kv_k16 * (d_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_trans_u32(b0, b1, b2, b3, sV_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < PV_STEPS; ++step) {",
        "        const int ks = step / DP_CNT;",
        "        const int dp = step - ks * DP_CNT;",
        "        if (step + 1 < PV_STEPS) {",
        "            const int nks = (step + 1) / DP_CNT;",
        "            const int ndp = (step + 1) - nks * DP_CNT;",
        "            ldmatrix_x4_trans_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sV_ld_base[ndp & 3] + static_cast<uint32_t>((ndp >> 2) * 128U + nks * ROW16_BYTES));",
        "        }",
        "        mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],",
        "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b0, b1);",
        "        mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],",
        "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b2, b3);",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        'extern "C" __global__ void __launch_bounds__(128)',
        f"{kname}(",
        f"    {sig_params}) {{",
        f"    constexpr int BQ = {bq};",
        f"    constexpr int BKV = {bkv};",
        f"    constexpr int HEAD_DIM = {eff_hd};",
        f"    constexpr int D16 = {d16};",
        f"    constexpr int K_TILES = {k_tiles};",
        f"    constexpr int D_N8 = {d_n8};",
        f"    constexpr int KV_N8 = {kv_n8};",
        f"    constexpr int KV_K16 = {kv_k16};",
        f"    constexpr int ROWS_PER_IT = {rows_per_it};",
        f"    constexpr int LOAD_ITERS = {load_iters};",
        f"    constexpr uint32_t SMEM_IT_BYTES = {smem_it_bytes}U;",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sK = smem_raw;",
        "    u128_t* sV = smem_raw + BKV * D16;",
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ;",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || q0 >= Q_len) return;",
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const int32_t qg0 = q0 + warp * 16 + gid;",
        "    const int32_t qg1 = qg0 + 8;",
        "    const bool warp_active = (q0 + warp * 16 < Q_len);",
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint16_t* K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const uint16_t* V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    uint16_t* O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const int ld_r0 = tid / D16;",
        "    const int ld_c16 = tid - ld_r0 * D16;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_fa_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_fa_swz16(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    const int64_t kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        "    auto load_kv_inner = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step) {",
        "        #pragma unroll",
        "        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step);",
        "        }",
        "    };",
        "    auto load_kv_bound = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step, int32_t r_start, int32_t r_max) {",
        "        #pragma unroll",
        "        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            if (r_start + ld_r0 + it * ROWS_PER_IT < r_max) {",
        "                cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step);",
        "            } else {",
        "                cp_async_16B_zfill_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, K_b, 0);",
        "            }",
        "        }",
        "    };",
        "    // Stage Q tile into sK, then hold permanently in registers rQ[K_TILES][4]",
        "    {",
        "        const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        constexpr int Q_LOAD_ITERS = BQ / ROWS_PER_IT;",
        "        #pragma unroll",
        "        for (int it = 0; it < Q_LOAD_ITERS; ++it) {",
        "            if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) {",
        "                cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * kv_row_step);",
        "            } else {",
        "                cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0);",
        "            }",
        "        }",
        "    }",
        "    cp_async_commit();",
        "    cp_async_wait<0>();",
        "    __syncthreads();",
        "    uint32_t rQ[K_TILES][4];",
        "    const int q_ld_row = warp * 16 + (lane & 15);",
        "    const int q_ld_hi = lane >> 4;",
        "    if (warp_active) {",
        "        #pragma unroll",
        "        for (int kt = 0; kt < K_TILES; ++kt) {",
        "            ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],",
        "                        &sK[q_ld_row * D16 + tc_fa_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
        "        }",
        "    }",
        "    __syncthreads();",
        "    float rO[D_N8][4];",
        "    #pragma unroll",
        "    for (int d = 0; d < D_N8; ++d) {",
        "        rO[d][0] = 0.0f; rO[d][1] = 0.0f; rO[d][2] = 0.0f; rO[d][3] = 0.0f;",
        "    }",
        "    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;",
        *bounds_lines,
        "    if (t_beg < t_end) {",
        "        uint32_t sK_ld_base[4], sV_ld_base[4];",
        "        const int k_mat = lane >> 3;",
        "        const int k_r_off = (k_mat >> 1) * 8 + (lane & 7);",
        "        const int k_c_off = k_mat & 1;",
        "        const int v_r_off = lane & 15;",
        "        const int v_c_off = lane >> 4;",
        "        #pragma unroll",
        "        for (int t4 = 0; t4 < 4; ++t4) {",
        "            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + tc_fa_swz16(k_r_off, t4 * 2 + k_c_off)]);",
        "            sV_ld_base[t4] = cvta_shared_u32(&sV[v_r_off * D16 + tc_fa_swz16(v_r_off, t4 * 2 + v_c_off)]);",
        "        }",
        "        const uint16_t* gK_cur = K_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        const uint16_t* gV_cur = V_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        if (t_beg >= inner_beg && t_beg < inner_end) {",
        "            load_kv_inner(sK_base_u32, gK_cur, kv_row_step);",
        "        } else {",
        "            load_kv_bound(sK_base_u32, gK_cur, kv_row_step, t_beg * BKV, KV_len);",
        "        }",
        "        cp_async_commit();",
        "        gK_cur += kv_tile_step;",
        "        // Leading boundary tiles (only present when window_size > 0)",
        "        for (int32_t tile = t_beg; tile < inner_beg; ++tile) {",
        *_emit_tile_body(is_inner=False),
        "        }",
        "        // Unmasked interior tiles (zero per-element mask branches)",
        "        for (int32_t tile = inner_beg; tile < inner_end; ++tile) {",
        *_emit_tile_body(is_inner=True),
        "        }",
        "        // Trailing causal / KV-tail boundary tiles",
        "        for (int32_t tile = inner_end; tile < t_end; ++tile) {",
        *_emit_tile_body(is_inner=False),
        "        }",
        "    }",
        "    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;",
        "    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;",
        "    if (qg0 < Q_len) {",
        "        const int64_t row_off0 = (static_cast<int64_t>(b) * Q_len + qg0) * HEAD_DIM;",
        "        uint16_t* row_o0 = O_b + static_cast<int64_t>(qg0) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int32_t c0 = d * 8 + tid4 * 2;",
        f"            const float v0 = {_fa_ep('rO[d][0] * inv_l0', 'c0', 'row_off0 + c0')};",
        f"            const float v1 = {_fa_ep('rO[d][1] * inv_l0', 'c0 + 1', 'row_off0 + c0 + 1')};",
        "            *reinterpret_cast<uint32_t*>(row_o0 + c0) = pack_bf16x2(v0, v1);",
        "        }",
        *lse_store_0,
        "    }",
        "    if (qg1 < Q_len) {",
        "        const int64_t row_off1 = (static_cast<int64_t>(b) * Q_len + qg1) * HEAD_DIM;",
        "        uint16_t* row_o1 = O_b + static_cast<int64_t>(qg1) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int32_t c0 = d * 8 + tid4 * 2;",
        f"            const float v0 = {_fa_ep('rO[d][2] * inv_l1', 'c0', 'row_off1 + c0')};",
        f"            const float v1 = {_fa_ep('rO[d][3] * inv_l1', 'c0 + 1', 'row_off1 + c0 + 1')};",
        "            *reinterpret_cast<uint32_t*>(row_o1 + c0) = pack_bf16x2(v0, v1);",
        "        }",
        *lse_store_1,
        "    }",
        "}",
    ]

    cuda_source = "\n".join(body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    feats = [
        "mma.sync.m16n8k16.bf16.qk",
        "mma.sync.m16n8k16.bf16.pv",
        "ldmatrix.m8n8.x4",
        "ldmatrix.m8n8.x4.trans",
        "cp.async.kv_double_buf",
        fa_swz_tag,
        f"head_dim={eff_hd}",
        f"tile={bq}x{bkv}",
    ]
    if eff_causal:
        feats.append(f"causal(diag={eff_diag})")
    if has_window:
        feats.append(f"window({eff_window})")
    if has_softcap:
        feats.append(f"softcap({eff_softcap:g})")
    if eff_save_lse:
        feats.append("save_lse")
    feats.extend(ep_feats)

    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=sha,
        kernel_kind="tc_fa",
        tile_config=(
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", eff_hd),
            ("causal", eff_causal),
            ("causal_diag", eff_diag),
            ("window_size", eff_window),
            ("softcap", eff_softcap),
            ("scale", eff_scale),
            ("save_lse", eff_save_lse),
        ),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(feats),
    )


# ---------------------------------------------------------------------------
# 2b. Composable SM120 Tensor-Core BF16 FlashAttention Backward (dQ, dK, dV)
# ---------------------------------------------------------------------------


def lower_tc_fa_bwd_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    bq: int = 64,
    bkv: int = 64,
    head_dim: int | None = None,
    causal: bool | None = None,
    softcap: float | None = None,
    window_size: int | None = None,
    scale: float | None = None,
    causal_diag: int | None = None,
    kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    """Lower FlashAttention Backward (from ``adjoint_tile_monoid_program``) into SM120 TC CUDA.

    Computes exact ``dQ``, ``dK``, ``dV`` in a single specialized Tensor-Core kernel using
    ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` for ALL 5 contractions:
      1. ``S = Q @ K^T`` (recomputed with exact causal / window / softcap)
      2. ``dP = dO @ V^T``
      3. ``dQ += dS @ K`` (FP32 ``atomicAdd`` across KV tiles, fused ``D = sum(dO * O)``)
      4. ``dV += P^T @ dO`` (register-accumulated per KV tile, zero atomics)
      5. ``dK += dS^T @ Q`` (register-accumulated per KV tile, zero atomics)

    When ``softcap > 0``, emits exact derivative ``1 - tanh^2(s / cap)`` with zero
    dead runtime branches or AOT template Cartesian products.
    """
    if bq != 64 or bkv != 64:
        raise ValueError(
            f"TC FlashAttention backward requires bq=64, bkv=64 (4 warps x 16), got bq={bq}, bkv={bkv}"
        )

    ir_hd = 64
    ir_causal = True
    ir_causal_diag = 1
    ir_window = 0
    ir_softcap = 0.0
    ir_scale: float | None = None

    if prog is not None:
        meta = dict(prog.metadata)
        if "D_k" in meta:
            ir_hd = int(meta["D_k"])
        elif prog.inputs:
            ir_hd = int(prog.inputs[0].shape[-1])
        score_node = next(
            (n for n in prog.fold.body if isinstance(n, MapCoordNode)), None
        )
        if score_node is not None:
            g_causal, g_diag, g_win = _extract_guard_bounds(score_node.guard)
            sm_pd = dict(score_node.params)
            ir_causal = bool(sm_pd.get("causal", g_causal))
            ir_causal_diag = int(sm_pd.get("causal_diag", g_diag))
            ir_window = int(sm_pd.get("window_size", g_win))
            ir_softcap = float(sm_pd.get("softcap", meta.get("softcap", 0.0)))
            if "scale" in sm_pd:
                ir_scale = float(sm_pd["scale"])
        else:
            ir_causal = bool(meta.get("causal", True))
            ir_window = int(meta.get("window_size", 0))
            ir_softcap = float(meta.get("softcap", 0.0))

    eff_hd = int(ir_hd if head_dim is None else head_dim)
    if eff_hd not in (64, 128):
        raise ValueError(f"head_dim must be in {{64, 128}}, got head_dim={eff_hd}")
    eff_causal = bool(ir_causal if causal is None else causal)
    eff_diag = int(ir_causal_diag if causal_diag is None else causal_diag)
    eff_window = int(ir_window if window_size is None else window_size)
    eff_softcap = float(ir_softcap if softcap is None else softcap)
    eff_scale = float(
        (1.0 / math.sqrt(eff_hd))
        if (scale is None and ir_scale is None)
        else (ir_scale if scale is None else scale)
    )
    has_softcap = eff_softcap > 0.0
    has_window = eff_window > 0

    d16 = eff_hd // 8  # 8 for D=64, 16 for D=128
    k_tiles = eff_hd // 16  # 4 for D=64, 8 for D=128
    d_n8 = eff_hd // 8  # 8 for D=64, 16 for D=128
    kv_d16 = bkv // 8  # 8 for BKV=64
    kv_n8 = bkv // 8  # 8
    kv_k16 = bkv // 16  # 4
    q_k16 = bq // 16  # 4
    rows_per_it = 128 // d16  # 16 for D=64, 8 for D=128
    kv_load_iters = bkv // rows_per_it
    q_load_iters = bq // rows_per_it
    smem_it_bytes = rows_per_it * d16 * 16
    row16_bytes = 16 * d16 * 16
    p_row16_bytes = 16 * kv_d16 * 16  # 2048 B for BKV=64

    # SMEM: sK, sV, sQ, sdO, sP, sdS + sD[BQ] + sLSE[BQ]
    smem_u128_count = 2 * bkv * d16 + 2 * bq * d16 + 2 * bq * kv_d16
    smem_bytes = smem_u128_count * 16 + 2 * bq * 4

    tag_parts = [f"d{eff_hd}", f"q{bq}kv{bkv}"]
    if eff_causal:
        tag_parts.append("causal")
    if has_window:
        tag_parts.append(f"win{eff_window}")
    if has_softcap:
        tag_parts.append(f"cap{eff_softcap:g}".replace(".", "p"))

    base_name = prog.name if prog is not None else "fa_bwd"
    kname = _sanitize_ident(
        kernel_name or f"sm120_tc_fa_bwd_{base_name}_{'_'.join(tag_parts)}"
    )

    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"),
        ("const uint16_t* __restrict__ K", "K", "ptr"),
        ("const uint16_t* __restrict__ V", "V", "ptr"),
        ("const uint16_t* __restrict__ O", "O", "ptr"),
        ("const uint16_t* __restrict__ dO", "dO", "ptr"),
        ("const float* __restrict__ LSE", "LSE", "ptr"),
        ("float* __restrict__ dQ", "dQ", "ptr"),
        ("float* __restrict__ dK", "dK", "ptr"),
        ("float* __restrict__ dV", "dV", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t Q_len", "Q_len", "i32"),
        ("int32_t KV_len", "KV_len", "i32"),
    ]
    sig_params = ",\n    ".join(p[0] for p in params)

    # Specialized Q-tile bounds for KV-tile [kv0, kv0 + BKV)
    q_bounds_lines: list[str] = [
        "    int32_t q_beg = 0;",
        "    int32_t q_end = Q_len;",
    ]
    if eff_causal:
        q_bounds_lines.extend(
            [
                f"    const int32_t c_qbeg = kv0 - {eff_diag - 1};",
                "    if (c_qbeg > q_beg) q_beg = c_qbeg;",
            ]
        )
    if has_window:
        q_bounds_lines.extend(
            [
                f"    const int32_t w_qend = kv0 + {bkv - 1 + eff_window};",
                "    if (w_qend < q_end) q_end = w_qend;",
            ]
        )
        if not eff_causal:
            q_bounds_lines.extend(
                [
                    f"    const int32_t w_qbeg = kv0 - {eff_window - 1};",
                    "    if (w_qbeg > q_beg) q_beg = w_qbeg;",
                ]
            )
    q_bounds_lines.extend(
        [
            f"    const int32_t qt_beg = q_beg / {bq};",
            f"    const int32_t qt_end = (q_end + {bq - 1}) / {bq};",
        ]
    )

    def _mask_cond(q_expr: str, k_expr: str) -> str:
        conds = [f"{q_expr} >= Q_len", f"{k_expr} >= KV_len"]
        if eff_causal:
            conds.append(f"{k_expr} >= {q_expr} + {eff_diag}")
        if has_window:
            conds.append(f"{q_expr} - {k_expr} >= {eff_window}")
            if not eff_causal:
                conds.append(f"{k_expr} - {q_expr} >= {eff_window}")
        return " || ".join(conds)

    scale_lit = _fmt_f32(eff_scale)
    if has_softcap:
        cap_lit = _fmt_f32(eff_softcap)
        scale_inv_cap_lit = _fmt_f32(eff_scale / eff_softcap)

    def _emit_p_elem(idx: int, q_expr: str, k_expr: str, lse_expr: str) -> list[str]:
        m_cond = _mask_cond(q_expr, k_expr)
        if has_softcap:
            return [
                f"                float p{idx} = 0.0f;",
                f"                float fac{idx} = 0.0f;",
                f"                if (!({m_cond}) && {lse_expr} > -1.0e20f) {{",
                f"                    const float t{idx} = tanhf(rS[n][{idx}] * {scale_inv_cap_lit});",
                f"                    const float s{idx} = {cap_lit} * t{idx};",
                f"                    p{idx} = expf(s{idx} - {lse_expr});",
                f"                    fac{idx} = p{idx} * (1.0f - t{idx} * t{idx});",
                "                }",
                f"                rS[n][{idx}] = fac{idx};",
            ]
        return [
            f"                float p{idx} = 0.0f;",
            f"                if (!({m_cond}) && {lse_expr} > -1.0e20f) {{",
            f"                    p{idx} = expf(rS[n][{idx}] * {scale_lit} - {lse_expr});",
            "                }",
            f"                rS[n][{idx}] = p{idx};",
        ]

    d_iters_per_lane = eff_hd // 32  # 2 for D=64, 4 for D=128

    bwd_smem_layout = _make_smem_layout_morphism(bkv, eff_hd, elem_bytes=2)
    bwd_swz_fn_decl, bwd_swz_tag = _emit_smem_swizzle_fn(
        "tc_fa_bwd_swz16", bwd_smem_layout
    )

    body_lines = [
        _TC_NVRTC_PRELUDE,
        bwd_swz_fn_decl,
        "__device__ __forceinline__ float tc_bwd_warp_sum(float v) {",
        *_emit_xor_reduce_stmts("v", "sum", _SM120_FULL_WARP_XOR_MASKS_DESC, indent="    "),
        "    return v;",
        "}",
        "__device__ __forceinline__ void tc_fa_bwd_qk_mma(",
        f"    float (&s)[{kv_n8}][4], const uint32_t (&rA)[{k_tiles}][4], const uint32_t (&sB_ld_base)[4]) {{",
        f"    constexpr int NP_CNT = {kv_n8 // 2};",
        f"    constexpr int STEPS = {k_tiles * (kv_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_u32(b0, b1, b2, b3, sB_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < STEPS; ++step) {",
        "        const int kt = step / NP_CNT;",
        "        const int np = step - kt * NP_CNT;",
        "        if (step + 1 < STEPS) {",
        "            const int nkt = (step + 1) / NP_CNT;",
        "            const int nnp = (step + 1) - nkt * NP_CNT;",
        "            ldmatrix_x4_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sB_ld_base[nkt & 3] + static_cast<uint32_t>((nkt >> 2) * 128U + nnp * ROW16_BYTES));",
        "        }",
        "        if (kt == 0) {",
        "            mma_bf16_m16n8k16_zero(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                                   rA[0][0], rA[0][1], rA[0][2], rA[0][3], b0, b1);",
        "            mma_bf16_m16n8k16_zero(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                                   rA[0][0], rA[0][1], rA[0][2], rA[0][3], b2, b3);",
        "        } else {",
        "            mma_bf16_m16n8k16(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                              rA[kt][0], rA[kt][1], rA[kt][2], rA[kt][3], b0, b1);",
        "            mma_bf16_m16n8k16(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                              rA[kt][0], rA[kt][1], rA[kt][2], rA[kt][3], b2, b3);",
        "        }",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        "__device__ __forceinline__ void tc_fa_bwd_dq_mma(",
        f"    float (&rOut)[{d_n8}][4], const uint32_t (&rDS)[{kv_k16}][4], const uint32_t (&sK_trans_base)[4]) {{",
        f"    constexpr int DP_CNT = {d_n8 // 2};",
        f"    constexpr int STEPS = {kv_k16 * (d_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_trans_u32(b0, b1, b2, b3, sK_trans_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < STEPS; ++step) {",
        "        const int ks = step / DP_CNT;",
        "        const int dp = step - ks * DP_CNT;",
        "        if (step + 1 < STEPS) {",
        "            const int nks = (step + 1) / DP_CNT;",
        "            const int ndp = (step + 1) - nks * DP_CNT;",
        "            ldmatrix_x4_trans_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sK_trans_base[ndp & 3] + static_cast<uint32_t>((ndp >> 2) * 128U + nks * ROW16_BYTES));",
        "        }",
        "        if (ks == 0) {",
        "            mma_bf16_m16n8k16_zero(rOut[2*dp][0], rOut[2*dp][1], rOut[2*dp][2], rOut[2*dp][3],",
        "                                   rDS[0][0], rDS[0][1], rDS[0][2], rDS[0][3], b0, b1);",
        "            mma_bf16_m16n8k16_zero(rOut[2*dp+1][0], rOut[2*dp+1][1], rOut[2*dp+1][2], rOut[2*dp+1][3],",
        "                                   rDS[0][0], rDS[0][1], rDS[0][2], rDS[0][3], b2, b3);",
        "        } else {",
        "            mma_bf16_m16n8k16(rOut[2*dp][0], rOut[2*dp][1], rOut[2*dp][2], rOut[2*dp][3],",
        "                              rDS[ks][0], rDS[ks][1], rDS[ks][2], rDS[ks][3], b0, b1);",
        "            mma_bf16_m16n8k16(rOut[2*dp+1][0], rOut[2*dp+1][1], rOut[2*dp+1][2], rOut[2*dp+1][3],",
        "                              rDS[ks][0], rDS[ks][1], rDS[ks][2], rDS[ks][3], b2, b3);",
        "        }",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        "__device__ __forceinline__ void tc_fa_bwd_dkv_mma(",
        f"    float (&rAcc)[{d_n8}][4], uint32_t sMatT_base, const uint32_t (&sB_trans_base)[4]) {{",
        f"    constexpr int DP_CNT = {d_n8 // 2};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        f"    constexpr uint32_t P_ROW16_BYTES = {p_row16_bytes}U;",
        "    #pragma unroll",
        f"    for (int qs = 0; qs < {q_k16}; ++qs) {{",
        "        uint32_t a0, a1, a2, a3;",
        "        ldmatrix_x4_trans_u32(a0, a1, a2, a3, sMatT_base + static_cast<uint32_t>(qs) * P_ROW16_BYTES);",
        "        #pragma unroll",
        "        for (int dp = 0; dp < DP_CNT; ++dp) {",
        "            uint32_t b0, b1, b2, b3;",
        "            ldmatrix_x4_trans_u32(",
        "                b0, b1, b2, b3,",
        "                sB_trans_base[dp & 3] + static_cast<uint32_t>((dp >> 2) * 128U + qs * ROW16_BYTES));",
        "            mma_bf16_m16n8k16(rAcc[2*dp][0], rAcc[2*dp][1], rAcc[2*dp][2], rAcc[2*dp][3],",
        "                              a0, a1, a2, a3, b0, b1);",
        "            mma_bf16_m16n8k16(rAcc[2*dp+1][0], rAcc[2*dp+1][1], rAcc[2*dp+1][2], rAcc[2*dp+1][3],",
        "                              a0, a1, a2, a3, b2, b3);",
        "        }",
        "    }",
        "}",
        'extern "C" __global__ void __launch_bounds__(128)',
        f"{kname}(",
        f"    {sig_params}) {{",
        f"    constexpr int BQ = {bq};",
        f"    constexpr int BKV = {bkv};",
        f"    constexpr int HEAD_DIM = {eff_hd};",
        f"    constexpr int D16 = {d16};",
        f"    constexpr int KV_D16 = {kv_d16};",
        f"    constexpr int K_TILES = {k_tiles};",
        f"    constexpr int D_N8 = {d_n8};",
        f"    constexpr int KV_N8 = {kv_n8};",
        f"    constexpr int KV_K16 = {kv_k16};",
        f"    constexpr int ROWS_PER_IT = {rows_per_it};",
        f"    constexpr int KV_LOAD_ITERS = {kv_load_iters};",
        f"    constexpr int Q_LOAD_ITERS = {q_load_iters};",
        f"    constexpr uint32_t SMEM_IT_BYTES = {smem_it_bytes}U;",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sK = smem_raw;",
        "    u128_t* sV = sK + BKV * D16;",
        "    u128_t* sQ = sV + BKV * D16;",
        "    u128_t* sdO = sQ + BQ * D16;",
        "    u128_t* sP = sdO + BQ * D16;",
        "    u128_t* sdS = sP + BQ * KV_D16;",
        "    float* sD = reinterpret_cast<float*>(sdS + BQ * KV_D16);",
        "    float* sLSE = sD + BQ;",
        "    const int32_t kv0 = static_cast<int32_t>(blockIdx.x) * BKV;",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || kv0 >= KV_len) return;",
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint16_t* K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const uint16_t* V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const uint16_t* O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint16_t* dO_b = dO + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const float* LSE_b = LSE + static_cast<int64_t>(b) * Q_len;",
        "    float* dQ_b = dQ + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    float* dK_b = dK + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    float* dV_b = dV + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const int ld_r0 = tid / D16;",
        "    const int ld_c16 = tid - ld_r0 * D16;",
        "    const int64_t row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sQ_base_u32 = cvta_shared_u32(&sQ[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sdO_base_u32 = cvta_shared_u32(&sdO[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]);",
        "    // Load K and V tiles into SMEM (held resident across all Q tiles)",
        "    {",
        "        const uint16_t* gK_cur = K_b + static_cast<int64_t>(kv0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        const uint16_t* gV_cur = V_b + static_cast<int64_t>(kv0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        #pragma unroll",
        "        for (int it = 0; it < KV_LOAD_ITERS; ++it) {",
        "            if (kv0 + ld_r0 + it * ROWS_PER_IT < KV_len) {",
        "                cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gK_cur + it * row_step);",
        "                cp_async_16B_u32(sV_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gV_cur + it * row_step);",
        "            } else {",
        "                cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, K_b, 0);",
        "                cp_async_16B_zfill_u32(sV_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, V_b, 0);",
        "            }",
        "        }",
        "    }",
        "    cp_async_commit();",
        "    cp_async_wait<0>();",
        "    __syncthreads();",
        "    // Precompute bank-conflict-free ldmatrix base addresses",
        "    uint32_t sK_ld_base[4], sV_ld_base[4];",
        "    uint32_t sK_trans_base[4], sQ_trans_base[4], sdO_trans_base[4];",
        "    const int k_mat = lane >> 3;",
        "    const int k_r_off = (k_mat >> 1) * 8 + (lane & 7);",
        "    const int k_c_off = k_mat & 1;",
        "    const int t_r_off = lane & 15;",
        "    const int t_c_off = lane >> 4;",
        "    #pragma unroll",
        "    for (int t4 = 0; t4 < 4; ++t4) {",
        "        sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + tc_fa_bwd_swz16(k_r_off, t4 * 2 + k_c_off)]);",
        "        sV_ld_base[t4] = cvta_shared_u32(&sV[k_r_off * D16 + tc_fa_bwd_swz16(k_r_off, t4 * 2 + k_c_off)]);",
        "        sK_trans_base[t4] = cvta_shared_u32(&sK[t_r_off * D16 + tc_fa_bwd_swz16(t_r_off, t4 * 2 + t_c_off)]);",
        "        sQ_trans_base[t4] = cvta_shared_u32(&sQ[t_r_off * D16 + tc_fa_bwd_swz16(t_r_off, t4 * 2 + t_c_off)]);",
        "        sdO_trans_base[t4] = cvta_shared_u32(&sdO[t_r_off * D16 + tc_fa_bwd_swz16(t_r_off, t4 * 2 + t_c_off)]);",
        "    }",
        "    const int pt_c = warp * 2 + k_c_off;",
        "    const uint32_t sP_t_base = cvta_shared_u32(&sP[k_r_off * KV_D16 + tc_fa_bwd_swz16(k_r_off, pt_c)]);",
        "    const uint32_t sdS_t_base = cvta_shared_u32(&sdS[k_r_off * KV_D16 + tc_fa_bwd_swz16(k_r_off, pt_c)]);",
        "    const int q_ld_row = warp * 16 + (lane & 15);",
        "    const int q_ld_hi = lane >> 4;",
        "    float rdK[D_N8][4];",
        "    float rdV[D_N8][4];",
        "    #pragma unroll",
        "    for (int d = 0; d < D_N8; ++d) {",
        "        rdK[d][0] = 0.0f; rdK[d][1] = 0.0f; rdK[d][2] = 0.0f; rdK[d][3] = 0.0f;",
        "        rdV[d][0] = 0.0f; rdV[d][1] = 0.0f; rdV[d][2] = 0.0f; rdV[d][3] = 0.0f;",
        "    }",
        *q_bounds_lines,
        "    for (int32_t q_tile = qt_beg; q_tile < qt_end; ++q_tile) {",
        "        const int32_t q0 = q_tile * BQ;",
        "        // Async load Q and dO tiles into SMEM",
        "        {",
        "            const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "            const uint16_t* gdO_cur = dO_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "            #pragma unroll",
        "            for (int it = 0; it < Q_LOAD_ITERS; ++it) {",
        "                if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) {",
        "                    cp_async_16B_u32(sQ_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * row_step);",
        "                    cp_async_16B_u32(sdO_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gdO_cur + it * row_step);",
        "                } else {",
        "                    cp_async_16B_zfill_u32(sQ_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0);",
        "                    cp_async_16B_zfill_u32(sdO_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, dO_b, 0);",
        "                }",
        "            }",
        "        }",
        "        cp_async_commit();",
        "        // Overlap fused D[i] = sum_d(dO[i,d] * O[i,d]) & LSE load while cp.async is in flight",
        "        #pragma unroll",
        "        for (int r_it = 0; r_it < 16; ++r_it) {",
        "            const int r_loc = warp * 16 + r_it;",
        "            const int32_t qg = q0 + r_loc;",
        "            float d_acc = 0.0f;",
        "            if (qg < Q_len) {",
        "                const uint16_t* o_row = O_b + static_cast<int64_t>(qg) * HEAD_DIM;",
        "                const uint16_t* do_row = dO_b + static_cast<int64_t>(qg) * HEAD_DIM;",
        "                #pragma unroll",
        f"                for (int u = 0; u < {d_iters_per_lane}; ++u) {{",
        "                    const int c = lane + u * 32;",
        "                    d_acc = fmaf(bf16_to_f32(do_row[c]), bf16_to_f32(o_row[c]), d_acc);",
        "                }",
        "            }",
        "            d_acc = tc_bwd_warp_sum(d_acc);",
        "            if (lane == 0) {",
        "                sD[r_loc] = d_acc;",
        "                sLSE[r_loc] = (qg < Q_len) ? LSE_b[qg] : -1.0e30f;",
        "            }",
        "        }",
        "        cp_async_wait<0>();",
        "        __syncthreads();",
        "        // Stage A: Per-warp Q-rows: S = Q @ K^T -> P, dP = dO @ V^T -> dS, dQ += dS @ K",
        "        {",
        "            uint32_t rQ[K_TILES][4];",
        "            #pragma unroll",
        "            for (int kt = 0; kt < K_TILES; ++kt) {",
        "                ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],",
        "                            &sQ[q_ld_row * D16 + tc_fa_bwd_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
        "            }",
        "            float rS[KV_N8][4];",
        "            tc_fa_bwd_qk_mma(rS, rQ, sK_ld_base);",
        "            const int r0_loc = warp * 16 + gid;",
        "            const int r1_loc = r0_loc + 8;",
        "            const int32_t qg0 = q0 + r0_loc;",
        "            const int32_t qg1 = q0 + r1_loc;",
        "            const float lse0 = sLSE[r0_loc];",
        "            const float lse1 = sLSE[r1_loc];",
        "            const float D0 = sD[r0_loc];",
        "            const float D1 = sD[r1_loc];",
        "            #pragma unroll",
        "            for (int n = 0; n < KV_N8; ++n) {",
        "                const int32_t kg_a = kv0 + n * 8 + tid4 * 2;",
        "                const int32_t kg_b = kg_a + 1;",
        *_emit_p_elem(0, "qg0", "kg_a", "lse0"),
        *_emit_p_elem(1, "qg0", "kg_b", "lse0"),
        *_emit_p_elem(2, "qg1", "kg_a", "lse1"),
        *_emit_p_elem(3, "qg1", "kg_b", "lse1"),
        "                reinterpret_cast<uint32_t*>(&sP[r0_loc * KV_D16 + tc_fa_bwd_swz16(r0_loc, n)])[tid4] = pack_bf16x2(p0, p1);",
        "                reinterpret_cast<uint32_t*>(&sP[r1_loc * KV_D16 + tc_fa_bwd_swz16(r1_loc, n)])[tid4] = pack_bf16x2(p2, p3);",
        "            }",
        "            uint32_t rdO[K_TILES][4];",
        "            #pragma unroll",
        "            for (int kt = 0; kt < K_TILES; ++kt) {",
        "                ldmatrix_x4(rdO[kt][0], rdO[kt][1], rdO[kt][2], rdO[kt][3],",
        "                            &sdO[q_ld_row * D16 + tc_fa_bwd_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
        "            }",
        "            float rdP[KV_N8][4];",
        "            tc_fa_bwd_qk_mma(rdP, rdO, sV_ld_base);",
        "            uint32_t r_ds[KV_K16][4];",
        "            #pragma unroll",
        "            for (int ks = 0; ks < KV_K16; ++ks) {",
        "                const int n0 = 2 * ks;",
        "                const int n1 = 2 * ks + 1;",
        "                const float ds00 = rS[n0][0] * (rdP[n0][0] - D0);",
        "                const float ds01 = rS[n0][1] * (rdP[n0][1] - D0);",
        "                const float ds02 = rS[n0][2] * (rdP[n0][2] - D1);",
        "                const float ds03 = rS[n0][3] * (rdP[n0][3] - D1);",
        "                const float ds10 = rS[n1][0] * (rdP[n1][0] - D0);",
        "                const float ds11 = rS[n1][1] * (rdP[n1][1] - D0);",
        "                const float ds12 = rS[n1][2] * (rdP[n1][2] - D1);",
        "                const float ds13 = rS[n1][3] * (rdP[n1][3] - D1);",
        "                const uint32_t pk00 = pack_bf16x2(ds00, ds01);",
        "                const uint32_t pk02 = pack_bf16x2(ds02, ds03);",
        "                const uint32_t pk10 = pack_bf16x2(ds10, ds11);",
        "                const uint32_t pk12 = pack_bf16x2(ds12, ds13);",
        "                r_ds[ks][0] = pk00;",
        "                r_ds[ks][1] = pk02;",
        "                r_ds[ks][2] = pk10;",
        "                r_ds[ks][3] = pk12;",
        "                reinterpret_cast<uint32_t*>(&sdS[r0_loc * KV_D16 + tc_fa_bwd_swz16(r0_loc, n0)])[tid4] = pk00;",
        "                reinterpret_cast<uint32_t*>(&sdS[r1_loc * KV_D16 + tc_fa_bwd_swz16(r1_loc, n0)])[tid4] = pk02;",
        "                reinterpret_cast<uint32_t*>(&sdS[r0_loc * KV_D16 + tc_fa_bwd_swz16(r0_loc, n1)])[tid4] = pk10;",
        "                reinterpret_cast<uint32_t*>(&sdS[r1_loc * KV_D16 + tc_fa_bwd_swz16(r1_loc, n1)])[tid4] = pk12;",
        "            }",
        "            float rdQ[D_N8][4];",
        "            tc_fa_bwd_dq_mma(rdQ, r_ds, sK_trans_base);",
        "            if (qg0 < Q_len) {",
        "                float* dq_row0 = dQ_b + static_cast<int64_t>(qg0) * HEAD_DIM;",
        "                #pragma unroll",
        "                for (int d = 0; d < D_N8; ++d) {",
        "                    const int c0 = d * 8 + tid4 * 2;",
        f"                    atomicAdd(dq_row0 + c0, rdQ[d][0] * {scale_lit});",
        f"                    atomicAdd(dq_row0 + c0 + 1, rdQ[d][1] * {scale_lit});",
        "                }",
        "            }",
        "            if (qg1 < Q_len) {",
        "                float* dq_row1 = dQ_b + static_cast<int64_t>(qg1) * HEAD_DIM;",
        "                #pragma unroll",
        "                for (int d = 0; d < D_N8; ++d) {",
        "                    const int c0 = d * 8 + tid4 * 2;",
        f"                    atomicAdd(dq_row1 + c0, rdQ[d][2] * {scale_lit});",
        f"                    atomicAdd(dq_row1 + c0 + 1, rdQ[d][3] * {scale_lit});",
        "                }",
        "            }",
        "        }",
        "        __syncthreads();",
        "        // Stage B: Per-warp KV-rows: dV += P^T @ dO, dK += dS^T @ Q",
        "        tc_fa_bwd_dkv_mma(rdV, sP_t_base, sdO_trans_base);",
        "        tc_fa_bwd_dkv_mma(rdK, sdS_t_base, sQ_trans_base);",
        "        __syncthreads();",
        "    }",
        "    // Store final dK and dV directly from registers (zero atomics!)",
        "    const int32_t kvg0 = kv0 + warp * 16 + gid;",
        "    const int32_t kvg1 = kvg0 + 8;",
        "    if (kvg0 < KV_len) {",
        "        float* dk_row0 = dK_b + static_cast<int64_t>(kvg0) * HEAD_DIM;",
        "        float* dv_row0 = dV_b + static_cast<int64_t>(kvg0) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int c0 = d * 8 + tid4 * 2;",
        f"            dk_row0[c0] = rdK[d][0] * {scale_lit};",
        f"            dk_row0[c0 + 1] = rdK[d][1] * {scale_lit};",
        "            dv_row0[c0] = rdV[d][0];",
        "            dv_row0[c0 + 1] = rdV[d][1];",
        "        }",
        "    }",
        "    if (kvg1 < KV_len) {",
        "        float* dk_row1 = dK_b + static_cast<int64_t>(kvg1) * HEAD_DIM;",
        "        float* dv_row1 = dV_b + static_cast<int64_t>(kvg1) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int c0 = d * 8 + tid4 * 2;",
        f"            dk_row1[c0] = rdK[d][2] * {scale_lit};",
        f"            dk_row1[c0 + 1] = rdK[d][3] * {scale_lit};",
        "            dv_row1[c0] = rdV[d][2];",
        "            dv_row1[c0 + 1] = rdV[d][3];",
        "        }",
        "    }",
        "}",
    ]

    cuda_source = "\n".join(body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    feats = [
        "mma.sync.m16n8k16.bf16.fa_bwd_5gemm",
        "ldmatrix.m8n8.x4",
        "ldmatrix.m8n8.x4.trans",
        "fused_D_dot",
        bwd_swz_tag,
        f"head_dim={eff_hd}",
        f"tile={bq}x{bkv}",
    ]
    if eff_causal:
        feats.append(f"causal(diag={eff_diag})")
    if has_window:
        feats.append(f"window({eff_window})")
    if has_softcap:
        feats.append(f"softcap_deriv({eff_softcap:g})")

    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=sha,
        kernel_kind="tc_fa_bwd",
        tile_config=(
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", eff_hd),
            ("causal", eff_causal),
            ("causal_diag", eff_diag),
            ("window_size", eff_window),
            ("softcap", eff_softcap),
            ("scale", eff_scale),
        ),
        epilogue_ops=(),
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(feats),
    )


# ---------------------------------------------------------------------------
# 2c. Composable SM120 Tensor-Core Paged FlashAttention (block_tables + seq_lens)
# ---------------------------------------------------------------------------


def lower_tc_paged_fa_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    bq: int = 64,
    bkv: int = 64,
    head_dim: int | None = None,
    page_size: int | None = None,
    num_q_heads: int | None = None,
    num_kv_heads: int | None = None,
    causal: bool | None = None,
    softcap: float | None = None,
    window_size: int | None = None,
    scale: float | None = None,
    causal_diag: int | None = None,
    save_lse: bool | None = None,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    """Lower Paged-KV FlashAttention (``IndirectTileDomain(mode='paged_kv')``) to SM120 TC CUDA.

    Indexes ``block_tables[batch_seqs, max_pages]`` and ``seq_lens[batch_seqs]`` directly
    during double-buffered ``cp.async`` K/V staging into XOR-swizzled SMEM, then executes
    BOTH ``S = Q @ K^T`` and ``O += P @ V`` on SM120 Tensor Cores
    (``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``) with exact base-2 online
    softmax and GQA/MHA support.

    Physical KV cache layout: ``[num_blocks, num_kv_heads, page_size, head_dim]`` BF16.
    Query / Output layout: ``[batch_seqs, num_q_heads, Q_len, head_dim]`` BF16.
    """
    if bq != 64:
        raise ValueError(f"bq must be 64 (4 warps x 16 Q-rows), got bq={bq}")
    if bkv not in (32, 64):
        raise ValueError(f"bkv must be in {{32, 64}}, got bkv={bkv}")

    ir_hd = 64
    ir_page_size = 16
    ir_hq = 1
    ir_hkv = 1
    ir_causal = True
    ir_window = 0
    ir_softcap = 0.0
    ir_scale: float | None = None
    ir_save_lse = False

    if prog is not None:
        meta = dict(prog.metadata)
        ep_pd = dict(prog.epilogue.params)
        if "D_k" in meta:
            ir_hd = int(meta["D_k"])
        elif prog.inputs:
            ir_hd = int(prog.inputs[0].shape[-1])
        if prog.indirect_domain is not None and prog.indirect_domain.page_size > 0:
            ir_page_size = int(prog.indirect_domain.page_size)
        elif "page_size" in meta:
            ir_page_size = int(meta["page_size"])
        ir_hq = int(meta.get("num_q_heads", 1))
        ir_hkv = int(meta.get("num_kv_heads", ir_hq))
        score_node = next(
            (n for n in prog.fold.body if isinstance(n, MapCoordNode)), None
        )
        if score_node is not None:
            g_causal, _, g_win = _extract_guard_bounds(score_node.guard)
            sm_pd = dict(score_node.params)
            ir_causal = bool(sm_pd.get("causal", g_causal))
            ir_window = int(sm_pd.get("window_size", g_win))
            ir_softcap = float(sm_pd.get("softcap", meta.get("softcap", 0.0)))
            if "scale" in sm_pd:
                ir_scale = float(sm_pd["scale"])
        else:
            ir_causal = bool(meta.get("causal", True))
            ir_window = int(meta.get("window_size", 0))
            ir_softcap = float(meta.get("softcap", 0.0))
        ir_save_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", False)))

    eff_hd = int(ir_hd if head_dim is None else head_dim)
    if eff_hd not in (64, 128):
        raise ValueError(f"head_dim must be in {{64, 128}}, got head_dim={eff_hd}")
    eff_page_size = int(ir_page_size if page_size is None else page_size)
    if eff_page_size < 1:
        raise ValueError(f"page_size must be >= 1, got page_size={eff_page_size}")
    eff_hq = max(1, int(ir_hq if num_q_heads is None else num_q_heads))
    eff_hkv = max(1, int(ir_hkv if num_kv_heads is None else num_kv_heads))
    if eff_hq % eff_hkv != 0:
        raise ValueError(f"num_q_heads ({eff_hq}) must be divisible by num_kv_heads ({eff_hkv})")
    gqa_ratio = eff_hq // eff_hkv

    eff_causal = bool(ir_causal if causal is None else causal)
    eff_window = int(ir_window if window_size is None else window_size)
    eff_softcap = float(ir_softcap if softcap is None else softcap)
    eff_scale = float(
        (1.0 / math.sqrt(eff_hd))
        if (scale is None and ir_scale is None)
        else (ir_scale if scale is None else scale)
    )
    eff_save_lse = bool(ir_save_lse if save_lse is None else save_lse)
    has_softcap = eff_softcap > 0.0
    has_window = eff_window > 0

    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=True
    )
    has_ep = bool(ep_fn_lines)

    d16 = eff_hd // 8
    k_tiles = eff_hd // 16
    d_n8 = eff_hd // 8
    kv_n8 = bkv // 8
    kv_k16 = bkv // 16
    rows_per_it = 128 // d16
    load_iters = bkv // rows_per_it
    smem_it_bytes = rows_per_it * d16 * 16
    row16_bytes = 16 * d16 * 16
    smem_bytes = 2 * bkv * d16 * 16

    log2e = 1.4426950408889634074
    ln2 = 0.6931471805599453094
    scale_l2 = eff_scale * log2e

    tag_parts = [f"d{eff_hd}", f"p{eff_page_size}", f"hq{eff_hq}hkv{eff_hkv}", f"q{bq}kv{bkv}"]
    if eff_causal:
        tag_parts.append("causal")
    if has_window:
        tag_parts.append(f"win{eff_window}")
    if has_softcap:
        tag_parts.append(f"cap{eff_softcap:g}".replace(".", "p"))
    if eff_save_lse:
        tag_parts.append("lse")
    if eff_eps:
        tag_parts.append("_".join(op.kind for op in eff_eps))

    base_name = prog.name if prog is not None else "paged_fa"
    kname = _sanitize_ident(
        kernel_name or f"sm120_tc_paged_fa_{base_name}_{'_'.join(tag_parts)}"
    )

    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"),
        ("const uint16_t* __restrict__ K_cache", "K_cache", "ptr"),
        ("const uint16_t* __restrict__ V_cache", "V_cache", "ptr"),
        ("const int32_t* __restrict__ block_tables", "block_tables", "ptr"),
        ("const int32_t* __restrict__ seq_lens", "seq_lens", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"),
    ]
    if eff_save_lse:
        params.append(("float* __restrict__ LSE", "LSE", "ptr"))
    params.extend(
        [
            ("int32_t batch_seqs", "batch_seqs", "i32"),
            ("int32_t Q_len", "Q_len", "i32"),
            ("int32_t max_pages", "max_pages", "i32"),
        ]
    )
    params.extend(ep_params)
    sig_params = ",\n    ".join(p[0] for p in params)

    diag_expr = (
        f"{int(causal_diag)}"
        if causal_diag is not None
        else "((KV_len >= Q_len) ? (KV_len - Q_len + 1) : 1)"
    )

    bounds_lines: list[str] = [
        f"    const int32_t dyn_diag = {diag_expr};",
        "    (void)dyn_diag;",
        "    int32_t k_beg = 0;",
        "    int32_t k_end = KV_len;",
    ]
    if eff_causal:
        bounds_lines.extend(
            [
                f"    const int32_t c_end = q0 + {bq - 1} + dyn_diag;",
                "    if (c_end < k_end) k_end = (c_end > 0) ? c_end : 0;",
            ]
        )
    if has_window:
        bounds_lines.extend(
            [
                f"    const int32_t w_lo = q0 - {eff_window - 1};",
                "    if (w_lo > k_beg) k_beg = w_lo;",
            ]
        )
        if not eff_causal:
            bounds_lines.extend(
                [
                    f"    const int32_t w_hi = q0 + {bq - 1 + eff_window};",
                    "    if (w_hi < k_end) k_end = w_hi;",
                ]
            )
    bounds_lines.extend(
        [
            f"    const int32_t t_beg = k_beg / {bkv};",
            f"    const int32_t t_end = (k_end + {bkv - 1}) / {bkv};",
        ]
    )

    def _emit_paged_softmax_step() -> list[str]:
        lines: list[str] = [
            "        float rm0 = -1.0e30f, rm1 = -1.0e30f;",
            "        #pragma unroll",
            f"        for (int n = 0; n < {kv_n8}; ++n) {{",
            "            const int32_t kg_a = k0 + n * 8 + tid4 * 2;",
            "            const int32_t kg_b = kg_a + 1;",
        ]

        def _logit_expr(s_expr: str, q_expr: str, k_expr: str) -> str:
            if has_softcap:
                cap_l2_lit = _fmt_f32(eff_softcap * log2e)
                scale_inv_cap_lit = _fmt_f32(eff_scale / eff_softcap)
                val_expr = f"(tanhf({s_expr} * {scale_inv_cap_lit}) * {cap_l2_lit})"
            else:
                val_expr = f"({s_expr} * {_fmt_f32(scale_l2)})"
            conds = [f"{k_expr} >= KV_len"]
            if eff_causal:
                conds.append(f"{k_expr} >= {q_expr} + dyn_diag")
            if has_window:
                conds.append(f"{q_expr} - {k_expr} >= {eff_window}")
                if not eff_causal:
                    conds.append(f"{k_expr} - {q_expr} >= {eff_window}")
            return f"(({' || '.join(conds)}) ? -1.0e30f : {val_expr})"

        lines.extend(
            [
                f"            sp.s[n][0] = {_logit_expr('sp.s[n][0]', 'qg0', 'kg_a')};",
                f"            sp.s[n][1] = {_logit_expr('sp.s[n][1]', 'qg0', 'kg_b')};",
                f"            sp.s[n][2] = {_logit_expr('sp.s[n][2]', 'qg1', 'kg_a')};",
                f"            sp.s[n][3] = {_logit_expr('sp.s[n][3]', 'qg1', 'kg_b')};",
                "            rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));",
                "            rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));",
                "        }",
                *_emit_xor_reduce_stmts("rm0", "max", _SM120_QUAD_XOR_MASKS),
                *_emit_xor_reduce_stmts("rm1", "max", _SM120_QUAD_XOR_MASKS),
                "        if (rm0 > -1.0e20f) {",
                "            if (m0 <= -1.0e20f) {",
                "                m0 = rm0;",
                "            } else if (rm0 > m0) {",
                "                const float a0 = exp2f(m0 - rm0);",
                "                l0 *= a0;",
                "                #pragma unroll",
                f"                for (int d = 0; d < {d_n8}; ++d) {{ rO[d][0] *= a0; rO[d][1] *= a0; }}",
                "                m0 = rm0;",
                "            }",
                "        }",
                "        if (rm1 > -1.0e20f) {",
                "            if (m1 <= -1.0e20f) {",
                "                m1 = rm1;",
                "            } else if (rm1 > m1) {",
                "                const float a1 = exp2f(m1 - rm1);",
                "                l1 *= a1;",
                "                #pragma unroll",
                f"                for (int d = 0; d < {d_n8}; ++d) {{ rO[d][2] *= a1; rO[d][3] *= a1; }}",
                "                m1 = rm1;",
                "            }",
                "        }",
                "        float rs0 = 0.0f, rs1 = 0.0f;",
                "        #pragma unroll",
                f"        for (int ks = 0; ks < {kv_k16}; ++ks) {{",
                "            const int n0 = 2 * ks, n1 = 2 * ks + 1;",
                "            const float p00 = (sp.s[n0][0] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][0] - m0);",
                "            const float p01 = (sp.s[n0][1] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][1] - m0);",
                "            const float p02 = (sp.s[n0][2] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][2] - m1);",
                "            const float p03 = (sp.s[n0][3] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][3] - m1);",
                "            const float p10 = (sp.s[n1][0] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][0] - m0);",
                "            const float p11 = (sp.s[n1][1] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][1] - m0);",
                "            const float p12 = (sp.s[n1][2] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][2] - m1);",
                "            const float p13 = (sp.s[n1][3] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][3] - m1);",
                "            rs0 += (p00 + p01) + (p10 + p11);",
                "            rs1 += (p02 + p03) + (p12 + p13);",
                "            sp.p[ks][0] = pack_bf16x2(p00, p01);",
                "            sp.p[ks][1] = pack_bf16x2(p02, p03);",
                "            sp.p[ks][2] = pack_bf16x2(p10, p11);",
                "            sp.p[ks][3] = pack_bf16x2(p12, p13);",
                "        }",
                *_emit_xor_reduce_stmts("rs0", "sum", _SM120_QUAD_XOR_MASKS),
                *_emit_xor_reduce_stmts("rs1", "sum", _SM120_QUAD_XOR_MASKS),
                "        l0 += rs0;",
                "        l1 += rs1;",
            ]
        )
        return lines

    def _fa_ep(v_expr: str, col_expr: str, idx_expr: str) -> str:
        if not has_ep:
            return v_expr
        return f"apply_tc_epilogue({v_expr}, {col_expr}, {idx_expr}{ep_call_suffix})"

    lse_store_0: list[str] = []
    lse_store_1: list[str] = []
    if eff_save_lse:
        lse_store_0 = [
            "        if (LSE != nullptr && tid4 == 0) {",
            f"            LSE[static_cast<int64_t>(b_flat) * Q_len + qg0] = (l0 > 0.0f) ? (m0 * {_fmt_f32(ln2)} + logf(l0)) : -__uint_as_float(0x7F800000U);",
            "        }",
        ]
        lse_store_1 = [
            "        if (LSE != nullptr && tid4 == 0) {",
            f"            LSE[static_cast<int64_t>(b_flat) * Q_len + qg1] = (l1 > 0.0f) ? (m1 * {_fmt_f32(ln2)} + logf(l1)) : -__uint_as_float(0x7F800000U);",
            "        }",
        ]

    pfa_smem_layout = _make_smem_layout_morphism(bkv, eff_hd, elem_bytes=2)
    pfa_swz_fn_decl, pfa_swz_tag = _emit_smem_swizzle_fn(
        "tc_pfa_swz16", pfa_smem_layout
    )

    body_lines = [
        _TC_NVRTC_PRELUDE,
        pfa_swz_fn_decl,
        *ep_fn_lines,
        "__device__ __forceinline__ void tc_pfa_qk_mma(",
        f"    float (&s)[{kv_n8}][4], const uint32_t (&rQ)[{k_tiles}][4], const uint32_t (&sK_ld_base)[4]) {{",
        f"    constexpr int NP_CNT = {kv_n8 // 2};",
        f"    constexpr int QK_STEPS = {k_tiles * (kv_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_u32(b0, b1, b2, b3, sK_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < QK_STEPS; ++step) {",
        "        const int kt = step / NP_CNT;",
        "        const int np = step - kt * NP_CNT;",
        "        if (step + 1 < QK_STEPS) {",
        "            const int nkt = (step + 1) / NP_CNT;",
        "            const int nnp = (step + 1) - nkt * NP_CNT;",
        "            ldmatrix_x4_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sK_ld_base[nkt & 3] + static_cast<uint32_t>((nkt >> 2) * 128U + nnp * ROW16_BYTES));",
        "        }",
        "        if (kt == 0) {",
        "            mma_bf16_m16n8k16_zero(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                                   rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b0, b1);",
        "            mma_bf16_m16n8k16_zero(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                                   rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b2, b3);",
        "        } else {",
        "            mma_bf16_m16n8k16(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                              rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);",
        "            mma_bf16_m16n8k16(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                              rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);",
        "        }",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        "__device__ __forceinline__ void tc_pfa_pv_mma(",
        f"    float (&rO)[{d_n8}][4], const uint32_t (&p)[{kv_k16}][4], const uint32_t (&sV_ld_base)[4]) {{",
        f"    constexpr int DP_CNT = {d_n8 // 2};",
        f"    constexpr int PV_STEPS = {kv_k16 * (d_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_trans_u32(b0, b1, b2, b3, sV_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < PV_STEPS; ++step) {",
        "        const int ks = step / DP_CNT;",
        "        const int dp = step - ks * DP_CNT;",
        "        if (step + 1 < PV_STEPS) {",
        "            const int nks = (step + 1) / DP_CNT;",
        "            const int ndp = (step + 1) - nks * DP_CNT;",
        "            ldmatrix_x4_trans_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sV_ld_base[ndp & 3] + static_cast<uint32_t>((ndp >> 2) * 128U + nks * ROW16_BYTES));",
        "        }",
        "        mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],",
        "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b0, b1);",
        "        mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],",
        "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b2, b3);",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        'extern "C" __global__ void __launch_bounds__(128)',
        f"{kname}(",
        f"    {sig_params}) {{",
        f"    constexpr int BQ = {bq};",
        f"    constexpr int BKV = {bkv};",
        f"    constexpr int HEAD_DIM = {eff_hd};",
        f"    constexpr int PAGE_SIZE = {eff_page_size};",
        f"    constexpr int NUM_Q_HEADS = {eff_hq};",
        f"    constexpr int NUM_KV_HEADS = {eff_hkv};",
        f"    constexpr int GQA_RATIO = {gqa_ratio};",
        f"    constexpr int D16 = {d16};",
        f"    constexpr int K_TILES = {k_tiles};",
        f"    constexpr int D_N8 = {d_n8};",
        f"    constexpr int KV_N8 = {kv_n8};",
        f"    constexpr int KV_K16 = {kv_k16};",
        f"    constexpr int ROWS_PER_IT = {rows_per_it};",
        f"    constexpr int LOAD_ITERS = {load_iters};",
        f"    constexpr uint32_t SMEM_IT_BYTES = {smem_it_bytes}U;",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sK = smem_raw;",
        "    u128_t* sV = smem_raw + BKV * D16;",
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ;",
        "    const int32_t b_flat = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t b_seq = b_flat / NUM_Q_HEADS;",
        "    const int32_t h_q = b_flat - b_seq * NUM_Q_HEADS;",
        "    const int32_t h_kv = h_q / GQA_RATIO;",
        "    if (b_seq >= batch_seqs || q0 >= Q_len) return;",
        "    const int32_t KV_len = seq_lens[b_seq];",
        "    const int32_t* bt = block_tables + static_cast<int64_t>(b_seq) * max_pages;",
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const int32_t qg0 = q0 + warp * 16 + gid;",
        "    const int32_t qg1 = qg0 + 8;",
        "    const bool warp_active = (q0 + warp * 16 < Q_len);",
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b_flat) * Q_len * HEAD_DIM;",
        "    uint16_t* O_b = O + static_cast<int64_t>(b_flat) * Q_len * HEAD_DIM;",
        "    const int ld_r0 = tid / D16;",
        "    const int ld_c16 = tid - ld_r0 * D16;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_pfa_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_pfa_swz16(ld_r0, ld_c16)]);",
        "    const int64_t q_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    auto load_paged_kv = [&](uint32_t smem_base, const uint16_t* cache_ptr, int32_t k_start) {",
        "        #pragma unroll",
        "        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            const int32_t k_row = k_start + ld_r0 + it * ROWS_PER_IT;",
        "            if (k_row < KV_len) {",
        "                const int32_t page_idx = k_row / PAGE_SIZE;",
        "                const int32_t page_off = k_row - page_idx * PAGE_SIZE;",
        "                const int32_t phys_blk = bt[page_idx];",
        "                const int64_t phys_row = (static_cast<int64_t>(phys_blk) * NUM_KV_HEADS + h_kv) * PAGE_SIZE + page_off;",
        "                cp_async_16B_u32(",
        "                    smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES,",
        "                    cache_ptr + phys_row * HEAD_DIM + ld_c16 * 8);",
        "            } else {",
        "                cp_async_16B_zfill_u32(",
        "                    smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES,",
        "                    cache_ptr, 0);",
        "            }",
        "        }",
        "    };",
        "    // Stage Q into sK and hold permanently in rQ[K_TILES][4]",
        "    {",
        "        const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        constexpr int Q_LOAD_ITERS = BQ / ROWS_PER_IT;",
        "        #pragma unroll",
        "        for (int it = 0; it < Q_LOAD_ITERS; ++it) {",
        "            if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) {",
        "                cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * q_row_step);",
        "            } else {",
        "                cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0);",
        "            }",
        "        }",
        "    }",
        "    cp_async_commit();",
        "    cp_async_wait<0>();",
        "    __syncthreads();",
        "    uint32_t rQ[K_TILES][4];",
        "    const int q_ld_row = warp * 16 + (lane & 15);",
        "    const int q_ld_hi = lane >> 4;",
        "    if (warp_active) {",
        "        #pragma unroll",
        "        for (int kt = 0; kt < K_TILES; ++kt) {",
        "            ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],",
        "                        &sK[q_ld_row * D16 + tc_pfa_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
        "        }",
        "    }",
        "    __syncthreads();",
        "    float rO[D_N8][4];",
        "    #pragma unroll",
        "    for (int d = 0; d < D_N8; ++d) {",
        "        rO[d][0] = 0.0f; rO[d][1] = 0.0f; rO[d][2] = 0.0f; rO[d][3] = 0.0f;",
        "    }",
        "    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;",
        *bounds_lines,
        "    if (t_beg < t_end) {",
        "        uint32_t sK_ld_base[4], sV_ld_base[4];",
        "        const int k_mat = lane >> 3;",
        "        const int k_r_off = (k_mat >> 1) * 8 + (lane & 7);",
        "        const int k_c_off = k_mat & 1;",
        "        const int v_r_off = lane & 15;",
        "        const int v_c_off = lane >> 4;",
        "        #pragma unroll",
        "        for (int t4 = 0; t4 < 4; ++t4) {",
        "            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + tc_pfa_swz16(k_r_off, t4 * 2 + k_c_off)]);",
        "            sV_ld_base[t4] = cvta_shared_u32(&sV[v_r_off * D16 + tc_pfa_swz16(v_r_off, t4 * 2 + v_c_off)]);",
        "        }",
        "        load_paged_kv(sK_base_u32, K_cache, t_beg * BKV);",
        "        cp_async_commit();",
        "        for (int32_t tile = t_beg; tile < t_end; ++tile) {",
        "            const int32_t k0 = tile * BKV;",
        "            cp_async_wait<0>();",
        "            __syncthreads();",
        "            load_paged_kv(sV_base_u32, V_cache, k0);",
        "            cp_async_commit();",
        "            union { float s[KV_N8][4]; uint32_t p[KV_K16][4]; } sp;",
        "            if (warp_active) {",
        "                tc_pfa_qk_mma(sp.s, rQ, sK_ld_base);",
        *_emit_paged_softmax_step(),
        "            }",
        "            cp_async_wait<0>();",
        "            __syncthreads();",
        "            if (tile + 1 < t_end) {",
        "                load_paged_kv(sK_base_u32, K_cache, (tile + 1) * BKV);",
        "                cp_async_commit();",
        "            }",
        "            if (warp_active) {",
        "                tc_pfa_pv_mma(rO, sp.p, sV_ld_base);",
        "            }",
        "        }",
        "    }",
        "    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;",
        "    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;",
        "    if (qg0 < Q_len) {",
        "        const int64_t row_off0 = (static_cast<int64_t>(b_flat) * Q_len + qg0) * HEAD_DIM;",
        "        uint16_t* row_o0 = O_b + static_cast<int64_t>(qg0) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int32_t c0 = d * 8 + tid4 * 2;",
        f"            const float v0 = {_fa_ep('rO[d][0] * inv_l0', 'c0', 'row_off0 + c0')};",
        f"            const float v1 = {_fa_ep('rO[d][1] * inv_l0', 'c0 + 1', 'row_off0 + c0 + 1')};",
        "            *reinterpret_cast<uint32_t*>(row_o0 + c0) = pack_bf16x2(v0, v1);",
        "        }",
        *lse_store_0,
        "    }",
        "    if (qg1 < Q_len) {",
        "        const int64_t row_off1 = (static_cast<int64_t>(b_flat) * Q_len + qg1) * HEAD_DIM;",
        "        uint16_t* row_o1 = O_b + static_cast<int64_t>(qg1) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int32_t c0 = d * 8 + tid4 * 2;",
        f"            const float v0 = {_fa_ep('rO[d][2] * inv_l1', 'c0', 'row_off1 + c0')};",
        f"            const float v1 = {_fa_ep('rO[d][3] * inv_l1', 'c0 + 1', 'row_off1 + c0 + 1')};",
        "            *reinterpret_cast<uint32_t*>(row_o1 + c0) = pack_bf16x2(v0, v1);",
        "        }",
        *lse_store_1,
        "    }",
        "}",
    ]

    cuda_source = "\n".join(body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    feats = [
        "mma.sync.m16n8k16.bf16.paged_qk",
        "mma.sync.m16n8k16.bf16.paged_pv",
        "indirect:paged_kv",
        "ldmatrix.m8n8.x4",
        "ldmatrix.m8n8.x4.trans",
        "cp.async.paged_kv_double_buf",
        pfa_swz_tag,
        f"head_dim={eff_hd}",
        f"page_size={eff_page_size}",
        f"gqa={eff_hq}:{eff_hkv}",
        f"tile={bq}x{bkv}",
    ]
    if eff_causal:
        feats.append("causal")
    if has_window:
        feats.append(f"window({eff_window})")
    if has_softcap:
        feats.append(f"softcap({eff_softcap:g})")
    if eff_save_lse:
        feats.append("save_lse")
    feats.extend(ep_feats)

    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=sha,
        kernel_kind="tc_paged_fa",
        tile_config=(
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", eff_hd),
            ("page_size", eff_page_size),
            ("num_q_heads", eff_hq),
            ("num_kv_heads", eff_hkv),
            ("causal", eff_causal),
            ("window_size", eff_window),
            ("softcap", eff_softcap),
            ("scale", eff_scale),
            ("save_lse", eff_save_lse),
        ),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(feats),
    )


# ---------------------------------------------------------------------------
# 2d. 2-Stage Split-K Tensor-Core BF16 GEMM (C0_ADD + Deferred Epilogue)
# ---------------------------------------------------------------------------


def lower_tc_splitk_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    split_k: int = 4,
    bm: int = 64,
    bn: int = 64,
    bk: int = 32,
    stages: int = 2,
    epilogue_ops: Sequence[Any] = (),
    out_bf16: bool | None = None,
    kernel_name: str | None = None,
) -> tuple[Sm120TcKernelSource, Sm120TcKernelSource]:
    """Lower a 2-stage Split-K SM120 Tensor-Core BF16 GEMM (``C0_ADD`` + deferred epilogue).

    Returns ``(stage1_partial_src, stage2_reduce_epilogue_src)``:
      - Stage 1 runs ``grid=(ceil(N/BN), ceil(M/BM), batch * split_k)`` Tensor-Core
        ``mma.sync.m16n8k16`` over K-slices and writes FP32 partials
        ``Partial[batch, split_k, M, N]`` (``[split_k, M, N]`` when ``batch=1``)
        with **deferred epilogue**.
      - Stage 2 reduces ``Partial`` across ``split_k`` via ``C0_ADD`` and applies the
        exact composed epilogue (``bias``, ``scale``, ``softcap``, ``silu``, ``gelu``,
        ``relu``, ``residual_add``) -> BF16 or FP32 ``O[batch, M, N]``.
    """
    eff_sk = int(split_k)
    if eff_sk < 1:
        raise ValueError(f"split_k must be >= 1, got split_k={split_k}")
    if bm not in (64, 128) or bn not in (64, 128):
        raise ValueError(f"bm and bn must be in {{64, 128}}, got bm={bm}, bn={bn}")
    if bk not in (32, 64):
        raise ValueError(f"bk must be in {{32, 64}}, got bk={bk}")
    if stages < 2 or stages > 4:
        raise ValueError(f"stages must be in [2, 4], got stages={stages}")

    if prog is not None:
        type_check_program(prog)
        if out_bf16 is None:
            o_atom = (
                prog.epilogue.out_type.primary_atom
                if prog.epilogue.out_type is not None
                else TensorAtom.BF16
            )
            out_bf16 = o_atom == TensorAtom.BF16
    elif out_bf16 is None:
        out_bf16 = True

    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=out_bf16
    )
    has_ep = bool(ep_fn_lines)

    if bm >= 128 and bn >= 128:
        warps_m, warps_n = 4, 2
    elif bm >= 128:
        warps_m, warps_n = 4, 1
    else:
        warps_m, warps_n = 2, 2
    threads = warps_m * warps_n * 32
    warp_m16 = (bm // warps_m) // 16
    warp_n16 = (bn // warps_n) // 16
    bk_v4 = bk // 8
    k_steps = bk // 16
    stage_a_v4 = bm * bk_v4
    stage_b_v4 = bn * bk_v4
    smem_bytes = stages * (stage_a_v4 + stage_b_v4) * 16

    smem_layout = _make_smem_layout_morphism(bm, bk, elem_bytes=2)
    swz_fn_decl, swz_tag = _emit_smem_swizzle_fn("tc_sk_swz", smem_layout)

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    base_name = prog.name if prog is not None else "gemm"
    kbase = _sanitize_ident(
        kernel_name or f"sm120_tc_splitk{eff_sk}_{base_name}_{bm}x{bn}x{bk}_s{stages}_{ep_sig}"
    )
    s1_name = _sanitize_ident(f"{kbase}_s1_partial")
    s2_name = _sanitize_ident(f"{kbase}_s2_reduce")

    s1_params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ A", "A", "ptr"),
        ("const uint16_t* __restrict__ B", "B", "ptr"),
        ("float* __restrict__ Partial", "Partial", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
    ]
    s1_sig = ",\n    ".join(p[0] for p in s1_params)

    if stages == 2:
        loop_wait_lines = [
            "        cp_async_wait<0>();",
            "        __syncthreads();",
        ]
    else:
        wait_rem = stages - 2
        loop_wait_lines = [
            f"        if (kt_rel + {stages - 1} < slice_tiles) {{",
            f"            cp_async_wait<{wait_rem}>();",
            "        } else {",
            "            cp_async_wait<0>();",
            "        }",
            "        __syncthreads();",
        ]

    s1_lines = [
        _TC_NVRTC_PRELUDE,
        swz_fn_decl,
        f"__device__ __forceinline__ void tc_sk_load_tile_bf16_{bm}_{bk}(",
        "    u128_t* __restrict__ smem, const uint16_t* __restrict__ src,",
        "    int32_t max_rows, int32_t K, int32_t r0, int32_t k0, int tid, int rows) {",
        f"    constexpr int BK_V4 = {bk_v4};",
        f"    constexpr int THREADS = {threads};",
        "    const bool fast = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);",
        "    const int total_v4 = rows * BK_V4;",
        "    #pragma unroll",
        "    for (int idx = tid; idx < total_v4; idx += THREADS) {",
        "        const int r = idx / BK_V4;",
        "        const int c16 = idx - r * BK_V4;",
        "        const int32_t rg = r0 + r;",
        "        const int32_t kg = k0 + c16 * 8;",
        "        u128_t* dst = &smem[r * BK_V4 + tc_sk_swz(r, c16)];",
        "        if (fast && rg < max_rows && kg + 7 < K) {",
        "            cp_async_16B(dst, src + static_cast<int64_t>(rg) * K + kg);",
        "        } else if (rg >= max_rows || kg >= K) {",
        "            cp_async_16B_zfill_u32(cvta_shared_u32(dst), src, 0);",
        "        } else {",
        "            uint16_t tmp[8];",
        "            #pragma unroll",
        "            for (int u = 0; u < 8; ++u) {",
        "                tmp[u] = (kg + u < K) ? src[static_cast<int64_t>(rg) * K + kg + u] : 0U;",
        "            }",
        "            *dst = *reinterpret_cast<const u128_t*>(tmp);",
        "        }",
        "    }",
        "}",
        f'extern "C" __global__ void __launch_bounds__({threads})',
        f"{s1_name}(",
        f"    {s1_sig}) {{",
        f"    constexpr int BM = {bm};",
        f"    constexpr int BN = {bn};",
        f"    constexpr int BK = {bk};",
        f"    constexpr int STAGES = {stages};",
        f"    constexpr int SPLIT_K = {eff_sk};",
        f"    constexpr int BK_V4 = {bk_v4};",
        f"    constexpr int K_STEPS = {k_steps};",
        f"    constexpr int WARPS_N = {warps_n};",
        f"    constexpr int WARP_M16 = {warp_m16};",
        f"    constexpr int WARP_N16 = {warp_n16};",
        f"    constexpr int STAGE_A_V4 = {stage_a_v4};",
        f"    constexpr int STAGE_B_V4 = {stage_b_v4};",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sA_all = smem_raw;",
        "    u128_t* sB_all = smem_raw + STAGES * STAGE_A_V4;",
        "    const int32_t bz = static_cast<int32_t>(blockIdx.z);",
        "    const int32_t sp = bz % SPLIT_K;",
        "    const int32_t b = bz / SPLIT_K;",
        "    if (b >= batch) return;",
        "    const int32_t gm = static_cast<int32_t>(gridDim.y);",
        "    const int32_t gn = static_cast<int32_t>(gridDim.x);",
        "    const int32_t linear = static_cast<int32_t>(blockIdx.y) * gn + static_cast<int32_t>(blockIdx.x);",
        "    const int32_t grp_sz = 8 * gn;",
        "    const int32_t grp_id = linear / grp_sz;",
        "    const int32_t first_m = grp_id * 8;",
        "    const int32_t grp_m = (gm - first_m < 8) ? (gm - first_m) : 8;",
        "    const int32_t in_grp = linear % grp_sz;",
        "    const int32_t bm_id = first_m + (in_grp % grp_m);",
        "    const int32_t bn_id = in_grp / grp_m;",
        "    const int32_t m0 = bm_id * BM;",
        "    const int32_t n0 = bn_id * BN;",
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int warp_m = warp / WARPS_N;",
        "    const int warp_n = warp - warp_m * WARPS_N;",
        "    const int m_off = warp_m * (WARP_M16 * 16);",
        "    const int n_off = warp_n * (WARP_N16 * 16);",
        "    const uint16_t* A_b = A + static_cast<int64_t>(b) * M * K;",
        "    const uint16_t* B_b = B + static_cast<int64_t>(b) * N * K;",
        "    const int64_t p_base = (static_cast<int64_t>(b) * SPLIT_K + sp) * M * N;",
        "    float acc[WARP_M16][WARP_N16 * 2][4];",
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        "            acc[mi][nj][0] = 0.0f; acc[mi][nj][1] = 0.0f;",
        "            acc[mi][nj][2] = 0.0f; acc[mi][nj][3] = 0.0f;",
        "        }",
        "    }",
        "    const int32_t total_k_tiles = (K + BK - 1) / BK;",
        "    const int32_t tiles_per_split = (total_k_tiles + SPLIT_K - 1) / SPLIT_K;",
        "    const int32_t kt_start = sp * tiles_per_split;",
        "    int32_t kt_end = kt_start + tiles_per_split;",
        "    if (kt_end > total_k_tiles) kt_end = total_k_tiles;",
        "    const int32_t slice_tiles = (kt_end > kt_start) ? (kt_end - kt_start) : 0;",
        "    const int a_r = lane & 15;",
        "    const int a_c = lane >> 4;",
        "    const int b_mat = lane >> 3;",
        "    const int b_r = (b_mat >> 1) * 8 + (lane & 7);",
        "    const int b_c = b_mat & 1;",
        "    #pragma unroll",
        "    for (int st = 0; st < STAGES - 1; ++st) {",
        "        if (st < slice_tiles) {",
        f"            tc_sk_load_tile_bf16_{bm}_{bk}(sA_all + st * STAGE_A_V4, A_b, M, K, m0, (kt_start + st) * BK, tid, BM);",
        f"            tc_sk_load_tile_bf16_{bm}_{bk}(sB_all + st * STAGE_B_V4, B_b, N, K, n0, (kt_start + st) * BK, tid, BN);",
        "            cp_async_commit();",
        "        }",
        "    }",
        "    for (int32_t kt_rel = 0; kt_rel < slice_tiles; ++kt_rel) {",
        "        const int cur_st = kt_rel % STAGES;",
        *loop_wait_lines,
        "        const int32_t next_rel = kt_rel + (STAGES - 1);",
        "        if (next_rel < slice_tiles) {",
        "            const int nxt_st = next_rel % STAGES;",
        f"            tc_sk_load_tile_bf16_{bm}_{bk}(sA_all + nxt_st * STAGE_A_V4, A_b, M, K, m0, (kt_start + next_rel) * BK, tid, BM);",
        f"            tc_sk_load_tile_bf16_{bm}_{bk}(sB_all + nxt_st * STAGE_B_V4, B_b, N, K, n0, (kt_start + next_rel) * BK, tid, BN);",
        "            cp_async_commit();",
        "        }",
        "        const u128_t* sA = sA_all + cur_st * STAGE_A_V4;",
        "        const u128_t* sB = sB_all + cur_st * STAGE_B_V4;",
        "        #pragma unroll",
        "        for (int ks = 0; ks < K_STEPS; ++ks) {",
        "            uint32_t ra[WARP_M16][4];",
        "            #pragma unroll",
        "            for (int mi = 0; mi < WARP_M16; ++mi) {",
        "                const int r = m_off + mi * 16 + a_r;",
        "                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],",
        "                            &sA[r * BK_V4 + tc_sk_swz(r, ks * 2 + a_c)]);",
        "            }",
        "            #pragma unroll",
        "            for (int np = 0; np < WARP_N16; ++np) {",
        "                const int r = n_off + np * 16 + b_r;",
        "                uint32_t b0, b1, b2, b3;",
        "                ldmatrix_x4(b0, b1, b2, b3,",
        "                            &sB[r * BK_V4 + tc_sk_swz(r, ks * 2 + b_c)]);",
        "                #pragma unroll",
        "                for (int mi = 0; mi < WARP_M16; ++mi) {",
        "                    mma_bf16_m16n8k16(",
        "                        acc[mi][2 * np][0], acc[mi][2 * np][1], acc[mi][2 * np][2], acc[mi][2 * np][3],",
        "                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
        "                    mma_bf16_m16n8k16(",
        "                        acc[mi][2 * np + 1][0], acc[mi][2 * np + 1][1], acc[mi][2 * np + 1][2], acc[mi][2 * np + 1][3],",
        "                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
        "                }",
        "            }",
        "        }",
        "    }",
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const int32_t m_base = m0 + m_off;",
        "    const int32_t n_base = n0 + n_off;",
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        const int32_t r0 = m_base + mi * 16 + gid;",
        "        const int32_t r1 = r0 + 8;",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        "            const int32_t c0 = n_base + nj * 8 + tid4 * 2;",
        "            if (r0 < M && c0 < N) {",
        "                const int64_t idx0 = p_base + static_cast<int64_t>(r0) * N + c0;",
        "                Partial[idx0] = acc[mi][nj][0];",
        "                if (c0 + 1 < N) Partial[idx0 + 1] = acc[mi][nj][1];",
        "            }",
        "            if (r1 < M && c0 < N) {",
        "                const int64_t idx1 = p_base + static_cast<int64_t>(r1) * N + c0;",
        "                Partial[idx1] = acc[mi][nj][2];",
        "                if (c0 + 1 < N) Partial[idx1 + 1] = acc[mi][nj][3];",
        "            }",
        "        }",
        "    }",
        "}",
    ]
    s1_src_str = "\n".join(s1_lines) + "\n"

    # Stage 2: C0_ADD reduction across split_k + deferred epilogue
    o_ty = "uint16_t" if out_bf16 else "float"
    s2_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ Partial", "Partial", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        *ep_params,
    ]
    s2_sig = ",\n    ".join(p[0] for p in s2_params)
    ep_expr = (
        f"apply_tc_epilogue(acc, col, out_idx{ep_call_suffix})" if has_ep else "acc"
    )
    store_stmt = (
        f"    O[out_idx] = f32_to_bf16_rn({ep_expr});"
        if out_bf16
        else f"    O[out_idx] = {ep_expr};"
    )
    s2_lines = [
        _TC_NVRTC_PRELUDE,
        *ep_fn_lines,
        'extern "C" __global__ void __launch_bounds__(256)',
        f"{s2_name}(",
        f"    {s2_sig}) {{",
        f"    constexpr int SPLIT_K = {eff_sk};",
        "    const int64_t mn = static_cast<int64_t>(M) * N;",
        "    const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || idx >= mn) return;",
        "    const int32_t col = static_cast<int32_t>(idx % N);",
        "    const int64_t out_idx = static_cast<int64_t>(b) * mn + idx;",
        "    const int64_t b_part_base = static_cast<int64_t>(b) * SPLIT_K * mn + idx;",
        "    float acc = 0.0f;",
        "    #pragma unroll",
        "    for (int sp = 0; sp < SPLIT_K; ++sp) {",
        "        acc += Partial[b_part_base + static_cast<int64_t>(sp) * mn];",
        "    }",
        "    (void)col;",
        store_stmt,
        "}",
    ]
    s2_src_str = "\n".join(s2_lines) + "\n"

    stage1 = Sm120TcKernelSource(
        kernel_name=s1_name,
        cuda_source=s1_src_str,
        source_sha256=hashlib.sha256(s1_src_str.encode("utf-8")).hexdigest(),
        kernel_kind="tc_splitk_gemm_s1",
        tile_config=(
            ("split_k", eff_sk),
            ("bm", bm),
            ("bn", bn),
            ("bk", bk),
            ("stages", stages),
            ("warps_m", warps_m),
            ("warps_n", warps_n),
        ),
        epilogue_ops=(),
        param_names=tuple(p[1] for p in s1_params),
        param_ctypes=tuple(p[2] for p in s1_params),
        default_block=(threads, 1, 1),
        smem_bytes=smem_bytes,
        features=(
            "mma.sync.m16n8k16.bf16",
            "ldmatrix.m8n8.x4",
            f"cp.async.stages={stages}",
            swz_tag,
            f"split_k={eff_sk}",
            "deferred_epilogue",
            "out:f32_partial",
        ),
    )
    stage2 = Sm120TcKernelSource(
        kernel_name=s2_name,
        cuda_source=s2_src_str,
        source_sha256=hashlib.sha256(s2_src_str.encode("utf-8")).hexdigest(),
        kernel_kind="tc_splitk_gemm_s2",
        tile_config=(
            ("split_k", eff_sk),
            ("out_bf16", bool(out_bf16)),
        ),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in s2_params),
        param_ctypes=tuple(p[2] for p in s2_params),
        default_block=(256, 1, 1),
        smem_bytes=0,
        features=tuple(
            [
                f"split_k={eff_sk}",
                "c0_add_reduce",
                "out:bf16" if out_bf16 else "out:f32",
            ]
            + ep_feats
        ),
    )
    return stage1, stage2


# ---------------------------------------------------------------------------
# 2e. 2-Stage Split-KV Tensor-Core FlashDecoding (C1_ONLINE_SOFTMAX)
# ---------------------------------------------------------------------------


def lower_tc_splitkv_fa_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    split_kv: int = 4,
    bq: int = 64,
    bkv: int = 64,
    head_dim: int | None = None,
    causal: bool | None = None,
    softcap: float | None = None,
    window_size: int | None = None,
    scale: float | None = None,
    causal_diag: int | None = None,
    save_lse: bool = True,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
) -> tuple[Sm120TcKernelSource, Sm120TcKernelSource]:
    """Lower 2-stage Split-KV SM120 Tensor-Core FlashDecoding (``C1_ONLINE_SOFTMAX``).

    Returns ``(stage1_partial_src, stage2_lse_combine_src)``:
      - Stage 1 runs ``grid=(ceil(Q/BQ), split_kv, BH)`` Tensor-Core ``mma.sync.m16n8k16``
        over KV-partitions, writing FP32 normalized ``O_partial[split_kv, BH, Q, D]`` and
        FP32 ``LSE_partial[split_kv, BH, Q]`` (empty-partition ``-inf`` safe!).
      - Stage 2 combines all ``split_kv`` partitions via exact ``ALG_C1_LIFTED``
        ``online_softmax`` LSE merge -> final BF16 ``O[BH, Q, D]`` & FP32 ``LSE[BH, Q]``.
    """
    eff_skv = int(split_kv)
    if eff_skv < 1:
        raise ValueError(f"split_kv must be >= 1, got split_kv={split_kv}")
    if bq != 64:
        raise ValueError(f"bq must be 64 (4 warps x 16 Q-rows), got bq={bq}")
    if bkv not in (32, 64):
        raise ValueError(f"bkv must be in {{32, 64}}, got bkv={bkv}")
    if prog is not None:
        type_check_program(prog)

    ir_hd = 64
    ir_causal = True
    ir_causal_diag = 1
    ir_window = 0
    ir_softcap = 0.0
    ir_scale: float | None = None

    if prog is not None:
        meta = dict(prog.metadata)
        if "D_k" in meta:
            ir_hd = int(meta["D_k"])
        elif prog.inputs:
            ir_hd = int(prog.inputs[0].shape[-1])
        score_node = next(
            (n for n in prog.fold.body if isinstance(n, MapCoordNode)), None
        )
        if score_node is not None:
            g_causal, g_diag, g_win = _extract_guard_bounds(score_node.guard)
            sm_pd = dict(score_node.params)
            ir_causal = bool(sm_pd.get("causal", g_causal))
            ir_causal_diag = int(sm_pd.get("causal_diag", g_diag))
            ir_window = int(sm_pd.get("window_size", g_win))
            ir_softcap = float(sm_pd.get("softcap", meta.get("softcap", 0.0)))
            if "scale" in sm_pd:
                ir_scale = float(sm_pd["scale"])
        else:
            ir_causal = bool(meta.get("causal", True))
            ir_window = int(meta.get("window_size", 0))
            ir_softcap = float(meta.get("softcap", 0.0))

    eff_hd = int(ir_hd if head_dim is None else head_dim)
    if eff_hd not in (64, 128):
        raise ValueError(f"head_dim must be in {{64, 128}}, got head_dim={eff_hd}")
    eff_causal = bool(ir_causal if causal is None else causal)
    eff_diag = int(ir_causal_diag if causal_diag is None else causal_diag)
    eff_window = int(ir_window if window_size is None else window_size)
    eff_softcap = float(ir_softcap if softcap is None else softcap)
    eff_scale = float(
        (1.0 / math.sqrt(eff_hd))
        if (scale is None and ir_scale is None)
        else (ir_scale if scale is None else scale)
    )
    has_softcap = eff_softcap > 0.0
    has_window = eff_window > 0

    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=True
    )
    has_ep = bool(ep_fn_lines)

    d16 = eff_hd // 8
    k_tiles = eff_hd // 16
    d_n8 = eff_hd // 8
    kv_n8 = bkv // 8
    kv_k16 = bkv // 16
    rows_per_it = 128 // d16
    load_iters = bkv // rows_per_it
    smem_it_bytes = rows_per_it * d16 * 16
    row16_bytes = 16 * d16 * 16
    smem_bytes = 2 * bkv * d16 * 16

    log2e = 1.4426950408889634074
    ln2 = 0.6931471805599453094
    scale_l2 = eff_scale * log2e

    smem_layout = _make_smem_layout_morphism(bkv, eff_hd, elem_bytes=2)
    swz_fn_decl, swz_tag = _emit_smem_swizzle_fn("tc_skv_swz16", smem_layout)

    tag_parts = [f"skv{eff_skv}", f"d{eff_hd}", f"q{bq}kv{bkv}"]
    if eff_causal:
        tag_parts.append("causal")
    if has_window:
        tag_parts.append(f"win{eff_window}")
    if has_softcap:
        tag_parts.append(f"cap{eff_softcap:g}".replace(".", "p"))
    base_name = prog.name if prog is not None else "fa"
    kbase = _sanitize_ident(
        kernel_name or f"sm120_tc_splitkv_{base_name}_{'_'.join(tag_parts)}"
    )
    s1_name = _sanitize_ident(f"{kbase}_s1_partial")
    s2_name = _sanitize_ident(f"{kbase}_s2_combine")

    s1_params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"),
        ("const uint16_t* __restrict__ K", "K", "ptr"),
        ("const uint16_t* __restrict__ V", "V", "ptr"),
        ("float* __restrict__ O_partial", "O_partial", "ptr"),
        ("float* __restrict__ LSE_partial", "LSE_partial", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t Q_len", "Q_len", "i32"),
        ("int32_t KV_len", "KV_len", "i32"),
    ]
    s1_sig = ",\n    ".join(p[0] for p in s1_params)

    bounds_lines: list[str] = [
        f"    const int32_t total_kv_tiles = (KV_len + {bkv - 1}) / {bkv};",
        f"    const int32_t tiles_per_split = (total_kv_tiles + {eff_skv - 1}) / {eff_skv};",
        "    const int32_t part_t_beg = sp * tiles_per_split;",
        "    int32_t part_t_end = part_t_beg + tiles_per_split;",
        "    if (part_t_end > total_kv_tiles) part_t_end = total_kv_tiles;",
        "    int32_t k_beg = 0;",
        "    int32_t k_end = KV_len;",
    ]
    if eff_causal:
        bounds_lines.extend(
            [
                f"    const int32_t c_end = q0 + {bq - 1 + eff_diag};",
                "    if (c_end < k_end) k_end = (c_end > 0) ? c_end : 0;",
            ]
        )
    if has_window:
        bounds_lines.extend(
            [
                f"    const int32_t w_lo = q0 - {eff_window - 1};",
                "    if (w_lo > k_beg) k_beg = w_lo;",
            ]
        )
        if not eff_causal:
            bounds_lines.extend(
                [
                    f"    const int32_t w_hi = q0 + {bq - 1 + eff_window};",
                    "    if (w_hi < k_end) k_end = w_hi;",
                ]
            )
    bounds_lines.extend(
        [
            f"    int32_t t_beg = k_beg / {bkv};",
            f"    int32_t t_end = (k_end + {bkv - 1}) / {bkv};",
            "    if (t_beg < part_t_beg) t_beg = part_t_beg;",
            "    if (t_end > part_t_end) t_end = part_t_end;",
            "    int32_t inner_beg = t_beg;",
            f"    int32_t k_full_end = (KV_len / {bkv}) * {bkv};",
        ]
    )
    if eff_causal:
        bounds_lines.extend(
            [
                f"    const int32_t c_full = q0 + {eff_diag};",
                f"    const int32_t c_full_al = (c_full > 0) ? (c_full & ~({bkv} - 1)) : 0;",
                "    if (c_full_al < k_full_end) k_full_end = c_full_al;",
            ]
        )
    if has_window:
        bounds_lines.extend(
            [
                f"    const int32_t w_inner_k = q0 + {bq - 1} - {eff_window - 1};",
                "    if (w_inner_k > 0) {",
                f"        const int32_t wb = (w_inner_k + {bkv - 1}) / {bkv};",
                "        if (wb > inner_beg) inner_beg = wb;",
                "    }",
            ]
        )
        if not eff_causal:
            bounds_lines.extend(
                [
                    f"    const int32_t w_full_hi = q0 + {eff_window};",
                    f"    const int32_t w_full_al = (w_full_hi > 0) ? (w_full_hi & ~({bkv} - 1)) : 0;",
                    "    if (w_full_al < k_full_end) k_full_end = w_full_al;",
                ]
            )
    bounds_lines.extend(
        [
            f"    int32_t inner_end = k_full_end / {bkv};",
            "    if (inner_end > t_end) inner_end = t_end;",
            "    if (inner_end < inner_beg) inner_end = inner_beg;",
        ]
    )

    def _emit_skv_softmax_step(is_inner: bool) -> list[str]:
        lines: list[str] = [
            "        float rm0 = -1.0e30f, rm1 = -1.0e30f;",
            "        #pragma unroll",
            f"        for (int n = 0; n < {kv_n8}; ++n) {{",
        ]
        if is_inner and not has_softcap:
            lines.extend(
                [
                    "            rm0 = fmaxf(rm0, fmaxf(sp_u.s[n][0], sp_u.s[n][1]));",
                    "            rm1 = fmaxf(rm1, fmaxf(sp_u.s[n][2], sp_u.s[n][3]));",
                ]
            )
        else:
            if not is_inner:
                lines.append("            const int32_t kg_a = k0 + n * 8 + tid4 * 2;")
                lines.append("            const int32_t kg_b = kg_a + 1;")

            def _logit_expr(s_expr: str, q_expr: str, k_expr: str) -> str:
                if has_softcap:
                    cap_l2_lit = _fmt_f32(eff_softcap * log2e)
                    scale_inv_cap_lit = _fmt_f32(eff_scale / eff_softcap)
                    val_expr = f"(tanhf({s_expr} * {scale_inv_cap_lit}) * {cap_l2_lit})"
                else:
                    val_expr = f"({s_expr} * {_fmt_f32(scale_l2)})"
                if is_inner:
                    return val_expr
                conds = [f"{k_expr} >= KV_len"]
                if eff_causal:
                    conds.append(f"{k_expr} >= {q_expr} + {eff_diag}")
                if has_window:
                    conds.append(f"{q_expr} - {k_expr} >= {eff_window}")
                    if not eff_causal:
                        conds.append(f"{k_expr} - {q_expr} >= {eff_window}")
                return f"(({' || '.join(conds)}) ? -1.0e30f : {val_expr})"

            lines.extend(
                [
                    f"            sp_u.s[n][0] = {_logit_expr('sp_u.s[n][0]', 'qg0', 'kg_a')};",
                    f"            sp_u.s[n][1] = {_logit_expr('sp_u.s[n][1]', 'qg0', 'kg_b')};",
                    f"            sp_u.s[n][2] = {_logit_expr('sp_u.s[n][2]', 'qg1', 'kg_a')};",
                    f"            sp_u.s[n][3] = {_logit_expr('sp_u.s[n][3]', 'qg1', 'kg_b')};",
                    "            rm0 = fmaxf(rm0, fmaxf(sp_u.s[n][0], sp_u.s[n][1]));",
                    "            rm1 = fmaxf(rm1, fmaxf(sp_u.s[n][2], sp_u.s[n][3]));",
                ]
            )

        lines.extend(
            [
                "        }",
                *_emit_xor_reduce_stmts("rm0", "max", _SM120_QUAD_XOR_MASKS),
                *_emit_xor_reduce_stmts("rm1", "max", _SM120_QUAD_XOR_MASKS),
            ]
        )
        if is_inner and not has_softcap:
            lines.extend(
                [
                    f"        rm0 *= {_fmt_f32(scale_l2)};",
                    f"        rm1 *= {_fmt_f32(scale_l2)};",
                ]
            )

        lines.extend(
            [
                "        if (rm0 > -1.0e20f) {",
                "            if (m0 <= -1.0e20f) {",
                "                m0 = rm0;",
                "            } else if (rm0 > m0) {",
                "                const float a0 = exp2f(m0 - rm0);",
                "                l0 *= a0;",
                "                #pragma unroll",
                f"                for (int d = 0; d < {d_n8}; ++d) {{ rO[d][0] *= a0; rO[d][1] *= a0; }}",
                "                m0 = rm0;",
                "            }",
                "        }",
                "        if (rm1 > -1.0e20f) {",
                "            if (m1 <= -1.0e20f) {",
                "                m1 = rm1;",
                "            } else if (rm1 > m1) {",
                "                const float a1 = exp2f(m1 - rm1);",
                "                l1 *= a1;",
                "                #pragma unroll",
                f"                for (int d = 0; d < {d_n8}; ++d) {{ rO[d][2] *= a1; rO[d][3] *= a1; }}",
                "                m1 = rm1;",
                "            }",
                "        }",
                "        const float nm0 = -m0, nm1 = -m1;",
                "        float rs0 = 0.0f, rs1 = 0.0f;",
                "        #pragma unroll",
                f"        for (int ks = 0; ks < {kv_k16}; ++ks) {{",
                "            const int n0 = 2 * ks, n1 = 2 * ks + 1;",
            ]
        )

        def _prob_expr(s_expr: str, m_expr: str, nm_expr: str) -> str:
            if is_inner and not has_softcap:
                return f"exp2f(fmaf({s_expr}, {_fmt_f32(scale_l2)}, {nm_expr}))"
            if is_inner:
                return f"exp2f({s_expr} - {m_expr})"
            return f"(({s_expr} <= -1.0e20f) ? 0.0f : exp2f({s_expr} - {m_expr}))"

        lines.extend(
            [
                f"            const float p00 = {_prob_expr('sp_u.s[n0][0]', 'm0', 'nm0')};",
                f"            const float p01 = {_prob_expr('sp_u.s[n0][1]', 'm0', 'nm0')};",
                f"            const float p02 = {_prob_expr('sp_u.s[n0][2]', 'm1', 'nm1')};",
                f"            const float p03 = {_prob_expr('sp_u.s[n0][3]', 'm1', 'nm1')};",
                f"            const float p10 = {_prob_expr('sp_u.s[n1][0]', 'm0', 'nm0')};",
                f"            const float p11 = {_prob_expr('sp_u.s[n1][1]', 'm0', 'nm0')};",
                f"            const float p12 = {_prob_expr('sp_u.s[n1][2]', 'm1', 'nm1')};",
                f"            const float p13 = {_prob_expr('sp_u.s[n1][3]', 'm1', 'nm1')};",
                "            rs0 += (p00 + p01) + (p10 + p11);",
                "            rs1 += (p02 + p03) + (p12 + p13);",
                "            sp_u.p[ks][0] = pack_bf16x2(p00, p01);",
                "            sp_u.p[ks][1] = pack_bf16x2(p02, p03);",
                "            sp_u.p[ks][2] = pack_bf16x2(p10, p11);",
                "            sp_u.p[ks][3] = pack_bf16x2(p12, p13);",
                "        }",
                *_emit_xor_reduce_stmts("rs0", "sum", _SM120_QUAD_XOR_MASKS),
                *_emit_xor_reduce_stmts("rs1", "sum", _SM120_QUAD_XOR_MASKS),
                "        l0 += rs0;",
                "        l1 += rs1;",
            ]
        )
        return lines

    def _emit_skv_tile_body(is_inner: bool) -> list[str]:
        load_v = (
            "        load_kv_inner(sV_base_u32, gV_cur, kv_row_step);"
            if is_inner
            else "        load_kv_bound(sV_base_u32, gV_cur, kv_row_step, k0, KV_len);"
        )
        return [
            f"        const int32_t k0 = tile * {bkv};",
            "        cp_async_wait<0>();",
            "        __syncthreads();",
            load_v,
            "        cp_async_commit();",
            "        gV_cur += kv_tile_step;",
            "        union { float s[KV_N8][4]; uint32_t p[KV_K16][4]; } sp_u;",
            "        if (warp_active) {",
            "            tc_skv_qk_mma(sp_u.s, rQ, sK_ld_base);",
            *_emit_skv_softmax_step(is_inner=is_inner),
            "        }",
            "        cp_async_wait<0>();",
            "        __syncthreads();",
            "        if (tile + 1 < t_end) {",
            "            if (tile + 1 >= inner_beg && tile + 1 < inner_end) {",
            "                load_kv_inner(sK_base_u32, gK_cur, kv_row_step);",
            "            } else {",
            f"                load_kv_bound(sK_base_u32, gK_cur, kv_row_step, (tile + 1) * {bkv}, KV_len);",
            "            }",
            "            cp_async_commit();",
            "            gK_cur += kv_tile_step;",
            "        }",
            "        if (warp_active) {",
            "            tc_skv_pv_mma(rO, sp_u.p, sV_ld_base);",
            "        }",
        ]

    s1_lines = [
        _TC_NVRTC_PRELUDE,
        swz_fn_decl,
        "__device__ __forceinline__ void tc_skv_qk_mma(",
        f"    float (&s)[{kv_n8}][4], const uint32_t (&rQ)[{k_tiles}][4], const uint32_t (&sK_ld_base)[4]) {{",
        f"    constexpr int NP_CNT = {kv_n8 // 2};",
        f"    constexpr int QK_STEPS = {k_tiles * (kv_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_u32(b0, b1, b2, b3, sK_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < QK_STEPS; ++step) {",
        "        const int kt = step / NP_CNT;",
        "        const int np = step - kt * NP_CNT;",
        "        if (step + 1 < QK_STEPS) {",
        "            const int nkt = (step + 1) / NP_CNT;",
        "            const int nnp = (step + 1) - nkt * NP_CNT;",
        "            ldmatrix_x4_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sK_ld_base[nkt & 3] + static_cast<uint32_t>((nkt >> 2) * 128U + nnp * ROW16_BYTES));",
        "        }",
        "        if (kt == 0) {",
        "            mma_bf16_m16n8k16_zero(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                                   rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b0, b1);",
        "            mma_bf16_m16n8k16_zero(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                                   rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b2, b3);",
        "        } else {",
        "            mma_bf16_m16n8k16(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                              rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);",
        "            mma_bf16_m16n8k16(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                              rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);",
        "        }",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        "__device__ __forceinline__ void tc_skv_pv_mma(",
        f"    float (&rO)[{d_n8}][4], const uint32_t (&p)[{kv_k16}][4], const uint32_t (&sV_ld_base)[4]) {{",
        f"    constexpr int DP_CNT = {d_n8 // 2};",
        f"    constexpr int PV_STEPS = {kv_k16 * (d_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_trans_u32(b0, b1, b2, b3, sV_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < PV_STEPS; ++step) {",
        "        const int ks = step / DP_CNT;",
        "        const int dp = step - ks * DP_CNT;",
        "        if (step + 1 < PV_STEPS) {",
        "            const int nks = (step + 1) / DP_CNT;",
        "            const int ndp = (step + 1) - nks * DP_CNT;",
        "            ldmatrix_x4_trans_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sV_ld_base[ndp & 3] + static_cast<uint32_t>((ndp >> 2) * 128U + nks * ROW16_BYTES));",
        "        }",
        "        mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],",
        "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b0, b1);",
        "        mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],",
        "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b2, b3);",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        'extern "C" __global__ void __launch_bounds__(128)',
        f"{s1_name}(",
        f"    {s1_sig}) {{",
        f"    constexpr int BQ = {bq};",
        f"    constexpr int BKV = {bkv};",
        f"    constexpr int HEAD_DIM = {eff_hd};",
        f"    constexpr int SPLIT_KV = {eff_skv};",
        f"    constexpr int D16 = {d16};",
        f"    constexpr int K_TILES = {k_tiles};",
        f"    constexpr int D_N8 = {d_n8};",
        f"    constexpr int KV_N8 = {kv_n8};",
        f"    constexpr int KV_K16 = {kv_k16};",
        f"    constexpr int ROWS_PER_IT = {rows_per_it};",
        f"    constexpr int LOAD_ITERS = {load_iters};",
        f"    constexpr uint32_t SMEM_IT_BYTES = {smem_it_bytes}U;",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sK = smem_raw;",
        "    u128_t* sV = smem_raw + BKV * D16;",
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ;",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch || sp >= SPLIT_KV || q0 >= Q_len) return;",
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const int32_t qg0 = q0 + warp * 16 + gid;",
        "    const int32_t qg1 = qg0 + 8;",
        "    const bool warp_active = (q0 + warp * 16 < Q_len);",
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint16_t* K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const uint16_t* V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const int64_t part_bh = static_cast<int64_t>(sp) * batch + b;",
        "    float* O_part_b = O_partial + part_bh * Q_len * HEAD_DIM;",
        "    float* LSE_part_b = LSE_partial + part_bh * Q_len;",
        "    const int ld_r0 = tid / D16;",
        "    const int ld_c16 = tid - ld_r0 * D16;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_skv_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_skv_swz16(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    const int64_t kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        "    auto load_kv_inner = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step) {",
        "        #pragma unroll",
        "        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step);",
        "        }",
        "    };",
        "    auto load_kv_bound = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step, int32_t r_start, int32_t r_max) {",
        "        #pragma unroll",
        "        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            if (r_start + ld_r0 + it * ROWS_PER_IT < r_max) {",
        "                cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step);",
        "            } else {",
        "                cp_async_16B_zfill_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, K_b, 0);",
        "            }",
        "        }",
        "    };",
        "    float rO[D_N8][4];",
        "    #pragma unroll",
        "    for (int d = 0; d < D_N8; ++d) {",
        "        rO[d][0] = 0.0f; rO[d][1] = 0.0f; rO[d][2] = 0.0f; rO[d][3] = 0.0f;",
        "    }",
        "    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;",
        *bounds_lines,
        "    if (t_beg < t_end) {",
        "        {",
        "            const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "            constexpr int Q_LOAD_ITERS = BQ / ROWS_PER_IT;",
        "            #pragma unroll",
        "            for (int it = 0; it < Q_LOAD_ITERS; ++it) {",
        "                if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) {",
        "                    cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * kv_row_step);",
        "                } else {",
        "                    cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0);",
        "                }",
        "            }",
        "        }",
        "        cp_async_commit();",
        "        cp_async_wait<0>();",
        "        __syncthreads();",
        "        uint32_t rQ[K_TILES][4];",
        "        const int q_ld_row = warp * 16 + (lane & 15);",
        "        const int q_ld_hi = lane >> 4;",
        "        if (warp_active) {",
        "            #pragma unroll",
        "            for (int kt = 0; kt < K_TILES; ++kt) {",
        "                ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],",
        "                            &sK[q_ld_row * D16 + tc_skv_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
        "            }",
        "        }",
        "        __syncthreads();",
        "        uint32_t sK_ld_base[4], sV_ld_base[4];",
        "        const int k_mat = lane >> 3;",
        "        const int k_r_off = (k_mat >> 1) * 8 + (lane & 7);",
        "        const int k_c_off = k_mat & 1;",
        "        const int v_r_off = lane & 15;",
        "        const int v_c_off = lane >> 4;",
        "        #pragma unroll",
        "        for (int t4 = 0; t4 < 4; ++t4) {",
        "            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + tc_skv_swz16(k_r_off, t4 * 2 + k_c_off)]);",
        "            sV_ld_base[t4] = cvta_shared_u32(&sV[v_r_off * D16 + tc_skv_swz16(v_r_off, t4 * 2 + v_c_off)]);",
        "        }",
        "        const uint16_t* gK_cur = K_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        const uint16_t* gV_cur = V_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        if (t_beg >= inner_beg && t_beg < inner_end) {",
        "            load_kv_inner(sK_base_u32, gK_cur, kv_row_step);",
        "        } else {",
        "            load_kv_bound(sK_base_u32, gK_cur, kv_row_step, t_beg * BKV, KV_len);",
        "        }",
        "        cp_async_commit();",
        "        gK_cur += kv_tile_step;",
        "        for (int32_t tile = t_beg; tile < inner_beg; ++tile) {",
        *_emit_skv_tile_body(is_inner=False),
        "        }",
        "        for (int32_t tile = inner_beg; tile < inner_end; ++tile) {",
        *_emit_skv_tile_body(is_inner=True),
        "        }",
        "        for (int32_t tile = inner_end; tile < t_end; ++tile) {",
        *_emit_skv_tile_body(is_inner=False),
        "        }",
        "    }",
        "    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;",
        "    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;",
        "    if (qg0 < Q_len) {",
        "        float* row_o0 = O_part_b + static_cast<int64_t>(qg0) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int32_t c0 = d * 8 + tid4 * 2;",
        "            row_o0[c0] = rO[d][0] * inv_l0;",
        "            row_o0[c0 + 1] = rO[d][1] * inv_l0;",
        "        }",
        "        if (tid4 == 0) {",
        f"            LSE_part_b[qg0] = (l0 > 0.0f) ? (m0 * {_fmt_f32(ln2)} + logf(l0)) : -__uint_as_float(0x7F800000U);",
        "        }",
        "    }",
        "    if (qg1 < Q_len) {",
        "        float* row_o1 = O_part_b + static_cast<int64_t>(qg1) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int32_t c0 = d * 8 + tid4 * 2;",
        "            row_o1[c0] = rO[d][2] * inv_l1;",
        "            row_o1[c0 + 1] = rO[d][3] * inv_l1;",
        "        }",
        "        if (tid4 == 0) {",
        f"            LSE_part_b[qg1] = (l1 > 0.0f) ? (m1 * {_fmt_f32(ln2)} + logf(l1)) : -__uint_as_float(0x7F800000U);",
        "        }",
        "    }",
        "}",
    ]
    s1_src_str = "\n".join(s1_lines) + "\n"

    # Stage 2: Exact ALG_C1_LIFTED online_softmax LSE merge across split_kv partitions
    s2_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ O_partial", "O_partial", "ptr"),
        ("const float* __restrict__ LSE_partial", "LSE_partial", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"),
    ]
    if save_lse:
        s2_params.append(("float* __restrict__ LSE", "LSE", "ptr"))
    s2_params.extend(
        [
            ("int32_t batch", "batch", "i32"),
            ("int32_t Q_len", "Q_len", "i32"),
            *ep_params,
        ]
    )
    s2_sig = ",\n    ".join(p[0] for p in s2_params)
    ep_expr = (
        f"apply_tc_epilogue(out_val, d, out_idx{ep_call_suffix})" if has_ep else "out_val"
    )
    lse_write = (
        [
            "    if (d == 0 && LSE != nullptr) {",
            "        LSE[static_cast<int64_t>(b) * Q_len + q] = final_lse;",
            "    }",
        ]
        if save_lse
        else []
    )
    s2_lines = [
        _TC_NVRTC_PRELUDE,
        *ep_fn_lines,
        f'extern "C" __global__ void __launch_bounds__({eff_hd})',
        f"{s2_name}(",
        f"    {s2_sig}) {{",
        f"    constexpr int SPLIT_KV = {eff_skv};",
        f"    constexpr int HEAD_DIM = {eff_hd};",
        "    const int32_t q = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t d = static_cast<int32_t>(threadIdx.x);",
        "    if (b >= batch || q >= Q_len || d >= HEAD_DIM) return;",
        "    const int64_t bh_q_stride = static_cast<int64_t>(batch) * Q_len;",
        "    const int64_t lse_off = static_cast<int64_t>(b) * Q_len + q;",
        "    float lse_vals[SPLIT_KV];",
        "    float m_max = -__uint_as_float(0x7F800000U);",
        "    #pragma unroll",
        "    for (int sp = 0; sp < SPLIT_KV; ++sp) {",
        "        const float lv = LSE_partial[static_cast<int64_t>(sp) * bh_q_stride + lse_off];",
        "        lse_vals[sp] = lv;",
        "        if (lv > -1.0e30f && lv > m_max) m_max = lv;",
        "    }",
        "    float acc = 0.0f;",
        "    float sum_w = 0.0f;",
        "    float final_lse = -__uint_as_float(0x7F800000U);",
        "    if (m_max > -1.0e30f) {",
        "        #pragma unroll",
        "        for (int sp = 0; sp < SPLIT_KV; ++sp) {",
        "            const float lv = lse_vals[sp];",
        "            if (lv > -1.0e30f) {",
        "                const float w = expf(lv - m_max);",
        "                sum_w += w;",
        "                const int64_t o_p_idx = (static_cast<int64_t>(sp) * bh_q_stride + lse_off) * HEAD_DIM + d;",
        "                acc = fmaf(w, O_partial[o_p_idx], acc);",
        "            }",
        "        }",
        "        final_lse = (sum_w > 0.0f) ? (m_max + logf(sum_w)) : -__uint_as_float(0x7F800000U);",
        "    }",
        "    const float out_val = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;",
        "    const int64_t out_idx = lse_off * HEAD_DIM + d;",
        "    (void)out_idx;",
        f"    O[out_idx] = f32_to_bf16_rn({ep_expr});",
        *lse_write,
        "}",
    ]
    s2_src_str = "\n".join(s2_lines) + "\n"

    common_feats = [
        f"split_kv={eff_skv}",
        f"head_dim={eff_hd}",
        f"tile={bq}x{bkv}",
    ]
    if eff_causal:
        common_feats.append(f"causal(diag={eff_diag})")
    if has_window:
        common_feats.append(f"window({eff_window})")
    if has_softcap:
        common_feats.append(f"softcap({eff_softcap:g})")

    stage1 = Sm120TcKernelSource(
        kernel_name=s1_name,
        cuda_source=s1_src_str,
        source_sha256=hashlib.sha256(s1_src_str.encode("utf-8")).hexdigest(),
        kernel_kind="tc_splitkv_fa_s1",
        tile_config=(
            ("split_kv", eff_skv),
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", eff_hd),
            ("causal", eff_causal),
            ("causal_diag", eff_diag),
            ("window_size", eff_window),
            ("softcap", eff_softcap),
            ("scale", eff_scale),
        ),
        epilogue_ops=(),
        param_names=tuple(p[1] for p in s1_params),
        param_ctypes=tuple(p[2] for p in s1_params),
        default_block=(128, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(
            [
                "mma.sync.m16n8k16.bf16.qk",
                "mma.sync.m16n8k16.bf16.pv",
                "ldmatrix.m8n8.x4",
                "ldmatrix.m8n8.x4.trans",
                "cp.async.kv_double_buf",
                swz_tag,
                "empty_partition_neginf_safe",
            ]
            + common_feats
        ),
    )
    stage2 = Sm120TcKernelSource(
        kernel_name=s2_name,
        cuda_source=s2_src_str,
        source_sha256=hashlib.sha256(s2_src_str.encode("utf-8")).hexdigest(),
        kernel_kind="tc_splitkv_fa_s2",
        tile_config=(
            ("split_kv", eff_skv),
            ("head_dim", eff_hd),
            ("save_lse", bool(save_lse)),
        ),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in s2_params),
        param_ctypes=tuple(p[2] for p in s2_params),
        default_block=(eff_hd, 1, 1),
        smem_bytes=0,
        features=tuple(
            ["alg_c1_lifted_lse_combine", "empty_partition_neginf_safe"]
            + common_feats
            + (["save_lse"] if save_lse else [])
            + ep_feats
        ),
    )
    return stage1, stage2


# ---------------------------------------------------------------------------
# 2f. Multi-Stratum Mixed-Precision Contraction (BF16 ⊕ FP8/NVFP4 in ONE rC)
# ---------------------------------------------------------------------------


def lower_tc_multistratum_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    k_bf16: int,
    k_low: int,
    low_codec: str | CodecExpr = "fp8",
    bm: int = 64,
    bn: int = 64,
    stages: int = 2,
    epilogue_ops: Sequence[Any] = (),
    out_bf16: bool | None = None,
    skip_fwht: bool = False,
    kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    """Lower a multi-stratum contraction ``BF16 [0..K_hi) ⊕ FP8/NVFP4 [K_hi..K)`` into ONE SM120 TC kernel.

    Accumulates BOTH Stratum 0 (``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``)
    and Stratum 1 (``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` for ``fp8``, or
    ``CodecMicroIR``-staged ``mma.sync.m16n8k16`` for ``nvfp4`` / any ``CodecExpr``) into
    the **EXACT SAME FP32 register accumulators ``rC``**, then applies the fused epilogue once.
    """
    if bm not in (64, 128) or bn not in (64, 128):
        raise ValueError(f"bm and bn must be in {{64, 128}}, got bm={bm}, bn={bn}")
    if stages < 2 or stages > 4:
        raise ValueError(f"stages must be in [2, 4], got stages={stages}")
    if int(k_bf16) < 0 or int(k_low) < 0:
        raise ValueError(f"k_bf16 and k_low must be >= 0, got k_bf16={k_bf16}, k_low={k_low}")
    if prog is not None:
        type_check_program(prog, skip_fwht=skip_fwht)

    low_is_fp8 = False
    low_micro: CodecMicroProgram | None = None
    if isinstance(low_codec, str):
        lc_norm = low_codec.strip().lower()
        if lc_norm == "fp8":
            low_is_fp8 = True
            low_tag = "fp8"
        elif lc_norm == "nvfp4":
            low_micro = lower_codec_expr(
                ATOM_FP4_E2M1, direction="decode", skip_fwht=skip_fwht
            )
            low_tag = "nvfp4"
        else:
            raise ValueError(
                f"low_codec string must be 'fp8' or 'nvfp4', got {low_codec!r}"
            )
    else:
        low_micro = lower_codec_expr(low_codec, direction="decode", skip_fwht=skip_fwht)
        low_tag = f"codec{int(round(low_micro.effective_bpe * 100))}"

    if prog is not None:
        type_check_program(prog)
        if out_bf16 is None:
            o_atom = (
                prog.epilogue.out_type.primary_atom
                if prog.epilogue.out_type is not None
                else TensorAtom.BF16
            )
            out_bf16 = o_atom == TensorAtom.BF16
    elif out_bf16 is None:
        out_bf16 = True

    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=out_bf16
    )
    has_ep = bool(ep_fn_lines)

    if bm >= 128 and bn >= 128:
        warps_m, warps_n = 4, 2
    elif bm >= 128:
        warps_m, warps_n = 4, 1
    else:
        warps_m, warps_n = 2, 2
    total_warps = warps_m * warps_n
    threads = total_warps * 32
    warp_m16 = (bm // warps_m) // 16
    warp_n16 = (bn // warps_n) // 16

    # Stratum 0 (BF16): BK_HI = 32 (64B/row, 4 u128_t/row)
    bk_hi = 32
    bk_hi_v4 = bk_hi // 8  # 4
    k_steps_hi = bk_hi // 16  # 2
    stage_a_hi_v4 = bm * bk_hi_v4
    stage_b_hi_v4 = bn * bk_hi_v4
    smem_hi_bytes = stages * (stage_a_hi_v4 + stage_b_hi_v4) * 16
    lm_hi = _make_smem_layout_morphism(bm, bk_hi, elem_bytes=2)
    swz_hi_decl, swz_hi_tag = _emit_smem_swizzle_fn("tc_ms_swz_hi", lm_hi)

    if low_is_fp8:
        # Stratum 1 (FP8 E4M3): BK_LO = 64 (64B/row, 4 u128_t/row, 2 x m16n8k32)
        bk_lo = 64
        bk_lo_v4 = bk_lo // 16  # 4
        k_steps_lo = bk_lo // 32  # 2
        lm_lo = _make_smem_layout_morphism(bm, bk_lo, elem_bytes=1)
    else:
        # Stratum 1 (NVFP4 / CodecMicroIR): BK_LO = 64 BF16 (128B/row, 8 u128_t/row, 4 x m16n8k16)
        bk_lo = 64
        bk_lo_v4 = bk_lo // 8  # 8
        k_steps_lo = bk_lo // 16  # 4
        lm_lo = _make_smem_layout_morphism(bm, bk_lo, elem_bytes=2)
    stage_a_lo_v4 = bm * bk_lo_v4
    stage_b_lo_v4 = bn * bk_lo_v4
    smem_lo_bytes = stages * (stage_a_lo_v4 + stage_b_lo_v4) * 16
    smem_bytes = max(smem_hi_bytes, smem_lo_bytes)
    swz_lo_decl, swz_lo_tag = _emit_smem_swizzle_fn("tc_ms_swz_lo", lm_lo)

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    base_name = prog.name if prog is not None else "ms_gemm"
    kname = _sanitize_ident(
        kernel_name
        or f"sm120_tc_multistratum_{base_name}_bf16_{low_tag}_{bm}x{bn}_s{stages}_{ep_sig}"
    )

    o_ty = "uint16_t" if out_bf16 else "float"
    codec_fn_src: list[str] = []
    codec_fn_name = ""
    codec_call_str = ""

    if low_is_fp8:
        params: list[tuple[str, str, str]] = [
            ("const uint16_t* __restrict__ A_hi", "A_hi", "ptr"),
            ("const uint16_t* __restrict__ B_hi", "B_hi", "ptr"),
            ("const uint8_t* __restrict__ A_lo", "A_lo", "ptr"),
            ("const uint8_t* __restrict__ B_lo", "B_lo", "ptr"),
            (f"{o_ty}* __restrict__ O", "O", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t N", "N", "i32"),
            ("int32_t K_hi", "K_hi", "i32"),
            ("int32_t K_lo", "K_lo", "i32"),
            ("float scale_a_lo", "scale_a_lo", "f32"),
            ("float scale_b_lo", "scale_b_lo", "f32"),
            *ep_params,
        ]
    else:
        assert low_micro is not None
        codec_params, codec_call_args = _tc_codec_params_and_call_args(
            low_micro, "B_lo_", "blk_idx", "static_cast<int64_t>(kb)"
        )
        codec_fn_name = f"{kname}_decode_lo"
        codec_fn_src = [_TC_NVRTC_FP16_HELPERS, emit_codec_cuda(low_micro, codec_fn_name)]
        codec_call_str = ", ".join(
            [*codec_call_args, "static_cast<uint32_t>(lane)", "wa", "wb"]
        )
        params = [
            ("const uint16_t* __restrict__ A_hi", "A_hi", "ptr"),
            ("const uint16_t* __restrict__ B_hi", "B_hi", "ptr"),
            ("const uint16_t* __restrict__ A_lo", "A_lo", "ptr"),
            *codec_params,
            (f"{o_ty}* __restrict__ O", "O", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t N", "N", "i32"),
            ("int32_t K_hi", "K_hi", "i32"),
            ("int32_t K_lo", "K_lo", "i32"),
            *ep_params,
        ]
    sig_params = ",\n    ".join(p[0] for p in params)

    def _ep_wrap(val_expr: str, col_expr: str, idx_expr: str) -> str:
        if not has_ep:
            return val_expr
        return f"apply_tc_epilogue({val_expr}, {col_expr}, {idx_expr}{ep_call_suffix})"

    if out_bf16:
        store_pair_lines = [
            "    auto store_pair = [&](int32_t r, int32_t c0, float v0, float v1) {",
            "        if (r >= M || c0 >= N) return;",
            "        const int64_t idx0 = o_batch + static_cast<int64_t>(r) * N + c0;",
            f"        const float e0 = {_ep_wrap('v0', 'c0', 'idx0')};",
            "        if (c0 + 1 < N) {",
            f"            const float e1 = {_ep_wrap('v1', 'c0 + 1', 'idx0 + 1')};",
            "            if (vec_o) {",
            "                *reinterpret_cast<uint32_t*>(O + idx0) = pack_bf16x2(e0, e1);",
            "            } else {",
            "                O[idx0] = f32_to_bf16_rn(e0);",
            "                O[idx0 + 1] = f32_to_bf16_rn(e1);",
            "            }",
            "        } else {",
            "            O[idx0] = f32_to_bf16_rn(e0);",
            "        }",
            "    };",
        ]
    else:
        store_pair_lines = [
            "    auto store_pair = [&](int32_t r, int32_t c0, float v0, float v1) {",
            "        if (r >= M || c0 >= N) return;",
            "        const int64_t idx0 = o_batch + static_cast<int64_t>(r) * N + c0;",
            f"        O[idx0] = {_ep_wrap('v0', 'c0', 'idx0')};",
            "        if (c0 + 1 < N) {",
            f"            O[idx0 + 1] = {_ep_wrap('v1', 'c0 + 1', 'idx0 + 1')};",
            "        }",
            "    };",
        ]

    def _wait_lines(kvar: str, nvar: str) -> list[str]:
        if stages == 2:
            return ["            cp_async_wait<0>();", "            __syncthreads();"]
        wait_rem = stages - 2
        return [
            f"            if ({kvar} + {stages - 1} < {nvar}) {{",
            f"                cp_async_wait<{wait_rem}>();",
            "            } else {",
            "                cp_async_wait<0>();",
            "            }",
            "            __syncthreads();",
        ]

    # Stratum 1 loader + loop
    if low_is_fp8:
        lo_loader_lines = [
            f"__device__ __forceinline__ void tc_ms_load_lo_fp8_{bm}_{bk_lo}(",
            "    u128_t* __restrict__ smem, const uint8_t* __restrict__ src,",
            "    int32_t max_rows, int32_t K, int32_t r0, int32_t k0, int tid, int rows) {",
            f"    constexpr int BK_V4 = {bk_lo_v4};",
            f"    constexpr int THREADS = {threads};",
            "    const bool fast = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);",
            "    const int total_v4 = rows * BK_V4;",
            "    #pragma unroll",
            "    for (int idx = tid; idx < total_v4; idx += THREADS) {",
            "        const int r = idx / BK_V4;",
            "        const int c16 = idx - r * BK_V4;",
            "        const int32_t rg = r0 + r;",
            "        const int32_t kg = k0 + c16 * 16;",
            "        u128_t* dst = &smem[r * BK_V4 + tc_ms_swz_lo(r, c16)];",
            "        if (fast && rg < max_rows && kg + 15 < K) {",
            "            cp_async_16B(dst, src + static_cast<int64_t>(rg) * K + kg);",
            "        } else if (rg >= max_rows || kg >= K) {",
            "            cp_async_16B_zfill_u32(cvta_shared_u32(dst), src, 0);",
            "        } else {",
            "            uint8_t tmp[16];",
            "            #pragma unroll",
            "            for (int u = 0; u < 16; ++u) {",
            "                tmp[u] = (kg + u < K) ? src[static_cast<int64_t>(rg) * K + kg + u] : 0U;",
            "            }",
            "            *dst = *reinterpret_cast<const u128_t*>(tmp);",
            "        }",
            "    }",
            "}",
        ]
        stratum1_lines = [
            "    // Stratum 1: FP8 E4M3 bulk [K_hi..K) accumulated directly into the SAME rC",
            "    const int32_t num_k_lo = (K_lo > 0) ? ((K_lo + BK_LO - 1) / BK_LO) : 0;",
            "    const float scale_lo = scale_a_lo * scale_b_lo;",
            "    if (num_k_lo > 0 && scale_lo != 0.0f) {",
            "        __syncthreads();",
            "        if (scale_lo != 1.0f) {",
            "            const float inv_s = 1.0f / scale_lo;",
            "            #pragma unroll",
            "            for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                #pragma unroll",
            "                for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
            "                    rC[mi][nj][0] *= inv_s; rC[mi][nj][1] *= inv_s;",
            "                    rC[mi][nj][2] *= inv_s; rC[mi][nj][3] *= inv_s;",
            "                }",
            "            }",
            "        }",
            "        u128_t* sA_lo_all = smem_raw;",
            "        u128_t* sB_lo_all = smem_raw + STAGES * STAGE_A_LO_V4;",
            "        const uint8_t* A_lo_b = A_lo + static_cast<int64_t>(b) * M * K_lo;",
            "        const uint8_t* B_lo_b = B_lo + static_cast<int64_t>(b) * N * K_lo;",
            "        #pragma unroll",
            "        for (int st = 0; st < STAGES - 1; ++st) {",
            "            if (st < num_k_lo) {",
            f"                tc_ms_load_lo_fp8_{bm}_{bk_lo}(sA_lo_all + st * STAGE_A_LO_V4, A_lo_b, M, K_lo, m0, st * BK_LO, tid, BM);",
            f"                tc_ms_load_lo_fp8_{bm}_{bk_lo}(sB_lo_all + st * STAGE_B_LO_V4, B_lo_b, N, K_lo, n0, st * BK_LO, tid, BN);",
            "                cp_async_commit();",
            "            }",
            "        }",
            "        for (int32_t kt_blk = 0; kt_blk < num_k_lo; ++kt_blk) {",
            "            const int cur_st = kt_blk % STAGES;",
            *_wait_lines("kt_blk", "num_k_lo"),
            "            const int32_t next_kt = kt_blk + (STAGES - 1);",
            "            if (next_kt < num_k_lo) {",
            "                const int nxt_st = next_kt % STAGES;",
            f"                tc_ms_load_lo_fp8_{bm}_{bk_lo}(sA_lo_all + nxt_st * STAGE_A_LO_V4, A_lo_b, M, K_lo, m0, next_kt * BK_LO, tid, BM);",
            f"                tc_ms_load_lo_fp8_{bm}_{bk_lo}(sB_lo_all + nxt_st * STAGE_B_LO_V4, B_lo_b, N, K_lo, n0, next_kt * BK_LO, tid, BN);",
            "                cp_async_commit();",
            "            }",
            "            const u128_t* sA = sA_lo_all + cur_st * STAGE_A_LO_V4;",
            "            const u128_t* sB = sB_lo_all + cur_st * STAGE_B_LO_V4;",
            "            #pragma unroll",
            "            for (int ks = 0; ks < K_STEPS_LO; ++ks) {",
            "                uint32_t ra[WARP_M16][4];",
            "                #pragma unroll",
            "                for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                    const int r = m_off + mi * 16 + a_r;",
            "                    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],",
            "                                &sA[r * BK_LO_V4 + tc_ms_swz_lo(r, ks * 2 + a_c)]);",
            "                }",
            "                #pragma unroll",
            "                for (int np = 0; np < WARP_N16; ++np) {",
            "                    const int r = n_off + np * 16 + b_r;",
            "                    uint32_t b0, b1, b2, b3;",
            "                    ldmatrix_x4(b0, b1, b2, b3,",
            "                                &sB[r * BK_LO_V4 + tc_ms_swz_lo(r, ks * 2 + b_c)]);",
            "                    #pragma unroll",
            "                    for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                        mma_fp8_e4m3_m16n8k32(",
            "                            rC[mi][2 * np][0], rC[mi][2 * np][1], rC[mi][2 * np][2], rC[mi][2 * np][3],",
            "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
            "                        mma_fp8_e4m3_m16n8k32(",
            "                            rC[mi][2 * np + 1][0], rC[mi][2 * np + 1][1], rC[mi][2 * np + 1][2], rC[mi][2 * np + 1][3],",
            "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
            "                    }",
            "                }",
            "            }",
            "        }",
            "        if (scale_lo != 1.0f) {",
            "            #pragma unroll",
            "            for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                #pragma unroll",
            "                for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
            "                    rC[mi][nj][0] *= scale_lo; rC[mi][nj][1] *= scale_lo;",
            "                    rC[mi][nj][2] *= scale_lo; rC[mi][nj][3] *= scale_lo;",
            "                }",
            "            }",
            "        }",
            "    }",
        ]
    else:
        lo_loader_lines = [
            f"__device__ __forceinline__ void tc_ms_load_lo_bf16_{bm}_{bk_lo}(",
            "    u128_t* __restrict__ smem, const uint16_t* __restrict__ src,",
            "    int32_t max_rows, int32_t K, int32_t r0, int32_t k0, int tid, int rows) {",
            f"    constexpr int BK_V4 = {bk_lo_v4};",
            f"    constexpr int THREADS = {threads};",
            "    const bool fast = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);",
            "    const int total_v4 = rows * BK_V4;",
            "    #pragma unroll",
            "    for (int idx = tid; idx < total_v4; idx += THREADS) {",
            "        const int r = idx / BK_V4;",
            "        const int c16 = idx - r * BK_V4;",
            "        const int32_t rg = r0 + r;",
            "        const int32_t kg = k0 + c16 * 8;",
            "        u128_t* dst = &smem[r * BK_V4 + tc_ms_swz_lo(r, c16)];",
            "        if (fast && rg < max_rows && kg + 7 < K) {",
            "            cp_async_16B(dst, src + static_cast<int64_t>(rg) * K + kg);",
            "        } else if (rg >= max_rows || kg >= K) {",
            "            cp_async_16B_zfill_u32(cvta_shared_u32(dst), src, 0);",
            "        } else {",
            "            uint16_t tmp[8];",
            "            #pragma unroll",
            "            for (int u = 0; u < 8; ++u) {",
            "                tmp[u] = (kg + u < K) ? src[static_cast<int64_t>(rg) * K + kg + u] : 0U;",
            "            }",
            "            *dst = *reinterpret_cast<const u128_t*>(tmp);",
            "        }",
            "    }",
            "}",
        ]
        stratum1_lines = [
            "    // Stratum 1: CodecMicroIR-staged (NVFP4) bulk [K_hi..K) accumulated directly into the SAME rC",
            "    const int32_t num_k_lo = (K_lo > 0) ? ((K_lo + BK_LO - 1) / BK_LO) : 0;",
            "    if (num_k_lo > 0) {",
            "        __syncthreads();",
            "        u128_t* sA_lo_all = smem_raw;",
            "        u128_t* sB_lo_all = smem_raw + STAGES * STAGE_A_LO_V4;",
            "        const uint16_t* A_lo_b = A_lo + static_cast<int64_t>(b) * M * K_lo;",
            "        const int32_t n_blocks_lo = K_lo >> 6;",
            "        auto decode_b_lo_tile = [&](u128_t* __restrict__ sB_dst, int32_t kb) {",
            "            #pragma unroll",
            f"            for (int r = warp; r < BN; r += {total_warps}) {{",
            "                const int32_t rg = n0 + r;",
            "                uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sB_dst[r * BK_LO_V4 + tc_ms_swz_lo(r, lane >> 2)]);",
            "                if (rg < N && kb < n_blocks_lo) {",
            "                    const int64_t blk_idx = (static_cast<int64_t>(b) * N + rg) * n_blocks_lo + kb;",
            "                    float wa = 0.0f;",
            "                    float wb = 0.0f;",
            f"                    {codec_fn_name}({codec_call_str});",
            "                    dst_u32[lane & 3] = pack_bf16x2(wa, wb);",
            "                } else {",
            "                    dst_u32[lane & 3] = 0U;",
            "                }",
            "            }",
            "        };",
            "        #pragma unroll",
            "        for (int st = 0; st < STAGES - 1; ++st) {",
            "            if (st < num_k_lo) {",
            f"                tc_ms_load_lo_bf16_{bm}_{bk_lo}(sA_lo_all + st * STAGE_A_LO_V4, A_lo_b, M, K_lo, m0, st * BK_LO, tid, BM);",
            "                cp_async_commit();",
            "                decode_b_lo_tile(sB_lo_all + st * STAGE_B_LO_V4, st);",
            "            }",
            "        }",
            "        for (int32_t kt_blk = 0; kt_blk < num_k_lo; ++kt_blk) {",
            "            const int cur_st = kt_blk % STAGES;",
            *_wait_lines("kt_blk", "num_k_lo"),
            "            const int32_t next_kt = kt_blk + (STAGES - 1);",
            "            if (next_kt < num_k_lo) {",
            "                const int nxt_st = next_kt % STAGES;",
            f"                tc_ms_load_lo_bf16_{bm}_{bk_lo}(sA_lo_all + nxt_st * STAGE_A_LO_V4, A_lo_b, M, K_lo, m0, next_kt * BK_LO, tid, BM);",
            "                cp_async_commit();",
            "            }",
            "            const u128_t* sA = sA_lo_all + cur_st * STAGE_A_LO_V4;",
            "            const u128_t* sB = sB_lo_all + cur_st * STAGE_B_LO_V4;",
            "            #pragma unroll",
            "            for (int ks = 0; ks < K_STEPS_LO; ++ks) {",
            "                uint32_t ra[WARP_M16][4];",
            "                #pragma unroll",
            "                for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                    const int r = m_off + mi * 16 + a_r;",
            "                    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],",
            "                                &sA[r * BK_LO_V4 + tc_ms_swz_lo(r, ks * 2 + a_c)]);",
            "                }",
            "                #pragma unroll",
            "                for (int np = 0; np < WARP_N16; ++np) {",
            "                    const int r = n_off + np * 16 + b_r;",
            "                    uint32_t b0, b1, b2, b3;",
            "                    ldmatrix_x4(b0, b1, b2, b3,",
            "                                &sB[r * BK_LO_V4 + tc_ms_swz_lo(r, ks * 2 + b_c)]);",
            "                    #pragma unroll",
            "                    for (int mi = 0; mi < WARP_M16; ++mi) {",
            "                        mma_bf16_m16n8k16(",
            "                            rC[mi][2 * np][0], rC[mi][2 * np][1], rC[mi][2 * np][2], rC[mi][2 * np][3],",
            "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
            "                        mma_bf16_m16n8k16(",
            "                            rC[mi][2 * np + 1][0], rC[mi][2 * np + 1][1], rC[mi][2 * np + 1][2], rC[mi][2 * np + 1][3],",
            "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
            "                    }",
            "                }",
            "            }",
            "            if (next_kt < num_k_lo) {",
            "                const int nxt_st = next_kt % STAGES;",
            "                decode_b_lo_tile(sB_lo_all + nxt_st * STAGE_B_LO_V4, next_kt);",
            "            }",
            "        }",
            "    }",
        ]

    body_lines = [
        _TC_NVRTC_PRELUDE,
        *codec_fn_src,
        swz_hi_decl,
        swz_lo_decl,
        *ep_fn_lines,
        f"__device__ __forceinline__ void tc_ms_load_hi_bf16_{bm}_{bk_hi}(",
        "    u128_t* __restrict__ smem, const uint16_t* __restrict__ src,",
        "    int32_t max_rows, int32_t K, int32_t r0, int32_t k0, int tid, int rows) {",
        f"    constexpr int BK_V4 = {bk_hi_v4};",
        f"    constexpr int THREADS = {threads};",
        "    const bool fast = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);",
        "    const int total_v4 = rows * BK_V4;",
        "    #pragma unroll",
        "    for (int idx = tid; idx < total_v4; idx += THREADS) {",
        "        const int r = idx / BK_V4;",
        "        const int c16 = idx - r * BK_V4;",
        "        const int32_t rg = r0 + r;",
        "        const int32_t kg = k0 + c16 * 8;",
        "        u128_t* dst = &smem[r * BK_V4 + tc_ms_swz_hi(r, c16)];",
        "        if (fast && rg < max_rows && kg + 7 < K) {",
        "            cp_async_16B(dst, src + static_cast<int64_t>(rg) * K + kg);",
        "        } else if (rg >= max_rows || kg >= K) {",
        "            cp_async_16B_zfill_u32(cvta_shared_u32(dst), src, 0);",
        "        } else {",
        "            uint16_t tmp[8];",
        "            #pragma unroll",
        "            for (int u = 0; u < 8; ++u) {",
        "                tmp[u] = (kg + u < K) ? src[static_cast<int64_t>(rg) * K + kg + u] : 0U;",
        "            }",
        "            *dst = *reinterpret_cast<const u128_t*>(tmp);",
        "        }",
        "    }",
        "}",
        *lo_loader_lines,
        f'extern "C" __global__ void __launch_bounds__({threads})',
        f"{kname}(",
        f"    {sig_params}) {{",
        f"    constexpr int BM = {bm};",
        f"    constexpr int BN = {bn};",
        f"    constexpr int BK_HI = {bk_hi};",
        f"    constexpr int BK_LO = {bk_lo};",
        f"    constexpr int STAGES = {stages};",
        f"    constexpr int BK_HI_V4 = {bk_hi_v4};",
        f"    constexpr int BK_LO_V4 = {bk_lo_v4};",
        f"    constexpr int K_STEPS_HI = {k_steps_hi};",
        f"    constexpr int K_STEPS_LO = {k_steps_lo};",
        f"    constexpr int WARPS_N = {warps_n};",
        f"    constexpr int WARP_M16 = {warp_m16};",
        f"    constexpr int WARP_N16 = {warp_n16};",
        f"    constexpr int STAGE_A_HI_V4 = {stage_a_hi_v4};",
        f"    constexpr int STAGE_B_HI_V4 = {stage_b_hi_v4};",
        f"    constexpr int STAGE_A_LO_V4 = {stage_a_lo_v4};",
        f"    constexpr int STAGE_B_LO_V4 = {stage_b_lo_v4};",
        "    extern __shared__ u128_t smem_raw[];",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch) return;",
        "    const int32_t gm = static_cast<int32_t>(gridDim.y);",
        "    const int32_t gn = static_cast<int32_t>(gridDim.x);",
        "    const int32_t linear = static_cast<int32_t>(blockIdx.y) * gn + static_cast<int32_t>(blockIdx.x);",
        "    const int32_t grp_sz = 8 * gn;",
        "    const int32_t grp_id = linear / grp_sz;",
        "    const int32_t first_m = grp_id * 8;",
        "    const int32_t grp_m = (gm - first_m < 8) ? (gm - first_m) : 8;",
        "    const int32_t in_grp = linear % grp_sz;",
        "    const int32_t bm_id = first_m + (in_grp % grp_m);",
        "    const int32_t bn_id = in_grp / grp_m;",
        "    const int32_t m0 = bm_id * BM;",
        "    const int32_t n0 = bn_id * BN;",
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int warp_m = warp / WARPS_N;",
        "    const int warp_n = warp - warp_m * WARPS_N;",
        "    const int m_off = warp_m * (WARP_M16 * 16);",
        "    const int n_off = warp_n * (WARP_N16 * 16);",
        "    const int64_t o_batch = static_cast<int64_t>(b) * M * N;",
        "    // Single shared FP32 register accumulator tile for BOTH strata!",
        "    float rC[WARP_M16][WARP_N16 * 2][4];",
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        "            rC[mi][nj][0] = 0.0f; rC[mi][nj][1] = 0.0f;",
        "            rC[mi][nj][2] = 0.0f; rC[mi][nj][3] = 0.0f;",
        "        }",
        "    }",
        "    const int a_r = lane & 15;",
        "    const int a_c = lane >> 4;",
        "    const int b_mat = lane >> 3;",
        "    const int b_r = (b_mat >> 1) * 8 + (lane & 7);",
        "    const int b_c = b_mat & 1;",
        "    // Stratum 0: BF16 outliers [0..K_hi) via mma.sync.m16n8k16",
        "    const int32_t num_k_hi = (K_hi > 0) ? ((K_hi + BK_HI - 1) / BK_HI) : 0;",
        "    if (num_k_hi > 0) {",
        "        u128_t* sA_hi_all = smem_raw;",
        "        u128_t* sB_hi_all = smem_raw + STAGES * STAGE_A_HI_V4;",
        "        const uint16_t* A_hi_b = A_hi + static_cast<int64_t>(b) * M * K_hi;",
        "        const uint16_t* B_hi_b = B_hi + static_cast<int64_t>(b) * N * K_hi;",
        "        #pragma unroll",
        "        for (int st = 0; st < STAGES - 1; ++st) {",
        "            if (st < num_k_hi) {",
        f"                tc_ms_load_hi_bf16_{bm}_{bk_hi}(sA_hi_all + st * STAGE_A_HI_V4, A_hi_b, M, K_hi, m0, st * BK_HI, tid, BM);",
        f"                tc_ms_load_hi_bf16_{bm}_{bk_hi}(sB_hi_all + st * STAGE_B_HI_V4, B_hi_b, N, K_hi, n0, st * BK_HI, tid, BN);",
        "                cp_async_commit();",
        "            }",
        "        }",
        "        for (int32_t kt_blk = 0; kt_blk < num_k_hi; ++kt_blk) {",
        "            const int cur_st = kt_blk % STAGES;",
        *_wait_lines("kt_blk", "num_k_hi"),
        "            const int32_t next_kt = kt_blk + (STAGES - 1);",
        "            if (next_kt < num_k_hi) {",
        "                const int nxt_st = next_kt % STAGES;",
        f"                tc_ms_load_hi_bf16_{bm}_{bk_hi}(sA_hi_all + nxt_st * STAGE_A_HI_V4, A_hi_b, M, K_hi, m0, next_kt * BK_HI, tid, BM);",
        f"                tc_ms_load_hi_bf16_{bm}_{bk_hi}(sB_hi_all + nxt_st * STAGE_B_HI_V4, B_hi_b, N, K_hi, n0, next_kt * BK_HI, tid, BN);",
        "                cp_async_commit();",
        "            }",
        "            const u128_t* sA = sA_hi_all + cur_st * STAGE_A_HI_V4;",
        "            const u128_t* sB = sB_hi_all + cur_st * STAGE_B_HI_V4;",
        "            #pragma unroll",
        "            for (int ks = 0; ks < K_STEPS_HI; ++ks) {",
        "                uint32_t ra[WARP_M16][4];",
        "                #pragma unroll",
        "                for (int mi = 0; mi < WARP_M16; ++mi) {",
        "                    const int r = m_off + mi * 16 + a_r;",
        "                    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],",
        "                                &sA[r * BK_HI_V4 + tc_ms_swz_hi(r, ks * 2 + a_c)]);",
        "                }",
        "                #pragma unroll",
        "                for (int np = 0; np < WARP_N16; ++np) {",
        "                    const int r = n_off + np * 16 + b_r;",
        "                    uint32_t b0, b1, b2, b3;",
        "                    ldmatrix_x4(b0, b1, b2, b3,",
        "                                &sB[r * BK_HI_V4 + tc_ms_swz_hi(r, ks * 2 + b_c)]);",
        "                    #pragma unroll",
        "                    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "                        mma_bf16_m16n8k16(",
        "                            rC[mi][2 * np][0], rC[mi][2 * np][1], rC[mi][2 * np][2], rC[mi][2 * np][3],",
        "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
        "                        mma_bf16_m16n8k16(",
        "                            rC[mi][2 * np + 1][0], rC[mi][2 * np + 1][1], rC[mi][2 * np + 1][2], rC[mi][2 * np + 1][3],",
        "                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
        "                    }",
        "                }",
        "            }",
        "        }",
        "    }",
        *stratum1_lines,
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const int32_t m_base = m0 + m_off;",
        "    const int32_t n_base = n0 + n_off;",
        "    const bool vec_o = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(O) & 3ULL) == 0ULL);",
        "    (void)vec_o;",
        *store_pair_lines,
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        const int32_t r0 = m_base + mi * 16 + gid;",
        "        const int32_t r1 = r0 + 8;",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        "            const int32_t c0 = n_base + nj * 8 + tid4 * 2;",
        "            store_pair(r0, c0, rC[mi][nj][0], rC[mi][nj][1]);",
        "            store_pair(r1, c0, rC[mi][nj][2], rC[mi][nj][3]);",
        "        }",
        "    }",
        "}",
    ]
    cuda_source = "\n".join(body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    feat_list = [
        "multistratum_single_rc",
        "stratum0:mma.sync.m16n8k16.bf16",
        (
            "stratum1:mma.sync.m16n8k32.e4m3"
            if low_is_fp8
            else f"stratum1:codec_micro_ir({low_tag})+mma.sync.m16n8k16.bf16"
        ),
        swz_hi_tag,
        swz_lo_tag,
        f"tile={bm}x{bn}",
        f"k_bf16={int(k_bf16)}",
        f"k_low={int(k_low)}",
        "out:bf16" if out_bf16 else "out:f32",
        *ep_feats,
    ]
    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=sha,
        kernel_kind="tc_multistratum_gemm",
        tile_config=(
            ("bm", bm),
            ("bn", bn),
            ("bk_hi", bk_hi),
            ("bk_lo", bk_lo),
            ("k_bf16", int(k_bf16)),
            ("k_low", int(k_low)),
            ("low_codec", low_tag),
            ("stages", stages),
            ("warps_m", warps_m),
            ("warps_n", warps_n),
        ),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(threads, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(feat_list),
    )


# ---------------------------------------------------------------------------
# 2g. Gemma-4 SHARED_PAYLOAD_DUAL_VIEW Tensor-Core FlashAttention
#     (Single KV Pool U -> K = RoPE(RMSNorm(U, w_k)), V = U)
# ---------------------------------------------------------------------------


def lower_tc_dual_view_fa_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    bq: int = 64,
    bkv: int = 64,
    head_dim: int | None = None,
    causal: bool | None = None,
    softcap: float | None = None,
    window_size: int | None = None,
    scale: float | None = None,
    causal_diag: int | None = None,
    norm_eps: float = 1e-6,
    rope_style: str = "neox",
    save_lse: bool | None = None,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    """Lower Gemma-4 ``SHARED_PAYLOAD_DUAL_VIEW`` Tensor-Core FlashAttention to SM120 CUDA.

    Reads ONLY a **single shared KV buffer ``U[BH, KV, D]``** (halving KV DRAM bandwidth
    and memory), computes on-the-fly ``K_tile = RoPE(RMSNorm(U_tile, w_k), cos, sin)``
    into XOR-swizzled SMEM for ``S = Q @ K^T`` while using raw ``U_tile`` directly for
    ``O += P @ V`` via ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``.
    """
    if bq != 64:
        raise ValueError(f"bq must be 64 (4 warps x 16 Q-rows), got bq={bq}")
    if bkv not in (32, 64):
        raise ValueError(f"bkv must be in {{32, 64}}, got bkv={bkv}")
    r_style = str(rope_style).strip().lower()
    if r_style not in ("neox", "interleaved"):
        raise ValueError(f"rope_style must be 'neox' or 'interleaved', got {rope_style!r}")
    if prog is not None:
        type_check_program(prog)

    ir_hd = 64
    ir_causal = True
    ir_causal_diag = 1
    ir_window = 0
    ir_softcap = 0.0
    ir_scale: float | None = None
    ir_save_lse = True

    if prog is not None:
        meta = dict(prog.metadata)
        ep_pd = dict(prog.epilogue.params)
        if "D_k" in meta:
            ir_hd = int(meta["D_k"])
        elif prog.inputs:
            ir_hd = int(prog.inputs[0].shape[-1])
        score_node = next(
            (n for n in prog.fold.body if isinstance(n, MapCoordNode)), None
        )
        if score_node is not None:
            g_causal, g_diag, g_win = _extract_guard_bounds(score_node.guard)
            sm_pd = dict(score_node.params)
            ir_causal = bool(sm_pd.get("causal", g_causal))
            ir_causal_diag = int(sm_pd.get("causal_diag", g_diag))
            ir_window = int(sm_pd.get("window_size", g_win))
            ir_softcap = float(sm_pd.get("softcap", meta.get("softcap", 0.0)))
            if "scale" in sm_pd:
                ir_scale = float(sm_pd["scale"])
        else:
            ir_causal = bool(meta.get("causal", True))
            ir_window = int(meta.get("window_size", 0))
            ir_softcap = float(meta.get("softcap", 0.0))
        ir_save_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", True)))

    eff_hd = int(ir_hd if head_dim is None else head_dim)
    if eff_hd not in (64, 128):
        raise ValueError(f"head_dim must be in {{64, 128}}, got head_dim={eff_hd}")
    eff_causal = bool(ir_causal if causal is None else causal)
    eff_diag = int(ir_causal_diag if causal_diag is None else causal_diag)
    eff_window = int(ir_window if window_size is None else window_size)
    eff_softcap = float(ir_softcap if softcap is None else softcap)
    eff_scale = float(
        (1.0 / math.sqrt(eff_hd))
        if (scale is None and ir_scale is None)
        else (ir_scale if scale is None else scale)
    )
    eff_save_lse = bool(ir_save_lse if save_lse is None else save_lse)
    has_softcap = eff_softcap > 0.0
    has_window = eff_window > 0

    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=True
    )
    has_ep = bool(ep_fn_lines)

    d16 = eff_hd // 8
    half_d = eff_hd // 2
    pairs_per_lane = half_d // 32  # 1 for D=64, 2 for D=128
    k_tiles = eff_hd // 16
    d_n8 = eff_hd // 8
    kv_n8 = bkv // 8
    kv_k16 = bkv // 16
    rows_per_it = 128 // d16
    load_iters = bkv // rows_per_it
    smem_it_bytes = rows_per_it * d16 * 16
    row16_bytes = 16 * d16 * 16
    # sK + double-buffered sU[2] (sU0, sU1): 3 * BKV * D16 * 16 bytes
    smem_bytes = 3 * bkv * d16 * 16

    log2e = 1.4426950408889634074
    ln2 = 0.6931471805599453094
    scale_l2 = eff_scale * log2e
    inv_d = 1.0 / float(eff_hd)

    dv_smem_layout = _make_smem_layout_morphism(bkv, eff_hd, elem_bytes=2)
    swz_fn_decl, swz_tag = _emit_smem_swizzle_fn("tc_dv_swz16", dv_smem_layout)

    tag_parts = [f"d{eff_hd}", f"q{bq}kv{bkv}", r_style]
    if eff_causal:
        tag_parts.append("causal")
    if has_window:
        tag_parts.append(f"win{eff_window}")
    if has_softcap:
        tag_parts.append(f"cap{eff_softcap:g}".replace(".", "p"))
    if eff_save_lse:
        tag_parts.append("lse")
    if eff_eps:
        tag_parts.append("_".join(op.kind for op in eff_eps))

    base_name = prog.name if prog is not None else "dual_view_fa"
    kname = _sanitize_ident(
        kernel_name or f"sm120_tc_dv_fa_{base_name}_{'_'.join(tag_parts)}"
    )

    # Single shared KV buffer U (NO separate K/V buffers!)
    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"),
        ("const uint16_t* __restrict__ U", "U", "ptr"),
        ("const float* __restrict__ w_k", "w_k", "ptr"),
        ("const float* __restrict__ cos_buf", "cos_buf", "ptr"),
        ("const float* __restrict__ sin_buf", "sin_buf", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"),
    ]
    if eff_save_lse:
        params.append(("float* __restrict__ LSE", "LSE", "ptr"))
    params.extend(
        [
            ("int32_t batch", "batch", "i32"),
            ("int32_t Q_len", "Q_len", "i32"),
            ("int32_t KV_len", "KV_len", "i32"),
            *ep_params,
        ]
    )
    sig_params = ",\n    ".join(p[0] for p in params)

    bounds_lines: list[str] = [
        "    int32_t k_beg = 0;",
        "    int32_t k_end = KV_len;",
    ]
    if eff_causal:
        bounds_lines.extend(
            [
                f"    const int32_t c_end = q0 + {bq - 1 + eff_diag};",
                "    if (c_end < k_end) k_end = (c_end > 0) ? c_end : 0;",
            ]
        )
    if has_window:
        bounds_lines.extend(
            [
                f"    const int32_t w_lo = q0 - {eff_window - 1};",
                "    if (w_lo > k_beg) k_beg = w_lo;",
            ]
        )
        if not eff_causal:
            bounds_lines.extend(
                [
                    f"    const int32_t w_hi = q0 + {bq - 1 + eff_window};",
                    "    if (w_hi < k_end) k_end = w_hi;",
                ]
            )
    bounds_lines.extend(
        [
            f"    const int32_t t_beg = k_beg / {bkv};",
            f"    const int32_t t_end = (k_end + {bkv - 1}) / {bkv};",
            "    int32_t inner_beg = t_beg;",
            f"    int32_t k_full_end = (KV_len / {bkv}) * {bkv};",
        ]
    )
    if eff_causal:
        bounds_lines.extend(
            [
                f"    const int32_t c_full = q0 + {eff_diag};",
                f"    const int32_t c_full_al = (c_full > 0) ? (c_full & ~({bkv} - 1)) : 0;",
                "    if (c_full_al < k_full_end) k_full_end = c_full_al;",
            ]
        )
    if has_window:
        bounds_lines.extend(
            [
                f"    const int32_t w_inner_k = q0 + {bq - 1} - {eff_window - 1};",
                "    if (w_inner_k > 0) {",
                f"        const int32_t wb = (w_inner_k + {bkv - 1}) / {bkv};",
                "        if (wb > inner_beg) inner_beg = wb;",
                "    }",
            ]
        )
        if not eff_causal:
            bounds_lines.extend(
                [
                    f"    const int32_t w_full_hi = q0 + {eff_window};",
                    f"    const int32_t w_full_al = (w_full_hi > 0) ? (w_full_hi & ~({bkv} - 1)) : 0;",
                    "    if (w_full_al < k_full_end) k_full_end = w_full_al;",
                ]
            )
    bounds_lines.extend(
        [
            f"    int32_t inner_end = k_full_end / {bkv};",
            "    if (inner_end > t_end) inner_end = t_end;",
            "    if (inner_end < inner_beg) inner_end = inner_beg;",
        ]
    )

    col_lo_expr = "pair_i" if r_style == "neox" else "(pair_i * 2)"
    col_hi_expr = "(pair_i + HALF_D)" if r_style == "neox" else "(pair_i * 2 + 1)"

    transform_u_to_k_lines = [
        "    auto transform_u_to_k = [&](const u128_t* __restrict__ sU_src, u128_t* __restrict__ sK_dst, int32_t k0) {",
        "        #pragma unroll",
        "        for (int r = warp; r < BKV; r += 4) {",
        "            const int32_t pos = k0 + r;",
        "            float u_lo[PAIRS_PER_LANE];",
        "            float u_hi[PAIRS_PER_LANE];",
        "            float sq = 0.0f;",
        "            #pragma unroll",
        "            for (int p = 0; p < PAIRS_PER_LANE; ++p) {",
        "                const int pair_i = lane + p * 32;",
        f"                const int col_lo = {col_lo_expr};",
        f"                const int col_hi = {col_hi_expr};",
        "                const uint16_t* slot_lo = reinterpret_cast<const uint16_t*>(&sU_src[r * D16 + tc_dv_swz16(r, col_lo >> 3)]);",
        "                const uint16_t* slot_hi = reinterpret_cast<const uint16_t*>(&sU_src[r * D16 + tc_dv_swz16(r, col_hi >> 3)]);",
        "                const float vl = bf16_to_f32(slot_lo[col_lo & 7]);",
        "                const float vh = bf16_to_f32(slot_hi[col_hi & 7]);",
        "                u_lo[p] = vl;",
        "                u_hi[p] = vh;",
        "                sq = fmaf(vl, vl, fmaf(vh, vh, sq));",
        "            }",
        *_emit_xor_reduce_stmts("sq", "sum", _SM120_FULL_WARP_XOR_MASKS_DESC, indent="            "),
        f"            const float inv_rms = rsqrtf(sq * {_fmt_f32(inv_d)} + {_fmt_f32(norm_eps)});",
        "            #pragma unroll",
        "            for (int p = 0; p < PAIRS_PER_LANE; ++p) {",
        "                const int pair_i = lane + p * 32;",
        f"                const int col_lo = {col_lo_expr};",
        f"                const int col_hi = {col_hi_expr};",
        "                uint16_t* dst_lo = reinterpret_cast<uint16_t*>(&sK_dst[r * D16 + tc_dv_swz16(r, col_lo >> 3)]);",
        "                uint16_t* dst_hi = reinterpret_cast<uint16_t*>(&sK_dst[r * D16 + tc_dv_swz16(r, col_hi >> 3)]);",
        "                if (pos < KV_len) {",
        "                    const float wl = (w_k != nullptr) ? w_k[col_lo] : 1.0f;",
        "                    const float wh = (w_k != nullptr) ? w_k[col_hi] : 1.0f;",
        "                    const float nl = u_lo[p] * inv_rms * wl;",
        "                    const float nh = u_hi[p] * inv_rms * wh;",
        "                    const int64_t r_idx = static_cast<int64_t>(pos) * HALF_D + pair_i;",
        "                    const float cv = cos_buf[r_idx];",
        "                    const float sv = sin_buf[r_idx];",
        "                    const float kl = fmaf(nl, cv, -nh * sv);",
        "                    const float kh = fmaf(nh, cv, nl * sv);",
        "                    dst_lo[col_lo & 7] = f32_to_bf16_rn(kl);",
        "                    dst_hi[col_hi & 7] = f32_to_bf16_rn(kh);",
        "                } else {",
        "                    dst_lo[col_lo & 7] = 0U;",
        "                    dst_hi[col_hi & 7] = 0U;",
        "                }",
        "            }",
        "        }",
        "    };",
    ]

    def _emit_dv_softmax_step(is_inner: bool) -> list[str]:
        lines: list[str] = [
            "        float rm0 = -1.0e30f, rm1 = -1.0e30f;",
            "        #pragma unroll",
            f"        for (int n = 0; n < {kv_n8}; ++n) {{",
        ]
        if is_inner and not has_softcap:
            lines.extend(
                [
                    "            rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));",
                    "            rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));",
                ]
            )
        else:
            if not is_inner:
                lines.append("            const int32_t kg_a = k0 + n * 8 + tid4 * 2;")
                lines.append("            const int32_t kg_b = kg_a + 1;")

            def _logit_expr(s_expr: str, q_expr: str, k_expr: str) -> str:
                if has_softcap:
                    cap_l2_lit = _fmt_f32(eff_softcap * log2e)
                    scale_inv_cap_lit = _fmt_f32(eff_scale / eff_softcap)
                    val_expr = f"(tanhf({s_expr} * {scale_inv_cap_lit}) * {cap_l2_lit})"
                else:
                    val_expr = f"({s_expr} * {_fmt_f32(scale_l2)})"
                if is_inner:
                    return val_expr
                conds = [f"{k_expr} >= KV_len"]
                if eff_causal:
                    conds.append(f"{k_expr} >= {q_expr} + {eff_diag}")
                if has_window:
                    conds.append(f"{q_expr} - {k_expr} >= {eff_window}")
                    if not eff_causal:
                        conds.append(f"{k_expr} - {q_expr} >= {eff_window}")
                return f"(({' || '.join(conds)}) ? -1.0e30f : {val_expr})"

            lines.extend(
                [
                    f"            sp.s[n][0] = {_logit_expr('sp.s[n][0]', 'qg0', 'kg_a')};",
                    f"            sp.s[n][1] = {_logit_expr('sp.s[n][1]', 'qg0', 'kg_b')};",
                    f"            sp.s[n][2] = {_logit_expr('sp.s[n][2]', 'qg1', 'kg_a')};",
                    f"            sp.s[n][3] = {_logit_expr('sp.s[n][3]', 'qg1', 'kg_b')};",
                    "            rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));",
                    "            rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));",
                ]
            )

        lines.extend(
            [
                "        }",
                *_emit_xor_reduce_stmts("rm0", "max", _SM120_QUAD_XOR_MASKS),
                *_emit_xor_reduce_stmts("rm1", "max", _SM120_QUAD_XOR_MASKS),
            ]
        )
        if is_inner and not has_softcap:
            lines.extend(
                [
                    f"        rm0 *= {_fmt_f32(scale_l2)};",
                    f"        rm1 *= {_fmt_f32(scale_l2)};",
                ]
            )

        lines.extend(
            [
                "        if (rm0 > -1.0e20f) {",
                "            if (m0 <= -1.0e20f) {",
                "                m0 = rm0;",
                "            } else if (rm0 > m0) {",
                "                const float a0 = exp2f(m0 - rm0);",
                "                l0 *= a0;",
                "                #pragma unroll",
                f"                for (int d = 0; d < {d_n8}; ++d) {{ rO[d][0] *= a0; rO[d][1] *= a0; }}",
                "                m0 = rm0;",
                "            }",
                "        }",
                "        if (rm1 > -1.0e20f) {",
                "            if (m1 <= -1.0e20f) {",
                "                m1 = rm1;",
                "            } else if (rm1 > m1) {",
                "                const float a1 = exp2f(m1 - rm1);",
                "                l1 *= a1;",
                "                #pragma unroll",
                f"                for (int d = 0; d < {d_n8}; ++d) {{ rO[d][2] *= a1; rO[d][3] *= a1; }}",
                "                m1 = rm1;",
                "            }",
                "        }",
                "        const float nm0 = -m0, nm1 = -m1;",
                "        float rs0 = 0.0f, rs1 = 0.0f;",
                "        #pragma unroll",
                f"        for (int ks = 0; ks < {kv_k16}; ++ks) {{",
                "            const int n0 = 2 * ks, n1 = 2 * ks + 1;",
            ]
        )

        def _prob_expr(s_expr: str, m_expr: str, nm_expr: str) -> str:
            if is_inner and not has_softcap:
                return f"exp2f(fmaf({s_expr}, {_fmt_f32(scale_l2)}, {nm_expr}))"
            if is_inner:
                return f"exp2f({s_expr} - {m_expr})"
            return f"(({s_expr} <= -1.0e20f) ? 0.0f : exp2f({s_expr} - {m_expr}))"

        lines.extend(
            [
                f"            const float p00 = {_prob_expr('sp.s[n0][0]', 'm0', 'nm0')};",
                f"            const float p01 = {_prob_expr('sp.s[n0][1]', 'm0', 'nm0')};",
                f"            const float p02 = {_prob_expr('sp.s[n0][2]', 'm1', 'nm1')};",
                f"            const float p03 = {_prob_expr('sp.s[n0][3]', 'm1', 'nm1')};",
                f"            const float p10 = {_prob_expr('sp.s[n1][0]', 'm0', 'nm0')};",
                f"            const float p11 = {_prob_expr('sp.s[n1][1]', 'm0', 'nm0')};",
                f"            const float p12 = {_prob_expr('sp.s[n1][2]', 'm1', 'nm1')};",
                f"            const float p13 = {_prob_expr('sp.s[n1][3]', 'm1', 'nm1')};",
                "            rs0 += (p00 + p01) + (p10 + p11);",
                "            rs1 += (p02 + p03) + (p12 + p13);",
                "            sp.p[ks][0] = pack_bf16x2(p00, p01);",
                "            sp.p[ks][1] = pack_bf16x2(p02, p03);",
                "            sp.p[ks][2] = pack_bf16x2(p10, p11);",
                "            sp.p[ks][3] = pack_bf16x2(p12, p13);",
                "        }",
                *_emit_xor_reduce_stmts("rs0", "sum", _SM120_QUAD_XOR_MASKS),
                *_emit_xor_reduce_stmts("rs1", "sum", _SM120_QUAD_XOR_MASKS),
                "        l0 += rs0;",
                "        l1 += rs1;",
            ]
        )
        return lines

    def _emit_dv_tile_body(is_inner: bool) -> list[str]:
        return [
            f"        const int32_t k0 = tile * {bkv};",
            "        const int cur = (tile - t_beg) & 1;",
            "        const int nxt = cur ^ 1;",
            "        cp_async_wait<0>();",
            "        __syncthreads();",
            "        if (tile + 1 < t_end) {",
            "            const uint32_t nxt_u_base = (nxt == 0) ? sU0_base_u32 : sU1_base_u32;",
            "            if (tile + 1 >= inner_beg && tile + 1 < inner_end) {",
            "                load_u_inner(nxt_u_base, gU_cur, kv_row_step);",
            "            } else {",
            f"                load_u_bound(nxt_u_base, gU_cur, kv_row_step, (tile + 1) * {bkv}, KV_len);",
            "            }",
            "            cp_async_commit();",
            "            gU_cur += kv_tile_step;",
            "        }",
            "        const u128_t* sU_cur = (cur == 0) ? sU0 : sU1;",
            "        transform_u_to_k(sU_cur, sK, k0);",
            "        __syncthreads();",
            "        union { float s[KV_N8][4]; uint32_t p[KV_K16][4]; } sp;",
            "        if (warp_active) {",
            "            tc_dv_qk_mma(sp.s, rQ, sK_ld_base);",
            *_emit_dv_softmax_step(is_inner=is_inner),
            "            tc_dv_pv_mma(rO, sp.p, (cur == 0) ? sU0_ld_base : sU1_ld_base);",
            "        }",
            "        __syncthreads();",
        ]

    def _fa_ep(v_expr: str, col_expr: str, idx_expr: str) -> str:
        if not has_ep:
            return v_expr
        return f"apply_tc_epilogue({v_expr}, {col_expr}, {idx_expr}{ep_call_suffix})"

    lse_store_0: list[str] = []
    lse_store_1: list[str] = []
    if eff_save_lse:
        lse_store_0 = [
            "        if (LSE != nullptr && tid4 == 0) {",
            f"            LSE[static_cast<int64_t>(b) * Q_len + qg0] = (l0 > 0.0f) ? (m0 * {_fmt_f32(ln2)} + logf(l0)) : -__uint_as_float(0x7F800000U);",
            "        }",
        ]
        lse_store_1 = [
            "        if (LSE != nullptr && tid4 == 0) {",
            f"            LSE[static_cast<int64_t>(b) * Q_len + qg1] = (l1 > 0.0f) ? (m1 * {_fmt_f32(ln2)} + logf(l1)) : -__uint_as_float(0x7F800000U);",
            "        }",
        ]

    body_lines = [
        _TC_NVRTC_PRELUDE,
        swz_fn_decl,
        *ep_fn_lines,
        "__device__ __forceinline__ void tc_dv_qk_mma(",
        f"    float (&s)[{kv_n8}][4], const uint32_t (&rQ)[{k_tiles}][4], const uint32_t (&sK_ld_base)[4]) {{",
        f"    constexpr int NP_CNT = {kv_n8 // 2};",
        f"    constexpr int QK_STEPS = {k_tiles * (kv_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_u32(b0, b1, b2, b3, sK_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < QK_STEPS; ++step) {",
        "        const int kt = step / NP_CNT;",
        "        const int np = step - kt * NP_CNT;",
        "        if (step + 1 < QK_STEPS) {",
        "            const int nkt = (step + 1) / NP_CNT;",
        "            const int nnp = (step + 1) - nkt * NP_CNT;",
        "            ldmatrix_x4_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sK_ld_base[nkt & 3] + static_cast<uint32_t>((nkt >> 2) * 128U + nnp * ROW16_BYTES));",
        "        }",
        "        if (kt == 0) {",
        "            mma_bf16_m16n8k16_zero(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                                   rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b0, b1);",
        "            mma_bf16_m16n8k16_zero(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                                   rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b2, b3);",
        "        } else {",
        "            mma_bf16_m16n8k16(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3],",
        "                              rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);",
        "            mma_bf16_m16n8k16(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3],",
        "                              rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);",
        "        }",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        "__device__ __forceinline__ void tc_dv_pv_mma(",
        f"    float (&rO)[{d_n8}][4], const uint32_t (&p)[{kv_k16}][4], const uint32_t (&sV_ld_base)[4]) {{",
        f"    constexpr int DP_CNT = {d_n8 // 2};",
        f"    constexpr int PV_STEPS = {kv_k16 * (d_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_trans_u32(b0, b1, b2, b3, sV_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < PV_STEPS; ++step) {",
        "        const int ks = step / DP_CNT;",
        "        const int dp = step - ks * DP_CNT;",
        "        if (step + 1 < PV_STEPS) {",
        "            const int nks = (step + 1) / DP_CNT;",
        "            const int ndp = (step + 1) - nks * DP_CNT;",
        "            ldmatrix_x4_trans_u32(",
        "                nb0, nb1, nb2, nb3,",
        "                sV_ld_base[ndp & 3] + static_cast<uint32_t>((ndp >> 2) * 128U + nks * ROW16_BYTES));",
        "        }",
        "        mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],",
        "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b0, b1);",
        "        mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],",
        "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b2, b3);",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
        'extern "C" __global__ void __launch_bounds__(128)',
        f"{kname}(",
        f"    {sig_params}) {{",
        f"    constexpr int BQ = {bq};",
        f"    constexpr int BKV = {bkv};",
        f"    constexpr int HEAD_DIM = {eff_hd};",
        f"    constexpr int HALF_D = {half_d};",
        f"    constexpr int PAIRS_PER_LANE = {pairs_per_lane};",
        f"    constexpr int D16 = {d16};",
        f"    constexpr int K_TILES = {k_tiles};",
        f"    constexpr int D_N8 = {d_n8};",
        f"    constexpr int KV_N8 = {kv_n8};",
        f"    constexpr int KV_K16 = {kv_k16};",
        f"    constexpr int ROWS_PER_IT = {rows_per_it};",
        f"    constexpr int LOAD_ITERS = {load_iters};",
        f"    constexpr uint32_t SMEM_IT_BYTES = {smem_it_bytes}U;",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sK = smem_raw;",
        "    u128_t* sU0 = sK + BKV * D16;",
        "    u128_t* sU1 = sU0 + BKV * D16;",
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ;",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || q0 >= Q_len) return;",
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const int32_t qg0 = q0 + warp * 16 + gid;",
        "    const int32_t qg1 = qg0 + 8;",
        "    const bool warp_active = (q0 + warp * 16 < Q_len);",
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint16_t* U_b = U + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    uint16_t* O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const int ld_r0 = tid / D16;",
        "    const int ld_c16 = tid - ld_r0 * D16;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sU0_base_u32 = cvta_shared_u32(&sU0[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sU1_base_u32 = cvta_shared_u32(&sU1[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    const int64_t kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        "    auto load_u_inner = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step) {",
        "        #pragma unroll",
        "        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step);",
        "        }",
        "    };",
        "    auto load_u_bound = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step, int32_t r_start, int32_t r_max) {",
        "        #pragma unroll",
        "        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            if (r_start + ld_r0 + it * ROWS_PER_IT < r_max) {",
        "                cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step);",
        "            } else {",
        "                cp_async_16B_zfill_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, U_b, 0);",
        "            }",
        "        }",
        "    };",
        *transform_u_to_k_lines,
        "    // Stage Q into sK, then hold permanently in registers rQ[K_TILES][4]",
        "    {",
        "        const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        constexpr int Q_LOAD_ITERS = BQ / ROWS_PER_IT;",
        "        #pragma unroll",
        "        for (int it = 0; it < Q_LOAD_ITERS; ++it) {",
        "            if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) {",
        "                cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * kv_row_step);",
        "            } else {",
        "                cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0);",
        "            }",
        "        }",
        "    }",
        "    cp_async_commit();",
        "    cp_async_wait<0>();",
        "    __syncthreads();",
        "    uint32_t rQ[K_TILES][4];",
        "    const int q_ld_row = warp * 16 + (lane & 15);",
        "    const int q_ld_hi = lane >> 4;",
        "    if (warp_active) {",
        "        #pragma unroll",
        "        for (int kt = 0; kt < K_TILES; ++kt) {",
        "            ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],",
        "                        &sK[q_ld_row * D16 + tc_dv_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
        "        }",
        "    }",
        "    __syncthreads();",
        "    float rO[D_N8][4];",
        "    #pragma unroll",
        "    for (int d = 0; d < D_N8; ++d) {",
        "        rO[d][0] = 0.0f; rO[d][1] = 0.0f; rO[d][2] = 0.0f; rO[d][3] = 0.0f;",
        "    }",
        "    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;",
        *bounds_lines,
        "    if (t_beg < t_end) {",
        "        uint32_t sK_ld_base[4], sU0_ld_base[4], sU1_ld_base[4];",
        "        const int k_mat = lane >> 3;",
        "        const int k_r_off = (k_mat >> 1) * 8 + (lane & 7);",
        "        const int k_c_off = k_mat & 1;",
        "        const int v_r_off = lane & 15;",
        "        const int v_c_off = lane >> 4;",
        "        #pragma unroll",
        "        for (int t4 = 0; t4 < 4; ++t4) {",
        "            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + tc_dv_swz16(k_r_off, t4 * 2 + k_c_off)]);",
        "            sU0_ld_base[t4] = cvta_shared_u32(&sU0[v_r_off * D16 + tc_dv_swz16(v_r_off, t4 * 2 + v_c_off)]);",
        "            sU1_ld_base[t4] = cvta_shared_u32(&sU1[v_r_off * D16 + tc_dv_swz16(v_r_off, t4 * 2 + v_c_off)]);",
        "        }",
        "        const uint16_t* gU_cur = U_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        if (t_beg >= inner_beg && t_beg < inner_end) {",
        "            load_u_inner(sU0_base_u32, gU_cur, kv_row_step);",
        "        } else {",
        "            load_u_bound(sU0_base_u32, gU_cur, kv_row_step, t_beg * BKV, KV_len);",
        "        }",
        "        cp_async_commit();",
        "        gU_cur += kv_tile_step;",
        "        for (int32_t tile = t_beg; tile < inner_beg; ++tile) {",
        *_emit_dv_tile_body(is_inner=False),
        "        }",
        "        for (int32_t tile = inner_beg; tile < inner_end; ++tile) {",
        *_emit_dv_tile_body(is_inner=True),
        "        }",
        "        for (int32_t tile = inner_end; tile < t_end; ++tile) {",
        *_emit_dv_tile_body(is_inner=False),
        "        }",
        "    }",
        "    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;",
        "    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;",
        "    if (qg0 < Q_len) {",
        "        const int64_t row_off0 = (static_cast<int64_t>(b) * Q_len + qg0) * HEAD_DIM;",
        "        uint16_t* row_o0 = O_b + static_cast<int64_t>(qg0) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int32_t c0 = d * 8 + tid4 * 2;",
        f"            const float v0 = {_fa_ep('rO[d][0] * inv_l0', 'c0', 'row_off0 + c0')};",
        f"            const float v1 = {_fa_ep('rO[d][1] * inv_l0', 'c0 + 1', 'row_off0 + c0 + 1')};",
        "            *reinterpret_cast<uint32_t*>(row_o0 + c0) = pack_bf16x2(v0, v1);",
        "        }",
        *lse_store_0,
        "    }",
        "    if (qg1 < Q_len) {",
        "        const int64_t row_off1 = (static_cast<int64_t>(b) * Q_len + qg1) * HEAD_DIM;",
        "        uint16_t* row_o1 = O_b + static_cast<int64_t>(qg1) * HEAD_DIM;",
        "        #pragma unroll",
        "        for (int d = 0; d < D_N8; ++d) {",
        "            const int32_t c0 = d * 8 + tid4 * 2;",
        f"            const float v0 = {_fa_ep('rO[d][2] * inv_l1', 'c0', 'row_off1 + c0')};",
        f"            const float v1 = {_fa_ep('rO[d][3] * inv_l1', 'c0 + 1', 'row_off1 + c0 + 1')};",
        "            *reinterpret_cast<uint32_t*>(row_o1 + c0) = pack_bf16x2(v0, v1);",
        "        }",
        *lse_store_1,
        "    }",
        "}",
    ]
    cuda_source = "\n".join(body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    feats = [
        "shared_payload_dual_view",
        "single_kv_pool_U",
        "on_the_fly_rmsnorm_rope_K",
        f"rope:{r_style}",
        "mma.sync.m16n8k16.bf16.qk",
        "mma.sync.m16n8k16.bf16.pv",
        "ldmatrix.m8n8.x4",
        "ldmatrix.m8n8.x4.trans",
        "cp.async.u_double_buf",
        swz_tag,
        f"head_dim={eff_hd}",
        f"tile={bq}x{bkv}",
    ]
    if eff_causal:
        feats.append(f"causal(diag={eff_diag})")
    if has_window:
        feats.append(f"window({eff_window})")
    if has_softcap:
        feats.append(f"softcap({eff_softcap:g})")
    if eff_save_lse:
        feats.append("save_lse")
    feats.extend(ep_feats)

    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=sha,
        kernel_kind="tc_dual_view_fa",
        tile_config=(
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", eff_hd),
            ("causal", eff_causal),
            ("causal_diag", eff_diag),
            ("window_size", eff_window),
            ("softcap", eff_softcap),
            ("scale", eff_scale),
            ("norm_eps", float(norm_eps)),
            ("rope_style", r_style),
            ("save_lse", eff_save_lse),
        ),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(feats),
    )


# ---------------------------------------------------------------------------
# 3. Low-Level NVRTC + CUDA Driver API Binding & SHA-256 TC JIT Cache
# ---------------------------------------------------------------------------


def _find_library(env_var: str, candidates: Sequence[str]) -> ctypes.CDLL | None:
    paths: list[str] = []
    env_p = os.environ.get(env_var)
    if env_p:
        paths.append(env_p)
    paths.extend(candidates)
    for cand in paths:
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


class _TcCudaDriverBinding:
    """Minimal ctypes binding to ``libcuda.so`` (ZERO torch/numpy dependency)."""

    def __init__(self) -> None:
        lib = _find_library(
            "SM120_CUDA_DRIVER_LIB",
            (
                "libcuda.so.1",
                "libcuda.so",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                "/usr/lib/x86_64-linux-gnu/libcuda.so",
            ),
        )
        if lib is None:
            raise RuntimeError("Could not load libcuda.so; CUDA driver unavailable.")
        self.lib = lib
        c_int = ctypes.c_int
        c_uint = ctypes.c_uint
        c_vp = ctypes.c_void_p

        lib.cuInit.argtypes = [c_uint]
        lib.cuInit.restype = c_int
        lib.cuDeviceGet.argtypes = [ctypes.POINTER(c_int), c_int]
        lib.cuDeviceGet.restype = c_int
        lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(c_vp), c_int]
        lib.cuDevicePrimaryCtxRetain.restype = c_int
        lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(c_vp)]
        lib.cuCtxGetCurrent.restype = c_int
        lib.cuCtxSetCurrent.argtypes = [c_vp]
        lib.cuCtxSetCurrent.restype = c_int
        lib.cuCtxSynchronize.argtypes = []
        lib.cuCtxSynchronize.restype = c_int
        lib.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(c_vp),
            c_vp,
            c_uint,
            ctypes.POINTER(c_int),
            ctypes.POINTER(c_vp),
        ]
        lib.cuModuleLoadDataEx.restype = c_int
        lib.cuModuleUnload.argtypes = [c_vp]
        lib.cuModuleUnload.restype = c_int
        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(c_vp),
            c_vp,
            ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = c_int
        lib.cuFuncSetAttribute.argtypes = [c_vp, c_int, c_int]
        lib.cuFuncSetAttribute.restype = c_int
        lib.cuLaunchKernel.argtypes = [
            c_vp,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_vp,
            ctypes.POINTER(c_vp),
            ctypes.POINTER(c_vp),
        ]
        lib.cuLaunchKernel.restype = c_int
        self._initialized = False

    def _check(self, rc: int, op: str) -> None:
        if rc != _CUDA_SUCCESS:
            raise RuntimeError(f"CUDA driver call {op} failed with CUresult={rc}")

    def ensure_context(self, device: int = 0) -> None:
        if not self._initialized:
            self._check(self.lib.cuInit(0), "cuInit")
            self._initialized = True
        cur = ctypes.c_void_p(0)
        self._check(self.lib.cuCtxGetCurrent(ctypes.byref(cur)), "cuCtxGetCurrent")
        if not cur.value:
            dev = ctypes.c_int(0)
            self._check(
                self.lib.cuDeviceGet(ctypes.byref(dev), int(device)), "cuDeviceGet"
            )
            ctx = ctypes.c_void_p(0)
            self._check(
                self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value),
                "cuDevicePrimaryCtxRetain",
            )
            self._check(self.lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

    def load_ptx_module(
        self, ptx: bytes, kernel_name: str, *, smem_bytes: int = 0
    ) -> tuple[int, int]:
        mod = ctypes.c_void_p(0)
        err_buf = ctypes.create_string_buffer(8192)
        opts = (ctypes.c_int * 2)(5, 6)
        opt_vals = (ctypes.c_void_p * 2)(
            ctypes.cast(err_buf, ctypes.c_void_p),
            ctypes.c_void_p(len(err_buf)),
        )
        ptx_buf = ctypes.create_string_buffer(ptx)
        rc = self.lib.cuModuleLoadDataEx(
            ctypes.byref(mod),
            ctypes.cast(ptx_buf, ctypes.c_void_p),
            2,
            opts,
            opt_vals,
        )
        if rc != _CUDA_SUCCESS:
            msg = err_buf.value.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"cuModuleLoadDataEx failed (CUresult={rc}): {msg}")
        fn = ctypes.c_void_p(0)
        rc = self.lib.cuModuleGetFunction(
            ctypes.byref(fn), mod, kernel_name.encode("utf-8")
        )
        if rc != _CUDA_SUCCESS:
            self.lib.cuModuleUnload(mod)
            raise RuntimeError(
                f"cuModuleGetFunction({kernel_name!r}) failed (CUresult={rc})"
            )
        if smem_bytes > 48 * 1024:
            rc = self.lib.cuFuncSetAttribute(
                fn,
                _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                int(smem_bytes),
            )
            if rc != _CUDA_SUCCESS:
                self.lib.cuModuleUnload(mod)
                raise RuntimeError(
                    f"cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={smem_bytes}) "
                    f"failed (CUresult={rc})"
                )
        return int(mod.value or 0), int(fn.value or 0)

    def launch_kernel(
        self,
        fn_handle: int,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        ctypes_args: Sequence[ctypes._SimpleCData],
        *,
        smem_bytes: int = 0,
        stream: int = 0,
    ) -> None:
        n = len(ctypes_args)
        arr = (ctypes.c_void_p * n)(
            *(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in ctypes_args)
        )
        rc = self.lib.cuLaunchKernel(
            ctypes.c_void_p(fn_handle),
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            int(block[2]),
            int(smem_bytes),
            ctypes.c_void_p(int(stream)),
            arr,
            None,
        )
        self._check(rc, "cuLaunchKernel")


class _TcNvrtcBinding:
    """Minimal ctypes binding to ``libnvrtc.so``."""

    def __init__(self) -> None:
        prefix = Path(sys.prefix)
        candidates: list[str] = [
            "libnvrtc.so",
            "libnvrtc.so.13",
            "libnvrtc.so.12",
            "/usr/local/cuda/lib64/libnvrtc.so",
            "/usr/local/cuda/lib64/libnvrtc.so.13",
            "/usr/local/cuda/lib64/libnvrtc.so.12",
        ]
        for sub in (
            "lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13",
            "lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12",
        ):
            p = prefix / sub
            if p.is_file():
                candidates.append(str(p))

        lib = _find_library("SM120_NVRTC_LIB", candidates)
        if lib is None:
            raise RuntimeError("libnvrtc.so not found")
        self.lib = lib
        c_int = ctypes.c_int
        c_vp = ctypes.c_void_p
        c_cp = ctypes.c_char_p
        c_sz = ctypes.c_size_t

        lib.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(c_vp),
            c_cp,
            c_cp,
            c_int,
            ctypes.POINTER(c_cp),
            ctypes.POINTER(c_cp),
        ]
        lib.nvrtcCreateProgram.restype = c_int
        lib.nvrtcCompileProgram.argtypes = [c_vp, c_int, ctypes.POINTER(c_cp)]
        lib.nvrtcCompileProgram.restype = c_int
        lib.nvrtcGetProgramLogSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        lib.nvrtcGetProgramLogSize.restype = c_int
        lib.nvrtcGetProgramLog.argtypes = [c_vp, c_cp]
        lib.nvrtcGetProgramLog.restype = c_int
        lib.nvrtcGetPTXSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        lib.nvrtcGetPTXSize.restype = c_int
        lib.nvrtcGetPTX.argtypes = [c_vp, c_cp]
        lib.nvrtcGetPTX.restype = c_int
        lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_vp)]
        lib.nvrtcDestroyProgram.restype = c_int

    def compile_to_ptx(
        self,
        cuda_source: str,
        *,
        arch: str = "sm_120",
        extra_options: Sequence[str] = (),
    ) -> bytes:
        compute_arch = (
            arch.replace("sm_", "compute_") if arch.startswith("sm_") else arch
        )
        prog = ctypes.c_void_p(0)
        rc = self.lib.nvrtcCreateProgram(
            ctypes.byref(prog),
            cuda_source.encode("utf-8"),
            b"sm120_tc_jit_kernel.cu",
            0,
            None,
            None,
        )
        if rc != _NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram failed (rc={rc})")
        try:
            opts_list = [f"--gpu-architecture={compute_arch}", *extra_options]
            opts_c = (ctypes.c_char_p * len(opts_list))(
                *(o.encode("utf-8") for o in opts_list)
            )
            rc = self.lib.nvrtcCompileProgram(prog, len(opts_list), opts_c)
            if rc != _NVRTC_SUCCESS:
                log_sz = ctypes.c_size_t(0)
                self.lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                self.lib.nvrtcGetProgramLog(prog, log_buf)
                raise RuntimeError(
                    f"nvrtcCompileProgram failed (rc={rc}):\n"
                    f"{log_buf.value.decode('utf-8', errors='replace')}"
                )
            ptx_sz = ctypes.c_size_t(0)
            rc = self.lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            if rc != _NVRTC_SUCCESS:
                raise RuntimeError(f"nvrtcGetPTXSize failed (rc={rc})")
            ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
            rc = self.lib.nvrtcGetPTX(prog, ptx_buf)
            if rc != _NVRTC_SUCCESS:
                raise RuntimeError(f"nvrtcGetPTX failed (rc={rc})")
            return ptx_buf.raw
        finally:
            self.lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _compile_tc_ptx_with_nvcc(
    cuda_source: str,
    *,
    arch: str = "sm_120",
    nvcc: str = "nvcc",
    work_dir: Path | None = None,
) -> bytes:
    nvcc_bin = shutil.which(nvcc)
    if nvcc_bin is None and Path("/usr/local/cuda/bin/nvcc").is_file():
        nvcc_bin = "/usr/local/cuda/bin/nvcc"
    if nvcc_bin is None:
        raise RuntimeError(f"nvcc fallback requested but {nvcc!r} not found")
    base_dir = work_dir or (
        Path(os.environ["TMPDIR"]) if os.environ.get("TMPDIR") else None
    )
    if base_dir is not None:
        base_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="sm120_tc_jit_", dir=str(base_dir) if base_dir else None
    ) as td:
        cu_file = Path(td) / "kernel.cu"
        ptx_file = Path(td) / "kernel.ptx"
        cu_file.write_text(cuda_source, encoding="utf-8")
        env = dict(os.environ)
        env["TMPDIR"] = td
        cmd = [
            nvcc_bin,
            "-O3",
            "--ptx",
            f"-arch={arch}",
            str(cu_file),
            "-o",
            str(ptx_file),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
        if res.returncode != 0:
            raise RuntimeError(
                f"nvcc --ptx failed (exit={res.returncode}):\n"
                f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
            )
        return ptx_file.read_bytes() + b"\x00"


def _pack_tc_kernel_args(
    param_ctypes: Sequence[str],
    args: Sequence[Any],
) -> list[ctypes._SimpleCData]:
    if len(args) != len(param_ctypes):
        raise ValueError(
            f"TC kernel expects {len(param_ctypes)} args ({list(param_ctypes)}), "
            f"got {len(args)}"
        )
    packed: list[ctypes._SimpleCData] = []
    for kind, val in zip(param_ctypes, args):
        if isinstance(val, ctypes._SimpleCData):
            packed.append(val)
        elif kind == "ptr":
            if val is None:
                packed.append(ctypes.c_uint64(0))
            elif hasattr(val, "data_ptr"):
                packed.append(ctypes.c_uint64(int(val.data_ptr())))
            else:
                packed.append(ctypes.c_uint64(int(val)))
        elif kind == "i32":
            packed.append(ctypes.c_int32(int(val)))
        elif kind == "i64":
            packed.append(ctypes.c_int64(int(val)))
        elif kind == "u32":
            packed.append(ctypes.c_uint32(int(val)))
        elif kind == "f32":
            packed.append(ctypes.c_float(float(val)))
        else:
            raise ValueError(f"Unknown param_ctype={kind!r}")
    return packed


@dataclass
class Sm120TcCompiledKernel:
    """Loaded SM120 Tensor-Core JIT kernel handle bound to a CUDA driver module."""

    source: Sm120TcKernelSource
    ptx: bytes
    arch: str
    compiler_backend: str
    cache_hit: bool
    module_handle: int
    function_handle: int
    _driver: _TcCudaDriverBinding

    def launch(
        self,
        grid: tuple[int, int, int],
        args: Sequence[Any],
        *,
        block: tuple[int, int, int] | None = None,
        smem_bytes: int | None = None,
        stream: int = 0,
    ) -> None:
        blk = block if block is not None else self.source.default_block
        smem = self.source.smem_bytes if smem_bytes is None else int(smem_bytes)
        packed = _pack_tc_kernel_args(self.source.param_ctypes, args)
        self._driver.launch_kernel(
            self.function_handle,
            grid,
            blk,
            packed,
            smem_bytes=smem,
            stream=stream,
        )


class Sm120TcJitCache:
    """SHA-256 content-hashed in-memory + optional disk JIT cache for SM120 TC kernels.

    Compiles via ``libnvrtc.so`` (NVRTC -> PTX -> ``cuModuleLoadDataEx``) with
    automatic ``nvcc --ptx -arch=sm_120`` fallback.
    """

    def __init__(
        self,
        *,
        arch: str = "sm_120",
        cache_dir: str | Path | None = None,
        prefer_nvrtc: bool = True,
    ) -> None:
        self.arch = arch
        env_dir = os.environ.get("SM120_TC_JIT_CACHE_DIR")
        self.cache_dir: Path | None = (
            Path(cache_dir)
            if cache_dir is not None
            else (Path(env_dir) if env_dir else None)
        )
        self.prefer_nvrtc = bool(prefer_nvrtc)
        self._lock = threading.Lock()
        self._mem_cache: dict[tuple[str, str, int], Sm120TcCompiledKernel] = {}
        self._driver: _TcCudaDriverBinding | None = None
        self._nvrtc: _TcNvrtcBinding | None = None
        self._nvrtc_probed = False

    def _get_driver(self) -> _TcCudaDriverBinding:
        if self._driver is None:
            self._driver = _TcCudaDriverBinding()
        return self._driver

    def _get_nvrtc(self) -> _TcNvrtcBinding | None:
        if not self._nvrtc_probed:
            self._nvrtc_probed = True
            if self.prefer_nvrtc:
                try:
                    self._nvrtc = _TcNvrtcBinding()
                except RuntimeError:
                    self._nvrtc = None
        return self._nvrtc

    def _disk_cache_path(self, sha256: str, arch: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{sha256}_{arch}.ptx"

    def compile_ptx(
        self,
        source: Sm120TcKernelSource,
        *,
        arch: str | None = None,
        extra_nvrtc_options: Sequence[str] = (),
    ) -> tuple[bytes, str, bool]:
        """Compile ``source`` to PTX via NVRTC primary or nvcc fallback."""
        target_arch = arch or self.arch
        disk_path = self._disk_cache_path(source.source_sha256, target_arch)
        if disk_path is not None and disk_path.is_file():
            raw = disk_path.read_bytes()
            if not raw.endswith(b"\x00"):
                raw += b"\x00"
            return raw, "disk_cache", True

        ptx: bytes | None = None
        backend = "nvrtc"
        nvrtc_err: Exception | None = None
        nvrtc = self._get_nvrtc()
        if nvrtc is not None:
            try:
                ptx = nvrtc.compile_to_ptx(
                    source.cuda_source,
                    arch=target_arch,
                    extra_options=extra_nvrtc_options,
                )
            except Exception as exc:
                nvrtc_err = exc
                ptx = None

        if ptx is None:
            backend = "nvcc"
            try:
                ptx = _compile_tc_ptx_with_nvcc(
                    source.cuda_source,
                    arch=target_arch,
                    work_dir=self.cache_dir,
                )
            except Exception as nvcc_err:
                if nvrtc_err is not None:
                    raise RuntimeError(
                        f"Both NVRTC and nvcc fallback failed.\n"
                        f"NVRTC error: {nvrtc_err}\nNVCC error: {nvcc_err}"
                    ) from nvcc_err
                raise

        if disk_path is not None:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = disk_path.with_suffix(".ptx.tmp")
            tmp_path.write_bytes(ptx)
            tmp_path.replace(disk_path)

        return ptx, backend, False

    def get_or_compile(
        self,
        source: Sm120TcKernelSource,
        *,
        device: int = 0,
        arch: str | None = None,
        extra_nvrtc_options: Sequence[str] = (),
    ) -> Sm120TcCompiledKernel:
        """Return a loaded ``Sm120TcCompiledKernel``, compiling & caching on miss."""
        target_arch = arch or self.arch
        key = (source.source_sha256, target_arch, int(device))
        with self._lock:
            cached = self._mem_cache.get(key)
            if cached is not None:
                return Sm120TcCompiledKernel(
                    source=cached.source,
                    ptx=cached.ptx,
                    arch=cached.arch,
                    compiler_backend=cached.compiler_backend,
                    cache_hit=True,
                    module_handle=cached.module_handle,
                    function_handle=cached.function_handle,
                    _driver=cached._driver,
                )

            driver = self._get_driver()
            driver.ensure_context(device=device)
            ptx, backend, disk_hit = self.compile_ptx(
                source,
                arch=target_arch,
                extra_nvrtc_options=extra_nvrtc_options,
            )
            mod_h, fn_h = driver.load_ptx_module(
                ptx, source.kernel_name, smem_bytes=source.smem_bytes
            )
            compiled = Sm120TcCompiledKernel(
                source=source,
                ptx=ptx,
                arch=target_arch,
                compiler_backend=backend,
                cache_hit=disk_hit,
                module_handle=mod_h,
                function_handle=fn_h,
                _driver=driver,
            )
            self._mem_cache[key] = compiled
            return compiled

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "arch": self.arch,
                "mem_entries": len(self._mem_cache),
                "cache_dir": str(self.cache_dir) if self.cache_dir else None,
            }

    def clear(self) -> None:
        with self._lock:
            if self._driver is not None:
                for entry in self._mem_cache.values():
                    if entry.module_handle:
                        self._driver.lib.cuModuleUnload(
                            ctypes.c_void_p(entry.module_handle)
                        )
            self._mem_cache.clear()


_GLOBAL_TC_JIT_CACHE: Sm120TcJitCache | None = None
_GLOBAL_TC_JIT_LOCK = threading.Lock()


def get_default_sm120_tc_jit_cache() -> Sm120TcJitCache:
    """Return process-wide default ``Sm120TcJitCache`` instance."""
    global _GLOBAL_TC_JIT_CACHE
    with _GLOBAL_TC_JIT_LOCK:
        if _GLOBAL_TC_JIT_CACHE is None:
            _GLOBAL_TC_JIT_CACHE = Sm120TcJitCache()
        return _GLOBAL_TC_JIT_CACHE


def compile_and_load_tc_kernel(
    prog_or_source: TileMonoidProgram | Sm120TcKernelSource,
    *,
    cache: Sm120TcJitCache | None = None,
    device: int = 0,
    arch: str | None = None,
    extra_nvrtc_options: Sequence[str] = (),
    **lower_kwargs: Any,
) -> Sm120TcCompiledKernel:
    """Lower (if needed), compile via NVRTC/nvcc, and load an SM120 TC kernel."""
    if isinstance(prog_or_source, Sm120TcKernelSource):
        source = prog_or_source
    elif isinstance(prog_or_source, TileMonoidProgram):
        mon_kind = str(prog_or_source.monoid.combine_kind).lower()
        ind = prog_or_source.indirect_domain
        if prog_or_source.kind == "softmax_bwd_c0":
            source = lower_tc_fa_bwd_to_sm120_cuda(prog_or_source, **lower_kwargs)
        elif ind is not None and ind.mode == "paged_kv" and mon_kind == "online_softmax":
            source = lower_tc_paged_fa_to_sm120_cuda(prog_or_source, **lower_kwargs)
        elif mon_kind == "online_softmax" or prog_or_source.kind == "streaming_softmax":
            source = lower_tc_fa_to_sm120_cuda(prog_or_source, **lower_kwargs)
        else:
            c_node = next(
                (n for n in prog_or_source.fold.body if isinstance(n, ContractNode)),
                None,
            )
            if c_node is not None:
                if (
                    "weight_codec" not in lower_kwargs
                    and c_node.lhs.primary_atom == TensorAtom.FP8_E4M3
                    and c_node.rhs.primary_atom == TensorAtom.FP8_E4M3
                ):
                    source = lower_tc_fp8_gemm_to_sm120_cuda(prog_or_source, **lower_kwargs)
                else:
                    source = lower_tc_gemm_to_sm120_cuda(prog_or_source, **lower_kwargs)
            else:
                raise ValueError(
                    f"TileMonoidProgram {prog_or_source.name!r} (kind={prog_or_source.kind!r}, "
                    f"monoid={mon_kind!r}) is not a Tensor-Core GEMM or FlashAttention program"
                )
    else:
        raise TypeError(
            f"Expected TileMonoidProgram or Sm120TcKernelSource, got {type(prog_or_source).__name__}"
        )

    jit_cache = cache if cache is not None else get_default_sm120_tc_jit_cache()
    return jit_cache.get_or_compile(
        source,
        device=device,
        arch=arch,
        extra_nvrtc_options=extra_nvrtc_options,
    )


__all__ = [
    "ReduceNode",
    "Sm120TcCompiledKernel",
    "Sm120TcJitCache",
    "Sm120TcKernelSource",
    "TcEpilogueOp",
    "compile_and_load_tc_kernel",
    "get_default_sm120_tc_jit_cache",
    "lower_tc_dual_view_fa_to_sm120_cuda",
    "lower_tc_fa_bwd_to_sm120_cuda",
    "lower_tc_fa_to_sm120_cuda",
    "lower_tc_fp8_gemm_to_sm120_cuda",
    "lower_tc_gemm_to_sm120_cuda",
    "lower_tc_multistratum_gemm_to_sm120_cuda",
    "lower_tc_paged_fa_to_sm120_cuda",
    "lower_tc_splitk_gemm_to_sm120_cuda",
    "lower_tc_splitkv_fa_to_sm120_cuda",
    "normalize_tc_epilogue_ops",
]
