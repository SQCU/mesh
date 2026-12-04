# SPDX-License-Identifier: Apache-2.0
"""Compositional TileMonoidIR -> SM120 Single-Kernel JIT Codegen & NVRTC Cache.

Replaces AOT template Cartesian products with direct AST-to-CUDA/PTX single-kernel
specialization from ``TileMonoidProgram`` nodes:
  - ``ContractNode`` (batched strided GEMM / contraction with FMA or IEEE contraction)
  - ``ReduceNode`` (``MonoidFoldNode``: C0_ADD, C0_MAX, C0_MIN, C1_ONLINE_SOFTMAX,
    C1_WELFORD, C1_ONLINE_LSE, C2_AFFINE_SCAN fwd/rev scalar/diag, C2_MATRIX_SCAN WY)
  - ``MapCoordNode`` (affine causal/window bounds tightening, scale, softcap, FWHT64)
  - ``TransferNode`` (``TileTransferEdge`` / ``ClusterCollectiveSpec`` fused
    ``st.release.sys.global.u32`` / ``ld.acquire.sys.global.u32`` VC signaling)
  - Arbitrary composed epilogue ops (``scale``, ``bias``, ``softcap``, ``silu``,
    ``gelu``, ``relu``, ``residual_add``, ``fwht64``)

Compiles on-demand via ``libnvrtc.so`` (ctypes NVRTC -> PTX -> ``cuModuleLoadDataEx``)
with automatic ``nvcc --ptx -arch=sm_120`` fallback and SHA-256 content-hashed
in-memory and optional disk caching. Pure Python stdlib + ``tile_monoid_ir`` (ZERO
``numpy`` imports).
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, assert_never

from .basis_gauge_types import (
    IndirectMode,
    MonoidKind,
    ScanDirection,
    parse_indirect_mode,
    parse_monoid_kind,
    parse_scan_direction,
    parse_tile_monoid_metadata,
    type_check_program,
)
from .vreg_verifier import KernelLaunchContract
from .codec_algebra import CodecExpr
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
    EpilogueNode,
    FpContract,
    LayoutMorphism,
    MapCoordNode,
    MonoidFoldNode,
    SM120TileBackend,
    TileMonoidProgram,
    TileTransferEdge,
    derive_row_reduce_xor_masks_from_morphism,
)

# Public AST aliases matching the compositional TileMonoidIR vocabulary.
ReduceNode = MonoidFoldNode
TransferNode = TileTransferEdge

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


def _emit_warp_reduce_helper(fn_name: str, op: str, masks: Sequence[int]) -> str:
    """Emit a warp-level butterfly reduction helper driven by derived XOR masks."""
    lines = [f"__device__ __forceinline__ float {fn_name}(float v) {{"]
    for m in masks:
        if op == "sum":
            lines.append(f"    v += __shfl_xor_sync(0xFFFFFFFFU, v, {int(m)});")
        elif op == "max":
            lines.append(f"    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, {int(m)}));")
        elif op == "min":
            lines.append(f"    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFU, v, {int(m)}));")
        else:
            raise ValueError(f"Unsupported warp reduce op: {op!r}")
    lines.append("    return v;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _emit_fwht64_helper(masks: Sequence[int]) -> str:
    """Emit the 64-element warp-pair FWHT helper driven by derived XOR butterfly masks."""
    lines = [
        "__device__ __forceinline__ void fwht64_warp_pair(float& a, float& b, unsigned int lane) {",
        "    const float s = a + b;",
        "    const float d = a - b;",
        "    a = s;",
        "    b = d;",
    ]
    for m in masks:
        im = int(m)
        lines.extend(
            [
                "    {",
                f"        const float oa = __shfl_xor_sync(0xFFFFFFFFU, a, {im});",
                f"        const float ob = __shfl_xor_sync(0xFFFFFFFFU, b, {im});",
                f"        const bool hi = (lane & {im}U) != 0U;",
                "        a = hi ? (oa - a) : (a + oa);",
                "        b = hi ? (ob - b) : (b + ob);",
                "    }",
            ]
        )
    lines.extend(["    a *= 0.125f;", "    b *= 0.125f;", "}"])
    return "\n".join(lines) + "\n"

_CUDA_SUCCESS = 0
_NVRTC_SUCCESS = 0
_SUPPORTED_EPILOGUE_KINDS = frozenset(
    {"scale", "bias", "softcap", "silu", "gelu", "relu", "residual_add", "fwht64"}
)


def _fmt_f32(val: float) -> str:
    """Format a finite Python float as a valid C++ float32 literal."""
    v = float(val)
    if math.isnan(v):
        return "__uint_as_float(0x7FC00000U)"
    if math.isinf(v):
        return "__uint_as_float(0x7F800000U)" if v > 0.0 else "__uint_as_float(0xFF800000U)"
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
class EpilogueOp:
    """Composable post-fold epilogue operation fused directly into registers."""

    kind: str
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _SUPPORTED_EPILOGUE_KINDS:
            raise ValueError(
                f"Unsupported epilogue op kind={self.kind!r}; "
                f"expected one of {sorted(_SUPPORTED_EPILOGUE_KINDS)}"
            )

    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)


def normalize_epilogue_ops(epilogue_ops: Sequence[Any]) -> tuple[EpilogueOp, ...]:
    """Normalize heterogeneous epilogue specs into canonical ``EpilogueOp`` tuples."""
    out: list[EpilogueOp] = []
    for item in epilogue_ops:
        if isinstance(item, EpilogueOp):
            out.append(item)
        elif isinstance(item, str):
            kind = item.strip().lower()
            if kind in ("", "none", "id", "identity"):
                continue
            out.append(EpilogueOp(kind=kind))
        elif isinstance(item, dict):
            kind = str(item["kind"]).strip().lower()
            params = tuple(sorted((k, v) for k, v in item.items() if k != "kind"))
            out.append(EpilogueOp(kind=kind, params=params))
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            kind = str(item[0]).strip().lower()
            if len(item) == 1:
                out.append(EpilogueOp(kind=kind))
            elif len(item) == 2 and isinstance(item[1], dict):
                params = tuple(sorted(item[1].items()))
                out.append(EpilogueOp(kind=kind, params=params))
            elif len(item) == 2:
                key = {
                    "softcap": "cap",
                    "scale": "alpha",
                    "residual_add": "beta",
                }.get(kind, "value")
                out.append(EpilogueOp(kind=kind, params=((key, item[1]),)))
            else:
                raise ValueError(f"Cannot parse epilogue tuple: {item!r}")
        else:
            raise TypeError(f"Unsupported epilogue op spec: {item!r}")
    return tuple(out)


@dataclass(frozen=True)
class Sm120JitKernelSource:
    """Generated minimal specialized SM120 CUDA kernel source and ABI metadata."""

    kernel_name: str
    cuda_source: str
    source_sha256: str
    program_kind: str
    monoid_kind: str
    epilogue_ops: tuple[EpilogueOp, ...]
    param_names: tuple[str, ...]
    param_ctypes: tuple[str, ...]
    default_block: tuple[int, int, int]
    smem_bytes: int
    features: tuple[str, ...]
    transfer_emit_mode: str = "none"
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
# Compositional Device Snippet Builders (Zero External Headers for NVRTC!)
# ---------------------------------------------------------------------------

_NVRTC_TYPE_PRELUDE = """\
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
"""

_NVRTC_FP16_HELPERS = """\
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

_BF16_HELPERS = """\
__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16U);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000U) == 0x7F800000U) {
        return static_cast<uint16_t>((u >> 16U) | ((u & 0x007FFFFFU) ? 0x0040U : 0U));
    }
    uint32_t bias = 0x00007FFFU + ((u >> 16U) & 1U);
    return static_cast<uint16_t>((u + bias) >> 16U);
}
"""

_BF16_ATOMIC_ADD_HELPER = """\
__device__ __forceinline__ void atomicAdd_bf16(uint16_t* addr, float val) {
    const uintptr_t byte_addr = reinterpret_cast<uintptr_t>(addr);
    uint32_t* base = reinterpret_cast<uint32_t*>(byte_addr & ~3ULL);
    const bool is_hi = (byte_addr & 2ULL) != 0ULL;
    uint32_t old_u = *base;
    uint32_t assumed;
    do {
        assumed = old_u;
        const uint16_t cur_b = is_hi
            ? static_cast<uint16_t>(assumed >> 16U)
            : static_cast<uint16_t>(assumed & 0xFFFFU);
        const uint16_t new_b = f32_to_bf16_rn(bf16_to_f32(cur_b) + val);
        const uint32_t new_u = is_hi
            ? ((assumed & 0x0000FFFFU) | (static_cast<uint32_t>(new_b) << 16U))
            : ((assumed & 0xFFFF0000U) | static_cast<uint32_t>(new_b));
        old_u = atomicCAS(base, assumed, new_u);
    } while (assumed != old_u);
}
"""

_FWHT64_HELPER = _emit_fwht64_helper(_SM120_FULL_WARP_XOR_MASKS_ASC)
_WARP_SUM_HELPER = _emit_warp_reduce_helper(
    "warp_reduce_sum", "sum", _SM120_FULL_WARP_XOR_MASKS_DESC
)
_WARP_MAX_HELPER = _emit_warp_reduce_helper(
    "warp_reduce_max", "max", _SM120_FULL_WARP_XOR_MASKS_DESC
)
_WARP_MIN_HELPER = _emit_warp_reduce_helper(
    "warp_reduce_min", "min", _SM120_FULL_WARP_XOR_MASKS_DESC
)

_TRANSFER_SYS_HELPERS = """\
__device__ __forceinline__ unsigned long long to_global_addr(const void* ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<unsigned long long>(__cvta_generic_to_global(ptr));
#else
    return static_cast<unsigned long long>(reinterpret_cast<uint64_t>(ptr));
#endif
}
__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    const unsigned long long gptr = to_global_addr(ptr);
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(gptr), "r"(val) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    const unsigned long long gptr = to_global_addr(ptr);
    uint32_t val = 0U;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(gptr) : "memory");
    return val;
}
__device__ __forceinline__ void signal_vc_last_cta(
    const uint32_t* dev_seq, uint32_t* dev_done, uint32_t* peer_flag, int32_t vc_id) {
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        __threadfence_system();
        const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;
        const uint32_t target = dev_seq[vc_id] + 1U;
        const uint32_t prev = atomicAdd(&dev_done[vc_id], 1U);
        if (prev == total_ctas - 1U) {
            dev_done[vc_id] = 0U;
            __threadfence_system();
            st_release_sys_u32(&peer_flag[vc_id], target);
        }
    }
}
"""


def _atom_is_bf16(atom: TensorAtom | None) -> bool:
    return atom == TensorAtom.BF16


def _c_elem_type(is_bf16: bool) -> str:
    return "uint16_t" if is_bf16 else "float"


def _load_expr(ptr_expr: str, is_bf16: bool) -> str:
    return f"bf16_to_f32({ptr_expr})" if is_bf16 else ptr_expr


def _store_expr(val_expr: str, is_bf16: bool) -> str:
    return f"f32_to_bf16_rn({val_expr})" if is_bf16 else val_expr


def _fma_expr(a: str, b: str, c: str, fp_contract: FpContract) -> str:
    if fp_contract == FpContract.IEEE_RN:
        return f"__fadd_rn(__fmul_rn({a}, {b}), {c})"
    return f"fmaf({a}, {b}, {c})"


def _collect_effective_epilogues(
    prog: TileMonoidProgram,
    epilogue_ops: Sequence[Any],
) -> tuple[EpilogueOp, ...]:
    """Merge declarative ``prog.epilogue`` params with explicit composed ``epilogue_ops``."""
    merged: list[EpilogueOp] = []
    ep_params = dict(prog.epilogue.params)
    explicit = normalize_epilogue_ops(epilogue_ops)
    explicit_kinds = {op.kind for op in explicit}

    if prog.epilogue.expr_kind == "linear_epilogue":
        alpha = float(ep_params.get("alpha", 1.0))
        if alpha != 1.0 and "scale" not in explicit_kinds:
            merged.append(EpilogueOp("scale", (("alpha", alpha),)))
        beta = float(ep_params.get("beta", 0.0))
        if beta != 0.0 and "residual_add" not in explicit_kinds:
            merged.append(EpilogueOp("residual_add", (("beta", beta),)))
        cap = float(ep_params.get("softcap", 0.0))
        if cap > 0.0 and "softcap" not in explicit_kinds:
            merged.append(EpilogueOp("softcap", (("cap", cap),)))
        act = str(ep_params.get("act", "")).strip().lower()
        if act in ("silu", "gelu", "relu") and act not in explicit_kinds:
            merged.append(EpilogueOp(act))

    merged.extend(explicit)
    return tuple(merged)


def _emit_scalar_epilogue_stmts(
    var: str,
    ep_ops: tuple[EpilogueOp, ...],
    *,
    col_expr: str,
    out_idx_expr: str,
    res_is_bf16: bool,
    indent: str = "    ",
) -> tuple[list[str], list[tuple[str, str, str]], list[str]]:
    """Emit inline register statements for composed scalar epilogue ops.

    Returns ``(stmts, extra_params, feature_tags)`` where ``extra_params`` entries are
    ``(c_decl, param_name, param_ctype)``.
    """
    stmts: list[str] = []
    extra_params: list[tuple[str, str, str]] = []
    features: list[str] = []
    seen_params: set[str] = set()

    for op in ep_ops:
        pd = op.param_dict()
        if op.kind == "scale":
            alpha = float(pd.get("alpha", pd.get("value", 1.0)))
            if alpha != 1.0:
                stmts.append(f"{indent}{var} *= {_fmt_f32(alpha)};")
                features.append(f"ep:scale({alpha:g})")
        elif op.kind == "bias":
            if "bias" not in seen_params:
                extra_params.append(("const float* __restrict__ bias", "bias", "ptr"))
                seen_params.add("bias")
            stmts.append(f"{indent}{var} += bias[{col_expr}];")
            features.append("ep:bias")
        elif op.kind == "softcap":
            cap = float(pd.get("cap", pd.get("softcap", pd.get("value", 0.0))))
            if cap > 0.0:
                inv_cap = 1.0 / cap
                stmts.append(
                    f"{indent}{var} = {_fmt_f32(cap)} * tanhf({var} * {_fmt_f32(inv_cap)});"
                )
                features.append(f"ep:softcap({cap:g})")
        elif op.kind == "silu":
            stmts.append(f"{indent}{var} = {var} / (1.0f + expf(-{var}));")
            features.append("ep:silu")
        elif op.kind == "gelu":
            stmts.append(
                f"{indent}{var} = 0.5f * {var} * (1.0f + tanhf(0.7978845608f * "
                f"({var} + 0.044715f * {var} * {var} * {var})));"
            )
            features.append("ep:gelu")
        elif op.kind == "relu":
            stmts.append(f"{indent}{var} = fmaxf({var}, 0.0f);")
            features.append("ep:relu")
        elif op.kind == "residual_add":
            beta = float(pd.get("beta", pd.get("value", 1.0)))
            if "residual" not in seen_params:
                r_ty = _c_elem_type(res_is_bf16)
                extra_params.append((f"const {r_ty}* __restrict__ residual", "residual", "ptr"))
                seen_params.add("residual")
            r_load = _load_expr(f"residual[{out_idx_expr}]", res_is_bf16)
            if beta == 1.0:
                stmts.append(f"{indent}{var} += {r_load};")
            else:
                stmts.append(f"{indent}{var} = fmaf({_fmt_f32(beta)}, {r_load}, {var});")
            features.append(f"ep:residual_add({beta:g})")
        elif op.kind == "fwht64":
            features.append("ep:fwht64")

    return stmts, extra_params, features


def _extract_guard_bounds(guard: AffineGuard) -> tuple[bool, int, int]:
    """Extract ``(has_causal, causal_diag, window_size)`` from an ``AffineGuard`` tree."""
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
            for c in g.children:
                _walk(c)

    _walk(guard)
    return has_causal, causal_diag, window_size


def _resolve_transfer_mode(
    prog: TileMonoidProgram,
    transfer_node: TileTransferEdge | None,
) -> str:
    if transfer_node is not None:
        return "p2p_push_signal"
    if prog.collective_spec is not None or prog.collective_schedule or prog.fabric_schedule is not None:
        return "st_release_sys"
    return "none"


def _transfer_tail_params_and_stmt(
    transfer_mode: str,
) -> tuple[list[tuple[str, str, str]], list[str], list[str]]:
    if transfer_mode == "none":
        return [], [], []
    params = [
        ("const uint32_t* __restrict__ vc_dev_seq", "vc_dev_seq", "ptr"),
        ("uint32_t* __restrict__ vc_dev_done", "vc_dev_done", "ptr"),
        ("uint32_t* __restrict__ vc_peer_flag", "vc_peer_flag", "ptr"),
        ("int32_t vc_id", "vc_id", "i32"),
    ]
    tail = [
        "    if (vc_peer_flag != nullptr && vc_dev_seq != nullptr && vc_dev_done != nullptr) {",
        "        signal_vc_last_cta(vc_dev_seq, vc_dev_done, vc_peer_flag, vc_id);",
        "    }",
    ]
    return params, tail, [f"transfer:{transfer_mode}"]


# ---------------------------------------------------------------------------
# Specialized AST Lowering Emitters (Zero Dead Branches!)
# ---------------------------------------------------------------------------


def _cuda_codec_spec_type(spec: BufferSpec) -> tuple[str, int]:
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
        raise ValueError(f"Unsupported CodecMicroIR BufferSpec dtype for CUDA: {spec.dtype!r}")
    return dt_map[spec.dtype]


def _cuda_codec_params_and_call_args(
    micro: CodecMicroProgram,
    arg_prefix: str,
    blk_idx_expr: str,
    k_blk_expr: str,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Derive SM120 kernel params and block-offset call args from ``CodecMicroProgram.inputs``."""
    params: list[tuple[str, str, str]] = []
    call_args: list[str] = []
    for spec in micro.inputs:
        pname = f"{arg_prefix}{spec.name}"
        cty, eb = _cuda_codec_spec_type(spec)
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


def _emit_contract_c0_codec_kernel(
    prog: TileMonoidProgram,
    c_node: ContractNode,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    weight_micro: CodecMicroProgram,
) -> Sm120JitKernelSource:
    a_bf16 = _atom_is_bf16(c_node.lhs.primary_atom)
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type
        else c_node.lhs.primary_atom
    )
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = a_bf16 or o_bf16

    a_strides = c_node.lhs.layout.strides
    o_strides = (
        prog.epilogue.out_type.layout.strides
        if prog.epilogue.out_type
        else (prog.m * prog.n, prog.n, 1)
    )
    sa_b, sa_m, sa_k = (
        (int(a_strides[0]), int(a_strides[1]), int(a_strides[2]))
        if len(a_strides) == 3
        else (prog.m * prog.k, prog.k, 1)
    )
    so_b, so_m, so_n = (
        (int(o_strides[0]), int(o_strides[1]), int(o_strides[2]))
        if len(o_strides) == 3
        else (prog.m * prog.n, prog.n, 1)
    )

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "acc",
        scalar_eps,
        col_expr="col",
        out_idx_expr="out_idx",
        res_is_bf16=o_bf16,
        indent="        ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    codec_params, codec_call_args = _cuda_codec_params_and_call_args(
        weight_micro, "W_", "blk_idx", "static_cast<int64_t>(kb)"
    )

    a_ty = _c_elem_type(a_bf16)
    o_ty = _c_elem_type(o_bf16)
    params: list[tuple[str, str, str]] = [
        (f"const {a_ty}* __restrict__ A", "A", "ptr"),
        *codec_params,
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
    ]
    params.extend(ep_params)
    params.extend(tx_params)

    codec_fn_name = f"{kernel_name}_decode_w"
    helpers: list[str] = [
        _NVRTC_TYPE_PRELUDE,
        _NVRTC_FP16_HELPERS,
        _WARP_SUM_HELPER,
    ]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)
    helpers.append(emit_codec_cuda(weight_micro, codec_fn_name))

    sig_params = ",\n    ".join(p[0] for p in params)
    call_str = ", ".join([*codec_call_args, "lane", "wa", "wb"])
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);",
        "    const int32_t col = static_cast<int32_t>(blockIdx.x);",
        "    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);",
        "    if (b >= batch || row >= M || col >= N) return;",
        f"    const int64_t a_base = static_cast<int64_t>(b) * {sa_b}LL + static_cast<int64_t>(row) * {sa_m}LL;",
        "    const int32_t n_blocks = K >> 6;",
        "    const int64_t w_row_blk = (static_cast<int64_t>(b) * N + col) * n_blocks;",
        "    float acc = 0.0f;",
        "    for (int32_t kb = 0; kb < n_blocks; ++kb) {",
        "        const int64_t blk_idx = w_row_blk + kb;",
        "        float wa = 0.0f;",
        "        float wb = 0.0f;",
        f"        {codec_fn_name}({call_str});",
        "        const int32_t k0 = (kb << 6) + static_cast<int32_t>(lane << 1);",
        f"        const float aa = {_load_expr(f'A[a_base + static_cast<int64_t>(k0) * {sa_k}LL]', a_bf16)};",
        f"        const float ab = {_load_expr(f'A[a_base + static_cast<int64_t>(k0 + 1) * {sa_k}LL]', a_bf16)};",
        f"        acc = {_fma_expr('aa', 'wa', 'acc', c_node.fp_contract)};",
        f"        acc = {_fma_expr('ab', 'wb', 'acc', c_node.fp_contract)};",
        "    }",
        "    acc = warp_reduce_sum(acc);",
        "    if (lane == 0U) {",
        f"        const int64_t out_idx = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col) * {so_n}LL;",
        "        (void)out_idx;",
        *ep_stmts,
        f"        O[out_idx] = {_store_expr('acc', o_bf16)};",
        "    }",
        *tx_tail,
        "}",
    ]
    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    features = tuple(
        [
            "contract_codec_micro_ir",
            f"codec_bpe:{weight_micro.effective_bpe:.3f}",
            f"fp:{c_node.fp_contract.value}",
        ]
        + ep_feats
        + tx_feats
    )
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(32, 4, 1),
        smem_bytes=0,
        features=features,
        transfer_emit_mode=transfer_mode,
    )


def _emit_contract_c0_kernel(
    prog: TileMonoidProgram,
    c_node: ContractNode,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    weight_micro: CodecMicroProgram | None = None,
) -> Sm120JitKernelSource:
    if weight_micro is not None:
        return _emit_contract_c0_codec_kernel(
            prog, c_node, ep_ops, kernel_name, transfer_mode, weight_micro
        )
    a_bf16 = _atom_is_bf16(c_node.lhs.primary_atom)
    b_bf16 = _atom_is_bf16(c_node.rhs.primary_atom)
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else c_node.lhs.primary_atom
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = a_bf16 or b_bf16 or o_bf16
    has_fwht64 = any(op.kind == "fwht64" for op in ep_ops)

    a_strides = c_node.lhs.layout.strides
    b_strides = c_node.rhs.layout.strides
    o_strides = prog.epilogue.out_type.layout.strides if prog.epilogue.out_type else (prog.m * prog.n, prog.n, 1)
    sa_b, sa_m, sa_k = (int(a_strides[0]), int(a_strides[1]), int(a_strides[2])) if len(a_strides) == 3 else (prog.m * prog.k, prog.k, 1)
    sb_b, sb_n, sb_k = (int(b_strides[0]), int(b_strides[1]), int(b_strides[2])) if len(b_strides) == 3 else (prog.n * prog.k, prog.k, 1)
    so_b, so_m, so_n = (int(o_strides[0]), int(o_strides[1]), int(o_strides[2])) if len(o_strides) == 3 else (prog.m * prog.n, prog.n, 1)

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "acc",
        scalar_eps,
        col_expr="col",
        out_idx_expr="out_idx",
        res_is_bf16=o_bf16,
        indent="        ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    a_ty = _c_elem_type(a_bf16)
    b_ty = _c_elem_type(b_bf16)
    o_ty = _c_elem_type(o_bf16)

    params: list[tuple[str, str, str]] = [
        (f"const {a_ty}* __restrict__ A", "A", "ptr"),
        (f"const {b_ty}* __restrict__ B", "B", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
    ]
    params.extend(ep_params)
    params.extend(tx_params)

    helpers: list[str] = [_NVRTC_TYPE_PRELUDE]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if has_fwht64:
        helpers.append(_FWHT64_HELPER)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    fma_line = _fma_expr("sm_a[ty][tk]", "sm_b[tx][tk]", "acc", c_node.fp_contract)
    sig_params = ",\n    ".join(p[0] for p in params)

    # Emit FWHT-64 post-transform if requested (warp-pair orthonormal H_64/8 along N)
    if has_fwht64:
        # 1 warp = 32 lanes covers 64 columns per block (blockDim=(32, 4, 1))
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
            "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);",
            "    const unsigned int lane = static_cast<unsigned int>(threadIdx.x);",
            "    const int32_t col0 = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(lane) * 2;",
            "    if (b >= batch || row >= M) return;",
            f"    const int64_t a_base = static_cast<int64_t>(b) * {sa_b}LL + static_cast<int64_t>(row) * {sa_m}LL;",
            f"    const int64_t b_batch = static_cast<int64_t>(b) * {sb_b}LL;",
            "    float acc0 = 0.0f;",
            "    float acc1 = 0.0f;",
            "    for (int32_t k = 0; k < K; ++k) {",
            f"        const float av = {_load_expr(f'A[a_base + static_cast<int64_t>(k) * {sa_k}LL]', a_bf16)};",
            "        if (col0 < N) {",
            f"            const float bv0 = {_load_expr(f'B[b_batch + static_cast<int64_t>(col0) * {sb_n}LL + static_cast<int64_t>(k) * {sb_k}LL]', b_bf16)};",
            f"            acc0 = {_fma_expr('av', 'bv0', 'acc0', c_node.fp_contract)};",
            "        }",
            "        if (col0 + 1 < N) {",
            f"            const float bv1 = {_load_expr(f'B[b_batch + static_cast<int64_t>(col0 + 1) * {sb_n}LL + static_cast<int64_t>(k) * {sb_k}LL]', b_bf16)};",
            f"            acc1 = {_fma_expr('av', 'bv1', 'acc1', c_node.fp_contract)};",
            "        }",
            "    }",
        ]
        # Apply scalar epilogues to acc0 and acc1 before FWHT64
        ep0, _, _ = _emit_scalar_epilogue_stmts(
            "acc0", scalar_eps, col_expr="col0", out_idx_expr="out_idx0", res_is_bf16=o_bf16, indent="        "
        )
        ep1, _, _ = _emit_scalar_epilogue_stmts(
            "acc1", scalar_eps, col_expr="(col0 + 1)", out_idx_expr="out_idx1", res_is_bf16=o_bf16, indent="        "
        )
        body_lines.extend([
            "    if (col0 < N) {",
            f"        const int64_t out_idx0 = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col0) * {so_n}LL;",
            "        (void)out_idx0;",
            *ep0,
            "    }",
            "    if (col0 + 1 < N) {",
            f"        const int64_t out_idx1 = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col0 + 1) * {so_n}LL;",
            "        (void)out_idx1;",
            *ep1,
            "    }",
            "    fwht64_warp_pair(acc0, acc1, lane);",
            "    if (col0 < N) {",
            f"        const int64_t out_idx0 = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col0) * {so_n}LL;",
            f"        O[out_idx0] = {_store_expr('acc0', o_bf16)};",
            "    }",
            "    if (col0 + 1 < N) {",
            f"        const int64_t out_idx1 = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col0 + 1) * {so_n}LL;",
            f"        O[out_idx1] = {_store_expr('acc1', o_bf16)};",
            "    }",
            *tx_tail,
            "}",
        ])
        default_block = (32, 4, 1)
        smem_bytes = 0
    else:
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            "    constexpr int TILE = 16;",
            "    __shared__ float sm_a[TILE][TILE];",
            "    __shared__ float sm_b[TILE][TILE];",
            "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
            "    const int32_t tx = static_cast<int32_t>(threadIdx.x);",
            "    const int32_t ty = static_cast<int32_t>(threadIdx.y);",
            "    const int32_t row = static_cast<int32_t>(blockIdx.y) * TILE + ty;",
            "    const int32_t col = static_cast<int32_t>(blockIdx.x) * TILE + tx;",
            "    const int32_t b_row = static_cast<int32_t>(blockIdx.x) * TILE + ty;",
            "    if (b >= batch) return;",
            f"    const int64_t a_batch = static_cast<int64_t>(b) * {sa_b}LL;",
            f"    const int64_t b_batch = static_cast<int64_t>(b) * {sb_b}LL;",
            "    float acc = 0.0f;",
            "    for (int32_t k0 = 0; k0 < K; k0 += TILE) {",
            "        const int32_t ak = k0 + tx;",
            "        sm_a[ty][tx] = (row < M && ak < K)",
            f"            ? {_load_expr(f'A[a_batch + static_cast<int64_t>(row) * {sa_m}LL + static_cast<int64_t>(ak) * {sa_k}LL]', a_bf16)}",
            "            : 0.0f;",
            "        const int32_t bk = k0 + tx;",
            "        sm_b[ty][tx] = (b_row < N && bk < K)",
            f"            ? {_load_expr(f'B[b_batch + static_cast<int64_t>(b_row) * {sb_n}LL + static_cast<int64_t>(bk) * {sb_k}LL]', b_bf16)}",
            "            : 0.0f;",
            "        __syncthreads();",
            "        #pragma unroll",
            "        for (int tk = 0; tk < TILE; ++tk) {",
            f"            acc = {fma_line};",
            "        }",
            "        __syncthreads();",
            "    }",
            "    if (row < M && col < N) {",
            f"        const int64_t out_idx = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col) * {so_n}LL;",
            *ep_stmts,
            f"        O[out_idx] = {_store_expr('acc', o_bf16)};",
            "    }",
            *tx_tail,
            "}",
        ]
        default_block = (16, 16, 1)
        smem_bytes = 2 * 16 * 16 * 4

    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    features = tuple(["contract_smem_tiled", f"fp:{c_node.fp_contract.value}"] + ep_feats + tx_feats)
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=default_block,
        smem_bytes=smem_bytes,
        features=features,
        transfer_emit_mode=transfer_mode,
    )


def _emit_c0_row_reduce_kernel(
    prog: TileMonoidProgram,
    combine_kind: str,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
) -> Sm120JitKernelSource:
    in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = in_bf16 or o_bf16

    if combine_kind == "max":
        id_val = "-__uint_as_float(0x7F800000U)"
        acc_expr = "fmaxf(acc, v)"
        warp_fn = "warp_reduce_max"
        warp_helper = _WARP_MAX_HELPER
    elif combine_kind == "min":
        id_val = "__uint_as_float(0x7F800000U)"
        acc_expr = "fminf(acc, v)"
        warp_fn = "warp_reduce_min"
        warp_helper = _WARP_MIN_HELPER
    else:
        id_val = "0.0f"
        acc_expr = "acc + v"
        warp_fn = "warp_reduce_sum"
        warp_helper = _WARP_SUM_HELPER

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "res",
        scalar_eps,
        col_expr="row",
        out_idx_expr="out_idx",
        res_is_bf16=o_bf16,
        indent="        ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    in_ty = _c_elem_type(in_bf16)
    o_ty = _c_elem_type(o_bf16)
    params: list[tuple[str, str, str]] = [
        (f"const {in_ty}* __restrict__ X", "X", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t K", "K", "i32"),
    ]
    params.extend(ep_params)
    params.extend(tx_params)

    helpers: list[str] = [_NVRTC_TYPE_PRELUDE, warp_helper]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    __shared__ float sm[4];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || row >= M) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t warp = tid >> 5;",
        "    const int32_t lane = tid & 31;",
        "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K;",
        f"    float acc = {id_val};",
        "    for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {",
        f"        const float v = {_load_expr('X[row_off + k]', in_bf16)};",
        f"        acc = {acc_expr};",
        "    }",
        f"    acc = {warp_fn}(acc);",
        "    if (lane == 0) sm[warp] = acc;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        float res = (lane < 4) ? sm[lane] : {id_val};",
        f"        res = {warp_fn}(res);",
        "        if (lane == 0) {",
        "            const int64_t out_idx = static_cast<int64_t>(b) * M + row;",
        *ep_stmts,
        f"            O[out_idx] = {_store_expr('res', o_bf16)};",
        "        }",
        "    }",
        *tx_tail,
        "}",
    ]
    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind=combine_kind,
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=16,
        features=tuple([f"c0_reduce:{combine_kind}"] + ep_feats + tx_feats),
        transfer_emit_mode=transfer_mode,
    )


def _emit_c1_welford_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
) -> Sm120JitKernelSource:
    in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = in_bf16 or o_bf16

    ep_pd = dict(prog.epilogue.params)
    meta = dict(prog.metadata)
    eps = float(ep_pd.get("eps", meta.get("eps", 1e-5)))
    emit_norm = prog.epilogue.expr_kind == "welford_norm"

    in_ty = _c_elem_type(in_bf16)
    o_ty = _c_elem_type(o_bf16)
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    params: list[tuple[str, str, str]] = [
        (f"const {in_ty}* __restrict__ X", "X", "ptr"),
        ("float* __restrict__ out_mean", "out_mean", "ptr"),
        ("float* __restrict__ out_var", "out_var", "ptr"),
    ]
    if emit_norm:
        params.append((f"{o_ty}* __restrict__ out_norm", "out_norm", "ptr"))
    params.extend([
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t K", "K", "i32"),
    ])
    params.extend(tx_params)

    helpers: list[str] = [_NVRTC_TYPE_PRELUDE]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    helpers.append(
        """\
__device__ __forceinline__ void chan_welford_combine(
    float& c_a, float& m_a, float& m2_a,
    float c_b, float m_b, float m2_b) {
    const float c = c_a + c_b;
    if (c <= 0.0f) {
        c_a = 0.0f; m_a = 0.0f; m2_a = 0.0f;
        return;
    }
    if (c_a <= 0.0f) {
        c_a = c_b; m_a = m_b; m2_a = m2_b;
        return;
    }
    if (c_b <= 0.0f) {
        return;
    }
    const float inv_c = 1.0f / c;
    const float delta = m_b - m_a;
    m_a = m_a + delta * (c_b * inv_c);
    m2_a = m2_a + m2_b + (delta * delta) * ((c_a * inv_c) * c_b);
    c_a = c;
}
"""
    )

    sig_params = ",\n    ".join(p[0] for p in params)
    norm_block: list[str] = []
    if emit_norm:
        norm_block = [
            "    __syncthreads();",
            "    if (out_norm != nullptr) {",
            "        const float row_mean = sm_m[0];",
            f"        const float inv_std = rsqrtf((sm_c[0] > 0.0f ? (sm_m2[0] / sm_c[0]) : 0.0f) + {_fmt_f32(eps)});",
            "        for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {",
            f"            const float v = ({_load_expr('X[row_off + k]', in_bf16)} - row_mean) * inv_std;",
            f"            out_norm[row_off + k] = {_store_expr('v', o_bf16)};",
            "        }",
            "    }",
        ]

    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    __shared__ float sm_c[4];",
        "    __shared__ float sm_m[4];",
        "    __shared__ float sm_m2[4];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || row >= M) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t warp = tid >> 5;",
        "    const int32_t lane = tid & 31;",
        "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K;",
        "    float c = 0.0f;",
        "    float m = 0.0f;",
        "    float m2 = 0.0f;",
        "    for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {",
        f"        const float x = {_load_expr('X[row_off + k]', in_bf16)};",
        "        c += 1.0f;",
        "        const float delta = x - m;",
        "        m += delta / c;",
        "        const float delta2 = x - m;",
        "        m2 += delta * delta2;",
        "    }",
        *[
            line
            for mask in _SM120_FULL_WARP_XOR_MASKS_DESC
            for line in (
                "    {",
                f"        const float oc = __shfl_xor_sync(0xFFFFFFFFU, c, {int(mask)});",
                f"        const float om = __shfl_xor_sync(0xFFFFFFFFU, m, {int(mask)});",
                f"        const float om2 = __shfl_xor_sync(0xFFFFFFFFU, m2, {int(mask)});",
                "        chan_welford_combine(c, m, m2, oc, om, om2);",
                "    }",
            )
        ],
        "    if (lane == 0) {",
        "        sm_c[warp] = c;",
        "        sm_m[warp] = m;",
        "        sm_m2[warp] = m2;",
        "    }",
        "    __syncthreads();",
        "    if (tid == 0) {",
        "        float tc = sm_c[0], tm = sm_m[0], tm2 = sm_m2[0];",
        "        #pragma unroll",
        "        for (int w = 1; w < 4; ++w) {",
        "            chan_welford_combine(tc, tm, tm2, sm_c[w], sm_m[w], sm_m2[w]);",
        "        }",
        "        sm_c[0] = tc; sm_m[0] = tm; sm_m2[0] = tm2;",
        "        const int64_t out_idx = static_cast<int64_t>(b) * M + row;",
        "        if (out_mean != nullptr) out_mean[out_idx] = tm;",
        "        if (out_var != nullptr) out_var[out_idx] = (tc > 0.0f) ? (tm2 / tc) : 0.0f;",
        "    }",
        *norm_block,
        *tx_tail,
        "}",
    ]
    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    feats = ["c1_welford_chan"] + (["welford_norm"] if emit_norm else []) + tx_feats
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind="welford",
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=48,
        features=tuple(feats),
        transfer_emit_mode=transfer_mode,
    )


def _emit_c1_online_lse_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
) -> Sm120JitKernelSource:
    contract_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
    map_nodes = [n for n in prog.fold.body if isinstance(n, MapCoordNode)]
    meta = dict(prog.metadata)

    softcap = float(meta.get("softcap", 0.0))
    scale = 1.0
    for mn in map_nodes:
        mp = dict(mn.params)
        if "softcap" in mp and float(mp["softcap"]) > 0.0:
            softcap = float(mp["softcap"])
        if "scale" in mp:
            scale = float(mp["scale"])

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "lse",
        scalar_eps,
        col_expr="row",
        out_idx_expr="out_idx",
        res_is_bf16=False,
        indent="        ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    lse_combine_helper = """\
__device__ __forceinline__ void online_lse_pair(
    float& m_a, float& s_a, float m_b, float s_b) {
    if (s_b <= 0.0f) return;
    if (s_a <= 0.0f) {
        m_a = m_b; s_a = s_b;
        return;
    }
    const float m = fmaxf(m_a, m_b);
    s_a = s_a * expf(m_a - m) + s_b * expf(m_b - m);
    m_a = m;
}
"""

    feats: list[str] = ["c1_online_lse"]
    mod_stmts: list[str] = []
    if scale != 1.0:
        mod_stmts.append(f"        val *= {_fmt_f32(scale)};")
        feats.append(f"scale({scale:g})")
    if softcap > 0.0:
        mod_stmts.append(
            f"        val = {_fmt_f32(softcap)} * tanhf(val * {_fmt_f32(1.0 / softcap)});"
        )
        feats.append(f"softcap({softcap:g})")

    if contract_node is not None:
        h_bf16 = _atom_is_bf16(contract_node.lhs.primary_atom)
        w_bf16 = _atom_is_bf16(contract_node.rhs.primary_atom)
        need_bf16 = h_bf16 or w_bf16
        h_ty = _c_elem_type(h_bf16)
        w_ty = _c_elem_type(w_bf16)
        params: list[tuple[str, str, str]] = [
            (f"const {h_ty}* __restrict__ H", "H", "ptr"),
            (f"const {w_ty}* __restrict__ W", "W", "ptr"),
            ("float* __restrict__ out_lse", "out_lse", "ptr"),
            ("int32_t M", "M", "i32"),
            ("int32_t V", "V", "i32"),
            ("int32_t D", "D", "i32"),
        ]
        params.extend(ep_params)
        params.extend(tx_params)
        feats.append("fused_contract_lse")

        helpers: list[str] = [_NVRTC_TYPE_PRELUDE, lse_combine_helper]
        if need_bf16:
            helpers.append(_BF16_HELPERS)
        if transfer_mode != "none":
            helpers.append(_TRANSFER_SYS_HELPERS)

        sig_params = ",\n    ".join(p[0] for p in params)
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            "    __shared__ float sm_m[4];",
            "    __shared__ float sm_s[4];",
            "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
            "    if (row >= M) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
            "    const int32_t warp = tid >> 5;",
            "    const int32_t lane = tid & 31;",
            f"    const {h_ty}* h_row = H + static_cast<int64_t>(row) * D;",
            "    float m_loc = -__uint_as_float(0x7F800000U);",
            "    float s_loc = 0.0f;",
            "    for (int32_t v = tid; v < V; v += static_cast<int32_t>(blockDim.x)) {",
            f"        const {w_ty}* w_row = W + static_cast<int64_t>(v) * D;",
            "        float val = 0.0f;",
            "        for (int32_t d = 0; d < D; ++d) {",
            f"            val = {_fma_expr(_load_expr('h_row[d]', h_bf16), _load_expr('w_row[d]', w_bf16), 'val', contract_node.fp_contract)};",
            "        }",
            *mod_stmts,
            "        online_lse_pair(m_loc, s_loc, val, 1.0f);",
            "    }",
            *[
                line
                for mask in _SM120_FULL_WARP_XOR_MASKS_DESC
                for line in (
                    "    {",
                    f"        const float om = __shfl_xor_sync(0xFFFFFFFFU, m_loc, {int(mask)});",
                    f"        const float os = __shfl_xor_sync(0xFFFFFFFFU, s_loc, {int(mask)});",
                    "        online_lse_pair(m_loc, s_loc, om, os);",
                    "    }",
                )
            ],
            "    if (lane == 0) { sm_m[warp] = m_loc; sm_s[warp] = s_loc; }",
            "    __syncthreads();",
            "    if (tid == 0) {",
            "        float tm = sm_m[0], ts = sm_s[0];",
            "        #pragma unroll",
            "        for (int w = 1; w < 4; ++w) online_lse_pair(tm, ts, sm_m[w], sm_s[w]);",
            "        float lse = (ts > 0.0f) ? (tm + logf(ts)) : -__uint_as_float(0x7F800000U);",
            "        const int64_t out_idx = static_cast<int64_t>(row);",
            *ep_stmts,
            "        out_lse[out_idx] = lse;",
            "    }",
            *tx_tail,
            "}",
        ]
    else:
        in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
        in_ty = _c_elem_type(in_bf16)
        params = [
            (f"const {in_ty}* __restrict__ X", "X", "ptr"),
            ("float* __restrict__ out_lse", "out_lse", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t K", "K", "i32"),
        ]
        params.extend(ep_params)
        params.extend(tx_params)

        helpers = [_NVRTC_TYPE_PRELUDE, lse_combine_helper]
        if in_bf16:
            helpers.append(_BF16_HELPERS)
        if transfer_mode != "none":
            helpers.append(_TRANSFER_SYS_HELPERS)

        sig_params = ",\n    ".join(p[0] for p in params)
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            "    __shared__ float sm_m[4];",
            "    __shared__ float sm_s[4];",
            "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
            "    if (b >= batch || row >= M) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
            "    const int32_t warp = tid >> 5;",
            "    const int32_t lane = tid & 31;",
            "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K;",
            "    float m_loc = -__uint_as_float(0x7F800000U);",
            "    float s_loc = 0.0f;",
            "    for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {",
            f"        float val = {_load_expr('X[row_off + k]', in_bf16)};",
            *mod_stmts,
            "        online_lse_pair(m_loc, s_loc, val, 1.0f);",
            "    }",
            *[
                line
                for mask in _SM120_FULL_WARP_XOR_MASKS_DESC
                for line in (
                    "    {",
                    f"        const float om = __shfl_xor_sync(0xFFFFFFFFU, m_loc, {int(mask)});",
                    f"        const float os = __shfl_xor_sync(0xFFFFFFFFU, s_loc, {int(mask)});",
                    "        online_lse_pair(m_loc, s_loc, om, os);",
                    "    }",
                )
            ],
            "    if (lane == 0) { sm_m[warp] = m_loc; sm_s[warp] = s_loc; }",
            "    __syncthreads();",
            "    if (tid == 0) {",
            "        float tm = sm_m[0], ts = sm_s[0];",
            "        #pragma unroll",
            "        for (int w = 1; w < 4; ++w) online_lse_pair(tm, ts, sm_m[w], sm_s[w]);",
            "        float lse = (ts > 0.0f) ? (tm + logf(ts)) : -__uint_as_float(0x7F800000U);",
            "        const int64_t out_idx = static_cast<int64_t>(b) * M + row;",
            *ep_stmts,
            "        out_lse[out_idx] = lse;",
            "    }",
            *tx_tail,
            "}",
        ]

    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind="online_lse",
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=32,
        features=tuple(feats + ep_feats + tx_feats),
        transfer_emit_mode=transfer_mode,
    )


def _emit_c1_online_softmax_codec_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    kv_micro: CodecMicroProgram,
) -> Sm120JitKernelSource:
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    dk = int(meta.get("D_k", prog.inputs[0].shape[-1] if prog.inputs else 64))
    dv = int(meta.get("D_v", prog.n))
    if dk <= 0 or (dk % 64) != 0 or dv <= 0 or (dv % 64) != 0:
        raise ValueError(
            f"Codec-fused online_softmax requires D_k and D_v multiples of 64, got D_k={dk}, D_v={dv}"
        )
    dk_blks = dk // 64
    dv_blks = dv // 64

    q_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if len(prog.inputs) > 0 else TensorAtom.FP32)
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = q_bf16 or o_bf16

    score_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    sm_params = dict(score_node.params) if score_node is not None else {}
    scale = float(sm_params.get("scale", 1.0 / math.sqrt(max(1, dk))))
    softcap = float(sm_params.get("softcap", meta.get("softcap", 0.0)))
    has_causal, causal_diag, window_size = (
        _extract_guard_bounds(score_node.guard)
        if score_node is not None
        else (bool(meta.get("causal", False)), 1, int(meta.get("window_size", 0)))
    )
    if "causal" in sm_params:
        has_causal = bool(sm_params["causal"])
    if "causal_diag" in sm_params:
        causal_diag = int(sm_params["causal_diag"])
    if "window_size" in sm_params:
        window_size = int(sm_params["window_size"])
    save_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", False)))
    fp_contract = score_node.fp_contract if score_node is not None else FpContract.FMA_FUSED

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts_a, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "out_a",
        scalar_eps,
        col_expr="d0",
        out_idx_expr="out_idx0",
        res_is_bf16=o_bf16,
        indent="        ",
    )
    ep_stmts_b, _, _ = _emit_scalar_epilogue_stmts(
        "out_b",
        scalar_eps,
        col_expr="d1",
        out_idx_expr="out_idx1",
        res_is_bf16=o_bf16,
        indent="        ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    k_params, k_call_args = _cuda_codec_params_and_call_args(
        kv_micro, "K_", "k_blk_idx", "static_cast<int64_t>(kb)"
    )
    v_params, v_call_args = _cuda_codec_params_and_call_args(
        kv_micro, "V_", "v_blk_idx", "static_cast<int64_t>(vb)"
    )

    q_ty = _c_elem_type(q_bf16)
    o_ty = _c_elem_type(o_bf16)
    params: list[tuple[str, str, str]] = [
        (f"const {q_ty}* __restrict__ Q", "Q", "ptr"),
        *k_params,
        *v_params,
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
    ]
    if save_lse:
        params.append(("float* __restrict__ LSE", "LSE", "ptr"))
    params.extend([
        ("int32_t batch", "batch", "i32"),
        ("int32_t Q_len", "Q_len", "i32"),
        ("int32_t KV_len", "KV_len", "i32"),
    ])
    params.extend(ep_params)
    params.extend(tx_params)

    codec_fn_name = f"{kernel_name}_decode_kv"
    helpers: list[str] = [
        _NVRTC_TYPE_PRELUDE,
        _NVRTC_FP16_HELPERS,
        _WARP_SUM_HELPER,
    ]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)
    helpers.append(emit_codec_cuda(kv_micro, codec_fn_name))

    feats: list[str] = [
        "c1_online_softmax_codec",
        f"kv_codec_bpe:{kv_micro.effective_bpe:.3f}",
        f"dk={dk}",
        f"dv={dv}",
    ]
    bound_stmts: list[str] = ["    int32_t k_start = 0;", "    int32_t k_end = KV_len;"]
    if has_causal:
        bound_stmts.append(f"    const int32_t c_end = q_idx + {causal_diag};")
        bound_stmts.append("    if (c_end < k_end) k_end = c_end;")
        feats.append(f"causal(diag={causal_diag})")
    if window_size > 0:
        bound_stmts.append(f"    const int32_t w_lo = q_idx - {window_size};")
        bound_stmts.append(f"    const int32_t w_hi = q_idx + {window_size} + 1;")
        bound_stmts.append("    if (w_lo > k_start) k_start = w_lo;")
        bound_stmts.append("    if (w_hi < k_end) k_end = w_hi;")
        feats.append(f"window({window_size})")

    score_mod_lines: list[str] = []
    if scale != 1.0:
        score_mod_lines.append(f"        s *= {_fmt_f32(scale)};")
        feats.append(f"scale({scale:g})")
    if softcap > 0.0:
        score_mod_lines.append(
            f"        s = {_fmt_f32(softcap)} * tanhf(s * {_fmt_f32(1.0 / softcap)});"
        )
        feats.append(f"softcap({softcap:g})")

    lse_store_lines: list[str] = []
    if save_lse:
        feats.append("save_lse")
        lse_store_lines = [
            "    if (lane == 0U && LSE != nullptr) {",
            "        LSE[static_cast<int64_t>(b) * Q_len + q_idx] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -__uint_as_float(0x7F800000U);",
            "    }",
        ]

    sig_params = ",\n    ".join(p[0] for p in params)
    k_call_str = ", ".join([*k_call_args, "lane", "ka", "kb_val"])
    v_call_str = ", ".join([*v_call_args, "lane", "va", "vb_val"])
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        f"    constexpr int32_t DK = {dk};",
        f"    constexpr int32_t DV = {dv};",
        f"    constexpr int32_t DK_BLKS = {dk_blks};",
        f"    constexpr int32_t DV_BLKS = {dv_blks};",
        "    const int32_t q_idx = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);",
        "    if (b >= batch || q_idx >= Q_len) return;",
        f"    const {q_ty}* q_ptr = Q + (static_cast<int64_t>(b) * Q_len + q_idx) * DK;",
        "    float q_a[DK_BLKS];",
        "    float q_b[DK_BLKS];",
        "    #pragma unroll",
        "    for (int32_t kb = 0; kb < DK_BLKS; ++kb) {",
        "        const int32_t d0 = (kb << 6) + static_cast<int32_t>(lane << 1);",
        f"        q_a[kb] = {_load_expr('q_ptr[d0]', q_bf16)};",
        f"        q_b[kb] = {_load_expr('q_ptr[d0 + 1]', q_bf16)};",
        "    }",
        "    float acc_o_a[DV_BLKS];",
        "    float acc_o_b[DV_BLKS];",
        "    #pragma unroll",
        "    for (int32_t vb = 0; vb < DV_BLKS; ++vb) { acc_o_a[vb] = 0.0f; acc_o_b[vb] = 0.0f; }",
        "    float m_i = -__uint_as_float(0x7F800000U);",
        "    float l_i = 0.0f;",
        *bound_stmts,
        "    for (int32_t k_idx = k_start; k_idx < k_end; ++k_idx) {",
        "        const int64_t k_row_blk = (static_cast<int64_t>(b) * KV_len + k_idx) * DK_BLKS;",
        "        float dot = 0.0f;",
        "        #pragma unroll",
        "        for (int32_t kb = 0; kb < DK_BLKS; ++kb) {",
        "            const int64_t k_blk_idx = k_row_blk + kb;",
        "            float ka = 0.0f;",
        "            float kb_val = 0.0f;",
        f"            {codec_fn_name}({k_call_str});",
        f"            dot = {_fma_expr('q_a[kb]', 'ka', 'dot', fp_contract)};",
        f"            dot = {_fma_expr('q_b[kb]', 'kb_val', 'dot', fp_contract)};",
        "        }",
        "        float s = warp_reduce_sum(dot);",
        *score_mod_lines,
        "        const float m_new = fmaxf(m_i, s);",
        "        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;",
        "        const float p = expf(s - m_new);",
        "        l_i = l_i * alpha + p;",
        "        m_i = m_new;",
        "        const int64_t v_row_blk = (static_cast<int64_t>(b) * KV_len + k_idx) * DV_BLKS;",
        "        #pragma unroll",
        "        for (int32_t vb = 0; vb < DV_BLKS; ++vb) {",
        "            const int64_t v_blk_idx = v_row_blk + vb;",
        "            float va = 0.0f;",
        "            float vb_val = 0.0f;",
        f"            {codec_fn_name}({v_call_str});",
        "            acc_o_a[vb] = fmaf(p, va, acc_o_a[vb] * alpha);",
        "            acc_o_b[vb] = fmaf(p, vb_val, acc_o_b[vb] * alpha);",
        "        }",
        "    }",
        "    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;",
        "    const int64_t o_row_off = (static_cast<int64_t>(b) * Q_len + q_idx) * DV;",
        "    #pragma unroll",
        "    for (int32_t vb = 0; vb < DV_BLKS; ++vb) {",
        "        const int32_t d0 = (vb << 6) + static_cast<int32_t>(lane << 1);",
        "        const int32_t d1 = d0 + 1;",
        "        float out_a = acc_o_a[vb] * inv_l;",
        "        float out_b = acc_o_b[vb] * inv_l;",
        "        const int64_t out_idx0 = o_row_off + d0;",
        "        const int64_t out_idx1 = o_row_off + d1;",
        "        (void)out_idx0; (void)out_idx1;",
        *ep_stmts_a,
        *ep_stmts_b,
        f"        O[out_idx0] = {_store_expr('out_a', o_bf16)};",
        f"        O[out_idx1] = {_store_expr('out_b', o_bf16)};",
        "    }",
        *lse_store_lines,
        *tx_tail,
        "}",
    ]
    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind="online_softmax",
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(32, 1, 1),
        smem_bytes=0,
        features=tuple(feats + ep_feats + tx_feats),
        transfer_emit_mode=transfer_mode,
    )


def _emit_c1_online_softmax_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    kv_micro: CodecMicroProgram | None = None,
) -> Sm120JitKernelSource:
    if kv_micro is not None:
        return _emit_c1_online_softmax_codec_kernel(
            prog, ep_ops, kernel_name, transfer_mode, kv_micro
        )
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    dk = int(meta.get("D_k", prog.inputs[0].shape[-1] if prog.inputs else 64))
    dv = int(meta.get("D_v", prog.n))

    q_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if len(prog.inputs) > 0 else TensorAtom.FP32)
    k_bf16 = _atom_is_bf16(prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.FP32)
    v_bf16 = _atom_is_bf16(prog.inputs[2].primary_atom if len(prog.inputs) > 2 else TensorAtom.FP32)
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = q_bf16 or k_bf16 or v_bf16 or o_bf16

    score_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    sm_params = dict(score_node.params) if score_node is not None else {}
    scale = float(sm_params.get("scale", 1.0 / math.sqrt(max(1, dk))))
    softcap = float(sm_params.get("softcap", meta.get("softcap", 0.0)))
    has_causal, causal_diag, window_size = (
        _extract_guard_bounds(score_node.guard)
        if score_node is not None
        else (bool(meta.get("causal", False)), 1, int(meta.get("window_size", 0)))
    )
    if "causal" in sm_params:
        has_causal = bool(sm_params["causal"])
    if "causal_diag" in sm_params:
        causal_diag = int(sm_params["causal_diag"])
    if "window_size" in sm_params:
        window_size = int(sm_params["window_size"])
    save_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", False)))

    dk_per_lane = max(1, (dk + 31) // 32)
    dv_per_lane = max(1, (dv + 31) // 32)
    fp_contract = score_node.fp_contract if score_node is not None else FpContract.FMA_FUSED

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "out_val",
        scalar_eps,
        col_expr="d",
        out_idx_expr="out_idx",
        res_is_bf16=o_bf16,
        indent="            ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    q_ty = _c_elem_type(q_bf16)
    k_ty = _c_elem_type(k_bf16)
    v_ty = _c_elem_type(v_bf16)
    o_ty = _c_elem_type(o_bf16)

    params: list[tuple[str, str, str]] = [
        (f"const {q_ty}* __restrict__ Q", "Q", "ptr"),
        (f"const {k_ty}* __restrict__ K", "K", "ptr"),
        (f"const {v_ty}* __restrict__ V", "V", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
    ]
    if save_lse:
        params.append(("float* __restrict__ LSE", "LSE", "ptr"))
    params.extend([
        ("int32_t batch", "batch", "i32"),
        ("int32_t Q_len", "Q_len", "i32"),
        ("int32_t KV_len", "KV_len", "i32"),
    ])
    params.extend(ep_params)
    params.extend(tx_params)

    helpers: list[str] = [_NVRTC_TYPE_PRELUDE, _WARP_SUM_HELPER]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    feats: list[str] = ["c1_online_softmax", f"dk={dk}", f"dv={dv}"]
    bound_stmts: list[str] = ["    int32_t k_start = 0;", "    int32_t k_end = KV_len;"]
    if has_causal:
        # Valid iff k < q + causal_diag  <=> k <= q + causal_diag - 1
        bound_stmts.append(f"    const int32_t c_end = q_idx + {causal_diag};")
        bound_stmts.append("    if (c_end < k_end) k_end = c_end;")
        feats.append(f"causal(diag={causal_diag})")
    if window_size > 0:
        bound_stmts.append(f"    const int32_t w_lo = q_idx - {window_size};")
        bound_stmts.append(f"    const int32_t w_hi = q_idx + {window_size} + 1;")
        bound_stmts.append("    if (w_lo > k_start) k_start = w_lo;")
        bound_stmts.append("    if (w_hi < k_end) k_end = w_hi;")
        feats.append(f"window({window_size})")

    score_mod_lines: list[str] = []
    if scale != 1.0:
        score_mod_lines.append(f"        s *= {_fmt_f32(scale)};")
        feats.append(f"scale({scale:g})")
    if softcap > 0.0:
        score_mod_lines.append(
            f"        s = {_fmt_f32(softcap)} * tanhf(s * {_fmt_f32(1.0 / softcap)});"
        )
        feats.append(f"softcap({softcap:g})")

    lse_store_lines: list[str] = []
    if save_lse:
        feats.append("save_lse")
        lse_store_lines = [
            "    if (lane == 0 && LSE != nullptr) {",
            "        LSE[static_cast<int64_t>(b) * Q_len + q_idx] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -__uint_as_float(0x7F800000U);",
            "    }",
        ]

    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        f"    constexpr int32_t DK = {dk};",
        f"    constexpr int32_t DV = {dv};",
        f"    constexpr int32_t DK_PER_LANE = {dk_per_lane};",
        f"    constexpr int32_t DV_PER_LANE = {dv_per_lane};",
        "    const int32_t q_idx = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t lane = static_cast<int32_t>(threadIdx.x);",
        "    if (b >= batch || q_idx >= Q_len) return;",
        f"    const {q_ty}* q_ptr = Q + (static_cast<int64_t>(b) * Q_len + q_idx) * DK;",
        f"    const {k_ty}* k_base = K + static_cast<int64_t>(b) * KV_len * DK;",
        f"    const {v_ty}* v_base = V + static_cast<int64_t>(b) * KV_len * DV;",
        "    float q_reg[DK_PER_LANE];",
        "    #pragma unroll",
        "    for (int32_t i = 0; i < DK_PER_LANE; ++i) {",
        "        const int32_t d = lane + i * 32;",
        f"        q_reg[i] = (d < DK) ? {_load_expr('q_ptr[d]', q_bf16)} : 0.0f;",
        "    }",
        "    float acc_o[DV_PER_LANE];",
        "    #pragma unroll",
        "    for (int32_t i = 0; i < DV_PER_LANE; ++i) acc_o[i] = 0.0f;",
        "    float m_i = -__uint_as_float(0x7F800000U);",
        "    float l_i = 0.0f;",
        *bound_stmts,
        "    for (int32_t k_idx = k_start; k_idx < k_end; ++k_idx) {",
        f"        const {k_ty}* k_ptr = k_base + static_cast<int64_t>(k_idx) * DK;",
        "        float dot = 0.0f;",
        "        #pragma unroll",
        "        for (int32_t i = 0; i < DK_PER_LANE; ++i) {",
        "            const int32_t d = lane + i * 32;",
        "            if (d < DK) {",
        f"                dot = {_fma_expr('q_reg[i]', _load_expr('k_ptr[d]', k_bf16), 'dot', fp_contract)};",
        "            }",
        "        }",
        "        float s = warp_reduce_sum(dot);",
        *score_mod_lines,
        "        const float m_new = fmaxf(m_i, s);",
        "        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;",
        "        const float p = expf(s - m_new);",
        "        l_i = l_i * alpha + p;",
        "        m_i = m_new;",
        f"        const {v_ty}* v_ptr = v_base + static_cast<int64_t>(k_idx) * DV;",
        "        #pragma unroll",
        "        for (int32_t i = 0; i < DV_PER_LANE; ++i) {",
        "            const int32_t d = lane + i * 32;",
        "            if (d < DV) {",
        f"                acc_o[i] = fmaf(p, {_load_expr('v_ptr[d]', v_bf16)}, acc_o[i] * alpha);",
        "            }",
        "        }",
        "    }",
        "    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;",
        "    const int64_t o_row_off = (static_cast<int64_t>(b) * Q_len + q_idx) * DV;",
        "    #pragma unroll",
        "    for (int32_t i = 0; i < DV_PER_LANE; ++i) {",
        "        const int32_t d = lane + i * 32;",
        "        if (d < DV) {",
        "            float out_val = acc_o[i] * inv_l;",
        "            const int64_t out_idx = o_row_off + d;",
        *ep_stmts,
        f"            O[out_idx] = {_store_expr('out_val', o_bf16)};",
        "        }",
        "    }",
        *lse_store_lines,
        *tx_tail,
        "}",
    ]
    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind="online_softmax",
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(32, 1, 1),
        smem_bytes=0,
        features=tuple(feats + ep_feats + tx_feats),
        transfer_emit_mode=transfer_mode,
    )


def _emit_c2_affine_scan_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
) -> Sm120JitKernelSource:
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    step_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    st_pd = dict(step_node.params) if step_node is not None else {}

    direction = str(
        st_pd.get("direction", ep_pd.get("direction", meta.get("scan_direction", "forward")))
    ).lower()
    if direction not in ("forward", "reverse"):
        raise ValueError(f"Unsupported affine scan direction: {direction!r}")
    is_scalar_gain = bool(prog.fold.monoid.is_block_scalar_gain)
    fp_contract = step_node.fp_contract if step_node is not None else FpContract.FMA_FUSED

    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.FP32
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else b_atom
    b_bf16 = _atom_is_bf16(b_atom)
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = b_bf16 or o_bf16

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "out_val",
        scalar_eps,
        col_expr="d",
        out_idx_expr="idx",
        res_is_bf16=o_bf16,
        indent="        ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    b_ty = _c_elem_type(b_bf16)
    o_ty = _c_elem_type(o_bf16)
    params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ A_decay", "A_decay", "ptr"),
        (f"const {b_ty}* __restrict__ B_input", "B_input", "ptr"),
        (f"{o_ty}* __restrict__ Y_out", "Y_out", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t L", "L", "i32"),
        ("int32_t D", "D", "i32"),
    ]
    params.extend(ep_params)
    params.extend(tx_params)

    helpers: list[str] = [_NVRTC_TYPE_PRELUDE]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    sig_params = ",\n    ".join(p[0] for p in params)
    if direction == "forward":
        a_load = (
            "A_decay[static_cast<int64_t>(b) * L + t]"
            if is_scalar_gain
            else "A_decay[(static_cast<int64_t>(b) * L + t) * D + d]"
        )
        scan_lines = [
            "    float h = 0.0f;",
            "    for (int32_t t = 0; t < L; ++t) {",
            "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
            f"        const float bv = {_load_expr('B_input[idx]', b_bf16)};",
            f"        const float av = (t == 0) ? 0.0f : {a_load};",
            f"        h = {_fma_expr('av', 'h', 'bv', fp_contract)};",
            "        float out_val = h;",
            *ep_stmts,
            f"        Y_out[idx] = {_store_expr('out_val', o_bf16)};",
            "    }",
        ]
    else:
        # Exact VJP adjoint F*(g): z[L-1] = g[L-1], z[t] = a[t+1] * z[t+1] + g[t]
        a_next_load = (
            "A_decay[static_cast<int64_t>(b) * L + (t + 1)]"
            if is_scalar_gain
            else "A_decay[(static_cast<int64_t>(b) * L + (t + 1)) * D + d]"
        )
        scan_lines = [
            "    float z = 0.0f;",
            "    for (int32_t t = L - 1; t >= 0; --t) {",
            "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
            f"        const float gv = {_load_expr('B_input[idx]', b_bf16)};",
            f"        const float av = (t == L - 1) ? 0.0f : {a_next_load};",
            f"        z = {_fma_expr('av', 'z', 'gv', fp_contract)};",
            "        float out_val = z;",
            *ep_stmts,
            f"        Y_out[idx] = {_store_expr('out_val', o_bf16)};",
            "    }",
        ]

    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    const int32_t d = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || d >= D || L <= 0) return;",
        *scan_lines,
        *tx_tail,
        "}",
    ]
    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    gain_tag = "scalar" if is_scalar_gain else "diag"
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind="affine_scan",
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=0,
        features=tuple([f"c2_affine_scan:{direction}:{gain_tag}"] + ep_feats + tx_feats),
        transfer_emit_mode=transfer_mode,
    )


def _emit_c2_matrix_scan_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
) -> Sm120JitKernelSource:
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    dk = int(meta.get("D_k", prog.m))
    dv = int(meta.get("D_v", prog.n))
    wy_rank = int(meta.get("wy_rank", ep_pd.get("wy_rank", 0)))
    direction = str(meta.get("scan_direction", ep_pd.get("direction", "forward"))).lower()
    is_rev = direction == "reverse" or bool(meta.get("transition_transpose", False))

    in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = in_bf16 or o_bf16
    in_ty = _c_elem_type(in_bf16)
    o_ty = _c_elem_type(o_bf16)

    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    helpers: list[str] = [_NVRTC_TYPE_PRELUDE]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    if wy_rank > 0:
        # Compact-WY recurrence:
        #   Forward: S_t = alpha_t * S_{t-1} - W_t @ (Y_t^T @ S_{t-1}) + B_t
        #   Reverse: Z_t = alpha_{t+1} * Z_{t+1} - Y_{t+1} @ (W_{t+1}^T @ Z_{t+1}) + G_t
        params: list[tuple[str, str, str]] = [
            ("const float* __restrict__ alpha", "alpha", "ptr"),
            (f"const {in_ty}* __restrict__ WY_W", "WY_W", "ptr"),
            (f"const {in_ty}* __restrict__ WY_Y", "WY_Y", "ptr"),
            (f"const {in_ty}* __restrict__ B_in", "B_in", "ptr"),
            (f"{o_ty}* __restrict__ S_out", "S_out", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t L", "L", "i32"),
        ]
        params.extend(tx_params)
        sig_params = ",\n    ".join(p[0] for p in params)
        left_mat = "WY_Y" if is_rev else "WY_W"
        right_mat = "WY_W" if is_rev else "WY_Y"
        t_loop = "for (int32_t t = L - 1; t >= 0; --t)" if is_rev else "for (int32_t t = 0; t < L; ++t)"
        t_a = "(t + 1)" if is_rev else "t"
        is_first = "(t == L - 1)" if is_rev else "(t == 0)"
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            f"    constexpr int32_t DK = {dk};",
            f"    constexpr int32_t DV = {dv};",
            f"    constexpr int32_t R = {wy_rank};",
            "    __shared__ float sm_s[DK * DV];",
            "    __shared__ float sm_proj[R * DV];",
            "    const int32_t b = static_cast<int32_t>(blockIdx.x);",
            "    if (b >= batch || L <= 0) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
            "    for (int32_t i = tid; i < DK * DV; i += static_cast<int32_t>(blockDim.x)) sm_s[i] = 0.0f;",
            "    __syncthreads();",
            f"    {t_loop} {{",
            f"        const float a_val = {is_first} ? 0.0f : alpha[static_cast<int64_t>(b) * L + {t_a}];",
            f"        const int64_t mat_off = (static_cast<int64_t>(b) * L + {t_a}) * DK * R;",
            "        const int64_t b_off = (static_cast<int64_t>(b) * L + t) * DK * DV;",
            f"        if (!{is_first}) {{",
            "            for (int32_t idx = tid; idx < R * DV; idx += static_cast<int32_t>(blockDim.x)) {",
            "                const int32_t r = idx / DV;",
            "                const int32_t v = idx - r * DV;",
            "                float acc = 0.0f;",
            "                for (int32_t k = 0; k < DK; ++k) {",
            f"                    acc = fmaf({_load_expr(f'{right_mat}[mat_off + k * R + r]', in_bf16)}, sm_s[k * DV + v], acc);",
            "                }",
            "                sm_proj[idx] = acc;",
            "            }",
            "        }",
            "        __syncthreads();",
            "        for (int32_t idx = tid; idx < DK * DV; idx += static_cast<int32_t>(blockDim.x)) {",
            "            const int32_t k = idx / DV;",
            "            const int32_t v = idx - k * DV;",
            f"            float val = {_load_expr('B_in[b_off + idx]', in_bf16)};",
            f"            if (!{is_first}) {{",
            "                float wy_corr = 0.0f;",
            "                for (int32_t r = 0; r < R; ++r) {",
            f"                    wy_corr = fmaf({_load_expr(f'{left_mat}[mat_off + k * R + r]', in_bf16)}, sm_proj[r * DV + v], wy_corr);",
            "                }",
            "                val = fmaf(a_val, sm_s[idx], val) - wy_corr;",
            "            }",
            "            sm_s[idx] = val;",
            f"            S_out[b_off + idx] = {_store_expr('val', o_bf16)};",
            "        }",
            "        __syncthreads();",
            "    }",
            *tx_tail,
            "}",
        ]
        smem_bytes = (dk * dv + wy_rank * dv) * 4
        mode_tag = f"wy_r{wy_rank}"
    else:
        params = [
            (f"const {in_ty}* __restrict__ A_trans", "A_trans", "ptr"),
            (f"const {in_ty}* __restrict__ B_in", "B_in", "ptr"),
            (f"{o_ty}* __restrict__ S_out", "S_out", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t L", "L", "i32"),
        ]
        params.extend(tx_params)
        sig_params = ",\n    ".join(p[0] for p in params)
        t_loop = "for (int32_t t = L - 1; t >= 0; --t)" if is_rev else "for (int32_t t = 0; t < L; ++t)"
        t_a = "(t + 1)" if is_rev else "t"
        is_first = "(t == L - 1)" if is_rev else "(t == 0)"
        a_idx = "j * DK + k" if is_rev else "k * DK + j"
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            f"    constexpr int32_t DK = {dk};",
            f"    constexpr int32_t DV = {dv};",
            "    __shared__ float sm_prev[DK * DV];",
            "    __shared__ float sm_next[DK * DV];",
            "    const int32_t b = static_cast<int32_t>(blockIdx.x);",
            "    if (b >= batch || L <= 0) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
            "    for (int32_t i = tid; i < DK * DV; i += static_cast<int32_t>(blockDim.x)) sm_prev[i] = 0.0f;",
            "    __syncthreads();",
            f"    {t_loop} {{",
            f"        const int64_t a_off = (static_cast<int64_t>(b) * L + {t_a}) * DK * DK;",
            "        const int64_t b_off = (static_cast<int64_t>(b) * L + t) * DK * DV;",
            "        for (int32_t idx = tid; idx < DK * DV; idx += static_cast<int32_t>(blockDim.x)) {",
            "            const int32_t k = idx / DV;",
            "            const int32_t v = idx - k * DV;",
            f"            float val = {_load_expr('B_in[b_off + idx]', in_bf16)};",
            f"            if (!{is_first}) {{",
            "                for (int32_t j = 0; j < DK; ++j) {",
            f"                    val = fmaf({_load_expr(f'A_trans[a_off + {a_idx}]', in_bf16)}, sm_prev[j * DV + v], val);",
            "                }",
            "            }",
            "            sm_next[idx] = val;",
            f"            S_out[b_off + idx] = {_store_expr('val', o_bf16)};",
            "        }",
            "        __syncthreads();",
            "        for (int32_t i = tid; i < DK * DV; i += static_cast<int32_t>(blockDim.x)) sm_prev[i] = sm_next[i];",
            "        __syncthreads();",
            "    }",
            *tx_tail,
            "}",
        ]
        smem_bytes = 2 * dk * dv * 4
        mode_tag = "full"

    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    dir_tag = "reverse" if is_rev else "forward"
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind="matrix_scan",
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple([f"c2_matrix_scan:{dir_tag}:{mode_tag}"] + tx_feats),
        transfer_emit_mode=transfer_mode,
    )


# ---------------------------------------------------------------------------
# First-Class IndirectTileDomain Lowering (grouped_moe, paged_kv, ragged_ep)
# ---------------------------------------------------------------------------


def _emit_indirect_grouped_moe_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    weight_micro: CodecMicroProgram | None = None,
) -> Sm120JitKernelSource:
    """Lower ``IndirectTileDomain(mode='grouped_moe')`` into ragged grouped MoE GEMM/GEMV.

    Supports BOTH raw BF16/FP32 weights AND ``CodecMicroIR`` weights (NVFP4 / MXFP8 /
    Had8 / BlockSplitSum / any ``CodecExpr``), plus fused SwiGLU / GeGLU / SiLU / GeLU
    epilogues and backward scatter-add when ``indirect_domain.direction == 'backward'``.
    """
    ind = prog.indirect_domain
    assert ind is not None and ind.mode == "grouped_moe"
    is_bwd = str(ind.direction).lower() == "backward"

    c_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
    act_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    act_pd = dict(act_node.params) if act_node is not None else {}

    activation = str(
        ep_pd.get("activation", act_pd.get("activation", meta.get("activation", "none")))
    ).strip().lower()
    if is_bwd:
        is_gated = False
        activation = "none"
    else:
        is_gated = activation in ("swiglu", "geglu")

    x_bf16 = _atom_is_bf16(
        c_node.lhs.primary_atom
        if c_node is not None
        else (prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    )
    w_bf16 = _atom_is_bf16(
        c_node.rhs.primary_atom
        if c_node is not None
        else (prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.BF16)
    )
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type is not None
        else (TensorAtom.FP32 if is_bwd else TensorAtom.BF16)
    )
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = x_bf16 or o_bf16 or (w_bf16 and weight_micro is None)
    fp_contract = c_node.fp_contract if c_node is not None else FpContract.FMA_FUSED

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "val",
        scalar_eps,
        col_expr="col",
        out_idx_expr="out_idx",
        res_is_bf16=o_bf16,
        indent="        ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    x_ty = _c_elem_type(x_bf16)
    w_ty = _c_elem_type(w_bf16)
    o_ty = _c_elem_type(o_bf16)

    helpers: list[str] = [_NVRTC_TYPE_PRELUDE, _WARP_SUM_HELPER]
    if weight_micro is not None:
        helpers.append(_NVRTC_FP16_HELPERS)
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if is_bwd and o_bf16:
        helpers.append(_BF16_ATOMIC_ADD_HELPER)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    feats: list[str] = [
        "indirect:grouped_moe",
        f"direction:{'backward' if is_bwd else 'forward'}",
        f"act:{activation}",
        f"fp:{fp_contract.value}",
    ]

    if weight_micro is not None:
        codec_fn_name = f"{kernel_name}_decode_w"
        helpers.append(emit_codec_cuda(weight_micro, codec_fn_name))
        codec_params, gate_call_args = _cuda_codec_params_and_call_args(
            weight_micro, "W_", "blk_idx_gate", "static_cast<int64_t>(kb)"
        )
        _, up_call_args = _cuda_codec_params_and_call_args(
            weight_micro, "W_", "blk_idx_up", "static_cast<int64_t>(kb)"
        )
        params: list[tuple[str, str, str]] = [
            (f"const {x_ty}* __restrict__ X", "X", "ptr"),
            *codec_params,
            ("const int32_t* __restrict__ expert_offsets", "expert_offsets", "ptr"),
            ("const int32_t* __restrict__ token_indices", "token_indices", "ptr"),
            (f"{o_ty}* __restrict__ O", "O", "ptr"),
            ("int32_t num_experts", "num_experts", "i32"),
            ("int32_t K", "K", "i32"),
            ("int32_t N_out", "N_out", "i32"),
        ]
        feats.extend(
            [
                "grouped_moe_codec_micro_ir",
                f"codec_bpe:{weight_micro.effective_bpe:.3f}",
            ]
        )
        gate_call_str = ", ".join([*gate_call_args, "lane", "wg_a", "wg_b"])
        up_call_str = ", ".join([*up_call_args, "lane", "wu_a", "wu_b"])
        w_rows_expr = "(static_cast<int64_t>(N_out) * 2LL)" if is_gated else "static_cast<int64_t>(N_out)"
        dot_lines: list[str] = [
            "    const int32_t n_blocks = K >> 6;",
            f"    const int64_t w_exp_rows = static_cast<int64_t>(e) * {w_rows_expr};",
            "    const int64_t w_gate_blk_base = (w_exp_rows + col) * n_blocks;",
            *(
                ["    const int64_t w_up_blk_base = (w_exp_rows + col + N_out) * n_blocks;"]
                if is_gated
                else []
            ),
            "    float acc_gate = 0.0f;",
            *(["    float acc_up = 0.0f;"] if is_gated else []),
            "    for (int32_t kb = 0; kb < n_blocks; ++kb) {",
            "        const int32_t k0 = (kb << 6) + static_cast<int32_t>(lane << 1);",
            f"        const float xa = {_load_expr('x_row[k0]', x_bf16)};",
            f"        const float xb = {_load_expr('x_row[k0 + 1]', x_bf16)};",
            "        const int64_t blk_idx_gate = w_gate_blk_base + kb;",
            "        float wg_a = 0.0f, wg_b = 0.0f;",
            f"        {codec_fn_name}({gate_call_str});",
            f"        acc_gate = {_fma_expr('xa', 'wg_a', 'acc_gate', fp_contract)};",
            f"        acc_gate = {_fma_expr('xb', 'wg_b', 'acc_gate', fp_contract)};",
            *(
                [
                    "        const int64_t blk_idx_up = w_up_blk_base + kb;",
                    "        float wu_a = 0.0f, wu_b = 0.0f;",
                    f"        {codec_fn_name}({up_call_str});",
                    f"        acc_up = {_fma_expr('xa', 'wu_a', 'acc_up', fp_contract)};",
                    f"        acc_up = {_fma_expr('xb', 'wu_b', 'acc_up', fp_contract)};",
                ]
                if is_gated
                else []
            ),
            "    }",
        ]
    else:
        params = [
            (f"const {x_ty}* __restrict__ X", "X", "ptr"),
            (f"const {w_ty}* __restrict__ W", "W", "ptr"),
            ("const int32_t* __restrict__ expert_offsets", "expert_offsets", "ptr"),
            ("const int32_t* __restrict__ token_indices", "token_indices", "ptr"),
            (f"{o_ty}* __restrict__ O", "O", "ptr"),
            ("int32_t num_experts", "num_experts", "i32"),
            ("int32_t K", "K", "i32"),
            ("int32_t N_out", "N_out", "i32"),
        ]
        w_rows_expr = "(static_cast<int64_t>(N_out) * 2LL)" if is_gated else "static_cast<int64_t>(N_out)"
        dot_lines = [
            f"    const int64_t w_exp_rows = static_cast<int64_t>(e) * {w_rows_expr};",
            f"    const {w_ty}* w_gate = W + (w_exp_rows + col) * K;",
            *(
                [f"    const {w_ty}* w_up = W + (w_exp_rows + col + N_out) * K;"]
                if is_gated
                else []
            ),
            "    float acc_gate = 0.0f;",
            *(["    float acc_up = 0.0f;"] if is_gated else []),
            "    for (int32_t k = static_cast<int32_t>(lane); k < K; k += 32) {",
            f"        const float xv = {_load_expr('x_row[k]', x_bf16)};",
            f"        acc_gate = {_fma_expr('xv', _load_expr('w_gate[k]', w_bf16), 'acc_gate', fp_contract)};",
            *(
                [f"        acc_up = {_fma_expr('xv', _load_expr('w_up[k]', w_bf16), 'acc_up', fp_contract)};"]
                if is_gated
                else []
            ),
            "    }",
        ]

    params.extend(ep_params)
    params.extend(tx_params)
    sig_params = ",\n    ".join(p[0] for p in params)

    # Activation combine on lane 0 (ZERO dead branches!)
    if activation == "swiglu":
        act_lines = [
            "        const float gate_act = acc_gate / (1.0f + expf(-acc_gate));",
            "        float val = gate_act * acc_up;",
        ]
    elif activation == "geglu":
        act_lines = [
            "        const float gate_act = 0.5f * acc_gate * (1.0f + tanhf(0.7978845608f * (acc_gate + 0.044715f * acc_gate * acc_gate * acc_gate)));",
            "        float val = gate_act * acc_up;",
        ]
    elif activation == "silu":
        act_lines = ["        float val = acc_gate / (1.0f + expf(-acc_gate));"]
    elif activation == "gelu":
        act_lines = [
            "        float val = 0.5f * acc_gate * (1.0f + tanhf(0.7978845608f * (acc_gate + 0.044715f * acc_gate * acc_gate * acc_gate)));"
        ]
    elif activation == "relu":
        act_lines = ["        float val = fmaxf(acc_gate, 0.0f);"]
    else:
        act_lines = ["        float val = acc_gate;"]

    if is_bwd:
        x_row_expr = "X + static_cast<int64_t>(slot) * K"
        out_idx_expr = "static_cast<int64_t>(tok_id) * N_out + col"
        store_stmt = (
            "        atomicAdd_bf16(&O[out_idx], val);"
            if o_bf16
            else "        atomicAdd(&O[out_idx], val);"
        )
    else:
        x_row_expr = "X + static_cast<int64_t>(tok_id) * K"
        out_idx_expr = "static_cast<int64_t>(slot) * N_out + col"
        store_stmt = f"        O[out_idx] = {_store_expr('val', o_bf16)};"

    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    const int32_t col = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t local_t = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);",
        "    const int32_t e = static_cast<int32_t>(blockIdx.z);",
        "    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);",
        "    if (e >= num_experts || col >= N_out) return;",
        "    const int32_t start = expert_offsets[e];",
        "    const int32_t end = expert_offsets[e + 1];",
        "    const int32_t slot = start + local_t;",
        "    if (slot >= end) return;",
        "    const int32_t tok_id = (token_indices != nullptr) ? token_indices[slot] : slot;",
        f"    const {x_ty}* x_row = {x_row_expr};",
        *dot_lines,
        "    acc_gate = warp_reduce_sum(acc_gate);",
        *(["    acc_up = warp_reduce_sum(acc_up);"] if is_gated else []),
        "    if (lane == 0U) {",
        f"        const int64_t out_idx = {out_idx_expr};",
        "        (void)out_idx;",
        *act_lines,
        *ep_stmts,
        store_stmt,
        "    }",
        *tx_tail,
        "}",
    ]
    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(32, 4, 1),
        smem_bytes=0,
        features=tuple(feats + ep_feats + tx_feats),
        transfer_emit_mode=transfer_mode,
    )


def _emit_indirect_paged_kv_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    kv_micro: CodecMicroProgram | None = None,
) -> Sm120JitKernelSource:
    """Lower ``IndirectTileDomain(mode='paged_kv')`` into Paged FlashAttention (SIMT).

    Indexes ``block_tables[batch_seqs, max_pages]`` + ``seq_lens[batch_seqs]`` with
    exact online softmax, causal/window/softcap guards, GQA/MHA head mapping, and
    optional ``kv_codec`` (e.g. INT8 / NVFP4 / MXFP8 / Had8) via ``CodecMicroIR``.

    Physical KV cache layout: ``[num_blocks, num_kv_heads, page_size, head_dim]``.
    """
    ind = prog.indirect_domain
    assert ind is not None and ind.mode == "paged_kv"
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)

    dk = int(meta.get("D_k", prog.inputs[0].shape[-1] if prog.inputs else 64))
    dv = int(meta.get("D_v", prog.n))
    page_size = max(1, int(ind.page_size))
    num_q_heads = max(1, int(meta.get("num_q_heads", 1)))
    num_kv_heads = max(1, int(meta.get("num_kv_heads", num_q_heads)))
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    gqa_ratio = num_q_heads // num_kv_heads

    if kv_micro is not None and (dk <= 0 or (dk % 64) != 0 or dv <= 0 or (dv % 64) != 0):
        raise ValueError(
            f"Codec-fused paged_kv requires D_k and D_v multiples of 64, got D_k={dk}, D_v={dv}"
        )

    q_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if len(prog.inputs) > 0 else TensorAtom.FP32)
    k_bf16 = _atom_is_bf16(prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.FP32)
    v_bf16 = _atom_is_bf16(prog.inputs[2].primary_atom if len(prog.inputs) > 2 else TensorAtom.FP32)
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = q_bf16 or o_bf16 or ((k_bf16 or v_bf16) and kv_micro is None)

    score_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    sm_params = dict(score_node.params) if score_node is not None else {}
    scale = float(sm_params.get("scale", 1.0 / math.sqrt(max(1, dk))))
    softcap = float(sm_params.get("softcap", meta.get("softcap", 0.0)))
    has_causal, _, window_size = (
        _extract_guard_bounds(score_node.guard)
        if score_node is not None
        else (bool(meta.get("causal", True)), 1, int(meta.get("window_size", 0)))
    )
    if "causal" in sm_params:
        has_causal = bool(sm_params["causal"])
    if "window_size" in sm_params:
        window_size = int(sm_params["window_size"])
    save_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", False)))
    fp_contract = score_node.fp_contract if score_node is not None else FpContract.FMA_FUSED

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    q_ty = _c_elem_type(q_bf16)
    k_ty = _c_elem_type(k_bf16)
    v_ty = _c_elem_type(v_bf16)
    o_ty = _c_elem_type(o_bf16)

    feats: list[str] = [
        "indirect:paged_kv",
        f"page_size={page_size}",
        f"gqa={num_q_heads}:{num_kv_heads}",
        f"dk={dk}",
        f"dv={dv}",
    ]
    bound_stmts: list[str] = [
        "    int32_t k_start = 0;",
        "    int32_t k_end = kv_len;",
    ]
    if has_causal:
        bound_stmts.extend(
            [
                "    const int32_t dyn_diag = (kv_len >= Q_len) ? (kv_len - Q_len + 1) : 1;",
                "    const int32_t c_end = q_idx + dyn_diag;",
                "    if (c_end < k_end) k_end = c_end;",
            ]
        )
        feats.append("causal")
    if window_size > 0:
        bound_stmts.extend(
            [
                f"    const int32_t w_lo = q_idx - {window_size - 1};",
                "    if (w_lo > k_start) k_start = w_lo;",
            ]
        )
        if not has_causal:
            bound_stmts.extend(
                [
                    f"    const int32_t w_hi = q_idx + {window_size};",
                    "    if (w_hi < k_end) k_end = w_hi;",
                ]
            )
        feats.append(f"window({window_size})")

    score_mod_lines: list[str] = []
    if scale != 1.0:
        score_mod_lines.append(f"        s *= {_fmt_f32(scale)};")
        feats.append(f"scale({scale:g})")
    if softcap > 0.0:
        score_mod_lines.append(
            f"        s = {_fmt_f32(softcap)} * tanhf(s * {_fmt_f32(1.0 / softcap)});"
        )
        feats.append(f"softcap({softcap:g})")

    lse_store_lines: list[str] = []
    if save_lse:
        feats.append("save_lse")
        lse_store_lines = [
            "    if (lane == 0U && LSE != nullptr) {",
            "        LSE[static_cast<int64_t>(b_flat) * Q_len + q_idx] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -__uint_as_float(0x7F800000U);",
            "    }",
        ]

    if kv_micro is not None:
        dk_blks = dk // 64
        dv_blks = dv // 64
        ep_stmts_a, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
            "out_a",
            scalar_eps,
            col_expr="d0",
            out_idx_expr="out_idx0",
            res_is_bf16=o_bf16,
            indent="        ",
        )
        ep_stmts_b, _, _ = _emit_scalar_epilogue_stmts(
            "out_b",
            scalar_eps,
            col_expr="d1",
            out_idx_expr="out_idx1",
            res_is_bf16=o_bf16,
            indent="        ",
        )
        k_params, k_call_args = _cuda_codec_params_and_call_args(
            kv_micro, "K_", "k_blk_idx", "static_cast<int64_t>(kb)"
        )
        v_params, v_call_args = _cuda_codec_params_and_call_args(
            kv_micro, "V_", "v_blk_idx", "static_cast<int64_t>(vb)"
        )
        params: list[tuple[str, str, str]] = [
            (f"const {q_ty}* __restrict__ Q", "Q", "ptr"),
            *k_params,
            *v_params,
            ("const int32_t* __restrict__ block_tables", "block_tables", "ptr"),
            ("const int32_t* __restrict__ seq_lens", "seq_lens", "ptr"),
            (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ]
        if save_lse:
            params.append(("float* __restrict__ LSE", "LSE", "ptr"))
        params.extend(
            [
                ("int32_t batch_seqs", "batch_seqs", "i32"),
                ("int32_t Q_len", "Q_len", "i32"),
                ("int32_t max_pages", "max_pages", "i32"),
            ]
        )
        params.extend(ep_params)
        params.extend(tx_params)

        codec_fn_name = f"{kernel_name}_decode_kv"
        helpers: list[str] = [_NVRTC_TYPE_PRELUDE, _NVRTC_FP16_HELPERS, _WARP_SUM_HELPER]
        if need_bf16:
            helpers.append(_BF16_HELPERS)
        if transfer_mode != "none":
            helpers.append(_TRANSFER_SYS_HELPERS)
        helpers.append(emit_codec_cuda(kv_micro, codec_fn_name))

        feats.extend(["paged_kv_codec_micro_ir", f"kv_codec_bpe:{kv_micro.effective_bpe:.3f}"])
        sig_params = ",\n    ".join(p[0] for p in params)
        k_call_str = ", ".join([*k_call_args, "lane", "ka", "kb_val"])
        v_call_str = ", ".join([*v_call_args, "lane", "va", "vb_val"])
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            f"    constexpr int32_t DK = {dk};",
            f"    constexpr int32_t DV = {dv};",
            f"    constexpr int32_t DK_BLKS = {dk_blks};",
            f"    constexpr int32_t DV_BLKS = {dv_blks};",
            f"    constexpr int32_t PAGE_SIZE = {page_size};",
            f"    constexpr int32_t NUM_Q_HEADS = {num_q_heads};",
            f"    constexpr int32_t NUM_KV_HEADS = {num_kv_heads};",
            f"    constexpr int32_t GQA_RATIO = {gqa_ratio};",
            "    const int32_t q_idx = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t b_flat = static_cast<int32_t>(blockIdx.y);",
            "    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);",
            "    const int32_t b_seq = b_flat / NUM_Q_HEADS;",
            "    const int32_t h_q = b_flat - b_seq * NUM_Q_HEADS;",
            "    const int32_t h_kv = h_q / GQA_RATIO;",
            "    if (b_seq >= batch_seqs || q_idx >= Q_len) return;",
            "    const int32_t kv_len = seq_lens[b_seq];",
            "    const int32_t* bt = block_tables + static_cast<int64_t>(b_seq) * max_pages;",
            f"    const {q_ty}* q_ptr = Q + (static_cast<int64_t>(b_flat) * Q_len + q_idx) * DK;",
            "    float q_a[DK_BLKS];",
            "    float q_b[DK_BLKS];",
            "    #pragma unroll",
            "    for (int32_t kb = 0; kb < DK_BLKS; ++kb) {",
            "        const int32_t d0 = (kb << 6) + static_cast<int32_t>(lane << 1);",
            f"        q_a[kb] = {_load_expr('q_ptr[d0]', q_bf16)};",
            f"        q_b[kb] = {_load_expr('q_ptr[d0 + 1]', q_bf16)};",
            "    }",
            "    float acc_o_a[DV_BLKS];",
            "    float acc_o_b[DV_BLKS];",
            "    #pragma unroll",
            "    for (int32_t vb = 0; vb < DV_BLKS; ++vb) { acc_o_a[vb] = 0.0f; acc_o_b[vb] = 0.0f; }",
            "    float m_i = -__uint_as_float(0x7F800000U);",
            "    float l_i = 0.0f;",
            *bound_stmts,
            "    for (int32_t k_idx = k_start; k_idx < k_end; ++k_idx) {",
            "        const int32_t page_idx = k_idx / PAGE_SIZE;",
            "        const int32_t page_off = k_idx - page_idx * PAGE_SIZE;",
            "        const int32_t phys_blk = bt[page_idx];",
            "        const int64_t phys_row = (static_cast<int64_t>(phys_blk) * NUM_KV_HEADS + h_kv) * PAGE_SIZE + page_off;",
            "        const int64_t k_row_blk = phys_row * DK_BLKS;",
            "        float dot = 0.0f;",
            "        #pragma unroll",
            "        for (int32_t kb = 0; kb < DK_BLKS; ++kb) {",
            "            const int64_t k_blk_idx = k_row_blk + kb;",
            "            float ka = 0.0f, kb_val = 0.0f;",
            f"            {codec_fn_name}({k_call_str});",
            f"            dot = {_fma_expr('q_a[kb]', 'ka', 'dot', fp_contract)};",
            f"            dot = {_fma_expr('q_b[kb]', 'kb_val', 'dot', fp_contract)};",
            "        }",
            "        float s = warp_reduce_sum(dot);",
            *score_mod_lines,
            "        const float m_new = fmaxf(m_i, s);",
            "        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;",
            "        const float p = expf(s - m_new);",
            "        l_i = l_i * alpha + p;",
            "        m_i = m_new;",
            "        const int64_t v_row_blk = phys_row * DV_BLKS;",
            "        #pragma unroll",
            "        for (int32_t vb = 0; vb < DV_BLKS; ++vb) {",
            "            const int64_t v_blk_idx = v_row_blk + vb;",
            "            float va = 0.0f, vb_val = 0.0f;",
            f"            {codec_fn_name}({v_call_str});",
            "            acc_o_a[vb] = fmaf(p, va, acc_o_a[vb] * alpha);",
            "            acc_o_b[vb] = fmaf(p, vb_val, acc_o_b[vb] * alpha);",
            "        }",
            "    }",
            "    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;",
            "    const int64_t o_row_off = (static_cast<int64_t>(b_flat) * Q_len + q_idx) * DV;",
            "    #pragma unroll",
            "    for (int32_t vb = 0; vb < DV_BLKS; ++vb) {",
            "        const int32_t d0 = (vb << 6) + static_cast<int32_t>(lane << 1);",
            "        const int32_t d1 = d0 + 1;",
            "        float out_a = acc_o_a[vb] * inv_l;",
            "        float out_b = acc_o_b[vb] * inv_l;",
            "        const int64_t out_idx0 = o_row_off + d0;",
            "        const int64_t out_idx1 = o_row_off + d1;",
            "        (void)out_idx0; (void)out_idx1;",
            *ep_stmts_a,
            *ep_stmts_b,
            f"        O[out_idx0] = {_store_expr('out_a', o_bf16)};",
            f"        O[out_idx1] = {_store_expr('out_b', o_bf16)};",
            "    }",
            *lse_store_lines,
            *tx_tail,
            "}",
        ]
    else:
        dk_per_lane = max(1, (dk + 31) // 32)
        dv_per_lane = max(1, (dv + 31) // 32)
        ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
            "out_val",
            scalar_eps,
            col_expr="d",
            out_idx_expr="out_idx",
            res_is_bf16=o_bf16,
            indent="            ",
        )
        params = [
            (f"const {q_ty}* __restrict__ Q", "Q", "ptr"),
            (f"const {k_ty}* __restrict__ K_cache", "K_cache", "ptr"),
            (f"const {v_ty}* __restrict__ V_cache", "V_cache", "ptr"),
            ("const int32_t* __restrict__ block_tables", "block_tables", "ptr"),
            ("const int32_t* __restrict__ seq_lens", "seq_lens", "ptr"),
            (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ]
        if save_lse:
            params.append(("float* __restrict__ LSE", "LSE", "ptr"))
        params.extend(
            [
                ("int32_t batch_seqs", "batch_seqs", "i32"),
                ("int32_t Q_len", "Q_len", "i32"),
                ("int32_t max_pages", "max_pages", "i32"),
            ]
        )
        params.extend(ep_params)
        params.extend(tx_params)

        helpers = [_NVRTC_TYPE_PRELUDE, _WARP_SUM_HELPER]
        if need_bf16:
            helpers.append(_BF16_HELPERS)
        if transfer_mode != "none":
            helpers.append(_TRANSFER_SYS_HELPERS)

        sig_params = ",\n    ".join(p[0] for p in params)
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            f"    constexpr int32_t DK = {dk};",
            f"    constexpr int32_t DV = {dv};",
            f"    constexpr int32_t DK_PER_LANE = {dk_per_lane};",
            f"    constexpr int32_t DV_PER_LANE = {dv_per_lane};",
            f"    constexpr int32_t PAGE_SIZE = {page_size};",
            f"    constexpr int32_t NUM_Q_HEADS = {num_q_heads};",
            f"    constexpr int32_t NUM_KV_HEADS = {num_kv_heads};",
            f"    constexpr int32_t GQA_RATIO = {gqa_ratio};",
            "    const int32_t q_idx = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t b_flat = static_cast<int32_t>(blockIdx.y);",
            "    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);",
            "    const int32_t b_seq = b_flat / NUM_Q_HEADS;",
            "    const int32_t h_q = b_flat - b_seq * NUM_Q_HEADS;",
            "    const int32_t h_kv = h_q / GQA_RATIO;",
            "    if (b_seq >= batch_seqs || q_idx >= Q_len) return;",
            "    const int32_t kv_len = seq_lens[b_seq];",
            "    const int32_t* bt = block_tables + static_cast<int64_t>(b_seq) * max_pages;",
            f"    const {q_ty}* q_ptr = Q + (static_cast<int64_t>(b_flat) * Q_len + q_idx) * DK;",
            "    float q_reg[DK_PER_LANE];",
            "    #pragma unroll",
            "    for (int32_t i = 0; i < DK_PER_LANE; ++i) {",
            "        const int32_t d = static_cast<int32_t>(lane) + i * 32;",
            f"        q_reg[i] = (d < DK) ? {_load_expr('q_ptr[d]', q_bf16)} : 0.0f;",
            "    }",
            "    float acc_o[DV_PER_LANE];",
            "    #pragma unroll",
            "    for (int32_t i = 0; i < DV_PER_LANE; ++i) acc_o[i] = 0.0f;",
            "    float m_i = -__uint_as_float(0x7F800000U);",
            "    float l_i = 0.0f;",
            *bound_stmts,
            "    for (int32_t k_idx = k_start; k_idx < k_end; ++k_idx) {",
            "        const int32_t page_idx = k_idx / PAGE_SIZE;",
            "        const int32_t page_off = k_idx - page_idx * PAGE_SIZE;",
            "        const int32_t phys_blk = bt[page_idx];",
            "        const int64_t phys_row = (static_cast<int64_t>(phys_blk) * NUM_KV_HEADS + h_kv) * PAGE_SIZE + page_off;",
            f"        const {k_ty}* k_ptr = K_cache + phys_row * DK;",
            "        float dot = 0.0f;",
            "        #pragma unroll",
            "        for (int32_t i = 0; i < DK_PER_LANE; ++i) {",
            "            const int32_t d = static_cast<int32_t>(lane) + i * 32;",
            "            if (d < DK) {",
            f"                dot = {_fma_expr('q_reg[i]', _load_expr('k_ptr[d]', k_bf16), 'dot', fp_contract)};",
            "            }",
            "        }",
            "        float s = warp_reduce_sum(dot);",
            *score_mod_lines,
            "        const float m_new = fmaxf(m_i, s);",
            "        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;",
            "        const float p = expf(s - m_new);",
            "        l_i = l_i * alpha + p;",
            "        m_i = m_new;",
            f"        const {v_ty}* v_ptr = V_cache + phys_row * DV;",
            "        #pragma unroll",
            "        for (int32_t i = 0; i < DV_PER_LANE; ++i) {",
            "            const int32_t d = static_cast<int32_t>(lane) + i * 32;",
            "            if (d < DV) {",
            f"                acc_o[i] = fmaf(p, {_load_expr('v_ptr[d]', v_bf16)}, acc_o[i] * alpha);",
            "            }",
            "        }",
            "    }",
            "    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;",
            "    const int64_t o_row_off = (static_cast<int64_t>(b_flat) * Q_len + q_idx) * DV;",
            "    #pragma unroll",
            "    for (int32_t i = 0; i < DV_PER_LANE; ++i) {",
            "        const int32_t d = static_cast<int32_t>(lane) + i * 32;",
            "        if (d < DV) {",
            "            float out_val = acc_o[i] * inv_l;",
            "            const int64_t out_idx = o_row_off + d;",
            "            (void)out_idx;",
            *ep_stmts,
            f"            O[out_idx] = {_store_expr('out_val', o_bf16)};",
            "        }",
            "    }",
            *lse_store_lines,
            *tx_tail,
            "}",
        ]

    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind="online_softmax",
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(32, 1, 1),
        smem_bytes=0,
        features=tuple(feats + ep_feats + tx_feats),
        transfer_emit_mode=transfer_mode,
    )


def _emit_indirect_ragged_ep_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
) -> Sm120JitKernelSource:
    """Lower ``IndirectTileDomain(mode='ragged_ep')`` into dispatch (gather) or combine (weighted scatter-add)."""
    ind = prog.indirect_domain
    assert ind is not None and ind.mode == "ragged_ep"
    direction = str(ind.direction).strip().lower()
    if direction not in ("dispatch", "combine"):
        raise ValueError(f"Unsupported ragged_ep direction: {direction!r}")
    is_dispatch = direction == "dispatch"

    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else in_atom
    in_bf16 = _atom_is_bf16(in_atom)
    o_bf16 = _atom_is_bf16(o_atom)
    need_bf16 = in_bf16 or o_bf16

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "val",
        scalar_eps,
        col_expr="h",
        out_idx_expr="out_idx",
        res_is_bf16=o_bf16,
        indent="    ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    in_ty = _c_elem_type(in_bf16)
    o_ty = _c_elem_type(o_bf16)

    helpers: list[str] = [_NVRTC_TYPE_PRELUDE]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if (not is_dispatch) and o_bf16:
        helpers.append(_BF16_ATOMIC_ADD_HELPER)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    if is_dispatch:
        params: list[tuple[str, str, str]] = [
            (f"const {in_ty}* __restrict__ X_in", "X_in", "ptr"),
            ("const int32_t* __restrict__ gather_indices", "gather_indices", "ptr"),
            ("const int32_t* __restrict__ rank_offsets", "rank_offsets", "ptr"),
            (f"{o_ty}* __restrict__ X_out", "X_out", "ptr"),
            ("int32_t num_ranks", "num_ranks", "i32"),
            ("int32_t total_routed", "total_routed", "i32"),
            ("int32_t H", "H", "i32"),
        ]
        params.extend(ep_params)
        params.extend(tx_params)
        sig_params = ",\n    ".join(p[0] for p in params)
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            "    const int32_t h = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
            "    const int32_t slot = static_cast<int32_t>(blockIdx.y);",
            "    const int32_t eff_total = (rank_offsets != nullptr && num_ranks > 0) ? rank_offsets[num_ranks] : total_routed;",
            "    if (slot >= eff_total || h >= H) return;",
            "    const int32_t tok_id = gather_indices[slot];",
            "    const int64_t in_idx = static_cast<int64_t>(tok_id) * H + h;",
            "    const int64_t out_idx = static_cast<int64_t>(slot) * H + h;",
            "    (void)out_idx;",
            f"    float val = {_load_expr('X_in[in_idx]', in_bf16)};",
            *ep_stmts,
            f"    X_out[out_idx] = {_store_expr('val', o_bf16)};",
            *tx_tail,
            "}",
        ]
        feats = ["indirect:ragged_ep", "ep:dispatch_gather"]
    else:
        params = [
            (f"const {in_ty}* __restrict__ X_in", "X_in", "ptr"),
            ("const int32_t* __restrict__ scatter_indices", "scatter_indices", "ptr"),
            ("const float* __restrict__ weights", "weights", "ptr"),
            ("const int32_t* __restrict__ rank_offsets", "rank_offsets", "ptr"),
            (f"{o_ty}* __restrict__ X_out", "X_out", "ptr"),
            ("int32_t num_ranks", "num_ranks", "i32"),
            ("int32_t total_routed", "total_routed", "i32"),
            ("int32_t H", "H", "i32"),
        ]
        params.extend(ep_params)
        params.extend(tx_params)
        sig_params = ",\n    ".join(p[0] for p in params)
        scatter_stmt = (
            "    atomicAdd_bf16(&X_out[out_idx], val);"
            if o_bf16
            else "    atomicAdd(&X_out[out_idx], val);"
        )
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            "    const int32_t h = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
            "    const int32_t slot = static_cast<int32_t>(blockIdx.y);",
            "    const int32_t eff_total = (rank_offsets != nullptr && num_ranks > 0) ? rank_offsets[num_ranks] : total_routed;",
            "    if (slot >= eff_total || h >= H) return;",
            "    const int32_t tok_id = scatter_indices[slot];",
            "    const float w = (weights != nullptr) ? weights[slot] : 1.0f;",
            "    const int64_t in_idx = static_cast<int64_t>(slot) * H + h;",
            "    const int64_t out_idx = static_cast<int64_t>(tok_id) * H + h;",
            f"    float val = {_load_expr('X_in[in_idx]', in_bf16)} * w;",
            *ep_stmts,
            scatter_stmt,
            *tx_tail,
            "}",
        ]
        feats = ["indirect:ragged_ep", "ep:combine_weighted_scatter_add"]

    cuda_source = "\n".join(helpers + body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=sha,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=0,
        features=tuple(feats + ep_feats + tx_feats),
        transfer_emit_mode=transfer_mode,
    )


def lower_tile_monoid_to_sm120_cuda(
    prog: TileMonoidProgram,
    *,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
    transfer_node: TileTransferEdge | None = None,
    weight_codec: CodecExpr | None = None,
    kv_codec: CodecExpr | None = None,
    skip_fwht: bool = False,
) -> Sm120JitKernelSource:
    """Lower a ``TileMonoidProgram`` AST into a single minimal specialized SM120 CUDA kernel.

    Emits ZERO AOT template Cartesian products and ZERO dead runtime branches: only
    the exact contraction, monoid combine, coordinate guards, ``IndirectTileDomain``
    ragged indexing (``grouped_moe``, ``paged_kv``, ``ragged_ep``), transfer fences,
    spliced ``CodecMicroIR`` decode pipelines, and composed epilogue ops present
    in ``prog`` + ``epilogue_ops`` appear in the output.
    """
    type_check_program(
        prog,
        skip_fwht=skip_fwht,
        weight_codec=weight_codec,
        kv_codec=kv_codec,
    )
    eff_eps = _collect_effective_epilogues(prog, epilogue_ops)
    mon_kind = str(prog.fold.monoid.combine_kind).lower()
    mon_enum = parse_monoid_kind(mon_kind)
    tx_mode = _resolve_transfer_mode(prog, transfer_node)

    weight_micro = (
        lower_codec_expr(weight_codec, direction="decode", skip_fwht=skip_fwht)
        if weight_codec is not None
        else None
    )
    kv_micro = (
        lower_codec_expr(kv_codec, direction="decode", skip_fwht=skip_fwht)
        if kv_codec is not None
        else None
    )

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    _meta = parse_tile_monoid_metadata(prog.metadata)
    _step_nd = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    _st_pd = dict(_step_nd.params) if _step_nd is not None else {}
    _dir_raw = str(_st_pd.get("direction", _meta.get("scan_direction", _meta.get("direction", "forward"))))
    _dir_enum = parse_scan_direction(_dir_raw)
    dir_sig = "_rev" if _dir_enum == ScanDirection.REVERSE else ""
    ind = prog.indirect_domain
    ind_sig = f"_{ind.mode}_{ind.direction}" if ind is not None else ""
    codec_sig = ""
    if weight_micro is not None:
        codec_sig += f"_wc{int(round(weight_micro.effective_bpe * 100))}"
    if kv_micro is not None:
        codec_sig += f"_kvc{int(round(kv_micro.effective_bpe * 100))}"
    kname = _sanitize_ident(
        kernel_name or f"sm120_jit_{prog.name}_{mon_kind}{ind_sig}{dir_sig}{codec_sig}_{ep_sig}"
    )

    if ind is not None:
        ind_mode = parse_indirect_mode(ind.mode)
        if ind_mode == IndirectMode.GROUPED_MOE:
            return _emit_indirect_grouped_moe_kernel(
                prog, eff_eps, kname, tx_mode, weight_micro=weight_micro
            )
        if ind_mode == IndirectMode.PAGED_KV:
            if mon_enum == MonoidKind.C1_ONLINE_SOFTMAX:
                return _emit_indirect_paged_kv_kernel(
                    prog, eff_eps, kname, tx_mode, kv_micro=kv_micro
                )
        elif ind_mode == IndirectMode.RAGGED_EP:
            return _emit_indirect_ragged_ep_kernel(prog, eff_eps, kname, tx_mode)
        else:
            assert_never(ind_mode)

    if mon_enum == MonoidKind.C1_ONLINE_SOFTMAX:
        return _emit_c1_online_softmax_kernel(
            prog, eff_eps, kname, tx_mode, kv_micro=kv_micro
        )
    if mon_enum == MonoidKind.C1_WELFORD:
        return _emit_c1_welford_kernel(prog, eff_eps, kname, tx_mode)
    if mon_enum == MonoidKind.C1_ONLINE_LSE:
        return _emit_c1_online_lse_kernel(prog, eff_eps, kname, tx_mode)
    if mon_enum == MonoidKind.C2_AFFINE_SCAN:
        return _emit_c2_affine_scan_kernel(prog, eff_eps, kname, tx_mode)
    if mon_enum == MonoidKind.C2_MATRIX_SCAN:
        return _emit_c2_matrix_scan_kernel(prog, eff_eps, kname, tx_mode)
    if mon_enum in (MonoidKind.C0_MAX, MonoidKind.C0_MIN):
        return _emit_c0_row_reduce_kernel(
            prog, "max" if mon_enum == MonoidKind.C0_MAX else "min", eff_eps, kname, tx_mode
        )
    if mon_enum == MonoidKind.C0_ADD:
        contract = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
        if contract is not None:
            return _emit_contract_c0_kernel(
                prog, contract, eff_eps, kname, tx_mode, weight_micro=weight_micro
            )
        return _emit_c0_row_reduce_kernel(prog, "sum", eff_eps, kname, tx_mode)
    if mon_enum == MonoidKind.OVERWRITE:
        raise ValueError(
            f"Unsupported TileMonoidProgram monoid combine_kind={mon_kind!r} in program {prog.name!r}"
        )
    assert_never(mon_enum)


# ---------------------------------------------------------------------------
# 2-Stage Split-Reduction Lowering (C1_ONLINE_LSE & C2_AFFINE_SCAN)
# ---------------------------------------------------------------------------


def _emit_split_c1_online_lse_kernels(
    prog: TileMonoidProgram,
    splits: int,
    ep_ops: tuple[EpilogueOp, ...],
    base_kname: str,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Emit 2-stage Split-Vocab ``C1_ONLINE_LSE`` kernels (``ALG_C1_LIFTED``)."""
    contract_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
    map_nodes = [n for n in prog.fold.body if isinstance(n, MapCoordNode)]
    meta = dict(prog.metadata)

    softcap = float(meta.get("softcap", 0.0))
    scale = 1.0
    for mn in map_nodes:
        mp = dict(mn.params)
        if "softcap" in mp and float(mp["softcap"]) > 0.0:
            softcap = float(mp["softcap"])
        if "scale" in mp:
            scale = float(mp["scale"])

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "lse",
        scalar_eps,
        col_expr="row",
        out_idx_expr="out_idx",
        res_is_bf16=False,
        indent="    ",
    )

    lse_combine_helper = """\
__device__ __forceinline__ void online_lse_pair(
    float& m_a, float& s_a, float m_b, float s_b) {
    if (s_b <= 0.0f) return;
    if (s_a <= 0.0f) {
        m_a = m_b; s_a = s_b;
        return;
    }
    const float m = fmaxf(m_a, m_b);
    s_a = s_a * expf(m_a - m) + s_b * expf(m_b - m);
    m_a = m;
}
"""
    warp_lse_lines = [
        line
        for mask in _SM120_FULL_WARP_XOR_MASKS_DESC
        for line in (
            "    {",
            f"        const float om = __shfl_xor_sync(0xFFFFFFFFU, m_loc, {int(mask)});",
            f"        const float os = __shfl_xor_sync(0xFFFFFFFFU, s_loc, {int(mask)});",
            "        online_lse_pair(m_loc, s_loc, om, os);",
            "    }",
        )
    ]

    mod_stmts: list[str] = []
    feats_common: list[str] = ["c1_online_lse", f"splits={splits}"]
    if scale != 1.0:
        mod_stmts.append(f"        val *= {_fmt_f32(scale)};")
        feats_common.append(f"scale({scale:g})")
    if softcap > 0.0:
        mod_stmts.append(
            f"        val = {_fmt_f32(softcap)} * tanhf(val * {_fmt_f32(1.0 / softcap)});"
        )
        feats_common.append(f"softcap({softcap:g})")

    s1_name = _sanitize_ident(f"{base_kname}_s1_partial")
    s2_name = _sanitize_ident(f"{base_kname}_s2_combine")

    if contract_node is not None:
        h_bf16 = _atom_is_bf16(contract_node.lhs.primary_atom)
        w_bf16 = _atom_is_bf16(contract_node.rhs.primary_atom)
        need_bf16 = h_bf16 or w_bf16
        h_ty = _c_elem_type(h_bf16)
        w_ty = _c_elem_type(w_bf16)
        feats_common.append("fused_contract_lse")

        s1_params: list[tuple[str, str, str]] = [
            (f"const {h_ty}* __restrict__ H", "H", "ptr"),
            (f"const {w_ty}* __restrict__ W", "W", "ptr"),
            ("float* __restrict__ partial_m", "partial_m", "ptr"),
            ("float* __restrict__ partial_s", "partial_s", "ptr"),
            ("int32_t M", "M", "i32"),
            ("int32_t V", "V", "i32"),
            ("int32_t D", "D", "i32"),
        ]
        s1_helpers = [_NVRTC_TYPE_PRELUDE, lse_combine_helper]
        if need_bf16:
            s1_helpers.append(_BF16_HELPERS)
        s1_sig = ",\n    ".join(p[0] for p in s1_params)
        s1_body = [
            f'extern "C" __global__ void {s1_name}(',
            f"    {s1_sig}) {{",
            f"    constexpr int32_t SPLITS = {splits};",
            "    __shared__ float sm_m[4];",
            "    __shared__ float sm_s[4];",
            "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
            "    if (row >= M || sp >= SPLITS) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
            "    const int32_t warp = tid >> 5;",
            "    const int32_t lane = tid & 31;",
            "    const int32_t chunk = (V + SPLITS - 1) / SPLITS;",
            "    const int32_t v_start = sp * chunk;",
            "    const int32_t v_end = (v_start + chunk < V) ? (v_start + chunk) : V;",
            f"    const {h_ty}* h_row = H + static_cast<int64_t>(row) * D;",
            "    float m_loc = -__uint_as_float(0x7F800000U);",
            "    float s_loc = 0.0f;",
            "    for (int32_t v = v_start + tid; v < v_end; v += static_cast<int32_t>(blockDim.x)) {",
            f"        const {w_ty}* w_row = W + static_cast<int64_t>(v) * D;",
            "        float val = 0.0f;",
            "        for (int32_t d = 0; d < D; ++d) {",
            f"            val = {_fma_expr(_load_expr('h_row[d]', h_bf16), _load_expr('w_row[d]', w_bf16), 'val', contract_node.fp_contract)};",
            "        }",
            *mod_stmts,
            "        online_lse_pair(m_loc, s_loc, val, 1.0f);",
            "    }",
            *warp_lse_lines,
            "    if (lane == 0) { sm_m[warp] = m_loc; sm_s[warp] = s_loc; }",
            "    __syncthreads();",
            "    if (tid == 0) {",
            "        float tm = sm_m[0], ts = sm_s[0];",
            "        #pragma unroll",
            "        for (int w = 1; w < 4; ++w) online_lse_pair(tm, ts, sm_m[w], sm_s[w]);",
            "        const int64_t part_idx = static_cast<int64_t>(row) * SPLITS + sp;",
            "        partial_m[part_idx] = tm;",
            "        partial_s[part_idx] = ts;",
            "    }",
            "}",
        ]

        s2_params: list[tuple[str, str, str]] = [
            ("const float* __restrict__ partial_m", "partial_m", "ptr"),
            ("const float* __restrict__ partial_s", "partial_s", "ptr"),
            ("float* __restrict__ out_lse", "out_lse", "ptr"),
            ("int32_t M", "M", "i32"),
            *ep_params,
        ]
        s2_sig = ",\n    ".join(p[0] for p in s2_params)
        s2_body = [
            f'extern "C" __global__ void {s2_name}(',
            f"    {s2_sig}) {{",
            f"    constexpr int32_t SPLITS = {splits};",
            "    const int32_t row = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
            "    if (row >= M) return;",
            "    const int64_t base = static_cast<int64_t>(row) * SPLITS;",
            "    float tm = -__uint_as_float(0x7F800000U);",
            "    float ts = 0.0f;",
            "    #pragma unroll",
            "    for (int32_t sp = 0; sp < SPLITS; ++sp) {",
            "        online_lse_pair(tm, ts, partial_m[base + sp], partial_s[base + sp]);",
            "    }",
            "    float lse = (ts > 0.0f) ? (tm + logf(ts)) : -__uint_as_float(0x7F800000U);",
            "    const int64_t out_idx = static_cast<int64_t>(row);",
            "    (void)out_idx;",
            *ep_stmts,
            "    out_lse[out_idx] = lse;",
            "}",
        ]
    else:
        in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
        in_ty = _c_elem_type(in_bf16)
        s1_params = [
            (f"const {in_ty}* __restrict__ X", "X", "ptr"),
            ("float* __restrict__ partial_m", "partial_m", "ptr"),
            ("float* __restrict__ partial_s", "partial_s", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t K", "K", "i32"),
        ]
        s1_helpers = [_NVRTC_TYPE_PRELUDE, lse_combine_helper]
        if in_bf16:
            s1_helpers.append(_BF16_HELPERS)
        s1_sig = ",\n    ".join(p[0] for p in s1_params)
        s1_body = [
            f'extern "C" __global__ void {s1_name}(',
            f"    {s1_sig}) {{",
            f"    constexpr int32_t SPLITS = {splits};",
            "    __shared__ float sm_m[4];",
            "    __shared__ float sm_s[4];",
            "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
            "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
            "    if (b >= batch || row >= M || sp >= SPLITS) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
            "    const int32_t warp = tid >> 5;",
            "    const int32_t lane = tid & 31;",
            "    const int32_t chunk = (K + SPLITS - 1) / SPLITS;",
            "    const int32_t k_start = sp * chunk;",
            "    const int32_t k_end = (k_start + chunk < K) ? (k_start + chunk) : K;",
            "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K;",
            "    float m_loc = -__uint_as_float(0x7F800000U);",
            "    float s_loc = 0.0f;",
            "    for (int32_t k = k_start + tid; k < k_end; k += static_cast<int32_t>(blockDim.x)) {",
            f"        float val = {_load_expr('X[row_off + k]', in_bf16)};",
            *mod_stmts,
            "        online_lse_pair(m_loc, s_loc, val, 1.0f);",
            "    }",
            *warp_lse_lines,
            "    if (lane == 0) { sm_m[warp] = m_loc; sm_s[warp] = s_loc; }",
            "    __syncthreads();",
            "    if (tid == 0) {",
            "        float tm = sm_m[0], ts = sm_s[0];",
            "        #pragma unroll",
            "        for (int w = 1; w < 4; ++w) online_lse_pair(tm, ts, sm_m[w], sm_s[w]);",
            "        const int64_t part_idx = (static_cast<int64_t>(b) * M + row) * SPLITS + sp;",
            "        partial_m[part_idx] = tm;",
            "        partial_s[part_idx] = ts;",
            "    }",
            "}",
        ]

        s2_params = [
            ("const float* __restrict__ partial_m", "partial_m", "ptr"),
            ("const float* __restrict__ partial_s", "partial_s", "ptr"),
            ("float* __restrict__ out_lse", "out_lse", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            *ep_params,
        ]
        s2_sig = ",\n    ".join(p[0] for p in s2_params)
        s2_body = [
            f'extern "C" __global__ void {s2_name}(',
            f"    {s2_sig}) {{",
            f"    constexpr int32_t SPLITS = {splits};",
            "    const int32_t row = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
            "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
            "    if (b >= batch || row >= M) return;",
            "    const int64_t base = (static_cast<int64_t>(b) * M + row) * SPLITS;",
            "    float tm = -__uint_as_float(0x7F800000U);",
            "    float ts = 0.0f;",
            "    #pragma unroll",
            "    for (int32_t sp = 0; sp < SPLITS; ++sp) {",
            "        online_lse_pair(tm, ts, partial_m[base + sp], partial_s[base + sp]);",
            "    }",
            "    float lse = (ts > 0.0f) ? (tm + logf(ts)) : -__uint_as_float(0x7F800000U);",
            "    const int64_t out_idx = static_cast<int64_t>(b) * M + row;",
            "    (void)out_idx;",
            *ep_stmts,
            "    out_lse[out_idx] = lse;",
            "}",
        ]

    s1_src_str = "\n".join(s1_helpers + s1_body) + "\n"
    s2_src_str = "\n".join([_NVRTC_TYPE_PRELUDE, lse_combine_helper] + s2_body) + "\n"

    stage1 = Sm120JitKernelSource(
        kernel_name=s1_name,
        cuda_source=s1_src_str,
        source_sha256=hashlib.sha256(s1_src_str.encode("utf-8")).hexdigest(),
        program_kind=f"{prog.kind}_split_s1",
        monoid_kind="online_lse",
        epilogue_ops=(),
        param_names=tuple(p[1] for p in s1_params),
        param_ctypes=tuple(p[2] for p in s1_params),
        default_block=(128, 1, 1),
        smem_bytes=32,
        features=tuple(feats_common + ["stage1:split_vocab_lse", "deferred_epilogue"]),
    )
    stage2 = Sm120JitKernelSource(
        kernel_name=s2_name,
        cuda_source=s2_src_str,
        source_sha256=hashlib.sha256(s2_src_str.encode("utf-8")).hexdigest(),
        program_kind=f"{prog.kind}_split_s2",
        monoid_kind="online_lse",
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in s2_params),
        param_ctypes=tuple(p[2] for p in s2_params),
        default_block=(128, 1, 1),
        smem_bytes=0,
        features=tuple(feats_common + ["stage2:c1_lifted_lse_combine"] + ep_feats),
    )
    return stage1, stage2


def _emit_split_c2_affine_scan_kernels(
    prog: TileMonoidProgram,
    splits: int,
    ep_ops: tuple[EpilogueOp, ...],
    base_kname: str,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Emit 2-stage Split-Seq ``C2_AFFINE_SCAN`` kernels (ordered prefix combine)."""
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    step_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    st_pd = dict(step_node.params) if step_node is not None else {}

    direction = str(
        st_pd.get("direction", ep_pd.get("direction", meta.get("scan_direction", "forward")))
    ).lower()
    if direction not in ("forward", "reverse"):
        raise ValueError(f"Unsupported affine scan direction: {direction!r}")
    is_scalar_gain = bool(prog.fold.monoid.is_block_scalar_gain)
    fp_contract = step_node.fp_contract if step_node is not None else FpContract.FMA_FUSED

    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.FP32
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else b_atom
    b_bf16 = _atom_is_bf16(b_atom)
    o_bf16 = _atom_is_bf16(o_atom)

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "out_val",
        scalar_eps,
        col_expr="d",
        out_idx_expr="idx",
        res_is_bf16=o_bf16,
        indent="        ",
    )

    b_ty = _c_elem_type(b_bf16)
    o_ty = _c_elem_type(o_bf16)
    s1_name = _sanitize_ident(f"{base_kname}_s1_chunk")
    s2_name = _sanitize_ident(f"{base_kname}_s2_prefix")

    s1_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ A_decay", "A_decay", "ptr"),
        (f"const {b_ty}* __restrict__ B_input", "B_input", "ptr"),
        ("float* __restrict__ Y_local", "Y_local", "ptr"),
        ("float* __restrict__ A_prefix", "A_prefix", "ptr"),
        ("float* __restrict__ chunk_a", "chunk_a", "ptr"),
        ("float* __restrict__ chunk_b", "chunk_b", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t L", "L", "i32"),
        ("int32_t D", "D", "i32"),
    ]
    s1_sig = ",\n    ".join(p[0] for p in s1_params)
    s1_helpers = [_NVRTC_TYPE_PRELUDE]
    if b_bf16:
        s1_helpers.append(_BF16_HELPERS)

    if direction == "forward":
        a_load = (
            "A_decay[static_cast<int64_t>(b) * L + t]"
            if is_scalar_gain
            else "A_decay[(static_cast<int64_t>(b) * L + t) * D + d]"
        )
        s1_scan_lines = [
            "    float prod_a = 1.0f;",
            "    float loc_h = 0.0f;",
            "    for (int32_t t = t_start; t < t_end; ++t) {",
            "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
            f"        const float bv = {_load_expr('B_input[idx]', b_bf16)};",
            f"        const float av = (t == 0) ? 0.0f : {a_load};",
            "        prod_a *= av;",
            f"        loc_h = {_fma_expr('av', 'loc_h', 'bv', fp_contract)};",
            "        A_prefix[idx] = prod_a;",
            "        Y_local[idx] = loc_h;",
            "    }",
            "    const int64_t c_idx = (static_cast<int64_t>(b) * SPLITS + sp) * D + d;",
            "    chunk_a[c_idx] = prod_a;",
            "    chunk_b[c_idx] = loc_h;",
        ]
        s2_prefix_lines = [
            "    float carry = 0.0f;",
            "    for (int32_t k = 0; k < sp; ++k) {",
            "        const int64_t ck = (static_cast<int64_t>(b) * SPLITS + k) * D + d;",
            f"        carry = {_fma_expr('chunk_a[ck]', 'carry', 'chunk_b[ck]', fp_contract)};",
            "    }",
        ]
    else:
        a_next_load = (
            "A_decay[static_cast<int64_t>(b) * L + (t + 1)]"
            if is_scalar_gain
            else "A_decay[(static_cast<int64_t>(b) * L + (t + 1)) * D + d]"
        )
        s1_scan_lines = [
            "    float prod_a = 1.0f;",
            "    float loc_z = 0.0f;",
            "    for (int32_t t = t_end - 1; t >= t_start; --t) {",
            "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
            f"        const float gv = {_load_expr('B_input[idx]', b_bf16)};",
            f"        const float av = (t == L - 1) ? 0.0f : {a_next_load};",
            "        prod_a *= av;",
            f"        loc_z = {_fma_expr('av', 'loc_z', 'gv', fp_contract)};",
            "        A_prefix[idx] = prod_a;",
            "        Y_local[idx] = loc_z;",
            "    }",
            "    const int64_t c_idx = (static_cast<int64_t>(b) * SPLITS + sp) * D + d;",
            "    chunk_a[c_idx] = prod_a;",
            "    chunk_b[c_idx] = loc_z;",
        ]
        s2_prefix_lines = [
            "    float carry = 0.0f;",
            "    for (int32_t k = SPLITS - 1; k > sp; --k) {",
            "        const int64_t ck = (static_cast<int64_t>(b) * SPLITS + k) * D + d;",
            f"        carry = {_fma_expr('chunk_a[ck]', 'carry', 'chunk_b[ck]', fp_contract)};",
            "    }",
        ]

    s1_body = [
        f'extern "C" __global__ void {s1_name}(',
        f"    {s1_sig}) {{",
        f"    constexpr int32_t SPLITS = {splits};",
        "    const int32_t d = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch || sp >= SPLITS || d >= D || L <= 0) return;",
        "    const int32_t chunk = (L + SPLITS - 1) / SPLITS;",
        "    const int32_t t_start = sp * chunk;",
        "    const int32_t t_end = (t_start + chunk < L) ? (t_start + chunk) : L;",
        *s1_scan_lines,
        "}",
    ]

    s2_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ Y_local", "Y_local", "ptr"),
        ("const float* __restrict__ A_prefix", "A_prefix", "ptr"),
        ("const float* __restrict__ chunk_a", "chunk_a", "ptr"),
        ("const float* __restrict__ chunk_b", "chunk_b", "ptr"),
        (f"{o_ty}* __restrict__ Y_out", "Y_out", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t L", "L", "i32"),
        ("int32_t D", "D", "i32"),
        *ep_params,
    ]
    s2_sig = ",\n    ".join(p[0] for p in s2_params)
    s2_helpers = [_NVRTC_TYPE_PRELUDE]
    if o_bf16:
        s2_helpers.append(_BF16_HELPERS)
    s2_body = [
        f'extern "C" __global__ void {s2_name}(',
        f"    {s2_sig}) {{",
        f"    constexpr int32_t SPLITS = {splits};",
        "    const int32_t d = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch || sp >= SPLITS || d >= D || L <= 0) return;",
        "    const int32_t chunk = (L + SPLITS - 1) / SPLITS;",
        "    const int32_t t_start = sp * chunk;",
        "    const int32_t t_end = (t_start + chunk < L) ? (t_start + chunk) : L;",
        *s2_prefix_lines,
        "    for (int32_t t = t_start; t < t_end; ++t) {",
        "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
        f"        float out_val = {_fma_expr('A_prefix[idx]', 'carry', 'Y_local[idx]', fp_contract)};",
        *ep_stmts,
        f"        Y_out[idx] = {_store_expr('out_val', o_bf16)};",
        "    }",
        "}",
    ]

    s1_src_str = "\n".join(s1_helpers + s1_body) + "\n"
    s2_src_str = "\n".join(s2_helpers + s2_body) + "\n"
    gain_tag = "scalar" if is_scalar_gain else "diag"
    base_feats = [f"c2_affine_scan:{direction}:{gain_tag}", f"splits={splits}"]

    stage1 = Sm120JitKernelSource(
        kernel_name=s1_name,
        cuda_source=s1_src_str,
        source_sha256=hashlib.sha256(s1_src_str.encode("utf-8")).hexdigest(),
        program_kind=f"{prog.kind}_split_s1",
        monoid_kind="affine_scan",
        epilogue_ops=(),
        param_names=tuple(p[1] for p in s1_params),
        param_ctypes=tuple(p[2] for p in s1_params),
        default_block=(128, 1, 1),
        smem_bytes=0,
        features=tuple(base_feats + ["stage1:split_seq_chunk_scan", "deferred_epilogue"]),
    )
    stage2 = Sm120JitKernelSource(
        kernel_name=s2_name,
        cuda_source=s2_src_str,
        source_sha256=hashlib.sha256(s2_src_str.encode("utf-8")).hexdigest(),
        program_kind=f"{prog.kind}_split_s2",
        monoid_kind="affine_scan",
        epilogue_ops=ep_ops,
        param_names=tuple(p[1] for p in s2_params),
        param_ctypes=tuple(p[2] for p in s2_params),
        default_block=(128, 1, 1),
        smem_bytes=0,
        features=tuple(base_feats + ["stage2:c2_ordered_prefix_combine"] + ep_feats),
    )
    return stage1, stage2


def lower_split_reduction_to_sm120_cuda(
    prog: TileMonoidProgram,
    *,
    splits: int = 4,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Lower a ``TileMonoidProgram`` into a 2-stage split-reduction kernel pair ``(stage1, stage2)``.

    Supports:
      - Split-Vocab ``C1_ONLINE_LSE`` (``monoid='online_lse'``): Stage 1 reduces vocab
        chunks into lifted ``(partial_m, partial_s)``; Stage 2 performs exact
        ``ALG_C1_LIFTED`` LSE combine and applies deferred ``epilogue_ops``.
      - Split-Seq ``C2_AFFINE_SCAN`` (``monoid='affine_scan'``): Stage 1 computes
        parallel per-chunk affine scans + chunk summaries ``(chunk_a, chunk_b)``;
        Stage 2 performs exact ordered prefix combine across ``splits`` chunks
        (forward or reverse) and applies deferred ``epilogue_ops``.
    """
    eff_splits = int(splits)
    if eff_splits < 1:
        raise ValueError(f"splits must be >= 1, got splits={splits}")

    eff_eps = _collect_effective_epilogues(prog, epilogue_ops)
    mon_kind = str(prog.fold.monoid.combine_kind).lower()
    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    base_kname = _sanitize_ident(
        kernel_name or f"sm120_jit_split{eff_splits}_{prog.name}_{mon_kind}_{ep_sig}"
    )

    if mon_kind == "online_lse":
        return _emit_split_c1_online_lse_kernels(prog, eff_splits, eff_eps, base_kname)
    if mon_kind == "affine_scan":
        return _emit_split_c2_affine_scan_kernels(prog, eff_splits, eff_eps, base_kname)
    raise ValueError(
        f"lower_split_reduction_to_sm120_cuda supports 'online_lse' and 'affine_scan', "
        f"got monoid={mon_kind!r} in program {prog.name!r}"
    )


# ---------------------------------------------------------------------------
# Low-Level ctypes NVRTC + CUDA Driver API Runtime & SHA-256 JIT Cache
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


class _CudaDriverBinding:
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
        c_size = ctypes.c_size_t
        c_vp = ctypes.c_void_p
        c_u64 = ctypes.c_uint64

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
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, ctypes.c_char_p]
        lib.cuModuleGetFunction.restype = c_int
        lib.cuLaunchKernel.argtypes = [
            c_vp,
            c_uint, c_uint, c_uint,
            c_uint, c_uint, c_uint,
            c_uint,
            c_vp,
            ctypes.POINTER(c_vp),
            ctypes.POINTER(c_vp),
        ]
        lib.cuLaunchKernel.restype = c_int
        lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_u64), c_size]
        lib.cuMemAlloc_v2.restype = c_int
        lib.cuMemFree_v2.argtypes = [c_u64]
        lib.cuMemFree_v2.restype = c_int
        lib.cuMemcpyHtoD_v2.argtypes = [c_u64, c_vp, c_size]
        lib.cuMemcpyHtoD_v2.restype = c_int
        lib.cuMemcpyDtoH_v2.argtypes = [c_vp, c_u64, c_size]
        lib.cuMemcpyDtoH_v2.restype = c_int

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
            self._check(self.lib.cuDeviceGet(ctypes.byref(dev), int(device)), "cuDeviceGet")
            ctx = ctypes.c_void_p(0)
            self._check(
                self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value),
                "cuDevicePrimaryCtxRetain",
            )
            self._check(self.lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

    def load_ptx_module(self, ptx: bytes, kernel_name: str) -> tuple[int, int]:
        mod = ctypes.c_void_p(0)
        err_buf = ctypes.create_string_buffer(8192)
        # CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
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
            int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]),
            int(smem_bytes),
            ctypes.c_void_p(int(stream)),
            arr,
            None,
        )
        self._check(rc, "cuLaunchKernel")


class _NvrtcBinding:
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
            ctypes.POINTER(c_vp), c_cp, c_cp, c_int,
            ctypes.POINTER(c_cp), ctypes.POINTER(c_cp),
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
        compute_arch = arch.replace("sm_", "compute_") if arch.startswith("sm_") else arch
        prog = ctypes.c_void_p(0)
        rc = self.lib.nvrtcCreateProgram(
            ctypes.byref(prog),
            cuda_source.encode("utf-8"),
            b"sm120_jit_kernel.cu",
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


def _compile_ptx_with_nvcc(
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
        prefix="sm120_jit_", dir=str(base_dir) if base_dir else None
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


def _pack_kernel_args(
    param_ctypes: Sequence[str],
    args: Sequence[Any],
) -> list[ctypes._SimpleCData]:
    if len(args) != len(param_ctypes):
        raise ValueError(
            f"Kernel expects {len(param_ctypes)} args ({list(param_ctypes)}), got {len(args)}"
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
class Sm120CompiledKernel:
    """Loaded SM120 JIT kernel handle bound to a CUDA driver module & function."""

    source: Sm120JitKernelSource
    ptx: bytes
    arch: str
    compiler_backend: str
    cache_hit: bool
    module_handle: int
    function_handle: int
    _driver: _CudaDriverBinding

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
        packed = _pack_kernel_args(self.source.param_ctypes, args)
        self._driver.launch_kernel(
            self.function_handle,
            grid,
            blk,
            packed,
            smem_bytes=smem,
            stream=stream,
        )


class Sm120JitCache:
    """SHA-256 content-hashed in-memory and optional disk JIT cache for SM120 kernels.

    Compiles via ``libnvrtc.so`` (NVRTC -> PTX -> ``cuModuleLoadDataEx``) with automatic
    ``nvcc --ptx -arch=sm_120`` fallback.
    """

    def __init__(
        self,
        *,
        arch: str = "sm_120",
        cache_dir: str | Path | None = None,
        prefer_nvrtc: bool = True,
    ) -> None:
        self.arch = arch
        env_dir = os.environ.get("SM120_JIT_CACHE_DIR")
        self.cache_dir: Path | None = (
            Path(cache_dir) if cache_dir is not None else (Path(env_dir) if env_dir else None)
        )
        self.prefer_nvrtc = bool(prefer_nvrtc)
        self._lock = threading.Lock()
        self._mem_cache: dict[tuple[str, str, int], Sm120CompiledKernel] = {}
        self._driver: _CudaDriverBinding | None = None
        self._nvrtc: _NvrtcBinding | None = None
        self._nvrtc_probed = False

    def _get_driver(self) -> _CudaDriverBinding:
        if self._driver is None:
            self._driver = _CudaDriverBinding()
        return self._driver

    def _get_nvrtc(self) -> _NvrtcBinding | None:
        if not self._nvrtc_probed:
            self._nvrtc_probed = True
            if self.prefer_nvrtc:
                try:
                    self._nvrtc = _NvrtcBinding()
                except RuntimeError:
                    self._nvrtc = None
        return self._nvrtc

    def _disk_cache_path(self, sha256: str, arch: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{sha256}_{arch}.ptx"

    def compile_ptx(
        self,
        source: Sm120JitKernelSource,
        *,
        arch: str | None = None,
        extra_nvrtc_options: Sequence[str] = (),
    ) -> tuple[bytes, str, bool]:
        """Compile ``source`` to PTX (NVRTC primary, nvcc fallback) with disk cache."""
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
                ptx = _compile_ptx_with_nvcc(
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
        source: Sm120JitKernelSource,
        *,
        device: int = 0,
        arch: str | None = None,
        extra_nvrtc_options: Sequence[str] = (),
    ) -> Sm120CompiledKernel:
        """Return a loaded ``Sm120CompiledKernel``, compiling & caching on miss."""
        target_arch = arch or self.arch
        key = (source.source_sha256, target_arch, int(device))
        with self._lock:
            cached = self._mem_cache.get(key)
            if cached is not None:
                return Sm120CompiledKernel(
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
            mod_h, fn_h = driver.load_ptx_module(ptx, source.kernel_name)
            compiled = Sm120CompiledKernel(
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

    def compile_program(
        self,
        prog: TileMonoidProgram,
        *,
        epilogue_ops: Sequence[Any] = (),
        kernel_name: str | None = None,
        transfer_node: TileTransferEdge | None = None,
        weight_codec: CodecExpr | None = None,
        kv_codec: CodecExpr | None = None,
        skip_fwht: bool = False,
        device: int = 0,
        arch: str | None = None,
    ) -> Sm120CompiledKernel:
        """End-to-end ``TileMonoidProgram -> SM120 CUDA -> PTX -> CUfunction``."""
        src = lower_tile_monoid_to_sm120_cuda(
            prog,
            epilogue_ops=epilogue_ops,
            kernel_name=kernel_name,
            transfer_node=transfer_node,
            weight_codec=weight_codec,
            kv_codec=kv_codec,
            skip_fwht=skip_fwht,
        )
        return self.get_or_compile(src, device=device, arch=arch)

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
                        self._driver.lib.cuModuleUnload(ctypes.c_void_p(entry.module_handle))
            self._mem_cache.clear()


_GLOBAL_JIT_CACHE: Sm120JitCache | None = None
_GLOBAL_JIT_LOCK = threading.Lock()


def get_default_sm120_jit_cache() -> Sm120JitCache:
    """Return process-wide default ``Sm120JitCache`` instance."""
    global _GLOBAL_JIT_CACHE
    with _GLOBAL_JIT_LOCK:
        if _GLOBAL_JIT_CACHE is None:
            _GLOBAL_JIT_CACHE = Sm120JitCache()
        return _GLOBAL_JIT_CACHE


__all__ = [
    "EpilogueOp",
    "ReduceNode",
    "Sm120CompiledKernel",
    "Sm120JitCache",
    "Sm120JitKernelSource",
    "TransferNode",
    "get_default_sm120_jit_cache",
    "lower_split_reduction_to_sm120_cuda",
    "lower_tile_monoid_to_sm120_cuda",
    "normalize_epilogue_ops",
]
