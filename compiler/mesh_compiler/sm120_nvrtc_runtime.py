# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared SM120 NVRTC / CUDA Driver Runtime, Cache, & Device Boilerplate.

Consolidates the low-level runtime and CUDA C++ device snippet machinery shared
between ``sm120_tc_jit.py`` and ``sm120_jit_codegen.py``:
  - ``libcuda.so`` ctypes binding (``CudaDriverBinding``) with dynamic shared
    memory attribute setup (``CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES``)
    and ``KernelLaunchContract.validate_launch`` enforcement prior to
    ``cuLaunchKernel``,
  - ``libnvrtc.so`` ctypes binding (``NvrtcBinding``) supporting PTX & CUBIN
    emission (``--gpu-architecture=sm_120a`` / ``sm_120`` / ``compute_120``)
    with full compiler log diagnostics and ``nvcc --ptx`` fallback,
  - SHA-256 content-hashed in-memory and optional disk cache
    (``Sm120NvrtcCacheBase``) and loaded kernel handle
    (``Sm120CompiledKernelBase``),
  - Shared header-free NVRTC CUDA device snippets (type prelude, FP16/BF16/FP8
    helpers, ``cp.async`` / ``ldmatrix`` / ``mma.sync`` PTX wrappers, XOR-swizzle
    ``LayoutMorphism`` helpers, warp butterfly reductions, FWHT64, online-LSE,
    and VC system-scope signaling),
  - Shared ``CodecMicroProgram`` parameter/call-arg builders and scalar epilogue
    statement generators.

Pure Python stdlib + ``vreg_verifier`` + ``tile_monoid_ir`` + ``codec_micro_ir``
(ZERO ``numpy`` or ``torch`` imports).
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

from .artifact_cache import ArtifactCache, ArtifactKey
from .codec_micro_ir import BufferSpec, CodecMicroProgram
from .hardware_model import ComputeUnitArch, get_node_arch
from .tile_monoid_ir import (
    AffineGuard,
    LayoutMorphism,
    SM120TileBackend,
    derive_row_reduce_xor_masks_from_morphism,
)
from .vreg_verifier import KernelLaunchContract

CUDA_SUCCESS = 0
NVRTC_SUCCESS = 0
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
# CUDA Driver API enum matching ``cudaDevAttrMaxSharedMemoryPerBlock``:
# default per-block static/dynamic SMEM ceiling above which CUDA requires
# explicit ``CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`` opt-in.
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8
# Architectural fallback for ``cudaDevAttrMaxSharedMemoryPerBlock`` on SM120
# when querying a live device attribute is unavailable.
SM120_STATIC_SMEM_LIMIT_BYTES = 48 * 1024

SM120_BACKEND = SM120TileBackend()
SM120_CU: ComputeUnitArch = get_node_arch("sm120_rtx5090").primary_cu
SM120_WARP_SIZE = SM120_CU.warp_size
SM120_QUAD_XOR_MASKS: tuple[int, ...] = SM120_BACKEND.derive_row_reduce_xor_masks(
    SM120_BACKEND.node.primary_cu.mma_units[0]
)
SM120_FULL_WARP_XOR_MASKS_ASC: tuple[int, ...] = (
    derive_row_reduce_xor_masks_from_morphism(
        SM120_WARP_SIZE,
        lambda lane: ((0, lane),),
    )
)
SM120_FULL_WARP_XOR_MASKS_DESC: tuple[int, ...] = tuple(
    reversed(SM120_FULL_WARP_XOR_MASKS_ASC)
)


# ---------------------------------------------------------------------------
# 1. Shared Formatting, LayoutMorphism Swizzle, Guard & Butterfly Utilities
# ---------------------------------------------------------------------------


def fmt_f32(val: float) -> str:
    """Format a Python float as a valid CUDA float32 literal."""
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


def sanitize_ident(name: str) -> str:
    """Sanitize an arbitrary string into a valid C/CUDA identifier."""
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "k_" + cleaned
    return cleaned


def make_smem_layout_morphism(
    rows: int,
    cols: int,
    elem_bytes: int,
    *,
    swizzle_base: int = 4,
    cu: ComputeUnitArch | None = None,
) -> LayoutMorphism:
    """Construct an SM120 bank-conflict-free ``LayoutMorphism`` for a 2D SMEM tile.

    Swizzle width and shift are derived directly from ``cu.cacheline_bytes``
    (defaulting to ``get_node_arch("sm120_rtx5090").primary_cu``) and the
    ``2**swizzle_base``-byte vector access quantum.
    """
    target_cu = cu if cu is not None else SM120_CU
    cacheline_bytes = max(1, int(target_cu.cacheline_bytes))
    cacheline_log2 = int(round(math.log2(cacheline_bytes)))
    vec_bytes = 1 << int(swizzle_base)
    row_bytes = cols * elem_bytes
    if row_bytes < vec_bytes or (row_bytes & (row_bytes - 1)) != 0:
        return LayoutMorphism(
            shape=(rows, cols),
            strides=(cols, 1),
            elem_bytes=elem_bytes,
            swizzle_bits=0,
            swizzle_base=swizzle_base,
            swizzle_shift=cacheline_log2,
        )
    row_log2 = int(round(math.log2(row_bytes)))
    if row_bytes >= cacheline_bytes:
        swizzle_bits = max(0, cacheline_log2 - int(swizzle_base))
        swizzle_shift = row_log2
    elif row_bytes == (cacheline_bytes // 2):
        swizzle_bits = max(0, row_log2 - int(swizzle_base))
        swizzle_shift = cacheline_log2
    else:
        swizzle_bits = max(0, row_log2 - int(swizzle_base))
        swizzle_shift = row_log2
    return LayoutMorphism(
        shape=(rows, cols),
        strides=(cols, 1),
        elem_bytes=elem_bytes,
        swizzle_bits=swizzle_bits,
        swizzle_base=swizzle_base,
        swizzle_shift=swizzle_shift,
    )


def emit_smem_swizzle_fn(fn_name: str, layout: LayoutMorphism) -> tuple[str, str]:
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


def emit_xor_reduce_stmts(
    var: str,
    op: str,
    masks: Sequence[int],
    *,
    indent: str = "        ",
) -> list[str]:
    """Emit warp butterfly reduction lines driven by derived XOR masks."""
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


def emit_warp_reduce_helper(fn_name: str, op: str, masks: Sequence[int]) -> str:
    """Emit a warp-level butterfly reduction helper driven by derived XOR masks."""
    lines = [
        f"__device__ __forceinline__ float {fn_name}(float v) {{",
        *emit_xor_reduce_stmts("v", op, masks, indent="    "),
        "    return v;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def emit_fwht64_helper(masks: Sequence[int]) -> str:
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


def extract_guard_bounds(guard: AffineGuard) -> tuple[bool, int, int]:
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
            for child in g.children:
                _walk(child)

    _walk(guard)
    return has_causal, causal_diag, window_size


# ---------------------------------------------------------------------------
# 2. Shared CodecMicroIR Parameter & Scalar Epilogue Codegen Helpers
# ---------------------------------------------------------------------------


_CUDA_CODEC_SPEC_DTYPES: dict[str, tuple[str, int]] = {
    "u8": ("uint8_t", 1),
    "i8": ("int8_t", 1),
    "u16": ("uint16_t", 2),
    "i16": ("int16_t", 2),
    "bf16": ("uint16_t", 2),
    "u32": ("uint32_t", 4),
    "i32": ("int32_t", 4),
    "u32_scalar": ("uint32_t", 4),
    "f16": ("__half", 2),
    "f32": ("float", 4),
}

SM120_CTA_LUT_SMEM_BUDGET_BYTES = 2048
_CODEC_UNOFFSET_ROLES = frozenset({"global_scale", "lut", "codebook", "rans_lut"})
_CODEC_LUT_PRELOAD_ROLES = frozenset({"lut", "codebook"})


def cuda_codec_spec_type(spec: BufferSpec) -> tuple[str, int]:
    """Map ``BufferSpec.dtype`` to ``(cuda_c_type, elem_bytes)``."""
    if spec.dtype not in _CUDA_CODEC_SPEC_DTYPES:
        raise ValueError(
            f"Unsupported CodecMicroIR BufferSpec dtype for SM120 CUDA: {spec.dtype!r}"
        )
    return _CUDA_CODEC_SPEC_DTYPES[spec.dtype]


def cuda_codec_params_and_call_args(
    micro: CodecMicroProgram,
    arg_prefix: str,
    blk_idx_expr: str,
    k_blk_expr: str,
    *,
    ptr_overrides: Mapping[str, str] | None = None,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Derive SM120 kernel params and block-offset call args from ``CodecMicroProgram.inputs``."""
    params: list[tuple[str, str, str]] = []
    call_args: list[str] = []
    overrides = ptr_overrides or {}
    for spec in micro.inputs:
        pname = f"{arg_prefix}{spec.name}"
        cty, eb = cuda_codec_spec_type(spec)
        if spec.is_scalar:
            params.append((f"uint32_t {pname}", pname, "u32"))
            call_args.append(pname)
            continue
        params.append((f"const {cty}* __restrict__ {pname}", pname, "ptr"))
        if spec.name in overrides:
            call_args.append(overrides[spec.name])
            continue
        elems_per_blk = max(1, spec.block_bytes // eb)
        if spec.role in _CODEC_UNOFFSET_ROLES:
            call_args.append(pname)
        else:
            idx_expr = k_blk_expr if spec.role == "diag" else blk_idx_expr
            if elems_per_blk == 1:
                call_args.append(f"{pname} + ({idx_expr})")
            else:
                call_args.append(f"{pname} + ({idx_expr}) * {elems_per_blk}LL")
    return params, call_args


def plan_sm120_cta_lut_preload(
    micro: CodecMicroProgram,
    arg_prefix: str,
    *,
    smem_base_expr: str,
    threads: int,
    budget_bytes: int = SM120_CTA_LUT_SMEM_BUDGET_BYTES,
    indent: str = "    ",
) -> tuple[list[str], dict[str, str], int, list[str]]:
    """Plan CTA ``__shared__`` LUT/codebook preload for ``role in ('lut', 'codebook')`` buffers.

    Small codebooks (``<= budget_bytes``) are cooperatively loaded once per CTA into
    16B-aligned SMEM before the K-loop and passed to the inlined ``CodecMicroIR`` decode
    function as ``__shared__`` pointers; larger tables fall back to read-only ``__restrict__``
    global cache loads.

    Returns ``(preload_lines, ptr_overrides, extra_smem_bytes, feature_tags)``.
    """
    lines: list[str] = []
    overrides: dict[str, str] = {}
    features: list[str] = []
    used_bytes = 0
    budget = max(0, int(budget_bytes))

    for spec in micro.inputs:
        if spec.is_scalar or spec.role not in _CODEC_LUT_PRELOAD_ROLES or spec.block_bytes <= 0:
            continue
        cty, eb = cuda_codec_spec_type(spec)
        raw_bytes = int(spec.block_bytes)
        aligned_bytes = ((raw_bytes + 15) // 16) * 16
        if used_bytes + aligned_bytes > budget:
            features.append(f"lut_ldg_fallback:{spec.name}")
            continue
        n_elems = max(1, raw_bytes // eb)
        pname = f"{arg_prefix}{spec.name}"
        svar = f"s_lut_{sanitize_ident(pname)}"
        off_v4 = used_bytes // 16
        src_expr = f"{pname}[_li]" if cty == "__half" else f"__ldg({pname} + _li)"
        lines.append(
            f"{indent}{cty}* {svar} = reinterpret_cast<{cty}*>(({smem_base_expr}) + {off_v4});"
        )
        lines.append(f"{indent}for (int _li = tid; _li < {n_elems}; _li += {int(threads)}) {{")
        lines.append(f"{indent}    {svar}[_li] = {src_expr};")
        lines.append(f"{indent}}}")
        overrides[spec.name] = svar
        used_bytes += aligned_bytes

    if used_bytes > 0:
        lines.append(f"{indent}__syncthreads();")
        features.append(f"sram_lut_preload:{used_bytes}B")
    return lines, overrides, used_bytes, features


def emit_scalar_epilogue_ops(
    var: str,
    ep_ops: Sequence[Any],
    *,
    col_expr: str,
    out_idx_expr: str,
    res_is_bf16: bool,
    indent: str = "    ",
) -> tuple[list[str], list[tuple[str, str, str]], list[str]]:
    """Emit inline CUDA statements for composed scalar epilogue ops.

    Returns ``(stmts, extra_params, feature_tags)`` where ``extra_params``
    entries are ``(c_decl, param_name, param_ctype)``.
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
                stmts.append(f"{indent}{var} *= {fmt_f32(alpha)};")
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
                    f"{indent}{var} = {fmt_f32(cap)} * tanhf({var} * {fmt_f32(inv_cap)});"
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
                r_ty = "uint16_t" if res_is_bf16 else "float"
                extra_params.append(
                    (f"const {r_ty}* __restrict__ residual", "residual", "ptr")
                )
                seen_params.add("residual")
            r_expr = (
                f"bf16_to_f32(residual[{out_idx_expr}])"
                if res_is_bf16
                else f"residual[{out_idx_expr}]"
            )
            if beta == 1.0:
                stmts.append(f"{indent}{var} += {r_expr};")
            else:
                stmts.append(f"{indent}{var} = fmaf({fmt_f32(beta)}, {r_expr}, {var});")
            features.append(f"ep:residual_add({beta:g})")
        elif op.kind == "fwht64":
            features.append("ep:fwht64")

    return stmts, extra_params, features


# ---------------------------------------------------------------------------
# 3. Shared Header-Free NVRTC CUDA C++ Device Boilerplate Snippets
# ---------------------------------------------------------------------------

NVRTC_TYPE_PRELUDE = """\
#if defined(__CUDACC_RTC__)
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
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

NVRTC_FP16_HELPERS = """\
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

BF16_CONVERT_HELPERS = """\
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

BF16_ATOMIC_ADD_HELPER = """\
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

FP8_FP4_CONVERT_HELPERS = """\
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x80U) << 24U;
    const uint32_t exp = (static_cast<uint32_t>(bits) >> 3U) & 0x0FU;
    const uint32_t man = static_cast<uint32_t>(bits) & 0x07U;
    if (exp == 0U) {
        if (man == 0U) return __uint_as_float(sign);
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    if (exp == 15U && man == 7U) return __uint_as_float(0x7FC00000U);
    return __uint_as_float(sign | ((exp + 120U) << 23U) | (man << 20U));
}
__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return LUT[nib & 0x0FU];
}
"""

TC_PTX_HELPERS = """\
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

TC_NVRTC_PRELUDE = NVRTC_TYPE_PRELUDE + "\n" + TC_PTX_HELPERS

FWHT64_HELPER = emit_fwht64_helper(SM120_FULL_WARP_XOR_MASKS_ASC)
WARP_SUM_HELPER = emit_warp_reduce_helper(
    "warp_reduce_sum", "sum", SM120_FULL_WARP_XOR_MASKS_DESC
)
WARP_MAX_HELPER = emit_warp_reduce_helper(
    "warp_reduce_max", "max", SM120_FULL_WARP_XOR_MASKS_DESC
)
WARP_MIN_HELPER = emit_warp_reduce_helper(
    "warp_reduce_min", "min", SM120_FULL_WARP_XOR_MASKS_DESC
)

ONLINE_LSE_PAIR_HELPER = """\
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

TRANSFER_SYS_HELPERS = """\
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


# ---------------------------------------------------------------------------
# 4. Low-Level ctypes CUDA Driver + NVRTC + nvcc Fallback & Cache Runtime
# ---------------------------------------------------------------------------


def find_library(env_var: str, candidates: Sequence[str]) -> ctypes.CDLL | None:
    """Locate and load a shared library via env override or candidate paths."""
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


_LIBCUDART_LOCK = threading.Lock()
_LIBCUDART_CACHE: ctypes.CDLL | None = None


def get_libcudart() -> ctypes.CDLL:
    """Return the cached ``libcudart`` ctypes handle, binding common P2P/error symbols."""
    global _LIBCUDART_CACHE
    with _LIBCUDART_LOCK:
        if _LIBCUDART_CACHE is not None:
            return _LIBCUDART_CACHE
        lib = find_library(
            "SM120_CUDART_LIB",
            ("libcudart.so", "libcudart.so.12", "libcudart.so.13"),
        )
        if lib is None:
            raise RuntimeError("Could not load libcudart.so; CUDA runtime unavailable.")
        if hasattr(lib, "cudaDeviceCanAccessPeer"):
            lib.cudaDeviceCanAccessPeer.argtypes = [
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.cudaDeviceCanAccessPeer.restype = ctypes.c_int
        if hasattr(lib, "cudaDeviceEnablePeerAccess"):
            lib.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
            lib.cudaDeviceEnablePeerAccess.restype = ctypes.c_int
        if hasattr(lib, "cudaGetLastError"):
            lib.cudaGetLastError.argtypes = []
            lib.cudaGetLastError.restype = ctypes.c_int
        if hasattr(lib, "cudaGetErrorString"):
            lib.cudaGetErrorString.argtypes = [ctypes.c_int]
            lib.cudaGetErrorString.restype = ctypes.c_char_p
        _LIBCUDART_CACHE = lib
        return lib


def check_cuda_rc(
    rc: int, op_name: str, *, lib: ctypes.CDLL | None = None
) -> None:
    """Raise ``RuntimeError`` when a CUDA runtime / FFI call returns non-zero."""
    code = int(rc)
    if code == CUDA_SUCCESS:
        return
    detail = f"cudaError_t={code}"
    if lib is not None and hasattr(lib, "cudaGetErrorString"):
        raw = lib.cudaGetErrorString(code)
        if isinstance(raw, (bytes, bytearray)) and raw:
            msg = raw.decode("utf-8", errors="replace")
            detail = f"{msg} (cudaError_t={code})"
        elif isinstance(raw, str) and raw:
            detail = f"{raw} (cudaError_t={code})"
    raise RuntimeError(f"{op_name} failed with {detail}")


class CudaDriverBinding:
    """Minimal ctypes binding to ``libcuda.so`` (ZERO torch/numpy dependency)."""

    def __init__(self) -> None:
        lib = find_library(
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
        if hasattr(lib, "cuDeviceGetAttribute"):
            lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(c_int), c_int, c_int]
            lib.cuDeviceGetAttribute.restype = c_int
        if hasattr(lib, "cuCtxGetDevice"):
            lib.cuCtxGetDevice.argtypes = [ctypes.POINTER(c_int)]
            lib.cuCtxGetDevice.restype = c_int
        lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(c_vp), c_int]
        lib.cuDevicePrimaryCtxRetain.restype = c_int
        lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(c_vp)]
        lib.cuCtxGetCurrent.restype = c_int
        lib.cuCtxSetCurrent.argtypes = [c_vp]
        lib.cuCtxSetCurrent.restype = c_int
        lib.cuCtxSynchronize.argtypes = []
        lib.cuCtxSynchronize.restype = c_int
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(c_vp), c_vp]
        lib.cuModuleLoadData.restype = c_int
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
        lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_u64), c_size]
        lib.cuMemAlloc_v2.restype = c_int
        lib.cuMemFree_v2.argtypes = [c_u64]
        lib.cuMemFree_v2.restype = c_int
        lib.cuMemcpyHtoD_v2.argtypes = [c_u64, c_vp, c_size]
        lib.cuMemcpyHtoD_v2.restype = c_int
        lib.cuMemcpyDtoH_v2.argtypes = [c_vp, c_u64, c_size]
        lib.cuMemcpyDtoH_v2.restype = c_int
        self._initialized = False
        self._static_smem_limit_by_dev: dict[int, int] = {}

    def static_smem_limit_bytes(self) -> int:
        """Query the active device's ``cudaDevAttrMaxSharedMemoryPerBlock`` ABI ceiling.

        Dynamic shared memory allocations exceeding this limit require explicit
        ``CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`` opt-in via
        ``cuFuncSetAttribute``. Falls back to ``SM120_STATIC_SMEM_LIMIT_BYTES``.
        """
        if hasattr(self.lib, "cuCtxGetDevice") and hasattr(
            self.lib, "cuDeviceGetAttribute"
        ):
            dev = ctypes.c_int(-1)
            if self.lib.cuCtxGetDevice(ctypes.byref(dev)) == CUDA_SUCCESS:
                dev_id = int(dev.value)
                cached = self._static_smem_limit_by_dev.get(dev_id)
                if cached is not None:
                    return cached
                limit = ctypes.c_int(0)
                rc = self.lib.cuDeviceGetAttribute(
                    ctypes.byref(limit),
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                    dev_id,
                )
                if rc == CUDA_SUCCESS and int(limit.value) > 0:
                    val = int(limit.value)
                    self._static_smem_limit_by_dev[dev_id] = val
                    return val
        return SM120_STATIC_SMEM_LIMIT_BYTES

    def _check(self, rc: int, op: str) -> None:
        if rc != CUDA_SUCCESS:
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

    def load_module_data(
        self,
        image: bytes,
        kernel_name: str,
        *,
        smem_bytes: int = 0,
        use_ex: bool = True,
    ) -> tuple[int, int]:
        """Load a PTX or CUBIN module, look up ``kernel_name``, and configure smem."""
        mod = ctypes.c_void_p(0)
        img_buf = ctypes.create_string_buffer(image)
        if use_ex:
            err_buf = ctypes.create_string_buffer(8192)
            # CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
            opts = (ctypes.c_int * 2)(5, 6)
            opt_vals = (ctypes.c_void_p * 2)(
                ctypes.cast(err_buf, ctypes.c_void_p),
                ctypes.c_void_p(len(err_buf)),
            )
            rc = self.lib.cuModuleLoadDataEx(
                ctypes.byref(mod),
                ctypes.cast(img_buf, ctypes.c_void_p),
                2,
                opts,
                opt_vals,
            )
            if rc != CUDA_SUCCESS:
                msg = err_buf.value.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"cuModuleLoadDataEx failed (CUresult={rc}): {msg}")
        else:
            rc = self.lib.cuModuleLoadData(
                ctypes.byref(mod), ctypes.cast(img_buf, ctypes.c_void_p)
            )
            self._check(rc, "cuModuleLoadData")

        fn = ctypes.c_void_p(0)
        rc = self.lib.cuModuleGetFunction(
            ctypes.byref(fn), mod, kernel_name.encode("utf-8")
        )
        if rc != CUDA_SUCCESS:
            self.lib.cuModuleUnload(mod)
            raise RuntimeError(
                f"cuModuleGetFunction({kernel_name!r}) failed (CUresult={rc})"
            )
        if smem_bytes > self.static_smem_limit_bytes():
            rc = self.lib.cuFuncSetAttribute(
                fn,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                int(smem_bytes),
            )
            if rc != CUDA_SUCCESS:
                self.lib.cuModuleUnload(mod)
                raise RuntimeError(
                    f"cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={smem_bytes}) "
                    f"failed (CUresult={rc})"
                )
        return int(mod.value or 0), int(fn.value or 0)

    def load_ptx_module(
        self, ptx: bytes, kernel_name: str, *, smem_bytes: int = 0
    ) -> tuple[int, int]:
        return self.load_module_data(
            ptx, kernel_name, smem_bytes=smem_bytes, use_ex=True
        )

    def unload_module(self, module_handle: int) -> None:
        if module_handle:
            self.lib.cuModuleUnload(ctypes.c_void_p(module_handle))

    def launch_kernel(
        self,
        fn_handle: int,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        ctypes_args: Sequence[ctypes._SimpleCData],
        *,
        smem_bytes: int = 0,
        stream: int = 0,
        contract: KernelLaunchContract | None = None,
        ptr_addrs: Mapping[str, int] | None = None,
        shape_dims: Mapping[str, int] | None = None,
    ) -> None:
        if contract is not None:
            contract.validate_launch(
                block_dim=block,
                smem_bytes=int(smem_bytes),
                ptr_addrs=ptr_addrs,
                shape_dims=shape_dims,
            )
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


class NvrtcBinding:
    """Minimal ctypes binding to ``libnvrtc.so`` supporting PTX and CUBIN output."""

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

        lib = find_library("SM120_NVRTC_LIB", candidates)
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

        self.has_cubin = hasattr(lib, "nvrtcGetCUBINSize") and hasattr(
            lib, "nvrtcGetCUBIN"
        )
        if self.has_cubin:
            lib.nvrtcGetCUBINSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
            lib.nvrtcGetCUBINSize.restype = c_int
            lib.nvrtcGetCUBIN.argtypes = [c_vp, c_cp]
            lib.nvrtcGetCUBIN.restype = c_int

    def _compile_program(
        self,
        cuda_source: str,
        *,
        arch_flag: str,
        extra_options: Sequence[str],
        program_name: str,
        want_cubin: bool,
    ) -> bytes:
        prog = ctypes.c_void_p(0)
        rc = self.lib.nvrtcCreateProgram(
            ctypes.byref(prog),
            cuda_source.encode("utf-8"),
            program_name.encode("utf-8"),
            0,
            None,
            None,
        )
        if rc != NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram failed (rc={rc})")
        try:
            opts_list = [f"--gpu-architecture={arch_flag}", *extra_options]
            opts_c = (ctypes.c_char_p * len(opts_list))(
                *(o.encode("utf-8") for o in opts_list)
            )
            rc = self.lib.nvrtcCompileProgram(prog, len(opts_list), opts_c)
            if rc != NVRTC_SUCCESS:
                log_sz = ctypes.c_size_t(0)
                self.lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                self.lib.nvrtcGetProgramLog(prog, log_buf)
                raise RuntimeError(
                    f"nvrtcCompileProgram failed (rc={rc}):\n"
                    f"{log_buf.value.decode('utf-8', errors='replace')}"
                )
            if want_cubin:
                if not self.has_cubin:
                    raise RuntimeError("Loaded libnvrtc.so does not export nvrtcGetCUBIN")
                cubin_sz = ctypes.c_size_t(0)
                rc = self.lib.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
                if rc != NVRTC_SUCCESS:
                    raise RuntimeError(f"nvrtcGetCUBINSize failed (rc={rc})")
                cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
                rc = self.lib.nvrtcGetCUBIN(prog, cubin_buf)
                if rc != NVRTC_SUCCESS:
                    raise RuntimeError(f"nvrtcGetCUBIN failed (rc={rc})")
                return cubin_buf.raw
            ptx_sz = ctypes.c_size_t(0)
            rc = self.lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            if rc != NVRTC_SUCCESS:
                raise RuntimeError(f"nvrtcGetPTXSize failed (rc={rc})")
            ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
            rc = self.lib.nvrtcGetPTX(prog, ptx_buf)
            if rc != NVRTC_SUCCESS:
                raise RuntimeError(f"nvrtcGetPTX failed (rc={rc})")
            return ptx_buf.raw
        finally:
            self.lib.nvrtcDestroyProgram(ctypes.byref(prog))

    def compile_to_ptx(
        self,
        cuda_source: str,
        *,
        arch: str = "sm_120",
        extra_options: Sequence[str] = (),
        program_name: str = "sm120_jit_kernel.cu",
    ) -> bytes:
        compute_arch = (
            arch.replace("sm_", "compute_") if arch.startswith("sm_") else arch
        )
        return self._compile_program(
            cuda_source,
            arch_flag=compute_arch,
            extra_options=extra_options,
            program_name=program_name,
            want_cubin=False,
        )

    def compile_to_cubin(
        self,
        cuda_source: str,
        *,
        arch: str = "sm_120a",
        extra_options: Sequence[str] = (),
        program_name: str = "sm120_jit_kernel.cu",
    ) -> bytes:
        return self._compile_program(
            cuda_source,
            arch_flag=arch,
            extra_options=extra_options,
            program_name=program_name,
            want_cubin=True,
        )


def compile_ptx_with_nvcc(
    cuda_source: str,
    *,
    arch: str = "sm_120",
    nvcc: str = "nvcc",
    work_dir: Path | None = None,
    prefix: str = "sm120_jit_",
) -> bytes:
    """Compile CUDA C++ source to null-terminated PTX via ``nvcc --ptx``."""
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
        prefix=prefix, dir=str(base_dir) if base_dir else None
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


def pack_kernel_args(
    param_ctypes: Sequence[str],
    args: Sequence[Any],
    *,
    label: str = "Kernel",
) -> list[ctypes._SimpleCData]:
    """Pack Python arguments according to kernel ABI ``param_ctypes``."""
    if len(args) != len(param_ctypes):
        raise ValueError(
            f"{label} expects {len(param_ctypes)} args ({list(param_ctypes)}), "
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


class KernelSourceProtocol(Protocol):
    """Minimal protocol satisfied by both ``Sm120TcKernelSource`` and ``Sm120JitKernelSource``."""

    @property
    def kernel_name(self) -> str: ...
    @property
    def cuda_source(self) -> str: ...
    @property
    def source_sha256(self) -> str: ...
    @property
    def param_names(self) -> tuple[str, ...]: ...
    @property
    def param_ctypes(self) -> tuple[str, ...]: ...
    @property
    def default_block(self) -> tuple[int, int, int]: ...
    @property
    def smem_bytes(self) -> int: ...
    @property
    def launch_contract(self) -> KernelLaunchContract | None: ...


TSource = TypeVar("TSource", bound=KernelSourceProtocol)
TCompiled = TypeVar("TCompiled", bound="Sm120CompiledKernelBase[Any]")


@dataclass
class Sm120CompiledKernelBase(Generic[TSource]):
    """Loaded SM120 NVRTC kernel handle bound to a CUDA driver module & function."""

    source: TSource
    ptx: bytes
    arch: str
    compiler_backend: str
    cache_hit: bool
    module_handle: int
    function_handle: int
    _driver: CudaDriverBinding

    def launch(
        self,
        grid: tuple[int, int, int],
        args: Sequence[Any],
        *,
        block: tuple[int, int, int] | None = None,
        smem_bytes: int | None = None,
        stream: int = 0,
        validate_contract: bool = True,
    ) -> None:
        blk = block if block is not None else self.source.default_block
        smem = self.source.smem_bytes if smem_bytes is None else int(smem_bytes)
        packed = pack_kernel_args(self.source.param_ctypes, args)
        contract = self.source.launch_contract if validate_contract else None
        self._driver.launch_kernel(
            self.function_handle,
            grid,
            blk,
            packed,
            smem_bytes=smem,
            stream=stream,
            contract=contract,
        )


class Sm120NvrtcCacheBase(Generic[TSource, TCompiled]):
    """SHA-256 content-hashed in-memory + optional disk JIT cache for SM120 kernels.

    Compiles via ``libnvrtc.so`` (NVRTC -> PTX -> ``cuModuleLoadDataEx``) with
    automatic ``nvcc --ptx -arch=sm_120`` fallback.
    """

    _env_cache_dir_var: str = "SM120_JIT_CACHE_DIR"
    _program_name: str = "sm120_jit_kernel.cu"
    _nvcc_prefix: str = "sm120_jit_"
    _pass_smem_on_load: bool = True
    _compiled_cls: type[TCompiled]

    def __init__(
        self,
        *,
        arch: str = "sm_120",
        cache_dir: str | Path | None = None,
        prefer_nvrtc: bool = True,
    ) -> None:
        self.arch = arch
        env_dir = os.environ.get(self._env_cache_dir_var)
        self.cache_dir: Path | None = (
            Path(cache_dir)
            if cache_dir is not None
            else (Path(env_dir) if env_dir else None)
        )
        self.prefer_nvrtc = bool(prefer_nvrtc)
        self._lock = threading.Lock()
        self._mem_cache: dict[tuple[str, str, int], TCompiled] = {}
        self._artifact_cache: ArtifactCache = ArtifactCache(
            namespace=self._nvcc_prefix.rstrip("_") or "sm120_jit",
            cache_dir=self.cache_dir,
            enable_disk=self.cache_dir is not None,
        )
        self._driver: CudaDriverBinding | None = None
        self._nvrtc: NvrtcBinding | None = None
        self._nvrtc_probed = False

    def _get_driver(self) -> CudaDriverBinding:
        if self._driver is None:
            self._driver = CudaDriverBinding()
        return self._driver

    def _get_nvrtc(self) -> NvrtcBinding | None:
        if not self._nvrtc_probed:
            self._nvrtc_probed = True
            if self.prefer_nvrtc:
                try:
                    self._nvrtc = NvrtcBinding()
                except RuntimeError:
                    self._nvrtc = None
        return self._nvrtc

    def _artifact_key(
        self,
        sha256: str,
        arch: str,
        extra_nvrtc_options: Sequence[str] = (),
    ) -> ArtifactKey:
        toolchain = (
            "nvrtc_ptx"
            if not extra_nvrtc_options
            else "nvrtc_ptx:" + "|".join(extra_nvrtc_options)
        )
        return ArtifactKey(
            target_arch=arch,
            ir_hash=sha256,
            toolchain_hash=toolchain,
            artifact_kind="ptx",
            ext=".ptx",
        )

    def _disk_cache_path(
        self,
        sha256: str,
        arch: str,
        extra_nvrtc_options: Sequence[str] = (),
    ) -> Path | None:
        return self._artifact_cache.path_for(
            self._artifact_key(sha256, arch, extra_nvrtc_options)
        )

    def compile_ptx(
        self,
        source: TSource,
        *,
        arch: str | None = None,
        extra_nvrtc_options: Sequence[str] = (),
    ) -> tuple[bytes, str, bool]:
        """Compile ``source`` to PTX via NVRTC primary or nvcc fallback."""
        target_arch = arch or self.arch
        artifact_key = self._artifact_key(
            source.source_sha256,
            target_arch,
            extra_nvrtc_options,
        )
        if self.cache_dir is not None:
            cached = self._artifact_cache.get(artifact_key)
            if cached is not None:
                if not cached.endswith(b"\x00"):
                    cached += b"\x00"
                return cached, "disk_cache", True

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
                    program_name=self._program_name,
                )
            except (RuntimeError, OSError, ctypes.ArgumentError) as exc:
                nvrtc_err = exc
                ptx = None

        if ptx is None:
            backend = "nvcc"
            try:
                ptx = compile_ptx_with_nvcc(
                    source.cuda_source,
                    arch=target_arch,
                    work_dir=self.cache_dir,
                    prefix=self._nvcc_prefix,
                )
            except (RuntimeError, OSError, subprocess.SubprocessError) as nvcc_err:
                if nvrtc_err is not None:
                    raise RuntimeError(
                        f"Both NVRTC and nvcc fallback failed.\n"
                        f"NVRTC error: {nvrtc_err}\nNVCC error: {nvcc_err}"
                    ) from nvcc_err
                raise

        self._artifact_cache.put(artifact_key, ptx)

        return ptx, backend, False

    def get_or_compile(
        self,
        source: TSource,
        *,
        device: int = 0,
        arch: str | None = None,
        extra_nvrtc_options: Sequence[str] = (),
    ) -> TCompiled:
        """Return a loaded compiled kernel, compiling & caching on miss."""
        target_arch = arch or self.arch
        key = (source.source_sha256, target_arch, int(device))
        with self._lock:
            cached = self._mem_cache.get(key)
            if cached is not None:
                return self._compiled_cls(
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
            smem_load = source.smem_bytes if self._pass_smem_on_load else 0
            mod_h, fn_h = driver.load_ptx_module(
                ptx, source.kernel_name, smem_bytes=smem_load
            )
            compiled = self._compiled_cls(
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
                "artifact_cache": self._artifact_cache.stats().to_dict(),
            }

    def clear(self) -> None:
        with self._lock:
            if self._driver is not None:
                for entry in self._mem_cache.values():
                    self._driver.unload_module(entry.module_handle)
            self._mem_cache.clear()
            self._artifact_cache.clear()


__all__ = [
    "BF16_ATOMIC_ADD_HELPER",
    "BF16_CONVERT_HELPERS",
    "CUDA_SUCCESS",
    "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK",
    "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES",
    "CudaDriverBinding",
    "FP8_FP4_CONVERT_HELPERS",
    "FWHT64_HELPER",
    "KernelSourceProtocol",
    "NVRTC_FP16_HELPERS",
    "NVRTC_SUCCESS",
    "NVRTC_TYPE_PRELUDE",
    "NvrtcBinding",
    "ONLINE_LSE_PAIR_HELPER",
    "SM120_BACKEND",
    "SM120_CTA_LUT_SMEM_BUDGET_BYTES",
    "SM120_CU",
    "SM120_FULL_WARP_XOR_MASKS_ASC",
    "SM120_FULL_WARP_XOR_MASKS_DESC",
    "SM120_QUAD_XOR_MASKS",
    "SM120_STATIC_SMEM_LIMIT_BYTES",
    "SM120_WARP_SIZE",
    "Sm120CompiledKernelBase",
    "Sm120NvrtcCacheBase",
    "TC_NVRTC_PRELUDE",
    "TC_PTX_HELPERS",
    "TRANSFER_SYS_HELPERS",
    "WARP_MAX_HELPER",
    "WARP_MIN_HELPER",
    "WARP_SUM_HELPER",
    "check_cuda_rc",
    "compile_ptx_with_nvcc",
    "cuda_codec_params_and_call_args",
    "cuda_codec_spec_type",
    "emit_fwht64_helper",
    "emit_scalar_epilogue_ops",
    "emit_smem_swizzle_fn",
    "emit_warp_reduce_helper",
    "emit_xor_reduce_stmts",
    "extract_guard_bounds",
    "find_library",
    "fmt_f32",
    "get_libcudart",
    "make_smem_layout_morphism",
    "pack_kernel_args",
    "plan_sm120_cta_lut_preload",
    "sanitize_ident",
]
