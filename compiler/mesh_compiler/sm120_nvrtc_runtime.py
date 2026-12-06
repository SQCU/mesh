# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sole SM120 CUDA Driver / NVRTC FFI, L1/L2 ArtifactCache Facade & Device Snippets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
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
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8
SM120_STATIC_SMEM_LIMIT_BYTES = 48 * 1024
SM120_CTA_LUT_SMEM_BUDGET_BYTES = 2048

SM120_BACKEND = SM120TileBackend()
SM120_CU: ComputeUnitArch = get_node_arch("sm120_rtx5090").primary_cu
SM120_WARP_SIZE = SM120_CU.warp_size
SM120_QUAD_XOR_MASKS: tuple[int, ...] = SM120_BACKEND.derive_row_reduce_xor_masks(
    SM120_BACKEND.node.primary_cu.mma_units[0]
)
SM120_FULL_WARP_XOR_MASKS_ASC: tuple[int, ...] = derive_row_reduce_xor_masks_from_morphism(
    SM120_WARP_SIZE, lambda lane: ((0, lane),)
)
SM120_FULL_WARP_XOR_MASKS_DESC: tuple[int, ...] = tuple(reversed(SM120_FULL_WARP_XOR_MASKS_ASC))

_CUDA_CODEC_SPEC_DTYPES: dict[str, tuple[str, int]] = {
    "u8": ("uint8_t", 1), "i8": ("int8_t", 1), "u16": ("uint16_t", 2), "i16": ("int16_t", 2),
    "bf16": ("uint16_t", 2), "u32": ("uint32_t", 4), "i32": ("int32_t", 4),
    "u32_scalar": ("uint32_t", 4), "f16": ("uint16_t", 2), "f32": ("float", 4),
}
_CODEC_UNOFFSET_ROLES = frozenset({"global_scale", "lut", "codebook", "rans_lut"})
_CODEC_LUT_PRELOAD_ROLES = frozenset({"lut", "codebook"})


def fmt_f32(val: float) -> str:
    v = float(val)
    if math.isnan(v):
        return "__uint_as_float(0x7FC00000U)"
    if math.isinf(v):
        return "__uint_as_float(0x7F800000U)" if v > 0.0 else "__uint_as_float(0xFF800000U)"
    s = f"{v:.9g}"
    return (s + ".0f") if ("." not in s and "e" not in s and "E" not in s) else (s + "f")


def sanitize_ident(name: str) -> str:
    c = re.sub(r"[^0-9A-Za-z_]", "_", name)
    return ("k_" + c) if (not c or c[0].isdigit()) else c


def make_smem_layout_morphism(
    rows: int, cols: int, elem_bytes: int, *, swizzle_base: int = 4, cu: ComputeUnitArch | None = None,
) -> LayoutMorphism:
    target_cu = cu if cu is not None else SM120_CU
    cl_bytes = max(1, int(target_cu.cacheline_bytes))
    cl_log2 = int(round(math.log2(cl_bytes)))
    row_bytes = cols * elem_bytes
    if row_bytes < (1 << int(swizzle_base)) or (row_bytes & (row_bytes - 1)) != 0:
        return LayoutMorphism((rows, cols), (cols, 1), elem_bytes, 0, swizzle_base, cl_log2)
    row_log2 = int(round(math.log2(row_bytes)))
    if row_bytes >= cl_bytes:
        bits, shift = max(0, cl_log2 - int(swizzle_base)), row_log2
    elif row_bytes == (cl_bytes // 2):
        bits, shift = max(0, row_log2 - int(swizzle_base)), cl_log2
    else:
        bits, shift = max(0, row_log2 - int(swizzle_base)), row_log2
    return LayoutMorphism((rows, cols), (cols, 1), elem_bytes, bits, swizzle_base, shift)


def emit_smem_swizzle_fn(fn_name: str, layout: LayoutMorphism) -> tuple[str, str]:
    if layout.swizzle_bits <= 0:
        return f"__device__ __forceinline__ int {fn_name}(int r, int c16) {{ (void)r; return c16; }}", "swz_none"
    row_bytes = int(layout.strides[0]) * int(layout.elem_bytes)
    mask, base, shift = (1 << int(layout.swizzle_bits)) - 1, int(layout.swizzle_base), int(layout.swizzle_shift)
    is_pow2 = row_bytes >= 16 and (row_bytes & (row_bytes - 1)) == 0
    row_log2 = int(round(math.log2(row_bytes))) if is_pow2 else -1
    if is_pow2 and base == 4 and shift >= row_log2:
        rs = shift - row_log2
        rt = f"(r & {mask})" if rs == 0 else f"((r >> {rs}) & {mask})"
        fn = f"__device__ __forceinline__ int {fn_name}(int r, int c16) {{ return c16 ^ {rt}; }}"
    else:
        fn = (
            f"__device__ __forceinline__ int {fn_name}(int r, int c16) {{\n"
            f"    const int b = r * {row_bytes} + (c16 << {base});\n"
            f"    return ((b ^ (((b >> {shift}) & {mask}) << {base})) - r * {row_bytes}) >> {base};\n}}"
        )
    return fn, f"swz{16 << int(layout.swizzle_bits)}_xor"


def emit_xor_reduce_stmts(var: str, op: str, masks: Sequence[int], *, indent: str = "        ") -> list[str]:
    tpl = {
        "sum": "{ind}{v} += __shfl_xor_sync(0xFFFFFFFFU, {v}, {m});",
        "max": "{ind}{v} = fmaxf({v}, __shfl_xor_sync(0xFFFFFFFFU, {v}, {m}));",
        "min": "{ind}{v} = fminf({v}, __shfl_xor_sync(0xFFFFFFFFU, {v}, {m}));",
    }.get(op)
    if tpl is None:
        raise ValueError(f"Unsupported XOR reduce op: {op!r}")
    return [tpl.format(ind=indent, v=var, m=int(m)) for m in masks]


def emit_warp_reduce_helper(fn_name: str, op: str, masks: Sequence[int]) -> str:
    return "\n".join([f"__device__ __forceinline__ float {fn_name}(float v) {{", *emit_xor_reduce_stmts("v", op, masks, indent="    "), "    return v;", "}"]) + "\n"


def emit_fwht64_helper(masks: Sequence[int]) -> str:
    lines = ["__device__ __forceinline__ void fwht64_warp_pair(float& a, float& b, unsigned int lane) {", "    float s = a + b, d = a - b; a = s; b = d;"]
    for m in masks:
        im = int(m)
        lines.append(
            f"    {{ float oa = __shfl_xor_sync(0xFFFFFFFFU, a, {im}), ob = __shfl_xor_sync(0xFFFFFFFFU, b, {im});"
            f" bool hi = (lane & {im}U) != 0U; a = hi ? (oa - a) : (a + oa); b = hi ? (ob - b) : (b + ob); }}"
        )
    lines.append("    a *= 0.125f; b *= 0.125f;\n}\n")
    return "\n".join(lines)


def extract_guard_bounds(guard: AffineGuard) -> tuple[bool, int, int]:
    has_causal, causal_diag, window_size = False, 1, 0

    def _walk(g: AffineGuard) -> None:
        nonlocal has_causal, causal_diag, window_size
        if g.kind == "causal":
            has_causal, causal_diag = True, int(g.diag)
        elif g.kind == "window":
            window_size = int(g.window_size)
        elif g.kind == "and":
            for c in g.children:
                _walk(c)

    _walk(guard)
    return has_causal, causal_diag, window_size


def cuda_codec_spec_type(spec: BufferSpec) -> tuple[str, int]:
    if spec.dtype not in _CUDA_CODEC_SPEC_DTYPES:
        raise ValueError(f"Unsupported BufferSpec dtype: {spec.dtype!r}")
    return _CUDA_CODEC_SPEC_DTYPES[spec.dtype]


def cuda_codec_params_and_call_args(
    micro: CodecMicroProgram, arg_prefix: str, blk_idx_expr: str, k_blk_expr: str, *, row_idx_expr: str = "0", ptr_overrides: Mapping[str, str] | None = None,
) -> tuple[list[tuple[str, str, str]], list[str]]:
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
        epb = max(1, spec.block_bytes // eb)
        if spec.role == "row_scale":
            call_args.append(f"{pname} + ({row_idx_expr})")
        elif spec.role in _CODEC_UNOFFSET_ROLES:
            call_args.append(pname)
        else:
            idx_expr = k_blk_expr if spec.role == "diag" else blk_idx_expr
            call_args.append(f"{pname} + ({idx_expr})" if epb == 1 else f"{pname} + ({idx_expr}) * {epb}LL")
    return params, call_args


def plan_sm120_cta_lut_preload(
    micro: CodecMicroProgram, arg_prefix: str, *, smem_base_expr: str, threads: int,
    lut_budget_bytes: int | None = None, budget_bytes: int | None = None, indent: str = "    ",
) -> tuple[list[str], dict[str, str], int, list[str]]:
    lines, overrides, features, used = [], {}, [], 0
    raw_budget = (
        lut_budget_bytes
        if lut_budget_bytes is not None
        else (budget_bytes if budget_bytes is not None else SM120_CTA_LUT_SMEM_BUDGET_BYTES)
    )
    budget = max(0, int(raw_budget))
    for spec in micro.inputs:
        if spec.is_scalar or spec.role not in _CODEC_LUT_PRELOAD_ROLES or spec.block_bytes <= 0:
            continue
        cty, eb = cuda_codec_spec_type(spec)
        aligned = ((int(spec.block_bytes) + 15) // 16) * 16
        if used + aligned > budget:
            features.append(f"lut_ldg_fallback:{spec.name}")
            continue
        n_elems = max(1, int(spec.block_bytes) // eb)
        pname = f"{arg_prefix}{spec.name}"
        svar = f"s_lut_{sanitize_ident(pname)}"
        src = f"{pname}[_li]" if cty == "__half" else f"__ldg({pname} + _li)"
        lines.append(f"{indent}{cty}* {svar} = reinterpret_cast<{cty}*>(({smem_base_expr}) + {used // 16});")
        lines.append(f"{indent}for (int _li = tid; _li < {n_elems}; _li += {int(threads)}) {svar}[_li] = {src};")
        overrides[spec.name] = svar
        used += aligned
    if used > 0:
        lines.append(f"{indent}__syncthreads();")
        features.append(f"sram_lut_preload:{used}B")
    return lines, overrides, used, features


def emit_scalar_epilogue_ops(
    var: str, ep_ops: Sequence[Any], *, col_expr: str, out_idx_expr: str, res_is_bf16: bool, indent: str = "    ",
) -> tuple[list[str], list[tuple[str, str, str]], list[str]]:
    stmts, extra_params, features, seen = [], [], [], set()
    for op in ep_ops:
        pd = op.param_dict()
        k = op.kind
        if k == "scale":
            alpha = float(pd.get("alpha", pd.get("value", 1.0)))
            if alpha != 1.0:
                stmts.append(f"{indent}{var} *= {fmt_f32(alpha)};")
                features.append(f"ep:scale({alpha:g})")
        elif k == "bias":
            if "bias" not in seen:
                extra_params.append(("const float* __restrict__ bias", "bias", "ptr"))
                seen.add("bias")
            stmts.append(f"{indent}{var} += bias[{col_expr}];")
            features.append("ep:bias")
        elif k == "softcap":
            cap = float(pd.get("cap", pd.get("softcap", pd.get("value", 0.0))))
            if cap > 0.0:
                stmts.append(f"{indent}{var} = {fmt_f32(cap)} * tanhf({var} * {fmt_f32(1.0 / cap)});")
                features.append(f"ep:softcap({cap:g})")
        elif k == "silu":
            stmts.append(f"{indent}{var} = {var} / (1.0f + expf(-{var}));")
            features.append("ep:silu")
        elif k == "gelu":
            stmts.append(f"{indent}{var} = 0.5f * {var} * (1.0f + tanhf(0.7978845608f * ({var} + 0.044715f * {var} * {var} * {var})));")
            features.append("ep:gelu")
        elif k == "relu":
            stmts.append(f"{indent}{var} = fmaxf({var}, 0.0f);")
            features.append("ep:relu")
        elif k == "residual_add":
            beta = float(pd.get("beta", pd.get("value", 1.0)))
            if "residual" not in seen:
                extra_params.append((f"const {'uint16_t' if res_is_bf16 else 'float'}* __restrict__ residual", "residual", "ptr"))
                seen.add("residual")
            rex = f"bf16_to_f32(residual[{out_idx_expr}])" if res_is_bf16 else f"residual[{out_idx_expr}]"
            stmts.append(f"{indent}{var} += {rex};" if beta == 1.0 else f"{indent}{var} = fmaf({fmt_f32(beta)}, {rex}, {var});")
            features.append(f"ep:residual_add({beta:g})")
        elif k == "fwht64":
            features.append("ep:fwht64")
    return stmts, extra_params, features


# ---- Header-Free NVRTC CUDA Device Snippets ----

NVRTC_TYPE_PRELUDE = """\
#if defined(__CUDACC_RTC__)
typedef signed char int8_t; typedef unsigned char uint8_t;
typedef short int16_t; typedef unsigned short uint16_t;
typedef int int32_t; typedef unsigned int uint32_t;
typedef long long int64_t; typedef unsigned long long uint64_t;
typedef unsigned long long uintptr_t;
#else
#include <stdint.h>
#endif
"""

NVRTC_FP16_HELPERS = """\
#if defined(__CUDACC_RTC__)
struct __half { uint16_t __x; };
__device__ __forceinline__ __half __ushort_as_half(uint16_t b) { __half h; h.__x = b; return h; }
__device__ __forceinline__ uint16_t __half_as_ushort(__half h) { return h.__x; }
__device__ __forceinline__ float __half2float(__half h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h.__x)); return f; }
#else
#include <cuda_fp16.h>
#endif
"""

BF16_CONVERT_HELPERS = """\
__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16U); }
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000U) == 0x7F800000U) return static_cast<uint16_t>((u >> 16U) | ((u & 0x007FFFFFU) ? 0x0040U : 0U));
    return static_cast<uint16_t>((u + 0x00007FFFU + ((u >> 16U) & 1U)) >> 16U);
}
"""

BF16_ATOMIC_ADD_HELPER = """\
__device__ __forceinline__ void atomicAdd_bf16(uint16_t* addr, float val) {
    const uintptr_t ba = reinterpret_cast<uintptr_t>(addr);
    uint32_t* base = reinterpret_cast<uint32_t*>(ba & ~3ULL);
    const bool hi = (ba & 2ULL) != 0ULL;
    uint32_t old_u = *base, assumed;
    do {
        assumed = old_u;
        uint16_t nb = f32_to_bf16_rn(bf16_to_f32(static_cast<uint16_t>(hi ? (assumed >> 16U) : (assumed & 0xFFFFU))) + val);
        uint32_t nu = hi ? ((assumed & 0x0000FFFFU) | (static_cast<uint32_t>(nb) << 16U)) : ((assumed & 0xFFFF0000U) | nb);
        old_u = atomicCAS(base, assumed, nu);
    } while (assumed != old_u);
}
"""

FP8_FP4_CONVERT_HELPERS = """\
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (static_cast<uint32_t>(b) & 0x80U) << 24U, e = (b >> 3U) & 0x0FU, m = b & 0x07U;
    if (e == 0U) return m == 0U ? __uint_as_float(s) : (s ? -1.0f : 1.0f) * static_cast<float>(m) * (1.0f / 512.0f);
    if (e == 15U && m == 7U) return __uint_as_float(0x7FC00000U);
    return __uint_as_float(s | ((e + 120U) << 23U) | (m << 20U));
}
__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr float LUT[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
    return LUT[nib & 0x0FU];
}
"""

TC_PTX_HELPERS = """\
struct __align__(16) u128_t { uint32_t x, y, z, w; };
__device__ __forceinline__ uint32_t cvta_shared_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async_16B_u32(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(s), "l"(g) : "memory"); }
__device__ __forceinline__ void cp_async_16B_zfill_u32(uint32_t s, const void* g, int vb) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(s), "l"(g), "r"(vb) : "memory"); }
__device__ __forceinline__ void cp_async_16B(void* s, const void* g) { cp_async_16B_u32(cvta_shared_u32(s), g); }
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(s)); }
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) { ldmatrix_x4_u32(r0, r1, r2, r3, cvta_shared_u32(p)); }
__device__ __forceinline__ void ldmatrix_x4_trans_u32(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(s)); }
__device__ __forceinline__ void mma_bf16_m16n8k16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) { asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\\n" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1)); }
__device__ __forceinline__ void mma_bf16_m16n8k16_zero(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) { float z = 0.0f; asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\\n" : "=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(z)); }
__device__ __forceinline__ void mma_fp8_e4m3_m16n8k32(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) { asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\\n" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1)); }
__device__ __forceinline__ void mma_fp8_e4m3_m16n8k32_zero(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) { float z = 0.0f; asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\\n" : "=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(z)); }
__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16U); }
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) { uint32_t o; asm("cvt.rn.bf16x2.f32 %0, %2, %1;\\n" : "=r"(o) : "f"(a), "f"(b)); return o; }
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) { return static_cast<uint16_t>(pack_bf16x2(x, 0.0f) & 0xFFFFU); }
"""

TC_NVRTC_PRELUDE = NVRTC_TYPE_PRELUDE + "\n" + TC_PTX_HELPERS
FWHT64_HELPER = emit_fwht64_helper(SM120_FULL_WARP_XOR_MASKS_ASC)
WARP_SUM_HELPER = emit_warp_reduce_helper("warp_reduce_sum", "sum", SM120_FULL_WARP_XOR_MASKS_DESC)
WARP_MAX_HELPER = emit_warp_reduce_helper("warp_reduce_max", "max", SM120_FULL_WARP_XOR_MASKS_DESC)
WARP_MIN_HELPER = emit_warp_reduce_helper("warp_reduce_min", "min", SM120_FULL_WARP_XOR_MASKS_DESC)

ONLINE_LSE_PAIR_HELPER = """\
__device__ __forceinline__ void online_lse_pair(float& m_a, float& s_a, float m_b, float s_b) {
    if (s_b <= 0.0f) return;
    if (s_a <= 0.0f) { m_a = m_b; s_a = s_b; return; }
    float m = fmaxf(m_a, m_b);
    s_a = s_a * expf(m_a - m) + s_b * expf(m_b - m); m_a = m;
}
"""

TRANSFER_SYS_HELPERS = """\
__device__ __forceinline__ unsigned long long to_global_addr(const void* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<unsigned long long>(__cvta_generic_to_global(p));
#else
    return static_cast<unsigned long long>(reinterpret_cast<uint64_t>(p));
#endif
}
__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) { asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(to_global_addr(p)), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) { uint32_t v = 0U; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(to_global_addr(p)) : "memory"); return v; }
__device__ __forceinline__ void signal_vc_last_cta(const uint32_t* dev_seq, uint32_t* dev_done, uint32_t* peer_flag, int32_t vc_id) {
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        __threadfence_system();
        uint32_t total = gridDim.x * gridDim.y * gridDim.z, tgt = dev_seq[vc_id] + 1U;
        if (atomicAdd(&dev_done[vc_id], 1U) == total - 1U) { dev_done[vc_id] = 0U; __threadfence_system(); st_release_sys_u32(&peer_flag[vc_id], tgt); }
    }
}
"""


# ---- Sole CUDA Driver / libcudart / NVRTC FFI & L1/L2 ArtifactCache Facade ----

_LIBCUDART_LOCK = threading.Lock()
_LIBCUDART_CACHE: ctypes.CDLL | None = None


def find_library(env_var: str, candidates: Sequence[str]) -> ctypes.CDLL | None:
    paths = ([os.environ[env_var]] if os.environ.get(env_var) else []) + list(candidates)
    for cand in paths:
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


def get_libcudart() -> ctypes.CDLL:
    """Return the cached libcudart ctypes handle."""
    global _LIBCUDART_CACHE
    with _LIBCUDART_LOCK:
        if _LIBCUDART_CACHE is not None:
            return _LIBCUDART_CACHE
        lib = find_library("SM120_CUDART_LIB", ("libcudart.so", "libcudart.so.12", "libcudart.so.13"))
        if lib is None:
            raise RuntimeError("Could not load libcudart.so; CUDA runtime unavailable.")
        for sym, args, res in (
            ("cudaDeviceCanAccessPeer", [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int], ctypes.c_int),
            ("cudaDeviceEnablePeerAccess", [ctypes.c_int, ctypes.c_uint], ctypes.c_int),
            ("cudaGetLastError", [], ctypes.c_int),
            ("cudaGetErrorString", [ctypes.c_int], ctypes.c_char_p),
            ("cudaEventCreateWithFlags", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int),
            ("cudaEventDestroy", [ctypes.c_void_p], ctypes.c_int),
            ("cudaEventRecord", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
            ("cudaStreamWaitEvent", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint], ctypes.c_int),
        ):
            if hasattr(lib, sym):
                fn = getattr(lib, sym)
                fn.argtypes, fn.restype = args, res
        _LIBCUDART_CACHE = lib
        return lib


def check_cuda_rc(rc: int, op_name: str, *, lib: ctypes.CDLL | None = None) -> None:
    code = int(rc)
    if code == CUDA_SUCCESS:
        return
    detail = f"cudaError_t={code}"
    if lib is not None and hasattr(lib, "cudaGetErrorString"):
        raw = lib.cudaGetErrorString(code)
        if raw:
            msg = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
            detail = f"{msg} (cudaError_t={code})"
    raise RuntimeError(f"{op_name} failed with {detail}")


class CudaDriverBinding:
    """Minimal ctypes binding to libcuda.so (pure Python stdlib)."""

    def __init__(self) -> None:
        lib = find_library("SM120_CUDA_DRIVER_LIB", ("libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so"))
        if lib is None:
            raise RuntimeError("Could not load libcuda.so; CUDA driver unavailable.")
        self.lib = lib
        ci, cu, cs, vp, u64, cp = ctypes.c_int, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p
        for sym, at in (
            ("cuInit", [cu]), ("cuDeviceGet", [ctypes.POINTER(ci), ci]),
            ("cuDeviceGetAttribute", [ctypes.POINTER(ci), ci, ci]), ("cuCtxGetDevice", [ctypes.POINTER(ci)]),
            ("cuDevicePrimaryCtxRetain", [ctypes.POINTER(vp), ci]), ("cuCtxGetCurrent", [ctypes.POINTER(vp)]),
            ("cuCtxSetCurrent", [vp]), ("cuCtxSynchronize", []),
            ("cuModuleLoadData", [ctypes.POINTER(vp), vp]),
            ("cuModuleLoadDataEx", [ctypes.POINTER(vp), vp, cu, ctypes.POINTER(ci), ctypes.POINTER(vp)]),
            ("cuModuleUnload", [vp]), ("cuModuleGetFunction", [ctypes.POINTER(vp), vp, cp]),
            ("cuFuncSetAttribute", [vp, ci, ci]),
            ("cuLaunchKernel", [vp, cu, cu, cu, cu, cu, cu, cu, vp, ctypes.POINTER(vp), ctypes.POINTER(vp)]),
            ("cuMemAlloc_v2", [ctypes.POINTER(u64), cs]), ("cuMemFree_v2", [u64]),
            ("cuMemcpyHtoD_v2", [u64, vp, cs]), ("cuMemcpyDtoH_v2", [vp, u64, cs]),
        ):
            if hasattr(lib, sym):
                fn = getattr(lib, sym)
                fn.argtypes, fn.restype = at, ci
        self._initialized = False
        self._static_smem_by_dev: dict[int, int] = {}

    def _check(self, rc: int, op: str) -> None:
        if rc != CUDA_SUCCESS:
            raise RuntimeError(f"CUDA driver call {op} failed with CUresult={rc}")

    def static_smem_limit_bytes(self) -> int:
        if hasattr(self.lib, "cuCtxGetDevice") and hasattr(self.lib, "cuDeviceGetAttribute"):
            dev = ctypes.c_int(-1)
            if self.lib.cuCtxGetDevice(ctypes.byref(dev)) == CUDA_SUCCESS:
                did = int(dev.value)
                if did in self._static_smem_by_dev:
                    return self._static_smem_by_dev[did]
                lim = ctypes.c_int(0)
                if self.lib.cuDeviceGetAttribute(ctypes.byref(lim), CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, did) == CUDA_SUCCESS and lim.value > 0:
                    self._static_smem_by_dev[did] = int(lim.value)
                    return int(lim.value)
        return SM120_STATIC_SMEM_LIMIT_BYTES

    def ensure_context(self, device: int = 0) -> None:
        if not self._initialized:
            self._check(self.lib.cuInit(0), "cuInit")
            self._initialized = True
        cur = ctypes.c_void_p(0)
        self._check(self.lib.cuCtxGetCurrent(ctypes.byref(cur)), "cuCtxGetCurrent")
        if not cur.value:
            dev, ctx = ctypes.c_int(0), ctypes.c_void_p(0)
            self._check(self.lib.cuDeviceGet(ctypes.byref(dev), int(device)), "cuDeviceGet")
            self._check(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value), "cuDevicePrimaryCtxRetain")
            self._check(self.lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

    def load_module_data(self, image: bytes, kernel_name: str, *, smem_bytes: int = 0, use_ex: bool = True) -> tuple[int, int]:
        mod, img = ctypes.c_void_p(0), ctypes.create_string_buffer(image)
        if use_ex:
            err = ctypes.create_string_buffer(8192)
            opts = (ctypes.c_int * 2)(5, 6)
            vals = (ctypes.c_void_p * 2)(ctypes.cast(err, ctypes.c_void_p), ctypes.c_void_p(len(err)))
            rc = self.lib.cuModuleLoadDataEx(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p), 2, opts, vals)
            if rc != CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleLoadDataEx failed ({rc}): {err.value.decode('utf-8', errors='replace').strip()}")
        else:
            self._check(self.lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)), "cuModuleLoadData")
        fn = ctypes.c_void_p(0)
        rc = self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, kernel_name.encode("utf-8"))
        if rc != CUDA_SUCCESS:
            self.lib.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction({kernel_name!r}) failed ({rc})")
        if smem_bytes > self.static_smem_limit_bytes():
            rc = self.lib.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(smem_bytes))
            if rc != CUDA_SUCCESS:
                self.lib.cuModuleUnload(mod)
                raise RuntimeError(f"cuFuncSetAttribute(smem={smem_bytes}) failed ({rc})")
        return int(mod.value or 0), int(fn.value or 0)

    def load_ptx_module(self, ptx: bytes, kernel_name: str, *, smem_bytes: int = 0) -> tuple[int, int]:
        return self.load_module_data(ptx, kernel_name, smem_bytes=smem_bytes, use_ex=True)

    def unload_module(self, module_handle: int) -> None:
        if module_handle:
            self.lib.cuModuleUnload(ctypes.c_void_p(module_handle))

    def launch_kernel(
        self, fn_handle: int, grid: tuple[int, int, int], block: tuple[int, int, int],
        ctypes_args: Sequence[ctypes._SimpleCData], *, smem_bytes: int = 0, stream: int = 0,
        contract: KernelLaunchContract | None = None, ptr_addrs: Mapping[str, int] | None = None, shape_dims: Mapping[str, int] | None = None,
    ) -> None:
        if contract is not None:
            contract.validate_launch(block_dim=block, smem_bytes=int(smem_bytes), ptr_addrs=ptr_addrs, shape_dims=shape_dims)
        arr = (ctypes.c_void_p * len(ctypes_args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in ctypes_args))
        rc = self.lib.cuLaunchKernel(
            ctypes.c_void_p(fn_handle), int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]), int(smem_bytes), ctypes.c_void_p(int(stream)), arr, None,
        )
        self._check(rc, "cuLaunchKernel")


class NvrtcBinding:
    """Minimal ctypes binding to libnvrtc.so supporting PTX and CUBIN output."""

    def __init__(self) -> None:
        prefix = Path(sys.prefix)
        cands = [
            "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12",
            "/usr/local/cuda/lib64/libnvrtc.so", "/usr/local/cuda/lib64/libnvrtc.so.13", "/usr/local/cuda/lib64/libnvrtc.so.12",
        ] + [str(prefix / s) for s in ("lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13", "lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12") if (prefix / s).is_file()]
        lib = find_library("SM120_NVRTC_LIB", cands)
        if lib is None:
            raise RuntimeError("libnvrtc.so not found")
        self.lib = lib
        ci, vp, cp, sz = ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        for sym, at in (
            ("nvrtcCreateProgram", [ctypes.POINTER(vp), cp, cp, ci, ctypes.POINTER(cp), ctypes.POINTER(cp)]),
            ("nvrtcCompileProgram", [vp, ci, ctypes.POINTER(cp)]),
            ("nvrtcGetProgramLogSize", [vp, ctypes.POINTER(sz)]), ("nvrtcGetProgramLog", [vp, cp]),
            ("nvrtcGetPTXSize", [vp, ctypes.POINTER(sz)]), ("nvrtcGetPTX", [vp, cp]),
            ("nvrtcDestroyProgram", [ctypes.POINTER(vp)]),
            ("nvrtcGetCUBINSize", [vp, ctypes.POINTER(sz)]), ("nvrtcGetCUBIN", [vp, cp]),
        ):
            if hasattr(lib, sym):
                fn = getattr(lib, sym)
                fn.argtypes, fn.restype = at, ci
        self.has_cubin = hasattr(lib, "nvrtcGetCUBINSize") and hasattr(lib, "nvrtcGetCUBIN")

    def _compile(self, src: str, arch_flag: str, opts: Sequence[str], prog_name: str, want_cubin: bool) -> bytes:
        prog = ctypes.c_void_p(0)
        if self.lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), prog_name.encode(), 0, None, None) != NVRTC_SUCCESS:
            raise RuntimeError("nvrtcCreateProgram failed")
        try:
            olist = [f"--gpu-architecture={arch_flag}", *opts]
            rc = self.lib.nvrtcCompileProgram(prog, len(olist), (ctypes.c_char_p * len(olist))(*(o.encode() for o in olist)))
            if rc != NVRTC_SUCCESS:
                lsz = ctypes.c_size_t(0)
                self.lib.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                self.lib.nvrtcGetProgramLog(prog, lbuf)
                raise RuntimeError(f"nvrtcCompileProgram failed ({rc}):\n{lbuf.value.decode('utf-8', errors='replace')}")
            get_sz = self.lib.nvrtcGetCUBINSize if want_cubin else self.lib.nvrtcGetPTXSize
            get_fn = self.lib.nvrtcGetCUBIN if want_cubin else self.lib.nvrtcGetPTX
            if want_cubin and not self.has_cubin:
                raise RuntimeError("libnvrtc.so does not export nvrtcGetCUBIN")
            bsz = ctypes.c_size_t(0)
            if get_sz(prog, ctypes.byref(bsz)) != NVRTC_SUCCESS:
                raise RuntimeError("nvrtcGetSize failed")
            buf = ctypes.create_string_buffer(bsz.value)
            if get_fn(prog, buf) != NVRTC_SUCCESS:
                raise RuntimeError("nvrtcGetOutput failed")
            return buf.raw
        finally:
            self.lib.nvrtcDestroyProgram(ctypes.byref(prog))

    def compile_to_ptx(self, cuda_source: str, *, arch: str = "sm_120a", extra_options: Sequence[str] = (), program_name: str = "sm120_jit_kernel.cu") -> bytes:
        return self._compile(cuda_source, arch.replace("sm_", "compute_") if arch.startswith("sm_") else arch, extra_options, program_name, False)

    def compile_to_cubin(self, cuda_source: str, *, arch: str = "sm_120a", extra_options: Sequence[str] = (), program_name: str = "sm120_jit_kernel.cu") -> bytes:
        return self._compile(cuda_source, arch, extra_options, program_name, True)


def compile_ptx_with_nvcc(cuda_source: str, *, arch: str = "sm_120a", nvcc: str = "nvcc", work_dir: Path | None = None, prefix: str = "sm120_jit_") -> bytes:
    nvcc_bin = shutil.which(nvcc) or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").is_file() else None)
    if nvcc_bin is None:
        raise RuntimeError(f"nvcc fallback requested but {nvcc!r} not found")
    base = work_dir or (Path(os.environ["TMPDIR"]) if os.environ.get("TMPDIR") else None)
    if base is not None:
        base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=str(base) if base else None) as td:
        cu_f, ptx_f = Path(td) / "kernel.cu", Path(td) / "kernel.ptx"
        cu_f.write_text(cuda_source, encoding="utf-8")
        env = {**os.environ, "TMPDIR": td}
        res = subprocess.run([nvcc_bin, "-O3", "--ptx", f"-arch={arch}", str(cu_f), "-o", str(ptx_f)], capture_output=True, text=True, check=False, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc --ptx failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
        return ptx_f.read_bytes() + b"\x00"


def pack_kernel_args(param_ctypes: Sequence[str], args: Sequence[Any], *, label: str = "Kernel") -> list[ctypes._SimpleCData]:
    if len(args) != len(param_ctypes):
        raise ValueError(f"{label} expects {len(param_ctypes)} args, got {len(args)}")
    packed: list[ctypes._SimpleCData] = []
    for kind, val in zip(param_ctypes, args):
        if isinstance(val, ctypes._SimpleCData):
            packed.append(val)
        elif kind == "ptr":
            packed.append(ctypes.c_uint64(0 if val is None else (int(val.data_ptr()) if hasattr(val, "data_ptr") else int(val))))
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
    source: TSource
    ptx: bytes
    arch: str
    compiler_backend: str
    cache_hit: bool
    module_handle: int
    function_handle: int
    _driver: CudaDriverBinding

    def launch(
        self, grid: tuple[int, int, int], args: Sequence[Any], *,
        block: tuple[int, int, int] | None = None, smem_bytes: int | None = None, stream: int = 0, validate_contract: bool = True,
    ) -> None:
        blk = block if block is not None else self.source.default_block
        smem = self.source.smem_bytes if smem_bytes is None else int(smem_bytes)
        self._driver.launch_kernel(
            self.function_handle, grid, blk, pack_kernel_args(self.source.param_ctypes, args),
            smem_bytes=smem, stream=stream, contract=self.source.launch_contract if validate_contract else None,
        )


class Sm120NvrtcCacheBase(Generic[TSource, TCompiled]):
    """Content-addressed L1/L2 ArtifactCache facade + NVRTC/CUDA driver compilation."""

    _env_cache_dir_var: str = "SM120_JIT_CACHE_DIR"
    _program_name: str = "sm120_jit_kernel.cu"
    _nvcc_prefix: str = "sm120_jit_"
    _pass_smem_on_load: bool = True
    _compiled_cls: type[TCompiled]

    def __init__(self, *, arch: str = "sm_120a", cache_dir: str | Path | None = None, prefer_nvrtc: bool = True) -> None:
        self.arch = arch
        env_dir = os.environ.get(self._env_cache_dir_var)
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else (Path(env_dir) if env_dir else None)
        self.prefer_nvrtc = bool(prefer_nvrtc)
        self._lock = threading.Lock()
        self._mem_cache: dict[tuple[str, str, int], TCompiled] = {}
        self._artifact_cache = ArtifactCache(namespace=self._nvcc_prefix.rstrip("_") or "sm120_jit", cache_dir=self.cache_dir, enable_disk=self.cache_dir is not None)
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

    def _artifact_key(self, sha256: str, arch: str, extra_opts: Sequence[str] = ()) -> ArtifactKey:
        tc = "nvrtc_ptx" if not extra_opts else "nvrtc_ptx:" + "|".join(extra_opts)
        return ArtifactKey(target_arch=arch, ir_hash=sha256, toolchain_hash=tc, artifact_kind="ptx", ext=".ptx")

    def compile_ptx(self, source: TSource, *, arch: str | None = None, extra_nvrtc_options: Sequence[str] = ()) -> tuple[bytes, str, bool]:
        target_arch = arch or self.arch
        akey = self._artifact_key(source.source_sha256, target_arch, extra_nvrtc_options)
        if self.cache_dir is not None:
            cached = self._artifact_cache.get(akey)
            if cached is not None:
                return (cached if cached.endswith(b"\x00") else cached + b"\x00"), "disk_cache", True
        ptx: bytes | None = None
        backend = "nvrtc"
        nvrtc_err: Exception | None = None
        nvrtc = self._get_nvrtc()
        if nvrtc is not None:
            try:
                ptx = nvrtc.compile_to_ptx(source.cuda_source, arch=target_arch, extra_options=extra_nvrtc_options, program_name=self._program_name)
            except (RuntimeError, OSError, ctypes.ArgumentError) as exc:
                nvrtc_err = exc
        if ptx is None:
            backend = "nvcc"
            try:
                ptx = compile_ptx_with_nvcc(source.cuda_source, arch=target_arch, work_dir=self.cache_dir, prefix=self._nvcc_prefix)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                if nvrtc_err is not None:
                    raise RuntimeError(f"NVRTC & nvcc failed.\nNVRTC: {nvrtc_err}\nNVCC: {exc}") from exc
                raise
        self._artifact_cache.put(akey, ptx)
        return ptx, backend, False

    def get_or_compile(self, source: TSource, *, device: int = 0, arch: str | None = None, extra_nvrtc_options: Sequence[str] = ()) -> TCompiled:
        target_arch = arch or self.arch
        key = (source.source_sha256, target_arch, int(device))
        with self._lock:
            cached = self._mem_cache.get(key)
            if cached is not None:
                return self._compiled_cls(
                    source=cached.source, ptx=cached.ptx, arch=cached.arch, compiler_backend=cached.compiler_backend,
                    cache_hit=True, module_handle=cached.module_handle, function_handle=cached.function_handle, _driver=cached._driver,
                )
            driver = self._get_driver()
            driver.ensure_context(device=device)
            ptx, backend, disk_hit = self.compile_ptx(source, arch=target_arch, extra_nvrtc_options=extra_nvrtc_options)
            mod_h, fn_h = driver.load_ptx_module(ptx, source.kernel_name, smem_bytes=source.smem_bytes if self._pass_smem_on_load else 0)
            compiled = self._compiled_cls(source=source, ptx=ptx, arch=target_arch, compiler_backend=backend, cache_hit=disk_hit, module_handle=mod_h, function_handle=fn_h, _driver=driver)
            self._mem_cache[key] = compiled
            return compiled

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"arch": self.arch, "mem_entries": len(self._mem_cache), "cache_dir": str(self.cache_dir) if self.cache_dir else None, "artifact_cache": self._artifact_cache.stats().to_dict()}

    def clear(self) -> None:
        with self._lock:
            if self._driver is not None:
                for entry in self._mem_cache.values():
                    self._driver.unload_module(entry.module_handle)
            self._mem_cache.clear()
            self._artifact_cache.clear()


__all__ = [
    "BF16_ATOMIC_ADD_HELPER", "BF16_CONVERT_HELPERS", "CUDA_SUCCESS",
    "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK", "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES",
    "CudaDriverBinding", "FP8_FP4_CONVERT_HELPERS", "FWHT64_HELPER", "KernelSourceProtocol",
    "NVRTC_FP16_HELPERS", "NVRTC_SUCCESS", "NVRTC_TYPE_PRELUDE", "NvrtcBinding",
    "ONLINE_LSE_PAIR_HELPER", "SM120_BACKEND", "SM120_CTA_LUT_SMEM_BUDGET_BYTES", "SM120_CU",
    "SM120_FULL_WARP_XOR_MASKS_ASC", "SM120_FULL_WARP_XOR_MASKS_DESC", "SM120_QUAD_XOR_MASKS",
    "SM120_STATIC_SMEM_LIMIT_BYTES", "SM120_WARP_SIZE", "Sm120CompiledKernelBase",
    "Sm120NvrtcCacheBase", "TC_NVRTC_PRELUDE", "TC_PTX_HELPERS", "TRANSFER_SYS_HELPERS",
    "WARP_MAX_HELPER", "WARP_MIN_HELPER", "WARP_SUM_HELPER", "check_cuda_rc",
    "compile_ptx_with_nvcc", "cuda_codec_params_and_call_args", "cuda_codec_spec_type",
    "emit_fwht64_helper", "emit_scalar_epilogue_ops", "emit_smem_swizzle_fn",
    "emit_warp_reduce_helper", "emit_xor_reduce_stmts", "extract_guard_bounds",
    "find_library", "fmt_f32", "get_libcudart", "make_smem_layout_morphism",
    "pack_kernel_args", "plan_sm120_cta_lut_preload", "sanitize_ident",
]
