# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single Parametric SM120 Tensor-Core MMA/TMA C1 Contraction & FlashAttention Transducer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from .abi_schema import emit_tail_scale_offset_c_expr
from .basis_gauge_types import type_check_program
from .codec_algebra import (
    CodecExpr,
    OrthoWrap,
    ResidualCode,
    SparseOutlierSplit,
    WireCodecExpr,
    resolve_k_axis_block_split_strata,
)
from .codec_micro_ir import CodecMicroProgram, emit_codec_cuda, lower_codec_expr
from .contract_ir import MixedTensorDomain, StratumSpec, TensorAtom
from .sm120_jit_codegen import (
    _SCALAR_EPILOGUE_KINDS,
    EpilogueOp,
    Sm120CompiledKernel,
    Sm120JitCache,
    Sm120JitKernelSource,
    _build_jit_source,
    _collect_effective_epilogues,
    _emit_scalar_epilogue_stmts,
    get_default_sm120_jit_cache,
    normalize_epilogue_ops,
)
from .sm120_nvrtc_runtime import (
    FP8_FP4_CONVERT_HELPERS,
    FWHT64_HELPER,
    NVRTC_FP16_HELPERS,
    SM120_FULL_WARP_XOR_MASKS_DESC as _SM120_FULL_WARP_XOR_MASKS_DESC,
    SM120_QUAD_XOR_MASKS,
    TC_NVRTC_PRELUDE,
    cuda_codec_params_and_call_args,
    emit_smem_swizzle_fn,
    emit_warp_reduce_helper,
    emit_xor_reduce_stmts,
    extract_guard_bounds,
    fmt_f32,
    plan_sm120_cta_lut_preload,
    sanitize_ident,
)
from .tile_monoid_ir import (
    ContractNode,
    LayoutMorphism,
    MapCoordNode,
    ParetoTilePlan,
    TileMonoidProgram,
    _solve_sm120_warp_grid,
    resolve_canonical_epilogue,
)

_SUPPORTED_TC_EPILOGUES = _SCALAR_EPILOGUE_KINDS
_RAW_CTY_MAP = {"u8": "uint8_t", "i8": "int8_t", "u16": "uint16_t", "u32": "uint32_t", "bf16": "uint16_t", "f16": "uint16_t", "f32": "float"}

_NVFP4_MMA_HELPER = """\
__device__ __forceinline__ void mma_nvfp4_e2m1_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};\\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}
__device__ __forceinline__ uint32_t load_sf4_u32(
    const uint8_t* base, int32_t row, int32_t max_r, int32_t sf_cols, int32_t sf_c0, int32_t sf_end) {
    if (row >= max_r || sf_c0 >= sf_end) return 0U;
    const uint8_t* p = base + (int64_t)row * sf_cols + sf_c0;
    if (sf_c0 + 4 <= sf_end && ((reinterpret_cast<uintptr_t>(p) & 3ULL) == 0ULL)) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    uint32_t v = 0U;\n#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (sf_c0 + i < sf_end) v |= (static_cast<uint32_t>(p[i]) << (i * 8));
    }
    return v;
}
__device__ __forceinline__ uint8_t f32_to_ue4m3_rn(float x) {
    if (x <= 0.0f) return 0U;
    uint16_t pk;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\\n" : "=h"(pk) : "f"(x), "f"(0.0f));
    return static_cast<uint8_t>(pk & 0x7FU);
}
__device__ __forceinline__ float ue4m3_to_f32_u(uint8_t u) {
    uint32_t e = (static_cast<uint32_t>(u) >> 3) & 0xFU, m = static_cast<uint32_t>(u) & 7U;
    if (e == 0U) return static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(((e + 120U) << 23) | (m << 20));
}
__device__ __forceinline__ uint32_t pack_e2m1x8_f32(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t b0, b1, b2, b3;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }\\n" : "=r"(b0) : "f"(v0), "f"(v1));
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }\\n" : "=r"(b1) : "f"(v2), "f"(v3));
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }\\n" : "=r"(b2) : "f"(v4), "f"(v5));
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }\\n" : "=r"(b3) : "f"(v6), "f"(v7));
    return b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
#else
    float arr[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    uint32_t w = 0U;
    for (int j = 0; j < 8; ++j) {
        uint32_t s = (arr[j] < 0.0f) ? 8U : 0U;
        float a = fabsf(arr[j]);
        uint32_t c = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.0f);
        w |= ((s | c) << (j * 4));
    }
    return w;
#endif
}
"""


def _collect_epilogues(prog: TileMonoidProgram | None, epilogue_ops: Sequence[Any]) -> tuple[EpilogueOp, ...]:
    return _collect_effective_epilogues(prog, epilogue_ops, supported_kinds=_SUPPORTED_TC_EPILOGUES, emitter_label="TC")


def _emit_epilogue_fn(ep_ops: tuple[EpilogueOp, ...], *, res_is_bf16: bool) -> tuple[list[str], list[tuple[str, str, str]], list[str], str]:
    if not ep_ops:
        return [], [], [], ""
    stmts, extra_p, feats = _emit_scalar_epilogue_stmts("v", ep_ops, col_expr="col", out_idx_expr="out_idx", res_is_bf16=res_is_bf16, indent="    ")
    p_decls = "".join(f", {d}" for d, _, _ in extra_p)
    call_suf = "".join(f", {n}" for _, n, _ in extra_p)
    fn = [f"__device__ __forceinline__ float tc_apply_ep(float v, int32_t col, int64_t out_idx{p_decls}) {{", *stmts, "    return v;", "}"]
    return fn, extra_p, feats, call_suf


def _build_tc_source(
    *,
    kernel_name: str,
    helpers: list[str],
    body_lines: list[str],
    kernel_kind: str,
    monoid_kind: str,
    tile_config: tuple[tuple[str, Any], ...],
    epilogue_ops: tuple[EpilogueOp, ...],
    params: Sequence[tuple[str, str, str]],
    default_block: tuple[int, int, int],
    smem_bytes: int,
    features: Sequence[str],
    stage_role: str,
    output_param_names: tuple[str, ...],
    weight_param_names: tuple[str, ...],
) -> Sm120JitKernelSource:
    return _build_jit_source(
        kernel_name=kernel_name, helpers=helpers, body_lines=body_lines,
        program_kind=kernel_kind, monoid_kind=monoid_kind, epilogue_ops=epilogue_ops,
        params=params, default_block=default_block, smem_bytes=smem_bytes, features=features,
        tile_config=tile_config, stage_role=stage_role,
        output_param_names=output_param_names, weight_param_names=weight_param_names,
    )


def _resolve_out_bf16(prog: TileMonoidProgram | None, out_bf16: bool | None) -> bool:
    if out_bf16 is not None:
        return bool(out_bf16)
    return bool(prog is not None and prog.outputs and prog.outputs[0].primary_atom == TensorAtom.BF16)


def _resolve_act_codomain(prog: TileMonoidProgram | None, act_codomain: str | None) -> str:
    if act_codomain is not None:
        c = act_codomain.strip().lower()
    elif prog is not None and prog.inputs:
        c = {TensorAtom.FP8_E4M3: "fp8", TensorAtom.INT8_SYM: "i8", TensorAtom.NVFP4_E2M1: "nvfp4"}.get(prog.inputs[0].primary_atom, "bf16")
    else:
        c = "bf16"
    if c not in ("bf16", "i8", "fp8", "nvfp4", "mixed_bf16_nvfp4"):
        raise ValueError(f"Unsupported act_codomain={c!r}")
    return c


def _is_pure_nvfp4_micro(m: CodecMicroProgram | None) -> bool:
    return (
        m is not None and len(m.inputs) == 3
        and tuple(sp.name for sp in m.inputs) == ("data", "scale", "gscale")
        and any(getattr(op, "atom_kind", "") == "NVFP4" for op in m.ops)
        and not any(type(op).__name__ == "OrthoTransformOp" for op in m.ops)
    )


def _is_pure_bf16_micro(m: CodecMicroProgram | None) -> bool:
    return (
        m is not None and len(m.inputs) == 1
        and m.inputs[0].name == "data" and m.inputs[0].dtype in ("u16", "bf16")
        and any(getattr(op, "atom_kind", "") == "BF16" for op in m.ops)
        and not any(type(op).__name__ in ("OrthoTransformOp", "ScaleApplyOp", "CombineStrataOp") for op in m.ops)
    )


def _unwrap_for_fast_mma(expr: CodecExpr, *, skip_fwht: bool) -> CodecExpr:
    cur = expr.payload if isinstance(expr, WireCodecExpr) else expr
    while isinstance(cur, OrthoWrap) and skip_fwht:
        cur = cur.inner
    return cur


def _resolve_nvfp4_residual_strata(expr: CodecExpr, k_dim: int, *, skip_fwht: bool) -> tuple[CodecExpr, CodecExpr] | None:
    core = _unwrap_for_fast_mma(expr, skip_fwht=skip_fwht)
    if not isinstance(core, ResidualCode):
        return None
    m_base = lower_codec_expr(core.base, direction="decode", skip_fwht=skip_fwht)
    m_res = lower_codec_expr(core.residual, direction="decode", skip_fwht=skip_fwht)
    return (core.base, core.residual) if (_is_pure_nvfp4_micro(m_base) and _is_pure_nvfp4_micro(m_res) and (k_dim % 64) == 0) else None


def _resolve_nvfp4_sparse_outlier(expr: CodecExpr, *, skip_fwht: bool) -> tuple[int, str] | None:
    core = _unwrap_for_fast_mma(expr, skip_fwht=skip_fwht)
    if not isinstance(core, SparseOutlierSplit) or int(core.block_size) != 64 or int(core.k_outliers) <= 0:
        return None
    if not _is_pure_nvfp4_micro(lower_codec_expr(core.bulk, direction="decode", skip_fwht=skip_fwht)):
        return None
    sp_val = next((sp for sp in lower_codec_expr(expr, direction="decode", skip_fwht=skip_fwht).inputs if sp.role == "sparse_val"), None)
    if sp_val is None or sp_val.dtype not in ("bf16", "f32", "fp8", "u8", "u16"):
        return None
    return (int(core.k_outliers), "bf16" if sp_val.dtype in ("bf16", "u16") else ("fp8" if sp_val.dtype in ("fp8", "u8") else "f32"))


def _resolve_trans(prog: TileMonoidProgram | None) -> tuple[bool, bool]:
    if prog is None:
        return False, True
    m = dict(prog.metadata)
    return bool(m.get("trans_a", False)), bool(m.get("trans_b", True))


def _resolve_plan(prog: TileMonoidProgram | None, plan: ParetoTilePlan | None) -> ParetoTilePlan:
    eff = plan if plan is not None else (prog.selected_plan if prog is not None else None)
    if eff is None:
        raise ValueError("SM120 TC lowering requires a solved ParetoTilePlan operand; refusing silent default synthesis")
    return eff


def _build_smem_layout(
    rows: int, cols: int, elem_bytes: int, *, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
) -> LayoutMorphism:
    """Construct SMEM LayoutMorphism purely arithmetically from a solved ParetoTilePlan."""
    if plan is None and (swizzle_bits is None or swizzle_base is None or swizzle_shift is None):
        raise ValueError("_build_smem_layout requires a solved ParetoTilePlan or explicit (swizzle_bits, swizzle_base, swizzle_shift) operands")
    row_bytes = int(cols) * int(elem_bytes)
    sbase = int(swizzle_base) if swizzle_base is not None else int(plan.swizzle_base)  # type: ignore[union-attr]
    p_shift = int(swizzle_shift) if swizzle_shift is not None else int(plan.swizzle_shift)  # type: ignore[union-attr]
    if row_bytes < (1 << sbase) or (row_bytes & (row_bytes - 1)) != 0:
        return LayoutMorphism((int(rows), int(cols)), (int(cols), 1), int(elem_bytes), 0, sbase, p_shift)
    row_log2 = int(round(math.log2(row_bytes)))
    max_col_bits = max(0, row_log2 - sbase)
    raw_bits = int(swizzle_bits) if swizzle_bits is not None else int(plan.swizzle_bits)  # type: ignore[union-attr]
    eff_bits = min(max(0, raw_bits), max_col_bits)
    if swizzle_shift is not None:
        eff_shift = int(swizzle_shift)
    elif eff_bits <= 0:
        eff_shift = max(row_log2, p_shift)
    elif eff_bits < raw_bits and row_log2 == sbase + 2:
        eff_shift = row_log2 + 1
    else:
        eff_shift = row_log2 if row_log2 != p_shift else p_shift
    return LayoutMorphism((int(rows), int(cols)), (int(cols), 1), int(elem_bytes), eff_bits, sbase, eff_shift)


def _warp_layout(
    bm: int, bn: int, num_subgroups: int | None = None, warp_grid: tuple[int, int] = (0, 0),
) -> tuple[int, int, int, int, int, int]:
    wg_m, wg_n = int(warp_grid[0]), int(warp_grid[1])
    if (wg_m, wg_n) != (0, 0):
        wm, wn = wg_m, wg_n
        if wm <= 0 or wn <= 0:
            raise ValueError(f"warp_grid dimensions must be positive, got {warp_grid!r}")
        if num_subgroups is not None and wm * wn != int(num_subgroups):
            raise ValueError(f"Solved warp_grid={warp_grid!r} disagrees with num_subgroups={int(num_subgroups)}")
    elif num_subgroups is None:
        wm, wn = (4, 2) if (bm >= 128 and bn >= 128) else ((4, 1) if bm >= 128 else (2, 2))
    else:
        nsg = int(num_subgroups)
        if nsg <= 0:
            raise ValueError(f"num_subgroups must be positive, got {nsg}")
        solved_wg = _solve_sm120_warp_grid(bm, bn, nsg)
        if solved_wg is None:
            raise ValueError(f"No valid SM120 TC warp layout for bm={bm}, bn={bn}, num_subgroups={nsg}")
        wm, wn = solved_wg
    tm, tn = bm // wm // 16, bn // wn // 8
    if tm <= 0 or tn <= 0 or wm * 16 * tm != bm or wn * 8 * tn != bn:
        raise ValueError(f"Invalid SM120 TC warp layout ({wm}x{wn}) for tile {bm}x{bn}")
    return wm, wn, wm * wn, wm * wn * 32, tm, tn


# ---- 1. Shared TC GEMM Building Blocks ----


def _emit_tc_gemm_lut_preload(
    micro: CodecMicroProgram, prefix: str, *, smem_base_expr: str, threads: int, budget_bytes: int | None,
) -> tuple[list[str], dict[str, str], int, list[str]]:
    return plan_sm120_cta_lut_preload(micro, prefix, smem_base_expr=smem_base_expr, threads=threads, lut_budget_bytes=budget_bytes)


def _emit_tc_gemm_cp_async_stage(
    *,
    smem_ptr: str,
    total_v4: int,
    row_v4: int,
    threads: int,
    row_base: str,
    row_lim: str,
    k_off_expr: str,
    k_lim_expr: str,
    epv: int,
    elem_bytes: int,
    g_ptr_expr: str,
    fast_flag: str | None,
    swz_fn: str,
    is_nvfp4: bool = False,
    zero_only_fallback: bool = False,
    zfill_ptr: str = "",
    indent: str = "        ",
) -> list[str]:
    """Emit cooperative 16B ``cp.async`` tile loader (BF16 / FP8 / NVFP4)."""
    k_mask = epv - 1
    cond = f"{fast_flag} && gr < {row_lim} && gc + {k_mask} < {k_lim_expr}" if fast_flag else f"gr < {row_lim} && gc + {k_mask} < {k_lim_expr}"
    if zero_only_fallback:
        fb = [f"{indent}    else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), {zfill_ptr}, 0);"]
        fast_line = [f"{indent}    if ({cond}) cp_async_16B(dst_p, {g_ptr_expr});"]
    else:
        vb_expr = f"min(16, ({k_lim_expr} - gc) >> 1)" if is_nvfp4 else f"min(16, ({k_lim_expr} - gc) * {elem_bytes})"
        fast_line = [f"{indent}    if ({cond}) {{", f"{indent}        cp_async_16B(dst_p, {g_ptr_expr});"]
        fb = [
            f"{indent}    }} else {{",
            f"{indent}        int vb = (gr < {row_lim} && gc < {k_lim_expr}) ? {vb_expr} : 0;",
            f"{indent}        cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), {g_ptr_expr}, vb);",
            f"{indent}    }}",
        ]
    return [
        f"{indent}#pragma unroll",
        f"{indent}for (int idx = tid; idx < {total_v4}; idx += {threads}) {{",
        f"{indent}    const int r = idx / {row_v4}, c16 = idx - r * {row_v4}, gr = {row_base} + r, gc = {k_off_expr} + c16 * {epv};",
        f"{indent}    u128_t* dst_p = {smem_ptr} + r * {row_v4} + {swz_fn}(r, c16);",
        *fast_line,
        *fb,
        f"{indent}}}",
    ]


def _emit_tc_gemm_nvfp4_sf_stage(
    *,
    dst_sf: str,
    src_sf_expr: str,
    rows: int,
    threads: int,
    row_base: str,
    row_lim: str,
    sf_cols_expr: str,
    sf_c0_expr: str,
    k_per_stage: int,
    indent: str = "        ",
) -> list[str]:
    return [
        f"{indent}for (int r = tid; r < {rows}; r += {threads}) for (int ks = 0; ks < {k_per_stage}; ++ks) "
        f"{dst_sf}[r * {k_per_stage} + ks] = load_sf4_u32({src_sf_expr}, {row_base} + r, {row_lim}, {sf_cols_expr}, ({sf_c0_expr}) + ks * 4, {sf_cols_expr});"
    ]


def _emit_tc_gemm_bf16_to_nvfp4_a_stage(
    *, total_v4: int, row_v4: int, threads: int, k_per_stage: int, swz_fn: str, indent: str = "        ",
) -> list[str]:
    """Emit cooperative online BF16 -> NVFP4 E2M1 + UE4M3 scale quantization into ``sA`` / ``sSFA``."""
    return [
        f"{indent}for (int hr = tid; hr < {total_v4}; hr += {threads}) {{",
        f"{indent}    const int r = hr / {row_v4}, c16 = hr - r * {row_v4}, gr = bm0 + r, gc = k_off + c16 * 32;",
        f"{indent}    uint32_t pk_w[4] = {{0U, 0U, 0U, 0U}}; uint8_t sf_pair[2] = {{0U, 0U}};",
        f"{indent}    if (gr < M && gc < K) {{",
        f"{indent}        const uint16_t* a_row_p = A + a_batch + (int64_t)gr * K + gc;",
        f"{indent}        #pragma unroll",
        f"{indent}        for (int sb = 0; sb < 2; ++sb) {{",
        f"{indent}            float vals[16]; float amax = 0.0f;",
        f"{indent}            if (fast_a && gc + sb * 16 + 15 < K) {{",
        f"{indent}                const uint4 v0 = reinterpret_cast<const uint4*>(a_row_p + sb * 16)[0];",
        f"{indent}                const uint4 v1 = reinterpret_cast<const uint4*>(a_row_p + sb * 16)[1];",
        f"{indent}                vals[0]=__uint_as_float(v0.x<<16U); vals[1]=__uint_as_float(v0.x&0xFFFF0000U);",
        f"{indent}                vals[2]=__uint_as_float(v0.y<<16U); vals[3]=__uint_as_float(v0.y&0xFFFF0000U);",
        f"{indent}                vals[4]=__uint_as_float(v0.z<<16U); vals[5]=__uint_as_float(v0.z&0xFFFF0000U);",
        f"{indent}                vals[6]=__uint_as_float(v0.w<<16U); vals[7]=__uint_as_float(v0.w&0xFFFF0000U);",
        f"{indent}                vals[8]=__uint_as_float(v1.x<<16U); vals[9]=__uint_as_float(v1.x&0xFFFF0000U);",
        f"{indent}                vals[10]=__uint_as_float(v1.y<<16U); vals[11]=__uint_as_float(v1.y&0xFFFF0000U);",
        f"{indent}                vals[12]=__uint_as_float(v1.z<<16U); vals[13]=__uint_as_float(v1.z&0xFFFF0000U);",
        f"{indent}                vals[14]=__uint_as_float(v1.w<<16U); vals[15]=__uint_as_float(v1.w&0xFFFF0000U);",
        f"{indent}            }} else {{",
        f"{indent}                #pragma unroll\n{indent}                for (int j = 0; j < 16; ++j) vals[j] = (gc + sb * 16 + j < K) ? bf16_to_f32(a_row_p[sb * 16 + j]) : 0.0f;",
        f"{indent}            }}",
        f"{indent}            #pragma unroll\n{indent}            for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(vals[j]));",
        f"{indent}            uint8_t sfu = f32_to_ue4m3_rn(amax * (1.0f / 6.0f)); sf_pair[sb] = sfu;",
        f"{indent}            float inv_s = (sfu != 0U) ? (1.0f / ue4m3_to_f32_u(sfu)) : 0.0f;",
        f"{indent}            pk_w[sb * 2] = pack_e2m1x8_f32(vals[0]*inv_s, vals[1]*inv_s, vals[2]*inv_s, vals[3]*inv_s, vals[4]*inv_s, vals[5]*inv_s, vals[6]*inv_s, vals[7]*inv_s);",
        f"{indent}            pk_w[sb * 2 + 1] = pack_e2m1x8_f32(vals[8]*inv_s, vals[9]*inv_s, vals[10]*inv_s, vals[11]*inv_s, vals[12]*inv_s, vals[13]*inv_s, vals[14]*inv_s, vals[15]*inv_s);",
        f"{indent}        }}",
        f"{indent}    }}",
        f"{indent}    u128_t* dst_p = sA + r * {row_v4} + {swz_fn}(r, c16);",
        f"{indent}    u128_t pk16 = {{pk_w[0], pk_w[1], pk_w[2], pk_w[3]}}; *dst_p = pk16;",
        f"{indent}    reinterpret_cast<uint16_t*>(sSFA + r * {k_per_stage})[c16] = static_cast<uint16_t>(sf_pair[0]) | (static_cast<uint16_t>(sf_pair[1]) << 8);",
        f"{indent}}}",
    ]


def _emit_tc_gemm_cta_prologue(
    *, bm: int, bn: int, wn: int, split_k: int, bk: int | None = None, smem_decls: Sequence[str] = (),
) -> list[str]:
    batch_lines = (
        [
            "    const int32_t b = blockIdx.z / split_k, sp = blockIdx.z % split_k;",
            *([
                f"    const int32_t total_kt = (K + {bk} - 1) / {bk};",
                "    const int32_t kt_per = (total_kt + split_k - 1) / split_k;",
                "    const int32_t kt_start = sp * kt_per, kt_end = min(total_kt, kt_start + kt_per);",
            ] if bk is not None else []),
        ]
        if split_k > 1 else [
            "    const int32_t b = blockIdx.z;",
            *([f"    const int32_t kt_start = 0, kt_end = (K + {bk} - 1) / {bk};"] if bk is not None else []),
        ]
    )
    return [
        "    extern __shared__ u128_t smem[];",
        *smem_decls,
        "    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;",
        "    const int32_t gid = lane >> 2, tid4 = lane & 3;",
        f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn};",
        f"    const int32_t g_m = (M + {bm} - 1) / {bm}, g_n = (N + {bn} - 1) / {bn};",
        "    const int32_t lin_cta = blockIdx.y * g_n + blockIdx.x, swz_w = 8;",
        "    const int32_t grp_sz = g_m * swz_w, grp_id = lin_cta / grp_sz, rem_cta = lin_cta % grp_sz;",
        "    const int32_t first_n = grp_id * swz_w, cur_w = min(swz_w, g_n - first_n);",
        f"    const int32_t bm0 = (rem_cta / cur_w) * {bm}, bn0 = (first_n + (rem_cta % cur_w)) * {bn};",
        *batch_lines,
        "    if (b >= B) return;",
    ]


def _emit_tc_gemm_acc_zero(tm: int, tn: int) -> list[str]:
    return [
        f"    float acc[{tm}][{tn}][4];",
        f"    #pragma unroll\n    for (int i = 0; i < {tm}; ++i) for (int j = 0; j < {tn}; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;",
    ]


def _emit_tc_gemm_epilogue_store(
    *, tm: int, tn: int, eff_out_bf16: bool, eff_eps: tuple[EpilogueOp, ...], ep_call: str, split_k: int, scale_mul: str = "",
) -> list[str]:
    o_base = "((int64_t)b * split_k + sp) * M * N" if split_k > 1 else "(int64_t)b * M * N"
    def _st(c_var: str, i_var: str) -> str:
        e = f"tc_apply_ep(v, {c_var}, {i_var}{ep_call})" if eff_eps else "v"
        return f"f32_to_bf16_rn({e})" if eff_out_bf16 else e
    return [
        f"    const int64_t o_base = {o_base};",
        "    const int32_t g_id = lane >> 2, t_id = (lane & 3) << 1;",
        f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
        f"        int r0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_id, r1 = r0 + 8;",
        f"        int c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
        f"        if (r0 < M && c0 < N) {{ int64_t i0 = o_base + (int64_t)r0 * N + c0; float v = acc[mi][ni][0]{scale_mul}; O[i0] = {_st('c0', 'i0')}; }}",
        f"        if (r0 < M && c1 < N) {{ int64_t i1 = o_base + (int64_t)r0 * N + c1; float v = acc[mi][ni][1]{scale_mul}; O[i1] = {_st('c1', 'i1')}; }}",
        f"        if (r1 < M && c0 < N) {{ int64_t i2 = o_base + (int64_t)r1 * N + c0; float v = acc[mi][ni][2]{scale_mul}; O[i2] = {_st('c0', 'i2')}; }}",
        f"        if (r1 < M && c1 < N) {{ int64_t i3 = o_base + (int64_t)r1 * N + c1; float v = acc[mi][ni][3]{scale_mul}; O[i3] = {_st('c1', 'i3')}; }}",
        "    }",
    ]


def _emit_mma_inner_loop(
    *, tm: int, tn: int, k_per_stage: int, row_v4: int, swz_fn: str, mma_fn: str,
    mma_k_v4: int = 2, is_nvfp4_sf: bool = False, indent: str = "        ",
) -> list[str]:
    lines = [
        f"{indent}#pragma unroll",
        f"{indent}for (int kk = 0; kk < {k_per_stage}; ++kk) {{",
        f"{indent}    uint32_t ra[{tm}][4];",
        *([f"{indent}    uint32_t sfa[{tm}];"] if is_nvfp4_sf else []),
        f"{indent}    #pragma unroll",
        f"{indent}    for (int mi = 0; mi < {tm}; ++mi) {{",
        f"{indent}        int ar = wm_id * {tm * 16} + mi * 16 + (lane & 15), ac16 = kk * {mma_k_v4} + ((lane >> 4) & 1);",
        f"{indent}        ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], sA + ar * {row_v4} + {swz_fn}(ar, ac16));",
        *([f"{indent}        sfa[mi] = sSFA[(wm_id * {tm * 16} + mi * 16 + gid + (tid4 & 1) * 8) * {k_per_stage} + kk];"] if is_nvfp4_sf else []),
        f"{indent}    }}",
    ]
    if tn % 2 == 0 and tn >= 2:
        lines.extend([
            f"{indent}    #pragma unroll",
            f"{indent}    for (int np = 0; np < {tn // 2}; ++np) {{",
            f"{indent}        int br = wn_id * {tn * 8} + np * 16 + ((lane & 7) | ((lane & 16) >> 1)), bc16 = kk * {mma_k_v4} + ((lane >> 3) & 1);",
            f"{indent}        uint32_t b0, b1, b2, b3; ldmatrix_x4(b0, b1, b2, b3, sB + br * {row_v4} + {swz_fn}(br, bc16));",
            *([
                f"{indent}        uint32_t sfb0 = sSFB[(wn_id * {tn * 8} + np * 16 + gid) * {k_per_stage} + kk];",
                f"{indent}        uint32_t sfb1 = sSFB[(wn_id * {tn * 8} + np * 16 + 8 + gid) * {k_per_stage} + kk];",
            ] if is_nvfp4_sf else []),
            f"{indent}        #pragma unroll",
            f"{indent}        for (int mi = 0; mi < {tm}; ++mi) {{",
            (
                f"{indent}            {mma_fn}(acc[mi][np * 2][0], acc[mi][np * 2][1], acc[mi][np * 2][2], acc[mi][np * 2][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1, sfa[mi], sfb0);"
                if is_nvfp4_sf else
                f"{indent}            {mma_fn}(acc[mi][np * 2][0], acc[mi][np * 2][1], acc[mi][np * 2][2], acc[mi][np * 2][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);"
            ),
            (
                f"{indent}            {mma_fn}(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3, sfa[mi], sfb1);"
                if is_nvfp4_sf else
                f"{indent}            {mma_fn}(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);"
            ),
            f"{indent}        }}",
            f"{indent}    }}",
        ])
    else:
        lines.extend([
            f"{indent}    uint32_t rb[{tn}][2];",
            *([f"{indent}    uint32_t sfb[{tn}];"] if is_nvfp4_sf else []),
            f"{indent}    #pragma unroll",
            f"{indent}    for (int ni = 0; ni < {tn}; ++ni) {{",
            f"{indent}        int br = wn_id * {tn * 8} + ni * 8 + (lane & 7), bc16 = kk * {mma_k_v4} + ((lane >> 3) & 1);",
            f"{indent}        uint32_t t2, t3; ldmatrix_x4(rb[ni][0], rb[ni][1], t2, t3, sB + br * {row_v4} + {swz_fn}(br, bc16));",
            *([f"{indent}        sfb[ni] = sSFB[(wn_id * {tn * 8} + ni * 8 + gid) * {k_per_stage} + kk];"] if is_nvfp4_sf else []),
            f"{indent}    }}",
            f"{indent}    #pragma unroll",
            f"{indent}    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni)",
            (
                f"{indent}        {mma_fn}(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[ni][0], rb[ni][1], sfa[mi], sfb[ni]);"
                if is_nvfp4_sf else
                f"{indent}        {mma_fn}(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[ni][0], rb[ni][1]);"
            ),
        ])
    lines.append(f"{indent}}}")
    return lines


def _emit_stratum_pipeline(
    *,
    stages: int,
    split_k: int,
    sk_tot_expr: str,
    stg_v4: int,
    sa_v4: int,
    sb_v4: int,
    bm: int,
    kps: int,
    k_off_expr: str,
    ld_body: list[str],
    mma_lines: list[str],
    is_nvfp4_sf: bool = False,
    use_raw_b: bool = False,
    post_wait_unpack: list[str] | None = None,
    post_mma_decode: list[str] | None = None,
) -> list[str]:
    """Emit multi-stage ``cp.async`` prologue + main loop for a single stratum."""
    wait_line = ["            cp_async_wait<0>();"] if stages == 2 else [f"            if (step + {stages - 1} < n_kt) {{ cp_async_wait<{stages - 2}>(); }} else {{ cp_async_wait<0>(); }}"]
    sf_ld = [f"            uint32_t* sSFA = reinterpret_cast<uint32_t*>(sB + {sb_v4}); uint32_t* sSFB = sSFA + {bm * kps};"] if is_nvfp4_sf else []
    sf_use = [f"            const uint32_t* sSFA = reinterpret_cast<const uint32_t*>(sB + {sb_v4}); const uint32_t* sSFB = sSFA + {bm * kps};"] if is_nvfp4_sf else []
    sb_sym = "sB_raw" if use_raw_b else "sB"
    kt_lines = (
        ["        const int32_t sk_per = (sk_tot + split_k - 1) / split_k, kt0 = sp * sk_per, kt1 = min(sk_tot, kt0 + sk_per);"]
        if split_k > 1 else ["        const int32_t kt0 = 0, kt1 = sk_tot;"]
    )
    use_stage = (
        [
            f"            const u128_t* sA = smem + (step % {stages}) * {stg_v4}; const u128_t* sB_raw = sA + {sa_v4};",
            "            u128_t* sB = sB_scratch; const int32_t k_tile = kt0 + step;",
            *(post_wait_unpack or []),
            "            __syncthreads();",
        ]
        if use_raw_b else [f"            const u128_t* sA = smem + (step % {stages}) * {stg_v4}; const u128_t* sB = sA + {sa_v4};", *sf_use]
    )
    return [
        f"        const int32_t sk_tot = {sk_tot_expr};",
        *kt_lines,
        "        const int32_t n_kt = kt1 - kt0;",
        "        auto ld_stg = [&](int stg, int k_tile) {",
        f"            const int32_t k_off = {k_off_expr};",
        f"            u128_t* sA = smem + stg * {stg_v4}; u128_t* {sb_sym} = sA + {sa_v4};",
        *sf_ld,
        *ld_body,
        "        };",
        f"        for (int p_i = 0; p_i < {stages - 1}; ++p_i) if (p_i < n_kt) ld_stg(p_i, kt0 + p_i);",
        "        for (int step = 0; step < n_kt; ++step) {",
        *wait_line,
        "            __syncthreads();",
        f"            const int pf = step + {stages - 1};",
        f"            if (pf < n_kt) ld_stg(pf % {stages}, kt0 + pf);",
        *use_stage,
        *mma_lines,
        *(post_mma_decode or []),
        "        }",
        "        cp_async_wait<0>(); __syncthreads();",
    ]


# ---- 2. Multi-Stratum, K-Axis BlockSplitSum & Parametric TC GEMM ----


def _emit_multi_stratum_tc_gemm(
    prog: TileMonoidProgram, *, b_strata: tuple[StratumSpec, ...], bm: int, bn: int, bk: int, stages: int,
    split_k: int, out_bf16: bool | None, epilogue_ops: Sequence[Any], skip_fwht: bool, block_scale_ptx: bool,
    kernel_name: str | None, act_codomain: str | None = None, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
) -> Sm120JitKernelSource:
    """Emit ONE fused SM120 TC GEMM iterating all BlockSplit strata into ONE FP32 acc tile."""
    eff_plan = _resolve_plan(prog, plan)
    eff_bk = int(eff_plan.bk) if (eff_plan is not None and bk <= 0) else int(bk)
    eff_act = _resolve_act_codomain(prog, act_codomain)
    a_strata = tuple(prog.inputs[0].domain.strata) if (prog.inputs and prog.inputs[0].domain is not None) else ()
    eff_out_bf16 = False if split_k > 1 else _resolve_out_bf16(prog, out_bf16)
    trans_a, trans_b = _resolve_trans(prog)
    eff_eps = () if split_k > 1 else _collect_epilogues(prog, epilogue_ops)
    ep_fn, ep_params, ep_feats, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=eff_out_bf16)
    wm, wn, total_warps, threads, tm, tn = _warp_layout(
        bm, bn, num_subgroups=int(eff_plan.num_subgroups) if eff_plan is not None else None,
        warp_grid=eff_plan.warp_grid if eff_plan is not None else (0, 0),
    )
    o_ty = "uint16_t" if eff_out_bf16 else "float"
    kname = sanitize_ident(kernel_name or f"sm120_tc_ms_{prog.name}_{bm}x{bn}_s{stages}{'_sk' + str(split_k) if split_k > 1 else ''}")

    helpers: list[str] = [TC_NVRTC_PRELUDE, NVRTC_FP16_HELPERS, FP8_FP4_CONVERT_HELPERS]
    need_nv4, need_fwht = False, False
    params: list[tuple[str, str, str]] = []
    stratum_blocks: list[list[str]] = []
    stratum_feats: list[str] = ["multi_stratum", f"strata={len(b_strata)}", f"act:{eff_act}"]
    max_stage_v4, lut_total = 0, 0
    lut_budget_total = int(eff_plan.lut_sram_bytes) if eff_plan is not None else None
    lut_preload_lines: list[str] = []
    lut_decls: list[str] = []
    swz_emitted: dict[int, str] = {}

    def _get_swz(row_bytes: int) -> str:
        if row_bytes not in swz_emitted:
            fn_nm = f"tc_ms_swz_{row_bytes}"
            src_s, _ = emit_smem_swizzle_fn(fn_nm, _build_smem_layout(max(bm, bn), row_bytes, 1, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift))
            helpers.append(src_s)
            swz_emitted[row_bytes] = fn_nm
        return swz_emitted[row_bytes]

    act_ov = {"bf16": TensorAtom.BF16, "fp8": TensorAtom.FP8_E4M3, "i8": TensorAtom.INT8_SYM, "nvfp4": TensorAtom.NVFP4_E2M1}.get(eff_act) if act_codomain is not None else None
    for s_idx, b_s in enumerate(b_strata):
        a_s = a_strata[s_idx] if s_idx < len(a_strata) else (a_strata[0] if a_strata else StratumSpec(b_s.col_start, b_s.col_extent, act_ov or TensorAtom.BF16))
        a_atom = act_ov if (act_ov is not None and len(a_strata) <= 1) else a_s.atom
        b_atom, k_sym = b_s.atom, f"K_s{s_idx}"
        stratum_feats.append(f"s{s_idx}:{a_atom.name.lower()}x{b_atom.name.lower()}")
        if b_atom == TensorAtom.ZERO or b_s.col_extent <= 0:
            continue

        is_nv4 = b_atom == TensorAtom.NVFP4_E2M1 and a_atom == TensorAtom.NVFP4_E2M1 and block_scale_ptx
        is_fp8 = b_atom == TensorAtom.FP8_E4M3 and a_atom == TensorAtom.FP8_E4M3 and b_s.codec_expr is None
        is_bf16 = b_atom == TensorAtom.BF16 and a_atom == TensorAtom.BF16 and b_s.codec_expr is None

        if is_nv4 or is_bf16 or is_fp8:
            if is_nv4:
                need_nv4 = True
                if eff_bk not in (64, 128):
                    raise ValueError(f"NVFP4 multi-stratum TC GEMM requires bk in {{64, 128}}, got {eff_bk}")
                s_bk, mma_k, eb, epv, mma_fn, el_ty = eff_bk, 64, 1, 32, "mma_nvfp4_e2m1_m16n8k64", "uint8_t"
                row_bytes = s_bk // 2
            else:
                eb, mma_k = (1, 32) if is_fp8 else (2, 16)
                if eff_bk < mma_k or (eff_bk % mma_k) != 0:
                    raise ValueError(f"{'FP8' if is_fp8 else 'BF16'} multi-stratum TC GEMM requires bk >= {mma_k} and multiple of {mma_k}, got {eff_bk}")
                s_bk = 64 if eff_bk > 64 else eff_bk
                epv, mma_fn, el_ty = 16 // eb, ("mma_fp8_e4m3_m16n8k32" if is_fp8 else "mma_bf16_m16n8k16"), ("uint8_t" if is_fp8 else "uint16_t")
                row_bytes = s_bk * eb
            kps, rv4, swz_fn = s_bk // mma_k, row_bytes // 16, _get_swz(row_bytes)
            sa_v4, sb_v4 = bm * rv4, bn * rv4
            sf_v4 = ((bm + bn) * kps * 4 + 15) // 16 if is_nv4 else 0
            stg_v4 = sa_v4 + sb_v4 + sf_v4
            max_stage_v4 = max(max_stage_v4, stg_v4)
            params.extend([(f"const {el_ty}* __restrict__ A_s{s_idx}", f"A_s{s_idx}", "ptr"), (f"const {el_ty}* __restrict__ B_s{s_idx}", f"B_s{s_idx}", "ptr")])
            if is_nv4:
                params.extend([(f"const uint8_t* __restrict__ sA_s{s_idx}", f"sA_s{s_idx}", "ptr"), (f"const uint8_t* __restrict__ sB_s{s_idx}", f"sB_s{s_idx}", "ptr")])
            mma_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=kps, row_v4=rv4, swz_fn=swz_fn, mma_fn=mma_fn, is_nvfp4_sf=is_nv4, indent="            ")
            g_a = f"A_s{s_idx} + ab + (int64_t)gr * k_half + (gc >> 1)" if is_nv4 else f"A_s{s_idx} + ab + (int64_t)gr * {k_sym} + gc"
            g_b = f"B_s{s_idx} + bb + (int64_t)gr * k_half + (gc >> 1)" if is_nv4 else f"B_s{s_idx} + bb + (int64_t)gr * {k_sym} + gc"
            ld_body = [
                *_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=sa_v4, row_v4=rv4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr=k_sym, epv=epv, elem_bytes=eb, g_ptr_expr=g_a, fast_flag="fa", swz_fn=swz_fn, is_nvfp4=is_nv4, indent="            "),
                *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=sb_v4, row_v4=rv4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr=k_sym, epv=epv, elem_bytes=eb, g_ptr_expr=g_b, fast_flag="fb", swz_fn=swz_fn, is_nvfp4=is_nv4, indent="            "),
                *(
                    [
                        *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFA", src_sf_expr=f"sA_s{s_idx} + sab", rows=bm, threads=threads, row_base="bm0", row_lim="M", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=kps, indent="            "),
                        *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFB", src_sf_expr=f"sB_s{s_idx} + sbb", rows=bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=kps, indent="            "),
                    ] if is_nv4 else []
                ),
                "            cp_async_commit();",
            ]
            ptr_guard = f"{k_sym} > 0 && A_s{s_idx} != nullptr && B_s{s_idx} != nullptr" + (f" && sA_s{s_idx} != nullptr && sB_s{s_idx} != nullptr" if is_nv4 else "")
            pre_lines = (
                [
                    f"        const int32_t k_half = {k_sym} >> 1, sf_cols = {k_sym} >> 4;",
                    "        const int64_t ab = (int64_t)b * M * k_half, bb = (int64_t)b * N * k_half, sab = (int64_t)b * M * sf_cols, sbb = (int64_t)b * N * sf_cols;",
                    f"        const bool fa = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(A_s{s_idx} + ab) & 15ULL) == 0ULL);",
                    f"        const bool fb = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(B_s{s_idx} + bb) & 15ULL) == 0ULL);",
                ] if is_nv4 else [
                    f"        const int64_t ab = (int64_t)b * M * {k_sym}, bb = (int64_t)b * N * {k_sym};",
                    f"        const bool fa = (({k_sym} & {epv - 1}) == 0) && ((reinterpret_cast<uintptr_t>(A_s{s_idx} + ab) & 15ULL) == 0ULL);",
                    f"        const bool fb = (({k_sym} & {epv - 1}) == 0) && ((reinterpret_cast<uintptr_t>(B_s{s_idx} + bb) & 15ULL) == 0ULL);",
                ]
            )
            stratum_blocks.append([
                f"    if ({ptr_guard}) {{",
                *pre_lines,
                *_emit_stratum_pipeline(stages=stages, split_k=split_k, sk_tot_expr=f"({k_sym} + {s_bk} - 1) / {s_bk}", stg_v4=stg_v4, sa_v4=sa_v4, sb_v4=sb_v4, bm=bm, kps=kps, k_off_expr=f"k_tile * {s_bk}", ld_body=ld_body, mma_lines=mma_lines, is_nvfp4_sf=is_nv4),
                "    }",
            ])
            stratum_feats.append(f"mma:{mma_fn}")
        else:
            need_fwht = True
            ce = b_s.codec_expr if b_s.codec_expr is not None else MixedTensorDomain.uniform(b_s.col_extent, b_atom, basis=b_s.basis).to_codec_expr()
            s_micro = lower_codec_expr(ce, direction="decode", skip_fwht=skip_fwht)
            s_dec_fn = sanitize_ident(f"{kname}_dec_s{s_idx}")
            helpers.append(emit_codec_cuda(s_micro, s_dec_fn))
            if eff_bk not in (64, 128):
                raise ValueError(f"Codec multi-stratum TC GEMM requires bk in {{64, 128}}, got {eff_bk}")
            kps, rv4, swz_fn = 4, 8, _get_swz(128)
            sa_v4, sb_v4 = bm * rv4, bn * rv4
            stg_v4 = sa_v4 + sb_v4
            max_stage_v4 = max(max_stage_v4, stg_v4)
            l_var = f"s_lut_s{s_idx}"
            l_lines, ptr_ov, l_smem, l_feats = _emit_tc_gemm_lut_preload(s_micro, f"w_s{s_idx}_", smem_base_expr=l_var, threads=threads, budget_bytes=max(0, lut_budget_total - lut_total) if lut_budget_total is not None else None)
            if l_smem:
                lut_decls.append(f"    u128_t* {l_var} = s_lut_root + {lut_total // 16};")
                lut_preload_lines.extend(l_lines)
                lut_total += l_smem
                stratum_feats.extend(l_feats)
            w_p, w_call = cuda_codec_params_and_call_args(s_micro, f"w_s{s_idx}_", "(int64_t)n_row * sk_tot + k_tile", "k_tile", ptr_overrides=ptr_ov)
            params.extend([(f"const uint16_t* __restrict__ A_s{s_idx}", f"A_s{s_idx}", "ptr"), *w_p])
            b_call_str = ", ".join(w_call)
            mma_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=kps, row_v4=rv4, swz_fn=swz_fn, mma_fn="mma_bf16_m16n8k16", indent="            ")
            ld_a = [
                *_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=sa_v4, row_v4=rv4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr=k_sym, epv=8, elem_bytes=2, g_ptr_expr=f"A_s{s_idx} + ab + (int64_t)gr * {k_sym} + gc", fast_flag="fa", swz_fn=swz_fn, indent="            "),
                "            cp_async_commit();",
            ]
            ld_b_fn = [
                "        auto ld_b = [&](u128_t* sB, int k_tile) {",
                f"            for (int r = wid; r < {bn}; r += {total_warps}) {{",
                f"                int n_row = bn0 + r; float w0 = 0.0f, w1 = 0.0f; if (n_row < N) {s_dec_fn}({b_call_str}, lane, w0, w1);",
                f"                reinterpret_cast<uint32_t*>(sB + r * {rv4} + {swz_fn}(r, (lane << 1) >> 3))[lane & 3] = pack_bf16x2(w0, w1);",
                "            }",
                "        };",
            ]
            stratum_blocks.append([
                f"    if ({k_sym} > 0 && A_s{s_idx} != nullptr) {{",
                f"        const int32_t sk_tot = ({k_sym} + 63) / 64;",
                *(["        const int32_t sk_per = (sk_tot + split_k - 1) / split_k, kt0 = sp * sk_per, kt1 = min(sk_tot, kt0 + sk_per);"] if split_k > 1 else ["        const int32_t kt0 = 0, kt1 = sk_tot;"]),
                f"        const int32_t n_kt = kt1 - kt0; const int64_t ab = (int64_t)b * M * {k_sym};",
                f"        const bool fa = (({k_sym} & 7) == 0) && ((reinterpret_cast<uintptr_t>(A_s{s_idx} + ab) & 15ULL) == 0ULL);",
                "        auto ld_a = [&](u128_t* sA, int k_off) {", *ld_a, "        };",
                *ld_b_fn,
                f"        for (int p_i = 0; p_i < {stages - 1}; ++p_i) if (p_i < n_kt) {{ u128_t* sA = smem + p_i * {stg_v4}; ld_a(sA, (kt0 + p_i) * 64); ld_b(sA + {sa_v4}, kt0 + p_i); }}",
                "        for (int step = 0; step < n_kt; ++step) {",
                *(["            cp_async_wait<0>();"] if stages == 2 else [f"            if (step + {stages - 1} < n_kt) {{ cp_async_wait<{stages - 2}>(); }} else {{ cp_async_wait<0>(); }}"]),
                f"            __syncthreads(); const int pf = step + {stages - 1};",
                f"            if (pf < n_kt) ld_a(smem + (pf % {stages}) * {stg_v4}, (kt0 + pf) * 64);",
                f"            const u128_t* sA = smem + (step % {stages}) * {stg_v4}; const u128_t* sB = sA + {sa_v4};",
                *mma_lines,
                f"            if (pf < n_kt) ld_b(smem + (pf % {stages}) * {stg_v4} + {sa_v4}, kt0 + pf);",
                "        }",
                "        cp_async_wait<0>(); __syncthreads();",
                "    }",
            ])
            stratum_feats.append(f"codec_s{s_idx}:{s_micro.effective_bpe:.2f}bpe")

    if need_nv4:
        helpers.insert(1, _NVFP4_MMA_HELPER)
    if need_fwht:
        helpers.insert(3, FWHT64_HELPER)

    params.extend([(f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32")])
    params.extend((f"int32_t K_s{i}", f"K_s{i}", "i32") for i, b_s in enumerate(b_strata) if b_s.atom != TensorAtom.ZERO and b_s.col_extent > 0)
    if split_k > 1:
        params.append(("int32_t split_k", "split_k", "i32"))
    params.extend(ep_params)

    total_smem = stages * max_stage_v4 * 16 + lut_total
    smem_decls = [f"    u128_t* s_lut_root = smem + {stages * max_stage_v4};", *lut_decls] if lut_total else []
    body = [
        *_emit_tc_gemm_cta_prologue(bm=bm, bn=bn, wn=wn, split_k=split_k, smem_decls=smem_decls),
        *lut_preload_lines,
        *_emit_tc_gemm_acc_zero(tm, tn),
        *[ln for blk in stratum_blocks for ln in blk],
        *_emit_tc_gemm_epilogue_store(tm=tm, tn=tn, eff_out_bf16=eff_out_bf16, eff_eps=eff_eps, ep_call=ep_call, split_k=split_k),
    ]
    p_decls = ",\n    ".join(p[0] for p in params)
    w_pnames = tuple(p[1] for p in params if p[2] == "ptr" and (p[1].startswith("B_s") or p[1].startswith("sB_s") or p[1].startswith("w_")))
    return _build_tc_source(
        kernel_name=kname, helpers=[*helpers, *ep_fn],
        body_lines=[f'extern "C" __global__ void __launch_bounds__({threads}) {kname}(\n    {p_decls}\n) {{', *body, "}"],
        kernel_kind="tc_gemm_splitk_s1" if split_k > 1 else "tc_gemm_multi_stratum", monoid_kind="c0_add",
        tile_config=(("bm", bm), ("bn", bn), ("bk", eff_bk), ("stages", stages), ("split_k", split_k), ("num_strata", len(b_strata)), ("trans_a", trans_a), ("trans_b", trans_b)),
        epilogue_ops=eff_eps, params=params, default_block=(threads, 1, 1), smem_bytes=total_smem,
        features=[*stratum_feats, f"tile={bm}x{bn}", f"stages={stages}", *ep_feats],
        stage_role="tc_splitk_s1" if split_k > 1 else "tc_gemm", output_param_names=("O",), weight_param_names=w_pnames,
    )


def _emit_k_axis_block_split_tc_gemm(
    prog: TileMonoidProgram, k_strata: tuple[tuple[int, int, CodecExpr], ...], *, bm: int, bn: int, bk: int,
    stages: int, split_k: int, out_bf16: bool | None, epilogue_ops: Sequence[Any], skip_fwht: bool,
    kernel_name: str | None, act_codomain: str | None = None, block_scale_ptx: bool = True,
    stratum_prefixes: tuple[str, ...] | None = None, final_gain_param: str | None = None,
    plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None,
    swizzle_shift: int | None = None,
) -> Sm120JitKernelSource:
    """Heterogeneous fast-MMA K-axis ``BlockSplitSum`` / ``ResidualCode`` SM120 TC GEMM."""
    eff_plan = _resolve_plan(prog, plan)
    eff_bk = int(eff_plan.bk) if (eff_plan is not None and bk <= 0) else int(bk)
    eff_out_bf16 = False if split_k > 1 else _resolve_out_bf16(prog, out_bf16)
    eff_act = _resolve_act_codomain(prog, act_codomain)
    if eff_act not in ("bf16", "nvfp4", "mixed_bf16_nvfp4"):
        raise ValueError(f"Unsupported act_codomain={eff_act!r} for K-axis BlockSplitSum TC GEMM")
    eff_eps = () if split_k > 1 else _collect_epilogues(prog, epilogue_ops)
    ep_fn, ep_params, ep_feats, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=eff_out_bf16)
    wm, wn, total_warps, threads, tm, tn = _warp_layout(
        bm, bn, num_subgroups=int(eff_plan.num_subgroups) if eff_plan is not None else None,
        warp_grid=eff_plan.warp_grid if eff_plan is not None else (0, 0),
    )
    row_v4_bf16, smem_a_bf16_v4, smem_b_bf16_v4 = 8, bm * 8, bn * 8
    swz_bf16_src, swz_tag = emit_smem_swizzle_fn("tc_swz", _build_smem_layout(max(bm, bn), 128, 1, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift))
    swz_f4_128_src, _ = emit_smem_swizzle_fn("tc_swz_f4_128", _build_smem_layout(max(bm, bn), 64, 1, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift))
    swz_f4_64_src, _ = emit_smem_swizzle_fn("tc_swz_f4_64", _build_smem_layout(max(bm, bn), 32, 1, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift))
    kname = sanitize_ident(kernel_name or f"sm120_tc_bs_{prog.name}_{bm}x{bn}_s{stages}{'_sk' + str(split_k) if split_k > 1 else ''}")

    meta_strata: list[dict[str, Any]] = []
    has_nvfp4, has_bf16_mma, need_sb_scratch = False, False, False
    helpers: list[str] = [TC_NVRTC_PRELUDE, swz_bf16_src, NVRTC_FP16_HELPERS, FP8_FP4_CONVERT_HELPERS, FWHT64_HELPER]
    params: list[tuple[str, str, str]] = (
        [("const uint16_t* __restrict__ A", "A", "ptr"), ("const uint8_t* __restrict__ A_nvfp4", "A_nvfp4", "ptr")]
        if eff_act == "mixed_bf16_nvfp4"
        else ([("const uint8_t* __restrict__ A", "A", "ptr")] if eff_act == "nvfp4" else [("const uint16_t* __restrict__ A", "A", "ptr")])
    )
    lut_budget_total = int(eff_plan.lut_sram_bytes) if eff_plan is not None else None
    lut_decls: list[str] = []
    lut_preload: list[str] = []
    lut_total, max_stage_v4 = 0, 0
    mma_bf16_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=4, row_v4=8, swz_fn="tc_swz", mma_fn="mma_bf16_m16n8k16", indent="            ")
    mma_f4_128_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=2, row_v4=4, swz_fn="tc_swz_f4_128", mma_fn="mma_nvfp4_e2m1_m16n8k64", is_nvfp4_sf=True, indent="            ")
    mma_f4_64_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=1, row_v4=2, swz_fn="tc_swz_f4_64", mma_fn="mma_nvfp4_e2m1_m16n8k64", is_nvfp4_sf=True, indent="            ")

    for si, (k0, kl, sc) in enumerate(k_strata):
        pfx = stratum_prefixes[si] if (stratum_prefixes is not None and si < len(stratum_prefixes)) else f"w_s{si}_"
        s_micro = lower_codec_expr(sc, direction="decode", skip_fwht=skip_fwht)
        if block_scale_ptx and _is_pure_nvfp4_micro(s_micro) and (kl % 64) == 0:
            if eff_bk not in (64, 128):
                raise ValueError(f"NVFP4 BlockSplitSum stratum requires bk in {{64, 128}}, got {eff_bk}")
            has_nvfp4 = True
            s_bk, s_rv4, s_kps = eff_bk, eff_bk // 32, eff_bk // 64
            s_sm_a, s_sm_b = bm * s_rv4, bn * s_rv4
            s_stage_v4 = s_sm_a + s_sm_b + ((bm + bn) * s_kps * 4 + 15) // 16
            max_stage_v4 = max(max_stage_v4, s_stage_v4)
            params.extend([(f"const uint8_t* __restrict__ {pfx}data", f"{pfx}data", "ptr"), (f"const uint8_t* __restrict__ {pfx}scale", f"{pfx}scale", "ptr"), (f"const float* __restrict__ {pfx}gscale", f"{pfx}gscale", "ptr")])
            meta_strata.append({"si": si, "kind": "nvfp4", "k0": k0, "kl": kl, "pfx": pfx, "bk": s_bk, "rv4": s_rv4, "kps": s_kps, "sm_a": s_sm_a, "sm_b": s_sm_b, "stage_v4": s_stage_v4})
        elif _is_pure_bf16_micro(s_micro):
            has_bf16_mma = True
            s_stage_v4 = smem_a_bf16_v4 + smem_b_bf16_v4
            max_stage_v4 = max(max_stage_v4, s_stage_v4)
            params.append((f"const uint16_t* __restrict__ {pfx}data", f"{pfx}data", "ptr"))
            meta_strata.append({"si": si, "kind": "bf16_direct", "k0": k0, "kl": kl, "pfx": pfx, "stage_v4": s_stage_v4})
        else:
            has_bf16_mma = True
            s_dec_fn = sanitize_ident(f"{kname}_dec_s{si}")
            helpers.append(emit_codec_cuda(s_micro, s_dec_fn))
            raw_sp = next((sp for sp in s_micro.inputs if not sp.is_scalar and sp.role == "payload" and sp.block_bytes > 0 and (sp.block_bytes % 16) == 0), None)
            use_raw = raw_sp is not None
            need_sb_scratch = need_sb_scratch or use_raw
            raw_v4 = (int(raw_sp.block_bytes) // 16) if raw_sp is not None else 0
            s_braw_v4 = (bn * raw_v4) if use_raw else smem_b_bf16_v4
            s_stage_v4 = smem_a_bf16_v4 + s_braw_v4
            max_stage_v4 = max(max_stage_v4, s_stage_v4)
            l_var = f"s_lut_s{si}"
            l_lines, ptr_ov, l_sm, _ = _emit_tc_gemm_lut_preload(s_micro, pfx, smem_base_expr=l_var, threads=threads, budget_bytes=max(0, lut_budget_total - lut_total) if lut_budget_total is not None else None)
            if l_sm:
                lut_decls.append(f"    u128_t* {l_var} = s_lut_root + {lut_total // 16};")
                lut_preload.extend(l_lines)
                lut_total += l_sm
            if use_raw and raw_sp is not None:
                ptr_ov = {**ptr_ov, raw_sp.name: f"reinterpret_cast<const {_RAW_CTY_MAP.get(raw_sp.dtype, 'uint8_t')}*>(sB_raw + r * {raw_v4})"}
            w_p, w_call = cuda_codec_params_and_call_args(s_micro, pfx, f"(int64_t)n_row * {kl // 64} + k_tile", "k_tile", row_idx_expr="n_row", ptr_overrides=ptr_ov)
            params.extend(w_p)
            meta_strata.append({"si": si, "kind": "codec_bf16", "k0": k0, "kl": kl, "pfx": pfx, "s_dec_fn": s_dec_fn, "b_dec": ", ".join(w_call), "use_raw": use_raw, "raw_sp": raw_sp, "raw_v4": raw_v4, "s_braw_v4": s_braw_v4, "stage_v4": s_stage_v4})

    if final_gain_param:
        params.append((f"const float* __restrict__ {final_gain_param}", final_gain_param, "ptr"))
    if has_nvfp4:
        helpers.extend([swz_f4_128_src, swz_f4_64_src, _NVFP4_MMA_HELPER])

    nv_strata = [m for m in meta_strata if m["kind"] == "nvfp4"]
    exec_order = nv_strata + [m for m in meta_strata if m["kind"] != "nvfp4"]
    a_nv_ptr = "A_nvfp4" if eff_act == "mixed_bf16_nvfp4" else "A"
    stratum_blocks: list[str] = ["    float acc_gs = 1.0f;"] if nv_strata else []

    for oi, ms in enumerate(exec_order):
        si, kind, k0, kl, pfx = ms["si"], ms["kind"], ms["k0"], ms["kl"], ms["pfx"]
        if kind == "nvfp4":
            s_bk, s_rv4, s_kps, s_sm_a, s_sm_b, s_stage_v4 = ms["bk"], ms["rv4"], ms["kps"], ms["sm_a"], ms["sm_b"], ms["stage_v4"]
            n_kt = (kl + s_bk - 1) // s_bk
            swz_fn = "tc_swz_f4_128" if s_bk == 128 else "tc_swz_f4_64"
            mma_lines = mma_f4_128_lines if s_bk == 128 else mma_f4_64_lines
            is_first_nv, is_last_nv = (oi == 0), (oi == len(nv_strata) - 1)
            gs_pre = [f"        acc_gs = {pfx}gscale[0];"] if is_first_nv else [
                f"        const float cur_gs_{si} = {pfx}gscale[0];",
                f"        if (cur_gs_{si} != 0.0f) {{ const float gs_ratio_{si} = acc_gs / cur_gs_{si};",
                f"            #pragma unroll\n            for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= gs_ratio_{si};",
                f"            acc_gs = cur_gs_{si}; }}",
            ]
            ld_a_nv = (
                [
                    *_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=s_sm_a, row_v4=s_rv4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr=f"{a_nv_ptr} + a_nv_batch + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_a_nv", swz_fn=swz_fn, is_nvfp4=True, indent="            "),
                    *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFA", src_sf_expr="sfA_tail + a_sf_batch", rows=bm, threads=threads, row_base="bm0", row_lim="M", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=s_kps, indent="            "),
                ]
                if eff_act in ("nvfp4", "mixed_bf16_nvfp4")
                else _emit_tc_gemm_bf16_to_nvfp4_a_stage(total_v4=s_sm_a, row_v4=s_rv4, threads=threads, k_per_stage=s_kps, swz_fn=swz_fn, indent="            ")
            )
            ld_b_nv = [
                *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=s_sm_b, row_v4=s_rv4, threads=threads, row_base="bn0", row_lim="N", k_off_expr=f"k_tile * {s_bk}", k_lim_expr=str(kl), epv=32, elem_bytes=1, g_ptr_expr=f"{pfx}data + (int64_t)gr * {kl // 2} + (gc >> 1)", fast_flag=None, swz_fn=swz_fn, is_nvfp4=True, zero_only_fallback=True, zfill_ptr=f"{pfx}data", indent="            "),
                *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFB", src_sf_expr=f"{pfx}scale", rows=bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr=str(kl // 16), sf_c0_expr=f"(k_tile * {s_bk}) >> 4", k_per_stage=s_kps, indent="            "),
            ]
            gs_post = [f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= acc_gs;"] if is_last_nv else []
            pipe = _emit_stratum_pipeline(stages=stages, split_k=split_k, sk_tot_expr=str(n_kt), stg_v4=s_stage_v4, sa_v4=s_sm_a, sb_v4=s_sm_b, bm=bm, kps=s_kps, k_off_expr=f"{k0} + k_tile * {s_bk}", ld_body=[*ld_a_nv, *ld_b_nv, "            cp_async_commit();"], mma_lines=mma_lines, is_nvfp4_sf=True)
            stratum_blocks.append("\n".join([f"    {{ // Stratum {si} (NVFP4 BK={s_bk})", *gs_pre, *([f"        if ({pfx}gscale[0] != 0.0f) {{"] if not is_first_nv else []), *pipe, *(["        }"] if not is_first_nv else []), *gs_post, "    }"]))
            continue

        nkb, s_stage_v4 = kl // 64, ms["stage_v4"]
        ld_a_bf16 = (
            [
                f"            for (int idx = tid; idx < {bm * 64}; idx += {threads}) {{",
                "                const int r = idx >> 6, c = idx & 63, gr = bm0 + r, gc = k_off + c; uint16_t bv = 0;",
                "                if (gr < M && gc < K) {",
                f"                    uint8_t pk = {a_nv_ptr}[a_nv_batch + (int64_t)gr * k_half + (gc >> 1)], nib = (gc & 1) ? (pk >> 4) : (pk & 0x0FU);",
                "                    bv = f32_to_bf16_rn(fp4_e2m1_to_f32(nib) * ue4m3_to_f32_u(sfA_tail[a_sf_batch + (int64_t)gr * sf_cols + (gc >> 4)]));",
                "                }",
                f"                reinterpret_cast<uint16_t*>(sA + r * {row_v4_bf16} + tc_swz(r, c >> 3))[c & 7] = bv;",
                "            }",
            ]
            if eff_act == "nvfp4"
            else _emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_bf16_v4, row_v4=row_v4_bf16, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=8, elem_bytes=2, g_ptr_expr="A + a_batch + (int64_t)gr * K + gc", fast_flag="fast_a", swz_fn="tc_swz", indent="            ")
        )
        if kind == "bf16_direct":
            ld_b = _emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_bf16_v4, row_v4=row_v4_bf16, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_tile * 64", k_lim_expr=str(kl), epv=8, elem_bytes=2, g_ptr_expr=f"{pfx}data + (int64_t)gr * {kl} + gc", fast_flag=None, swz_fn="tc_swz", zero_only_fallback=True, zfill_ptr=f"{pfx}data", indent="            ")
            pipe = _emit_stratum_pipeline(stages=stages, split_k=split_k, sk_tot_expr=str(nkb), stg_v4=s_stage_v4, sa_v4=smem_a_bf16_v4, sb_v4=smem_b_bf16_v4, bm=bm, kps=4, k_off_expr=f"{k0} + k_tile * 64", ld_body=[*ld_a_bf16, *ld_b, "            cp_async_commit();"], mma_lines=mma_bf16_lines)
            stratum_blocks.append("\n".join([f"    {{ // Stratum {si} (BF16 direct)", *pipe, "    }"]))
        else:
            use_raw, raw_sp, raw_v4, s_braw_v4 = ms["use_raw"], ms["raw_sp"], ms["raw_v4"], ms["s_braw_v4"]
            s_dec_fn, b_dec = ms["s_dec_fn"], ms["b_dec"]
            ld_raw = [
                "            #pragma unroll",
                f"            for (int idx = tid; idx < {s_braw_v4}; idx += {threads}) {{",
                f"                const int r = idx / {raw_v4}, c16 = idx - r * {raw_v4}, gr = bn0 + r; u128_t* dst_p = sB_raw + r * {raw_v4} + c16;",
                f"                if (gr < N) cp_async_16B(dst_p, reinterpret_cast<const uint8_t*>({pfx}{raw_sp.name}) + ((int64_t)gr * {nkb} + k_tile) * {int(raw_sp.block_bytes)}LL + c16 * 16);",
                f"                else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), reinterpret_cast<const uint8_t*>({pfx}{raw_sp.name}), 0);",
                "            }",
            ] if (use_raw and raw_sp is not None) else []
            unpack = [
                "            #pragma unroll",
                f"            for (int r = wid; r < {bn}; r += {total_warps}) {{",
                f"                int n_row = bn0 + r; float w0 = 0.0f, w1 = 0.0f; if (n_row < N) {s_dec_fn}({b_dec}, lane, w0, w1);",
                f"                reinterpret_cast<uint32_t*>(sB + r * {row_v4_bf16} + tc_swz(r, (lane << 1) >> 3))[lane & 3] = pack_bf16x2(w0, w1);",
                "            }",
            ]
            ld_body = [*ld_a_bf16, *ld_raw, "            cp_async_commit();"] if use_raw else [*ld_a_bf16, "            cp_async_commit();", *unpack]
            pipe = _emit_stratum_pipeline(stages=stages, split_k=split_k, sk_tot_expr=str(nkb), stg_v4=s_stage_v4, sa_v4=smem_a_bf16_v4, sb_v4=s_braw_v4, bm=bm, kps=4, k_off_expr=f"{k0} + k_tile * 64", ld_body=ld_body, mma_lines=mma_bf16_lines, use_raw_b=use_raw, post_wait_unpack=unpack if use_raw else None)
            stratum_blocks.append("\n".join([f"    {{ // Stratum {si} (CodecMicroIR -> BF16 TC)", *pipe, "    }"]))

    o_ty = "uint16_t" if eff_out_bf16 else "float"
    params.extend([(f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32")])
    if split_k > 1:
        params.append(("int32_t split_k", "split_k", "i32"))
    params.extend(ep_params)
    sb_scratch_v4 = smem_b_bf16_v4 if need_sb_scratch else 0
    total_smem = (stages * max_stage_v4 + sb_scratch_v4) * 16 + lut_total
    setup_a: list[str] = []
    if eff_act in ("bf16", "mixed_bf16_nvfp4"):
        setup_a.extend(["    const int64_t a_batch = (int64_t)b * M * K;", "    const bool fast_a = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);"])
    if eff_act in ("nvfp4", "mixed_bf16_nvfp4"):
        sf_off = emit_tail_scale_offset_c_expr("((int64_t)B * M * (K >> 1))", elem_bytes=1)
        setup_a.extend([
            "    const int32_t k_half = K >> 1, sf_cols = K >> 4;",
            "    const int64_t a_nv_batch = (int64_t)b * M * k_half, a_sf_batch = (int64_t)b * M * sf_cols;",
            f"    const uint8_t* sfA_tail = {a_nv_ptr} + {sf_off};",
            f"    const bool fast_a_nv = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>({a_nv_ptr} + a_nv_batch) & 15ULL) == 0ULL);",
        ])
    smem_decls = (
        ([f"    u128_t* sB_scratch = smem + {stages * max_stage_v4};"] if need_sb_scratch else [])
        + ([f"    u128_t* s_lut_root = smem + {stages * max_stage_v4 + sb_scratch_v4};", *lut_decls] if lut_total else [])
    )
    body = [
        *_emit_tc_gemm_cta_prologue(bm=bm, bn=bn, wn=wn, split_k=split_k, smem_decls=smem_decls),
        *setup_a, *lut_preload,
        *_emit_tc_gemm_acc_zero(tm, tn),
        *stratum_blocks,
        *_emit_tc_gemm_epilogue_store(tm=tm, tn=tn, eff_out_bf16=eff_out_bf16, eff_eps=eff_eps, ep_call=ep_call, split_k=split_k, scale_mul=f" * {final_gain_param}[0]" if final_gain_param else ""),
    ]
    p_decls = ",\n    ".join(p[0] for p in params)
    mma_feats = (["mma:mma_nvfp4_e2m1_m16n8k64"] if has_nvfp4 else []) + (["mma:mma_bf16_m16n8k16"] if has_bf16_mma else [])
    w_pnames = tuple(p[1] for p in params if p[2] == "ptr" and (p[1].startswith("w_") or p[1] in ("B", "B_mat", "sB", "sfB")))
    return _build_tc_source(
        kernel_name=kname, helpers=[*helpers, *ep_fn],
        body_lines=[f'extern "C" __global__ void __launch_bounds__({threads}) {kname}(\n    {p_decls}\n) {{', *body, "}"],
        kernel_kind="tc_gemm_splitk_s1" if split_k > 1 else "tc_gemm", monoid_kind="c0_add",
        tile_config=(("bm", bm), ("bn", bn), ("bk", eff_bk), ("stages", stages), ("split_k", split_k), ("trans_a", False), ("trans_b", True)),
        epilogue_ops=eff_eps, params=params, default_block=(threads, 1, 1), smem_bytes=total_smem,
        features=(*mma_feats, f"block_split_strata={len(k_strata)}", f"act:{eff_act}", f"tile={bm}x{bn}", f"stages={stages}", swz_tag, *ep_feats),
        stage_role="tc_splitk_s1" if split_k > 1 else "tc_gemm", output_param_names=("O",), weight_param_names=w_pnames,
    )


def _emit_parametric_tc_gemm(
    prog: TileMonoidProgram | None, *, bm: int, bn: int, bk: int, stages: int, split_k: int = 1,
    is_fp8: bool = False, is_nvfp4: bool = False, block_scale_ptx: bool = True, scale_mode: str = "none",
    weight_codec: CodecExpr | None = None, act_codomain: str | None = None, out_bf16: bool | None = None,
    epilogue_ops: Sequence[Any] = (), skip_fwht: bool = False, kernel_name: str | None = None,
    plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None,
    swizzle_shift: int | None = None,
) -> Sm120JitKernelSource:
    """Emit ONE parametric SM120 cp.async + ldmatrix + mma.sync C1 contraction kernel."""
    eff_plan = _resolve_plan(prog, plan)
    if prog is not None and weight_codec is None:
        weight_codec = getattr(prog, "weight_codec", None)
    eff_skip_fwht = bool(skip_fwht or (prog is not None and (bool(dict(prog.metadata).get("skip_fwht", False)) or resolve_canonical_epilogue(prog).skip_fwht)))
    if bm not in (64, 128) or bn not in (64, 128):
        raise ValueError(f"bm/bn must be in {{64, 128}}, got {bm}x{bn}")
    if stages < 2 or stages > 4:
        raise ValueError(f"stages must be in [2, 4], got {stages}")
    if prog is not None:
        type_check_program(prog, skip_fwht=eff_skip_fwht, weight_codec=weight_codec)
        if not any(isinstance(n, ContractNode) for n in prog.fold.body):
            raise ValueError(f"TileMonoidProgram {prog.name!r} has no ContractNode")
        if weight_codec is None and len(prog.inputs) >= 2 and prog.inputs[1].domain is not None and len(prog.inputs[1].domain.strata) > 1:
            return _emit_multi_stratum_tc_gemm(
                prog, b_strata=tuple(prog.inputs[1].domain.strata), bm=bm, bn=bn, bk=bk, stages=stages, split_k=split_k,
                out_bf16=out_bf16, epilogue_ops=epilogue_ops, skip_fwht=eff_skip_fwht, block_scale_ptx=block_scale_ptx,
                kernel_name=kernel_name, act_codomain=act_codomain, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
            )
        if weight_codec is not None and (k_strata := resolve_k_axis_block_split_strata(weight_codec, int(prog.k))) is not None:
            return _emit_k_axis_block_split_tc_gemm(
                prog, k_strata, bm=bm, bn=bn, bk=bk, stages=stages, split_k=split_k, out_bf16=out_bf16,
                epilogue_ops=epilogue_ops, skip_fwht=eff_skip_fwht, kernel_name=kernel_name, act_codomain=act_codomain,
                block_scale_ptx=block_scale_ptx, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
            )
        if weight_codec is not None and block_scale_ptx and (res_pair := _resolve_nvfp4_residual_strata(weight_codec, int(prog.k), skip_fwht=eff_skip_fwht)) is not None:
            return _emit_k_axis_block_split_tc_gemm(
                prog, ((0, int(prog.k), res_pair[0]), (0, int(prog.k), res_pair[1])), bm=bm, bn=bn, bk=bk, stages=stages,
                split_k=split_k, out_bf16=out_bf16, epilogue_ops=epilogue_ops, skip_fwht=eff_skip_fwht, kernel_name=kernel_name,
                act_codomain=act_codomain, block_scale_ptx=block_scale_ptx, stratum_prefixes=("w_base_", "w_res_"),
                final_gain_param="w_mmse_gain", plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
            )

    weight_micro = lower_codec_expr(weight_codec, direction="decode", skip_fwht=eff_skip_fwht) if weight_codec is not None else None
    if weight_codec is not None:
        from .codec_algebra import MixedRadixPack, WireCodecExpr
        _wc_core = (weight_codec.payload if isinstance(weight_codec, WireCodecExpr) else weight_codec).unwrap_transforms().core
        if isinstance(_wc_core, MixedRadixPack):
            return lower_tc_mixed_radix_gemm_to_sm120_cuda(
                prog, _wc_core, bm=bm, bn=bn, bk=max(64, bk), stages=stages, plan=eff_plan,
                out_bf16=out_bf16, epilogue_ops=epilogue_ops, kernel_name=kernel_name,
            )
    sp_nvfp4 = _resolve_nvfp4_sparse_outlier(weight_codec, skip_fwht=eff_skip_fwht) if (weight_codec is not None and block_scale_ptx) else None
    if weight_micro is not None and bk != 64 and not ((_is_pure_nvfp4_micro(weight_micro) or sp_nvfp4 is not None) and bk == 128):
        raise ValueError(f"Codec-staged TC GEMM requires bk=64 (or bk=128 for pure/sparse NVFP4), got {bk}")

    eff_nvfp4 = bool(is_nvfp4) or (
        weight_codec is None and not is_fp8 and prog is not None and len(prog.inputs) >= 2
        and prog.inputs[0].domain.is_uniform and prog.inputs[1].domain.is_uniform
        and prog.inputs[0].primary_atom == TensorAtom.NVFP4_E2M1 and prog.inputs[1].primary_atom == TensorAtom.NVFP4_E2M1
    )
    if eff_nvfp4:
        if bk < 64 or (bk % 64) != 0:
            raise ValueError(f"NVFP4 TC GEMM requires bk >= 64 and multiple of 64 (MMA k=64), got {bk}")
        if not block_scale_ptx:
            raise ValueError("NVFP4 TC GEMM requires block_scale_ptx=True (native mma_nvfp4_e2m1_m16n8k64); BF16 decode downgrade is forbidden")
    elif is_fp8:
        if bk < 32 or (bk % 32) != 0:
            raise ValueError(f"FP8 TC GEMM requires bk >= 32 and multiple of 32 (MMA k=32), got {bk}")
    elif bk < 16 or (bk % 16) != 0:
        raise ValueError(f"BF16 TC GEMM requires bk >= 16 and multiple of 16 (MMA k=16), got {bk}")

    trans_a, trans_b = _resolve_trans(prog)
    if eff_nvfp4 and (trans_a or not trans_b):
        raise ValueError(
            f"NVFP4 TC GEMM requires trans_a=False and trans_b=True (got trans_a={trans_a}, trans_b={trans_b}); "
            "transposed NVFP4 block-scaled operands are unsupported"
        )

    eff_out_bf16 = False if split_k > 1 else _resolve_out_bf16(prog, out_bf16)
    eff_act = "nvfp4" if eff_nvfp4 else ("fp8" if is_fp8 else _resolve_act_codomain(prog, act_codomain))
    eff_eps = () if split_k > 1 else _collect_epilogues(prog, epilogue_ops)
    ep_fn, ep_params, ep_feats, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=eff_out_bf16)
    wm, wn, total_warps, threads, tm, tn = _warp_layout(
        bm, bn, num_subgroups=int(eff_plan.num_subgroups) if eff_plan is not None else None,
        warp_grid=eff_plan.warp_grid if eff_plan is not None else (0, 0),
    )
    is_w_nvfp4 = _is_pure_nvfp4_micro(weight_micro) or (sp_nvfp4 is not None)
    use_w4a4_nvfp4_tc = weight_micro is not None and block_scale_ptx and eff_act in ("bf16", "nvfp4", "mixed_bf16_nvfp4") and not trans_a and bk in (64, 128) and is_w_nvfp4
    if (is_nvfp4 and weight_micro is not None and not use_w4a4_nvfp4_tc) or (is_w_nvfp4 and (block_scale_ptx or (eff_plan is not None and eff_plan.exec_codomain == "fp4")) and not use_w4a4_nvfp4_tc):
        raise ValueError(f"W4A4 NVFP4 TC MMA cannot be satisfied (block_scale_ptx={block_scale_ptx}, act_codomain={eff_act!r}, trans_a={trans_a}, bk={bk})")

    use_w4a4_prequant_a = use_w4a4_nvfp4_tc and eff_act in ("nvfp4", "mixed_bf16_nvfp4")
    use_nvfp4_mma = (eff_nvfp4 and block_scale_ptx) or use_w4a4_nvfp4_tc
    raw_b_spec = next((sp for sp in weight_micro.inputs if not sp.is_scalar and sp.role == "payload" and sp.block_bytes > 0 and (sp.block_bytes % 16) == 0), None) if (weight_micro is not None and not use_w4a4_nvfp4_tc) else None
    stage_raw_b = raw_b_spec is not None
    raw_b_v4 = (int(raw_b_spec.block_bytes) // 16) if raw_b_spec is not None else 0
    elem_bytes = 1 if is_fp8 else 2
    mma_k = 64 if use_nvfp4_mma else (32 if is_fp8 else 16)
    mma_fn = "mma_nvfp4_e2m1_m16n8k64" if use_nvfp4_mma else ("mma_fp8_e4m3_m16n8k32" if is_fp8 else "mma_bf16_m16n8k16")
    row_bytes = (bk // 2) if use_nvfp4_mma else (bk * elem_bytes)
    row_v4 = row_bytes // 16
    swz_fn_src, swz_tag = emit_smem_swizzle_fn("tc_swz", _build_smem_layout(max(bm, bn), row_bytes, 1, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift))

    helpers: list[str] = [TC_NVRTC_PRELUDE, swz_fn_src]
    if use_nvfp4_mma:
        helpers.append(_NVFP4_MMA_HELPER)
    if weight_micro is not None or eff_act in ("fp8", "i8"):
        helpers.extend([NVRTC_FP16_HELPERS, FP8_FP4_CONVERT_HELPERS])
    w_dec_fn = ""
    if weight_micro is not None and not use_w4a4_nvfp4_tc:
        helpers.append(FWHT64_HELPER)
        w_dec_fn = sanitize_ident(f"{kernel_name or 'tc'}_dec_w")
        helpers.append(emit_codec_cuda(weight_micro, w_dec_fn))

    a_ty = "uint8_t" if (is_fp8 or eff_nvfp4 or (use_w4a4_nvfp4_tc and eff_act == "nvfp4")) else ("int8_t" if eff_act == "i8" else ("uint8_t" if eff_act == "fp8" else "uint16_t"))
    o_ty = "uint16_t" if eff_out_bf16 else "float"
    params: list[tuple[str, str, str]] = (
        [("const uint16_t* __restrict__ A", "A", "ptr"), ("const uint8_t* __restrict__ A_nvfp4", "A_nvfp4", "ptr")]
        if (use_w4a4_nvfp4_tc and eff_act == "mixed_bf16_nvfp4")
        else [(f"const {a_ty}* __restrict__ A", "A", "ptr")]
    )
    setup: list[str] = []
    lut_lines: list[str] = []
    lut_smem = 0
    lut_feats: list[str] = []
    b_dec_args = ""
    if not is_fp8 and not eff_nvfp4 and eff_act in ("i8", "fp8"):
        setup.append(f"    const float* A_sc = reinterpret_cast<const float*>(A + {emit_tail_scale_offset_c_expr('((int64_t)B * M * K)', elem_bytes=1)});")

    if use_w4a4_nvfp4_tc:
        w_pfx = "w_bulk_" if sp_nvfp4 is not None else "w_"
        params.extend([(f"const uint8_t* __restrict__ {w_pfx}data", f"{w_pfx}data", "ptr"), (f"const uint8_t* __restrict__ {w_pfx}scale", f"{w_pfx}scale", "ptr"), (f"const float* __restrict__ {w_pfx}gscale", f"{w_pfx}gscale", "ptr")])
        if sp_nvfp4 is not None:
            sp_cty = {"bf16": "uint16_t", "fp8": "uint8_t", "f32": "float"}[sp_nvfp4[1]]
            params.extend([("const uint8_t* __restrict__ w_sp_idx", "w_sp_idx", "ptr"), (f"const {sp_cty}* __restrict__ w_sp_val", "w_sp_val", "ptr")])
    elif weight_micro is not None:
        lut_lines, ptr_ov, lut_smem, lut_feats = _emit_tc_gemm_lut_preload(weight_micro, "w_", smem_base_expr="s_lut_base", threads=threads, budget_bytes=int(eff_plan.lut_sram_bytes) if eff_plan is not None else None)
        if stage_raw_b and raw_b_spec is not None:
            ptr_ov = {**ptr_ov, raw_b_spec.name: f"reinterpret_cast<const {_RAW_CTY_MAP.get(raw_b_spec.dtype, 'uint8_t')}*>(sB_raw + r * {raw_b_v4})"}
        w_p, w_call = cuda_codec_params_and_call_args(weight_micro, "w_", "(int64_t)n_row * num_k_tiles + k_tile", "k_tile", row_idx_expr="n_row", ptr_overrides=ptr_ov)
        params.extend(w_p)
        b_dec_args = ", ".join(w_call)
    else:
        b_ty = "uint8_t" if (is_fp8 or eff_nvfp4) else "uint16_t"
        params.append((f"const {b_ty}* __restrict__ B_mat", "B_mat", "ptr"))
        if eff_nvfp4:
            params.extend([("const uint8_t* __restrict__ sfA", "sfA", "ptr"), ("const uint8_t* __restrict__ sfB", "sfB", "ptr")])

    params.append((f"{o_ty}* __restrict__ O", "O", "ptr"))
    if (is_fp8 or eff_nvfp4) and scale_mode == "per_tensor":
        params.extend([("float scale_a", "scale_a", "f32"), ("float scale_b", "scale_b", "f32")])
    params.extend([("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32")])
    if split_k > 1:
        params.append(("int32_t split_k", "split_k", "i32"))
    params.extend(ep_params)

    k_per_stage = bk // mma_k
    smem_a_v4, smem_b_v4 = bm * row_v4, bn * row_v4
    smem_braw_v4 = (bn * raw_b_v4) if stage_raw_b else 0
    sf_stage_v4 = ((bm + bn) * k_per_stage * 4 + 15) // 16 if use_nvfp4_mma else 0
    stage_v4 = smem_a_v4 + (smem_braw_v4 if stage_raw_b else smem_b_v4) + sf_stage_v4
    sb_scratch_v4 = smem_b_v4 if stage_raw_b else 0
    total_smem = (stages * stage_v4 + sb_scratch_v4) * 16 + lut_smem

    base = prog.name if prog is not None else ("nvfp4_gemm" if eff_nvfp4 else ("fp8_gemm" if is_fp8 else "gemm"))
    kname = sanitize_ident(kernel_name or f"sm120_tc_{base}_{bm}x{bn}x{bk}_s{stages}{'_sk' + str(split_k) if split_k > 1 else ''}{'_nvfp4' if eff_nvfp4 else ('_fp8' if is_fp8 else '')}")

    epv = 32 if use_nvfp4_mma else (16 // elem_bytes)
    k_mask = epv - 1
    sh, msk, c_ty = (4, 15, "uint8_t") if elem_bytes == 1 else (3, 7, "uint16_t")
    load_b_raw: list[str] = []

    if use_w4a4_nvfp4_tc:
        w_pfx = "w_bulk_" if sp_nvfp4 is not None else "w_"
        a_nv_sym = "A_nvfp4" if eff_act == "mixed_bf16_nvfp4" else "A"
        load_a = (
            [
                *_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr=f"{a_nv_sym} + a_nv_batch + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_a_nv", swz_fn="tc_swz", is_nvfp4=True),
                *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFA", src_sf_expr="sfA_tail + a_sf_batch", rows=bm, threads=threads, row_base="bm0", row_lim="M", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=k_per_stage),
            ]
            if use_w4a4_prequant_a
            else _emit_tc_gemm_bf16_to_nvfp4_a_stage(total_v4=smem_a_v4, row_v4=row_v4, threads=threads, k_per_stage=k_per_stage, swz_fn="tc_swz")
        )
        load_b = [
            *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr=f"{w_pfx}data + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_b", swz_fn="tc_swz", is_nvfp4=True),
            *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFB", src_sf_expr=f"{w_pfx}scale", rows=bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=k_per_stage),
        ]
    elif use_nvfp4_mma:
        load_a = [
            *_emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr="A + a_batch + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_a", swz_fn="tc_swz", is_nvfp4=True),
            *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFA", src_sf_expr="sfA + a_sf_batch", rows=bm, threads=threads, row_base="bm0", row_lim="M", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=k_per_stage),
        ]
        load_b = [
            *_emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K", epv=32, elem_bytes=1, g_ptr_expr="B_mat + b_batch + (int64_t)gr * k_half + (gc >> 1)", fast_flag="fast_b", swz_fn="tc_swz", is_nvfp4=True),
            *_emit_tc_gemm_nvfp4_sf_stage(dst_sf="sSFB", src_sf_expr="sfB + b_sf_batch", rows=bn, threads=threads, row_base="bn0", row_lim="N", sf_cols_expr="sf_cols", sf_c0_expr="k_off >> 4", k_per_stage=k_per_stage),
        ]
    elif (is_fp8 or eff_act == "bf16") and not trans_a:
        load_a = _emit_tc_gemm_cp_async_stage(smem_ptr="sA", total_v4=smem_a_v4, row_v4=row_v4, threads=threads, row_base="bm0", row_lim="M", k_off_expr="k_off", k_lim_expr="K", epv=epv, elem_bytes=elem_bytes, g_ptr_expr="A + a_batch + (int64_t)gr * K + gc", fast_flag="fast_a", swz_fn="tc_swz")
    elif trans_a:
        load_a = [
            f"        for (int idx = tid; idx < {bm * bk}; idx += {threads}) {{",
            f"            int r = idx / {bk}, c = idx % {bk}, gr = bm0 + r, gc = k_off + c;",
            f"            int c16 = c >> {sh}, swz = tc_swz(r, c16);",
            f"            reinterpret_cast<{c_ty}*>(sA + r * {row_v4} + swz)[c & {msk}] = (gr < M && gc < K) ? A[a_batch + (int64_t)gc * M + gr] : 0;",
            "        }",
        ]
    else:
        deq_a = "fp8_e4m3_to_f32(A[a_batch + (int64_t)gr * K + gc]) * A_sc[a_row_sc]" if eff_act == "fp8" else "static_cast<float>(A[a_batch + (int64_t)gr * K + gc]) * A_sc[a_row_sc]"
        load_a = [
            f"        for (int idx = tid; idx < {bm * bk}; idx += {threads}) {{",
            f"            int r = idx / {bk}, c = idx % {bk}, gr = bm0 + r, gc = k_off + c;",
            f"            int64_t a_row_sc = (int64_t)b * M + gr;",
            f"            uint16_t bv = (gr < M && gc < K) ? f32_to_bf16_rn({deq_a}) : 0;",
            f"            reinterpret_cast<uint16_t*>(sA + r * {row_v4} + tc_swz(r, c >> 3))[c & 7] = bv;",
            "        }",
        ]

    if not eff_nvfp4 and not use_w4a4_nvfp4_tc:
        if weight_micro is not None:
            if stage_raw_b and raw_b_spec is not None:
                load_b_raw = [
                    "        #pragma unroll",
                    f"        for (int idx = tid; idx < {smem_braw_v4}; idx += {threads}) {{",
                    f"            const int r = idx / {raw_b_v4}, c16 = idx - r * {raw_b_v4}, gr = bn0 + r; u128_t* dst_p = sB_raw + r * {raw_b_v4} + c16;",
                    f"            if (gr < N) cp_async_16B(dst_p, reinterpret_cast<const uint8_t*>(w_{raw_b_spec.name}) + ((int64_t)gr * num_k_tiles + k_tile) * {int(raw_b_spec.block_bytes)}LL + c16 * 16);",
                    "            else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), reinterpret_cast<const uint8_t*>(A), 0);",
                    "        }",
                ]
            load_b = [
                "        #pragma unroll",
                f"        for (int r = wid; r < {bn}; r += {total_warps}) {{",
                f"            int n_row = bn0 + r; float w0 = 0.0f, w1 = 0.0f; if (n_row < N) {w_dec_fn}({b_dec_args}, lane, w0, w1);",
                f"            reinterpret_cast<uint32_t*>(sB + r * {row_v4} + tc_swz(r, (lane << 1) >> 3))[lane & 3] = pack_bf16x2(w0, w1);",
                "        }",
            ]
        elif trans_b:
            load_b = _emit_tc_gemm_cp_async_stage(smem_ptr="sB", total_v4=smem_b_v4, row_v4=row_v4, threads=threads, row_base="bn0", row_lim="N", k_off_expr="k_off", k_lim_expr="K", epv=epv, elem_bytes=elem_bytes, g_ptr_expr="B_mat + b_batch + (int64_t)gr * K + gc", fast_flag="fast_b", swz_fn="tc_swz")
        else:
            load_b = [
                f"        for (int idx = tid; idx < {bn * bk}; idx += {threads}) {{",
                f"            int r = idx / {bk}, c = idx % {bk}, gr = bn0 + r, gc = k_off + c;",
                f"            reinterpret_cast<{c_ty}*>(sB + r * {row_v4} + tc_swz(r, c >> {sh}))[c & {msk}] = (gr < N && gc < K) ? B_mat[b_batch + (int64_t)gc * N + gr] : 0;",
                "        }",
            ]

    fp8_sc = ("" if sp_nvfp4 is not None else " * w_gscale[0]") if use_w4a4_nvfp4_tc else (" * (scale_a * scale_b)" if ((is_fp8 or eff_nvfp4) and scale_mode == "per_tensor") else "")
    mma_lines = _emit_mma_inner_loop(tm=tm, tn=tn, k_per_stage=k_per_stage, row_v4=row_v4, swz_fn="tc_swz", mma_fn=mma_fn, is_nvfp4_sf=use_nvfp4_mma, indent="        ")
    sf_ptr_decls = [f"            uint32_t* sSFA = reinterpret_cast<uint32_t*>(sB + {smem_b_v4}); uint32_t* sSFB = sSFA + {bm * k_per_stage};"] if use_nvfp4_mma else []
    sf_const_decls = [f"        const uint32_t* sSFA = reinterpret_cast<const uint32_t*>(sB + {smem_b_v4}); const uint32_t* sSFB = sSFA + {bm * k_per_stage};"] if use_nvfp4_mma else []

    sparse_tail_lines: list[str] = []
    if use_w4a4_nvfp4_tc and sp_nvfp4 is not None:
        sp_k, sp_vty_tag = sp_nvfp4
        val_dec = (lambda e: f"bf16_to_f32({e})") if sp_vty_tag == "bf16" else ((lambda e: f"fp8_e4m3_to_f32({e})") if sp_vty_tag == "fp8" else (lambda e: e))
        sp_sa_v4, sp_i_v4, sp_v_v4 = bm * 8, (bn * sp_k + 15) // 16, (bn * sp_k * 4 + 15) // 16
        total_smem = max(total_smem, (sp_sa_v4 + sp_i_v4 + sp_v_v4) * 16)
        sp_ld_a = [
            f"            for (int idx = tid; idx < {bm * 64}; idx += {threads}) {{",
            "                const int r = idx >> 6, c = idx & 63, gr = bm0 + r, gc = k_base + c; uint16_t bv = 0;",
            "                if (gr < M && gc < K) { uint8_t pk = A[a_nv_batch + (int64_t)gr * k_half + (gc >> 1)], nib = (gc & 1) ? (pk >> 4) : (pk & 0x0FU); bv = f32_to_bf16_rn(fp4_e2m1_to_f32(nib) * ue4m3_to_f32_u(sfA_tail[a_sf_batch + (int64_t)gr * sf_cols + (gc >> 4)])); }",
            "                sA_sp[r * 64 + c] = bv;",
            "            }",
        ] if eff_act == "nvfp4" else [
            "            #pragma unroll",
            f"            for (int idx = tid; idx < {sp_sa_v4}; idx += {threads}) {{",
            "                const int r = idx >> 3, c8 = idx & 7, gr = bm0 + r, gc = k_base + (c8 << 3); u128_t* dst_p = smem + r * 8 + c8;",
            "                if (gr < M && gc + 7 < K) cp_async_16B(dst_p, A + a_batch + (int64_t)gr * K + gc); else cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), A + a_batch, 0);",
            "            }",
            "            cp_async_commit();",
        ]
        sparse_tail_lines = [
            "    { // Fused SMEM-staged SparseOutlierSplit stratum",
            "        const float gs_bulk = w_bulk_gscale[0];",
            f"        #pragma unroll\n        for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= gs_bulk;",
            "        cp_async_wait<0>(); __syncthreads();",
            f"        uint16_t* sA_sp = reinterpret_cast<uint16_t*>(smem); uint8_t* s_sp_i = reinterpret_cast<uint8_t*>(smem + {sp_sa_v4}); float* s_sp_v = reinterpret_cast<float*>(smem + {sp_sa_v4 + sp_i_v4});",
            f"        const int32_t sp_kb_tot = K >> 6, sp_kb0 = kt_start * {bk // 64}, sp_kb1 = min(sp_kb_tot, kt_end * {bk // 64}), g_id_sp = lane >> 2, t_id_sp = (lane & 3) << 1;",
            "        for (int32_t kb = sp_kb0; kb < sp_kb1; ++kb) {",
            "            const int32_t k_base = kb << 6;",
            *sp_ld_a,
            f"            for (int idx = tid; idx < {bn * sp_k}; idx += {threads}) {{",
            f"                const int r = idx / {sp_k}, s = idx - r * {sp_k}, gr = bn0 + r;",
            f"                if (gr < N) {{ int64_t off = ((int64_t)gr * sp_kb_tot + kb) * {sp_k} + s; s_sp_i[idx] = w_sp_idx[off]; s_sp_v[idx] = {val_dec('w_sp_val[off]')}; }} else {{ s_sp_i[idx] = 0U; s_sp_v[idx] = 0.0f; }}",
            "            }",
            *(["            cp_async_wait<0>();"] if eff_act != "nvfp4" else []),
            "            __syncthreads();",
            f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
            f"                const int lc0 = wn_id * {tn * 8} + ni * 8 + t_id_sp, lc1 = lc0 + 1;",
            f"                #pragma unroll\n                for (int s = 0; s < {sp_k}; ++s) {{",
            f"                    const float v0 = s_sp_v[lc0 * {sp_k} + s], v1 = s_sp_v[lc1 * {sp_k} + s];",
            f"                    const int32_t k0 = static_cast<int32_t>(s_sp_i[lc0 * {sp_k} + s]), k1 = static_cast<int32_t>(s_sp_i[lc1 * {sp_k} + s]);",
            f"                    #pragma unroll\n                    for (int mi = 0; mi < {tm}; ++mi) {{",
            f"                        const int lr0 = wm_id * {tm * 16} + mi * 16 + g_id_sp, lr1 = lr0 + 8;",
            "                        if (v0 != 0.0f) { acc[mi][ni][0] = fmaf(bf16_to_f32(sA_sp[(lr0 << 6) + k0]), v0, acc[mi][ni][0]); acc[mi][ni][2] = fmaf(bf16_to_f32(sA_sp[(lr1 << 6) + k0]), v0, acc[mi][ni][2]); }",
            "                        if (v1 != 0.0f) { acc[mi][ni][1] = fmaf(bf16_to_f32(sA_sp[(lr0 << 6) + k1]), v1, acc[mi][ni][1]); acc[mi][ni][3] = fmaf(bf16_to_f32(sA_sp[(lr1 << 6) + k1]), v1, acc[mi][ni][3]); }",
            "                    }",
            "                }",
            "            }",
            "            __syncthreads();",
            "        }",
            "    }",
        ]

    batch_setup = (
        [
            "    const int32_t k_half = K >> 1, sf_cols = K >> 4;",
            *(
                [
                    "    const int64_t a_nv_batch = (int64_t)b * M * k_half, a_sf_batch = (int64_t)b * M * sf_cols;",
                    f"    const uint8_t* sfA_tail = {'A_nvfp4' if eff_act == 'mixed_bf16_nvfp4' else 'A'} + {emit_tail_scale_offset_c_expr('((int64_t)B * M * (K >> 1))', elem_bytes=1)};",
                    f"    const bool fast_a_nv = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>({'A_nvfp4' if eff_act == 'mixed_bf16_nvfp4' else 'A'} + a_nv_batch) & 15ULL) == 0ULL);",
                    *(["    const int64_t a_batch = (int64_t)b * M * K;"] if eff_act == "mixed_bf16_nvfp4" else []),
                ] if use_w4a4_prequant_a else [
                    "    const int64_t a_batch = (int64_t)b * M * K;",
                    "    const bool fast_a = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);",
                ]
            ),
            f"    const bool fast_b = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>({'w_bulk_data' if sp_nvfp4 is not None else 'w_data'}) & 15ULL) == 0ULL);",
        ] if use_w4a4_nvfp4_tc else (
            [
                "    const int32_t k_half = K >> 1, sf_cols = K >> 4;",
                "    const int64_t a_batch = (int64_t)b * M * k_half, b_batch = (int64_t)b * N * k_half;",
                "    const int64_t a_sf_batch = (int64_t)b * M * sf_cols, b_sf_batch = (int64_t)b * N * sf_cols;",
                "    const bool fast_a = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);",
                "    const bool fast_b = ((k_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(B_mat + b_batch) & 15ULL) == 0ULL);",
            ] if eff_nvfp4 else [
                "    const int64_t a_batch = (int64_t)b * M * K, b_batch = (int64_t)b * N * K;",
                f"    const bool fast_a = ((K & {k_mask}) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);",
                *([f"    const bool fast_b = ((K & {k_mask}) == 0) && ((reinterpret_cast<uintptr_t>(B_mat + b_batch) & 15ULL) == 0ULL);"] if (weight_micro is None and trans_b) else []),
            ]
        )
    )
    smem_decls = (
        ([f"    u128_t* sB_scratch = smem + {stages * stage_v4};"] if stage_raw_b else [])
        + ([f"    u128_t* s_lut_base = smem + {stages * stage_v4 + sb_scratch_v4};"] if lut_smem else [])
    )
    is_codec_bf16 = weight_micro is not None and not use_w4a4_nvfp4_tc
    body = [
        *_emit_tc_gemm_cta_prologue(bm=bm, bn=bn, wn=wn, split_k=split_k, bk=bk, smem_decls=smem_decls),
        *batch_setup,
        *([f"    const int32_t num_k_tiles = (K + {bk} - 1) / {bk};"] if is_codec_bf16 else []),
        *setup, *lut_lines,
        *_emit_tc_gemm_acc_zero(tm, tn),
        "    const int32_t num_kt = kt_end - kt_start;",
        f"    const int32_t pre_kt = num_kt < {stages - 1} ? num_kt : {stages - 1};",
        "    #pragma unroll",
        f"    for (int32_t p_i = 0; p_i < {stages - 1}; ++p_i) {{",
        "        if (p_i < pre_kt) {",
        f"            int stg = p_i, k_tile = kt_start + p_i, k_off = k_tile * {bk};",
        f"            u128_t* sA = smem + stg * {stage_v4}; u128_t* {'sB_raw' if stage_raw_b else 'sB'} = sA + {smem_a_v4};",
        *sf_ptr_decls, *load_a,
        *([*load_b_raw, "            cp_async_commit();"] if stage_raw_b else (["            cp_async_commit();", *load_b] if is_codec_bf16 else [*load_b, "            cp_async_commit();"])),
        "        }",
        "    }",
        "    for (int32_t step = 0; step < num_kt; ++step) {",
        *(["        cp_async_wait<0>();"] if stages == 2 else [f"        if (step + {stages - 1} < num_kt) {{ cp_async_wait<{stages - 2}>(); }} else {{ cp_async_wait<0>(); }}"]),
        "        __syncthreads();",
        f"        const int32_t pf_step = step + {stages - 1};",
        "        if (pf_step < num_kt) {",
        f"            int stg = pf_step % {stages}, k_tile = kt_start + pf_step, k_off = k_tile * {bk};",
        f"            u128_t* sA = smem + stg * {stage_v4}; u128_t* {'sB_raw' if stage_raw_b else 'sB'} = sA + {smem_a_v4};",
        *sf_ptr_decls, *load_a,
        *(load_b_raw if stage_raw_b else ([] if is_codec_bf16 else load_b)),
        "            cp_async_commit();",
        "        }",
        f"        int stg_c = step % {stages};",
        *(
            [f"        const u128_t* sA = smem + stg_c * {stage_v4}; const u128_t* sB_raw = sA + {smem_a_v4};", "        u128_t* sB = sB_scratch;", "        const int32_t k_tile = kt_start + step;", *load_b, "        __syncthreads();"]
            if stage_raw_b else [f"        const u128_t* sA = smem + stg_c * {stage_v4}; const u128_t* sB = sA + {smem_a_v4};"]
        ),
        *sf_const_decls, *mma_lines,
        *(
            [f"        if (pf_step < num_kt) {{", f"            int stg = pf_step % {stages}, k_tile = kt_start + pf_step;", f"            u128_t* sB = smem + stg * {stage_v4} + {smem_a_v4};", *load_b, "        }"]
            if (is_codec_bf16 and not stage_raw_b) else []
        ),
        "    }",
        *sparse_tail_lines,
        *_emit_tc_gemm_epilogue_store(tm=tm, tn=tn, eff_out_bf16=eff_out_bf16, eff_eps=eff_eps, ep_call=ep_call, split_k=split_k, scale_mul=fp8_sc),
    ]
    p_decls = ",\n    ".join(p[0] for p in params)
    w_pnames = tuple(p[1] for p in params if p[2] == "ptr" and (p[1].startswith("w_") or p[1] in ("B_mat", "sfB")))
    return _build_tc_source(
        kernel_name=kname, helpers=[*helpers, *ep_fn],
        body_lines=[f'extern "C" __global__ void __launch_bounds__({threads}) {kname}(\n    {p_decls}\n) {{', *body, "}"],
        kernel_kind="tc_gemm_splitk_s1" if split_k > 1 else ("tc_nvfp4_gemm" if eff_nvfp4 else ("tc_fp8_gemm" if is_fp8 else "tc_gemm")),
        monoid_kind="c0_add",
        tile_config=(("bm", bm), ("bn", bn), ("bk", bk), ("stages", stages), ("split_k", split_k), ("trans_a", trans_a), ("trans_b", trans_b)),
        epilogue_ops=eff_eps, params=params, default_block=(threads, 1, 1), smem_bytes=total_smem,
        features=[f"mma:{mma_fn}", f"tile={bm}x{bn}x{bk}", f"stages={stages}", swz_tag, f"act:{eff_act}", *lut_feats, *ep_feats],
        stage_role="tc_splitk_s1" if split_k > 1 else "tc_gemm", output_param_names=("O",), weight_param_names=w_pnames,
    )


def _emit_splitk_reduce(kname: str, eff_eps: tuple[EpilogueOp, ...], out_bf16: bool, split_k: int) -> Sm120JitKernelSource:
    ep_fn, ep_p, ep_f, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=out_bf16)
    o_ty = "uint16_t" if out_bf16 else "float"
    params = [("const float* __restrict__ partial", "partial", "ptr"), (f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t split_k", "split_k", "i32"), *ep_p]
    val = f"tc_apply_ep(sum, col, idx{ep_call})" if eff_eps else "sum"
    body = [
        f'extern "C" __global__ void {kname}(\n    ' + ",\n    ".join(p[0] for p in params) + "\n) {",
        "    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, mn = (int64_t)M * N;",
        "    if (idx >= (int64_t)B * mn) return;",
        "    int32_t b = (int32_t)(idx / mn), rem = (int32_t)(idx % mn), col = rem % N; float sum = 0.0f;",
        "    for (int32_t sp = 0; sp < split_k; ++sp) sum += partial[((int64_t)b * split_k + sp) * mn + rem];",
        f"    O[idx] = {'f32_to_bf16_rn(' + val + ')' if out_bf16 else val};",
        "}",
    ]
    return _build_tc_source(
        kernel_name=kname, helpers=[TC_NVRTC_PRELUDE, *ep_fn], body_lines=body,
        kernel_kind="tc_gemm_splitk_s2", monoid_kind="c0_add", tile_config=(("split_k", split_k),),
        epilogue_ops=eff_eps, params=params, default_block=(256, 1, 1), smem_bytes=0,
        features=("tc_splitk_reduce", *ep_f), stage_role="tc_splitk_s2", output_param_names=("O",), weight_param_names=(),
    )


def _resolve_gemm_tile(
    eff_plan: ParetoTilePlan | None, bm: int | None, bn: int | None, bk: int | None, stages: int | None,
    *, def_bk: int, def_stages: int,
) -> tuple[int, int, int, int]:
    return (
        int(eff_plan.bm) if (bm is None and eff_plan is not None) else int(64 if bm is None else bm),
        int(eff_plan.bn) if (bn is None and eff_plan is not None) else int(64 if bn is None else bn),
        int(eff_plan.bk) if (bk is None and eff_plan is not None) else int(def_bk if bk is None else bk),
        int(eff_plan.stages) if (stages is None and eff_plan is not None) else int(def_stages if stages is None else stages),
    )


def lower_tc_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, bm: int | None = None, bn: int | None = None, bk: int | None = None,
    stages: int | None = None, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
    epilogue_ops: Sequence[Any] = (), out_bf16: bool | None = None,
    weight_codec: CodecExpr | None = None, act_codomain: str | None = None, skip_fwht: bool = False, kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    eff_plan = _resolve_plan(prog, plan)
    eff_wc = weight_codec if weight_codec is not None else (getattr(prog, "weight_codec", None) if prog is not None else None)
    eff_bm, eff_bn, eff_bk, eff_stages = _resolve_gemm_tile(eff_plan, bm, bn, bk, stages, def_bk=64 if eff_wc is not None else 32, def_stages=3)
    return _emit_parametric_tc_gemm(
        prog, bm=eff_bm, bn=eff_bn, bk=eff_bk, stages=eff_stages, weight_codec=eff_wc, act_codomain=act_codomain,
        out_bf16=out_bf16, epilogue_ops=epilogue_ops, skip_fwht=skip_fwht, kernel_name=kernel_name,
        plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
    )


def lower_tc_fp8_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, bm: int | None = None, bn: int | None = None, bk: int | None = None,
    stages: int | None = None, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
    epilogue_ops: Sequence[Any] = (), scale_mode: str = "per_tensor",
    out_bf16: bool | None = None, skip_fwht: bool = False, kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    eff_plan = _resolve_plan(prog, plan)
    eff_bm, eff_bn, eff_bk, eff_stages = _resolve_gemm_tile(eff_plan, bm, bn, bk, stages, def_bk=64, def_stages=2)
    return _emit_parametric_tc_gemm(
        prog, bm=eff_bm, bn=eff_bn, bk=eff_bk, stages=eff_stages, is_fp8=True, scale_mode=scale_mode,
        out_bf16=out_bf16, epilogue_ops=epilogue_ops, skip_fwht=skip_fwht, kernel_name=kernel_name,
        plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
    )


def lower_tc_nvfp4_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, bm: int | None = None, bn: int | None = None, bk: int | None = None,
    stages: int | None = None, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
    epilogue_ops: Sequence[Any] = (), scale_mode: str = "none",
    block_scale_ptx: bool = True, out_bf16: bool | None = None, skip_fwht: bool = False, kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    eff_plan = _resolve_plan(prog, plan)
    eff_bm, eff_bn, eff_bk, eff_stages = _resolve_gemm_tile(eff_plan, bm, bn, bk, stages, def_bk=128, def_stages=2)
    return _emit_parametric_tc_gemm(
        prog, bm=eff_bm, bn=eff_bn, bk=eff_bk, stages=eff_stages, is_nvfp4=True, block_scale_ptx=block_scale_ptx,
        scale_mode=scale_mode, out_bf16=out_bf16, epilogue_ops=epilogue_ops, skip_fwht=skip_fwht, kernel_name=kernel_name,
        plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
    )


def lower_tc_splitk_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, split_k: int | None = None, bm: int | None = None, bn: int | None = None, bk: int | None = None,
    stages: int | None = None, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
    epilogue_ops: Sequence[Any] = (), out_bf16: bool | None = None,
    weight_codec: CodecExpr | None = None, act_codomain: str | None = None, skip_fwht: bool = False, kernel_name: str | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    eff_plan = _resolve_plan(prog, plan)
    eff_wc = weight_codec if weight_codec is not None else (getattr(prog, "weight_codec", None) if prog is not None else None)
    eff_sk = int(eff_plan.split_factor) if (split_k is None and eff_plan is not None) else int(4 if split_k is None else split_k)
    if eff_sk < 2:
        raise ValueError(f"split_k must be >= 2, got {eff_sk}")
    eff_bm, eff_bn, eff_bk, eff_stages = _resolve_gemm_tile(eff_plan, bm, bn, bk, stages, def_bk=64 if eff_wc is not None else 32, def_stages=2)
    s1 = _emit_parametric_tc_gemm(
        prog, bm=eff_bm, bn=eff_bn, bk=eff_bk, stages=eff_stages, split_k=eff_sk, weight_codec=eff_wc,
        act_codomain=act_codomain, out_bf16=False, skip_fwht=skip_fwht, kernel_name=(f"{kernel_name}_s1" if kernel_name else None),
        plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
    )
    s2 = _emit_splitk_reduce(sanitize_ident(f"{kernel_name or s1.kernel_name}_reduce"), _collect_epilogues(prog, epilogue_ops), _resolve_out_bf16(prog, out_bf16), eff_sk)
    return s1, s2


# ---- 3. Composable SM120 Tensor-Core FlashAttention Suite (Fwd, Paged, Split-KV, Dual-View, Bwd) ----

_LOG2E = 1.4426950408889634074
_LN2 = 0.6931471805599453094


def _ep_wrap(val_expr: str, col_expr: str, idx_expr: str, has_ep: bool, ep_call_suffix: str) -> str:
    return f"tc_apply_ep({val_expr}, {col_expr}, {idx_expr}{ep_call_suffix})" if has_ep else val_expr


@dataclass(frozen=True)
class _FaConfig:
    bq: int
    bkv: int
    head_dim: int
    causal: bool
    causal_diag: int
    window_size: int
    softcap: float
    scale: float
    save_lse: bool
    d16: int
    k_tiles: int
    d_n8: int
    kv_n8: int
    kv_k16: int
    rows_per_it: int
    load_iters: int
    smem_it_bytes: int
    row16_bytes: int
    scale_l2: float
    has_softcap: bool
    has_window: bool


@dataclass(frozen=True)
class _FaFwdCtx:
    plan: ParetoTilePlan | None
    cfg: _FaConfig
    eff_eps: tuple[EpilogueOp, ...]
    ep_fn_lines: list[str]
    ep_params: list[tuple[str, str, str]]
    ep_feats: list[str]
    ep_call_suffix: str


def _resolve_fa_config(
    prog: TileMonoidProgram | None, *, bq: int, bkv: int, head_dim: int | None, causal: bool | None,
    softcap: float | None, window_size: int | None, scale: float | None, causal_diag: int | None,
    save_lse: bool | None, default_save_lse: bool = True, require_bkv64: bool = False,
) -> _FaConfig:
    if require_bkv64 and (bq != 64 or bkv != 64):
        raise ValueError(f"TC FlashAttention backward requires bq=64, bkv=64 (4 warps x 16), got bq={bq}, bkv={bkv}")
    if bq != 64:
        raise ValueError(f"bq must be 64 (4 warps x 16 Q-rows), got bq={bq}")
    if bkv not in (32, 64):
        raise ValueError(f"bkv must be in {{32, 64}}, got bkv={bkv}")

    ir_hd, ir_causal, ir_diag, ir_win, ir_cap, ir_scale, ir_lse = 64, True, 1, 0, 0.0, None, default_save_lse
    if prog is not None:
        type_check_program(prog)
        meta, ep_pd = dict(prog.metadata), dict(prog.epilogue.params)
        ir_hd = int(meta["D_k"]) if "D_k" in meta else (int(prog.inputs[0].shape[-1]) if prog.inputs else 64)
        score_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
        if score_node is not None:
            g_c, g_d, g_w = extract_guard_bounds(score_node.guard)
            sm_pd = dict(score_node.params)
            ir_causal, ir_diag, ir_win = bool(sm_pd.get("causal", g_c)), int(sm_pd.get("causal_diag", g_d)), int(sm_pd.get("window_size", g_w))
            ir_cap = float(sm_pd.get("softcap", meta.get("softcap", 0.0)))
            ir_scale = float(sm_pd["scale"]) if "scale" in sm_pd else None
        else:
            ir_causal, ir_win, ir_cap = bool(meta.get("causal", True)), int(meta.get("window_size", 0)), float(meta.get("softcap", 0.0))
        ir_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", default_save_lse)))

    eff_hd = int(ir_hd if head_dim is None else head_dim)
    if eff_hd not in (64, 128):
        raise ValueError(f"head_dim must be in {{64, 128}}, got head_dim={eff_hd}")
    eff_scale = float(scale) if scale is not None else (float(ir_scale) if ir_scale is not None else 1.0 / math.sqrt(eff_hd))
    eff_cap = float(ir_cap if softcap is None else softcap)
    eff_win = int(ir_win if window_size is None else window_size)
    d16 = eff_hd // 8
    rows_per_it = 128 // d16
    return _FaConfig(
        bq=bq, bkv=bkv, head_dim=eff_hd, causal=bool(ir_causal if causal is None else causal),
        causal_diag=int(ir_diag if causal_diag is None else causal_diag), window_size=eff_win,
        softcap=eff_cap, scale=eff_scale, save_lse=bool(ir_lse if save_lse is None else save_lse),
        d16=d16, k_tiles=eff_hd // 16, d_n8=d16, kv_n8=bkv // 8, kv_k16=bkv // 16,
        rows_per_it=rows_per_it, load_iters=bkv // rows_per_it, smem_it_bytes=rows_per_it * d16 * 16,
        row16_bytes=16 * d16 * 16, scale_l2=eff_scale * _LOG2E, has_softcap=eff_cap > 0.0, has_window=eff_win > 0,
    )


def _prepare_fa_fwd(
    prog: TileMonoidProgram | None, *, bq: int | None, bkv: int | None, head_dim: int | None,
    causal: bool | None, softcap: float | None, window_size: int | None, scale: float | None,
    causal_diag: int | None, save_lse: bool | None, epilogue_ops: Sequence[Any],
    plan: ParetoTilePlan | None, default_save_lse: bool = True,
) -> _FaFwdCtx:
    eff_plan = _resolve_plan(prog, plan)
    eff_bq = int(eff_plan.bm) if (bq is None and eff_plan is not None) else int(64 if bq is None else bq)
    eff_bkv = int(eff_plan.bk) if (bkv is None and eff_plan is not None) else int(64 if bkv is None else bkv)
    cfg = _resolve_fa_config(
        prog, bq=eff_bq, bkv=eff_bkv, head_dim=head_dim, causal=causal, softcap=softcap,
        window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, default_save_lse=default_save_lse,
    )
    eff_eps = _collect_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(eff_eps, res_is_bf16=True)
    return _FaFwdCtx(eff_plan, cfg, eff_eps, ep_fn_lines, ep_params, ep_feats, ep_call_suffix)


def _fa_guard_tags(cfg: _FaConfig, *, include_lse: bool = True, eff_eps: tuple[EpilogueOp, ...] = ()) -> list[str]:
    return [
        *(["causal"] if cfg.causal else []),
        *([f"win{cfg.window_size}"] if cfg.has_window else []),
        *([f"cap{cfg.softcap:g}".replace(".", "p")] if cfg.has_softcap else []),
        *(["lse"] if (include_lse and cfg.save_lse) else []),
        *(["_".join(op.kind for op in eff_eps)] if eff_eps else []),
    ]


def _fa_guard_features(cfg: _FaConfig, *, dynamic_diag: bool = False) -> list[str]:
    return [
        *(["causal" if dynamic_diag else f"causal(diag={cfg.causal_diag})"] if cfg.causal else []),
        *([f"window({cfg.window_size})"] if cfg.has_window else []),
        *([f"softcap({cfg.softcap:g})"] if cfg.has_softcap else []),
    ]


def _emit_fa_qk_mma_fn(fn_name: str, kv_n8: int, k_tiles: int, row16_bytes: int) -> list[str]:
    return [
        f"__device__ __forceinline__ void {fn_name}(float (&s)[{kv_n8}][4], const uint32_t (&rA)[{k_tiles}][4], const uint32_t (&sB_ld_base)[4]) {{",
        f"    constexpr int NP_CNT = {kv_n8 // 2}, QK_STEPS = {k_tiles * (kv_n8 // 2)}; constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3; ldmatrix_x4_u32(b0, b1, b2, b3, sB_ld_base[0]);",
        "    #pragma unroll\n    for (int step = 0; step < QK_STEPS; ++step) {",
        "        const int kt = step / NP_CNT, np = step - kt * NP_CNT;",
        "        if (step + 1 < QK_STEPS) { const int nkt = (step + 1) / NP_CNT, nnp = (step + 1) - nkt * NP_CNT; ldmatrix_x4_u32(nb0, nb1, nb2, nb3, sB_ld_base[nkt & 3] + static_cast<uint32_t>((nkt >> 2) * 128U + nnp * ROW16_BYTES)); }",
        "        if (kt == 0) { mma_bf16_m16n8k16_zero(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3], rA[0][0], rA[0][1], rA[0][2], rA[0][3], b0, b1); mma_bf16_m16n8k16_zero(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3], rA[0][0], rA[0][1], rA[0][2], rA[0][3], b2, b3); }",
        "        else { mma_bf16_m16n8k16(s[2*np][0], s[2*np][1], s[2*np][2], s[2*np][3], rA[kt][0], rA[kt][1], rA[kt][2], rA[kt][3], b0, b1); mma_bf16_m16n8k16(s[2*np+1][0], s[2*np+1][1], s[2*np+1][2], s[2*np+1][3], rA[kt][0], rA[kt][1], rA[kt][2], rA[kt][3], b2, b3); }",
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
    ]


def _emit_fa_pv_mma_fn(fn_name: str, d_n8: int, kv_k16: int, row16_bytes: int, *, zero_init: bool = False) -> list[str]:
    mma_lines = (
        [
            "        if (ks == 0) { mma_bf16_m16n8k16_zero(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3], p[0][0], p[0][1], p[0][2], p[0][3], b0, b1); mma_bf16_m16n8k16_zero(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3], p[0][0], p[0][1], p[0][2], p[0][3], b2, b3); }",
            "        else { mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3], p[ks][0], p[ks][1], p[ks][2], p[ks][3], b0, b1); mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3], p[ks][0], p[ks][1], p[ks][2], p[ks][3], b2, b3); }",
        ]
        if zero_init else [
            "        mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3], p[ks][0], p[ks][1], p[ks][2], p[ks][3], b0, b1);",
            "        mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3], p[ks][0], p[ks][1], p[ks][2], p[ks][3], b2, b3);",
        ]
    )
    return [
        f"__device__ __forceinline__ void {fn_name}(float (&rO)[{d_n8}][4], const uint32_t (&p)[{kv_k16}][4], const uint32_t (&sV_ld_base)[4]) {{",
        f"    constexpr int DP_CNT = {d_n8 // 2}, PV_STEPS = {kv_k16 * (d_n8 // 2)}; constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3; ldmatrix_x4_trans_u32(b0, b1, b2, b3, sV_ld_base[0]);",
        "    #pragma unroll\n    for (int step = 0; step < PV_STEPS; ++step) {",
        "        const int ks = step / DP_CNT, dp = step - ks * DP_CNT;",
        "        if (step + 1 < PV_STEPS) { const int nks = (step + 1) / DP_CNT, ndp = (step + 1) - nks * DP_CNT; ldmatrix_x4_trans_u32(nb0, nb1, nb2, nb3, sV_ld_base[ndp & 3] + static_cast<uint32_t>((ndp >> 2) * 128U + nks * ROW16_BYTES)); }",
        *mma_lines,
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
    ]


def _emit_fa_kv_bounds(cfg: _FaConfig, *, diag_expr: str | None = None, split_kv: int | None = None, compute_inner: bool = True) -> list[str]:
    lines: list[str] = []
    if split_kv is not None:
        lines.extend([
            f"    const int32_t total_kv_tiles = (KV_len + {cfg.bkv - 1}) / {cfg.bkv}, tiles_per_split = (total_kv_tiles + {split_kv - 1}) / {split_kv};",
            "    const int32_t part_t_beg = sp * tiles_per_split; int32_t part_t_end = part_t_beg + tiles_per_split; if (part_t_end > total_kv_tiles) part_t_end = total_kv_tiles;",
        ])
    if diag_expr is not None:
        lines.append(f"    const int32_t dyn_diag = {diag_expr}; (void)dyn_diag;")
    lines.append("    int32_t k_beg = 0, k_end = KV_len;")
    if cfg.causal:
        c_end = f"q0 + {cfg.bq - 1} + dyn_diag" if diag_expr is not None else f"q0 + {cfg.bq - 1 + cfg.causal_diag}"
        lines.append(f"    const int32_t c_end = {c_end}; if (c_end < k_end) k_end = (c_end > 0) ? c_end : 0;")
    if cfg.has_window:
        lines.append(f"    const int32_t w_lo = q0 - {cfg.window_size - 1}; if (w_lo > k_beg) k_beg = w_lo;")
        if not cfg.causal:
            lines.append(f"    const int32_t w_hi = q0 + {cfg.bq - 1 + cfg.window_size}; if (w_hi < k_end) k_end = w_hi;")
    tb_q = "int32_t" if split_kv is not None else "const int32_t"
    lines.append(f"    {tb_q} t_beg = k_beg / {cfg.bkv}, t_end = (k_end + {cfg.bkv - 1}) / {cfg.bkv};")
    if split_kv is not None:
        lines.append("    if (t_beg < part_t_beg) t_beg = part_t_beg; if (t_end > part_t_end) t_end = part_t_end;")
    if not compute_inner:
        return lines
    lines.append(f"    int32_t inner_beg = t_beg, k_full_end = (KV_len / {cfg.bkv}) * {cfg.bkv};")
    if cfg.causal:
        lines.append(f"    const int32_t c_full = q0 + {cfg.causal_diag}, c_full_al = (c_full > 0) ? (c_full & ~({cfg.bkv} - 1)) : 0; if (c_full_al < k_full_end) k_full_end = c_full_al;")
    if cfg.has_window:
        lines.append(f"    const int32_t w_inner_k = q0 + {cfg.bq - 1} - {cfg.window_size - 1}; if (w_inner_k > 0) {{ const int32_t wb = (w_inner_k + {cfg.bkv - 1}) / {cfg.bkv}; if (wb > inner_beg) inner_beg = wb; }}")
        if not cfg.causal:
            lines.append(f"    const int32_t w_full_hi = q0 + {cfg.window_size}, w_full_al = (w_full_hi > 0) ? (w_full_hi & ~({cfg.bkv} - 1)) : 0; if (w_full_al < k_full_end) k_full_end = w_full_al;")
    lines.append(f"    int32_t inner_end = k_full_end / {cfg.bkv}; if (inner_end > t_end) inner_end = t_end; if (inner_end < inner_beg) inner_end = inner_beg;")
    return lines


def _emit_fa_softmax_step(cfg: _FaConfig, *, is_inner: bool, sp_var: str = "sp", use_dyn_diag: bool = False, indent: str = "        ") -> list[str]:
    lines = [f"{indent}float rm0 = -1.0e30f, rm1 = -1.0e30f;", f"{indent}#pragma unroll", f"{indent}for (int n = 0; n < {cfg.kv_n8}; ++n) {{"]
    if is_inner and not cfg.has_softcap:
        lines.extend([
            f"{indent}    rm0 = fmaxf(rm0, fmaxf({sp_var}.s[n][0], {sp_var}.s[n][1]));",
            f"{indent}    rm1 = fmaxf(rm1, fmaxf({sp_var}.s[n][2], {sp_var}.s[n][3]));",
        ])
    else:
        if not is_inner:
            lines.append(f"{indent}    const int32_t kg_a = k0 + n * 8 + tid4 * 2, kg_b = kg_a + 1;")
        diag_term = "dyn_diag" if use_dyn_diag else str(cfg.causal_diag)
        def _logit(se: str, qe: str, ke: str) -> str:
            val = f"(tanhf({se} * {fmt_f32(cfg.scale / cfg.softcap)}) * {fmt_f32(cfg.softcap * _LOG2E)})" if cfg.has_softcap else f"({se} * {fmt_f32(cfg.scale_l2)})"
            if is_inner:
                return val
            conds = [f"{ke} >= KV_len", *([f"{ke} >= {qe} + {diag_term}"] if cfg.causal else []), *([f"{qe} - {ke} >= {cfg.window_size}"] if cfg.has_window else []), *([f"{ke} - {qe} >= {cfg.window_size}"] if (cfg.has_window and not cfg.causal) else [])]
            return f"(({' || '.join(conds)}) ? -1.0e30f : {val})"
        lines.extend([
            f"{indent}    {sp_var}.s[n][0] = {_logit(f'{sp_var}.s[n][0]', 'qg0', 'kg_a')}; {sp_var}.s[n][1] = {_logit(f'{sp_var}.s[n][1]', 'qg0', 'kg_b')};",
            f"{indent}    {sp_var}.s[n][2] = {_logit(f'{sp_var}.s[n][2]', 'qg1', 'kg_a')}; {sp_var}.s[n][3] = {_logit(f'{sp_var}.s[n][3]', 'qg1', 'kg_b')};",
            f"{indent}    rm0 = fmaxf(rm0, fmaxf({sp_var}.s[n][0], {sp_var}.s[n][1])); rm1 = fmaxf(rm1, fmaxf({sp_var}.s[n][2], {sp_var}.s[n][3]));",
        ])
    lines.extend([f"{indent}}}", *emit_xor_reduce_stmts("rm0", "max", SM120_QUAD_XOR_MASKS, indent=indent), *emit_xor_reduce_stmts("rm1", "max", SM120_QUAD_XOR_MASKS, indent=indent)])
    if is_inner and not cfg.has_softcap:
        lines.append(f"{indent}rm0 *= {fmt_f32(cfg.scale_l2)}; rm1 *= {fmt_f32(cfg.scale_l2)};")
    for rm, m, l, c0, c1 in (("rm0", "m0", "l0", "0", "1"), ("rm1", "m1", "l1", "2", "3")):
        lines.append(f"{indent}if ({rm} > -1.0e20f) {{ if ({m} <= -1.0e20f) {{ {m} = {rm}; }} else if ({rm} > {m}) {{ const float a = exp2f({m} - {rm}); {l} *= a;\n#pragma unroll\n{indent}    for (int d = 0; d < {cfg.d_n8}; ++d) {{ rO[d][{c0}] *= a; rO[d][{c1}] *= a; }} {m} = {rm}; }} }}")
    def _prob(se: str, me: str, nme: str) -> str:
        if is_inner and not cfg.has_softcap:
            return f"exp2f(fmaf({se}, {fmt_f32(cfg.scale_l2)}, {nme}))"
        return f"exp2f({se} - {me})" if is_inner else f"(({se} <= -1.0e20f) ? 0.0f : exp2f({se} - {me}))"
    lines.extend([
        f"{indent}const float nm0 = -m0, nm1 = -m1; (void)nm0; (void)nm1; float rs0 = 0.0f, rs1 = 0.0f;",
        f"{indent}#pragma unroll\n{indent}for (int ks = 0; ks < {cfg.kv_k16}; ++ks) {{",
        f"{indent}    const int n0 = 2 * ks, n1 = 2 * ks + 1;",
        f"{indent}    const float p00 = {_prob(f'{sp_var}.s[n0][0]', 'm0', 'nm0')}, p01 = {_prob(f'{sp_var}.s[n0][1]', 'm0', 'nm0')}, p02 = {_prob(f'{sp_var}.s[n0][2]', 'm1', 'nm1')}, p03 = {_prob(f'{sp_var}.s[n0][3]', 'm1', 'nm1')};",
        f"{indent}    const float p10 = {_prob(f'{sp_var}.s[n1][0]', 'm0', 'nm0')}, p11 = {_prob(f'{sp_var}.s[n1][1]', 'm0', 'nm0')}, p12 = {_prob(f'{sp_var}.s[n1][2]', 'm1', 'nm1')}, p13 = {_prob(f'{sp_var}.s[n1][3]', 'm1', 'nm1')};",
        f"{indent}    rs0 += (p00 + p01) + (p10 + p11); rs1 += (p02 + p03) + (p12 + p13);",
        f"{indent}    {sp_var}.p[ks][0] = pack_bf16x2(p00, p01); {sp_var}.p[ks][1] = pack_bf16x2(p02, p03); {sp_var}.p[ks][2] = pack_bf16x2(p10, p11); {sp_var}.p[ks][3] = pack_bf16x2(p12, p13);",
        f"{indent}}}",
        *emit_xor_reduce_stmts("rs0", "sum", SM120_QUAD_XOR_MASKS, indent=indent),
        *emit_xor_reduce_stmts("rs1", "sum", SM120_QUAD_XOR_MASKS, indent=indent),
        f"{indent}l0 += rs0; l1 += rs1;",
    ])
    return lines


def _emit_fa_q_stage_and_ldmatrix(swz_fn: str, *, row_step_var: str = "kv_row_step", indent: str = "    ") -> list[str]:
    return [
        f"{indent}{{ const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8; constexpr int Q_LOAD_ITERS = BQ / ROWS_PER_IT;",
        f"{indent}    #pragma unroll\n{indent}    for (int it = 0; it < Q_LOAD_ITERS; ++it) {{",
        f"{indent}        if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * {row_step_var});",
        f"{indent}        else cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0);",
        f"{indent}    }} }}",
        f"{indent}cp_async_commit(); cp_async_wait<0>(); __syncthreads();",
        f"{indent}uint32_t rQ[K_TILES][4]; const int q_ld_row = warp * 16 + (lane & 15), q_ld_hi = lane >> 4;",
        f"{indent}if (warp_active) {{\n#pragma unroll\n{indent}    for (int kt = 0; kt < K_TILES; ++kt) ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], &sK[q_ld_row * D16 + {swz_fn}(q_ld_row, kt * 2 + q_ld_hi)]); }}",
        f"{indent}__syncthreads();",
    ]


def _emit_fa_kv_cp_async_lambdas(inner_name: str, bound_name: str, zfill_ptr: str) -> list[str]:
    return [
        f"    auto {inner_name} = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step) {{\n#pragma unroll\n        for (int it = 0; it < LOAD_ITERS; ++it) cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step); }};",
        f"    auto {bound_name} = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step, int32_t r_start, int32_t r_max) {{\n#pragma unroll\n        for (int it = 0; it < LOAD_ITERS; ++it) {{ if (r_start + ld_r0 + it * ROWS_PER_IT < r_max) cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step); else cp_async_16B_zfill_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, {zfill_ptr}, 0); }} }};",
    ]


def _emit_fa_output_store(cfg: _FaConfig, *, batch_var: str, has_ep: bool, ep_call_suffix: str, partial_f32: bool = False) -> list[str]:
    ln2_lit = fmt_f32(_LN2)
    lines = ["    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f, inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;"]
    for ri, qg, mv, lv, il, c0, c1 in ((0, "qg0", "m0", "l0", "inv_l0", "0", "1"), (1, "qg1", "m1", "l1", "inv_l1", "2", "3")):
        if partial_f32:
            lines.extend([
                f"    if ({qg} < Q_len) {{",
                f"        float* row_o{ri} = O_part_b + static_cast<int64_t>({qg}) * HEAD_DIM;",
                f"        #pragma unroll\n        for (int d = 0; d < D_N8; ++d) {{ const int32_t c0 = d * 8 + tid4 * 2; row_o{ri}[c0] = rO[d][{c0}] * {il}; row_o{ri}[c0 + 1] = rO[d][{c1}] * {il}; }}",
                f"        if (tid4 == 0) LSE_part_b[{qg}] = ({lv} > 0.0f) ? ({mv} * {ln2_lit} + logf({lv})) : -__uint_as_float(0x7F800000U);",
                "    }",
            ])
        else:
            v0 = _ep_wrap(f"rO[d][{c0}] * {il}", "c0", f"row_off{ri} + c0", has_ep, ep_call_suffix)
            v1 = _ep_wrap(f"rO[d][{c1}] * {il}", "c0 + 1", f"row_off{ri} + c0 + 1", has_ep, ep_call_suffix)
            lse_st = [f"        if (LSE != nullptr && tid4 == 0) LSE[static_cast<int64_t>({batch_var}) * Q_len + {qg}] = ({lv} > 0.0f) ? ({mv} * {ln2_lit} + logf({lv})) : -__uint_as_float(0x7F800000U);"] if cfg.save_lse else []
            lines.extend([
                f"    if ({qg} < Q_len) {{",
                f"        const int64_t row_off{ri} = (static_cast<int64_t>({batch_var}) * Q_len + {qg}) * HEAD_DIM; uint16_t* row_o{ri} = O_b + static_cast<int64_t>({qg}) * HEAD_DIM;",
                f"        #pragma unroll\n        for (int d = 0; d < D_N8; ++d) {{ const int32_t c0 = d * 8 + tid4 * 2; *reinterpret_cast<uint32_t*>(row_o{ri} + c0) = pack_bf16x2({v0}, {v1}); }}",
                *lse_st,
                "    }",
            ])
    return lines


def _emit_fa_standard_tile_body(cfg: _FaConfig, *, is_inner: bool, qk_fn: str, pv_fn: str, sp_var: str = "sp") -> list[str]:
    ld_v = "        load_kv_inner(sV_base_u32, gV_cur, kv_row_step);" if is_inner else "        load_kv_bound(sV_base_u32, gV_cur, kv_row_step, k0, KV_len);"
    return [
        f"        const int32_t k0 = tile * {cfg.bkv}; cp_async_wait<0>(); __syncthreads();",
        ld_v, "        cp_async_commit(); gV_cur += kv_tile_step;",
        f"        union {{ float s[KV_N8][4]; uint32_t p[KV_K16][4]; }} {sp_var};",
        f"        if (warp_active) {{ {qk_fn}({sp_var}.s, rQ, sK_ld_base);",
        *_emit_fa_softmax_step(cfg, is_inner=is_inner, sp_var=sp_var),
        "        }",
        "        cp_async_wait<0>(); __syncthreads();",
        f"        if (tile + 1 < t_end) {{ if (tile + 1 >= inner_beg && tile + 1 < inner_end) load_kv_inner(sK_base_u32, gK_cur, kv_row_step); else load_kv_bound(sK_base_u32, gK_cur, kv_row_step, (tile + 1) * {cfg.bkv}, KV_len); cp_async_commit(); gK_cur += kv_tile_step; }}",
        f"        if (warp_active) {pv_fn}(rO, {sp_var}.p, sV_ld_base);",
    ]


def _emit_fa_3zone_loop(
    *, swz_fn: str, ptr_inits: list[str], first_tile_inner: str, first_tile_bound: str,
    advance_line: str, bound_body: list[str], inner_body: list[str],
    pre_ld_lines: list[str] = [], dual_u: bool = False,
) -> list[str]:
    """Emit shared 3-zone ``[t_beg..inner_beg, inner_beg..inner_end, inner_end..t_end]`` KV loop."""
    return [
        "    if (t_beg < t_end) {",
        *pre_ld_lines,
        *_emit_fa_ld_base_setup(swz_fn, dual_u=dual_u),
        *ptr_inits,
        f"        if (t_beg >= inner_beg && t_beg < inner_end) {{ {first_tile_inner} }} else {{ {first_tile_bound} }}",
        f"        cp_async_commit(); {advance_line}",
        "        for (int32_t tile = t_beg; tile < inner_beg; ++tile) {", *bound_body, "        }",
        "        for (int32_t tile = inner_beg; tile < inner_end; ++tile) {", *inner_body, "        }",
        "        for (int32_t tile = inner_end; tile < t_end; ++tile) {", *bound_body, "        }",
        "    }",
    ]


def _emit_fa_common_thread_and_ro_init() -> list[str]:
    return [
        "    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        "    const int32_t qg0 = q0 + warp * 16 + gid, qg1 = qg0 + 8; const bool warp_active = (q0 + warp * 16 < Q_len);",
        "    const int ld_r0 = tid / D16, ld_c16 = tid - ld_r0 * D16;",
    ]


def _emit_fa_ro_zero_init() -> list[str]:
    return [
        "    float rO[D_N8][4];",
        "    #pragma unroll\n    for (int d = 0; d < D_N8; ++d) { rO[d][0] = 0.0f; rO[d][1] = 0.0f; rO[d][2] = 0.0f; rO[d][3] = 0.0f; }",
        "    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;",
    ]


def _emit_fa_ld_base_setup(swz_fn: str, *, dual_u: bool = False) -> list[str]:
    decls = "        uint32_t sK_ld_base[4], sU0_ld_base[4], sU1_ld_base[4];" if dual_u else "        uint32_t sK_ld_base[4], sV_ld_base[4];"
    assigns = [
        f"            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + {swz_fn}(k_r_off, t4 * 2 + k_c_off)]);",
        *(
            [
                f"            sU0_ld_base[t4] = cvta_shared_u32(&sU0[v_r_off * D16 + {swz_fn}(v_r_off, t4 * 2 + v_c_off)]);",
                f"            sU1_ld_base[t4] = cvta_shared_u32(&sU1[v_r_off * D16 + {swz_fn}(v_r_off, t4 * 2 + v_c_off)]);",
            ] if dual_u else [f"            sV_ld_base[t4] = cvta_shared_u32(&sV[v_r_off * D16 + {swz_fn}(v_r_off, t4 * 2 + v_c_off)]);"]
        ),
    ]
    return [
        decls,
        "        const int k_mat = lane >> 3, k_r_off = (k_mat >> 1) * 8 + (lane & 7), k_c_off = k_mat & 1, v_r_off = lane & 15, v_c_off = lane >> 4;",
        "        #pragma unroll\n        for (int t4 = 0; t4 < 4; ++t4) {", *assigns, "        }",
    ]


def lower_tc_mixed_radix_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None,
    mr_expr: Any,
    *,
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
    stages: int = 2,
    plan: ParetoTilePlan | None = None,
    out_bf16: bool | None = None,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
) -> Sm120JitKernelSource:
    """Native SM120 ``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`` mixed-radix / Ozaki TC GEMM."""
    eff_plan = _resolve_plan(prog, plan)
    eff_out_bf16 = _resolve_out_bf16(prog, out_bf16)
    eff_eps = _collect_epilogues(prog, epilogue_ops)
    ep_fn, ep_params, ep_feats, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=eff_out_bf16)
    ra, rw = max(1, int(mr_expr.row_pack)), max(1, int(mr_expr.col_pack))
    ba, bw = max(1, int(mr_expr.base_a)), max(2, int(mr_expr.base_w))
    kw = max(32, int(mr_expr.k_window) if int(mr_expr.k_window) > 0 else 64)
    kname = sanitize_ident(kernel_name or f"sm120_tc_mr{ra}x{rw}_ba{ba}_bw{bw}_{bm}x{bn}x{bk}")
    o_ty = "uint16_t" if eff_out_bf16 else "float"
    params: list[tuple[str, str, str]] = [
        ("const int8_t* __restrict__ A", "A", "ptr"),
        ("const float* __restrict__ SA", "SA", "ptr"),
        ("const int8_t* __restrict__ W", "W", "ptr"),
        ("const float* __restrict__ SW", "SW", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32"),
        *ep_params,
    ]
    s8_helper = """
__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ int32_t mr_round_div(int32_t v, int32_t b) {
    int32_t h = b >> 1;
    return (v >= 0) ? ((v + h) / b) : ((v - h) / b);
}
"""
    sig = ",\n    ".join(p[0] for p in params)
    body = [
        f'extern "C" __global__ void __launch_bounds__(128)\n{kname}(\n    {sig}) {{',
        f"    constexpr int RA = {ra}, RW = {rw}, BA = {ba}, BW = {bw}, KW = {kw};",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;",
        f"    const int32_t m_tile = static_cast<int32_t>(blockIdx.y) * {bm}, n_tile = static_cast<int32_t>(blockIdx.x) * {bn};",
        "    const int32_t n_pk_tot = N / RW, m_pk_tot = (M + RA - 1) / RA;",
        "    const int32_t g_r = lane >> 2, g_c = (lane & 3) * 2;",
        f"    for (int32_t wm_off = warp * 16; wm_off < {bm}; wm_off += 64) {{",
        f"      for (int32_t wn_off = 0; wn_off < {bn}; wn_off += 8) {{",
        "        const int32_t m_pk_base = (m_tile + wm_off) / RA, n_pk_base = (n_tile + wn_off) / RW;",
        "        float f_acc[4][RA][RW];",
        "        #pragma unroll",
        "        for (int e = 0; e < 4; ++e) for (int u = 0; u < RA; ++u) for (int v = 0; v < RW; ++v) f_acc[e][u][v] = 0.0f;",
        "        for (int32_t kw0 = 0; kw0 < K; kw0 += KW) {",
        "          int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;",
        "          const int32_t kw_end = (kw0 + KW < K) ? (kw0 + KW) : K;",
        "          for (int32_t k0 = kw0; k0 < kw_end; k0 += 32) {",
        "            const int32_t k_g = k0 + (lane & 3) * 4;",
        "            auto ld4 = [&](const int8_t* base, int32_t row, int32_t lim_r, int32_t k_off) -> uint32_t {",
        "              if (row >= lim_r || k_off + 3 >= K) return 0u;",
        "              return *reinterpret_cast<const uint32_t*>(base + static_cast<int64_t>(row) * K + k_off);",
        "            };",
        "            uint32_t a0 = ld4(A, m_pk_base + g_r, m_pk_tot, k_g), a1 = ld4(A, m_pk_base + g_r + 8, m_pk_tot, k_g);",
        "            uint32_t a2 = ld4(A, m_pk_base + g_r, m_pk_tot, k_g + 16), a3 = ld4(A, m_pk_base + g_r + 8, m_pk_tot, k_g + 16);",
        "            uint32_t b0 = ld4(W, n_pk_base + g_r, n_pk_tot, k_g), b1 = ld4(W, n_pk_base + g_r, n_pk_tot, k_g + 16);",
        "            mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);",
        "          }",
        "          int32_t ds[4] = { d0, d1, d2, d3 };",
        "          #pragma unroll",
        "          for (int e = 0; e < 4; ++e) {",
        "            int32_t cur_w = ds[e];",
        "            for (int v = 0; v < RW; ++v) {",
        "              int32_t w_sl = (v + 1 < RW) ? (cur_w - mr_round_div(cur_w, BW) * BW) : cur_w;",
        "              if (v + 1 < RW) cur_w = mr_round_div(cur_w, BW);",
        "              int32_t cur_a = w_sl;",
        "              for (int u = 0; u < RA; ++u) {",
        "                int32_t dig = (u + 1 < RA) ? (cur_a - mr_round_div(cur_a, BA) * BA) : cur_a;",
        "                if (u + 1 < RA) cur_a = mr_round_div(cur_a, BA);",
        "                f_acc[e][u][v] += static_cast<float>(dig);",
        "              }",
        "            }",
        "          }",
        "        }",
        "        const int32_t mr_e[4] = { m_pk_base + g_r, m_pk_base + g_r, m_pk_base + g_r + 8, m_pk_base + g_r + 8 };",
        "        const int32_t nc_e[4] = { n_pk_base + g_c, n_pk_base + g_c + 1, n_pk_base + g_c, n_pk_base + g_c + 1 };",
        "        #pragma unroll",
        "        for (int e = 0; e < 4; ++e) {",
        "          for (int u = 0; u < RA; ++u) {",
        "            int32_t rm = mr_e[e] * RA + u;",
        "            if (rm >= M) continue;",
        "            float sa_v = SA[rm];",
        "            for (int v = 0; v < RW; ++v) {",
        "              int32_t cn = nc_e[e] * RW + v;",
        "              if (cn >= N) continue;",
        "              float val = f_acc[e][u][v] * sa_v * SW[cn];",
        f"              {'val = tc_epilogue(val, static_cast<int64_t>(rm) * N + cn, cn' + ep_call + ');' if ep_fn else ''}",
        f"              O[static_cast<int64_t>(rm) * N + cn] = {'f32_to_bf16(val)' if eff_out_bf16 else 'val'};",
        "            }",
        "          }",
        "        }",
        "      }",
        "    }",
        "}",
    ]
    return _build_tc_source(
        kernel_name=kname, helpers=[TC_NVRTC_PRELUDE, s8_helper, *ep_fn], body_lines=body,
        kernel_kind="tc_mixed_radix_s8_gemm", monoid_kind="sum",
        tile_config=(("bm", bm), ("bn", bn), ("bk", bk), ("stages", stages), ("row_pack", ra), ("col_pack", rw), ("base_a", ba), ("base_w", bw), ("k_window", kw)),
        epilogue_ops=eff_eps, params=params, default_block=(128, 1, 1), smem_bytes=0,
        features=["mma.sync.m16n8k32.s8", f"mixed_radix_{ra}x{rw}", f"base_a={ba}", f"base_w={bw}", f"k_window={kw}", *ep_feats],
        stage_role="tc_mixed_radix_s8_gemm", output_param_names=("O",), weight_param_names=("W", "SW"),
    )


def _emit_fa_fwd_kernel(
    ctx: _FaFwdCtx, *, kname: str, kernel_kind: str, swz_fn_name: str, qk_fn_name: str, pv_fn_name: str,
    smem_tiles: int, params: list[tuple[str, str, str]], extra_constexprs: list[str], smem_decls: list[str],
    header_setup: list[str], main_loop_lines: list[str], batch_var: str, tile_config: tuple[tuple[str, Any], ...],
    features: list[str], partial_f32: bool = False, swizzle_bits: int | None = None,
    swizzle_base: int | None = None, swizzle_shift: int | None = None, extra_helpers: Sequence[str] = (),
) -> Sm120JitKernelSource:
    """Composable forward TC-FlashAttention kernel assembler."""
    cfg = ctx.cfg
    smem_bytes = smem_tiles * cfg.bkv * cfg.d16 * 16
    swz_fn_decl, swz_tag = emit_smem_swizzle_fn(
        swz_fn_name, _build_smem_layout(cfg.bkv, cfg.head_dim, 2, plan=ctx.plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift)
    )
    ep_fn = [] if partial_f32 else ctx.ep_fn_lines
    ep_suf = "" if partial_f32 else ctx.ep_call_suffix
    eff_eps = () if partial_f32 else ctx.eff_eps
    sig_params = ",\n    ".join(p[0] for p in params)
    helpers = [
        TC_NVRTC_PRELUDE, swz_fn_decl, *extra_helpers, *ep_fn,
        *_emit_fa_qk_mma_fn(qk_fn_name, cfg.kv_n8, cfg.k_tiles, cfg.row16_bytes),
        *_emit_fa_pv_mma_fn(pv_fn_name, cfg.d_n8, cfg.kv_k16, cfg.row16_bytes),
    ]
    body_lines = [
        f'extern "C" __global__ void __launch_bounds__(128)\n{kname}(\n    {sig_params}) {{',
        f"    constexpr int BQ = {cfg.bq}, BKV = {cfg.bkv}, HEAD_DIM = {cfg.head_dim};",
        *extra_constexprs,
        f"    constexpr int D16 = {cfg.d16}, K_TILES = {cfg.k_tiles}, D_N8 = {cfg.d_n8}, KV_N8 = {cfg.kv_n8}, KV_K16 = {cfg.kv_k16};",
        f"    constexpr int ROWS_PER_IT = {cfg.rows_per_it}, LOAD_ITERS = {cfg.load_iters}; constexpr uint32_t SMEM_IT_BYTES = {cfg.smem_it_bytes}U;",
        "    extern __shared__ u128_t smem_raw[];",
        *smem_decls, *header_setup, *main_loop_lines,
        *_emit_fa_output_store(cfg, batch_var=batch_var, has_ep=bool(ep_fn), ep_call_suffix=ep_suf, partial_f32=partial_f32),
        "}",
    ]
    fa_outs = tuple(p[1] for p in params if p[2] == "ptr" and p[1] in ("O", "O_partial", "LSE", "LSE_partial"))
    return _build_tc_source(
        kernel_name=kname, helpers=helpers, body_lines=body_lines, kernel_kind=kernel_kind, monoid_kind="online_softmax",
        tile_config=tile_config, epilogue_ops=eff_eps, params=params, default_block=(128, 1, 1), smem_bytes=smem_bytes,
        features=[swz_tag if f == "__SWZ_TAG__" else f for f in features],
        stage_role="tc_splitkv_fa_s1" if kernel_kind == "tc_splitkv_fa_s1" else "tc_fa",
        output_param_names=fa_outs, weight_param_names=(),
    )


def lower_tc_fa_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, bq: int | None = None, bkv: int | None = None, head_dim: int | None = None,
    causal: bool | None = None, softcap: float | None = None, window_size: int | None = None, scale: float | None = None,
    causal_diag: int | None = None, save_lse: bool | None = None, epilogue_ops: Sequence[Any] = (), kernel_name: str | None = None,
    plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
    kv_codec: CodecExpr | None = None,
) -> Sm120JitKernelSource:
    """Lower a ``TileMonoidProgram`` ``ReduceNode(online_softmax)`` into SM120 TC FlashAttention."""
    ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=True)
    cfg = ctx.cfg
    eff_kvc = kv_codec if kv_codec is not None else (getattr(prog, "kv_codec", None) if prog is not None else None)
    kv_extra_helpers: list[str] = []
    kv_feats: list[str] = []
    if eff_kvc is not None:
        kv_micro = lower_codec_expr(eff_kvc, direction="decode", skip_fwht=bool(getattr(eff_kvc, "basis_hoisted_qk", True)))
        kv_extra_helpers.extend([NVRTC_FP16_HELPERS, FP8_FP4_CONVERT_HELPERS, emit_codec_cuda(kv_micro, "tc_fa_kv_codec_decode")])
        kv_feats.append(f"kv_codec:{eff_kvc.label()}")
    kname = sanitize_ident(kernel_name or f"sm120_tc_fa_{prog.name if prog is not None else 'fa'}_{'_'.join([f'd{cfg.head_dim}', f'q{cfg.bq}kv{cfg.bkv}', *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])}")
    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K", "K", "ptr"),
        ("const uint16_t* __restrict__ V", "V", "ptr"), ("uint16_t* __restrict__ O", "O", "ptr"),
        *([("float* __restrict__ LSE", "LSE", "ptr")] if cfg.save_lse else []),
        ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32"), *ctx.ep_params,
    ]
    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || q0 >= Q_len) return;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    uint16_t* O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_fa_swz16(ld_r0, ld_c16)]), sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_fa_swz16(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM, kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        *_emit_fa_kv_cp_async_lambdas("load_kv_inner", "load_kv_bound", "K_b"),
        *_emit_fa_q_stage_and_ldmatrix("tc_fa_swz16"),
        *_emit_fa_ro_zero_init(),
        *_emit_fa_kv_bounds(cfg),
    ]
    main_loop = _emit_fa_3zone_loop(
        swz_fn="tc_fa_swz16",
        ptr_inits=[
            "        const uint16_t* gK_cur = K_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;",
            "        const uint16_t* gV_cur = V_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        ],
        first_tile_inner="load_kv_inner(sK_base_u32, gK_cur, kv_row_step);",
        first_tile_bound="load_kv_bound(sK_base_u32, gK_cur, kv_row_step, t_beg * BKV, KV_len);",
        advance_line="gK_cur += kv_tile_step;",
        bound_body=_emit_fa_standard_tile_body(cfg, is_inner=False, qk_fn="tc_fa_qk_mma", pv_fn="tc_fa_pv_mma"),
        inner_body=_emit_fa_standard_tile_body(cfg, is_inner=True, qk_fn="tc_fa_qk_mma", pv_fn="tc_fa_pv_mma"),
    )
    return _emit_fa_fwd_kernel(
        ctx, kname=kname, kernel_kind="tc_fa", swz_fn_name="tc_fa_swz16", qk_fn_name="tc_fa_qk_mma", pv_fn_name="tc_fa_pv_mma",
        smem_tiles=2, params=params, extra_constexprs=[], smem_decls=["    u128_t* sK = smem_raw; u128_t* sV = smem_raw + BKV * D16;"],
        header_setup=header_setup, main_loop_lines=main_loop, batch_var="b",
        tile_config=(("bq", cfg.bq), ("bkv", cfg.bkv), ("head_dim", cfg.head_dim), ("causal", cfg.causal), ("causal_diag", cfg.causal_diag), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale), ("save_lse", cfg.save_lse), *( (("kv_codec", eff_kvc.label()),) if eff_kvc is not None else () )),
        features=["mma.sync.m16n8k16.bf16.qk", "mma.sync.m16n8k16.bf16.pv", "ldmatrix.m8n8.x4", "ldmatrix.m8n8.x4.trans", "cp.async.kv_double_buf", "__SWZ_TAG__", f"head_dim={cfg.head_dim}", f"tile={cfg.bq}x{cfg.bkv}", *_fa_guard_features(cfg), *(["save_lse"] if cfg.save_lse else []), *kv_feats, *ctx.ep_feats],
        swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift, extra_helpers=kv_extra_helpers,
    )


def lower_tc_fa_bwd_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, bq: int | None = None, bkv: int | None = None, head_dim: int | None = None,
    causal: bool | None = None, softcap: float | None = None, window_size: int | None = None, scale: float | None = None,
    causal_diag: int | None = None, kernel_name: str | None = None, plan: ParetoTilePlan | None = None,
    swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
) -> Sm120JitKernelSource:
    """Lower FlashAttention Backward (from ``adjoint_tile_monoid_program``) into SM120 TC CUDA."""
    eff_plan = _resolve_plan(prog, plan)
    eff_bq = int(eff_plan.bm) if (bq is None and eff_plan is not None) else int(64 if bq is None else bq)
    eff_bkv = int(eff_plan.bk) if (bkv is None and eff_plan is not None) else int(64 if bkv is None else bkv)
    cfg = _resolve_fa_config(prog, bq=eff_bq, bkv=eff_bkv, head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=False, default_save_lse=False, require_bkv64=True)
    kv_d16, q_k16, q_load_iters, p_row16_bytes = eff_bkv // 8, eff_bq // 16, eff_bq // cfg.rows_per_it, 16 * (eff_bkv // 8) * 16
    smem_bytes = (2 * eff_bkv * cfg.d16 + 2 * eff_bq * cfg.d16 + 2 * eff_bq * kv_d16) * 16 + 2 * eff_bq * 4
    kname = sanitize_ident(kernel_name or f"sm120_tc_fa_bwd_{prog.name if prog is not None else 'fa_bwd'}_{'_'.join([f'd{cfg.head_dim}', f'q{eff_bq}kv{eff_bkv}', *_fa_guard_tags(cfg, include_lse=False)])}")
    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K", "K", "ptr"),
        ("const uint16_t* __restrict__ V", "V", "ptr"), ("const uint16_t* __restrict__ O", "O", "ptr"),
        ("const uint16_t* __restrict__ dO", "dO", "ptr"), ("const float* __restrict__ LSE", "LSE", "ptr"),
        ("float* __restrict__ dQ", "dQ", "ptr"), ("float* __restrict__ dK", "dK", "ptr"), ("float* __restrict__ dV", "dV", "ptr"),
        ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32"),
    ]
    q_bounds = ["    int32_t q_beg = 0, q_end = Q_len;"]
    if cfg.causal:
        q_bounds.append(f"    const int32_t c_qbeg = kv0 - {cfg.causal_diag - 1}; if (c_qbeg > q_beg) q_beg = c_qbeg;")
    if cfg.has_window:
        q_bounds.append(f"    const int32_t w_qend = kv0 + {eff_bkv - 1 + cfg.window_size}; if (w_qend < q_end) q_end = w_qend;")
        if not cfg.causal:
            q_bounds.append(f"    const int32_t w_qbeg = kv0 - {cfg.window_size - 1}; if (w_qbeg > q_beg) q_beg = w_qbeg;")
    q_bounds.append(f"    const int32_t qt_beg = q_beg / {eff_bq}, qt_end = (q_end + {eff_bq - 1}) / {eff_bq};")

    scale_lit = fmt_f32(cfg.scale)
    cap_lit = fmt_f32(cfg.softcap) if cfg.has_softcap else ""
    s_inv_cap = fmt_f32(cfg.scale / cfg.softcap) if cfg.has_softcap else ""

    def _emit_p_elem(idx: int, qe: str, ke: str, le: str) -> list[str]:
        conds = [f"{qe} >= Q_len", f"{ke} >= KV_len", *([f"{ke} >= {qe} + {cfg.causal_diag}"] if cfg.causal else []), *([f"{qe} - {ke} >= {cfg.window_size}"] if cfg.has_window else []), *([f"{ke} - {qe} >= {cfg.window_size}"] if (cfg.has_window and not cfg.causal) else [])]
        mc = " || ".join(conds)
        if cfg.has_softcap:
            return [f"                float p{idx} = 0.0f, fac{idx} = 0.0f; if (!({mc}) && {le} > -1.0e20f) {{ const float t{idx} = tanhf(rS[n][{idx}] * {s_inv_cap}); p{idx} = expf({cap_lit} * t{idx} - {le}); fac{idx} = p{idx} * (1.0f - t{idx} * t{idx}); }} rS[n][{idx}] = fac{idx};"]
        return [f"                float p{idx} = 0.0f; if (!({mc}) && {le} > -1.0e20f) p{idx} = expf(rS[n][{idx}] * {scale_lit} - {le}); rS[n][{idx}] = p{idx};"]

    bwd_swz_decl, bwd_swz_tag = emit_smem_swizzle_fn("tc_fa_bwd_swz16", _build_smem_layout(eff_bkv, cfg.head_dim, 2, plan=eff_plan, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift))
    helpers = [
        TC_NVRTC_PRELUDE, bwd_swz_decl,
        emit_warp_reduce_helper("tc_bwd_warp_sum", "sum", _SM120_FULL_WARP_XOR_MASKS_DESC),
        *_emit_fa_qk_mma_fn("tc_fa_bwd_qk_mma", cfg.kv_n8, cfg.k_tiles, cfg.row16_bytes),
        *_emit_fa_pv_mma_fn("tc_fa_bwd_dq_mma", cfg.d_n8, cfg.kv_k16, cfg.row16_bytes, zero_init=True),
        f"__device__ __forceinline__ void tc_fa_bwd_dkv_mma(float (&rAcc)[{cfg.d_n8}][4], uint32_t sMatT_base, const uint32_t (&sB_trans_base)[4]) {{",
        f"    constexpr int DP_CNT = {cfg.d_n8 // 2}; constexpr uint32_t ROW16_BYTES = {cfg.row16_bytes}U, P_ROW16_BYTES = {p_row16_bytes}U;",
        f"    #pragma unroll\n    for (int qs = 0; qs < {q_k16}; ++qs) {{",
        "        uint32_t a0, a1, a2, a3; ldmatrix_x4_trans_u32(a0, a1, a2, a3, sMatT_base + static_cast<uint32_t>(qs) * P_ROW16_BYTES);",
        "        #pragma unroll\n        for (int dp = 0; dp < DP_CNT; ++dp) {",
        "            uint32_t b0, b1, b2, b3; ldmatrix_x4_trans_u32(b0, b1, b2, b3, sB_trans_base[dp & 3] + static_cast<uint32_t>((dp >> 2) * 128U + qs * ROW16_BYTES));",
        "            mma_bf16_m16n8k16(rAcc[2*dp][0], rAcc[2*dp][1], rAcc[2*dp][2], rAcc[2*dp][3], a0, a1, a2, a3, b0, b1);",
        "            mma_bf16_m16n8k16(rAcc[2*dp+1][0], rAcc[2*dp+1][1], rAcc[2*dp+1][2], rAcc[2*dp+1][3], a0, a1, a2, a3, b2, b3);",
        "        }",
        "    }",
        "}",
    ]
    sig = ",\n    ".join(p[0] for p in params)
    body = [
        f'extern "C" __global__ void __launch_bounds__(128)\n{kname}(\n    {sig}) {{',
        f"    constexpr int BQ = {eff_bq}, BKV = {eff_bkv}, HEAD_DIM = {cfg.head_dim}, D16 = {cfg.d16}, KV_D16 = {kv_d16};",
        f"    constexpr int K_TILES = {cfg.k_tiles}, D_N8 = {cfg.d_n8}, KV_N8 = {cfg.kv_n8}, KV_K16 = {cfg.kv_k16};",
        f"    constexpr int ROWS_PER_IT = {cfg.rows_per_it}, KV_LOAD_ITERS = {cfg.load_iters}, Q_LOAD_ITERS = {q_load_iters}; constexpr uint32_t SMEM_IT_BYTES = {cfg.smem_it_bytes}U;",
        "    extern __shared__ u128_t smem_raw[];",
        "    u128_t* sK = smem_raw, *sV = sK + BKV * D16, *sQ = sV + BKV * D16, *sdO = sQ + BQ * D16, *sP = sdO + BQ * D16, *sdS = sP + BQ * KV_D16;",
        "    float* sD = reinterpret_cast<float*>(sdS + BQ * KV_D16), *sLSE = sD + BQ;",
        "    const int32_t kv0 = static_cast<int32_t>(blockIdx.x) * BKV, b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || kv0 >= KV_len) return;",
        "    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;",
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *dO_b = dO + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const float* LSE_b = LSE + static_cast<int64_t>(b) * Q_len;",
        "    float* dQ_b = dQ + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *dK_b = dK + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *dV_b = dV + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const int ld_r0 = tid / D16, ld_c16 = tid - ld_r0 * D16; const int64_t row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]), sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sQ_base_u32 = cvta_shared_u32(&sQ[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]), sdO_base_u32 = cvta_shared_u32(&sdO[ld_r0 * D16 + tc_fa_bwd_swz16(ld_r0, ld_c16)]);",
        "    { const uint16_t* gK_cur = K_b + static_cast<int64_t>(kv0 + ld_r0) * HEAD_DIM + ld_c16 * 8, *gV_cur = V_b + static_cast<int64_t>(kv0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "        #pragma unroll\n        for (int it = 0; it < KV_LOAD_ITERS; ++it) {",
        "            if (kv0 + ld_r0 + it * ROWS_PER_IT < KV_len) { cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gK_cur + it * row_step); cp_async_16B_u32(sV_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gV_cur + it * row_step); }",
        "            else { cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, K_b, 0); cp_async_16B_zfill_u32(sV_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, V_b, 0); }",
        "        } }",
        "    cp_async_commit(); cp_async_wait<0>(); __syncthreads();",
        "    uint32_t sK_ld_base[4], sV_ld_base[4], sK_trans_base[4], sQ_trans_base[4], sdO_trans_base[4];",
        "    const int k_mat = lane >> 3, k_r_off = (k_mat >> 1) * 8 + (lane & 7), k_c_off = k_mat & 1, t_r_off = lane & 15, t_c_off = lane >> 4;",
        "    #pragma unroll\n    for (int t4 = 0; t4 < 4; ++t4) {",
        "        sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + tc_fa_bwd_swz16(k_r_off, t4 * 2 + k_c_off)]);",
        "        sV_ld_base[t4] = cvta_shared_u32(&sV[k_r_off * D16 + tc_fa_bwd_swz16(k_r_off, t4 * 2 + k_c_off)]);",
        "        sK_trans_base[t4] = cvta_shared_u32(&sK[t_r_off * D16 + tc_fa_bwd_swz16(t_r_off, t4 * 2 + t_c_off)]);",
        "        sQ_trans_base[t4] = cvta_shared_u32(&sQ[t_r_off * D16 + tc_fa_bwd_swz16(t_r_off, t4 * 2 + t_c_off)]);",
        "        sdO_trans_base[t4] = cvta_shared_u32(&sdO[t_r_off * D16 + tc_fa_bwd_swz16(t_r_off, t4 * 2 + t_c_off)]);",
        "    }",
        "    const int pt_c = warp * 2 + k_c_off, q_ld_row = warp * 16 + (lane & 15), q_ld_hi = lane >> 4;",
        "    const uint32_t sP_t_base = cvta_shared_u32(&sP[k_r_off * KV_D16 + tc_fa_bwd_swz16(k_r_off, pt_c)]), sdS_t_base = cvta_shared_u32(&sdS[k_r_off * KV_D16 + tc_fa_bwd_swz16(k_r_off, pt_c)]);",
        "    float rdK[D_N8][4], rdV[D_N8][4];",
        "    #pragma unroll\n    for (int d = 0; d < D_N8; ++d) { rdK[d][0]=rdK[d][1]=rdK[d][2]=rdK[d][3]=0.0f; rdV[d][0]=rdV[d][1]=rdV[d][2]=rdV[d][3]=0.0f; }",
        *q_bounds,
        "    for (int32_t q_tile = qt_beg; q_tile < qt_end; ++q_tile) {",
        "        const int32_t q0 = q_tile * BQ;",
        "        { const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8, *gdO_cur = dO_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        "            #pragma unroll\n            for (int it = 0; it < Q_LOAD_ITERS; ++it) {",
        "                if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) { cp_async_16B_u32(sQ_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * row_step); cp_async_16B_u32(sdO_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gdO_cur + it * row_step); }",
        "                else { cp_async_16B_zfill_u32(sQ_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0); cp_async_16B_zfill_u32(sdO_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, dO_b, 0); }",
        "            } }",
        "        cp_async_commit();",
        "        #pragma unroll\n        for (int r_it = 0; r_it < 16; ++r_it) {",
        "            const int r_loc = warp * 16 + r_it; const int32_t qg = q0 + r_loc; float d_acc = 0.0f;",
        f"            if (qg < Q_len) {{ const uint16_t* o_row = O_b + static_cast<int64_t>(qg) * HEAD_DIM, *do_row = dO_b + static_cast<int64_t>(qg) * HEAD_DIM;\n#pragma unroll\n                for (int u = 0; u < {cfg.head_dim // 32}; ++u) {{ const int c = lane + u * 32; d_acc = fmaf(bf16_to_f32(do_row[c]), bf16_to_f32(o_row[c]), d_acc); }} }}",
        "            d_acc = tc_bwd_warp_sum(d_acc); if (lane == 0) { sD[r_loc] = d_acc; sLSE[r_loc] = (qg < Q_len) ? LSE_b[qg] : -1.0e30f; }",
        "        }",
        "        cp_async_wait<0>(); __syncthreads();",
        "        {",
        "            uint32_t rQ[K_TILES][4];\n#pragma unroll\n            for (int kt = 0; kt < K_TILES; ++kt) ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], &sQ[q_ld_row * D16 + tc_fa_bwd_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
        "            float rS[KV_N8][4]; tc_fa_bwd_qk_mma(rS, rQ, sK_ld_base);",
        "            const int r0_loc = warp * 16 + gid, r1_loc = r0_loc + 8; const int32_t qg0 = q0 + r0_loc, qg1 = q0 + r1_loc;",
        "            const float lse0 = sLSE[r0_loc], lse1 = sLSE[r1_loc], D0 = sD[r0_loc], D1 = sD[r1_loc];",
        "            #pragma unroll\n            for (int n = 0; n < KV_N8; ++n) {",
        "                const int32_t kg_a = kv0 + n * 8 + tid4 * 2, kg_b = kg_a + 1;",
        *_emit_p_elem(0, "qg0", "kg_a", "lse0"), *_emit_p_elem(1, "qg0", "kg_b", "lse0"),
        *_emit_p_elem(2, "qg1", "kg_a", "lse1"), *_emit_p_elem(3, "qg1", "kg_b", "lse1"),
        "                reinterpret_cast<uint32_t*>(&sP[r0_loc * KV_D16 + tc_fa_bwd_swz16(r0_loc, n)])[tid4] = pack_bf16x2(p0, p1);",
        "                reinterpret_cast<uint32_t*>(&sP[r1_loc * KV_D16 + tc_fa_bwd_swz16(r1_loc, n)])[tid4] = pack_bf16x2(p2, p3);",
        "            }",
        "            uint32_t rdO[K_TILES][4];\n#pragma unroll\n            for (int kt = 0; kt < K_TILES; ++kt) ldmatrix_x4(rdO[kt][0], rdO[kt][1], rdO[kt][2], rdO[kt][3], &sdO[q_ld_row * D16 + tc_fa_bwd_swz16(q_ld_row, kt * 2 + q_ld_hi)]);",
        "            float rdP[KV_N8][4]; tc_fa_bwd_qk_mma(rdP, rdO, sV_ld_base); uint32_t r_ds[KV_K16][4];",
        "            #pragma unroll\n            for (int ks = 0; ks < KV_K16; ++ks) {",
        "                const int n0 = 2 * ks, n1 = 2 * ks + 1;",
        "                const uint32_t pk00 = pack_bf16x2(rS[n0][0]*(rdP[n0][0]-D0), rS[n0][1]*(rdP[n0][1]-D0)), pk02 = pack_bf16x2(rS[n0][2]*(rdP[n0][2]-D1), rS[n0][3]*(rdP[n0][3]-D1));",
        "                const uint32_t pk10 = pack_bf16x2(rS[n1][0]*(rdP[n1][0]-D0), rS[n1][1]*(rdP[n1][1]-D0)), pk12 = pack_bf16x2(rS[n1][2]*(rdP[n1][2]-D1), rS[n1][3]*(rdP[n1][3]-D1));",
        "                r_ds[ks][0] = pk00; r_ds[ks][1] = pk02; r_ds[ks][2] = pk10; r_ds[ks][3] = pk12;",
        "                reinterpret_cast<uint32_t*>(&sdS[r0_loc * KV_D16 + tc_fa_bwd_swz16(r0_loc, n0)])[tid4] = pk00; reinterpret_cast<uint32_t*>(&sdS[r1_loc * KV_D16 + tc_fa_bwd_swz16(r1_loc, n0)])[tid4] = pk02;",
        "                reinterpret_cast<uint32_t*>(&sdS[r0_loc * KV_D16 + tc_fa_bwd_swz16(r0_loc, n1)])[tid4] = pk10; reinterpret_cast<uint32_t*>(&sdS[r1_loc * KV_D16 + tc_fa_bwd_swz16(r1_loc, n1)])[tid4] = pk12;",
        "            }",
        "            float rdQ[D_N8][4]; tc_fa_bwd_dq_mma(rdQ, r_ds, sK_trans_base);",
        f"            if (qg0 < Q_len) {{ float* dq_row = dQ_b + static_cast<int64_t>(qg0) * HEAD_DIM;\n#pragma unroll\n                for (int d = 0; d < D_N8; ++d) {{ const int c0 = d * 8 + tid4 * 2; atomicAdd(dq_row + c0, rdQ[d][0] * {scale_lit}); atomicAdd(dq_row + c0 + 1, rdQ[d][1] * {scale_lit}); }} }}",
        f"            if (qg1 < Q_len) {{ float* dq_row = dQ_b + static_cast<int64_t>(qg1) * HEAD_DIM;\n#pragma unroll\n                for (int d = 0; d < D_N8; ++d) {{ const int c0 = d * 8 + tid4 * 2; atomicAdd(dq_row + c0, rdQ[d][2] * {scale_lit}); atomicAdd(dq_row + c0 + 1, rdQ[d][3] * {scale_lit}); }} }}",
        "        }",
        "        __syncthreads(); tc_fa_bwd_dkv_mma(rdV, sP_t_base, sdO_trans_base); tc_fa_bwd_dkv_mma(rdK, sdS_t_base, sQ_trans_base); __syncthreads();",
        "    }",
        "    const int32_t kvg0 = kv0 + warp * 16 + gid, kvg1 = kvg0 + 8;",
        f"    if (kvg0 < KV_len) {{ float* dk_r = dK_b + static_cast<int64_t>(kvg0) * HEAD_DIM, *dv_r = dV_b + static_cast<int64_t>(kvg0) * HEAD_DIM;\n#pragma unroll\n        for (int d = 0; d < D_N8; ++d) {{ const int c0 = d * 8 + tid4 * 2; dk_r[c0] = rdK[d][0] * {scale_lit}; dk_r[c0+1] = rdK[d][1] * {scale_lit}; dv_r[c0] = rdV[d][0]; dv_r[c0+1] = rdV[d][1]; }} }}",
        f"    if (kvg1 < KV_len) {{ float* dk_r = dK_b + static_cast<int64_t>(kvg1) * HEAD_DIM, *dv_r = dV_b + static_cast<int64_t>(kvg1) * HEAD_DIM;\n#pragma unroll\n        for (int d = 0; d < D_N8; ++d) {{ const int c0 = d * 8 + tid4 * 2; dk_r[c0] = rdK[d][2] * {scale_lit}; dk_r[c0+1] = rdK[d][3] * {scale_lit}; dv_r[c0] = rdV[d][2]; dv_r[c0+1] = rdV[d][3]; }} }}",
        "}",
    ]
    feats = [
        "mma.sync.m16n8k16.bf16.fa_bwd_5gemm", "ldmatrix.m8n8.x4", "ldmatrix.m8n8.x4.trans", "fused_D_dot", bwd_swz_tag,
        f"head_dim={cfg.head_dim}", f"tile={eff_bq}x{eff_bkv}",
        *([f"causal(diag={cfg.causal_diag})"] if cfg.causal else []),
        *([f"window({cfg.window_size})"] if cfg.has_window else []),
        *([f"softcap_deriv({cfg.softcap:g})"] if cfg.has_softcap else []),
    ]
    return _build_tc_source(
        kernel_name=kname, helpers=helpers, body_lines=body, kernel_kind="tc_fa_bwd", monoid_kind="online_softmax",
        tile_config=(("bq", eff_bq), ("bkv", eff_bkv), ("head_dim", cfg.head_dim), ("causal", cfg.causal), ("causal_diag", cfg.causal_diag), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale)),
        epilogue_ops=(), params=params, default_block=(128, 1, 1), smem_bytes=smem_bytes, features=feats,
        stage_role="tc_fa_bwd", output_param_names=("dQ", "dK", "dV"), weight_param_names=(),
    )


def lower_tc_paged_fa_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, bq: int | None = None, bkv: int | None = None, head_dim: int | None = None,
    page_size: int | None = None, num_q_heads: int | None = None, num_kv_heads: int | None = None,
    causal: bool | None = None, softcap: float | None = None, window_size: int | None = None, scale: float | None = None,
    causal_diag: int | None = None, save_lse: bool | None = None, epilogue_ops: Sequence[Any] = (), kernel_name: str | None = None,
    plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
) -> Sm120JitKernelSource:
    """Lower Paged-KV FlashAttention (``IndirectTileDomain(mode='paged_kv')``) to SM120 TC CUDA."""
    ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=False)
    cfg = ctx.cfg
    ir_ps, ir_hq, ir_hkv = 16, 1, 1
    if prog is not None:
        meta = dict(prog.metadata)
        ir_ps = int(prog.indirect_domain.page_size) if (prog.indirect_domain is not None and prog.indirect_domain.page_size > 0) else int(meta.get("page_size", 16))
        ir_hq = int(meta.get("num_q_heads", 1))
        ir_hkv = int(meta.get("num_kv_heads", ir_hq))
    eff_ps = int(ir_ps if page_size is None else page_size)
    if eff_ps < 1:
        raise ValueError(f"page_size must be >= 1, got page_size={eff_ps}")
    eff_hq, eff_hkv = max(1, int(ir_hq if num_q_heads is None else num_q_heads)), max(1, int(ir_hkv if num_kv_heads is None else num_kv_heads))
    if eff_hq % eff_hkv != 0:
        raise ValueError(f"num_q_heads ({eff_hq}) must be divisible by num_kv_heads ({eff_hkv})")
    gqa_ratio = eff_hq // eff_hkv
    kname = sanitize_ident(kernel_name or f"sm120_tc_paged_fa_{prog.name if prog is not None else 'paged_fa'}_{'_'.join([f'd{cfg.head_dim}', f'p{eff_ps}', f'hq{eff_hq}hkv{eff_hkv}', f'q{cfg.bq}kv{cfg.bkv}', *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])}")

    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K_cache", "K_cache", "ptr"),
        ("const uint16_t* __restrict__ V_cache", "V_cache", "ptr"), ("const int32_t* __restrict__ block_tables", "block_tables", "ptr"),
        ("const int32_t* __restrict__ seq_lens", "seq_lens", "ptr"), ("uint16_t* __restrict__ O", "O", "ptr"),
        *([("float* __restrict__ LSE", "LSE", "ptr")] if cfg.save_lse else []),
        ("int32_t batch_seqs", "batch_seqs", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t max_pages", "max_pages", "i32"), *ctx.ep_params,
    ]
    diag_expr = f"{int(causal_diag)}" if causal_diag is not None else "((KV_len >= Q_len) ? (KV_len - Q_len + 1) : 1)"
    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, b_flat = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t b_seq = b_flat / NUM_Q_HEADS, h_q = b_flat - b_seq * NUM_Q_HEADS, h_kv = h_q / GQA_RATIO;",
        "    if (b_seq >= batch_seqs || q0 >= Q_len) return;",
        "    const int32_t KV_len = seq_lens[b_seq]; const int32_t* bt = block_tables + static_cast<int64_t>(b_seq) * max_pages;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b_flat) * Q_len * HEAD_DIM; uint16_t* O_b = O + static_cast<int64_t>(b_flat) * Q_len * HEAD_DIM;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_pfa_swz16(ld_r0, ld_c16)]), sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_pfa_swz16(ld_r0, ld_c16)]);",
        "    const int64_t q_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    auto load_paged_kv = [&](uint32_t smem_base, const uint16_t* cache_ptr, int32_t k_start) {",
        "        #pragma unroll\n        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            const int32_t k_row = k_start + ld_r0 + it * ROWS_PER_IT;",
        "            if (k_row < KV_len) { const int32_t page_idx = k_row / PAGE_SIZE, page_off = k_row - page_idx * PAGE_SIZE, phys_blk = bt[page_idx]; const int64_t phys_row = (static_cast<int64_t>(phys_blk) * NUM_KV_HEADS + h_kv) * PAGE_SIZE + page_off; cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, cache_ptr + phys_row * HEAD_DIM + ld_c16 * 8); }",
        "            else cp_async_16B_zfill_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, cache_ptr, 0);",
        "        }",
        "    };",
        *_emit_fa_q_stage_and_ldmatrix("tc_pfa_swz16", row_step_var="q_row_step"),
        *_emit_fa_ro_zero_init(),
        *_emit_fa_kv_bounds(cfg, diag_expr=diag_expr, compute_inner=False),
    ]
    main_loop = [
        "    if (t_beg < t_end) {",
        *_emit_fa_ld_base_setup("tc_pfa_swz16"),
        "        load_paged_kv(sK_base_u32, K_cache, t_beg * BKV); cp_async_commit();",
        "        for (int32_t tile = t_beg; tile < t_end; ++tile) {",
        "            const int32_t k0 = tile * BKV; cp_async_wait<0>(); __syncthreads();",
        "            load_paged_kv(sV_base_u32, V_cache, k0); cp_async_commit();",
        "            union { float s[KV_N8][4]; uint32_t p[KV_K16][4]; } sp;",
        "            if (warp_active) { tc_pfa_qk_mma(sp.s, rQ, sK_ld_base);",
        *_emit_fa_softmax_step(cfg, is_inner=False, use_dyn_diag=True, indent="                "),
        "            }",
        "            cp_async_wait<0>(); __syncthreads();",
        "            if (tile + 1 < t_end) { load_paged_kv(sK_base_u32, K_cache, (tile + 1) * BKV); cp_async_commit(); }",
        "            if (warp_active) tc_pfa_pv_mma(rO, sp.p, sV_ld_base);",
        "        }",
        "    }",
    ]
    return _emit_fa_fwd_kernel(
        ctx, kname=kname, kernel_kind="tc_paged_fa", swz_fn_name="tc_pfa_swz16", qk_fn_name="tc_pfa_qk_mma", pv_fn_name="tc_pfa_pv_mma",
        smem_tiles=2, params=params, extra_constexprs=[f"    constexpr int PAGE_SIZE = {eff_ps}, NUM_Q_HEADS = {eff_hq}, NUM_KV_HEADS = {eff_hkv}, GQA_RATIO = {gqa_ratio};"],
        smem_decls=["    u128_t* sK = smem_raw; u128_t* sV = smem_raw + BKV * D16;"], header_setup=header_setup, main_loop_lines=main_loop, batch_var="b_flat",
        tile_config=(("bq", cfg.bq), ("bkv", cfg.bkv), ("head_dim", cfg.head_dim), ("page_size", eff_ps), ("num_q_heads", eff_hq), ("num_kv_heads", eff_hkv), ("causal", cfg.causal), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale), ("save_lse", cfg.save_lse)),
        features=["mma.sync.m16n8k16.bf16.paged_qk", "mma.sync.m16n8k16.bf16.paged_pv", "indirect:paged_kv", "ldmatrix.m8n8.x4", "ldmatrix.m8n8.x4.trans", "cp.async.paged_kv_double_buf", "__SWZ_TAG__", f"head_dim={cfg.head_dim}", f"page_size={eff_ps}", f"gqa={eff_hq}:{eff_hkv}", f"tile={cfg.bq}x{cfg.bkv}", *_fa_guard_features(cfg, dynamic_diag=True), *(["save_lse"] if cfg.save_lse else []), *ctx.ep_feats],
        swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
    )


def lower_tc_splitkv_fa_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, split_kv: int | None = None, bq: int | None = None, bkv: int | None = None,
    head_dim: int | None = None, causal: bool | None = None, softcap: float | None = None, window_size: int | None = None,
    scale: float | None = None, causal_diag: int | None = None, save_lse: bool = True, epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None, plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None,
    swizzle_base: int | None = None, swizzle_shift: int | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Lower 2-stage Split-KV SM120 Tensor-Core FlashDecoding (``C1_ONLINE_SOFTMAX``)."""
    ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=True)
    cfg = ctx.cfg
    eff_skv = int(ctx.plan.split_factor) if (split_kv is None and ctx.plan is not None) else int(4 if split_kv is None else split_kv)
    if eff_skv < 1:
        raise ValueError(f"split_kv must be >= 1, got split_kv={split_kv}")
    kbase = sanitize_ident(kernel_name or f"sm120_tc_splitkv_{prog.name if prog is not None else 'fa'}_{'_'.join([f'skv{eff_skv}', f'd{cfg.head_dim}', f'q{cfg.bq}kv{cfg.bkv}', *_fa_guard_tags(cfg, include_lse=False)])}")
    s1_name, s2_name = sanitize_ident(f"{kbase}_s1_partial"), sanitize_ident(f"{kbase}_s2_combine")

    s1_params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K", "K", "ptr"),
        ("const uint16_t* __restrict__ V", "V", "ptr"), ("float* __restrict__ O_partial", "O_partial", "ptr"),
        ("float* __restrict__ LSE_partial", "LSE_partial", "ptr"),
        ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32"),
    ]
    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, sp = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch || sp >= SPLIT_KV || q0 >= Q_len) return;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM, *V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const int64_t part_bh = static_cast<int64_t>(sp) * batch + b; float* O_part_b = O_partial + part_bh * Q_len * HEAD_DIM, *LSE_part_b = LSE_partial + part_bh * Q_len;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_skv_swz16(ld_r0, ld_c16)]), sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_skv_swz16(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM, kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        *_emit_fa_kv_cp_async_lambdas("load_kv_inner", "load_kv_bound", "K_b"),
        *_emit_fa_ro_zero_init(),
        *_emit_fa_kv_bounds(cfg, split_kv=eff_skv),
    ]
    main_loop = _emit_fa_3zone_loop(
        swz_fn="tc_skv_swz16",
        pre_ld_lines=_emit_fa_q_stage_and_ldmatrix("tc_skv_swz16", indent="        "),
        ptr_inits=[
            "        const uint16_t* gK_cur = K_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;",
            "        const uint16_t* gV_cur = V_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        ],
        first_tile_inner="load_kv_inner(sK_base_u32, gK_cur, kv_row_step);",
        first_tile_bound="load_kv_bound(sK_base_u32, gK_cur, kv_row_step, t_beg * BKV, KV_len);",
        advance_line="gK_cur += kv_tile_step;",
        bound_body=_emit_fa_standard_tile_body(cfg, is_inner=False, qk_fn="tc_skv_qk_mma", pv_fn="tc_skv_pv_mma", sp_var="sp_u"),
        inner_body=_emit_fa_standard_tile_body(cfg, is_inner=True, qk_fn="tc_skv_qk_mma", pv_fn="tc_skv_pv_mma", sp_var="sp_u"),
    )
    common_feats = [f"split_kv={eff_skv}", f"head_dim={cfg.head_dim}", f"tile={cfg.bq}x{cfg.bkv}", *_fa_guard_features(cfg)]
    stage1 = _emit_fa_fwd_kernel(
        ctx, kname=s1_name, kernel_kind="tc_splitkv_fa_s1", swz_fn_name="tc_skv_swz16", qk_fn_name="tc_skv_qk_mma", pv_fn_name="tc_skv_pv_mma",
        smem_tiles=2, params=s1_params, extra_constexprs=[f"    constexpr int SPLIT_KV = {eff_skv};"],
        smem_decls=["    u128_t* sK = smem_raw; u128_t* sV = smem_raw + BKV * D16;"], header_setup=header_setup, main_loop_lines=main_loop, batch_var="b",
        tile_config=(("split_kv", eff_skv), ("bq", cfg.bq), ("bkv", cfg.bkv), ("head_dim", cfg.head_dim), ("causal", cfg.causal), ("causal_diag", cfg.causal_diag), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale)),
        features=["mma.sync.m16n8k16.bf16.qk", "mma.sync.m16n8k16.bf16.pv", "ldmatrix.m8n8.x4", "ldmatrix.m8n8.x4.trans", "cp.async.kv_double_buf", "__SWZ_TAG__", "empty_partition_neginf_safe", *common_feats],
        partial_f32=True, swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
    )

    s2_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ O_partial", "O_partial", "ptr"), ("const float* __restrict__ LSE_partial", "LSE_partial", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"), *([("float* __restrict__ LSE", "LSE", "ptr")] if save_lse else []),
        ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), *ctx.ep_params,
    ]
    ep_expr = _ep_wrap("out_val", "d", "out_idx", bool(ctx.ep_fn_lines), ctx.ep_call_suffix)
    s2_body = [
        f'extern "C" __global__ void __launch_bounds__({cfg.head_dim})\n{s2_name}(\n    ' + ",\n    ".join(p[0] for p in s2_params) + ") {",
        f"    constexpr int SPLIT_KV = {eff_skv}, HEAD_DIM = {cfg.head_dim};",
        "    const int32_t q = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y), d = static_cast<int32_t>(threadIdx.x);",
        "    if (b >= batch || q >= Q_len || d >= HEAD_DIM) return;",
        "    const int64_t bh_q_stride = static_cast<int64_t>(batch) * Q_len, lse_off = static_cast<int64_t>(b) * Q_len + q;",
        "    float lse_vals[SPLIT_KV], m_max = -__uint_as_float(0x7F800000U);",
        "    #pragma unroll\n    for (int sp = 0; sp < SPLIT_KV; ++sp) { const float lv = LSE_partial[static_cast<int64_t>(sp) * bh_q_stride + lse_off]; lse_vals[sp] = lv; if (lv > -1.0e30f && lv > m_max) m_max = lv; }",
        "    float acc = 0.0f, sum_w = 0.0f, final_lse = -__uint_as_float(0x7F800000U);",
        "    if (m_max > -1.0e30f) {",
        "        #pragma unroll\n        for (int sp = 0; sp < SPLIT_KV; ++sp) { const float lv = lse_vals[sp]; if (lv > -1.0e30f) { const float w = expf(lv - m_max); sum_w += w; acc = fmaf(w, O_partial[(static_cast<int64_t>(sp) * bh_q_stride + lse_off) * HEAD_DIM + d], acc); } }",
        "        final_lse = (sum_w > 0.0f) ? (m_max + logf(sum_w)) : -__uint_as_float(0x7F800000U);",
        "    }",
        "    const float out_val = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f; const int64_t out_idx = lse_off * HEAD_DIM + d; (void)out_idx;",
        f"    O[out_idx] = f32_to_bf16_rn({ep_expr});",
        *(["    if (d == 0 && LSE != nullptr) LSE[lse_off] = final_lse;"] if save_lse else []),
        "}",
    ]
    stage2 = _build_tc_source(
        kernel_name=s2_name, helpers=[TC_NVRTC_PRELUDE, *ctx.ep_fn_lines], body_lines=s2_body,
        kernel_kind="tc_splitkv_fa_s2", monoid_kind="online_softmax",
        tile_config=(("split_kv", eff_skv), ("head_dim", cfg.head_dim), ("save_lse", bool(save_lse))),
        epilogue_ops=ctx.eff_eps, params=s2_params, default_block=(cfg.head_dim, 1, 1), smem_bytes=0,
        features=["alg_c1_lifted_lse_combine", "empty_partition_neginf_safe", *common_feats, *(["save_lse"] if save_lse else []), *ctx.ep_feats],
        stage_role="tc_splitkv_fa_s2", output_param_names=tuple(p[1] for p in s2_params if p[2] == "ptr" and p[1] in ("O", "LSE")), weight_param_names=(),
    )
    return stage1, stage2


def lower_tc_dual_view_fa_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, bq: int | None = None, bkv: int | None = None, head_dim: int | None = None,
    causal: bool | None = None, softcap: float | None = None, window_size: int | None = None, scale: float | None = None,
    causal_diag: int | None = None, norm_eps: float | None = None, rope_style: str | None = None, dual_view_kv: Any = None,
    save_lse: bool | None = None, epilogue_ops: Sequence[Any] = (), kernel_name: str | None = None,
    plan: ParetoTilePlan | None = None, swizzle_bits: int | None = None, swizzle_base: int | None = None, swizzle_shift: int | None = None,
) -> Sm120JitKernelSource:
    """Lower Gemma-4 ``SHARED_PAYLOAD_DUAL_VIEW`` Tensor-Core FlashAttention to SM120 CUDA."""
    dv = dual_view_kv if dual_view_kv is not None else (getattr(prog, "dual_view_kv", None) if prog is not None else None)
    apply_k_norm = bool(getattr(dv, "apply_k_norm", True)) if dv is not None else True
    apply_k_rope = bool(getattr(dv, "apply_k_rope", True)) if dv is not None else True
    rope_inverse = bool(getattr(dv, "rope_inverse", False)) if dv is not None else False
    rope_theta = float(getattr(dv, "rope_theta", 10000.0)) if dv is not None else 10000.0
    if not math.isfinite(rope_theta) or rope_theta <= 0.0:
        raise ValueError(f"dual_view_kv.rope_theta must be positive finite, got {rope_theta!r}")
    eff_norm_eps = float(getattr(dv, "norm_eps", 1e-6)) if (norm_eps is None and dv is not None) else float(1e-6 if norm_eps is None else norm_eps)
    if not math.isfinite(eff_norm_eps) or eff_norm_eps <= 0.0:
        raise ValueError(f"dual_view_kv.norm_eps must be positive finite, got {eff_norm_eps!r}")
    dv_layout_raw = str(getattr(dv, "rope_layout", "half")).strip().lower() if (dv is not None and hasattr(dv, "rope_layout")) else None
    if dv_layout_raw is not None and dv_layout_raw not in ("half", "neox", "interleaved"):
        raise ValueError(f"Unsupported dual_view_kv.rope_layout={dv_layout_raw!r} (expected 'half' or 'interleaved')")
    dv_style = ("neox" if dv_layout_raw in ("half", "neox") else dv_layout_raw) if dv_layout_raw is not None else None
    if rope_style is None:
        r_style = dv_style or "neox"
    else:
        rs_norm = "neox" if str(rope_style).strip().lower() == "half" else str(rope_style).strip().lower()
        if rs_norm not in ("neox", "interleaved"):
            raise ValueError(f"rope_style must be 'neox', 'half', or 'interleaved', got {rope_style!r}")
        r_style = "interleaved" if (dv_style == "interleaved" and rs_norm == "neox" and not hasattr(dv, "rope_style")) else rs_norm

    ctx = _prepare_fa_fwd(prog, bq=bq, bkv=bkv, head_dim=head_dim, causal=causal, softcap=softcap, window_size=window_size, scale=scale, causal_diag=causal_diag, save_lse=save_lse, epilogue_ops=epilogue_ops, plan=plan, default_save_lse=True)
    cfg = ctx.cfg
    half_d, pairs_per_lane, inv_d = cfg.head_dim // 2, (cfg.head_dim // 2) // 32, 1.0 / float(cfg.head_dim)
    dv_flags = [r_style, *(["nonorm"] if not apply_k_norm else []), *(["norope"] if not apply_k_rope else (["invrope"] if rope_inverse else []))]
    kname = sanitize_ident(kernel_name or f"sm120_tc_dv_fa_{prog.name if prog is not None else 'dual_view_fa'}_{'_'.join([f'd{cfg.head_dim}', f'q{cfg.bq}kv{cfg.bkv}', *dv_flags, *_fa_guard_tags(cfg, eff_eps=ctx.eff_eps)])}")

    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ U", "U", "ptr"),
        ("const float* __restrict__ w_k", "w_k", "ptr"), ("const float* __restrict__ cos_buf", "cos_buf", "ptr"),
        ("const float* __restrict__ sin_buf", "sin_buf", "ptr"), ("uint16_t* __restrict__ O", "O", "ptr"),
        *([("float* __restrict__ LSE", "LSE", "ptr")] if cfg.save_lse else []),
        ("int32_t batch", "batch", "i32"), ("int32_t Q_len", "Q_len", "i32"), ("int32_t KV_len", "KV_len", "i32"), *ctx.ep_params,
    ]
    col_lo_e, col_hi_e = ("pair_i", "(pair_i + HALF_D)") if r_style == "neox" else ("(pair_i * 2)", "(pair_i * 2 + 1)")
    norm_red = [*emit_xor_reduce_stmts("sq", "sum", _SM120_FULL_WARP_XOR_MASKS_DESC, indent="            "), f"            const float inv_rms = rsqrtf(sq * {fmt_f32(inv_d)} + {fmt_f32(eff_norm_eps)});"] if apply_k_norm else []
    norm_app = ["                    const float nl = u_lo[p] * inv_rms * ((w_k != nullptr) ? w_k[col_lo] : 1.0f), nh = u_hi[p] * inv_rms * ((w_k != nullptr) ? w_k[col_hi] : 1.0f);"] if apply_k_norm else ["                    const float nl = u_lo[p], nh = u_hi[p];"]
    if apply_k_rope:
        lo_rot, hi_rot = ("fmaf(nl, cv, nh * sv)", "fmaf(nh, cv, -nl * sv)") if rope_inverse else ("fmaf(nl, cv, -nh * sv)", "fmaf(nh, cv, nl * sv)")
        rope_app = [
            "                    float cv, sv;",
            "                    if (cos_buf != nullptr && sin_buf != nullptr) { const int64_t r_idx = static_cast<int64_t>(pos) * HALF_D + pair_i; cv = cos_buf[r_idx]; sv = sin_buf[r_idx]; }",
            f"                    else {{ __sincosf(static_cast<float>(pos) * powf({fmt_f32(rope_theta)}, -2.0f * static_cast<float>(pair_i) * {fmt_f32(inv_d)}), &sv, &cv); }}",
            f"                    dst_lo[col_lo & 7] = f32_to_bf16_rn({lo_rot}); dst_hi[col_hi & 7] = f32_to_bf16_rn({hi_rot});",
        ]
    else:
        rope_app = ["                    dst_lo[col_lo & 7] = f32_to_bf16_rn(nl); dst_hi[col_hi & 7] = f32_to_bf16_rn(nh);"]

    transform_u_to_k = [
        "    auto transform_u_to_k = [&](const u128_t* __restrict__ sU_src, u128_t* __restrict__ sK_dst, int32_t k0) {",
        "        #pragma unroll\n        for (int r = warp; r < BKV; r += 4) {",
        "            const int32_t pos = k0 + r; float u_lo[PAIRS_PER_LANE], u_hi[PAIRS_PER_LANE];" + (" float sq = 0.0f;" if apply_k_norm else ""),
        "            #pragma unroll\n            for (int p = 0; p < PAIRS_PER_LANE; ++p) {",
        f"                const int pair_i = lane + p * 32, col_lo = {col_lo_e}, col_hi = {col_hi_e};",
        "                const float vl = bf16_to_f32(reinterpret_cast<const uint16_t*>(&sU_src[r * D16 + tc_dv_swz16(r, col_lo >> 3)])[col_lo & 7]);",
        "                const float vh = bf16_to_f32(reinterpret_cast<const uint16_t*>(&sU_src[r * D16 + tc_dv_swz16(r, col_hi >> 3)])[col_hi & 7]);",
        "                u_lo[p] = vl; u_hi[p] = vh;" + (" sq = fmaf(vl, vl, fmaf(vh, vh, sq));" if apply_k_norm else ""),
        "            }",
        *norm_red,
        "            #pragma unroll\n            for (int p = 0; p < PAIRS_PER_LANE; ++p) {",
        f"                const int pair_i = lane + p * 32, col_lo = {col_lo_e}, col_hi = {col_hi_e};",
        "                uint16_t* dst_lo = reinterpret_cast<uint16_t*>(&sK_dst[r * D16 + tc_dv_swz16(r, col_lo >> 3)]);",
        "                uint16_t* dst_hi = reinterpret_cast<uint16_t*>(&sK_dst[r * D16 + tc_dv_swz16(r, col_hi >> 3)]);",
        "                if (pos < KV_len) {", *norm_app, *rope_app, "                } else { dst_lo[col_lo & 7] = 0U; dst_hi[col_hi & 7] = 0U; }",
        "            }",
        "        }",
        "    };",
    ]
    def _dv_tile(is_inner: bool) -> list[str]:
        return [
            f"        const int32_t k0 = tile * {cfg.bkv}; const int cur = (tile - t_beg) & 1, nxt = cur ^ 1;",
            "        cp_async_wait<0>(); __syncthreads();",
            f"        if (tile + 1 < t_end) {{ const uint32_t nxt_u_base = (nxt == 0) ? sU0_base_u32 : sU1_base_u32; if (tile + 1 >= inner_beg && tile + 1 < inner_end) load_u_inner(nxt_u_base, gU_cur, kv_row_step); else load_u_bound(nxt_u_base, gU_cur, kv_row_step, (tile + 1) * {cfg.bkv}, KV_len); cp_async_commit(); gU_cur += kv_tile_step; }}",
            "        transform_u_to_k((cur == 0) ? sU0 : sU1, sK, k0); __syncthreads();",
            "        union { float s[KV_N8][4]; uint32_t p[KV_K16][4]; } sp;",
            "        if (warp_active) { tc_dv_qk_mma(sp.s, rQ, sK_ld_base);",
            *_emit_fa_softmax_step(cfg, is_inner=is_inner),
            "            tc_dv_pv_mma(rO, sp.p, (cur == 0) ? sU0_ld_base : sU1_ld_base);",
            "        }",
            "        __syncthreads();",
        ]
    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ, b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || q0 >= Q_len) return;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM, *U_b = U + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    uint16_t* O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]), sU0_base_u32 = cvta_shared_u32(&sU0[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]), sU1_base_u32 = cvta_shared_u32(&sU1[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM, kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        *_emit_fa_kv_cp_async_lambdas("load_u_inner", "load_u_bound", "U_b"),
        *transform_u_to_k,
        *_emit_fa_q_stage_and_ldmatrix("tc_dv_swz16"),
        *_emit_fa_ro_zero_init(),
        *_emit_fa_kv_bounds(cfg),
    ]
    main_loop = _emit_fa_3zone_loop(
        swz_fn="tc_dv_swz16", dual_u=True,
        ptr_inits=["        const uint16_t* gU_cur = U_b + static_cast<int64_t>(t_beg * BKV + ld_r0) * HEAD_DIM + ld_c16 * 8;"],
        first_tile_inner="load_u_inner(sU0_base_u32, gU_cur, kv_row_step);",
        first_tile_bound="load_u_bound(sU0_base_u32, gU_cur, kv_row_step, t_beg * BKV, KV_len);",
        advance_line="gU_cur += kv_tile_step;",
        bound_body=_dv_tile(is_inner=False), inner_body=_dv_tile(is_inner=True),
    )
    return _emit_fa_fwd_kernel(
        ctx, kname=kname, kernel_kind="tc_dual_view_fa", swz_fn_name="tc_dv_swz16", qk_fn_name="tc_dv_qk_mma", pv_fn_name="tc_dv_pv_mma",
        smem_tiles=3, params=params, extra_constexprs=[f"    constexpr int HALF_D = {half_d}, PAIRS_PER_LANE = {pairs_per_lane};"],
        smem_decls=["    u128_t* sK = smem_raw, *sU0 = sK + BKV * D16, *sU1 = sU0 + BKV * D16;"], header_setup=header_setup, main_loop_lines=main_loop, batch_var="b",
        tile_config=(("bq", cfg.bq), ("bkv", cfg.bkv), ("head_dim", cfg.head_dim), ("causal", cfg.causal), ("causal_diag", cfg.causal_diag), ("window_size", cfg.window_size), ("softcap", cfg.softcap), ("scale", cfg.scale), ("norm_eps", float(eff_norm_eps)), ("rope_style", r_style), ("apply_k_norm", apply_k_norm), ("apply_k_rope", apply_k_rope), ("rope_theta", rope_theta), ("rope_inverse", rope_inverse), ("save_lse", cfg.save_lse)),
        features=[
            "shared_payload_dual_view", "single_kv_pool_U",
            *(["on_the_fly_rmsnorm_K"] if apply_k_norm else ["no_k_norm"]),
            *(["on_the_fly_rope_K", f"rope:{r_style}", f"rope_theta={rope_theta:g}", *(["rope_inverse"] if rope_inverse else [])] if apply_k_rope else ["no_k_rope"]),
            "mma.sync.m16n8k16.bf16.qk", "mma.sync.m16n8k16.bf16.pv", "ldmatrix.m8n8.x4", "ldmatrix.m8n8.x4.trans",
            "cp.async.u_double_buf", "__SWZ_TAG__", f"head_dim={cfg.head_dim}", f"tile={cfg.bq}x{cfg.bkv}",
            *_fa_guard_features(cfg), *(["save_lse"] if cfg.save_lse else []), *ctx.ep_feats,
        ],
        swizzle_bits=swizzle_bits, swizzle_base=swizzle_base, swizzle_shift=swizzle_shift,
    )


def compile_and_load_tc_kernel(
    source: Sm120JitKernelSource, *, device: int = 0, cache: Sm120JitCache | None = None,
) -> Sm120CompiledKernel:
    return (cache or get_default_sm120_jit_cache()).get_or_compile(source, device=device)


__all__ = [
    "compile_and_load_tc_kernel",
    "lower_tc_dual_view_fa_to_sm120_cuda",
    "lower_tc_fa_bwd_to_sm120_cuda",
    "lower_tc_fa_to_sm120_cuda",
    "lower_tc_fp8_gemm_to_sm120_cuda",
    "lower_tc_gemm_to_sm120_cuda",
    "lower_tc_mixed_radix_gemm_to_sm120_cuda",
    "lower_tc_nvfp4_gemm_to_sm120_cuda",
    "lower_tc_paged_fa_to_sm120_cuda",
    "lower_tc_splitk_gemm_to_sm120_cuda",
    "lower_tc_splitkv_fa_to_sm120_cuda",
]
