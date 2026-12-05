# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Composable SM120 Tensor-Core (``mma.sync`` + ``cp.async``) Single-Kernel NVRTC JIT Compiler.

Lowers ``TileMonoidProgram`` IR nodes directly into minimal, specialized Blackwell
SM120 Tensor-Core CUDA kernels compiled on-demand via ``sm120_nvrtc_runtime``
(``libnvrtc.so`` -> PTX -> ``cuModuleLoadDataEx`` with automatic ``nvcc --ptx``
fallback and SHA-256 content-hashed caching), eliminating AOT C++ template
Cartesian products:

  1. **Composable Tensor-Core GEMM Builder** (``lower_tc_gemm_to_sm120_cuda``,
     ``lower_tc_fp8_gemm_to_sm120_cuda``, ``lower_tc_splitk_gemm_to_sm120_cuda``,
     ``lower_tc_multistratum_gemm_to_sm120_cuda``):
     - Multi-stage ``cp.async.cg.shared.global`` (16B aligned) with XOR-swizzled SMEM,
     - Optional spliced ``CodecMicroIR`` warp-cooperative weight decode into SMEM,
     - ``ldmatrix.sync.aligned.m8n8.x4`` + ``mma.sync.m16n8k16`` (BF16) /
       ``mma.sync.m16n8k32`` (FP8 E4M3),
     - Inline zero-dead-branch fused epilogues.

  2. **Composable Tensor-Core FlashAttention Builder** (``lower_tc_fa_to_sm120_cuda``,
     ``lower_tc_fa_bwd_to_sm120_cuda``, ``lower_tc_paged_fa_to_sm120_cuda``,
     ``lower_tc_splitkv_fa_to_sm120_cuda``, ``lower_tc_dual_view_fa_to_sm120_cuda``):
     - ``mma.sync.aligned.m16n8k16`` for ``S = Q @ K^T`` and ``O += P @ V`` (and
       all 5 backward contractions),
     - Double-buffered ``cp.async`` K/V (or shared-pool ``U``) streaming with
       128B XOR-swizzled SMEM + ``ldmatrix.x4`` / ``ldmatrix.x4.trans``,
     - Exact base-2 online-softmax ``(m, l, o)`` rescaling + ``LSE`` output,
     - Specialized causal / sliding-window / softcap guards with zero dead branches.

Pure Python stdlib + ``tile_monoid_ir`` / ``contract_ir`` (ZERO ``numpy`` imports).
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .abi_schema import (
    TAIL_SCALE_ALIGN_BYTES,
    emit_tail_scale_offset_c_expr,
    tail_scale_offset_bytes,
)
from .basis_gauge_types import type_check_program
from .codec_algebra import ATOM_FP4_E2M1, CodecExpr
from .codec_micro_ir import (
    CodecMicroProgram,
    emit_codec_cuda,
    lower_codec_expr,
)
from .contract_ir import TensorAtom
from .sm120_nvrtc_runtime import (
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES as _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CUDA_SUCCESS as _CUDA_SUCCESS,
    FP8_FP4_CONVERT_HELPERS as _TC_FP8_FP4_HELPERS,
    NVRTC_FP16_HELPERS as _TC_NVRTC_FP16_HELPERS,
    NVRTC_SUCCESS as _NVRTC_SUCCESS,
    SM120_BACKEND as _SM120_BACKEND,
    SM120_FULL_WARP_XOR_MASKS_ASC as _SM120_FULL_WARP_XOR_MASKS_ASC,
    SM120_FULL_WARP_XOR_MASKS_DESC as _SM120_FULL_WARP_XOR_MASKS_DESC,
    SM120_QUAD_XOR_MASKS as _SM120_QUAD_XOR_MASKS,
    SM120_WARP_SIZE as _SM120_WARP_SIZE,
    TC_NVRTC_PRELUDE as _TC_NVRTC_PRELUDE,
    CudaDriverBinding as _TcCudaDriverBinding,
    NvrtcBinding as _TcNvrtcBinding,
    Sm120CompiledKernelBase,
    Sm120NvrtcCacheBase,
    compile_ptx_with_nvcc as _compile_tc_ptx_with_nvcc,
    cuda_codec_params_and_call_args as _tc_codec_params_and_call_args,
    cuda_codec_spec_type as _tc_codec_spec_type,
    emit_scalar_epilogue_ops,
    emit_smem_swizzle_fn as _emit_smem_swizzle_fn,
    emit_warp_reduce_helper,
    emit_xor_reduce_stmts as _emit_xor_reduce_stmts,
    extract_guard_bounds as _extract_guard_bounds,
    find_library as _find_library,
    fmt_f32 as _fmt_f32,
    make_smem_layout_morphism as _make_smem_layout_morphism,
    pack_kernel_args as _pack_tc_kernel_args,
    plan_sm120_cta_lut_preload as _plan_sm120_cta_lut_preload,
    sanitize_ident as _sanitize_ident,
)
from .tile_monoid_ir import (
    ContractNode,
    MapCoordNode,
    MonoidFoldNode,
    TileMonoidProgram,
)
from .vreg_verifier import KernelLaunchContract

# Public AST alias matching the compositional TileMonoidIR vocabulary.
ReduceNode = MonoidFoldNode

_SUPPORTED_TC_EPILOGUES = frozenset(
    {"bias", "scale", "softcap", "silu", "gelu", "relu", "residual_add"}
)
_LOG2E = 1.4426950408889634074
_LN2 = 0.6931471805599453094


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
    body, extra_params, features = emit_scalar_epilogue_ops(
        "v",
        ep_ops,
        col_expr="col",
        out_idx_expr="out_idx",
        res_is_bf16=res_is_bf16,
        indent="    ",
    )
    if not body:
        return [], extra_params, features, ""

    fn_sig_extras = [p[0] for p in extra_params]
    call_extras = [p[1] for p in extra_params]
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


def _ep_wrap(val_expr: str, col_expr: str, idx_expr: str, has_ep: bool, ep_call_suffix: str) -> str:
    if not has_ep:
        return val_expr
    return f"apply_tc_epilogue({val_expr}, {col_expr}, {idx_expr}{ep_call_suffix})"


def _resolve_out_bf16(prog: TileMonoidProgram | None, out_bf16: bool | None) -> bool:
    if out_bf16 is not None:
        return bool(out_bf16)
    if prog is not None:
        o_atom = (
            prog.epilogue.out_type.primary_atom
            if prog.epilogue.out_type is not None
            else TensorAtom.BF16
        )
        return o_atom == TensorAtom.BF16
    return True


def _resolve_act_codomain(prog: TileMonoidProgram | None, act_codomain: str | None) -> str:
    if act_codomain is not None:
        k = str(act_codomain).strip().lower()
        if k in ("fp8", "fp8_e4m3"):
            return "fp8"
        if k in ("i8", "int8", "int8_sym"):
            return "i8"
        return "bf16"
    if prog is not None and prog.inputs:
        a_atom = prog.inputs[0].primary_atom
        if a_atom is TensorAtom.FP8_E4M3:
            return "fp8"
        if a_atom is TensorAtom.INT8_SYM:
            return "i8"
    return "bf16"


def _tc_act_stage_spec(
    eff_act: str,
) -> tuple[tuple[str, str, str], list[str], list[str], str, list[str]]:
    if eff_act in ("i8", "fp8"):
        scale_align = tail_scale_offset_bytes(
            1, elem_bytes=1, align=TAIL_SCALE_ALIGN_BYTES
        )
        scale_off_expr = emit_tail_scale_offset_c_expr(
            "a_total_elems", elem_bytes=1, align=scale_align
        )
        return (
            ("const uint8_t* __restrict__ A", "A", "ptr"),
            [
                "    const int64_t a_total_elems = static_cast<int64_t>(batch) * M * K;",
                "    const int64_t a_total_scale_blks = a_total_elems >> 6;",
                f"    const float* A_scales = reinterpret_cast<const float*>(A + {scale_off_expr});",
                "    const int64_t a_batch_off = static_cast<int64_t>(b) * M * K;",
            ],
            [_TC_FP8_FP4_HELPERS] if eff_act == "fp8" else [],
            f"_a{eff_act}",
            [f"act:{eff_act}"],
        )
    return (
        ("const uint16_t* __restrict__ A", "A", "ptr"),
        ["    const uint16_t* A_b = A + static_cast<int64_t>(b) * M * K;"],
        [],
        "",
        [],
    )


# ---------------------------------------------------------------------------
# 1. Composable SM120 Tensor-Core GEMM Builder (BF16 / FP8 / Codec / Split-K / Multi-Stratum)
# ---------------------------------------------------------------------------


def _tc_gemm_warp_layout(bm: int, bn: int) -> tuple[int, int, int, int, int, int]:
    """Compute ``(warps_m, warps_n, total_warps, threads, warp_m16, warp_n16)``."""
    if bm >= 128 and bn >= 128:
        warps_m, warps_n = 4, 2
    elif bm >= 128:
        warps_m, warps_n = 4, 1
    else:
        warps_m, warps_n = 2, 2
    total_warps = warps_m * warps_n
    threads = total_warps * 32
    return warps_m, warps_n, total_warps, threads, (bm // warps_m) // 16, (bn // warps_n) // 16


def _emit_cp_async_wait_lines(
    stages: int, kvar: str, nvar: str, *, indent: str = "        "
) -> list[str]:
    if stages == 2:
        return [f"{indent}cp_async_wait<0>();", f"{indent}__syncthreads();"]
    wait_rem = stages - 2
    return [
        f"{indent}if ({kvar} + {stages - 1} < {nvar}) {{",
        f"{indent}    cp_async_wait<{wait_rem}>();",
        f"{indent}}} else {{",
        f"{indent}    cp_async_wait<0>();",
        f"{indent}}}",
        f"{indent}__syncthreads();",
    ]


def _emit_tc_load_tile_fn(
    fn_name: str,
    swz_fn: str,
    *,
    elem_bytes: int,
    bk_v4: int,
    threads: int,
) -> list[str]:
    """Emit a 16B ``cp.async`` XOR-swizzled global->SMEM tile loader (BF16 or FP8)."""
    elem_ty = "uint16_t" if elem_bytes == 2 else "uint8_t"
    elems_per_v4 = 16 // elem_bytes
    k_mask = elems_per_v4 - 1
    return [
        f"__device__ __forceinline__ void {fn_name}(",
        f"    u128_t* __restrict__ smem, const {elem_ty}* __restrict__ src,",
        "    int32_t max_rows, int32_t K, int32_t r0, int32_t k0, int tid, int rows) {",
        f"    constexpr int BK_V4 = {bk_v4};",
        f"    constexpr int THREADS = {threads};",
        f"    const bool fast = ((K & {k_mask}) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);",
        "    const int total_v4 = rows * BK_V4;",
        "    #pragma unroll",
        "    for (int idx = tid; idx < total_v4; idx += THREADS) {",
        "        const int r = idx / BK_V4;",
        "        const int c16 = idx - r * BK_V4;",
        "        const int32_t rg = r0 + r;",
        f"        const int32_t kg = k0 + c16 * {elems_per_v4};",
        f"        u128_t* dst = &smem[r * BK_V4 + {swz_fn}(r, c16)];",
        f"        if (fast && rg < max_rows && kg + {k_mask} < K) {{",
        "            cp_async_16B(dst, src + static_cast<int64_t>(rg) * K + kg);",
        "        } else if (rg >= max_rows || kg >= K) {",
        "            cp_async_16B_zfill_u32(cvta_shared_u32(dst), src, 0);",
        "        } else {",
        f"            {elem_ty} tmp[{elems_per_v4}];",
        "            #pragma unroll",
        f"            for (int u = 0; u < {elems_per_v4}; ++u) {{",
        "                tmp[u] = (kg + u < K) ? src[static_cast<int64_t>(rg) * K + kg + u] : 0U;",
        "            }",
        "            *dst = *reinterpret_cast<const u128_t*>(tmp);",
        "        }",
        "    }",
        "}",
    ]


def _resolve_trans_flags(prog: TileMonoidProgram | None) -> tuple[bool, bool]:
    if prog is None:
        return False, True
    meta = dict(prog.metadata)
    return bool(meta.get("trans_a", False)), bool(meta.get("trans_b", True))


def _emit_load_tile_strided_smem(
    fn_name: str, swz_fn: str, *, elem_bytes: int, bk_v4: int, threads: int
) -> list[str]:
    """Emit strided (transposed K-major) global->XOR-swizzled SMEM tile loader."""
    elem_ty, epv = ("uint16_t" if elem_bytes == 2 else "uint8_t"), 16 // elem_bytes
    return [
        f"__device__ __forceinline__ void {fn_name}(",
        f"    u128_t* __restrict__ smem, const {elem_ty}* __restrict__ src,",
        "    int32_t max_rows, int32_t K, int32_t r0, int32_t k0, int tid, int rows) {",
        f"    constexpr int BK_V4 = {bk_v4}; constexpr int THREADS = {threads};",
        "    const int total_v4 = rows * BK_V4;",
        "    #pragma unroll",
        "    for (int idx = tid; idx < total_v4; idx += THREADS) {",
        "        const int r = idx / BK_V4; const int c16 = idx - r * BK_V4;",
        f"        const int32_t rg = r0 + r; const int32_t kg = k0 + c16 * {epv};",
        f"        u128_t* dst = &smem[r * BK_V4 + {swz_fn}(r, c16)];",
        "        if (rg >= max_rows || kg >= K) { *dst = u128_t{0U, 0U, 0U, 0U}; } else {",
        f"            alignas(16) {elem_ty} tmp[{epv}];",
        f"            #pragma unroll\n            for (int u = 0; u < {epv}; ++u)",
        "                tmp[u] = (kg + u < K) ? src[static_cast<int64_t>(kg + u) * max_rows + rg] : 0U;",
        "            *dst = *reinterpret_cast<const u128_t*>(tmp);",
        "        }",
        "    }",
        "}",
    ]


def _emit_tc_load_quant_a_fn(
    fn_name: str,
    swz_fn: str,
    *,
    act_codomain: str,
    bk_v4: int,
    threads: int,
) -> list[str]:
    """Emit tail-scaled I8/FP8 -> XOR-swizzled BF16 SMEM activation tile stager."""
    dec = (
        "static_cast<float>(static_cast<int8_t>(q))"
        if act_codomain == "i8"
        else "fp8_e4m3_to_f32(q)"
    )
    return [
        f"__device__ __forceinline__ float {fn_name}_dec(uint8_t q, float sc) {{ return {dec} * sc; }}",
        f"__device__ __forceinline__ void {fn_name}(",
        "    u128_t* __restrict__ smem, const uint8_t* __restrict__ src,",
        "    const float* __restrict__ scales, int64_t batch_off, int64_t total_scale_blks,",
        "    int32_t max_rows, int32_t K, int32_t r0, int32_t k0, int tid, int rows) {",
        f"    constexpr int BK_V4 = {bk_v4};",
        f"    constexpr int THREADS = {threads};",
        "    const bool fast8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(src) & 7ULL) == 0ULL);",
        "    const int total_v4 = rows * BK_V4;",
        "    #pragma unroll",
        "    for (int idx = tid; idx < total_v4; idx += THREADS) {",
        "        const int r = idx / BK_V4;",
        "        const int c16 = idx - r * BK_V4;",
        "        const int32_t rg = r0 + r;",
        "        const int32_t kg = k0 + c16 * 8;",
        f"        u128_t* dst = &smem[r * BK_V4 + {swz_fn}(r, c16)];",
        "        if (rg >= max_rows || kg >= K) {",
        "            *dst = u128_t{0U, 0U, 0U, 0U};",
        "        } else {",
        "            const int64_t row_off = batch_off + static_cast<int64_t>(rg) * K;",
        "            const int64_t sc_idx = (row_off + static_cast<int64_t>(kg & ~63)) >> 6;",
        "            const float sc = (sc_idx < total_scale_blks) ? scales[sc_idx] : 1.0f;",
        "            const uint8_t* rp = src + row_off + kg;",
        "            float v[8];",
        "            if (fast8 && kg + 7 < K) {",
        "                const uint64_t pk = *reinterpret_cast<const uint64_t*>(rp);",
        "                #pragma unroll",
        "                for (int u = 0; u < 8; ++u)",
        f"                    v[u] = {fn_name}_dec(static_cast<uint8_t>((pk >> (u * 8)) & 0xFFULL), sc);",
        "            } else {",
        "                #pragma unroll",
        "                for (int u = 0; u < 8; ++u)",
        f"                    v[u] = (kg + u < K) ? {fn_name}_dec(rp[u], sc) : 0.0f;",
        "            }",
        "            *dst = u128_t{pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]), pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7])};",
        "        }",
        "    }",
        "}",
    ]


def _emit_tc_cta_coord_prologue(*, split_k: bool = False) -> list[str]:
    """Emit batch/L2-swizzled CTA tile coordinates + warp/lane/ldmatrix indices."""
    batch_lines = (
        [
            "    const int32_t bz = static_cast<int32_t>(blockIdx.z);",
            "    const int32_t sp = bz % SPLIT_K;",
            "    const int32_t b = bz / SPLIT_K;",
        ]
        if split_k
        else ["    const int32_t b = static_cast<int32_t>(blockIdx.z);"]
    )
    return [
        *batch_lines,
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
        "    const int a_r = lane & 15;",
        "    const int a_c = lane >> 4;",
        "    const int b_mat = lane >> 3;",
        "    const int b_r = (b_mat >> 1) * 8 + (lane & 7);",
        "    const int b_c = b_mat & 1;",
    ]


def _emit_tc_acc_zero_init(acc_name: str = "acc") -> list[str]:
    return [
        f"    float {acc_name}[WARP_M16][WARP_N16 * 2][4];",
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        f"            {acc_name}[mi][nj][0] = 0.0f; {acc_name}[mi][nj][1] = 0.0f;",
        f"            {acc_name}[mi][nj][2] = 0.0f; {acc_name}[mi][nj][3] = 0.0f;",
        "        }",
        "    }",
    ]


def _emit_tc_codec_decode_b_lambda(
    lambda_name: str,
    *,
    total_warps: int,
    bk_v4_expr: str,
    swz_fn: str,
    n_blocks_var: str,
    codec_fn_name: str,
    codec_call_str: str,
    indent: str = "    ",
) -> list[str]:
    return [
        f"{indent}auto {lambda_name} = [&](u128_t* __restrict__ sB_dst, int32_t kb) {{",
        f"{indent}    #pragma unroll",
        f"{indent}    for (int r = warp; r < BN; r += {total_warps}) {{",
        f"{indent}        const int32_t rg = n0 + r;",
        f"{indent}        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sB_dst[r * {bk_v4_expr} + {swz_fn}(r, lane >> 2)]);",
        f"{indent}        if (rg < N && kb < {n_blocks_var}) {{",
        f"{indent}            const int64_t blk_idx = (static_cast<int64_t>(b) * N + rg) * {n_blocks_var} + kb;",
        f"{indent}            float wa = 0.0f;",
        f"{indent}            float wb = 0.0f;",
        f"{indent}            {codec_fn_name}({codec_call_str});",
        f"{indent}            dst_u32[lane & 3] = pack_bf16x2(wa, wb);",
        f"{indent}        }} else {{",
        f"{indent}            dst_u32[lane & 3] = 0U;",
        f"{indent}        }}",
        f"{indent}    }}",
        f"{indent}}};",
    ]


def _emit_tc_mma_inner_loop(
    *,
    swz_fn: str,
    bk_v4_expr: str,
    k_steps_expr: str,
    mma_fn: str,
    acc_name: str = "acc",
    zero_on_ks0: bool = False,
    indent: str = "        ",
) -> list[str]:
    if zero_on_ks0:
        mma_body = [
            f"{indent}            if (ks == 0) {{",
            f"{indent}                {mma_fn}_zero(",
            f"{indent}                    {acc_name}[mi][2 * np][0], {acc_name}[mi][2 * np][1], {acc_name}[mi][2 * np][2], {acc_name}[mi][2 * np][3],",
            f"{indent}                    ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
            f"{indent}                {mma_fn}_zero(",
            f"{indent}                    {acc_name}[mi][2 * np + 1][0], {acc_name}[mi][2 * np + 1][1], {acc_name}[mi][2 * np + 1][2], {acc_name}[mi][2 * np + 1][3],",
            f"{indent}                    ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
            f"{indent}            }} else {{",
            f"{indent}                {mma_fn}(",
            f"{indent}                    {acc_name}[mi][2 * np][0], {acc_name}[mi][2 * np][1], {acc_name}[mi][2 * np][2], {acc_name}[mi][2 * np][3],",
            f"{indent}                    ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
            f"{indent}                {mma_fn}(",
            f"{indent}                    {acc_name}[mi][2 * np + 1][0], {acc_name}[mi][2 * np + 1][1], {acc_name}[mi][2 * np + 1][2], {acc_name}[mi][2 * np + 1][3],",
            f"{indent}                    ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
            f"{indent}            }}",
        ]
    else:
        mma_body = [
            f"{indent}            {mma_fn}(",
            f"{indent}                {acc_name}[mi][2 * np][0], {acc_name}[mi][2 * np][1], {acc_name}[mi][2 * np][2], {acc_name}[mi][2 * np][3],",
            f"{indent}                ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
            f"{indent}            {mma_fn}(",
            f"{indent}                {acc_name}[mi][2 * np + 1][0], {acc_name}[mi][2 * np + 1][1], {acc_name}[mi][2 * np + 1][2], {acc_name}[mi][2 * np + 1][3],",
            f"{indent}                ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
        ]
    return [
        f"{indent}#pragma unroll",
        f"{indent}for (int ks = 0; ks < {k_steps_expr}; ++ks) {{",
        f"{indent}    uint32_t ra[WARP_M16][4];",
        f"{indent}    #pragma unroll",
        f"{indent}    for (int mi = 0; mi < WARP_M16; ++mi) {{",
        f"{indent}        const int r = m_off + mi * 16 + a_r;",
        f"{indent}        ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],",
        f"{indent}                    &sA[r * {bk_v4_expr} + {swz_fn}(r, ks * 2 + a_c)]);",
        f"{indent}    }}",
        f"{indent}    #pragma unroll",
        f"{indent}    for (int np = 0; np < WARP_N16; ++np) {{",
        f"{indent}        const int r = n_off + np * 16 + b_r;",
        f"{indent}        uint32_t b0, b1, b2, b3;",
        f"{indent}        ldmatrix_x4(b0, b1, b2, b3,",
        f"{indent}                    &sB[r * {bk_v4_expr} + {swz_fn}(r, ks * 2 + b_c)]);",
        f"{indent}        #pragma unroll",
        f"{indent}        for (int mi = 0; mi < WARP_M16; ++mi) {{",
        *mma_body,
        f"{indent}        }}",
        f"{indent}    }}",
        f"{indent}}}",
    ]


def _emit_tc_gemm_kloop(
    *,
    stages: int,
    load_fn: str,
    swz_fn: str,
    mma_fn: str,
    a_ptr: str,
    b_ptr: str | None,
    k_var: str,
    bk_expr: str,
    bk_v4_expr: str,
    k_steps_expr: str,
    sa_all: str,
    sb_all: str,
    stage_a_v4: str,
    stage_b_v4: str,
    num_tiles_var: str,
    acc_name: str = "acc",
    kt_start_prefix: str = "",
    codec_decode_fn: str | None = None,
    a_load_fn: str | None = None,
    load_a_fn: str | None = None,
    load_b_fn: str | None = None,
    per_block_scale: bool = False,
    indent: str = "    ",
) -> list[str]:
    """Emit multi-stage ``cp.async`` prefetch prologue + pipelined K-tile MMA loop."""
    ind2 = indent + "    "
    kb_st_expr = f"({kt_start_prefix}st)" if kt_start_prefix else "st"
    kb_nxt_expr = f"({kt_start_prefix}next_kt)" if kt_start_prefix else "next_kt"
    k_st_expr = f"{kb_st_expr} * {bk_expr}"
    k_nxt_expr = f"{kb_nxt_expr} * {bk_expr}"
    eff_load_a = load_a_fn or load_fn
    eff_load_b = load_b_fn or load_fn

    def _a_load_line(smem_expr: str, k_expr: str, ind: str) -> str:
        if a_load_fn is not None:
            return (
                f"{ind}{a_load_fn}({smem_expr}, A, A_scales, a_batch_off, "
                f"a_total_scale_blks, M, {k_var}, m0, {k_expr}, tid, BM);"
            )
        return f"{ind}{eff_load_a}({smem_expr}, {a_ptr}, M, {k_var}, m0, {k_expr}, tid, BM);"

    prologue_b = (
        [f"{indent}        {codec_decode_fn}({sb_all} + st * {stage_b_v4}, {kb_st_expr});"]
        if codec_decode_fn is not None
        else [
            f"{indent}        {eff_load_b}({sb_all} + st * {stage_b_v4}, {b_ptr}, N, {k_var}, n0, {k_st_expr}, tid, BN);"
        ]
    )
    prologue = [
        f"{indent}#pragma unroll",
        f"{indent}for (int st = 0; st < STAGES - 1; ++st) {{",
        f"{indent}    if (st < {num_tiles_var}) {{",
        _a_load_line(f"{sa_all} + st * {stage_a_v4}", k_st_expr, f"{indent}        "),
        *(
            [f"{indent}        cp_async_commit();", *prologue_b]
            if codec_decode_fn is not None
            else [*prologue_b, f"{indent}        cp_async_commit();"]
        ),
        f"{indent}    }}",
        f"{indent}}}",
    ]

    next_prefetch = [
        f"{ind2}const int32_t next_kt = kt_blk + (STAGES - 1);",
        f"{ind2}if (next_kt < {num_tiles_var}) {{",
        f"{ind2}    const int nxt_st = next_kt % STAGES;",
        _a_load_line(f"{sa_all} + nxt_st * {stage_a_v4}", k_nxt_expr, f"{ind2}    "),
        *(
            []
            if codec_decode_fn is not None
            else [
                f"{ind2}    {eff_load_b}({sb_all} + nxt_st * {stage_b_v4}, {b_ptr}, N, {k_var}, n0, {k_nxt_expr}, tid, BN);"
            ]
        ),
        f"{ind2}    cp_async_commit();",
        f"{ind2}}}",
    ]
    next_decode_b = (
        [
            f"{ind2}if (next_kt < {num_tiles_var}) {{",
            f"{ind2}    const int nxt_st = next_kt % STAGES;",
            f"{ind2}    {codec_decode_fn}({sb_all} + nxt_st * {stage_b_v4}, {kb_nxt_expr});",
            f"{ind2}}}",
        ]
        if codec_decode_fn is not None
        else []
    )

    if per_block_scale:
        mma_block = [
            f"{ind2}float tile_acc[WARP_M16][WARP_N16 * 2][4];",
            *_emit_tc_mma_inner_loop(
                swz_fn=swz_fn,
                bk_v4_expr=bk_v4_expr,
                k_steps_expr=k_steps_expr,
                mma_fn=mma_fn,
                acc_name="tile_acc",
                zero_on_ks0=True,
                indent=ind2,
            ),
            f"{ind2}#pragma unroll",
            f"{ind2}for (int mi = 0; mi < WARP_M16; ++mi) {{",
            f"{ind2}    const int32_t r0 = m_base + mi * 16 + gid;",
            f"{ind2}    const int32_t r1 = r0 + 8;",
            f"{ind2}    const float sa0 = (r0 < M) ? scale_a_b[static_cast<int64_t>(r0) * {num_tiles_var} + kt_blk] : 0.0f;",
            f"{ind2}    const float sa1 = (r1 < M) ? scale_a_b[static_cast<int64_t>(r1) * {num_tiles_var} + kt_blk] : 0.0f;",
            f"{ind2}    #pragma unroll",
            f"{ind2}    for (int nj = 0; nj < WARP_N16 * 2; ++nj) {{",
            f"{ind2}        const int32_t c0 = n_base + nj * 8 + tid4 * 2;",
            f"{ind2}        const float sb0 = (c0 < N) ? scale_b_b[static_cast<int64_t>(c0) * {num_tiles_var} + kt_blk] : 0.0f;",
            f"{ind2}        const float sb1 = (c0 + 1 < N) ? scale_b_b[static_cast<int64_t>(c0 + 1) * {num_tiles_var} + kt_blk] : 0.0f;",
            f"{ind2}        {acc_name}[mi][nj][0] = fmaf(tile_acc[mi][nj][0], sa0 * sb0, {acc_name}[mi][nj][0]);",
            f"{ind2}        {acc_name}[mi][nj][1] = fmaf(tile_acc[mi][nj][1], sa0 * sb1, {acc_name}[mi][nj][1]);",
            f"{ind2}        {acc_name}[mi][nj][2] = fmaf(tile_acc[mi][nj][2], sa1 * sb0, {acc_name}[mi][nj][2]);",
            f"{ind2}        {acc_name}[mi][nj][3] = fmaf(tile_acc[mi][nj][3], sa1 * sb1, {acc_name}[mi][nj][3]);",
            f"{ind2}    }}",
            f"{ind2}}}",
        ]
    else:
        mma_block = _emit_tc_mma_inner_loop(
            swz_fn=swz_fn,
            bk_v4_expr=bk_v4_expr,
            k_steps_expr=k_steps_expr,
            mma_fn=mma_fn,
            acc_name=acc_name,
            zero_on_ks0=False,
            indent=ind2,
        )

    return [
        *prologue,
        f"{indent}for (int32_t kt_blk = 0; kt_blk < {num_tiles_var}; ++kt_blk) {{",
        f"{ind2}const int cur_st = kt_blk % STAGES;",
        *_emit_cp_async_wait_lines(stages, "kt_blk", num_tiles_var, indent=ind2),
        *next_prefetch,
        f"{ind2}const u128_t* sA = {sa_all} + cur_st * {stage_a_v4};",
        f"{ind2}const u128_t* sB = {sb_all} + cur_st * {stage_b_v4};",
        *mma_block,
        *next_decode_b,
        f"{indent}}}",
    ]


def _emit_tc_gemm_store_epilogue(
    *,
    out_bf16: bool,
    has_ep: bool,
    ep_call_suffix: str,
    acc_name: str = "acc",
    scale_var: str | None = None,
    partial_store: bool = False,
) -> list[str]:
    """Emit register-to-global epilogue store loop for any TC-GEMM kernel."""
    if partial_store:
        return [
            "    #pragma unroll",
            "    for (int mi = 0; mi < WARP_M16; ++mi) {",
            "        const int32_t r0 = m_base + mi * 16 + gid;",
            "        const int32_t r1 = r0 + 8;",
            "        #pragma unroll",
            "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
            "            const int32_t c0 = n_base + nj * 8 + tid4 * 2;",
            "            if (r0 < M && c0 < N) {",
            "                const int64_t idx0 = p_base + static_cast<int64_t>(r0) * N + c0;",
            f"                Partial[idx0] = {acc_name}[mi][nj][0];",
            f"                if (c0 + 1 < N) Partial[idx0 + 1] = {acc_name}[mi][nj][1];",
            "            }",
            "            if (r1 < M && c0 < N) {",
            "                const int64_t idx1 = p_base + static_cast<int64_t>(r1) * N + c0;",
            f"                Partial[idx1] = {acc_name}[mi][nj][2];",
            f"                if (c0 + 1 < N) Partial[idx1 + 1] = {acc_name}[mi][nj][3];",
            "            }",
            "        }",
            "    }",
        ]

    v0_expr = f"v0 * {scale_var}" if scale_var else "v0"
    v1_expr = f"v1 * {scale_var}" if scale_var else "v1"
    e0 = _ep_wrap(v0_expr, "c0", "idx0", has_ep, ep_call_suffix)
    e1 = _ep_wrap(v1_expr, "c0 + 1", "idx0 + 1", has_ep, ep_call_suffix)
    if out_bf16:
        store_pair = [
            "    auto store_pair = [&](int32_t r, int32_t c0, float v0, float v1) {",
            "        if (r >= M || c0 >= N) return;",
            "        const int64_t idx0 = o_batch + static_cast<int64_t>(r) * N + c0;",
            f"        const float e0 = {e0};",
            "        if (c0 + 1 < N) {",
            f"            const float e1 = {e1};",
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
        store_pair = [
            "    auto store_pair = [&](int32_t r, int32_t c0, float v0, float v1) {",
            "        if (r >= M || c0 >= N) return;",
            "        const int64_t idx0 = o_batch + static_cast<int64_t>(r) * N + c0;",
            f"        O[idx0] = {e0};",
            "        if (c0 + 1 < N) {",
            f"            O[idx0 + 1] = {e1};",
            "        }",
            "    };",
        ]
    return [
        "    const bool vec_o = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(O) & 3ULL) == 0ULL);",
        "    (void)vec_o;",
        *store_pair,
        "    #pragma unroll",
        "    for (int mi = 0; mi < WARP_M16; ++mi) {",
        "        const int32_t r0 = m_base + mi * 16 + gid;",
        "        const int32_t r1 = r0 + 8;",
        "        #pragma unroll",
        "        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {",
        "            const int32_t c0 = n_base + nj * 8 + tid4 * 2;",
        f"            store_pair(r0, c0, {acc_name}[mi][nj][0], {acc_name}[mi][nj][1]);",
        f"            store_pair(r1, c0, {acc_name}[mi][nj][2], {acc_name}[mi][nj][3]);",
        "        }",
        "    }",
    ]


def _emit_tc_gemm_kernel(
    *,
    kname: str,
    kernel_kind: str,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    elem_bytes: int,
    swz_fn_name: str,
    load_fn_name: str,
    mma_fn: str,
    params: list[tuple[str, str, str]],
    extra_helpers: list[str],
    ep_fn_lines: list[str],
    ep_call_suffix: str,
    eff_eps: tuple[TcEpilogueOp, ...],
    out_bf16: bool,
    tile_config: tuple[tuple[str, Any], ...],
    features: list[str],
    extra_constexprs: Sequence[str] = (),
    setup_lines: list[str],
    num_tiles_var: str = "num_k_tiles",
    b_ptr: str | None = "B_b",
    codec_decode_fn: str | None = None,
    act_codomain: str = "bf16",
    split_k: bool = False,
    kt_start_prefix: str = "",
    scale_var: str | None = None,
    per_block_scale: bool = False,
    partial_store: bool = False,
    extra_smem_bytes: int = 0,
    trans_a: bool = False,
    trans_b: bool = True,
) -> Sm120TcKernelSource:
    """Composable single-stratum SM120 TC-GEMM kernel assembler."""
    warps_m, warps_n, _total_warps, threads, warp_m16, warp_n16 = _tc_gemm_warp_layout(bm, bn)
    elems_per_v4 = 16 // elem_bytes
    bk_v4 = bk // elems_per_v4
    k_steps = bk // (16 if elem_bytes == 2 else 32)
    stage_a_v4 = bm * bk_v4
    stage_b_v4 = bn * bk_v4
    smem_bytes = stages * (stage_a_v4 + stage_b_v4) * 16 + max(0, int(extra_smem_bytes))

    smem_layout = _make_smem_layout_morphism(bm, bk, elem_bytes=elem_bytes)
    swz_fn_decl, swz_tag = _emit_smem_swizzle_fn(swz_fn_name, smem_layout)
    sig_params = ",\n    ".join(p[0] for p in params)
    a_load_fn = f"{load_fn_name}_a{act_codomain}" if act_codomain in ("i8", "fp8") else None
    a_load_lines = (
        _emit_tc_load_quant_a_fn(
            a_load_fn, swz_fn_name, act_codomain=act_codomain, bk_v4=bk_v4, threads=threads
        )
        if a_load_fn is not None
        else []
    )
    strided_fn = f"{load_fn_name}_strided" if (trans_a or not trans_b) else None
    strided_lines = (
        _emit_load_tile_strided_smem(strided_fn, swz_fn_name, elem_bytes=elem_bytes, bk_v4=bk_v4, threads=threads)
        if strided_fn is not None
        else []
    )

    body_lines = [
        _TC_NVRTC_PRELUDE,
        *extra_helpers,
        swz_fn_decl,
        *ep_fn_lines,
        *_emit_tc_load_tile_fn(
            load_fn_name, swz_fn_name, elem_bytes=elem_bytes, bk_v4=bk_v4, threads=threads
        ),
        *strided_lines,
        *a_load_lines,
        f'extern "C" __global__ void __launch_bounds__({threads})',
        f"{kname}(",
        f"    {sig_params}) {{",
        f"    constexpr int BM = {bm};",
        f"    constexpr int BN = {bn};",
        f"    constexpr int BK = {bk};",
        f"    constexpr int STAGES = {stages};",
        *extra_constexprs,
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
        *_emit_tc_cta_coord_prologue(split_k=split_k),
        *setup_lines,
        *_emit_tc_acc_zero_init("acc"),
        *_emit_tc_gemm_kloop(
            stages=stages,
            load_fn=load_fn_name,
            swz_fn=swz_fn_name,
            mma_fn=mma_fn,
            a_ptr="A_b",
            b_ptr=b_ptr,
            k_var="K",
            bk_expr="BK",
            bk_v4_expr="BK_V4",
            k_steps_expr="K_STEPS",
            sa_all="sA_all",
            sb_all="sB_all",
            stage_a_v4="STAGE_A_V4",
            stage_b_v4="STAGE_B_V4",
            num_tiles_var=num_tiles_var,
            acc_name="acc",
            kt_start_prefix=kt_start_prefix,
            codec_decode_fn=codec_decode_fn,
            a_load_fn=a_load_fn,
            load_a_fn=strided_fn if trans_a else load_fn_name,
            load_b_fn=strided_fn if (not trans_b and codec_decode_fn is None) else load_fn_name,
            per_block_scale=per_block_scale,
        ),
        *_emit_tc_gemm_store_epilogue(
            out_bf16=out_bf16,
            has_ep=bool(ep_fn_lines),
            ep_call_suffix=ep_call_suffix,
            acc_name="acc",
            scale_var=scale_var,
            partial_store=partial_store,
        ),
        "}",
    ]
    cuda_source = "\n".join(body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    final_feats = [swz_tag if f == "__SWZ_TAG__" else f for f in features]
    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=sha,
        kernel_kind=kernel_kind,
        tile_config=tile_config,
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(threads, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(final_feats),
    )


def _setup_tc_b_operand(
    *,
    a_param: tuple[str, str, str],
    out_param: tuple[str, str, str],
    extra_params: Sequence[tuple[str, str, str]],
    weight_micro: CodecMicroProgram | None,
    decode_fn_name: str,
    swz_fn: str,
    total_warps: int,
    threads: int,
    extra_helpers: list[str],
    setup_lines: list[str],
) -> tuple[list[tuple[str, str, str]], str | None, str | None, int, list[str]]:
    dim_params = [
        out_param,
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        *extra_params,
    ]
    if weight_micro is not None:
        lut_lines, lut_overrides, lut_smem_bytes, lut_feats = _plan_sm120_cta_lut_preload(
            weight_micro, "W_", smem_base_expr="smem_raw + STAGES * (STAGE_A_V4 + STAGE_B_V4)", threads=threads
        )
        codec_params, codec_call_args = _tc_codec_params_and_call_args(
            weight_micro, "W_", "blk_idx", "static_cast<int64_t>(kb)", ptr_overrides=lut_overrides
        )
        extra_helpers.extend([_TC_NVRTC_FP16_HELPERS, emit_codec_cuda(weight_micro, decode_fn_name)])
        codec_call_str = ", ".join([*codec_call_args, "static_cast<uint32_t>(lane)", "wa", "wb"])
        setup_lines.append("    const int32_t n_blocks = K >> 6;")
        setup_lines.extend(lut_lines)
        setup_lines.extend(
            _emit_tc_codec_decode_b_lambda(
                "decode_b_tile", total_warps=total_warps, bk_v4_expr="BK_V4", swz_fn=swz_fn,
                n_blocks_var="n_blocks", codec_fn_name=decode_fn_name, codec_call_str=codec_call_str,
            )
        )
        return [a_param, *codec_params, *dim_params], None, "decode_b_tile", lut_smem_bytes, lut_feats
    setup_lines.append("    const uint16_t* B_b = B + static_cast<int64_t>(b) * N * K;")
    return [a_param, ("const uint16_t* __restrict__ B", "B", "ptr"), *dim_params], "B_b", None, 0, []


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
    act_codomain: str | None = None,
    skip_fwht: bool = False,
    kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    """Lower a ``TileMonoidProgram`` ``ContractNode`` into a specialized SM120 TC BF16 GEMM.

    Computes ``O[b, m, n] = Epilogue(sum_k A[b, m, k] * B[b, n, k])`` (NT layout:
    ``A`` is ``[batch, M, K]`` BF16 or tail-scaled I8/FP8 decoded into SMEM, ``B`` is
    ``[batch, N, K]`` BF16 or a ``CodecExpr``-compressed weight decoded on-the-fly via
    ``CodecMicroIR`` into XOR-swizzled SMEM, ``O`` is ``[batch, M, N]`` BF16 or FP32).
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
        if not any(isinstance(n, ContractNode) for n in prog.fold.body):
            raise ValueError(
                f"TileMonoidProgram {prog.name!r} has no ContractNode in fold.body"
            )
    eff_out_bf16 = _resolve_out_bf16(prog, out_bf16)
    eff_act = _resolve_act_codomain(prog, act_codomain)
    trans_a, trans_b = _resolve_trans_flags(prog)
    if (trans_a and eff_act != "bf16") or (not trans_b and weight_micro is not None):
        raise ValueError(f"Strided trans_a={trans_a}/trans_b={trans_b} requires BF16 operand without codec/quant")
    a_param, a_setup, extra_helpers, act_sig, act_feats = _tc_act_stage_spec(eff_act)
    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=eff_out_bf16
    )
    warps_m, warps_n, total_warps, threads, _, _ = _tc_gemm_warp_layout(bm, bn)

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    trans_sig = f"_ta{int(trans_a)}_tb{int(trans_b)}" if (trans_a, trans_b) != (False, True) else ""
    codec_sig = (
        f"_wc{int(round(weight_micro.effective_bpe * 100))}"
        if weight_micro is not None
        else ""
    )
    base_name = prog.name if prog is not None else "gemm"
    kname = _sanitize_ident(
        kernel_name
        or f"sm120_tc_gemm_{base_name}_{bm}x{bn}x{eff_bk}_s{stages}{act_sig}{trans_sig}{codec_sig}_{ep_sig}"
    )

    o_ty = "uint16_t" if eff_out_bf16 else "float"
    setup_lines: list[str] = [
        *a_setup,
        "    const int64_t o_batch = static_cast<int64_t>(b) * M * N;",
        "    const int32_t num_k_tiles = (K + BK - 1) / BK;",
    ]
    params, b_ptr, codec_decode_fn, lut_smem_bytes, lut_feats = _setup_tc_b_operand(
        a_param=a_param, out_param=(f"{o_ty}* __restrict__ O", "O", "ptr"), extra_params=ep_params,
        weight_micro=weight_micro, decode_fn_name=f"{kname}_decode_w", swz_fn="tc_gemm_swz",
        total_warps=total_warps, threads=threads, extra_helpers=extra_helpers, setup_lines=setup_lines,
    )

    feat_list = [
        "mma.sync.m16n8k16.bf16",
        "ldmatrix.m8n8.x4",
        f"cp.async.stages={stages}",
        "__SWZ_TAG__",
        f"tile={bm}x{bn}x{eff_bk}",
        *act_feats,
        "out:bf16" if eff_out_bf16 else "out:f32",
    ]
    if weight_micro is not None:
        feat_list.extend(
            [
                "codec_micro_ir_staged_tc",
                f"codec_bpe:{weight_micro.effective_bpe:.3f}",
                *lut_feats,
            ]
        )
    feat_list.extend(ep_feats)

    return _emit_tc_gemm_kernel(
        kname=kname,
        kernel_kind="tc_gemm_codec" if weight_micro is not None else "tc_gemm",
        bm=bm,
        bn=bn,
        bk=eff_bk,
        stages=stages,
        elem_bytes=2,
        swz_fn_name="tc_gemm_swz",
        load_fn_name=f"tc_load_tile_bf16_{bm}_{eff_bk}",
        mma_fn="mma_bf16_m16n8k16",
        params=params,
        extra_helpers=extra_helpers,
        ep_fn_lines=ep_fn_lines,
        ep_call_suffix=ep_call_suffix,
        eff_eps=eff_eps,
        out_bf16=eff_out_bf16,
        tile_config=(
            ("bm", bm),
            ("bn", bn),
            ("bk", eff_bk),
            ("stages", stages),
            ("warps_m", warps_m),
            ("warps_n", warps_n),
            ("has_weight_codec", weight_micro is not None),
            ("act_codomain", eff_act),
        ),
        features=feat_list,
        setup_lines=setup_lines,
        b_ptr=b_ptr,
        codec_decode_fn=codec_decode_fn,
        act_codomain=eff_act,
        extra_smem_bytes=lut_smem_bytes,
        trans_a=trans_a,
        trans_b=trans_b,
    )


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
    """Lower a FP8 E4M3 contraction into SM120 native ``mma.sync.m16n8k32`` CUDA."""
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
        if not any(isinstance(n, ContractNode) for n in prog.fold.body):
            raise ValueError(
                f"TileMonoidProgram {prog.name!r} has no ContractNode in fold.body"
            )
    eff_out_bf16 = _resolve_out_bf16(prog, out_bf16)
    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=eff_out_bf16
    )
    warps_m, warps_n, _, _, _, _ = _tc_gemm_warp_layout(bm, bn)

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    base_name = prog.name if prog is not None else "fp8_gemm"
    kname = _sanitize_ident(
        kernel_name or f"sm120_tc_fp8_{base_name}_{bm}x{bn}x{bk}_s{stages}_{s_mode}_{ep_sig}"
    )

    o_ty = "uint16_t" if eff_out_bf16 else "float"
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

    setup_lines = [
        "    const uint8_t* A_b = A + static_cast<int64_t>(b) * M * K;",
        "    const uint8_t* B_b = B + static_cast<int64_t>(b) * N * K;",
        "    const int64_t o_batch = static_cast<int64_t>(b) * M * N;",
        "    const int32_t num_k_tiles = (K + BK - 1) / BK;",
    ]
    if s_mode == "per_tensor":
        setup_lines.append("    const float scale_ab = scale_a * scale_b;")
    elif s_mode == "per_block":
        setup_lines.extend(
            [
                "    const float* scale_a_b = scale_a + static_cast<int64_t>(b) * M * num_k_tiles;",
                "    const float* scale_b_b = scale_b + static_cast<int64_t>(b) * N * num_k_tiles;",
            ]
        )

    return _emit_tc_gemm_kernel(
        kname=kname,
        kernel_kind="tc_fp8_gemm",
        bm=bm,
        bn=bn,
        bk=bk,
        stages=stages,
        elem_bytes=1,
        swz_fn_name="tc_fp8_swz",
        load_fn_name=f"tc_load_tile_fp8_{bm}_{bk}",
        mma_fn="mma_fp8_e4m3_m16n8k32",
        params=params,
        extra_helpers=[],
        ep_fn_lines=ep_fn_lines,
        ep_call_suffix=ep_call_suffix,
        eff_eps=eff_eps,
        out_bf16=eff_out_bf16,
        tile_config=(
            ("bm", bm),
            ("bn", bn),
            ("bk", bk),
            ("stages", stages),
            ("warps_m", warps_m),
            ("warps_n", warps_n),
            ("scale_mode", s_mode),
        ),
        features=[
            "mma.sync.m16n8k32.e4m3.e4m3",
            "ldmatrix.m8n8.x4",
            f"cp.async.stages={stages}",
            "__SWZ_TAG__",
            f"tile={bm}x{bn}x{bk}",
            f"scale_mode:{s_mode}",
            "out:bf16" if eff_out_bf16 else "out:f32",
            *ep_feats,
        ],
        setup_lines=setup_lines,
        scale_var="scale_ab" if s_mode == "per_tensor" else None,
        per_block_scale=(s_mode == "per_block"),
    )


def lower_tc_splitk_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None,
    *,
    split_k: int = 4,
    bm: int = 64,
    bn: int = 64,
    bk: int | None = None,
    stages: int = 2,
    epilogue_ops: Sequence[Any] = (),
    out_bf16: bool | None = None,
    weight_codec: CodecExpr | None = None,
    act_codomain: str | None = None,
    skip_fwht: bool = False,
    kernel_name: str | None = None,
) -> tuple[Sm120TcKernelSource, Sm120TcKernelSource]:
    """Lower a 2-stage Split-K SM120 Tensor-Core BF16/Codec GEMM (``C0_ADD`` + deferred epilogue)."""
    eff_sk = int(split_k)
    eff_bk = (64 if weight_codec is not None else 32) if bk is None else int(bk)
    if eff_sk < 1:
        raise ValueError(f"split_k must be >= 1, got split_k={split_k}")
    if bm not in (64, 128) or bn not in (64, 128):
        raise ValueError(f"bm and bn must be in {{64, 128}}, got bm={bm}, bn={bn}")
    if eff_bk not in (32, 64):
        raise ValueError(f"bk must be in {{32, 64}}, got bk={eff_bk}")
    if weight_codec is not None and eff_bk != 64:
        raise ValueError(
            f"Codec-staged Split-K TC GEMM requires bk=64 (matching 64-elem CodecMicroIR blocks), got bk={eff_bk}"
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
    eff_out_bf16 = _resolve_out_bf16(prog, out_bf16)
    eff_act = _resolve_act_codomain(prog, act_codomain)
    trans_a, trans_b = _resolve_trans_flags(prog)
    if (trans_a and eff_act != "bf16") or (not trans_b and weight_micro is not None):
        raise ValueError(f"Strided trans_a={trans_a}/trans_b={trans_b} requires BF16 operand without codec/quant")
    a_param, a_setup, s1_extra_helpers, act_sig, act_feats = _tc_act_stage_spec(eff_act)
    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=eff_out_bf16
    )
    warps_m, warps_n, total_warps, threads, _, _ = _tc_gemm_warp_layout(bm, bn)

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    trans_sig = f"_ta{int(trans_a)}_tb{int(trans_b)}" if (trans_a, trans_b) != (False, True) else ""
    codec_sig = (
        f"_wc{int(round(weight_micro.effective_bpe * 100))}"
        if weight_micro is not None
        else ""
    )
    base_name = prog.name if prog is not None else "gemm"
    kbase = _sanitize_ident(
        kernel_name
        or f"sm120_tc_splitk{eff_sk}_{base_name}_{bm}x{bn}x{eff_bk}_s{stages}{act_sig}{trans_sig}{codec_sig}_{ep_sig}"
    )
    s1_name = _sanitize_ident(f"{kbase}_s1_partial")
    s2_name = _sanitize_ident(f"{kbase}_s2_reduce")

    s1_setup_lines: list[str] = [
        *a_setup,
        "    const int64_t p_base = (static_cast<int64_t>(b) * SPLIT_K + sp) * M * N;",
        "    const int32_t total_k_tiles = (K + BK - 1) / BK;",
        "    const int32_t tiles_per_split = (total_k_tiles + SPLIT_K - 1) / SPLIT_K;",
        "    const int32_t kt_start = sp * tiles_per_split;",
        "    int32_t kt_end = kt_start + tiles_per_split;",
        "    if (kt_end > total_k_tiles) kt_end = total_k_tiles;",
        "    const int32_t slice_tiles = (kt_end > kt_start) ? (kt_end - kt_start) : 0;",
    ]
    s1_params, s1_b_ptr, s1_codec_decode_fn, lut_smem_bytes, lut_feats = _setup_tc_b_operand(
        a_param=a_param, out_param=("float* __restrict__ Partial", "Partial", "ptr"), extra_params=(),
        weight_micro=weight_micro, decode_fn_name=f"{s1_name}_decode_w", swz_fn="tc_sk_swz",
        total_warps=total_warps, threads=threads, extra_helpers=s1_extra_helpers, setup_lines=s1_setup_lines,
    )

    s1_features = [
        "mma.sync.m16n8k16.bf16",
        "ldmatrix.m8n8.x4",
        f"cp.async.stages={stages}",
        "__SWZ_TAG__",
        f"split_k={eff_sk}",
        *act_feats,
        "deferred_epilogue",
        "out:f32_partial",
    ]
    if weight_micro is not None:
        s1_features.extend(
            [
                "codec_micro_ir_staged_tc",
                f"codec_bpe:{weight_micro.effective_bpe:.3f}",
                *lut_feats,
            ]
        )

    stage1 = _emit_tc_gemm_kernel(
        kname=s1_name,
        kernel_kind="tc_splitk_gemm_codec_s1" if weight_micro is not None else "tc_splitk_gemm_s1",
        bm=bm,
        bn=bn,
        bk=eff_bk,
        stages=stages,
        elem_bytes=2,
        swz_fn_name="tc_sk_swz",
        load_fn_name=f"tc_sk_load_tile_bf16_{bm}_{eff_bk}",
        mma_fn="mma_bf16_m16n8k16",
        params=s1_params,
        extra_helpers=s1_extra_helpers,
        ep_fn_lines=[],
        ep_call_suffix="",
        eff_eps=(),
        out_bf16=False,
        tile_config=(
            ("split_k", eff_sk),
            ("bm", bm),
            ("bn", bn),
            ("bk", eff_bk),
            ("stages", stages),
            ("warps_m", warps_m),
            ("warps_n", warps_n),
            ("has_weight_codec", weight_micro is not None),
            ("act_codomain", eff_act),
        ),
        features=s1_features,
        extra_constexprs=[f"    constexpr int SPLIT_K = {eff_sk};"],
        setup_lines=s1_setup_lines,
        num_tiles_var="slice_tiles",
        b_ptr=s1_b_ptr,
        codec_decode_fn=s1_codec_decode_fn,
        act_codomain=eff_act,
        split_k=True,
        kt_start_prefix="kt_start + ",
        partial_store=True,
        extra_smem_bytes=lut_smem_bytes,
        trans_a=trans_a,
        trans_b=trans_b,
    )

    o_ty = "uint16_t" if eff_out_bf16 else "float"
    s2_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ Partial", "Partial", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        *ep_params,
    ]
    s2_sig = ",\n    ".join(p[0] for p in s2_params)
    ep_expr = _ep_wrap("acc", "col", "out_idx", bool(ep_fn_lines), ep_call_suffix)
    store_stmt = (
        f"    O[out_idx] = f32_to_bf16_rn({ep_expr});"
        if eff_out_bf16
        else f"    O[out_idx] = {ep_expr};"
    )
    s2_src_str = (
        "\n".join(
            [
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
        )
        + "\n"
    )
    stage2 = Sm120TcKernelSource(
        kernel_name=s2_name,
        cuda_source=s2_src_str,
        source_sha256=hashlib.sha256(s2_src_str.encode("utf-8")).hexdigest(),
        kernel_kind="tc_splitk_gemm_s2",
        tile_config=(("split_k", eff_sk), ("out_bf16", eff_out_bf16)),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in s2_params),
        param_ctypes=tuple(p[2] for p in s2_params),
        default_block=(256, 1, 1),
        smem_bytes=0,
        features=tuple(
            [
                f"split_k={eff_sk}",
                "c0_add_reduce",
                "out:bf16" if eff_out_bf16 else "out:f32",
                *ep_feats,
            ]
        ),
    )
    return stage1, stage2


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
    """Lower a multi-stratum contraction ``BF16 [0..K_hi) + FP8/NVFP4 [K_hi..K)`` into ONE SM120 TC kernel."""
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

    eff_out_bf16 = _resolve_out_bf16(prog, out_bf16)
    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=eff_out_bf16
    )
    warps_m, warps_n, total_warps, threads, warp_m16, warp_n16 = _tc_gemm_warp_layout(bm, bn)

    bk_hi, bk_hi_v4, k_steps_hi = 32, 4, 2
    stage_a_hi_v4, stage_b_hi_v4 = bm * bk_hi_v4, bn * bk_hi_v4
    swz_hi_decl, swz_hi_tag = _emit_smem_swizzle_fn(
        "tc_ms_swz_hi", _make_smem_layout_morphism(bm, bk_hi, elem_bytes=2)
    )

    bk_lo = 64
    lo_elem_bytes = 1 if low_is_fp8 else 2
    bk_lo_v4 = bk_lo // (16 // lo_elem_bytes)
    k_steps_lo = bk_lo // (32 if low_is_fp8 else 16)
    stage_a_lo_v4, stage_b_lo_v4 = bm * bk_lo_v4, bn * bk_lo_v4
    smem_bytes = max(
        stages * (stage_a_hi_v4 + stage_b_hi_v4) * 16,
        stages * (stage_a_lo_v4 + stage_b_lo_v4) * 16,
    )
    swz_lo_decl, swz_lo_tag = _emit_smem_swizzle_fn(
        "tc_ms_swz_lo", _make_smem_layout_morphism(bm, bk_lo, elem_bytes=lo_elem_bytes)
    )

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    base_name = prog.name if prog is not None else "ms_gemm"
    kname = _sanitize_ident(
        kernel_name
        or f"sm120_tc_multistratum_{base_name}_bf16_{low_tag}_{bm}x{bn}_s{stages}_{ep_sig}"
    )

    o_ty = "uint16_t" if eff_out_bf16 else "float"
    codec_fn_src: list[str] = []
    lo_lut_feats: list[str] = []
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
        lo_load_fn = f"tc_ms_load_lo_fp8_{bm}_{bk_lo}"
        stratum1_lines = [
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
            *_emit_tc_gemm_kloop(
                stages=stages,
                load_fn=lo_load_fn,
                swz_fn="tc_ms_swz_lo",
                mma_fn="mma_fp8_e4m3_m16n8k32",
                a_ptr="A_lo_b",
                b_ptr="B_lo_b",
                k_var="K_lo",
                bk_expr="BK_LO",
                bk_v4_expr="BK_LO_V4",
                k_steps_expr="K_STEPS_LO",
                sa_all="sA_lo_all",
                sb_all="sB_lo_all",
                stage_a_v4="STAGE_A_LO_V4",
                stage_b_v4="STAGE_B_LO_V4",
                num_tiles_var="num_k_lo",
                acc_name="rC",
                indent="        ",
            ),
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
        assert low_micro is not None
        lo_lut_lines, lo_lut_overrides, lo_lut_smem_bytes, lo_lut_feats = _plan_sm120_cta_lut_preload(
            low_micro,
            "B_lo_",
            smem_base_expr="smem_raw + STAGES * (STAGE_A_LO_V4 + STAGE_B_LO_V4)",
            threads=threads,
            indent="        ",
        )
        smem_bytes = max(
            stages * (stage_a_hi_v4 + stage_b_hi_v4) * 16,
            stages * (stage_a_lo_v4 + stage_b_lo_v4) * 16 + lo_lut_smem_bytes,
        )
        codec_params, codec_call_args = _tc_codec_params_and_call_args(
            low_micro,
            "B_lo_",
            "blk_idx",
            "static_cast<int64_t>(kb)",
            ptr_overrides=lo_lut_overrides,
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
        lo_load_fn = f"tc_ms_load_lo_bf16_{bm}_{bk_lo}"
        stratum1_lines = [
            "    const int32_t num_k_lo = (K_lo > 0) ? ((K_lo + BK_LO - 1) / BK_LO) : 0;",
            "    if (num_k_lo > 0) {",
            "        __syncthreads();",
            "        u128_t* sA_lo_all = smem_raw;",
            "        u128_t* sB_lo_all = smem_raw + STAGES * STAGE_A_LO_V4;",
            "        const uint16_t* A_lo_b = A_lo + static_cast<int64_t>(b) * M * K_lo;",
            "        const int32_t n_blocks_lo = K_lo >> 6;",
            *lo_lut_lines,
            *_emit_tc_codec_decode_b_lambda(
                "decode_b_lo_tile",
                total_warps=total_warps,
                bk_v4_expr="BK_LO_V4",
                swz_fn="tc_ms_swz_lo",
                n_blocks_var="n_blocks_lo",
                codec_fn_name=codec_fn_name,
                codec_call_str=codec_call_str,
                indent="        ",
            ),
            *_emit_tc_gemm_kloop(
                stages=stages,
                load_fn=lo_load_fn,
                swz_fn="tc_ms_swz_lo",
                mma_fn="mma_bf16_m16n8k16",
                a_ptr="A_lo_b",
                b_ptr=None,
                k_var="K_lo",
                bk_expr="BK_LO",
                bk_v4_expr="BK_LO_V4",
                k_steps_expr="K_STEPS_LO",
                sa_all="sA_lo_all",
                sb_all="sB_lo_all",
                stage_a_v4="STAGE_A_LO_V4",
                stage_b_v4="STAGE_B_LO_V4",
                num_tiles_var="num_k_lo",
                acc_name="rC",
                codec_decode_fn="decode_b_lo_tile",
                indent="        ",
            ),
            "    }",
        ]

    hi_load_fn = f"tc_ms_load_hi_bf16_{bm}_{bk_hi}"
    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        _TC_NVRTC_PRELUDE,
        *codec_fn_src,
        swz_hi_decl,
        swz_lo_decl,
        *ep_fn_lines,
        *_emit_tc_load_tile_fn(
            hi_load_fn, "tc_ms_swz_hi", elem_bytes=2, bk_v4=bk_hi_v4, threads=threads
        ),
        *_emit_tc_load_tile_fn(
            lo_load_fn,
            "tc_ms_swz_lo",
            elem_bytes=lo_elem_bytes,
            bk_v4=bk_lo_v4,
            threads=threads,
        ),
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
        *_emit_tc_cta_coord_prologue(split_k=False),
        "    const int64_t o_batch = static_cast<int64_t>(b) * M * N;",
        *_emit_tc_acc_zero_init("rC"),
        "    const int32_t num_k_hi = (K_hi > 0) ? ((K_hi + BK_HI - 1) / BK_HI) : 0;",
        "    if (num_k_hi > 0) {",
        "        u128_t* sA_hi_all = smem_raw;",
        "        u128_t* sB_hi_all = smem_raw + STAGES * STAGE_A_HI_V4;",
        "        const uint16_t* A_hi_b = A_hi + static_cast<int64_t>(b) * M * K_hi;",
        "        const uint16_t* B_hi_b = B_hi + static_cast<int64_t>(b) * N * K_hi;",
        *_emit_tc_gemm_kloop(
            stages=stages,
            load_fn=hi_load_fn,
            swz_fn="tc_ms_swz_hi",
            mma_fn="mma_bf16_m16n8k16",
            a_ptr="A_hi_b",
            b_ptr="B_hi_b",
            k_var="K_hi",
            bk_expr="BK_HI",
            bk_v4_expr="BK_HI_V4",
            k_steps_expr="K_STEPS_HI",
            sa_all="sA_hi_all",
            sb_all="sB_hi_all",
            stage_a_v4="STAGE_A_HI_V4",
            stage_b_v4="STAGE_B_HI_V4",
            num_tiles_var="num_k_hi",
            acc_name="rC",
            indent="        ",
        ),
        "    }",
        *stratum1_lines,
        *_emit_tc_gemm_store_epilogue(
            out_bf16=eff_out_bf16,
            has_ep=bool(ep_fn_lines),
            ep_call_suffix=ep_call_suffix,
            acc_name="rC",
        ),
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
        "out:bf16" if eff_out_bf16 else "out:f32",
        *lo_lut_feats,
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
# 2. Composable SM120 Tensor-Core FlashAttention Builder (Fwd / Bwd / Paged / Split-KV / Dual-View)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FaConfig:
    """Normalized tile geometry and guard parameters shared by all TC-FA emitters."""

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


def _resolve_fa_config(
    prog: TileMonoidProgram | None,
    *,
    bq: int,
    bkv: int,
    head_dim: int | None,
    causal: bool | None,
    softcap: float | None,
    window_size: int | None,
    scale: float | None,
    causal_diag: int | None,
    save_lse: bool | None,
    default_save_lse: bool = True,
    require_bkv64: bool = False,
) -> _FaConfig:
    if require_bkv64:
        if bq != 64 or bkv != 64:
            raise ValueError(
                f"TC FlashAttention backward requires bq=64, bkv=64 (4 warps x 16), got bq={bq}, bkv={bkv}"
            )
    else:
        if bq != 64:
            raise ValueError(f"bq must be 64 (4 warps x 16 Q-rows), got bq={bq}")
        if bkv not in (32, 64):
            raise ValueError(f"bkv must be in {{32, 64}}, got bkv={bkv}")

    ir_hd = 64
    ir_causal = True
    ir_causal_diag = 1
    ir_window = 0
    ir_softcap = 0.0
    ir_scale: float | None = None
    ir_save_lse = default_save_lse

    if prog is not None:
        type_check_program(prog)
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
        ir_save_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", default_save_lse)))

    eff_hd = int(ir_hd if head_dim is None else head_dim)
    if eff_hd not in (64, 128):
        raise ValueError(f"head_dim must be in {{64, 128}}, got head_dim={eff_hd}")
    eff_causal = bool(ir_causal if causal is None else causal)
    eff_diag = int(ir_causal_diag if causal_diag is None else causal_diag)
    eff_window = int(ir_window if window_size is None else window_size)
    eff_softcap = float(ir_softcap if softcap is None else softcap)
    if scale is not None:
        eff_scale = float(scale)
    elif ir_scale is not None:
        eff_scale = float(ir_scale)
    else:
        eff_scale = 1.0 / math.sqrt(eff_hd)
    eff_save_lse = bool(ir_save_lse if save_lse is None else save_lse)

    d16 = eff_hd // 8
    rows_per_it = 128 // d16
    return _FaConfig(
        bq=bq,
        bkv=bkv,
        head_dim=eff_hd,
        causal=eff_causal,
        causal_diag=eff_diag,
        window_size=eff_window,
        softcap=eff_softcap,
        scale=eff_scale,
        save_lse=eff_save_lse,
        d16=d16,
        k_tiles=eff_hd // 16,
        d_n8=d16,
        kv_n8=bkv // 8,
        kv_k16=bkv // 16,
        rows_per_it=rows_per_it,
        load_iters=bkv // rows_per_it,
        smem_it_bytes=rows_per_it * d16 * 16,
        row16_bytes=16 * d16 * 16,
        scale_l2=eff_scale * _LOG2E,
        has_softcap=eff_softcap > 0.0,
        has_window=eff_window > 0,
    )


def _fa_guard_tags(
    cfg: _FaConfig,
    *,
    include_lse: bool = True,
    eff_eps: tuple[TcEpilogueOp, ...] = (),
) -> list[str]:
    tags: list[str] = []
    if cfg.causal:
        tags.append("causal")
    if cfg.has_window:
        tags.append(f"win{cfg.window_size}")
    if cfg.has_softcap:
        tags.append(f"cap{cfg.softcap:g}".replace(".", "p"))
    if include_lse and cfg.save_lse:
        tags.append("lse")
    if eff_eps:
        tags.append("_".join(op.kind for op in eff_eps))
    return tags


def _fa_guard_features(cfg: _FaConfig, *, dynamic_diag: bool = False) -> list[str]:
    feats: list[str] = []
    if cfg.causal:
        feats.append("causal" if dynamic_diag else f"causal(diag={cfg.causal_diag})")
    if cfg.has_window:
        feats.append(f"window({cfg.window_size})")
    if cfg.has_softcap:
        feats.append(f"softcap({cfg.softcap:g})")
    return feats


def _emit_fa_qk_mma_fn(fn_name: str, kv_n8: int, k_tiles: int, row16_bytes: int) -> list[str]:
    """Emit pipelined ``ldmatrix.x4`` + ``mma.sync.m16n8k16`` Q@K^T helper."""
    return [
        f"__device__ __forceinline__ void {fn_name}(",
        f"    float (&s)[{kv_n8}][4], const uint32_t (&rA)[{k_tiles}][4], const uint32_t (&sB_ld_base)[4]) {{",
        f"    constexpr int NP_CNT = {kv_n8 // 2};",
        f"    constexpr int QK_STEPS = {k_tiles * (kv_n8 // 2)};",
        f"    constexpr uint32_t ROW16_BYTES = {row16_bytes}U;",
        "    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;",
        "    ldmatrix_x4_u32(b0, b1, b2, b3, sB_ld_base[0]);",
        "    #pragma unroll",
        "    for (int step = 0; step < QK_STEPS; ++step) {",
        "        const int kt = step / NP_CNT;",
        "        const int np = step - kt * NP_CNT;",
        "        if (step + 1 < QK_STEPS) {",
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
    ]


def _emit_fa_pv_mma_fn(
    fn_name: str,
    d_n8: int,
    kv_k16: int,
    row16_bytes: int,
    *,
    zero_init: bool = False,
) -> list[str]:
    """Emit pipelined ``ldmatrix.x4.trans`` + ``mma.sync.m16n8k16`` P@V (or dS@K) helper."""
    mma_lines = (
        [
            "        if (ks == 0) {",
            "            mma_bf16_m16n8k16_zero(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],",
            "                                   p[0][0], p[0][1], p[0][2], p[0][3], b0, b1);",
            "            mma_bf16_m16n8k16_zero(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],",
            "                                   p[0][0], p[0][1], p[0][2], p[0][3], b2, b3);",
            "        } else {",
            "            mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],",
            "                              p[ks][0], p[ks][1], p[ks][2], p[ks][3], b0, b1);",
            "            mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],",
            "                              p[ks][0], p[ks][1], p[ks][2], p[ks][3], b2, b3);",
            "        }",
        ]
        if zero_init
        else [
            "        mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],",
            "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b0, b1);",
            "        mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],",
            "                          p[ks][0], p[ks][1], p[ks][2], p[ks][3], b2, b3);",
        ]
    )
    return [
        f"__device__ __forceinline__ void {fn_name}(",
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
        *mma_lines,
        "        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;",
        "    }",
        "}",
    ]


def _emit_fa_kv_bounds(
    cfg: _FaConfig,
    *,
    diag_expr: str | None = None,
    split_kv: int | None = None,
    compute_inner: bool = True,
) -> list[str]:
    """Emit specialized KV tile range + optional unmasked interior bounds."""
    lines: list[str] = []
    if split_kv is not None:
        lines.extend(
            [
                f"    const int32_t total_kv_tiles = (KV_len + {cfg.bkv - 1}) / {cfg.bkv};",
                f"    const int32_t tiles_per_split = (total_kv_tiles + {split_kv - 1}) / {split_kv};",
                "    const int32_t part_t_beg = sp * tiles_per_split;",
                "    int32_t part_t_end = part_t_beg + tiles_per_split;",
                "    if (part_t_end > total_kv_tiles) part_t_end = total_kv_tiles;",
            ]
        )
    if diag_expr is not None:
        lines.append(f"    const int32_t dyn_diag = {diag_expr};")
        lines.append("    (void)dyn_diag;")
    lines.extend(["    int32_t k_beg = 0;", "    int32_t k_end = KV_len;"])
    if cfg.causal:
        c_end = (
            f"q0 + {cfg.bq - 1} + dyn_diag"
            if diag_expr is not None
            else f"q0 + {cfg.bq - 1 + cfg.causal_diag}"
        )
        lines.extend(
            [
                f"    const int32_t c_end = {c_end};",
                "    if (c_end < k_end) k_end = (c_end > 0) ? c_end : 0;",
            ]
        )
    if cfg.has_window:
        lines.extend(
            [
                f"    const int32_t w_lo = q0 - {cfg.window_size - 1};",
                "    if (w_lo > k_beg) k_beg = w_lo;",
            ]
        )
        if not cfg.causal:
            lines.extend(
                [
                    f"    const int32_t w_hi = q0 + {cfg.bq - 1 + cfg.window_size};",
                    "    if (w_hi < k_end) k_end = w_hi;",
                ]
            )
    tb_qual = "int32_t" if split_kv is not None else "const int32_t"
    lines.extend(
        [
            f"    {tb_qual} t_beg = k_beg / {cfg.bkv};",
            f"    {tb_qual} t_end = (k_end + {cfg.bkv - 1}) / {cfg.bkv};",
        ]
    )
    if split_kv is not None:
        lines.extend(
            [
                "    if (t_beg < part_t_beg) t_beg = part_t_beg;",
                "    if (t_end > part_t_end) t_end = part_t_end;",
            ]
        )
    if not compute_inner:
        return lines

    lines.extend(
        [
            "    int32_t inner_beg = t_beg;",
            f"    int32_t k_full_end = (KV_len / {cfg.bkv}) * {cfg.bkv};",
        ]
    )
    if cfg.causal:
        lines.extend(
            [
                f"    const int32_t c_full = q0 + {cfg.causal_diag};",
                f"    const int32_t c_full_al = (c_full > 0) ? (c_full & ~({cfg.bkv} - 1)) : 0;",
                "    if (c_full_al < k_full_end) k_full_end = c_full_al;",
            ]
        )
    if cfg.has_window:
        lines.extend(
            [
                f"    const int32_t w_inner_k = q0 + {cfg.bq - 1} - {cfg.window_size - 1};",
                "    if (w_inner_k > 0) {",
                f"        const int32_t wb = (w_inner_k + {cfg.bkv - 1}) / {cfg.bkv};",
                "        if (wb > inner_beg) inner_beg = wb;",
                "    }",
            ]
        )
        if not cfg.causal:
            lines.extend(
                [
                    f"    const int32_t w_full_hi = q0 + {cfg.window_size};",
                    f"    const int32_t w_full_al = (w_full_hi > 0) ? (w_full_hi & ~({cfg.bkv} - 1)) : 0;",
                    "    if (w_full_al < k_full_end) k_full_end = w_full_al;",
                ]
            )
    lines.extend(
        [
            f"    int32_t inner_end = k_full_end / {cfg.bkv};",
            "    if (inner_end > t_end) inner_end = t_end;",
            "    if (inner_end < inner_beg) inner_end = inner_beg;",
        ]
    )
    return lines


def _emit_fa_softmax_step(
    cfg: _FaConfig,
    *,
    is_inner: bool,
    sp_var: str = "sp",
    use_dyn_diag: bool = False,
    indent: str = "        ",
) -> list[str]:
    """Emit specialized base-2 online-softmax rescaling & BF16 P-packing."""
    lines: list[str] = [
        f"{indent}float rm0 = -1.0e30f, rm1 = -1.0e30f;",
        f"{indent}#pragma unroll",
        f"{indent}for (int n = 0; n < {cfg.kv_n8}; ++n) {{",
    ]
    if is_inner and not cfg.has_softcap:
        lines.extend(
            [
                f"{indent}    rm0 = fmaxf(rm0, fmaxf({sp_var}.s[n][0], {sp_var}.s[n][1]));",
                f"{indent}    rm1 = fmaxf(rm1, fmaxf({sp_var}.s[n][2], {sp_var}.s[n][3]));",
            ]
        )
    else:
        if not is_inner:
            lines.append(f"{indent}    const int32_t kg_a = k0 + n * 8 + tid4 * 2;")
            lines.append(f"{indent}    const int32_t kg_b = kg_a + 1;")
        diag_term = "dyn_diag" if use_dyn_diag else str(cfg.causal_diag)

        def _logit_expr(s_expr: str, q_expr: str, k_expr: str) -> str:
            if cfg.has_softcap:
                cap_l2 = _fmt_f32(cfg.softcap * _LOG2E)
                s_inv_cap = _fmt_f32(cfg.scale / cfg.softcap)
                val_expr = f"(tanhf({s_expr} * {s_inv_cap}) * {cap_l2})"
            else:
                val_expr = f"({s_expr} * {_fmt_f32(cfg.scale_l2)})"
            if is_inner:
                return val_expr
            conds = [f"{k_expr} >= KV_len"]
            if cfg.causal:
                conds.append(f"{k_expr} >= {q_expr} + {diag_term}")
            if cfg.has_window:
                conds.append(f"{q_expr} - {k_expr} >= {cfg.window_size}")
                if not cfg.causal:
                    conds.append(f"{k_expr} - {q_expr} >= {cfg.window_size}")
            return f"(({' || '.join(conds)}) ? -1.0e30f : {val_expr})"

        lines.extend(
            [
                f"{indent}    {sp_var}.s[n][0] = {_logit_expr(f'{sp_var}.s[n][0]', 'qg0', 'kg_a')};",
                f"{indent}    {sp_var}.s[n][1] = {_logit_expr(f'{sp_var}.s[n][1]', 'qg0', 'kg_b')};",
                f"{indent}    {sp_var}.s[n][2] = {_logit_expr(f'{sp_var}.s[n][2]', 'qg1', 'kg_a')};",
                f"{indent}    {sp_var}.s[n][3] = {_logit_expr(f'{sp_var}.s[n][3]', 'qg1', 'kg_b')};",
                f"{indent}    rm0 = fmaxf(rm0, fmaxf({sp_var}.s[n][0], {sp_var}.s[n][1]));",
                f"{indent}    rm1 = fmaxf(rm1, fmaxf({sp_var}.s[n][2], {sp_var}.s[n][3]));",
            ]
        )

    lines.extend(
        [
            f"{indent}}}",
            *_emit_xor_reduce_stmts("rm0", "max", _SM120_QUAD_XOR_MASKS, indent=indent),
            *_emit_xor_reduce_stmts("rm1", "max", _SM120_QUAD_XOR_MASKS, indent=indent),
        ]
    )
    if is_inner and not cfg.has_softcap:
        lines.extend(
            [
                f"{indent}rm0 *= {_fmt_f32(cfg.scale_l2)};",
                f"{indent}rm1 *= {_fmt_f32(cfg.scale_l2)};",
            ]
        )

    lines.extend(
        [
            f"{indent}if (rm0 > -1.0e20f) {{",
            f"{indent}    if (m0 <= -1.0e20f) {{",
            f"{indent}        m0 = rm0;",
            f"{indent}    }} else if (rm0 > m0) {{",
            f"{indent}        const float a0 = exp2f(m0 - rm0);",
            f"{indent}        l0 *= a0;",
            f"{indent}        #pragma unroll",
            f"{indent}        for (int d = 0; d < {cfg.d_n8}; ++d) {{ rO[d][0] *= a0; rO[d][1] *= a0; }}",
            f"{indent}        m0 = rm0;",
            f"{indent}    }}",
            f"{indent}}}",
            f"{indent}if (rm1 > -1.0e20f) {{",
            f"{indent}    if (m1 <= -1.0e20f) {{",
            f"{indent}        m1 = rm1;",
            f"{indent}    }} else if (rm1 > m1) {{",
            f"{indent}        const float a1 = exp2f(m1 - rm1);",
            f"{indent}        l1 *= a1;",
            f"{indent}        #pragma unroll",
            f"{indent}        for (int d = 0; d < {cfg.d_n8}; ++d) {{ rO[d][2] *= a1; rO[d][3] *= a1; }}",
            f"{indent}        m1 = rm1;",
            f"{indent}    }}",
            f"{indent}}}",
            f"{indent}const float nm0 = -m0, nm1 = -m1;",
            f"{indent}(void)nm0; (void)nm1;",
            f"{indent}float rs0 = 0.0f, rs1 = 0.0f;",
            f"{indent}#pragma unroll",
            f"{indent}for (int ks = 0; ks < {cfg.kv_k16}; ++ks) {{",
            f"{indent}    const int n0 = 2 * ks, n1 = 2 * ks + 1;",
        ]
    )

    def _prob_expr(s_expr: str, m_expr: str, nm_expr: str) -> str:
        if is_inner and not cfg.has_softcap:
            return f"exp2f(fmaf({s_expr}, {_fmt_f32(cfg.scale_l2)}, {nm_expr}))"
        if is_inner:
            return f"exp2f({s_expr} - {m_expr})"
        return f"(({s_expr} <= -1.0e20f) ? 0.0f : exp2f({s_expr} - {m_expr}))"

    lines.extend(
        [
            f"{indent}    const float p00 = {_prob_expr(f'{sp_var}.s[n0][0]', 'm0', 'nm0')};",
            f"{indent}    const float p01 = {_prob_expr(f'{sp_var}.s[n0][1]', 'm0', 'nm0')};",
            f"{indent}    const float p02 = {_prob_expr(f'{sp_var}.s[n0][2]', 'm1', 'nm1')};",
            f"{indent}    const float p03 = {_prob_expr(f'{sp_var}.s[n0][3]', 'm1', 'nm1')};",
            f"{indent}    const float p10 = {_prob_expr(f'{sp_var}.s[n1][0]', 'm0', 'nm0')};",
            f"{indent}    const float p11 = {_prob_expr(f'{sp_var}.s[n1][1]', 'm0', 'nm0')};",
            f"{indent}    const float p12 = {_prob_expr(f'{sp_var}.s[n1][2]', 'm1', 'nm1')};",
            f"{indent}    const float p13 = {_prob_expr(f'{sp_var}.s[n1][3]', 'm1', 'nm1')};",
            f"{indent}    rs0 += (p00 + p01) + (p10 + p11);",
            f"{indent}    rs1 += (p02 + p03) + (p12 + p13);",
            f"{indent}    {sp_var}.p[ks][0] = pack_bf16x2(p00, p01);",
            f"{indent}    {sp_var}.p[ks][1] = pack_bf16x2(p02, p03);",
            f"{indent}    {sp_var}.p[ks][2] = pack_bf16x2(p10, p11);",
            f"{indent}    {sp_var}.p[ks][3] = pack_bf16x2(p12, p13);",
            f"{indent}}}",
            *_emit_xor_reduce_stmts("rs0", "sum", _SM120_QUAD_XOR_MASKS, indent=indent),
            *_emit_xor_reduce_stmts("rs1", "sum", _SM120_QUAD_XOR_MASKS, indent=indent),
            f"{indent}l0 += rs0;",
            f"{indent}l1 += rs1;",
        ]
    )
    return lines


def _emit_fa_q_stage_and_ldmatrix(
    swz_fn: str, *, row_step_var: str = "kv_row_step", indent: str = "    "
) -> list[str]:
    return [
        f"{indent}{{",
        f"{indent}    const uint16_t* gQ_cur = Q_b + static_cast<int64_t>(q0 + ld_r0) * HEAD_DIM + ld_c16 * 8;",
        f"{indent}    constexpr int Q_LOAD_ITERS = BQ / ROWS_PER_IT;",
        f"{indent}    #pragma unroll",
        f"{indent}    for (int it = 0; it < Q_LOAD_ITERS; ++it) {{",
        f"{indent}        if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) {{",
        f"{indent}            cp_async_16B_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, gQ_cur + it * {row_step_var});",
        f"{indent}        }} else {{",
        f"{indent}            cp_async_16B_zfill_u32(sK_base_u32 + static_cast<uint32_t>(it) * SMEM_IT_BYTES, Q_b, 0);",
        f"{indent}        }}",
        f"{indent}    }}",
        f"{indent}}}",
        f"{indent}cp_async_commit();",
        f"{indent}cp_async_wait<0>();",
        f"{indent}__syncthreads();",
        f"{indent}uint32_t rQ[K_TILES][4];",
        f"{indent}const int q_ld_row = warp * 16 + (lane & 15);",
        f"{indent}const int q_ld_hi = lane >> 4;",
        f"{indent}if (warp_active) {{",
        f"{indent}    #pragma unroll",
        f"{indent}    for (int kt = 0; kt < K_TILES; ++kt) {{",
        f"{indent}        ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],",
        f"{indent}                    &sK[q_ld_row * D16 + {swz_fn}(q_ld_row, kt * 2 + q_ld_hi)]);",
        f"{indent}    }}",
        f"{indent}}}",
        f"{indent}__syncthreads();",
    ]


def _emit_fa_kv_cp_async_lambdas(
    inner_name: str, bound_name: str, zfill_ptr: str
) -> list[str]:
    return [
        f"    auto {inner_name} = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step) {{",
        "        #pragma unroll",
        "        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step);",
        "        }",
        "    };",
        f"    auto {bound_name} = [&](uint32_t smem_base, const uint16_t* g_base, int64_t r_step, int32_t r_start, int32_t r_max) {{",
        "        #pragma unroll",
        "        for (int it = 0; it < LOAD_ITERS; ++it) {",
        "            if (r_start + ld_r0 + it * ROWS_PER_IT < r_max) {",
        "                cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, g_base + it * r_step);",
        "            } else {",
        f"                cp_async_16B_zfill_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, {zfill_ptr}, 0);",
        "            }",
        "        }",
        "    };",
    ]


def _emit_fa_output_store(
    cfg: _FaConfig,
    *,
    batch_var: str,
    has_ep: bool,
    ep_call_suffix: str,
    partial_f32: bool = False,
) -> list[str]:
    """Emit normalized BF16/epilogue/LSE or FP32 split-KV partial store."""
    ln2_lit = _fmt_f32(_LN2)
    lines = [
        "    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;",
        "    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;",
    ]
    for row_idx, qg, m_v, l_v, inv_l, r0_c, r1_c in (
        (0, "qg0", "m0", "l0", "inv_l0", "0", "1"),
        (1, "qg1", "m1", "l1", "inv_l1", "2", "3"),
    ):
        if partial_f32:
            lines.extend(
                [
                    f"    if ({qg} < Q_len) {{",
                    f"        float* row_o{row_idx} = O_part_b + static_cast<int64_t>({qg}) * HEAD_DIM;",
                    "        #pragma unroll",
                    "        for (int d = 0; d < D_N8; ++d) {",
                    "            const int32_t c0 = d * 8 + tid4 * 2;",
                    f"            row_o{row_idx}[c0] = rO[d][{r0_c}] * {inv_l};",
                    f"            row_o{row_idx}[c0 + 1] = rO[d][{r1_c}] * {inv_l};",
                    "        }",
                    "        if (tid4 == 0) {",
                    f"            LSE_part_b[{qg}] = ({l_v} > 0.0f) ? ({m_v} * {ln2_lit} + logf({l_v})) : -__uint_as_float(0x7F800000U);",
                    "        }",
                    "    }",
                ]
            )
        else:
            v0 = _ep_wrap(f"rO[d][{r0_c}] * {inv_l}", "c0", f"row_off{row_idx} + c0", has_ep, ep_call_suffix)
            v1 = _ep_wrap(f"rO[d][{r1_c}] * {inv_l}", "c0 + 1", f"row_off{row_idx} + c0 + 1", has_ep, ep_call_suffix)
            lse_lines = (
                [
                    "        if (LSE != nullptr && tid4 == 0) {",
                    f"            LSE[static_cast<int64_t>({batch_var}) * Q_len + {qg}] = ({l_v} > 0.0f) ? ({m_v} * {ln2_lit} + logf({l_v})) : -__uint_as_float(0x7F800000U);",
                    "        }",
                ]
                if cfg.save_lse
                else []
            )
            lines.extend(
                [
                    f"    if ({qg} < Q_len) {{",
                    f"        const int64_t row_off{row_idx} = (static_cast<int64_t>({batch_var}) * Q_len + {qg}) * HEAD_DIM;",
                    f"        uint16_t* row_o{row_idx} = O_b + static_cast<int64_t>({qg}) * HEAD_DIM;",
                    "        #pragma unroll",
                    "        for (int d = 0; d < D_N8; ++d) {",
                    "            const int32_t c0 = d * 8 + tid4 * 2;",
                    f"            const float v0 = {v0};",
                    f"            const float v1 = {v1};",
                    f"            *reinterpret_cast<uint32_t*>(row_o{row_idx} + c0) = pack_bf16x2(v0, v1);",
                    "        }",
                    *lse_lines,
                    "    }",
                ]
            )
    return lines


def _emit_fa_standard_tile_body(
    cfg: _FaConfig,
    *,
    is_inner: bool,
    qk_fn: str,
    pv_fn: str,
    sp_var: str = "sp",
) -> list[str]:
    load_v = (
        "        load_kv_inner(sV_base_u32, gV_cur, kv_row_step);"
        if is_inner
        else "        load_kv_bound(sV_base_u32, gV_cur, kv_row_step, k0, KV_len);"
    )
    return [
        f"        const int32_t k0 = tile * {cfg.bkv};",
        "        cp_async_wait<0>();",
        "        __syncthreads();",
        load_v,
        "        cp_async_commit();",
        "        gV_cur += kv_tile_step;",
        f"        union {{ float s[KV_N8][4]; uint32_t p[KV_K16][4]; }} {sp_var};",
        "        if (warp_active) {",
        f"            {qk_fn}({sp_var}.s, rQ, sK_ld_base);",
        *_emit_fa_softmax_step(cfg, is_inner=is_inner, sp_var=sp_var),
        "        }",
        "        cp_async_wait<0>();",
        "        __syncthreads();",
        "        if (tile + 1 < t_end) {",
        "            if (tile + 1 >= inner_beg && tile + 1 < inner_end) {",
        "                load_kv_inner(sK_base_u32, gK_cur, kv_row_step);",
        "            } else {",
        f"                load_kv_bound(sK_base_u32, gK_cur, kv_row_step, (tile + 1) * {cfg.bkv}, KV_len);",
        "            }",
        "            cp_async_commit();",
        "            gK_cur += kv_tile_step;",
        "        }",
        "        if (warp_active) {",
        f"            {pv_fn}(rO, {sp_var}.p, sV_ld_base);",
        "        }",
    ]


def _emit_fa_fwd_kernel(
    cfg: _FaConfig,
    *,
    kname: str,
    kernel_kind: str,
    swz_fn_name: str,
    qk_fn_name: str,
    pv_fn_name: str,
    smem_tiles: int,
    params: list[tuple[str, str, str]],
    ep_fn_lines: list[str],
    ep_call_suffix: str,
    eff_eps: tuple[TcEpilogueOp, ...],
    extra_constexprs: list[str],
    smem_decls: list[str],
    header_setup: list[str],
    main_loop_lines: list[str],
    batch_var: str,
    tile_config: tuple[tuple[str, Any], ...],
    features: list[str],
    partial_f32: bool = False,
) -> Sm120TcKernelSource:
    """Composable forward TC-FlashAttention kernel assembler."""
    smem_bytes = smem_tiles * cfg.bkv * cfg.d16 * 16
    swz_fn_decl, swz_tag = _emit_smem_swizzle_fn(
        swz_fn_name, _make_smem_layout_morphism(cfg.bkv, cfg.head_dim, elem_bytes=2)
    )
    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        _TC_NVRTC_PRELUDE,
        swz_fn_decl,
        *ep_fn_lines,
        *_emit_fa_qk_mma_fn(qk_fn_name, cfg.kv_n8, cfg.k_tiles, cfg.row16_bytes),
        *_emit_fa_pv_mma_fn(pv_fn_name, cfg.d_n8, cfg.kv_k16, cfg.row16_bytes),
        'extern "C" __global__ void __launch_bounds__(128)',
        f"{kname}(",
        f"    {sig_params}) {{",
        f"    constexpr int BQ = {cfg.bq};",
        f"    constexpr int BKV = {cfg.bkv};",
        f"    constexpr int HEAD_DIM = {cfg.head_dim};",
        *extra_constexprs,
        f"    constexpr int D16 = {cfg.d16};",
        f"    constexpr int K_TILES = {cfg.k_tiles};",
        f"    constexpr int D_N8 = {cfg.d_n8};",
        f"    constexpr int KV_N8 = {cfg.kv_n8};",
        f"    constexpr int KV_K16 = {cfg.kv_k16};",
        f"    constexpr int ROWS_PER_IT = {cfg.rows_per_it};",
        f"    constexpr int LOAD_ITERS = {cfg.load_iters};",
        f"    constexpr uint32_t SMEM_IT_BYTES = {cfg.smem_it_bytes}U;",
        "    extern __shared__ u128_t smem_raw[];",
        *smem_decls,
        *header_setup,
        *main_loop_lines,
        *_emit_fa_output_store(
            cfg,
            batch_var=batch_var,
            has_ep=bool(ep_fn_lines),
            ep_call_suffix=ep_call_suffix,
            partial_f32=partial_f32,
        ),
        "}",
    ]
    cuda_source = "\n".join(body_lines) + "\n"
    sha = hashlib.sha256(cuda_source.encode("utf-8")).hexdigest()
    final_feats = [swz_tag if f == "__SWZ_TAG__" else f for f in features]
    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=sha,
        kernel_kind=kernel_kind,
        tile_config=tile_config,
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(final_feats),
    )


def _emit_fa_common_thread_and_ro_init() -> list[str]:
    return [
        "    const int tid = static_cast<int>(threadIdx.x);",
        "    const int warp = tid >> 5;",
        "    const int lane = tid & 31;",
        "    const int gid = lane >> 2;",
        "    const int tid4 = lane & 3;",
        "    const int32_t qg0 = q0 + warp * 16 + gid;",
        "    const int32_t qg1 = qg0 + 8;",
        "    const bool warp_active = (q0 + warp * 16 < Q_len);",
        "    const int ld_r0 = tid / D16;",
        "    const int ld_c16 = tid - ld_r0 * D16;",
    ]


def _emit_fa_ro_zero_init() -> list[str]:
    return [
        "    float rO[D_N8][4];",
        "    #pragma unroll",
        "    for (int d = 0; d < D_N8; ++d) {",
        "        rO[d][0] = 0.0f; rO[d][1] = 0.0f; rO[d][2] = 0.0f; rO[d][3] = 0.0f;",
        "    }",
        "    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;",
    ]


def _emit_fa_ld_base_setup(swz_fn: str, *, dual_u: bool = False) -> list[str]:
    decls = (
        "        uint32_t sK_ld_base[4], sU0_ld_base[4], sU1_ld_base[4];"
        if dual_u
        else "        uint32_t sK_ld_base[4], sV_ld_base[4];"
    )
    assigns = (
        [
            f"            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + {swz_fn}(k_r_off, t4 * 2 + k_c_off)]);",
            f"            sU0_ld_base[t4] = cvta_shared_u32(&sU0[v_r_off * D16 + {swz_fn}(v_r_off, t4 * 2 + v_c_off)]);",
            f"            sU1_ld_base[t4] = cvta_shared_u32(&sU1[v_r_off * D16 + {swz_fn}(v_r_off, t4 * 2 + v_c_off)]);",
        ]
        if dual_u
        else [
            f"            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + {swz_fn}(k_r_off, t4 * 2 + k_c_off)]);",
            f"            sV_ld_base[t4] = cvta_shared_u32(&sV[v_r_off * D16 + {swz_fn}(v_r_off, t4 * 2 + v_c_off)]);",
        ]
    )
    return [
        decls,
        "        const int k_mat = lane >> 3;",
        "        const int k_r_off = (k_mat >> 1) * 8 + (lane & 7);",
        "        const int k_c_off = k_mat & 1;",
        "        const int v_r_off = lane & 15;",
        "        const int v_c_off = lane >> 4;",
        "        #pragma unroll",
        "        for (int t4 = 0; t4 < 4; ++t4) {",
        *assigns,
        "        }",
    ]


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
    """Lower a ``TileMonoidProgram`` ``ReduceNode(online_softmax)`` into SM120 TC FlashAttention."""
    cfg = _resolve_fa_config(
        prog,
        bq=bq,
        bkv=bkv,
        head_dim=head_dim,
        causal=causal,
        softcap=softcap,
        window_size=window_size,
        scale=scale,
        causal_diag=causal_diag,
        save_lse=save_lse,
        default_save_lse=True,
    )
    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=True
    )
    tag_parts = [f"d{cfg.head_dim}", f"q{bq}kv{bkv}", *_fa_guard_tags(cfg, eff_eps=eff_eps)]
    base_name = prog.name if prog is not None else "fa"
    kname = _sanitize_ident(
        kernel_name or f"sm120_tc_fa_{base_name}_{'_'.join(tag_parts)}"
    )

    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"),
        ("const uint16_t* __restrict__ K", "K", "ptr"),
        ("const uint16_t* __restrict__ V", "V", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"),
        *(
            [("float* __restrict__ LSE", "LSE", "ptr")]
            if cfg.save_lse
            else []
        ),
        ("int32_t batch", "batch", "i32"),
        ("int32_t Q_len", "Q_len", "i32"),
        ("int32_t KV_len", "KV_len", "i32"),
        *ep_params,
    ]
    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ;",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || q0 >= Q_len) return;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint16_t* K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const uint16_t* V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    uint16_t* O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_fa_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_fa_swz16(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    const int64_t kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        *_emit_fa_kv_cp_async_lambdas("load_kv_inner", "load_kv_bound", "K_b"),
        *_emit_fa_q_stage_and_ldmatrix("tc_fa_swz16"),
        *_emit_fa_ro_zero_init(),
        *_emit_fa_kv_bounds(cfg),
    ]
    main_loop_lines = [
        "    if (t_beg < t_end) {",
        *_emit_fa_ld_base_setup("tc_fa_swz16"),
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
        *_emit_fa_standard_tile_body(cfg, is_inner=False, qk_fn="tc_fa_qk_mma", pv_fn="tc_fa_pv_mma"),
        "        }",
        "        for (int32_t tile = inner_beg; tile < inner_end; ++tile) {",
        *_emit_fa_standard_tile_body(cfg, is_inner=True, qk_fn="tc_fa_qk_mma", pv_fn="tc_fa_pv_mma"),
        "        }",
        "        for (int32_t tile = inner_end; tile < t_end; ++tile) {",
        *_emit_fa_standard_tile_body(cfg, is_inner=False, qk_fn="tc_fa_qk_mma", pv_fn="tc_fa_pv_mma"),
        "        }",
        "    }",
    ]
    return _emit_fa_fwd_kernel(
        cfg,
        kname=kname,
        kernel_kind="tc_fa",
        swz_fn_name="tc_fa_swz16",
        qk_fn_name="tc_fa_qk_mma",
        pv_fn_name="tc_fa_pv_mma",
        smem_tiles=2,
        params=params,
        ep_fn_lines=ep_fn_lines,
        ep_call_suffix=ep_call_suffix,
        eff_eps=eff_eps,
        extra_constexprs=[],
        smem_decls=["    u128_t* sK = smem_raw;", "    u128_t* sV = smem_raw + BKV * D16;"],
        header_setup=header_setup,
        main_loop_lines=main_loop_lines,
        batch_var="b",
        tile_config=(
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", cfg.head_dim),
            ("causal", cfg.causal),
            ("causal_diag", cfg.causal_diag),
            ("window_size", cfg.window_size),
            ("softcap", cfg.softcap),
            ("scale", cfg.scale),
            ("save_lse", cfg.save_lse),
        ),
        features=[
            "mma.sync.m16n8k16.bf16.qk",
            "mma.sync.m16n8k16.bf16.pv",
            "ldmatrix.m8n8.x4",
            "ldmatrix.m8n8.x4.trans",
            "cp.async.kv_double_buf",
            "__SWZ_TAG__",
            f"head_dim={cfg.head_dim}",
            f"tile={bq}x{bkv}",
            *_fa_guard_features(cfg),
            *(["save_lse"] if cfg.save_lse else []),
            *ep_feats,
        ],
    )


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
    """Lower FlashAttention Backward (from ``adjoint_tile_monoid_program``) into SM120 TC CUDA."""
    cfg = _resolve_fa_config(
        prog,
        bq=bq,
        bkv=bkv,
        head_dim=head_dim,
        causal=causal,
        softcap=softcap,
        window_size=window_size,
        scale=scale,
        causal_diag=causal_diag,
        save_lse=False,
        default_save_lse=False,
        require_bkv64=True,
    )
    kv_d16 = bkv // 8
    q_k16 = bq // 16
    q_load_iters = bq // cfg.rows_per_it
    p_row16_bytes = 16 * kv_d16 * 16
    smem_u128_count = 2 * bkv * cfg.d16 + 2 * bq * cfg.d16 + 2 * bq * kv_d16
    smem_bytes = smem_u128_count * 16 + 2 * bq * 4

    tag_parts = [f"d{cfg.head_dim}", f"q{bq}kv{bkv}", *_fa_guard_tags(cfg, include_lse=False)]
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

    q_bounds_lines = ["    int32_t q_beg = 0;", "    int32_t q_end = Q_len;"]
    if cfg.causal:
        q_bounds_lines.extend(
            [
                f"    const int32_t c_qbeg = kv0 - {cfg.causal_diag - 1};",
                "    if (c_qbeg > q_beg) q_beg = c_qbeg;",
            ]
        )
    if cfg.has_window:
        q_bounds_lines.extend(
            [
                f"    const int32_t w_qend = kv0 + {bkv - 1 + cfg.window_size};",
                "    if (w_qend < q_end) q_end = w_qend;",
            ]
        )
        if not cfg.causal:
            q_bounds_lines.extend(
                [
                    f"    const int32_t w_qbeg = kv0 - {cfg.window_size - 1};",
                    "    if (w_qbeg > q_beg) q_beg = w_qbeg;",
                ]
            )
    q_bounds_lines.extend(
        [
            f"    const int32_t qt_beg = q_beg / {bq};",
            f"    const int32_t qt_end = (q_end + {bq - 1}) / {bq};",
        ]
    )

    scale_lit = _fmt_f32(cfg.scale)
    cap_lit = _fmt_f32(cfg.softcap) if cfg.has_softcap else ""
    scale_inv_cap_lit = _fmt_f32(cfg.scale / cfg.softcap) if cfg.has_softcap else ""

    def _emit_p_elem(idx: int, q_expr: str, k_expr: str, lse_expr: str) -> list[str]:
        conds = [f"{q_expr} >= Q_len", f"{k_expr} >= KV_len"]
        if cfg.causal:
            conds.append(f"{k_expr} >= {q_expr} + {cfg.causal_diag}")
        if cfg.has_window:
            conds.append(f"{q_expr} - {k_expr} >= {cfg.window_size}")
            if not cfg.causal:
                conds.append(f"{k_expr} - {q_expr} >= {cfg.window_size}")
        m_cond = " || ".join(conds)
        if cfg.has_softcap:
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

    d_iters_per_lane = cfg.head_dim // 32
    bwd_swz_fn_decl, bwd_swz_tag = _emit_smem_swizzle_fn(
        "tc_fa_bwd_swz16", _make_smem_layout_morphism(bkv, cfg.head_dim, elem_bytes=2)
    )

    body_lines = [
        _TC_NVRTC_PRELUDE,
        bwd_swz_fn_decl,
        emit_warp_reduce_helper("tc_bwd_warp_sum", "sum", _SM120_FULL_WARP_XOR_MASKS_DESC),
        *_emit_fa_qk_mma_fn("tc_fa_bwd_qk_mma", cfg.kv_n8, cfg.k_tiles, cfg.row16_bytes),
        *_emit_fa_pv_mma_fn(
            "tc_fa_bwd_dq_mma", cfg.d_n8, cfg.kv_k16, cfg.row16_bytes, zero_init=True
        ),
        "__device__ __forceinline__ void tc_fa_bwd_dkv_mma(",
        f"    float (&rAcc)[{cfg.d_n8}][4], uint32_t sMatT_base, const uint32_t (&sB_trans_base)[4]) {{",
        f"    constexpr int DP_CNT = {cfg.d_n8 // 2};",
        f"    constexpr uint32_t ROW16_BYTES = {cfg.row16_bytes}U;",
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
        f"    constexpr int HEAD_DIM = {cfg.head_dim};",
        f"    constexpr int D16 = {cfg.d16};",
        f"    constexpr int KV_D16 = {kv_d16};",
        f"    constexpr int K_TILES = {cfg.k_tiles};",
        f"    constexpr int D_N8 = {cfg.d_n8};",
        f"    constexpr int KV_N8 = {cfg.kv_n8};",
        f"    constexpr int KV_K16 = {cfg.kv_k16};",
        f"    constexpr int ROWS_PER_IT = {cfg.rows_per_it};",
        f"    constexpr int KV_LOAD_ITERS = {cfg.load_iters};",
        f"    constexpr int Q_LOAD_ITERS = {q_load_iters};",
        f"    constexpr uint32_t SMEM_IT_BYTES = {cfg.smem_it_bytes}U;",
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
        "        tc_fa_bwd_dkv_mma(rdV, sP_t_base, sdO_trans_base);",
        "        tc_fa_bwd_dkv_mma(rdK, sdS_t_base, sQ_trans_base);",
        "        __syncthreads();",
        "    }",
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
    feats = [
        "mma.sync.m16n8k16.bf16.fa_bwd_5gemm",
        "ldmatrix.m8n8.x4",
        "ldmatrix.m8n8.x4.trans",
        "fused_D_dot",
        bwd_swz_tag,
        f"head_dim={cfg.head_dim}",
        f"tile={bq}x{bkv}",
        *(f"causal(diag={cfg.causal_diag})" if cfg.causal else "" for _ in (0,) if cfg.causal),
        *(f"window({cfg.window_size})" for _ in (0,) if cfg.has_window),
        *(f"softcap_deriv({cfg.softcap:g})" for _ in (0,) if cfg.has_softcap),
    ]
    return Sm120TcKernelSource(
        kernel_name=kname,
        cuda_source=cuda_source,
        source_sha256=hashlib.sha256(cuda_source.encode("utf-8")).hexdigest(),
        kernel_kind="tc_fa_bwd",
        tile_config=(
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", cfg.head_dim),
            ("causal", cfg.causal),
            ("causal_diag", cfg.causal_diag),
            ("window_size", cfg.window_size),
            ("softcap", cfg.softcap),
            ("scale", cfg.scale),
        ),
        epilogue_ops=(),
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=(128, 1, 1),
        smem_bytes=smem_bytes,
        features=tuple(feats),
    )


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
    """Lower Paged-KV FlashAttention (``IndirectTileDomain(mode='paged_kv')``) to SM120 TC CUDA."""
    cfg = _resolve_fa_config(
        prog,
        bq=bq,
        bkv=bkv,
        head_dim=head_dim,
        causal=causal,
        softcap=softcap,
        window_size=window_size,
        scale=scale,
        causal_diag=causal_diag,
        save_lse=save_lse,
        default_save_lse=False,
    )
    ir_page_size, ir_hq, ir_hkv = 16, 1, 1
    if prog is not None:
        meta = dict(prog.metadata)
        if prog.indirect_domain is not None and prog.indirect_domain.page_size > 0:
            ir_page_size = int(prog.indirect_domain.page_size)
        elif "page_size" in meta:
            ir_page_size = int(meta["page_size"])
        ir_hq = int(meta.get("num_q_heads", 1))
        ir_hkv = int(meta.get("num_kv_heads", ir_hq))

    eff_page_size = int(ir_page_size if page_size is None else page_size)
    if eff_page_size < 1:
        raise ValueError(f"page_size must be >= 1, got page_size={eff_page_size}")
    eff_hq = max(1, int(ir_hq if num_q_heads is None else num_q_heads))
    eff_hkv = max(1, int(ir_hkv if num_kv_heads is None else num_kv_heads))
    if eff_hq % eff_hkv != 0:
        raise ValueError(f"num_q_heads ({eff_hq}) must be divisible by num_kv_heads ({eff_hkv})")
    gqa_ratio = eff_hq // eff_hkv

    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=True
    )
    tag_parts = [
        f"d{cfg.head_dim}",
        f"p{eff_page_size}",
        f"hq{eff_hq}hkv{eff_hkv}",
        f"q{bq}kv{bkv}",
        *_fa_guard_tags(cfg, eff_eps=eff_eps),
    ]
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
        *(
            [("float* __restrict__ LSE", "LSE", "ptr")]
            if cfg.save_lse
            else []
        ),
        ("int32_t batch_seqs", "batch_seqs", "i32"),
        ("int32_t Q_len", "Q_len", "i32"),
        ("int32_t max_pages", "max_pages", "i32"),
        *ep_params,
    ]
    diag_expr = (
        f"{int(causal_diag)}"
        if causal_diag is not None
        else "((KV_len >= Q_len) ? (KV_len - Q_len + 1) : 1)"
    )
    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ;",
        "    const int32_t b_flat = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t b_seq = b_flat / NUM_Q_HEADS;",
        "    const int32_t h_q = b_flat - b_seq * NUM_Q_HEADS;",
        "    const int32_t h_kv = h_q / GQA_RATIO;",
        "    if (b_seq >= batch_seqs || q0 >= Q_len) return;",
        "    const int32_t KV_len = seq_lens[b_seq];",
        "    const int32_t* bt = block_tables + static_cast<int64_t>(b_seq) * max_pages;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b_flat) * Q_len * HEAD_DIM;",
        "    uint16_t* O_b = O + static_cast<int64_t>(b_flat) * Q_len * HEAD_DIM;",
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
        "                cp_async_16B_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, cache_ptr + phys_row * HEAD_DIM + ld_c16 * 8);",
        "            } else {",
        "                cp_async_16B_zfill_u32(smem_base + static_cast<uint32_t>(it) * SMEM_IT_BYTES, cache_ptr, 0);",
        "            }",
        "        }",
        "    };",
        *_emit_fa_q_stage_and_ldmatrix("tc_pfa_swz16", row_step_var="q_row_step"),
        *_emit_fa_ro_zero_init(),
        *_emit_fa_kv_bounds(cfg, diag_expr=diag_expr, compute_inner=False),
    ]
    main_loop_lines = [
        "    if (t_beg < t_end) {",
        *_emit_fa_ld_base_setup("tc_pfa_swz16"),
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
        *_emit_fa_softmax_step(cfg, is_inner=False, use_dyn_diag=True, indent="                "),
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
    ]
    return _emit_fa_fwd_kernel(
        cfg,
        kname=kname,
        kernel_kind="tc_paged_fa",
        swz_fn_name="tc_pfa_swz16",
        qk_fn_name="tc_pfa_qk_mma",
        pv_fn_name="tc_pfa_pv_mma",
        smem_tiles=2,
        params=params,
        ep_fn_lines=ep_fn_lines,
        ep_call_suffix=ep_call_suffix,
        eff_eps=eff_eps,
        extra_constexprs=[
            f"    constexpr int PAGE_SIZE = {eff_page_size};",
            f"    constexpr int NUM_Q_HEADS = {eff_hq};",
            f"    constexpr int NUM_KV_HEADS = {eff_hkv};",
            f"    constexpr int GQA_RATIO = {gqa_ratio};",
        ],
        smem_decls=["    u128_t* sK = smem_raw;", "    u128_t* sV = smem_raw + BKV * D16;"],
        header_setup=header_setup,
        main_loop_lines=main_loop_lines,
        batch_var="b_flat",
        tile_config=(
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", cfg.head_dim),
            ("page_size", eff_page_size),
            ("num_q_heads", eff_hq),
            ("num_kv_heads", eff_hkv),
            ("causal", cfg.causal),
            ("window_size", cfg.window_size),
            ("softcap", cfg.softcap),
            ("scale", cfg.scale),
            ("save_lse", cfg.save_lse),
        ),
        features=[
            "mma.sync.m16n8k16.bf16.paged_qk",
            "mma.sync.m16n8k16.bf16.paged_pv",
            "indirect:paged_kv",
            "ldmatrix.m8n8.x4",
            "ldmatrix.m8n8.x4.trans",
            "cp.async.paged_kv_double_buf",
            "__SWZ_TAG__",
            f"head_dim={cfg.head_dim}",
            f"page_size={eff_page_size}",
            f"gqa={eff_hq}:{eff_hkv}",
            f"tile={bq}x{bkv}",
            *_fa_guard_features(cfg, dynamic_diag=True),
            *(["save_lse"] if cfg.save_lse else []),
            *ep_feats,
        ],
    )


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
    """Lower 2-stage Split-KV SM120 Tensor-Core FlashDecoding (``C1_ONLINE_SOFTMAX``)."""
    eff_skv = int(split_kv)
    if eff_skv < 1:
        raise ValueError(f"split_kv must be >= 1, got split_kv={split_kv}")
    cfg = _resolve_fa_config(
        prog,
        bq=bq,
        bkv=bkv,
        head_dim=head_dim,
        causal=causal,
        softcap=softcap,
        window_size=window_size,
        scale=scale,
        causal_diag=causal_diag,
        save_lse=save_lse,
        default_save_lse=True,
    )
    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=True
    )
    tag_parts = [f"skv{eff_skv}", f"d{cfg.head_dim}", f"q{bq}kv{bkv}", *_fa_guard_tags(cfg, include_lse=False)]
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
    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ;",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch || sp >= SPLIT_KV || q0 >= Q_len) return;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint16_t* K_b = K + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const uint16_t* V_b = V + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    const int64_t part_bh = static_cast<int64_t>(sp) * batch + b;",
        "    float* O_part_b = O_partial + part_bh * Q_len * HEAD_DIM;",
        "    float* LSE_part_b = LSE_partial + part_bh * Q_len;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_skv_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + tc_skv_swz16(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    const int64_t kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        *_emit_fa_kv_cp_async_lambdas("load_kv_inner", "load_kv_bound", "K_b"),
        *_emit_fa_ro_zero_init(),
        *_emit_fa_kv_bounds(cfg, split_kv=eff_skv),
    ]
    main_loop_lines = [
        "    if (t_beg < t_end) {",
        *_emit_fa_q_stage_and_ldmatrix("tc_skv_swz16", indent="        "),
        *_emit_fa_ld_base_setup("tc_skv_swz16"),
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
        *_emit_fa_standard_tile_body(cfg, is_inner=False, qk_fn="tc_skv_qk_mma", pv_fn="tc_skv_pv_mma", sp_var="sp_u"),
        "        }",
        "        for (int32_t tile = inner_beg; tile < inner_end; ++tile) {",
        *_emit_fa_standard_tile_body(cfg, is_inner=True, qk_fn="tc_skv_qk_mma", pv_fn="tc_skv_pv_mma", sp_var="sp_u"),
        "        }",
        "        for (int32_t tile = inner_end; tile < t_end; ++tile) {",
        *_emit_fa_standard_tile_body(cfg, is_inner=False, qk_fn="tc_skv_qk_mma", pv_fn="tc_skv_pv_mma", sp_var="sp_u"),
        "        }",
        "    }",
    ]
    common_feats = [f"split_kv={eff_skv}", f"head_dim={cfg.head_dim}", f"tile={bq}x{bkv}", *_fa_guard_features(cfg)]
    stage1 = _emit_fa_fwd_kernel(
        cfg,
        kname=s1_name,
        kernel_kind="tc_splitkv_fa_s1",
        swz_fn_name="tc_skv_swz16",
        qk_fn_name="tc_skv_qk_mma",
        pv_fn_name="tc_skv_pv_mma",
        smem_tiles=2,
        params=s1_params,
        ep_fn_lines=[],
        ep_call_suffix="",
        eff_eps=(),
        extra_constexprs=[f"    constexpr int SPLIT_KV = {eff_skv};"],
        smem_decls=["    u128_t* sK = smem_raw;", "    u128_t* sV = smem_raw + BKV * D16;"],
        header_setup=header_setup,
        main_loop_lines=main_loop_lines,
        batch_var="b",
        tile_config=(
            ("split_kv", eff_skv),
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", cfg.head_dim),
            ("causal", cfg.causal),
            ("causal_diag", cfg.causal_diag),
            ("window_size", cfg.window_size),
            ("softcap", cfg.softcap),
            ("scale", cfg.scale),
        ),
        features=[
            "mma.sync.m16n8k16.bf16.qk",
            "mma.sync.m16n8k16.bf16.pv",
            "ldmatrix.m8n8.x4",
            "ldmatrix.m8n8.x4.trans",
            "cp.async.kv_double_buf",
            "__SWZ_TAG__",
            "empty_partition_neginf_safe",
            *common_feats,
        ],
        partial_f32=True,
    )

    s2_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ O_partial", "O_partial", "ptr"),
        ("const float* __restrict__ LSE_partial", "LSE_partial", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"),
        *(
            [("float* __restrict__ LSE", "LSE", "ptr")]
            if save_lse
            else []
        ),
        ("int32_t batch", "batch", "i32"),
        ("int32_t Q_len", "Q_len", "i32"),
        *ep_params,
    ]
    s2_sig = ",\n    ".join(p[0] for p in s2_params)
    ep_expr = _ep_wrap("out_val", "d", "out_idx", bool(ep_fn_lines), ep_call_suffix)
    lse_write = (
        [
            "    if (d == 0 && LSE != nullptr) {",
            "        LSE[static_cast<int64_t>(b) * Q_len + q] = final_lse;",
            "    }",
        ]
        if save_lse
        else []
    )
    s2_src_str = (
        "\n".join(
            [
                _TC_NVRTC_PRELUDE,
                *ep_fn_lines,
                f'extern "C" __global__ void __launch_bounds__({cfg.head_dim})',
                f"{s2_name}(",
                f"    {s2_sig}) {{",
                f"    constexpr int SPLIT_KV = {eff_skv};",
                f"    constexpr int HEAD_DIM = {cfg.head_dim};",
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
        )
        + "\n"
    )
    stage2 = Sm120TcKernelSource(
        kernel_name=s2_name,
        cuda_source=s2_src_str,
        source_sha256=hashlib.sha256(s2_src_str.encode("utf-8")).hexdigest(),
        kernel_kind="tc_splitkv_fa_s2",
        tile_config=(
            ("split_kv", eff_skv),
            ("head_dim", cfg.head_dim),
            ("save_lse", bool(save_lse)),
        ),
        epilogue_ops=eff_eps,
        param_names=tuple(p[1] for p in s2_params),
        param_ctypes=tuple(p[2] for p in s2_params),
        default_block=(cfg.head_dim, 1, 1),
        smem_bytes=0,
        features=tuple(
            ["alg_c1_lifted_lse_combine", "empty_partition_neginf_safe"]
            + common_feats
            + (["save_lse"] if save_lse else [])
            + ep_feats
        ),
    )
    return stage1, stage2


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
    """Lower Gemma-4 ``SHARED_PAYLOAD_DUAL_VIEW`` Tensor-Core FlashAttention to SM120 CUDA."""
    r_style = str(rope_style).strip().lower()
    if r_style not in ("neox", "interleaved"):
        raise ValueError(f"rope_style must be 'neox' or 'interleaved', got {rope_style!r}")
    cfg = _resolve_fa_config(
        prog,
        bq=bq,
        bkv=bkv,
        head_dim=head_dim,
        causal=causal,
        softcap=softcap,
        window_size=window_size,
        scale=scale,
        causal_diag=causal_diag,
        save_lse=save_lse,
        default_save_lse=True,
    )
    eff_eps = _collect_prog_epilogues(prog, epilogue_ops)
    ep_fn_lines, ep_params, ep_feats, ep_call_suffix = _emit_epilogue_fn(
        eff_eps, res_is_bf16=True
    )

    half_d = cfg.head_dim // 2
    pairs_per_lane = half_d // 32
    inv_d = 1.0 / float(cfg.head_dim)
    tag_parts = [f"d{cfg.head_dim}", f"q{bq}kv{bkv}", r_style, *_fa_guard_tags(cfg, eff_eps=eff_eps)]
    base_name = prog.name if prog is not None else "dual_view_fa"
    kname = _sanitize_ident(
        kernel_name or f"sm120_tc_dv_fa_{base_name}_{'_'.join(tag_parts)}"
    )

    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"),
        ("const uint16_t* __restrict__ U", "U", "ptr"),
        ("const float* __restrict__ w_k", "w_k", "ptr"),
        ("const float* __restrict__ cos_buf", "cos_buf", "ptr"),
        ("const float* __restrict__ sin_buf", "sin_buf", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"),
        *(
            [("float* __restrict__ LSE", "LSE", "ptr")]
            if cfg.save_lse
            else []
        ),
        ("int32_t batch", "batch", "i32"),
        ("int32_t Q_len", "Q_len", "i32"),
        ("int32_t KV_len", "KV_len", "i32"),
        *ep_params,
    ]
    col_lo_expr = "pair_i" if r_style == "neox" else "(pair_i * 2)"
    col_hi_expr = "(pair_i + HALF_D)" if r_style == "neox" else "(pair_i * 2 + 1)"

    transform_u_to_k = [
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
        "                    dst_lo[col_lo & 7] = f32_to_bf16_rn(fmaf(nl, cv, -nh * sv));",
        "                    dst_hi[col_hi & 7] = f32_to_bf16_rn(fmaf(nh, cv, nl * sv));",
        "                } else {",
        "                    dst_lo[col_lo & 7] = 0U;",
        "                    dst_hi[col_hi & 7] = 0U;",
        "                }",
        "            }",
        "        }",
        "    };",
    ]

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
            *_emit_fa_softmax_step(cfg, is_inner=is_inner),
            "            tc_dv_pv_mma(rO, sp.p, (cur == 0) ? sU0_ld_base : sU1_ld_base);",
            "        }",
            "        __syncthreads();",
        ]

    header_setup = [
        "    const int32_t q0 = static_cast<int32_t>(blockIdx.x) * BQ;",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || q0 >= Q_len) return;",
        *_emit_fa_common_thread_and_ro_init(),
        "    const uint16_t* Q_b = Q + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint16_t* U_b = U + static_cast<int64_t>(b) * KV_len * HEAD_DIM;",
        "    uint16_t* O_b = O + static_cast<int64_t>(b) * Q_len * HEAD_DIM;",
        "    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sU0_base_u32 = cvta_shared_u32(&sU0[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]);",
        "    const uint32_t sU1_base_u32 = cvta_shared_u32(&sU1[ld_r0 * D16 + tc_dv_swz16(ld_r0, ld_c16)]);",
        "    const int64_t kv_row_step = static_cast<int64_t>(ROWS_PER_IT) * HEAD_DIM;",
        "    const int64_t kv_tile_step = static_cast<int64_t>(BKV) * HEAD_DIM;",
        *_emit_fa_kv_cp_async_lambdas("load_u_inner", "load_u_bound", "U_b"),
        *transform_u_to_k,
        *_emit_fa_q_stage_and_ldmatrix("tc_dv_swz16"),
        *_emit_fa_ro_zero_init(),
        *_emit_fa_kv_bounds(cfg),
    ]
    main_loop_lines = [
        "    if (t_beg < t_end) {",
        *_emit_fa_ld_base_setup("tc_dv_swz16", dual_u=True),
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
    ]
    return _emit_fa_fwd_kernel(
        cfg,
        kname=kname,
        kernel_kind="tc_dual_view_fa",
        swz_fn_name="tc_dv_swz16",
        qk_fn_name="tc_dv_qk_mma",
        pv_fn_name="tc_dv_pv_mma",
        smem_tiles=3,
        params=params,
        ep_fn_lines=ep_fn_lines,
        ep_call_suffix=ep_call_suffix,
        eff_eps=eff_eps,
        extra_constexprs=[
            f"    constexpr int HALF_D = {half_d};",
            f"    constexpr int PAIRS_PER_LANE = {pairs_per_lane};",
        ],
        smem_decls=[
            "    u128_t* sK = smem_raw;",
            "    u128_t* sU0 = sK + BKV * D16;",
            "    u128_t* sU1 = sU0 + BKV * D16;",
        ],
        header_setup=header_setup,
        main_loop_lines=main_loop_lines,
        batch_var="b",
        tile_config=(
            ("bq", bq),
            ("bkv", bkv),
            ("head_dim", cfg.head_dim),
            ("causal", cfg.causal),
            ("causal_diag", cfg.causal_diag),
            ("window_size", cfg.window_size),
            ("softcap", cfg.softcap),
            ("scale", cfg.scale),
            ("norm_eps", float(norm_eps)),
            ("rope_style", r_style),
            ("save_lse", cfg.save_lse),
        ),
        features=[
            "shared_payload_dual_view",
            "single_kv_pool_U",
            "on_the_fly_rmsnorm_rope_K",
            f"rope:{r_style}",
            "mma.sync.m16n8k16.bf16.qk",
            "mma.sync.m16n8k16.bf16.pv",
            "ldmatrix.m8n8.x4",
            "ldmatrix.m8n8.x4.trans",
            "cp.async.u_double_buf",
            "__SWZ_TAG__",
            f"head_dim={cfg.head_dim}",
            f"tile={bq}x{bkv}",
            *_fa_guard_features(cfg),
            *(["save_lse"] if cfg.save_lse else []),
            *ep_feats,
        ],
    )


# ---------------------------------------------------------------------------
# 3. NVRTC + CUDA Driver Runtime & SHA-256 TC JIT Cache (Delegated to sm120_nvrtc_runtime)
# ---------------------------------------------------------------------------


@dataclass
class Sm120TcCompiledKernel(Sm120CompiledKernelBase[Sm120TcKernelSource]):
    """Loaded SM120 Tensor-Core JIT kernel handle bound to a CUDA driver module."""


class Sm120TcJitCache(Sm120NvrtcCacheBase[Sm120TcKernelSource, Sm120TcCompiledKernel]):
    """SHA-256 content-hashed in-memory + optional disk JIT cache for SM120 TC kernels."""

    _env_cache_dir_var = "SM120_TC_JIT_CACHE_DIR"
    _program_name = "sm120_tc_jit_kernel.cu"
    _nvcc_prefix = "sm120_tc_jit_"
    _pass_smem_on_load = True
    _compiled_cls = Sm120TcCompiledKernel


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
