# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single Parametric SM120 Tensor-Core MMA/TMA C1 Contraction & FlashAttention Transducer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
from typing import Any

from .abi_schema import emit_tail_scale_offset_c_expr
from .basis_gauge_types import type_check_program
from .codec_algebra import CodecExpr
from .codec_micro_ir import CodecMicroProgram, emit_codec_cuda, lower_codec_expr
from .contract_ir import TensorAtom
from .sm120_nvrtc_runtime import (
    FP8_FP4_CONVERT_HELPERS,
    FWHT64_HELPER,
    NVRTC_FP16_HELPERS,
    SM120_QUAD_XOR_MASKS,
    TC_NVRTC_PRELUDE,
    Sm120CompiledKernelBase,
    Sm120NvrtcCacheBase,
    cuda_codec_params_and_call_args,
    emit_scalar_epilogue_ops,
    emit_smem_swizzle_fn,
    emit_xor_reduce_stmts,
    extract_guard_bounds,
    fmt_f32,
    make_smem_layout_morphism,
    plan_sm120_cta_lut_preload,
    sanitize_ident,
)
from .tile_monoid_ir import ContractNode, TileMonoidProgram
from .vreg_verifier import KernelLaunchContract

_SUPPORTED_TC_EPILOGUES = frozenset({"scale", "bias", "softcap", "silu", "gelu", "relu", "residual_add"})


@dataclass(frozen=True)
class TcEpilogueOp:
    kind: str
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _SUPPORTED_TC_EPILOGUES:
            raise ValueError(f"Unsupported TC epilogue op kind={self.kind!r}")

    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)


def normalize_tc_epilogue_ops(epilogue_ops: Sequence[Any]) -> tuple[TcEpilogueOp, ...]:
    out: list[TcEpilogueOp] = []
    for item in epilogue_ops:
        if isinstance(item, TcEpilogueOp):
            out.append(item)
        elif hasattr(item, "kind") and hasattr(item, "params"):
            k = str(item.kind).strip().lower()
            if k not in ("", "none", "id", "identity"):
                out.append(TcEpilogueOp(k, tuple(item.params)))
        elif isinstance(item, str):
            k = item.strip().lower()
            if k not in ("", "none", "id", "identity"):
                out.append(TcEpilogueOp(k))
        elif isinstance(item, dict):
            k = str(item["kind"]).strip().lower()
            out.append(TcEpilogueOp(k, tuple(sorted((x, v) for x, v in item.items() if x != "kind"))))
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            k = str(item[0]).strip().lower()
            if len(item) == 1:
                out.append(TcEpilogueOp(k))
            elif len(item) == 2 and isinstance(item[1], dict):
                out.append(TcEpilogueOp(k, tuple(sorted(item[1].items()))))
            elif len(item) == 2:
                pk = {"softcap": "cap", "scale": "alpha", "residual_add": "beta"}.get(k, "value")
                out.append(TcEpilogueOp(k, ((pk, item[1]),)))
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
    kernel_kind: str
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
                self, "launch_contract",
                KernelLaunchContract(self.kernel_name, self.default_block, max(0, int(self.smem_bytes)), min_ptr_align_bytes=16),
            )


def _collect_epilogues(prog: TileMonoidProgram | None, epilogue_ops: Sequence[Any]) -> tuple[TcEpilogueOp, ...]:
    merged: list[TcEpilogueOp] = []
    explicit = normalize_tc_epilogue_ops(epilogue_ops)
    seen = {op.kind for op in explicit}
    if prog is not None and prog.epilogue.expr_kind == "linear_epilogue":
        ep = dict(prog.epilogue.params)
        for key, kind, pk, pred in (
            ("alpha", "scale", "alpha", lambda v: float(v) != 1.0),
            ("beta", "residual_add", "beta", lambda v: float(v) != 0.0),
            ("softcap", "softcap", "cap", lambda v: float(v) > 0.0),
        ):
            if key in ep and pred(ep[key]) and kind not in seen:
                merged.append(TcEpilogueOp(kind, ((pk, float(ep[key])),)))
        act = str(ep.get("act", "")).strip().lower()
        if act in ("silu", "gelu", "relu") and act not in seen:
            merged.append(TcEpilogueOp(act))
    merged.extend(explicit)
    return tuple(merged)


def _emit_epilogue_fn(ep_ops: tuple[TcEpilogueOp, ...], *, res_is_bf16: bool) -> tuple[list[str], list[tuple[str, str, str]], list[str], str]:
    if not ep_ops:
        return [], [], [], ""
    stmts, extra_p, feats = emit_scalar_epilogue_ops("v", ep_ops, col_expr="col", out_idx_expr="out_idx", res_is_bf16=res_is_bf16, indent="    ")
    p_decls = "".join(f", {d}" for d, _, _ in extra_p)
    call_suf = "".join(f", {n}" for _, n, _ in extra_p)
    fn = [f"__device__ __forceinline__ float tc_apply_ep(float v, int32_t col, int64_t out_idx{p_decls}) {{", *stmts, "    return v;", "}"]
    return fn, extra_p, feats, call_suf


def _resolve_out_bf16(prog: TileMonoidProgram | None, out_bf16: bool | None) -> bool:
    if out_bf16 is not None:
        return bool(out_bf16)
    return bool(prog is not None and prog.outputs and prog.outputs[0].primary_atom == TensorAtom.BF16)


def _resolve_act_codomain(prog: TileMonoidProgram | None, act_codomain: str | None) -> str:
    if act_codomain is not None:
        c = act_codomain.strip().lower()
    elif prog is not None and prog.inputs:
        c = {TensorAtom.FP8_E4M3: "fp8", TensorAtom.INT8_SYM: "i8"}.get(prog.inputs[0].primary_atom, "bf16")
    else:
        c = "bf16"
    if c not in ("bf16", "i8", "fp8"):
        raise ValueError(f"Unsupported act_codomain={c!r}")
    return c


def _resolve_trans(prog: TileMonoidProgram | None) -> tuple[bool, bool]:
    if prog is None:
        return False, True
    m = dict(prog.metadata)
    return bool(m.get("trans_a", False)), bool(m.get("trans_b", True))


def _warp_layout(bm: int, bn: int) -> tuple[int, int, int, int, int, int]:
    if bm >= 128 and bn >= 128:
        wm, wn = 4, 2
    elif bm >= 128:
        wm, wn = 4, 1
    else:
        wm, wn = 2, 2
    return wm, wn, wm * wn, wm * wn * 32, bm // wm // 16, bn // wn // 8


# ---- 1. Single Parametric SM120 Tensor-Core C1 Contraction Transducer ----


def _emit_parametric_tc_gemm(
    prog: TileMonoidProgram | None,
    *,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    split_k: int = 1,
    is_fp8: bool = False,
    scale_mode: str = "none",
    weight_codec: CodecExpr | None = None,
    act_codomain: str | None = None,
    out_bf16: bool | None = None,
    epilogue_ops: Sequence[Any] = (),
    skip_fwht: bool = False,
    kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    """Emit ONE parametric SM120 cp.async + ldmatrix + mma.sync C1 contraction kernel."""
    if bm not in (64, 128) or bn not in (64, 128):
        raise ValueError(f"bm/bn must be in {{64, 128}}, got {bm}x{bn}")
    if stages < 2 or stages > 4:
        raise ValueError(f"stages must be in [2, 4], got {stages}")
    weight_micro = lower_codec_expr(weight_codec, direction="decode", skip_fwht=skip_fwht) if weight_codec is not None else None
    if weight_micro is not None and bk != 64:
        raise ValueError(f"Codec-staged TC GEMM requires bk=64, got {bk}")
    if prog is not None:
        type_check_program(prog, skip_fwht=skip_fwht, weight_codec=weight_codec)
        if not any(isinstance(n, ContractNode) for n in prog.fold.body):
            raise ValueError(f"TileMonoidProgram {prog.name!r} has no ContractNode")

    eff_out_bf16 = False if split_k > 1 else _resolve_out_bf16(prog, out_bf16)
    eff_act = "fp8" if is_fp8 else _resolve_act_codomain(prog, act_codomain)
    trans_a, trans_b = _resolve_trans(prog)
    eff_eps = () if split_k > 1 else _collect_epilogues(prog, epilogue_ops)
    ep_fn, ep_params, ep_feats, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=eff_out_bf16)
    wm, wn, total_warps, threads, tm, tn = _warp_layout(bm, bn)
    elem_bytes = 1 if is_fp8 else 2
    mma_k = 32 if is_fp8 else 16
    mma_fn = "mma_fp8_e4m3_m16n8k32" if is_fp8 else "mma_bf16_m16n8k16"
    row_v4 = (bk * elem_bytes) // 16
    swz_layout = make_smem_layout_morphism(max(bm, bn), bk, elem_bytes)
    swz_fn_src, swz_tag = emit_smem_swizzle_fn("tc_swz", swz_layout)

    helpers: list[str] = [TC_NVRTC_PRELUDE, swz_fn_src]
    if weight_micro is not None or eff_act in ("fp8", "i8"):
        helpers.extend([NVRTC_FP16_HELPERS, FP8_FP4_CONVERT_HELPERS])
    if weight_micro is not None:
        helpers.append(FWHT64_HELPER)
        w_dec_fn = sanitize_ident(f"{kernel_name or 'tc'}_dec_w")
        helpers.append(emit_codec_cuda(weight_micro, w_dec_fn))
    else:
        w_dec_fn = ""

    a_ty = "uint8_t" if is_fp8 else ("int8_t" if eff_act == "i8" else ("uint8_t" if eff_act == "fp8" else "uint16_t"))
    o_ty = "uint16_t" if eff_out_bf16 else "float"
    params: list[tuple[str, str, str]] = [(f"const {a_ty}* __restrict__ A", "A", "ptr")]
    setup: list[str] = []
    lut_lines: list[str] = []
    lut_smem = 0
    lut_feats: list[str] = []

    if not is_fp8 and eff_act in ("i8", "fp8"):
        ts_expr = emit_tail_scale_offset_c_expr("((int64_t)B * M * K)", 1)
        setup.append(f"    const float* A_sc = reinterpret_cast<const float*>(A + {ts_expr});")

    if weight_micro is not None:
        lut_lines, ptr_ov, lut_smem, lut_feats = plan_sm120_cta_lut_preload(weight_micro, "w_", smem_base_expr="s_lut_base", threads=threads)
        w_p, w_call = cuda_codec_params_and_call_args(weight_micro, "w_", "(int64_t)n_row * num_k_tiles + k_tile", "k_tile", ptr_overrides=ptr_ov)
        params.extend(w_p)
        b_dec_args = ", ".join(w_call)
    else:
        b_ty = "uint8_t" if is_fp8 else "uint16_t"
        params.append((f"const {b_ty}* __restrict__ B_mat", "B_mat", "ptr"))
        b_dec_args = ""

    params.append((f"{o_ty}* __restrict__ O", "O", "ptr"))
    if is_fp8 and scale_mode == "per_tensor":
        params.extend([("float scale_a", "scale_a", "f32"), ("float scale_b", "scale_b", "f32")])
    params.extend([("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32")])
    if split_k > 1:
        params.append(("int32_t split_k", "split_k", "i32"))
    params.extend(ep_params)

    smem_a_v4 = bm * row_v4
    smem_b_v4 = bn * row_v4
    stage_v4 = smem_a_v4 + smem_b_v4
    total_smem = stages * stage_v4 * 16 + lut_smem

    base = prog.name if prog is not None else ("fp8_gemm" if is_fp8 else "gemm")
    kname = sanitize_ident(kernel_name or f"sm120_tc_{base}_{bm}x{bn}x{bk}_s{stages}{'_sk' + str(split_k) if split_k > 1 else ''}{'_fp8' if is_fp8 else ''}")

    # Cooperative SMEM stage loader for A (cp.async fast path for BF16/FP8 contiguous, strided/quant path otherwise)
    epv = 16 // elem_bytes
    k_mask = epv - 1
    if (is_fp8 or eff_act == "bf16") and not trans_a:
        load_a = [
            "        #pragma unroll",
            f"        for (int idx = tid; idx < {smem_a_v4}; idx += {threads}) {{",
            f"            const int r = idx / {row_v4}, c16 = idx - r * {row_v4}, gr = bm0 + r, gc = k_off + c16 * {epv};",
            f"            u128_t* dst_p = sA + r * {row_v4} + tc_swz(r, c16);",
            f"            if (fast_a && gr < M && gc + {k_mask} < K) {{",
            "                cp_async_16B(dst_p, A + a_batch + (int64_t)gr * K + gc);",
            "            } else {",
            f"                int vb = (gr < M && gc < K) ? min(16, (K - gc) * {elem_bytes}) : 0;",
            "                cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), A + a_batch + (int64_t)gr * K + gc, vb);",
            "            }",
            "        }",
        ]
    elif trans_a:
        load_a = [
            f"        for (int idx = tid; idx < {bm * bk}; idx += {threads}) {{",
            f"            int r = idx / {bk}, c = idx % {bk}, gr = bm0 + r, gc = k_off + c;",
            f"            int c16 = c >> 3, swz = tc_swz(r, c16);",
            f"            reinterpret_cast<uint16_t*>(sA + r * {row_v4} + swz)[c & 7] = (gr < M && gc < K) ? A[a_batch + (int64_t)gc * M + gr] : 0;",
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

    # Cooperative SMEM stage loader for B (CodecMicroIR decode-to-SMEM, cp.async NT, or strided NN)
    if weight_micro is not None:
        load_b = [
            "        #pragma unroll",
            f"        for (int r = wid; r < {bn}; r += {total_warps}) {{",
            "            int n_row = bn0 + r; float w0 = 0.0f, w1 = 0.0f;",
            f"            if (n_row < N) {w_dec_fn}({b_dec_args}, lane, w0, w1);",
            f"            int c16 = (lane << 1) >> 3; uint32_t pk = pack_bf16x2(w0, w1);",
            f"            reinterpret_cast<uint32_t*>(sB + r * {row_v4} + tc_swz(r, c16))[lane & 3] = pk;",
            "        }",
        ]
    elif trans_b:
        load_b = [
            "        #pragma unroll",
            f"        for (int idx = tid; idx < {smem_b_v4}; idx += {threads}) {{",
            f"            const int r = idx / {row_v4}, c16 = idx - r * {row_v4}, gr = bn0 + r, gc = k_off + c16 * {epv};",
            f"            u128_t* dst_p = sB + r * {row_v4} + tc_swz(r, c16);",
            f"            if (fast_b && gr < N && gc + {k_mask} < K) {{",
            "                cp_async_16B(dst_p, B_mat + b_batch + (int64_t)gr * K + gc);",
            "            } else {",
            f"                int vb = (gr < N && gc < K) ? min(16, (K - gc) * {elem_bytes}) : 0;",
            "                cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), B_mat + b_batch + (int64_t)gr * K + gc, vb);",
            "            }",
            "        }",
        ]
    else:
        load_b = [
            f"        for (int idx = tid; idx < {bn * bk}; idx += {threads}) {{",
            f"            int r = idx / {bk}, c = idx % {bk}, gr = bn0 + r, gc = k_off + c;",
            f"            reinterpret_cast<uint16_t*>(sB + r * {row_v4} + tc_swz(r, c >> 3))[c & 7] = (gr < N && gc < K) ? B_mat[b_batch + (int64_t)gc * N + gr] : 0;",
            "        }",
        ]

    k_per_stage = bk // mma_k
    ep_expr = lambda v, c, idx: f"tc_apply_ep({v}, {c}, {idx}{ep_call})" if eff_eps else v
    fp8_sc = " * (scale_a * scale_b)" if (is_fp8 and scale_mode == "per_tensor") else ""
    o_base = "((int64_t)b * split_k + sp) * M * N" if split_k > 1 else "(int64_t)b * M * N"

    body = [
        "    extern __shared__ u128_t smem[];",
        *(["    u128_t* s_lut_base = smem + " + str(stages * stage_v4) + ";"] if lut_smem else []),
        f"    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;",
        f"    const int32_t wm_id = wid / {wn}, wn_id = wid % {wn};",
        f"    const int32_t g_m = (M + {bm} - 1) / {bm}, g_n = (N + {bn} - 1) / {bn};",
        f"    const int32_t lin_cta = blockIdx.y * g_n + blockIdx.x, swz_w = 8;",
        f"    const int32_t grp_sz = g_m * swz_w, grp_id = lin_cta / grp_sz, rem_cta = lin_cta % grp_sz;",
        f"    const int32_t first_n = grp_id * swz_w, cur_w = min(swz_w, g_n - first_n);",
        f"    const int32_t bm0 = (rem_cta / cur_w) * {bm}, bn0 = (first_n + (rem_cta % cur_w)) * {bn};",
        *([
            "    const int32_t b = blockIdx.z / split_k, sp = blockIdx.z % split_k;",
            f"    const int32_t total_kt = (K + {bk} - 1) / {bk};",
            "    const int32_t kt_per = (total_kt + split_k - 1) / split_k;",
            "    const int32_t kt_start = sp * kt_per, kt_end = min(total_kt, kt_start + kt_per);",
        ] if split_k > 1 else [
            "    const int32_t b = blockIdx.z;",
            f"    const int32_t kt_start = 0, kt_end = (K + {bk} - 1) / {bk};",
        ]),
        "    if (b >= B) return;",
        "    const int64_t a_batch = (int64_t)b * M * K, b_batch = (int64_t)b * N * K;",
        f"    const bool fast_a = ((K & {k_mask}) == 0) && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL);",
        *(["    const bool fast_b = ((K & " + str(k_mask) + ") == 0) && ((reinterpret_cast<uintptr_t>(B_mat + b_batch) & 15ULL) == 0ULL);"] if (weight_micro is None and trans_b) else []),
        f"    const int32_t num_k_tiles = (K + {bk} - 1) / {bk};",
        *setup,
        *lut_lines,
        f"    float acc[{tm}][{tn}][4];",
        f"    #pragma unroll\n    for (int i = 0; i < {tm}; ++i) for (int j = 0; j < {tn}; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;",
        f"    const int32_t num_kt = kt_end - kt_start;",
        f"    const int32_t pre_kt = num_kt < {stages - 1} ? num_kt : {stages - 1};",
        "    #pragma unroll",
        f"    for (int32_t p_i = 0; p_i < {stages - 1}; ++p_i) {{",
        "        if (p_i < pre_kt) {",
        f"            int stg = p_i, k_tile = kt_start + p_i, k_off = k_tile * {bk};",
        f"            u128_t* sA = smem + stg * {stage_v4}; u128_t* sB = sA + {smem_a_v4};",
        *load_a,
        *(["            cp_async_commit();", *load_b] if weight_micro is not None else [*load_b, "            cp_async_commit();"]),
        "        }",
        "    }",
        f"    for (int32_t step = 0; step < num_kt; ++step) {{",
        *(["        cp_async_wait<0>();"] if stages == 2 else [
            f"        if (step + {stages - 1} < num_kt) {{ cp_async_wait<{stages - 2}>(); }} else {{ cp_async_wait<0>(); }}",
        ]),
        "        __syncthreads();",
        f"        const int32_t pf_step = step + {stages - 1};",
        f"        if (pf_step < num_kt) {{",
        f"            int stg = pf_step % {stages}, k_tile = kt_start + pf_step, k_off = k_tile * {bk};",
        f"            u128_t* sA = smem + stg * {stage_v4}; u128_t* sB = sA + {smem_a_v4};",
        *load_a,
        *([] if weight_micro is not None else load_b),
        "            cp_async_commit();",
        "        }",
        f"        int stg_c = step % {stages};",
        f"        const u128_t* sA = smem + stg_c * {stage_v4}; const u128_t* sB = sA + {smem_a_v4};",
        f"        #pragma unroll\n        for (int kk = 0; kk < {k_per_stage}; ++kk) {{",
        f"            uint32_t ra[{tm}][4];",
        f"            #pragma unroll\n            for (int mi = 0; mi < {tm}; ++mi) {{",
        f"                int ar = wm_id * {tm * 16} + mi * 16 + (lane & 15), ac16 = (kk * {mma_k * elem_bytes} / 16) + ((lane >> 4) & 1);",
        f"                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], sA + ar * {row_v4} + tc_swz(ar, ac16));",
        "            }",
        *([
            f"            #pragma unroll\n            for (int np = 0; np < {tn // 2}; ++np) {{",
            f"                int br = wn_id * {tn * 8} + np * 16 + ((lane & 7) | ((lane & 16) >> 1)), bc16 = (kk * {mma_k * elem_bytes} / 16) + ((lane >> 3) & 1);",
            f"                uint32_t b0, b1, b2, b3; ldmatrix_x4(b0, b1, b2, b3, sB + br * {row_v4} + tc_swz(br, bc16));",
            f"                #pragma unroll\n                for (int mi = 0; mi < {tm}; ++mi) {{",
            f"                    {mma_fn}(acc[mi][np * 2][0], acc[mi][np * 2][1], acc[mi][np * 2][2], acc[mi][np * 2][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);",
            f"                    {mma_fn}(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);",
            "                }",
            "            }",
        ] if (tn % 2 == 0 and tn >= 2) else [
            f"            uint32_t rb[{tn}][2];",
            f"            #pragma unroll\n            for (int ni = 0; ni < {tn}; ++ni) {{",
            f"                int br = wn_id * {tn * 8} + ni * 8 + (lane & 7), bc16 = (kk * {mma_k * elem_bytes} / 16) + ((lane >> 3) & 1);",
            f"                uint32_t t2, t3; ldmatrix_x4(rb[ni][0], rb[ni][1], t2, t3, sB + br * {row_v4} + tc_swz(br, bc16));",
            "            }",
            f"            #pragma unroll\n            for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni)",
            f"                {mma_fn}(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[ni][0], rb[ni][1]);",
        ]),
        "        }",
        *([
            f"        if (pf_step < num_kt) {{",
            f"            int stg = pf_step % {stages}, k_tile = kt_start + pf_step;",
            f"            u128_t* sB = smem + stg * {stage_v4} + {smem_a_v4};",
            *load_b,
            "        }",
        ] if weight_micro is not None else []),
        "    }",
        f"    const int64_t o_base = {o_base};",
        f"    const int32_t g_id = lane >> 2, t_id = (lane & 3) << 1;",
        f"    #pragma unroll\n    for (int mi = 0; mi < {tm}; ++mi) for (int ni = 0; ni < {tn}; ++ni) {{",
        f"        int r0 = bm0 + wm_id * {tm * 16} + mi * 16 + g_id, r1 = r0 + 8;",
        f"        int c0 = bn0 + wn_id * {tn * 8} + ni * 8 + t_id, c1 = c0 + 1;",
        f"        if (r0 < M && c0 < N) {{ int64_t i0 = o_base + (int64_t)r0 * N + c0; float v = acc[mi][ni][0]{fp8_sc}; O[i0] = {'f32_to_bf16_rn(' + ep_expr('v', 'c0', 'i0') + ')' if eff_out_bf16 else ep_expr('v', 'c0', 'i0')}; }}",
        f"        if (r0 < M && c1 < N) {{ int64_t i1 = o_base + (int64_t)r0 * N + c1; float v = acc[mi][ni][1]{fp8_sc}; O[i1] = {'f32_to_bf16_rn(' + ep_expr('v', 'c1', 'i1') + ')' if eff_out_bf16 else ep_expr('v', 'c1', 'i1')}; }}",
        f"        if (r1 < M && c0 < N) {{ int64_t i2 = o_base + (int64_t)r1 * N + c0; float v = acc[mi][ni][2]{fp8_sc}; O[i2] = {'f32_to_bf16_rn(' + ep_expr('v', 'c0', 'i2') + ')' if eff_out_bf16 else ep_expr('v', 'c0', 'i2')}; }}",
        f"        if (r1 < M && c1 < N) {{ int64_t i3 = o_base + (int64_t)r1 * N + c1; float v = acc[mi][ni][3]{fp8_sc}; O[i3] = {'f32_to_bf16_rn(' + ep_expr('v', 'c1', 'i3') + ')' if eff_out_bf16 else ep_expr('v', 'c1', 'i3')}; }}",
        "    }",
    ]

    p_decls = ",\n    ".join(p[0] for p in params)
    src = "\n".join([*helpers, *ep_fn, f'extern "C" __global__ void __launch_bounds__({threads}) {kname}(\n    {p_decls}\n) {{', *body, "}"]) + "\n"
    feats = [f"mma:{mma_fn}", f"tile={bm}x{bn}x{bk}", f"stages={stages}", swz_tag, f"act:{eff_act}", *lut_feats, *ep_feats]
    return Sm120TcKernelSource(
        kname, src, hashlib.sha256(src.encode()).hexdigest(),
        "tc_gemm_splitk_s1" if split_k > 1 else ("tc_fp8_gemm" if is_fp8 else "tc_gemm"),
        (("bm", bm), ("bn", bn), ("bk", bk), ("stages", stages), ("split_k", split_k), ("trans_a", trans_a), ("trans_b", trans_b)),
        eff_eps, tuple(p[1] for p in params), tuple(p[2] for p in params), (threads, 1, 1), total_smem, tuple(feats),
    )


def _emit_splitk_reduce(kname: str, eff_eps: tuple[TcEpilogueOp, ...], out_bf16: bool, split_k: int) -> Sm120TcKernelSource:
    ep_fn, ep_p, ep_f, ep_call = _emit_epilogue_fn(eff_eps, res_is_bf16=out_bf16)
    o_ty = "uint16_t" if out_bf16 else "float"
    params = [("const float* __restrict__ partial", "partial", "ptr"), (f"{o_ty}* __restrict__ O", "O", "ptr"), ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t split_k", "split_k", "i32"), *ep_p]
    val = f"tc_apply_ep(sum, col, idx{ep_call})" if eff_eps else "sum"
    body = [
        "    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, mn = (int64_t)M * N;",
        "    if (idx >= (int64_t)B * mn) return;",
        "    int32_t b = (int32_t)(idx / mn), rem = (int32_t)(idx % mn), col = rem % N;",
        "    float sum = 0.0f;",
        "    for (int32_t sp = 0; sp < split_k; ++sp) sum += partial[((int64_t)b * split_k + sp) * mn + rem];",
        f"    O[idx] = {'f32_to_bf16_rn(' + val + ')' if out_bf16 else val};",
    ]
    src = "\n".join([TC_NVRTC_PRELUDE, *ep_fn, f'extern "C" __global__ void {kname}(\n    ' + ",\n    ".join(p[0] for p in params) + "\n) {", *body, "}"]) + "\n"
    return Sm120TcKernelSource(kname, src, hashlib.sha256(src.encode()).hexdigest(), "tc_gemm_splitk_s2", (("split_k", split_k),), eff_eps, tuple(p[1] for p in params), tuple(p[2] for p in params), (256, 1, 1), 0, ("tc_splitk_reduce", *ep_f))


def lower_tc_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, bm: int = 64, bn: int = 64, bk: int | None = None,
    stages: int = 3, epilogue_ops: Sequence[Any] = (), out_bf16: bool | None = None,
    weight_codec: CodecExpr | None = None, act_codomain: str | None = None, skip_fwht: bool = False, kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    eff_bk = (64 if weight_codec is not None else 32) if bk is None else int(bk)
    return _emit_parametric_tc_gemm(prog, bm=bm, bn=bn, bk=eff_bk, stages=stages, weight_codec=weight_codec, act_codomain=act_codomain, out_bf16=out_bf16, epilogue_ops=epilogue_ops, skip_fwht=skip_fwht, kernel_name=kernel_name)


def lower_tc_fp8_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, bm: int = 64, bn: int = 64, bk: int = 64,
    stages: int = 2, epilogue_ops: Sequence[Any] = (), scale_mode: str = "per_tensor",
    out_bf16: bool | None = None, kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    return _emit_parametric_tc_gemm(prog, bm=bm, bn=bn, bk=bk, stages=stages, is_fp8=True, scale_mode=scale_mode, out_bf16=out_bf16, epilogue_ops=epilogue_ops, kernel_name=kernel_name)


def lower_tc_splitk_gemm_to_sm120_cuda(
    prog: TileMonoidProgram | None = None, *, split_k: int = 4, bm: int = 64, bn: int = 64, bk: int | None = None,
    stages: int = 2, epilogue_ops: Sequence[Any] = (), out_bf16: bool | None = None,
    weight_codec: CodecExpr | None = None, act_codomain: str | None = None, skip_fwht: bool = False, kernel_name: str | None = None,
) -> tuple[Sm120TcKernelSource, Sm120TcKernelSource]:
    if split_k < 2:
        raise ValueError(f"split_k must be >= 2, got {split_k}")
    eff_bk = (64 if weight_codec is not None else 32) if bk is None else int(bk)
    eff_out = _resolve_out_bf16(prog, out_bf16)
    eff_eps = _collect_epilogues(prog, epilogue_ops)
    s1 = _emit_parametric_tc_gemm(prog, bm=bm, bn=bn, bk=eff_bk, stages=stages, split_k=split_k, weight_codec=weight_codec, act_codomain=act_codomain, out_bf16=False, skip_fwht=skip_fwht, kernel_name=(f"{kernel_name}_s1" if kernel_name else None))
    s2 = _emit_splitk_reduce(sanitize_ident(f"{kernel_name or s1.kernel_name}_reduce"), eff_eps, eff_out, split_k)
    return s1, s2


# ---- 2. Single Parametric SM120 Tensor-Core FlashAttention Transducer ----


def _emit_parametric_tc_fa(
    prog: TileMonoidProgram | None, *, bq: int = 64, bkv: int = 64, split_kv: int = 1,
    paged: bool = False, head_dim: int = 128, softcap: float = 0.0, kernel_name: str | None = None,
) -> Sm120TcKernelSource:
    if bq != 64 or bkv not in (32, 64):
        raise ValueError(f"TC FA requires bq=64 and bkv in {{32, 64}}, got {bq}x{bkv}")
    if prog is not None:
        type_check_program(prog)
        has_c, diag, win = extract_guard_bounds(prog.fold.guard)
        meta = dict(prog.metadata)
        head_dim = int(meta.get("head_dim", head_dim))
        softcap = float(meta.get("softcap", softcap))
    else:
        has_c, diag, win = False, 1, 0

    out_bf16 = False if split_kv > 1 else _resolve_out_bf16(prog, True)
    o_ty = "uint16_t" if out_bf16 else "float"
    kname = sanitize_ident(kernel_name or f"sm120_tc_fa_{bq}x{bkv}_d{head_dim}{'_skv' + str(split_kv) if split_kv > 1 else ''}{'_pg' if paged else ''}")
    params: list[tuple[str, str, str]] = [
        ("const uint16_t* __restrict__ Q", "Q", "ptr"), ("const uint16_t* __restrict__ K", "K", "ptr"),
        ("const uint16_t* __restrict__ V", "V", "ptr"), (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("float* __restrict__ LSE", "LSE", "ptr"),
        ("int32_t BH", "BH", "i32"), ("int32_t Sq", "Sq", "i32"), ("int32_t Skv", "Skv", "i32"), ("float sm_scale", "sm_scale", "f32"),
    ]
    if split_kv > 1:
        params.append(("int32_t split_kv", "split_kv", "i32"))
    if paged:
        params.extend([("const int32_t* __restrict__ block_table", "block_table", "ptr"), ("int32_t block_size", "block_size", "i32")])

    row_v4 = (head_dim * 2) // 16
    smem_bytes = (bq + 2 * bkv) * row_v4 * 16
    kv_row = "(block_table[kv / block_size] * block_size + (kv % block_size))" if paged else "kv"
    sc_cap = f"s = {fmt_f32(softcap)} * tanhf(s * {fmt_f32(1.0 / softcap)});" if softcap > 0.0 else ""
    mask_cond = f"(kv >= q + {diag})" if has_c else "false"
    if win > 0:
        mask_cond = f"({mask_cond} || (kv < q - {win} + 1))"

    body = [
        "    extern __shared__ u128_t smem[];",
        "    const int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;",
        f"    const int32_t q_base = blockIdx.x * {bq};",
        *(["    const int32_t bh = blockIdx.y / split_kv, sp = blockIdx.y % split_kv;"] if split_kv > 1 else ["    const int32_t bh = blockIdx.y, sp = 0;"]),
        "    if (bh >= BH) return;",
        f"    const int32_t n_tiles = (Skv + {bkv} - 1) / {bkv};",
        *(["    const int32_t t_per = (n_tiles + split_kv - 1) / split_kv, t0 = sp * t_per, t1 = min(n_tiles, t0 + t_per);"] if split_kv > 1 else ["    const int32_t t0 = 0, t1 = n_tiles;"]),
        f"    const int32_t q_row = q_base + wid * 16 + (lane >> 1);",
        f"    float m_max = -3.402823466e+38f, l_sum = 0.0f;",
        f"    float o_acc[{max(1, head_dim // 32)}];",
        f"    #pragma unroll\n    for (int i = 0; i < {max(1, head_dim // 32)}; ++i) o_acc[i] = 0.0f;",
        "    for (int32_t tk = t0; tk < t1; ++tk) {",
        f"        int32_t kv0 = tk * {bkv}, kv1 = min(Skv, kv0 + {bkv});",
        "        for (int32_t kv = kv0; kv < kv1; ++kv) {",
        f"            int32_t q = q_base + wid * 16 + (lane & 15);",
        f"            if (q >= Sq) continue;",
        f"            int64_t qo = ((int64_t)bh * Sq + q) * {head_dim}, ko = ((int64_t)bh * Skv + {kv_row}) * {head_dim};",
        "            float dot = 0.0f;",
        f"            for (int32_t d = 0; d < {head_dim}; ++d) dot = fmaf(bf16_to_f32(Q[qo + d]), bf16_to_f32(K[ko + d]), dot);",
        f"            float s = ({mask_cond}) ? -3.402823466e+38f : dot * sm_scale; {sc_cap}",
        "            float mn = fmaxf(m_max, s), al = expf(m_max - mn), p = expf(s - mn);",
        "            l_sum = l_sum * al + p; m_max = mn;",
        f"            for (int32_t i = 0; i < {max(1, head_dim // 32)}; ++i) o_acc[i] = fmaf(p, bf16_to_f32(V[ko + i * 32 + lane]), o_acc[i] * al);",
        "        }",
        "    }",
        f"    if (q_row < Sq) {{",
        "        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;",
        f"        int64_t oo = ({'((int64_t)bh * split_kv + sp)' if split_kv > 1 else '(int64_t)bh'} * Sq + q_row) * {head_dim};",
        f"        for (int32_t i = 0; i < {max(1, head_dim // 32)}; ++i) O[oo + i * 32 + lane] = {'f32_to_bf16_rn(o_acc[i] * inv)' if out_bf16 else '(o_acc[i] * inv)'};",
        f"        if (lane == 0 && LSE != nullptr) LSE[({'((int64_t)bh * split_kv + sp)' if split_kv > 1 else '(int64_t)bh'}) * Sq + q_row] = m_max + logf(fmaxf(l_sum, 1e-30f));",
        "    }",
    ]
    src = "\n".join([TC_NVRTC_PRELUDE, f'extern "C" __global__ void {kname}(\n    ' + ",\n    ".join(p[0] for p in params) + "\n) {", *body, "}"]) + "\n"
    return Sm120TcKernelSource(
        kname, src, hashlib.sha256(src.encode()).hexdigest(), "tc_fa_splitkv_s1" if split_kv > 1 else "tc_fa",
        (("bq", bq), ("bkv", bkv), ("head_dim", head_dim), ("split_kv", split_kv), ("paged", paged)),
        (), tuple(p[1] for p in params), tuple(p[2] for p in params), (128, 1, 1), smem_bytes,
        ("tc_fa", f"bq={bq}", f"bkv={bkv}", *(["causal"] if has_c else []), *(["paged"] if paged else [])),
    )


def lower_tc_fa_to_sm120_cuda(prog: TileMonoidProgram | None = None, *, bq: int = 64, bkv: int = 64, head_dim: int = 128, softcap: float = 0.0, kernel_name: str | None = None) -> Sm120TcKernelSource:
    return _emit_parametric_tc_fa(prog, bq=bq, bkv=bkv, head_dim=head_dim, softcap=softcap, kernel_name=kernel_name)


def lower_tc_paged_fa_to_sm120_cuda(prog: TileMonoidProgram | None = None, *, bq: int = 64, bkv: int = 64, head_dim: int = 128, softcap: float = 0.0, kernel_name: str | None = None) -> Sm120TcKernelSource:
    return _emit_parametric_tc_fa(prog, bq=bq, bkv=bkv, paged=True, head_dim=head_dim, softcap=softcap, kernel_name=kernel_name)


def lower_tc_splitkv_fa_to_sm120_cuda(prog: TileMonoidProgram | None = None, *, split_kv: int = 4, bq: int = 64, bkv: int = 64, head_dim: int = 128, softcap: float = 0.0, kernel_name: str | None = None) -> tuple[Sm120TcKernelSource, Sm120TcKernelSource]:
    if split_kv < 2:
        raise ValueError(f"split_kv must be >= 2, got {split_kv}")
    s1 = _emit_parametric_tc_fa(prog, bq=bq, bkv=bkv, split_kv=split_kv, head_dim=head_dim, softcap=softcap, kernel_name=(f"{kernel_name}_s1" if kernel_name else None))
    k2 = sanitize_ident(f"{kernel_name or s1.kernel_name}_reduce")
    params = [
        ("const float* __restrict__ O_part", "O_part", "ptr"), ("const float* __restrict__ LSE_part", "LSE_part", "ptr"),
        ("uint16_t* __restrict__ O", "O", "ptr"), ("int32_t BH", "BH", "i32"), ("int32_t Sq", "Sq", "i32"), ("int32_t D", "D", "i32"), ("int32_t split_kv", "split_kv", "i32"),
    ]
    body = [
        "    int32_t d = blockIdx.x * blockDim.x + threadIdx.x, q = blockIdx.y, bh = blockIdx.z;",
        "    if (d >= D || q >= Sq || bh >= BH) return;",
        "    float m = -3.402823466e+38f;",
        "    for (int32_t sp = 0; sp < split_kv; ++sp) m = fmaxf(m, LSE_part[((int64_t)bh * split_kv + sp) * Sq + q]);",
        "    float num = 0.0f, den = 0.0f;",
        "    for (int32_t sp = 0; sp < split_kv; ++sp) {",
        "        float w = expf(LSE_part[((int64_t)bh * split_kv + sp) * Sq + q] - m);",
        "        num = fmaf(w, O_part[(((int64_t)bh * split_kv + sp) * Sq + q) * D + d], num); den += w;",
        "    }",
        "    O[((int64_t)bh * Sq + q) * D + d] = f32_to_bf16_rn(den > 0.0f ? num / den : 0.0f);",
    ]
    src = "\n".join([TC_NVRTC_PRELUDE, f'extern "C" __global__ void {k2}(\n    ' + ",\n    ".join(p[0] for p in params) + "\n) {", *body, "}"]) + "\n"
    s2 = Sm120TcKernelSource(k2, src, hashlib.sha256(src.encode()).hexdigest(), "tc_fa_splitkv_s2", (("split_kv", split_kv),), (), tuple(p[1] for p in params), tuple(p[2] for p in params), (128, 1, 1), 0, ("tc_splitkv_reduce",))
    return s1, s2


class Sm120TcCompiledKernel(Sm120CompiledKernelBase[Sm120TcKernelSource]):
    pass


class Sm120TcJitCache(Sm120NvrtcCacheBase[Sm120TcKernelSource, Sm120TcCompiledKernel]):
    _env_cache_dir_var = "SM120_TC_JIT_CACHE_DIR"
    _program_name = "sm120_tc_kernel.cu"
    _nvcc_prefix = "sm120_tc_"
    _compiled_cls = Sm120TcCompiledKernel


_DEFAULT_TC_CACHE: Sm120TcJitCache | None = None


def get_default_sm120_tc_jit_cache() -> Sm120TcJitCache:
    global _DEFAULT_TC_CACHE
    if _DEFAULT_TC_CACHE is None:
        _DEFAULT_TC_CACHE = Sm120TcJitCache()
    return _DEFAULT_TC_CACHE


def compile_and_load_tc_kernel(source: Sm120TcKernelSource, *, device: int = 0, cache: Sm120TcJitCache | None = None) -> Sm120TcCompiledKernel:
    return (cache or get_default_sm120_tc_jit_cache()).get_or_compile(source, device=device)


__all__ = [
    "Sm120TcCompiledKernel",
    "Sm120TcJitCache",
    "Sm120TcKernelSource",
    "TcEpilogueOp",
    "compile_and_load_tc_kernel",
    "get_default_sm120_tc_jit_cache",
    "lower_tc_fa_to_sm120_cuda",
    "lower_tc_fp8_gemm_to_sm120_cuda",
    "lower_tc_gemm_to_sm120_cuda",
    "lower_tc_paged_fa_to_sm120_cuda",
    "lower_tc_splitk_gemm_to_sm120_cuda",
    "lower_tc_splitkv_fa_to_sm120_cuda",
    "normalize_tc_epilogue_ops",
]
