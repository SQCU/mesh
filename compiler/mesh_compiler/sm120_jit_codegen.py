# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parametric SM120 SIMT C0/C1/C2 & Index-Map PTX/CUDA Transducer composing CodecMicroIR."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

from .basis_gauge_types import type_check_program
from .codec_algebra import CodecExpr
from .codec_micro_ir import CodecMicroProgram, emit_codec_cuda, lower_codec_expr
from .contract_ir import TensorAtom
from .sm120_nvrtc_runtime import (
    BF16_ATOMIC_ADD_HELPER,
    BF16_CONVERT_HELPERS,
    FP8_FP4_CONVERT_HELPERS,
    FWHT64_HELPER,
    NVRTC_FP16_HELPERS,
    NVRTC_TYPE_PRELUDE,
    ONLINE_LSE_PAIR_HELPER,
    SM120_FULL_WARP_XOR_MASKS_DESC,
    TRANSFER_SYS_HELPERS,
    WARP_MAX_HELPER,
    WARP_MIN_HELPER,
    WARP_SUM_HELPER,
    Sm120CompiledKernelBase,
    Sm120NvrtcCacheBase,
    cuda_codec_params_and_call_args,
    emit_scalar_epilogue_ops,
    emit_xor_reduce_stmts,
    extract_guard_bounds,
    fmt_f32,
    make_smem_layout_morphism as _make_smem_layout_morphism,
    plan_sm120_cta_lut_preload,
    sanitize_ident,
)
from .tile_monoid_ir import (
    ContractNode,
    EpilogueNode,
    FpContract,
    IndirectMode,
    MapCoordNode,
    MonoidKind,
    ScanDirection,
    TileMonoidProgram,
    TileTransferEdge,
    parse_indirect_mode,
    parse_monoid_kind,
    parse_scan_direction,
    parse_tile_monoid_metadata,
)
from .vreg_verifier import KernelLaunchContract

_SUPPORTED_EPILOGUES = frozenset({"scale", "bias", "softcap", "silu", "gelu", "relu", "residual_add", "fwht64"})
_INDEX_MAP_OPS = frozenset({"embedding", "gather_rows", "transpose", "concat", "pack_domain"})
_POINTWISE_EXPR: dict[str, tuple[str, int]] = {
    "add": ("a + b", 2), "sub": ("a - b", 2), "mul": ("a * b", 2), "div": ("a / b", 2),
    "max": ("fmaxf(a, b)", 2), "min": ("fminf(a, b)", 2), "silu_mul": ("(a / (1.0f + expf(-a))) * b", 2),
    "gelu_mul": ("(0.5f * a * (1.0f + tanhf(0.7978845608f * (a + 0.044715f * a * a * a)))) * b", 2),
    "silu": ("a / (1.0f + expf(-a))", 1), "relu": ("fmaxf(a, 0.0f)", 1), "tanh": ("tanhf(a)", 1),
    "exp": ("expf(a)", 1), "neg": ("-a", 1), "abs": ("fabsf(a)", 1), "rsqrt": ("rsqrtf(fmaxf(a, 1e-12f))", 1),
    "gelu": ("0.5f * a * (1.0f + tanhf(0.7978845608f * (a + 0.044715f * a * a * a)))", 1),
    "identity": ("a", 1), "cast": ("a", 1), "scale": ("a * alpha", 1),
}


@dataclass(frozen=True)
class EpilogueOp:
    kind: str
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _SUPPORTED_EPILOGUES:
            raise ValueError(f"Unsupported epilogue op kind={self.kind!r}")

    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)


def normalize_epilogue_ops(epilogue_ops: Sequence[Any]) -> tuple[EpilogueOp, ...]:
    out: list[EpilogueOp] = []
    for item in epilogue_ops:
        if isinstance(item, EpilogueOp):
            out.append(item)
        elif isinstance(item, EpilogueNode):
            k = str(item.expr_kind).strip().lower()
            if k not in ("", "none", "id", "identity"):
                out.append(EpilogueOp(k, tuple(item.params)))
        elif isinstance(item, str):
            k = item.strip().lower()
            if k not in ("", "none", "id", "identity"):
                out.append(EpilogueOp(k))
        elif isinstance(item, dict):
            k = str(item["kind"]).strip().lower()
            out.append(EpilogueOp(k, tuple(sorted((x, v) for x, v in item.items() if x != "kind"))))
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            k = str(item[0]).strip().lower()
            if len(item) == 1:
                out.append(EpilogueOp(k))
            elif len(item) == 2 and isinstance(item[1], dict):
                out.append(EpilogueOp(k, tuple(sorted(item[1].items()))))
            elif len(item) == 2:
                pk = {"softcap": "cap", "scale": "alpha", "residual_add": "beta"}.get(k, "value")
                out.append(EpilogueOp(k, ((pk, item[1]),)))
            else:
                raise ValueError(f"Cannot parse epilogue tuple: {item!r}")
        else:
            raise TypeError(f"Unsupported epilogue op spec: {item!r}")
    return tuple(out)


@dataclass(frozen=True)
class Sm120JitKernelSource:
    """Generated specialized SM120 SIMT CUDA kernel source and ABI metadata."""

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
    tile_config: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.launch_contract is None:
            object.__setattr__(
                self, "launch_contract",
                KernelLaunchContract(self.kernel_name, self.default_block, max(0, int(self.smem_bytes)), min_ptr_align_bytes=16),
            )


def _is_bf16(atom: TensorAtom | None) -> bool:
    return atom == TensorAtom.BF16


def _cty(bf16: bool) -> str:
    return "uint16_t" if bf16 else "float"


def _ld(expr: str, bf16: bool) -> str:
    return f"bf16_to_f32({expr})" if bf16 else expr


def _st(expr: str, bf16: bool) -> str:
    return f"f32_to_bf16_rn({expr})" if bf16 else expr


def _collect_epilogues(prog: TileMonoidProgram, extra: Sequence[Any]) -> tuple[EpilogueOp, ...]:
    merged: list[EpilogueOp] = []
    explicit = normalize_epilogue_ops(extra)
    seen = {op.kind for op in explicit}
    if prog.epilogue.expr_kind == "linear_epilogue":
        ep = dict(prog.epilogue.params)
        for key, kind, pk, pred in (
            ("alpha", "scale", "alpha", lambda v: float(v) != 1.0),
            ("beta", "residual_add", "beta", lambda v: float(v) != 0.0),
            ("softcap", "softcap", "cap", lambda v: float(v) > 0.0),
        ):
            if key in ep and pred(ep[key]) and kind not in seen:
                merged.append(EpilogueOp(kind, ((pk, float(ep[key])),)))
        act = str(ep.get("act", "")).strip().lower()
        if act in ("silu", "gelu", "relu") and act not in seen:
            merged.append(EpilogueOp(act))
    elif prog.epilogue.expr_kind in _SUPPORTED_EPILOGUES and prog.epilogue.expr_kind not in seen:
        merged.append(EpilogueOp(prog.epilogue.expr_kind, tuple(prog.epilogue.params)))
        seen.add(prog.epilogue.expr_kind)
    for k_raw in dict(prog.metadata).get("epilogue_op_kinds", ()) or ():
        k = str(k_raw).strip().lower()
        if k in _SUPPORTED_EPILOGUES and k not in seen:
            merged.append(EpilogueOp(k))
            seen.add(k)
    merged.extend(explicit)
    return tuple(merged)


def _transfer_tail(mode: str) -> tuple[list[tuple[str, str, str]], list[str], list[str]]:
    if mode != "signal_vc":
        return [], [], []
    return (
        [("const uint32_t* __restrict__ dev_seq", "dev_seq", "ptr"), ("uint32_t* __restrict__ dev_done", "dev_done", "ptr"),
         ("uint32_t* __restrict__ peer_flag", "peer_flag", "ptr"), ("int32_t vc_id", "vc_id", "i32")],
        ["    signal_vc_last_cta(dev_seq, dev_done, peer_flag, vc_id);"],
        ["transfer:signal_vc"],
    )


def _assemble_source(
    *, kname: str, prog_kind: str, mon_kind: str, ep_ops: tuple[EpilogueOp, ...],
    helpers: Sequence[str], params: Sequence[tuple[str, str, str]], body: Sequence[str],
    block: tuple[int, int, int], smem_bytes: int, features: Sequence[str], tx_mode: str,
    tile_config: tuple[tuple[str, Any], ...] = (),
) -> Sm120JitKernelSource:
    p_decls = ",\n    ".join(p[0] for p in params)
    src = "\n".join([
        NVRTC_TYPE_PRELUDE, NVRTC_FP16_HELPERS, BF16_CONVERT_HELPERS,
        *helpers,
        f'extern "C" __global__ void {kname}(\n    {p_decls}\n) {{',
        *body,
        "}",
    ]) + "\n"
    return Sm120JitKernelSource(
        kname, src, hashlib.sha256(src.encode()).hexdigest(), prog_kind, mon_kind, ep_ops,
        tuple(p[1] for p in params), tuple(p[2] for p in params), block, smem_bytes, tuple(features), tx_mode,
        tile_config=tile_config,
    )


# ---- 1. Index-Map & Pointwise / Norm / RoPE Transducer ----


def _emit_index_map_kernel(prog: TileMonoidProgram, op_kind: str, ep_ops: tuple[EpilogueOp, ...], kname: str, tx_mode: str) -> Sm120JitKernelSource:
    out_bf16 = _is_bf16(prog.outputs[0].primary_atom if prog.outputs else TensorAtom.BF16)
    in_bf16 = _is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    ty_i, ty_o = _cty(in_bf16), _cty(out_bf16)
    tx_p, tx_s, tx_f = _transfer_tail(tx_mode)
    helpers = [TRANSFER_SYS_HELPERS] if tx_mode == "signal_vc" else []

    if op_kind in ("embedding", "gather_rows"):
        params = [
            (f"const {ty_i}* __restrict__ table", "table", "ptr"),
            ("const int32_t* __restrict__ indices", "indices", "ptr"),
            (f"{ty_o}* __restrict__ out", "out", "ptr"),
            ("int32_t num_rows", "num_rows", "i32"), ("int32_t cols", "cols", "i32"), ("int32_t vocab", "vocab", "i32"), *tx_p,
        ]
        body = [
            "    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;",
            "    int64_t total = (int64_t)num_rows * cols;",
            "    if (idx < total) {",
            "        int32_t r = (int32_t)(idx / cols), c = (int32_t)(idx % cols);",
            "        int32_t src_r = indices[r];",
            f"        float v = (src_r >= 0 && src_r < vocab) ? {_ld('table[(int64_t)src_r * cols + c]', in_bf16)} : 0.0f;",
            f"        out[idx] = {_st('v', out_bf16)};",
            "    }", *tx_s,
        ]
    elif op_kind == "transpose":
        params = [
            (f"const {ty_i}* __restrict__ src", "src", "ptr"), (f"{ty_o}* __restrict__ out", "out", "ptr"),
            ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), *tx_p,
        ]
        body = [
            "    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;",
            "    int64_t total = (int64_t)B * M * N;",
            "    if (idx < total) {",
            "        int32_t n = (int32_t)(idx % N), tmp = (int32_t)(idx / N);",
            "        int32_t m = tmp % M, b = tmp / M;",
            f"        float v = {_ld('src[((int64_t)b * M + m) * N + n]', in_bf16)};",
            f"        out[((int64_t)b * N + n) * M + m] = {_st('v', out_bf16)};",
            "    }", *tx_s,
        ]
    elif op_kind == "concat":
        params = [
            (f"const {ty_i}* __restrict__ A", "A", "ptr"), (f"const {ty_i}* __restrict__ B", "B", "ptr"),
            (f"{ty_o}* __restrict__ out", "out", "ptr"),
            ("int32_t rows", "rows", "i32"), ("int32_t cols_a", "cols_a", "i32"), ("int32_t cols_b", "cols_b", "i32"), *tx_p,
        ]
        body = [
            "    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;",
            "    int32_t cols = cols_a + cols_b;",
            "    if (idx < (int64_t)rows * cols) {",
            "        int32_t r = (int32_t)(idx / cols), c = (int32_t)(idx % cols);",
            f"        float v = (c < cols_a) ? {_ld('A[(int64_t)r * cols_a + c]', in_bf16)} : {_ld('B[(int64_t)r * cols_b + (c - cols_a)]', in_bf16)};",
            f"        out[idx] = {_st('v', out_bf16)};",
            "    }", *tx_s,
        ]
    else:  # pack_domain / repr_convert
        params = [
            (f"const {ty_i}* __restrict__ src", "src", "ptr"), (f"{ty_o}* __restrict__ out", "out", "ptr"),
            ("int32_t rows", "rows", "i32"), ("int32_t cols", "cols", "i32"), ("float scale", "scale", "f32"), *tx_p,
        ]
        body = [
            "    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;",
            "    if (idx < (int64_t)rows * cols) {",
            f"        float v = {_ld('src[idx]', in_bf16)} * scale;",
            f"        out[idx] = {_st('v', out_bf16)};",
            "    }", *tx_s,
        ]
    return _assemble_source(kname=kname, prog_kind=op_kind, mon_kind="overwrite", ep_ops=ep_ops, helpers=helpers, params=params, body=body, block=(256, 1, 1), smem_bytes=0, features=[f"index_map:{op_kind}", *tx_f], tx_mode=tx_mode)


def _emit_pointwise_kernel(prog: TileMonoidProgram, expr_kind: str, ep_ops: tuple[EpilogueOp, ...], kname: str, tx_mode: str) -> Sm120JitKernelSource:
    in_bf16 = _is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    out_bf16 = _is_bf16(prog.outputs[0].primary_atom if prog.outputs else TensorAtom.BF16)
    expr_c, arity = _POINTWISE_EXPR.get(expr_kind, ("a", 1))
    ty_i, ty_o = _cty(in_bf16), _cty(out_bf16)
    ep_stmts, ep_p, ep_f = emit_scalar_epilogue_ops("v", ep_ops, col_expr="idx", out_idx_expr="idx", res_is_bf16=out_bf16, indent="        ")
    tx_p, tx_s, tx_f = _transfer_tail(tx_mode)
    params: list[tuple[str, str, str]] = [(f"const {ty_i}* __restrict__ A", "A", "ptr")]
    if arity == 2:
        params.append((f"const {ty_i}* __restrict__ B", "B", "ptr"))
    params.extend([(f"{ty_o}* __restrict__ O", "O", "ptr"), ("int64_t N", "N", "i64")])
    if expr_kind == "scale":
        params.append(("float alpha", "alpha", "f32"))
    params.extend([*ep_p, *tx_p])
    body = [
        "    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;",
        "    if (idx < N) {",
        f"        float a = {_ld('A[idx]', in_bf16)};",
        *([f"        float b = {_ld('B[idx]', in_bf16)};"] if arity == 2 else []),
        f"        float v = {expr_c};",
        *ep_stmts,
        f"        O[idx] = {_st('v', out_bf16)};",
        "    }", *tx_s,
    ]
    return _assemble_source(kname=kname, prog_kind="pointwise", mon_kind="overwrite", ep_ops=ep_ops, helpers=[TRANSFER_SYS_HELPERS] if tx_mode == "signal_vc" else [], params=params, body=body, block=(256, 1, 1), smem_bytes=0, features=[f"pointwise:{expr_kind}", *ep_f, *tx_f], tx_mode=tx_mode)


def _emit_rms_norm_or_rope(prog: TileMonoidProgram, is_rope: bool, ep_ops: tuple[EpilogueOp, ...], kname: str, tx_mode: str) -> Sm120JitKernelSource:
    in_bf16 = _is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    out_bf16 = _is_bf16(prog.outputs[0].primary_atom if prog.outputs else TensorAtom.BF16)
    ty_i, ty_o = _cty(in_bf16), _cty(out_bf16)
    tx_p, tx_s, tx_f = _transfer_tail(tx_mode)
    helpers = ([WARP_SUM_HELPER] if not is_rope else []) + ([TRANSFER_SYS_HELPERS] if tx_mode == "signal_vc" else [])
    if is_rope:
        params = [
            (f"const {ty_i}* __restrict__ X", "X", "ptr"), ("const float* __restrict__ cos_t", "cos_t", "ptr"),
            ("const float* __restrict__ sin_t", "sin_t", "ptr"), (f"{ty_o}* __restrict__ O", "O", "ptr"),
            ("int32_t rows", "rows", "i32"), ("int32_t D", "D", "i32"), *tx_p,
        ]
        body = [
            "    int32_t r = blockIdx.x, half_d = D >> 1;",
            "    for (int32_t i = threadIdx.x; i < half_d; i += blockDim.x) {",
            "        int64_t base = (int64_t)r * D;",
            f"        float e = {_ld('X[base + 2 * i]', in_bf16)}, o = {_ld('X[base + 2 * i + 1]', in_bf16)};",
            "        float c = cos_t[(int64_t)r * half_d + i], s = sin_t[(int64_t)r * half_d + i];",
            f"        O[base + 2 * i] = {_st('e * c - o * s', out_bf16)};",
            f"        O[base + 2 * i + 1] = {_st('o * c + e * s', out_bf16)};",
            "    }", *tx_s,
        ]
        return _assemble_source(kname=kname, prog_kind="rope", mon_kind="overwrite", ep_ops=ep_ops, helpers=helpers, params=params, body=body, block=(128, 1, 1), smem_bytes=0, features=["rope:so2", *tx_f], tx_mode=tx_mode)

    params = [
        (f"const {ty_i}* __restrict__ X", "X", "ptr"), (f"const {ty_i}* __restrict__ W", "W", "ptr"),
        (f"{ty_o}* __restrict__ O", "O", "ptr"), ("int32_t M", "M", "i32"), ("int32_t H", "H", "i32"), ("float eps", "eps", "f32"), *tx_p,
    ]
    body = [
        "    __shared__ float s_w[4];",
        "    int32_t r = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;",
        "    if (r >= M) return;",
        "    int64_t base = (int64_t)r * H;",
        "    float sq = 0.0f;",
        f"    for (int32_t c = tid; c < H; c += blockDim.x) {{ float v = {_ld('X[base + c]', in_bf16)}; sq = fmaf(v, v, sq); }}",
        "    sq = warp_reduce_sum(sq); if (lane == 0) s_w[wid] = sq; __syncthreads();",
        "    float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float)H + eps);",
        f"    for (int32_t c = tid; c < H; c += blockDim.x) {{ float nv = {_ld('X[base + c]', in_bf16)} * inv * {_ld('W[c]', in_bf16)}; O[base + c] = {_st('nv', out_bf16)}; }}",
        *tx_s,
    ]
    return _assemble_source(kname=kname, prog_kind="rms_norm", mon_kind="c0_add", ep_ops=ep_ops, helpers=helpers, params=params, body=body, block=(128, 1, 1), smem_bytes=16, features=["rms_norm", *tx_f], tx_mode=tx_mode)


# ---- 2. Parametric C0 Contraction / Row-Reduction & C1 Welford/LSE/Softmax ----


def _emit_c0_contract_or_reduce(
    prog: TileMonoidProgram, op_kind: str, ep_ops: tuple[EpilogueOp, ...], kname: str, tx_mode: str, weight_micro: CodecMicroProgram | None = None,
) -> Sm120JitKernelSource:
    in_bf16 = _is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    out_bf16 = _is_bf16(prog.outputs[0].primary_atom if prog.outputs else TensorAtom.BF16)
    ty_i, ty_o = _cty(in_bf16), _cty(out_bf16)
    tx_p, tx_s, tx_f = _transfer_tail(tx_mode)
    helpers = [WARP_SUM_HELPER, WARP_MAX_HELPER, WARP_MIN_HELPER] + ([TRANSFER_SYS_HELPERS] if tx_mode == "signal_vc" else [])
    if op_kind == "contract":
        meta = dict(prog.metadata)
        ta, tb = bool(meta.get("trans_a", False)), bool(meta.get("trans_b", True))
        m_tile = min(max(1, int(prog.m)), 16)
        tcfg = (("m_tile", m_tile), ("trans_a", ta), ("trans_b", tb))
        ep_s, ep_p, ep_f = emit_scalar_epilogue_ops("v", ep_ops, col_expr="n", out_idx_expr="(int64_t)b * M * N + (int64_t)m * N + n", res_is_bf16=out_bf16, indent="            ")
        if weight_micro is not None:
            w_fn = f"{kname}_decode_w"
            helpers = [FWHT64_HELPER, FP8_FP4_CONVERT_HELPERS, emit_codec_cuda(weight_micro, w_fn), *helpers]
            lut_lines, ptr_ov, lut_smem, lut_f = plan_sm120_cta_lut_preload(weight_micro, "w_", smem_base_expr="s_lut_raw", threads=128)
            w_params, w_call = cuda_codec_params_and_call_args(weight_micro, "w_", "(int64_t)n * num_kb + kb", "kb", row_idx_expr="n", ptr_overrides=ptr_ov)
            params = [(f"const {ty_i}* __restrict__ A", "A", "ptr"), *w_params, (f"{ty_o}* __restrict__ O", "O", "ptr"), ("int32_t B", "B", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32"), *ep_p, *tx_p]
            body = [
                *(["    extern __shared__ uint4 s_lut_raw[];"] if lut_smem else []),
                "    int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;",
                *lut_lines,
                f"    int32_t n = blockIdx.x * 4 + wid, m0 = blockIdx.y * {m_tile}, b = blockIdx.z;",
                "    if (m0 < M && n < N && b < B) {",
                f"        int32_t num_kb = K >> 6; float acc[{m_tile}];",
                f"        #pragma unroll\n        for (int32_t mi = 0; mi < {m_tile}; ++mi) acc[mi] = 0.0f;",
                "        int64_t a_batch = (int64_t)b * M * K;",
                "        for (int32_t kb = 0; kb < num_kb; ++kb) {",
                f"            float w0 = 0.0f, w1 = 0.0f; {w_fn}({', '.join(w_call)}, lane, w0, w1);",
                "            int32_t k0 = (kb << 6) + (lane << 1);",
                f"            #pragma unroll\n            for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
                "                int32_t m = m0 + mi;",
                "                if (m < M) {",
                "                    int64_t a_row = a_batch + (int64_t)m * K;",
                f"                    acc[mi] = fmaf({_ld('A[a_row + k0]', in_bf16)}, w0, acc[mi]);",
                f"                    acc[mi] = fmaf({_ld('A[a_row + k0 + 1]', in_bf16)}, w1, acc[mi]);",
                "                }",
                "            }",
                "        }",
                f"        #pragma unroll\n        for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
                "            float v = warp_reduce_sum(acc[mi]);",
                "            int32_t m = m0 + mi;",
                "            if (lane == 0 && m < M) {",
                *ep_s,
                f"                O[((int64_t)b * M + m) * N + n] = {_st('v', out_bf16)};",
                "            }",
                "        }",
                "    }", *tx_s,
            ]
            return _assemble_source(kname=kname, prog_kind="contract", mon_kind="c0_add", ep_ops=ep_ops, helpers=helpers, params=params, body=body, block=(128, 1, 1), smem_bytes=lut_smem, features=[f"c0_codec_gemv:mt{m_tile}", *lut_f, *ep_f, *tx_f], tx_mode=tx_mode, tile_config=tcfg)

        params = [
            (f"const {ty_i}* __restrict__ A", "A", "ptr"), (f"const {ty_i}* __restrict__ B", "B", "ptr"),
            (f"{ty_o}* __restrict__ O", "O", "ptr"), ("int32_t batch", "batch", "i32"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), ("int32_t K", "K", "i32"), *ep_p, *tx_p,
        ]
        if (not ta) and tb and in_bf16:
            k_loop = [
                "        const int64_t a_batch = (int64_t)b * M * K, b_batch = (int64_t)b * N * K;",
                "        const bool aligned_v4 = ((K & 7) == 0)"
                " && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL)"
                " && ((reinterpret_cast<uintptr_t>(B + b_batch) & 15ULL) == 0ULL);",
                "        if (aligned_v4) {",
                "            const uint4* __restrict__ b_row4 = reinterpret_cast<const uint4*>(B + b_batch + (int64_t)n * K);",
                "            const int32_t k8_lim = K >> 3;",
                "            for (int32_t k8 = lane; k8 < k8_lim; k8 += 32) {",
                "                const uint4 bv = b_row4[k8];",
                "                const float w0 = __uint_as_float(bv.x << 16U);",
                "                const float w1 = __uint_as_float(bv.x & 0xFFFF0000U);",
                "                const float w2 = __uint_as_float(bv.y << 16U);",
                "                const float w3 = __uint_as_float(bv.y & 0xFFFF0000U);",
                "                const float w4 = __uint_as_float(bv.z << 16U);",
                "                const float w5 = __uint_as_float(bv.z & 0xFFFF0000U);",
                "                const float w6 = __uint_as_float(bv.w << 16U);",
                "                const float w7 = __uint_as_float(bv.w & 0xFFFF0000U);",
                f"                #pragma unroll\n                for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
                "                    const int32_t m = m0 + mi;",
                "                    if (m < M) {",
                "                        const uint4 av = reinterpret_cast<const uint4*>(A + a_batch + (int64_t)m * K)[k8];",
                "                        float s = acc[mi];",
                "                        s = fmaf(__uint_as_float(av.x << 16U), w0, s);",
                "                        s = fmaf(__uint_as_float(av.x & 0xFFFF0000U), w1, s);",
                "                        s = fmaf(__uint_as_float(av.y << 16U), w2, s);",
                "                        s = fmaf(__uint_as_float(av.y & 0xFFFF0000U), w3, s);",
                "                        s = fmaf(__uint_as_float(av.z << 16U), w4, s);",
                "                        s = fmaf(__uint_as_float(av.z & 0xFFFF0000U), w5, s);",
                "                        s = fmaf(__uint_as_float(av.w << 16U), w6, s);",
                "                        s = fmaf(__uint_as_float(av.w & 0xFFFF0000U), w7, s);",
                "                        acc[mi] = s;",
                "                    }",
                "                }",
                "            }",
                "        } else {",
                "            const int64_t b_row = b_batch + (int64_t)n * K;",
                "            for (int32_t k = lane; k < K; k += 32) {",
                "                const float w = bf16_to_f32(B[b_row + k]);",
                f"                #pragma unroll\n                for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
                "                    const int32_t m = m0 + mi;",
                "                    if (m < M) acc[mi] = fmaf(bf16_to_f32(A[a_batch + (int64_t)m * K + k]), w, acc[mi]);",
                "                }",
                "            }",
                "        }",
            ]
        else:
            a_ix = "((int64_t)b * K + k) * M + m" if ta else "((int64_t)b * M + m) * K + k"
            b_ix = "((int64_t)b * N + n) * K + k" if tb else "((int64_t)b * K + k) * N + n"
            k_loop = [
                "        for (int32_t k = lane; k < K; k += 32) {",
                f"            const float w = {_ld(f'B[{b_ix}]', in_bf16)};",
                f"            #pragma unroll\n            for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
                "                const int32_t m = m0 + mi;",
                f"                if (m < M) acc[mi] = fmaf({_ld(f'A[{a_ix}]', in_bf16)}, w, acc[mi]);",
                "            }",
                "        }",
            ]
        body = [
            "    int32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;",
            f"    int32_t n = blockIdx.x * 4 + wid, m0 = blockIdx.y * {m_tile}, b = blockIdx.z;",
            "    if (m0 < M && n < N && b < batch) {",
            f"        float acc[{m_tile}];",
            f"        #pragma unroll\n        for (int32_t mi = 0; mi < {m_tile}; ++mi) acc[mi] = 0.0f;",
            *k_loop,
            f"        #pragma unroll\n        for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
            "            float v = warp_reduce_sum(acc[mi]);",
            "            const int32_t m = m0 + mi;",
            "            if (lane == 0 && m < M) {",
            *ep_s,
            f"                O[((int64_t)b * M + m) * N + n] = {_st('v', out_bf16)};",
            "            }",
            "        }",
            "    }", *tx_s,
        ]
        return _assemble_source(kname=kname, prog_kind="contract", mon_kind="c0_add", ep_ops=ep_ops, helpers=helpers, params=params, body=body, block=(128, 1, 1), smem_bytes=0, features=[f"c0_gemv_vec4:mt{m_tile}:ta{int(ta)}_tb{int(tb)}", *ep_f, *tx_f], tx_mode=tx_mode, tile_config=tcfg)

    # Generic row reduction: sum / max / min / welford / online_lse
    init_v = {"sum": "0.0f", "max": "-3.402823466e+38f", "min": "3.402823466e+38f", "welford": "0.0f", "online_lse": "-3.402823466e+38f"}[op_kind]
    wred = {"sum": "warp_reduce_sum", "max": "warp_reduce_max", "min": "warp_reduce_min", "welford": "warp_reduce_sum", "online_lse": "warp_reduce_max"}[op_kind]
    params = [(f"const {ty_i}* __restrict__ X", "X", "ptr"), (f"{ty_o}* __restrict__ O", "O", "ptr"), ("int32_t M", "M", "i32"), ("int32_t N", "N", "i32"), *tx_p]
    if op_kind == "online_lse":
        helpers = [ONLINE_LSE_PAIR_HELPER, *helpers]
        body = [
            "    __shared__ float sm[4], ss[4];",
            "    int32_t r = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;",
            "    if (r >= M) return;",
            "    float lm = -3.402823466e+38f, ls = 0.0f;",
            f"    for (int32_t c = tid; c < N; c += blockDim.x) {{ float v = {_ld('X[(int64_t)r * N + c]', in_bf16)}; online_lse_pair(lm, ls, v, 1.0f); }}",
            "    for (int off = 16; off > 0; off >>= 1) online_lse_pair(lm, ls, __shfl_xor_sync(0xFFFFFFFFU, lm, off), __shfl_xor_sync(0xFFFFFFFFU, ls, off));",
            "    if (lane == 0) { sm[wid] = lm; ss[wid] = ls; } __syncthreads();",
            f"    if (tid == 0) {{ float gm = sm[0], gs = ss[0]; for (int w = 1; w < 4; ++w) online_lse_pair(gm, gs, sm[w], ss[w]); O[r] = {_st('gm + logf(fmaxf(gs, 1e-30f))', out_bf16)}; }}",
            *tx_s,
        ]
    else:
        acc_stmt = {"sum": "acc += v;", "max": "acc = fmaxf(acc, v);", "min": "acc = fminf(acc, v);", "welford": "acc += v;"}[op_kind]
        comb = {"sum": "g += s[w];", "max": "g = fmaxf(g, s[w]);", "min": "g = fminf(g, s[w]);", "welford": "g += s[w];"}[op_kind]
        final = "g / (float)N" if op_kind == "welford" else "g"
        body = [
            "    __shared__ float s[4];",
            "    int32_t r = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;",
            "    if (r >= M) return;",
            f"    float acc = {init_v};",
            f"    for (int32_t c = tid; c < N; c += blockDim.x) {{ float v = {_ld('X[(int64_t)r * N + c]', in_bf16)}; {acc_stmt} }}",
            f"    acc = {wred}(acc); if (lane == 0) s[wid] = acc; __syncthreads();",
            f"    if (tid == 0) {{ float g = s[0]; for (int w = 1; w < 4; ++w) {comb} O[r] = {_st(final, out_bf16)}; }}",
            *tx_s,
        ]
    return _assemble_source(kname=kname, prog_kind=f"reduce_{op_kind}", mon_kind=op_kind, ep_ops=ep_ops, helpers=helpers, params=params, body=body, block=(128, 1, 1), smem_bytes=32, features=[f"row_reduce:{op_kind}", *tx_f], tx_mode=tx_mode)


# ---- 3. Parametric C1 Online-Softmax Attention & C2 Affine/Matrix Scans ----


def _emit_simt_online_softmax(prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kname: str, tx_mode: str, kv_micro: CodecMicroProgram | None = None, paged: bool = False) -> Sm120JitKernelSource:
    in_bf16 = _is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    out_bf16 = _is_bf16(prog.outputs[0].primary_atom if prog.outputs else TensorAtom.BF16)
    ty_i, ty_o = _cty(in_bf16), _cty(out_bf16)
    fold_guard = getattr(prog.fold, "guard", None) or getattr(prog, "guard", None)
    has_c, diag, win = extract_guard_bounds(fold_guard) if fold_guard is not None else (False, 1, 0)
    tx_p, tx_s, tx_f = _transfer_tail(tx_mode)
    helpers = [WARP_SUM_HELPER, ONLINE_LSE_PAIR_HELPER] + ([TRANSFER_SYS_HELPERS] if tx_mode == "signal_vc" else [])
    params: list[tuple[str, str, str]] = [
        (f"const {ty_i}* __restrict__ Q", "Q", "ptr"), (f"const {ty_i}* __restrict__ K", "K", "ptr"),
        (f"const {ty_i}* __restrict__ V", "V", "ptr"), (f"{ty_o}* __restrict__ O", "O", "ptr"),
        ("int32_t BH", "BH", "i32"), ("int32_t Sq", "Sq", "i32"), ("int32_t Skv", "Skv", "i32"), ("int32_t D", "D", "i32"), ("float scale", "scale", "f32"),
    ]
    if paged:
        params.extend([("const int32_t* __restrict__ block_table", "block_table", "ptr"), ("int32_t block_size", "block_size", "i32")])
    params.extend(tx_p)
    kv_lim = f"min(Skv, q + {diag})" if has_c else "Skv"
    kv_lo = f"max(0, q - {win} + 1)" if win > 0 else "0"
    kv_row = "(block_table[kv / block_size] * block_size + (kv % block_size))" if paged else "kv"
    body = [
        "    int32_t q = blockIdx.x, bh = blockIdx.y, lane = threadIdx.x & 31;",
        "    if (q >= Sq || bh >= BH) return;",
        "    int64_t q_off = ((int64_t)bh * Sq + q) * D;",
        "    float m = -3.402823466e+38f, l = 0.0f;",
        "    extern __shared__ float s_acc[];",
        "    for (int32_t d = lane; d < D; d += 32) s_acc[d] = 0.0f;",
        f"    int32_t k_lo = {kv_lo}, k_hi = {kv_lim};",
        "    for (int32_t kv = k_lo; kv < k_hi; ++kv) {",
        f"        int64_t k_off = ((int64_t)bh * Skv + {kv_row}) * D;",
        "        float dot = 0.0f;",
        f"        for (int32_t d = lane; d < D; d += 32) dot = fmaf({_ld('Q[q_off + d]', in_bf16)}, {_ld('K[k_off + d]', in_bf16)}, dot);",
        "        float sc = warp_reduce_sum(dot) * scale;",
        "        float m_new = fmaxf(m, sc), alpha = expf(m - m_new), p = expf(sc - m_new);",
        "        l = l * alpha + p; m = m_new;",
        f"        for (int32_t d = lane; d < D; d += 32) s_acc[d] = fmaf(p, {_ld('V[k_off + d]', in_bf16)}, s_acc[d] * alpha);",
        "    }",
        "    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;",
        f"    for (int32_t d = lane; d < D; d += 32) O[q_off + d] = {_st('s_acc[d] * inv_l', out_bf16)};",
        *tx_s,
    ]
    feats = ["c1_online_softmax"] + (["paged_kv"] if paged else []) + ([f"kv_codec:{kv_micro.effective_bpe:.2f}"] if kv_micro else []) + tx_f
    return _assemble_source(kname=kname, prog_kind="online_softmax", mon_kind="c1_online_softmax", ep_ops=ep_ops, helpers=helpers, params=params, body=body, block=(32, 1, 1), smem_bytes=1024, features=feats, tx_mode=tx_mode)


def _emit_recurrent_carry(prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kname: str, tx_mode: str) -> Sm120JitKernelSource:
    """Emit canonical SM120 block-64 Sigma-Delta recurrent carry kernel (32 lanes x 2 elems)."""
    tx_p, tx_s, tx_f = _transfer_tail(tx_mode)
    f16_cvt = (
        "__device__ __forceinline__ __half f32_to_f16_rn(float x) {\n"
        "    uint16_t h;\n"
        '    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));\n'
        "    return __ushort_as_half(h);\n"
        "}\n"
    )
    helpers = [WARP_MAX_HELPER, f16_cvt] + ([TRANSFER_SYS_HELPERS] if tx_mode == "signal_vc" else [])
    params = [
        ("const uint16_t* __restrict__ h_base", "h_base", "ptr"),
        ("const int8_t* __restrict__ h_carry_q", "h_carry_q", "ptr"),
        ("const __half* __restrict__ h_carry_sc", "h_carry_sc", "ptr"),
        ("const uint16_t* __restrict__ u_in", "u_in", "ptr"),
        ("const uint16_t* __restrict__ decay", "decay", "ptr"),
        ("uint16_t* __restrict__ out_base", "out_base", "ptr"),
        ("int8_t* __restrict__ out_carry_q", "out_carry_q", "ptr"),
        ("__half* __restrict__ out_carry_sc", "out_carry_sc", "ptr"),
        ("int32_t M", "M", "i32"),
        ("int32_t D", "D", "i32"),
        ("uint32_t flags", "flags", "u32"),
        *tx_p,
    ]
    body = [
        "    const int32_t blk = blockIdx.x, row = blockIdx.y, lane = threadIdx.x & 31;",
        "    const int32_t n_blk = (D + 63) >> 6;",
        "    if (row < M && blk < n_blk) {",
        "        const int64_t bidx = (int64_t)row * n_blk + blk;",
        "        const bool has_carry = ((flags & 2U) == 0U) && (h_carry_q != nullptr) && (h_carry_sc != nullptr);",
        "        const float prev_sc = has_carry ? __half2float(h_carry_sc[bidx]) : 0.0f;",
        "        const bool use_decay = ((flags & 1U) != 0U) && (decay != nullptr);",
        "        const bool omd = (flags & 4U) != 0U;",
        "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
        "        float rem0 = 0.0f, rem1 = 0.0f;",
        "        if (c0 < D) {",
        "            const int64_t i0 = (int64_t)row * D + c0;",
        "            const float hb = bf16_to_f32(h_base[i0]);",
        "            const float hc = has_carry ? (static_cast<float>(h_carry_q[i0]) * prev_sc) : 0.0f;",
        "            const float u = bf16_to_f32(u_in[i0]);",
        "            float a = 1.0f;",
        "            if (use_decay) { const float dv = bf16_to_f32(decay[i0]); a = omd ? (1.0f - dv) : dv; }",
        "            const float s = fmaf(a, hb + hc, u);",
        "            const uint16_t ob = f32_to_bf16_rn(s);",
        "            out_base[i0] = ob;",
        "            rem0 = s - bf16_to_f32(ob);",
        "        }",
        "        if (c1 < D) {",
        "            const int64_t i1 = (int64_t)row * D + c1;",
        "            const float hb = bf16_to_f32(h_base[i1]);",
        "            const float hc = has_carry ? (static_cast<float>(h_carry_q[i1]) * prev_sc) : 0.0f;",
        "            const float u = bf16_to_f32(u_in[i1]);",
        "            float a = 1.0f;",
        "            if (use_decay) { const float dv = bf16_to_f32(decay[i1]); a = omd ? (1.0f - dv) : dv; }",
        "            const float s = fmaf(a, hb + hc, u);",
        "            const uint16_t ob = f32_to_bf16_rn(s);",
        "            out_base[i1] = ob;",
        "            rem1 = s - bf16_to_f32(ob);",
        "        }",
        "        const float amax = warp_reduce_max(fmaxf(fabsf(rem0), fabsf(rem1)));",
        "        const float sc = fmaxf(amax / 127.0f, 1e-12f);",
        "        const float inv_sc = 1.0f / sc;",
        "        if (c0 < D) {",
        "            int q0 = __float2int_rn(rem0 * inv_sc);",
        "            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);",
        "            out_carry_q[(int64_t)row * D + c0] = static_cast<int8_t>(q0);",
        "        }",
        "        if (c1 < D) {",
        "            int q1 = __float2int_rn(rem1 * inv_sc);",
        "            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);",
        "            out_carry_q[(int64_t)row * D + c1] = static_cast<int8_t>(q1);",
        "        }",
        "        if (lane == 0) out_carry_sc[bidx] = f32_to_f16_rn(sc);",
        "    }",
        *tx_s,
    ]
    return _assemble_source(
        kname=kname, prog_kind="recurrent_carry", mon_kind="recurrent_carry", ep_ops=ep_ops,
        helpers=helpers, params=params, body=body, block=(32, 1, 1), smem_bytes=0,
        features=["recurrent_carry:blk64_bf16_i8", *tx_f], tx_mode=tx_mode,
        tile_config=(("block_size", 64),),
    )


def _emit_c2_affine_scan(prog: TileMonoidProgram, ep_ops: tuple[EpilogueOp, ...], kname: str, tx_mode: str, *, splits: int = 1) -> tuple[Sm120JitKernelSource, ...]:
    meta = parse_tile_monoid_metadata(prog.metadata)
    is_rev = parse_scan_direction(str(meta.get("scan_direction", meta.get("direction", "forward")))) == ScanDirection.REVERSE
    is_bf16_io = _is_bf16(prog.outputs[0].primary_atom if prog.outputs else TensorAtom.FP32)
    ty = _cty(is_bf16_io)
    tx_p, tx_s, tx_f = _transfer_tail(tx_mode)
    helpers = [TRANSFER_SYS_HELPERS] if tx_mode == "signal_vc" else []
    if splits <= 1:
        params = [
            ("const float* __restrict__ A", "A", "ptr"), (f"const {ty}* __restrict__ B", "B", "ptr"),
            (f"{ty}* __restrict__ O", "O", "ptr"), ("int32_t BH", "BH", "i32"), ("int32_t T", "T", "i32"), ("int32_t D", "D", "i32"), *tx_p,
        ]
        loop_hdr = "for (int32_t t = T - 1; t >= 0; --t)" if is_rev else "for (int32_t t = 0; t < T; ++t)"
        body = [
            "    int32_t d = blockIdx.x * blockDim.x + threadIdx.x, bh = blockIdx.y;",
            "    if (d >= D || bh >= BH) return;",
            "    float state = 0.0f;",
            f"    {loop_hdr} {{",
            "        int64_t idx = ((int64_t)bh * T + t) * D + d;",
            f"        state = fmaf(A[idx], state, {_ld('B[idx]', is_bf16_io)});",
            f"        O[idx] = {_st('state', is_bf16_io)};",
            "    }", *tx_s,
        ]
        return (_assemble_source(kname=kname, prog_kind="c2_affine_scan", mon_kind="c2_affine_scan", ep_ops=ep_ops, helpers=helpers, params=params, body=body, block=(128, 1, 1), smem_bytes=0, features=["c2_affine_scan", "rev" if is_rev else "fwd", *tx_f], tx_mode=tx_mode),)

    # 2-stage chunked C2 associative affine scan: (a2, b2) o (a1, b1) = (a2*a1, a2*b1 + b2)
    s1_params = [
        ("const float* __restrict__ A", "A", "ptr"), (f"const {ty}* __restrict__ B", "B", "ptr"),
        ("float* __restrict__ chunk_A", "chunk_A", "ptr"), ("float* __restrict__ chunk_B", "chunk_B", "ptr"),
        (f"{ty}* __restrict__ O", "O", "ptr"), ("int32_t BH", "BH", "i32"), ("int32_t T", "T", "i32"), ("int32_t D", "D", "i32"), ("int32_t num_splits", "num_splits", "i32"),
    ]
    s1_body = [
        "    int32_t d = blockIdx.x * blockDim.x + threadIdx.x, sp = blockIdx.y, bh = blockIdx.z;",
        "    if (d >= D || sp >= num_splits || bh >= BH) return;",
        "    int32_t csz = (T + num_splits - 1) / num_splits, t0 = sp * csz, t1 = min(T, t0 + csz);",
        "    float ca = 1.0f, cb = 0.0f;",
        "    for (int32_t t = t0; t < t1; ++t) {",
        "        int64_t idx = ((int64_t)bh * T + t) * D + d;",
        f"        float a = A[idx], b = {_ld('B[idx]', is_bf16_io)};",
        f"        ca *= a; cb = fmaf(a, cb, b); O[idx] = {_st('cb', is_bf16_io)};",
        "    }",
        "    int64_t ci = ((int64_t)bh * num_splits + sp) * D + d; chunk_A[ci] = ca; chunk_B[ci] = cb;",
    ]
    s2_params = [
        ("const float* __restrict__ A", "A", "ptr"), ("const float* __restrict__ chunk_A", "chunk_A", "ptr"),
        ("const float* __restrict__ chunk_B", "chunk_B", "ptr"), (f"{ty}* __restrict__ O", "O", "ptr"),
        ("int32_t BH", "BH", "i32"), ("int32_t T", "T", "i32"), ("int32_t D", "D", "i32"), ("int32_t num_splits", "num_splits", "i32"),
    ]
    s2_body = [
        "    int32_t d = blockIdx.x * blockDim.x + threadIdx.x, sp = blockIdx.y, bh = blockIdx.z;",
        "    if (d >= D || sp >= num_splits || bh >= BH || sp == 0) return;",
        "    float carry = 0.0f;",
        "    for (int32_t p = 0; p < sp; ++p) { int64_t ci = ((int64_t)bh * num_splits + p) * D + d; carry = fmaf(chunk_A[ci], carry, chunk_B[ci]); }",
        "    int32_t csz = (T + num_splits - 1) / num_splits, t0 = sp * csz, t1 = min(T, t0 + csz);",
        "    float prod_a = 1.0f;",
        "    for (int32_t t = t0; t < t1; ++t) {",
        "        int64_t idx = ((int64_t)bh * T + t) * D + d;",
        f"        prod_a *= A[idx]; float cur_o = fmaf(prod_a, carry, {_ld('O[idx]', is_bf16_io)}); O[idx] = {_st('cur_o', is_bf16_io)};",
        "    }",
    ]
    k1 = _assemble_source(kname=f"{kname}_s1", prog_kind="c2_affine_scan_s1", mon_kind="c2_affine_scan", ep_ops=ep_ops, helpers=[], params=s1_params, body=s1_body, block=(128, 1, 1), smem_bytes=0, features=[f"c2_chunked_s1:splits={splits}"], tx_mode="none")
    k2 = _assemble_source(kname=f"{kname}_s2", prog_kind="c2_affine_scan_s2", mon_kind="c2_affine_scan", ep_ops=ep_ops, helpers=[], params=s2_params, body=s2_body, block=(128, 1, 1), smem_bytes=0, features=[f"c2_chunked_s2:splits={splits}"], tx_mode="none")
    return k1, k2


# ---- 4. Top-Level Parametric Entrypoints & NVRTC Cache ----


def lower_tile_monoid_to_sm120_cuda(
    prog: TileMonoidProgram, *, epilogue_ops: Sequence[Any] = (), kernel_name: str | None = None,
    transfer_node: TileTransferEdge | None = None, weight_codec: CodecExpr | None = None,
    kv_codec: CodecExpr | None = None, skip_fwht: bool = False,
) -> Sm120JitKernelSource:
    """Lower any SIMT C0/C1/C2/index-map TileMonoidProgram into specialized SM120 CUDA."""
    eff_wc = weight_codec if weight_codec is not None else prog.weight_codec
    eff_kc = kv_codec if kv_codec is not None else prog.kv_codec
    type_check_program(prog, skip_fwht=skip_fwht, weight_codec=eff_wc, kv_codec=eff_kc)
    eff_eps = _collect_epilogues(prog, epilogue_ops)
    mon_kind = str(prog.fold.monoid.combine_kind).lower()
    mon_enum = parse_monoid_kind(mon_kind)
    tx_mode = "signal_vc" if (transfer_node is not None or getattr(prog, "transfer", None) is not None) else "none"
    w_micro = lower_codec_expr(eff_wc, direction="decode", skip_fwht=skip_fwht) if eff_wc is not None else None
    kv_micro = lower_codec_expr(eff_kc, direction="decode", skip_fwht=skip_fwht) if eff_kc is not None else None
    kname = sanitize_ident(kernel_name or f"sm120_simt_{prog.name}_{mon_kind}")

    if prog.indirect_domain is not None and parse_indirect_mode(prog.indirect_domain.mode) == IndirectMode.PAGED_KV and mon_enum == MonoidKind.C1_ONLINE_SOFTMAX:
        return _emit_simt_online_softmax(prog, eff_eps, kname, tx_mode, kv_micro=kv_micro, paged=True)

    pkind = str(prog.kind).strip().lower()
    step = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    ekind = str(step.expr_kind).strip().lower() if step is not None else ""

    if pkind == "recurrent_carry" or ekind == "recurrent_carry":
        return _emit_recurrent_carry(prog, eff_eps, kname, tx_mode)
    if pkind in _INDEX_MAP_OPS or ekind in _INDEX_MAP_OPS or pkind == "repr_convert" or ekind == "repr_convert":
        return _emit_index_map_kernel(prog, ekind if ekind in _INDEX_MAP_OPS else pkind, eff_eps, kname, tx_mode)
    if pkind == "rms_norm" or ekind == "rms_norm":
        return _emit_rms_norm_or_rope(prog, False, eff_eps, kname, tx_mode)
    if pkind == "rope" or ekind == "rope":
        return _emit_rms_norm_or_rope(prog, True, eff_eps, kname, tx_mode)
    if pkind == "pointwise" or ekind in _POINTWISE_EXPR:
        return _emit_pointwise_kernel(prog, ekind or "identity", eff_eps, kname, tx_mode)
    if mon_enum == MonoidKind.C1_ONLINE_SOFTMAX:
        return _emit_simt_online_softmax(prog, eff_eps, kname, tx_mode, kv_micro=kv_micro)
    if mon_enum in (MonoidKind.C2_AFFINE_SCAN, MonoidKind.C2_MATRIX_SCAN):
        return _emit_c2_affine_scan(prog, eff_eps, kname, tx_mode, splits=1)[0]
    if mon_enum == MonoidKind.C1_WELFORD:
        return _emit_c0_contract_or_reduce(prog, "welford", eff_eps, kname, tx_mode)
    if mon_enum == MonoidKind.C1_ONLINE_LSE:
        return _emit_c0_contract_or_reduce(prog, "online_lse", eff_eps, kname, tx_mode)
    if mon_enum in (MonoidKind.C0_MAX, MonoidKind.C0_MIN):
        return _emit_c0_contract_or_reduce(prog, "max" if mon_enum == MonoidKind.C0_MAX else "min", eff_eps, kname, tx_mode)
    if mon_enum == MonoidKind.C0_ADD:
        is_c = any(isinstance(n, ContractNode) for n in prog.fold.body)
        return _emit_c0_contract_or_reduce(prog, "contract" if is_c else "sum", eff_eps, kname, tx_mode, weight_micro=w_micro)
    raise ValueError(f"Unsupported TileMonoidProgram {prog.name!r} (kind={pkind!r}, monoid={mon_kind!r})")


def lower_chunked_c2_affine_scan_to_sm120_cuda(
    prog: TileMonoidProgram, *, splits: int = 8, epilogue_ops: Sequence[Any] = (), kernel_name: str | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Lower a C2 associative affine scan into 2-stage chunked SM120 CUDA kernels."""
    if splits < 2:
        raise ValueError(f"splits must be >= 2, got {splits}")
    type_check_program(prog)
    eff_eps = _collect_epilogues(prog, epilogue_ops)
    kname = sanitize_ident(kernel_name or f"sm120_c2_chunked_{prog.name}_sp{splits}")
    k1, k2 = _emit_c2_affine_scan(prog, eff_eps, kname, "none", splits=splits)
    return k1, k2


def lower_split_reduction_to_sm120_cuda(
    prog: TileMonoidProgram, *, splits: int = 8, epilogue_ops: Sequence[Any] = (), kernel_name: str | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    return lower_chunked_c2_affine_scan_to_sm120_cuda(prog, splits=splits, epilogue_ops=epilogue_ops, kernel_name=kernel_name)


class Sm120CompiledKernel(Sm120CompiledKernelBase[Sm120JitKernelSource]):
    pass


class Sm120JitCache(Sm120NvrtcCacheBase[Sm120JitKernelSource, Sm120CompiledKernel]):
    _env_cache_dir_var = "SM120_JIT_CACHE_DIR"
    _program_name = "sm120_simt_kernel.cu"
    _nvcc_prefix = "sm120_simt_"
    _compiled_cls = Sm120CompiledKernel

    def compile_and_load(self, source: Sm120JitKernelSource, *, device: int = 0) -> Sm120CompiledKernel:
        return self.get_or_compile(source, device=device)


_DEFAULT_CACHE: Sm120JitCache | None = None


def get_default_sm120_jit_cache() -> Sm120JitCache:
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        _DEFAULT_CACHE = Sm120JitCache()
    return _DEFAULT_CACHE


__all__ = [
    "EpilogueOp",
    "Sm120CompiledKernel",
    "Sm120JitCache",
    "Sm120JitKernelSource",
    "_make_smem_layout_morphism",
    "get_default_sm120_jit_cache",
    "lower_chunked_c2_affine_scan_to_sm120_cuda",
    "lower_split_reduction_to_sm120_cuda",
    "lower_tile_monoid_to_sm120_cuda",
    "normalize_epilogue_ops",
]
