# SPDX-License-Identifier: Apache-2.0
"""Executable IR Reference Interpreters & Pre-Silicon Algebraic Law Oracle."""

from __future__ import annotations

import argparse
import ast
import math
import random
import struct
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .abi_schema import verify_cross_language_abi
from .basis_gauge_types import (
    FWHT64_FRAME, IDENTITY_BASIS_TYPE, AlgebraicFrame, BasisGaugeTypeError, DiagGauge,
    DiagonalGaugePayload, FoldMonoidPayload, MonoidKind, ScanGainMode,
    check_c0_order_monoid, check_c2_affine_scan,
)
from .codec_micro_ir import (
    CodecMicroProgram, CombineStrataOp, DequantAtomOp, DiagonalGaugeOp,
    LoadBitsOp, OrthoTransformOp, QuantEncodeOp, ScaleApplyOp, lower_codec_expr,
)
from .vreg_verifier import KernelLaunchContract, KernelLaunchContractError, VRegVerificationError, verify_sasser_hazards

_NVFP4_TABLE: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _det_vec(n: int, seed: int, *, positive: bool = False) -> list[float]:
    rng = random.Random(seed)
    return [0.25 + 1.5 * rng.random() if positive else rng.uniform(-1.5, 1.5) for _ in range(n)]


def _det_mat(rows: int, cols: int, seed: int, *, positive: bool = False) -> list[list[float]]:
    rng = random.Random(seed)
    return [[0.25 + 1.5 * rng.random() if positive else rng.uniform(-1.25, 1.25) for _ in range(cols)] for _ in range(rows)]


def _fwht64_fp64(vec: Sequence[float]) -> list[float]:
    n = len(vec)
    if n == 0 or (n % 64) != 0:
        raise ValueError(f"FWHT64 requires length multiple of 64, got {n}")
    out = [float(v) for v in vec]
    inv = 1.0 / 8.0
    for base in range(0, n, 64):
        blk = out[base : base + 64]
        step = 1
        while step < 64:
            for i in range(0, 64, step * 2):
                for j in range(step):
                    a, b = blk[i + j], blk[i + j + step]
                    blk[i + j], blk[i + j + step] = a + b, a - b
            step <<= 1
        out[base : base + 64] = [v * inv for v in blk]
    return out


def _rad_sign_at(lane: int, smask: int, wrow: int, neg: bool) -> float:
    bit = ((smask >> (lane & 63)) & 1) ^ ((wrow & (lane & 63)).bit_count() & 1)
    s = 1.0 if bit else -1.0
    return -s if neg else s


def _quant_nvfp4_idx(v: float) -> int:
    sign, av = (8 if v < 0.0 else 0), abs(v)
    return sign | ((av > 0.25) + (av >= 0.75) + (av > 1.25) + (av >= 1.75) + (av > 2.5) + (av >= 3.5) + (av > 5.0))


def _f32_to_bf16(v: float) -> float:
    b = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    return struct.unpack("<f", struct.pack("<I", ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000)))[0]


def _e8m0(sc: float) -> float:
    return 0.0 if sc <= 0.0 else math.ldexp(1.0, max(-126, min(127, math.ceil(math.log2(sc)))))


def _max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    assert len(a) == len(b)
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def _rms_err_ratio(ref: Sequence[float], est: Sequence[float]) -> float:
    num = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref, est)) / max(1, len(ref)))
    den = math.sqrt(sum(a * a for a in ref) / max(1, len(ref)))
    return num / max(den, 1e-12)


# ============================================================================
# 1. Pure-Python Executable IR Interpreters (CodecMicroIR & TileMonoidIR)
# ============================================================================


def eval_codec_micro_ir(
    prog: CodecMicroProgram,
    x: Sequence[float],
    *,
    gauge_scales: Sequence[float] | None = None,
    inverse: bool = False,
    encoded_bufs: dict[str, list[float]] | None = None,
) -> list[float]:
    """Execute ``CodecMicroProgram`` step-by-step in FP64 (zero numpy)."""
    n = len(x)
    cur = [float(v) for v in x]
    g_sc = list(gauge_scales) if gauge_scales is not None else [1.0] * n
    reg: dict[str, list[float]] = {"in": list(cur), "in_pair": list(cur)}
    scales: dict[str, list[float]] = {}
    q_meta: dict[str, tuple[int, int]] = {}
    ops = tuple(reversed(prog.ops)) if inverse else prog.ops

    def _quant(vec: list[float], atom: str, bsz: int, sfmt: str) -> tuple[list[float], list[float]]:
        b = max(1, bsz if bsz > 0 else len(vec))
        q_out, sc_out = [0.0] * len(vec), []
        for s in range(0, len(vec), b):
            blk = vec[s : s + b]
            amax = max((abs(v) for v in blk), default=0.0)
            if atom == "bf16":
                q_out[s : s + len(blk)] = [_f32_to_bf16(v) for v in blk]
                sc_out.append(1.0)
            elif atom == "fp4_e2m1":
                sc = max(amax / 6.0, 1e-12)
                q_out[s : s + len(blk)] = [_NVFP4_TABLE[_quant_nvfp4_idx(v / sc)] * sc for v in blk]
                sc_out.append(sc)
            elif atom == "fp8_e4m3":
                sc = _e8m0(max(amax / 448.0, 1e-12)) if "e8m0" in sfmt else max(amax / 448.0, 1e-12)
                q_out[s : s + len(blk)] = [max(-448.0, min(448.0, round((v / sc) * 8.0) / 8.0)) * sc for v in blk]
                sc_out.append(sc)
            else:
                qmax = 7.0 if "int4" in atom or "lut4" in atom else (31.0 if "int6" in atom else 127.0)
                sc = max(amax / qmax, 1e-12)
                q_out[s : s + len(blk)] = [max(-qmax, min(qmax, round(v / sc))) * sc for v in blk]
                sc_out.append(sc)
        return q_out, sc_out

    for op in ops:
        op_cls = type(op).__name__
        if isinstance(op, LoadBitsOp):
            if encoded_bufs is not None and op.buf_name in encoded_bufs:
                cur = list(encoded_bufs[op.buf_name])
            reg[op.out] = list(cur)
        elif op_cls in ("SubOp", "ResidualSubOp"):
            lhs_k = getattr(op, "lhs", getattr(op, "a", getattr(op, "src_a", "in_pair")))
            rhs_k = getattr(op, "rhs", getattr(op, "b", getattr(op, "src_b", "in_pair")))
            va, vb = reg.get(str(lhs_k), cur), reg.get(str(rhs_k), cur)
            cur = [va[i] - vb[i] for i in range(min(len(va), len(vb)))]
            reg[str(getattr(op, "out", getattr(op, "dst", "")))] = list(cur)
        elif op_cls == "SliceStratumOp":
            src = reg.get(str(getattr(op, "src", "in_pair")), cur)
            st = int(getattr(op, "col_start", getattr(op, "start", getattr(op, "offset", 0))))
            w = int(getattr(op, "col_width", getattr(op, "width", len(src) - st)))
            en = int(getattr(op, "end", st + w))
            cur = list(src[st:en])
            reg[str(getattr(op, "out", getattr(op, "dst", "")))] = list(cur)
        elif isinstance(op, DiagonalGaugeOp):
            src = reg.get(op.src, cur)
            inv_flag = op.inverse ^ inverse
            cur = [v / g_sc[i % len(g_sc)] if inv_flag else v * g_sc[i % len(g_sc)] for i, v in enumerate(src)]
            reg[op.out] = list(cur)
        elif isinstance(op, OrthoTransformOp):
            src = reg.get(op.src, cur)
            inv_flag = op.is_transposed ^ inverse
            if "fwht" in op.kind.lower() and (len(src) % 64) == 0:
                if op.rad_sign_mask:
                    tmp = [v * _rad_sign_at(i, op.rad_sign_mask, op.walsh_row, op.negate_sign_parity) for i, v in enumerate(src)] if (op.apply_pre_sign and not inverse) or (op.apply_post_sign and inverse) else src
                    y = _fwht64_fp64(tmp)
                    cur = [v * _rad_sign_at(i, op.rad_sign_mask, op.walsh_row, op.negate_sign_parity) for i, v in enumerate(y)] if (op.apply_post_sign and not inverse) or (op.apply_pre_sign and inverse) else y
                else:
                    cur = _fwht64_fp64(src)
            else:
                cur = list(src)
            reg[op.out] = list(cur)
        elif isinstance(op, (QuantEncodeOp, DequantAtomOp)):
            src = reg.get(op.src, cur)
            atom = getattr(op, "atom_kind", getattr(op, "atom", "bf16")).lower()
            bsz = int(getattr(op, "block_size", 64))
            sfmt = str(getattr(op, "scale_fmt", "")).lower()
            cur, sc = _quant(src, atom, bsz, sfmt)
            reg[op.out] = list(cur)
            if isinstance(op, QuantEncodeOp) and encoded_bufs is not None:
                encoded_bufs[op.out_buf] = list(cur)
            scales[op.out] = sc
            q_meta[op.out] = (bsz, len(cur))
        elif isinstance(op, ScaleApplyOp):
            reg[op.out] = list(reg.get(op.src, cur))
            cur = reg[op.out]
        elif isinstance(op, CombineStrataOp):
            parts = [reg.get(s, cur) for s in op.sources]
            if op.stratum_ranges:
                out_len = max((hi for _, hi in op.stratum_ranges), default=n)
                stitched = [0.0] * out_len
                for p, (lo, hi) in zip(parts, op.stratum_ranges):
                    seg = p if len(p) == (hi - lo) else p[lo:hi]
                    stitched[lo:hi] = seg[: hi - lo]
                cur = stitched
            elif op.op in ("add", "sum"):
                cur = [sum(p[i] for p in parts) for i in range(len(parts[0]))]
            else:
                cur = [v for p in parts for v in p][:n]
            reg[op.out] = list(cur)
    return cur


def eval_tile_monoid_ir(prog: Any, inputs: Mapping[str, Any]) -> Any:
    """Reference FP64 interpreter for ``TileMonoidProgram`` (gemm, rms_norm, pointwise, rope, affine_scan, streaming_softmax)."""
    meta = dict(prog.metadata)
    k = prog.kind
    if k in ("gemm", "contract"):
        a, b = inputs["A"], inputs["B"]
        tb = bool(meta.get("trans_b", True))
        ta = bool(meta.get("trans_a", False))
        m = len(a[0]) if ta else len(a)
        kk = len(a) if ta else len(a[0])
        n = len(b) if tb else len(b[0])
        return [[sum((a[t][i] if ta else a[i][t]) * (b[j][t] if tb else b[t][j]) for t in range(kk)) for j in range(n)] for i in range(m)]
    if k == "rms_norm":
        x, w, eps, goff = inputs["X"], inputs.get("W"), float(meta.get("eps", 1e-6)), bool(meta.get("gemma_offset", False))
        out = []
        for row in x:
            inv = 1.0 / math.sqrt(sum(v * v for v in row) / max(1, len(row)) + eps)
            out.append([v * inv * ((1.0 + w[j]) if (w is not None and goff) else (w[j] if w is not None else 1.0)) for j, v in enumerate(row)])
        return out
    if k == "pointwise":
        op = str(meta.get("op_kind", "add"))
        a, b = inputs["X"], inputs.get("Y")
        alpha = float(meta.get("alpha", 1.0))
        fn = {
            "add": lambda u, v: u + v, "sub": lambda u, v: u - v, "mul": lambda u, v: u * v,
            "scale": lambda u, _: u * alpha, "silu": lambda u, _: u / (1.0 + math.exp(-u)),
            "relu": lambda u, _: max(0.0, u), "tanh": lambda u, _: math.tanh(u),
        }.get(op, lambda u, _: u)
        return [[fn(a[i][j], b[i][j] if b is not None else 0.0) for j in range(len(a[i]))] for i in range(len(a))]
    if k == "affine_scan":
        aa, bb = inputs["A"], inputs["B"]
        rev = str(meta.get("scan_direction", "forward")) == "reverse"
        L, D = len(bb), len(bb[0])
        out = [[0.0] * D for _ in range(L)]
        order = range(L - 1, -1, -1) if rev else range(L)
        prev = [0.0] * D
        for t in order:
            at = aa[t] if isinstance(aa[t], Sequence) else [aa[t]] * D
            cur = [(at[j] if len(at) > 1 else at[0]) * prev[j] + bb[t][j] for j in range(D)]
            out[t] = prev = cur
        return out
    if k == "streaming_softmax":
        q, kk_m, vv = inputs["Q"], inputs["K"], inputs["V"]
        d = max(1, len(q[0]))
        sc = 1.0 / math.sqrt(d)
        out = []
        for qi in q:
            scores = [sum(a * b for a, b in zip(qi, kj)) * sc for kj in kk_m]
            mx = max(scores)
            ex = [math.exp(s - mx) for s in scores]
            den = sum(ex)
            out.append([sum((ex[j] / den) * vv[j][c] for j in range(len(vv))) for c in range(len(vv[0]))])
        return out
    raise ValueError(f"Unsupported TileMonoidProgram.kind={k!r}")


# ============================================================================
# 2. Oracle Suites (1..8)
# ============================================================================


@dataclass(frozen=True)
class OracleSuiteResult:
    name: str
    ok: bool
    checks: int
    elapsed_ms: float
    detail: str = ""


@dataclass(frozen=True)
class OracleReport:
    ok: bool
    suites: tuple[OracleSuiteResult, ...]
    total_ms: float


def check_abi_oracle(*, repo_root: Path | None = None) -> OracleSuiteResult:
    t0 = time.perf_counter()
    rep = verify_cross_language_abi(repo_root=repo_root)
    rep.raise_if_failed()
    return OracleSuiteResult("1_cross_language_abi", True, len(rep.checked_items), (time.perf_counter() - t0) * 1000.0, f"{len(rep.checked_items)} ABI suites verified")


def check_ir_interpreters_oracle() -> OracleSuiteResult:
    t0 = time.perf_counter()
    from .codec_algebra import (
        ATOM_FP4_E2M1, ATOM_FP8_E4M3, ATOM_INT4, ATOM_INT6, ATOM_INT8, ATOM_WIRE_BF16,
        RAD_FWHT64_BASIS, BlockSplitSum, BlockStratum, DiagonalGauge, OrthoWrap,
        RecurrentCarryCodec, ResidualCode, WireCodecExpr,
    )
    from .contract_ir import MixedTensorDomain, TensorAtom, TensorContract
    from .tile_monoid_ir import lift_affine_scan_to_tile_ir, lift_contract_to_tile_ir, lift_rms_norm_to_tile_ir

    checks = 0
    x = _det_vec(128, seed=11)
    g = _det_vec(128, seed=12, positive=True)
    for ex, tol in (
        (ATOM_WIRE_BF16, 1e-2), (ATOM_FP8_E4M3, 5e-2), (ATOM_INT8, 2e-2),
        (OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), 6e-2), (OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4), 0.25),
        (DiagonalGauge(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8), alpha=0.5), 3e-2),
        (WireCodecExpr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), link_gbs=29.5, latency_us=1.5), 6e-2),
        (ATOM_FP4_E2M1, 0.35),
    ):
        bufs: dict[str, list[float]] = {}
        enc_y = eval_codec_micro_ir(lower_codec_expr(ex, direction="encode"), x, gauge_scales=g, encoded_bufs=bufs)
        y = eval_codec_micro_ir(lower_codec_expr(ex, direction="decode"), enc_y, gauge_scales=g, encoded_bufs=bufs)
        assert _rms_err_ratio(x, y) < tol, f"CodecMicroIR error too large for {ex}: {_rms_err_ratio(x, y):.4f}"
        checks += 1

    # Issue #2: ResidualCode & RecurrentCarryCodec encode->decode roundtrip must recover x (NOT 2x!)
    x64 = _det_vec(64, seed=19)
    x64_2x = [2.0 * v for v in x64]
    for comb_ex, tol in (
        (ResidualCode(ATOM_INT4, ATOM_INT8), 0.05),
        (RecurrentCarryCodec(ATOM_WIRE_BF16, ATOM_INT8), 1e-2),
    ):
        cbufs: dict[str, list[float]] = {}
        enc_p = lower_codec_expr(comb_ex, direction="encode")
        dec_p = lower_codec_expr(comb_ex, direction="decode")
        enc_v = eval_codec_micro_ir(enc_p, x64, encoded_bufs=cbufs)
        rec_v = eval_codec_micro_ir(dec_p, enc_v, encoded_bufs=cbufs)
        err_x = _rms_err_ratio(x64, rec_v)
        err_2x = _rms_err_ratio(x64_2x, rec_v)
        assert err_x < tol and err_2x > 0.45, f"{type(comb_ex).__name__} roundtrip failed: err(x)={err_x:.4f}, err(2x)={err_2x:.4f}"
        checks += 1

    # Issue #3: BlockSplitSum encode->decode must slice each stratum cleanly
    bs_ex = BlockSplitSum(strata=(BlockStratum("hi", 16, ATOM_WIRE_BF16), BlockStratum("lo", 48, ATOM_INT4)), k_total=64)
    bs_bufs: dict[str, list[float]] = {}
    bs_enc_v = eval_codec_micro_ir(lower_codec_expr(bs_ex, direction="encode"), x64, encoded_bufs=bs_bufs)
    assert len(bs_bufs.get("s0_data", ())) == 16 and len(bs_bufs.get("s1_data", ())) == 48, f"BlockSplitSum did not slice strata: { {k: len(v) for k, v in bs_bufs.items()} }"
    bs_rec_v = eval_codec_micro_ir(lower_codec_expr(bs_ex, direction="decode"), bs_enc_v, encoded_bufs=bs_bufs)
    assert len(bs_rec_v) == 64 and _rms_err_ratio(x64[:16], bs_rec_v[:16]) < 1e-2 and _rms_err_ratio(x64[16:], bs_rec_v[16:]) < 0.25
    checks += 1
    a, b = _det_mat(4, 8, seed=21), _det_mat(6, 8, seed=22)
    gemm_p = lift_contract_to_tile_ir(TensorContract.from_matmul((4, 8), (6, 8), trans_a=False, trans_b=True, a_domain=MixedTensorDomain.uniform(8, TensorAtom.BF16), b_domain=MixedTensorDomain.uniform(8, TensorAtom.BF16)))
    assert len(eval_tile_monoid_ir(gemm_p, {"A": a, "B": b})) == 4
    rn_p = lift_rms_norm_to_tile_ir(4, 8, eps=1e-6)
    assert len(eval_tile_monoid_ir(rn_p, {"X": a, "W": _det_vec(8, seed=23, positive=True)})) == 4
    sc_p = lift_affine_scan_to_tile_ir(1, 6, 8, direction="forward")
    assert len(eval_tile_monoid_ir(sc_p, {"A": [[0.5] * 8 for _ in range(6)], "B": _det_mat(6, 8, seed=24)})) == 6
    checks += 3
    return OracleSuiteResult("2_ir_interpreters", True, checks, (time.perf_counter() - t0) * 1000.0, f"{checks} CodecMicroIR & TileMonoidIR checks verified")


def check_egraph_rewrite_soundness_oracle() -> OracleSuiteResult:
    t0 = time.perf_counter()
    from .bisim_rewrites import ENode, _fold_monoid_is_diag_gauge_homomorphic, _fold_monoid_is_fwht_homomorphic

    q, k, d_pos, a_diag = _det_vec(64, 101), _det_vec(64, 102), _det_vec(64, 401, positive=True), _det_vec(64, 402, positive=True)
    hq, hk = _fwht64_fp64(q), _fwht64_fp64(k)
    dot0 = sum(a * b for a, b in zip(q, k))
    assert abs(dot0 - sum(a * b for a, b in zip(hq, hk))) < 1e-12
    assert _max_abs_diff(q, _fwht64_fp64(hq)) < 1e-12
    assert abs(dot0 - sum((q[i] * d_pos[i]) * (k[i] / d_pos[i]) for i in range(64))) < 1e-12
    assert _max_abs_diff([d_pos[i] * (a_diag[i] * q[i] + k[i]) for i in range(64)], [a_diag[i] * (d_pos[i] * q[i]) + d_pos[i] * k[i] for i in range(64)]) < 1e-12
    assert _max_abs_diff(_fwht64_fp64([a_diag[i] * q[i] for i in range(64)]), [a_diag[i] * hq[i] for i in range(64)]) > 1e-2
    assert _max_abs_diff(_fwht64_fp64([max(q[i], k[i]) for i in range(64)]), [max(hq[i], hk[i]) for i in range(64)]) > 1e-2
    nd_c2d = ENode("fold_monoid", (0,), FoldMonoidPayload(MonoidKind.C2_AFFINE_SCAN, ScanGainMode.DIAG, block_scalar_gain=False))
    nd_max = ENode("fold_monoid", (0,), FoldMonoidPayload(MonoidKind.C0_MAX))
    assert not _fold_monoid_is_fwht_homomorphic(nd_c2d)[0] and _fold_monoid_is_diag_gauge_homomorphic(nd_c2d, DiagonalGaugePayload(positive=True))[0]
    assert not _fold_monoid_is_fwht_homomorphic(nd_max)[0] and not _fold_monoid_is_diag_gauge_homomorphic(nd_max, DiagonalGaugePayload(positive=False))[0]
    for fn in (lambda: check_c2_affine_scan(FWHT64_FRAME, gain_mode=ScanGainMode.DIAG), lambda: check_c0_order_monoid(FWHT64_FRAME, MonoidKind.C0_MAX), lambda: check_c0_order_monoid(AlgebraicFrame(IDENTITY_BASIS_TYPE, DiagGauge("neg", positive=False)), MonoidKind.C0_MAX)):
        try:
            fn()
            raise AssertionError("Expected BasisGaugeTypeError")
        except BasisGaugeTypeError:
            pass
    return OracleSuiteResult("3_egraph_rewrite_soundness", True, 6, (time.perf_counter() - t0) * 1000.0, "6 equational identities & counterexamples verified")


def check_adjoint_and_vjp_oracle() -> OracleSuiteResult:
    """Suite 4: Functorial involutions & symbolic ``tile_graph_ad.differentiate_mesh_ir_graph`` laws."""
    t0 = time.perf_counter()
    from .algebra import ALG_C2_INTERVAL
    from .codec_algebra import ATOM_FP4_E2M1, ATOM_INT8, ATOM_WIRE_BF16, DiagonalGauge, OrthoWrap, adjoint_codec_expr
    from .codec_algebra import RAD_FWHT64_BASIS
    from .hardware_model import M5_MAX_NODE, RTX_5090_NODE
    from .numerics_ir import (
        IRNode, IRValue, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_EW_ADD, MG_EW_SILU,
        MG_OP_ALLREDUCE, MG_OP_ELEMENTWISE, MG_OP_HEAD_NORM_ROPE, MG_OP_LINEAR,
        MG_OP_QUANT_MATERIALIZE, MG_OP_RECURRENT_CARRY_STEP, MG_OP_RMS_NORM, MeshIRGraph,
    )
    from .placement_ir import CollectiveKind, ReshardMorphism, adjoint_collective_op
    from .tile_graph_ad import differentiate_mesh_ir_graph
    from .tile_monoid_ir import WIRE_CODEC_BF16, Placement, TileTransferEdge, adjoint_tile_monoid_program, adjoint_tile_transfer_edge, lift_affine_scan_to_tile_ir

    checks = 0
    for ex in (ATOM_WIRE_BF16, OrthoWrap(RAD_FWHT64_BASIS, ATOM_FP4_E2M1), DiagonalGauge(ATOM_INT8, alpha=0.5)):
        assert adjoint_codec_expr(adjoint_codec_expr(ex)) == ex
        checks += 1
    for ck in (CollectiveKind.ALL_REDUCE, CollectiveKind.ALL_GATHER, CollectiveKind.REDUCE_SCATTER, CollectiveKind.ALL_TO_ALL):
        cm = ReshardMorphism(ck, axes=("tp",))
        c1 = adjoint_collective_op(cm)
        assert isinstance(c1, ReshardMorphism)
        c2 = adjoint_collective_op(c1)
        assert isinstance(c2, ReshardMorphism) and c2.kind == cm.kind
        checks += 1
    edge = TileTransferEdge("c2_e", Placement(0, 0), Placement(0, 1), 4, 64, wire_codec=WIRE_CODEC_BF16, alg_class=ALG_C2_INTERVAL, monoid_kind="c2_affine_scan", operand_order="peer_left")
    e1 = adjoint_tile_transfer_edge(edge)
    assert isinstance(e1, TileTransferEdge) and e1.operand_order == "local_left"
    e2 = adjoint_tile_transfer_edge(e1)
    assert isinstance(e2, TileTransferEdge) and e2.operand_order == "peer_left"
    p_c2 = lift_affine_scan_to_tile_ir(1, 8, 64, direction="forward")
    p_rev = adjoint_tile_monoid_program(p_c2)
    assert dict(p_rev.metadata).get("scan_direction") == "reverse"
    assert dict(adjoint_tile_monoid_program(p_rev).metadata).get("scan_direction") == "forward"
    checks += 2

    # Differentiate composite MeshIRGraph covering RMSNorm, Linear, SiLU, RoPE, FWHT64, C2 Scan, AllReduce + 2nd-order VJP
    vals = {
        "x": IRValue("x", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "nw": IRValue("nw", (64,), MG_DTYPE_BF16, 64 * 2, buf_kind=MG_BUF_WEIGHT),
        "w0": IRValue("w0", (64, 64), MG_DTYPE_BF16, 64 * 64 * 2, buf_kind=MG_BUF_WEIGHT),
        "a_sc": IRValue("a_sc", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "h0": IRValue("h0", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "h1": IRValue("h1", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "h2": IRValue("h2", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "h3": IRValue("h3", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "h4": IRValue("h4", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "h5": IRValue("h5", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "y": IRValue("y", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
    }
    nodes = [
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["x", None, "nw"], ["h0"], u=[16, 64, 0, 0, 0, 0, 0, 0], f=[1e-6, 0.0, 0.0, 0.0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h0", "w0"], ["h1"], u=[16, 64, 64, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["h1"], ["h2"], u=[16 * 64, MG_EW_SILU, 0, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_HEAD_NORM_ROPE, MG_DTYPE_BF16, ["h2"], ["h3"], u=[16, 1, 64, 0, 0, 0, 0, 0], attrs={"standalone_rope": True}),
        IRNode(MG_OP_QUANT_MATERIALIZE, MG_DTYPE_BF16, ["h3"], ["h4"], u=[16, 64, 0, 0, 0, 0, 0, 0], attrs={"op_kind": "fwht64"}),
        IRNode(MG_OP_RECURRENT_CARRY_STEP, MG_DTYPE_BF16, ["a_sc", "h4"], ["h5"], u=[16, 64, 1, 0, 0, 0, 0, 0], attrs={"affine_scan": True, "scan_gain_mode": "diag"}),
        IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, ["h5"], ["y"], u=[16 * 64, 16, 64, 0, 0, 0, 0, 0], attrs={"collective": "all_reduce", "world_size": 2}),
    ]
    res1 = differentiate_mesh_ir_graph(MeshIRGraph(nodes, vals), output_names=["y"])
    assert res1.fwd_node_count == 7 and res1.bwd_node_count >= 8
    assert all(k in res1.input_grads for k in ("x", "nw", "w0", "a_sc"))
    checks += 2
    # 2nd-order VJP over differentiated linear graph
    lin_g = MeshIRGraph([IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w0"], ["h1"], u=[16, 64, 64, 0, 0, 0, 0, 0])], {"x": vals["x"], "w0": vals["w0"], "h1": vals["h1"]})
    r1 = differentiate_mesh_ir_graph(lin_g, output_names=["h1"])
    r2 = differentiate_mesh_ir_graph(r1.fwd_bwd_graph, output_names=[r1.input_grads["x"], r1.input_grads["w0"]])
    assert r2.bwd_node_count >= 4 and "x" in r2.input_grads and "w0" in r2.input_grads
    checks += 2
    # WaveArenaIR rematerialization check
    rem_g = MeshIRGraph([
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["x", None, "nw"], ["h0"], u=[16, 64, 0, 0, 0, 0, 0, 0], f=[1e-6, 0.0, 0.0, 0.0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["h0"], ["h1"], u=[16 * 64, MG_EW_SILU, 0, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["h1", "x"], ["h2"], u=[16 * 64, MG_EW_ADD, 0, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h2", "w0"], ["y"], u=[16, 64, 64, 0, 0, 0, 0, 0]),
    ], {k: vals[k] for k in ("x", "nw", "w0", "h0", "h1", "h2", "y")})
    rem_res = differentiate_mesh_ir_graph(rem_g, output_names=["y"], node_arch=RTX_5090_NODE, memory_budget_bytes=4096)
    assert rem_res.fwd_node_count == 4 and rem_res.bwd_node_count >= 4
    checks += 1
    _ = M5_MAX_NODE
    return OracleSuiteResult("4_adjoint_and_vjp_laws", True, checks, (time.perf_counter() - t0) * 1000.0, f"{checks} functor involution + tile_graph_ad 1st/2nd-order VJP & remat checks verified")


def check_layout_morphism_oracle() -> OracleSuiteResult:
    t0 = time.perf_counter()
    from .sm120_jit_codegen import _make_smem_layout_morphism

    checks = 0
    for rows, cols, eb in ((16, 16, 2), (16, 32, 2), (16, 64, 2), (16, 128, 1), (16, 64, 4)):
        lm = _make_smem_layout_morphism(rows, cols, eb)
        seen = {lm.physical_byte_offset((r, c)) for r in range(rows) for c in range(cols)}
        assert len(seen) == rows * cols
        t2 = lm.transpose().transpose()
        assert all(lm.physical_byte_offset((r, c)) == t2.physical_byte_offset((r, c)) for r in range(min(rows, 4)) for c in range(min(cols, 8)))
        if (cols * eb) in (64, 128, 256) and lm.swizzle_bits >= 2:
            for c_off in range(0, cols, max(1, 16 // eb)):
                assert len({(lm.physical_byte_offset((r, c_off)) // 16) % 8 for r in range(8)}) == 8
        checks += 1
    return OracleSuiteResult("5_layout_morphism_bijectivity", True, checks, (time.perf_counter() - t0) * 1000.0, f"{checks} SRAM XOR-swizzle LayoutMorphisms verified")


def check_vreg_and_zero_numpy_oracle(*, repo_root: Path | None = None) -> OracleSuiteResult:
    t0 = time.perf_counter()
    from .sm120_isa import MemWidth, SchedCtrl, insn_exit, insn_fadd, insn_ldg_e
    from .sm120_moe_sass import build_moe_nvfp4_grouped_cubin

    checks = 0
    assert build_moe_nvfp4_grouped_cubin(fc1=True).launch_contract is not None
    checks += 1
    ld, bad = insn_ldg_e(4, 0, 4, width=MemWidth.B32), insn_fadd(8, 4, 4)
    ld.sched, bad.sched = SchedCtrl(stall=2, wr_bar=0, rd_bar=7, wait_mask=0), SchedCtrl(stall=1, wr_bar=7, rd_bar=7, wait_mask=0)
    try:
        verify_sasser_hazards([ld, bad, insn_exit()], name="oracle_bad_sb")
        raise AssertionError("Expected VRegVerificationError")
    except VRegVerificationError:
        checks += 1
    try:
        KernelLaunchContract("oracle_smem", required_block_dim=(256, 1, 1), min_smem_bytes=1024).validate_launch(block_dim=(256, 1, 1), smem_bytes=0)
        raise AssertionError("Expected KernelLaunchContractError")
    except KernelLaunchContractError:
        checks += 1
    root = repo_root or Path(__file__).resolve().parents[2]
    py_files = sorted((root / "compiler" / "mesh_compiler").rglob("*.py"))
    assert py_files
    for p in py_files:
        for nd in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(nd, ast.Import) and any(a.name == "numpy" or a.name.startswith("numpy.") for a in nd.names):
                raise AssertionError(f"Forbidden numpy import in {p.relative_to(root)}")
            if isinstance(nd, ast.ImportFrom) and ((nd.module or "") == "numpy" or (nd.module or "").startswith("numpy.")):
                raise AssertionError(f"Forbidden numpy from-import in {p.relative_to(root)}")
        checks += 1
    return OracleSuiteResult("6_vreg_sass_and_zero_numpy", True, checks, (time.perf_counter() - t0) * 1000.0, f"VReg/SASS + launch contract + {len(py_files)} zero-numpy AST checks")


def check_multi_isa_solver_dispatch_oracle() -> OracleSuiteResult:
    """Suite 7: Multi-ISA solver dispatch, CodecExpr parity, SolvedTileGraph & WaveArenaIR page table."""
    t0 = time.perf_counter()
    from .codec_algebra import ATOM_INT4, ATOM_INT6, ATOM_LUT4_16, ATOM_RVQ_27B, ATOM_WIRE_BF16, OrthoWrap, StreamLutCode
    from .codec_algebra import RAD_FWHT64_BASIS
    from .contract_ir import MixedTensorDomain, StratumSpec, TensorAtom, TensorContract
    from .graph_lowering_dp import compile_to_solved_tile_graph
    from .hardware_model import M5_MAX_NODE, RTX_5090_NODE
    from .numerics_ir import (
        IRNode, IRValue, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_EW_SILU, MG_OP_ELEMENTWISE,
        MG_OP_LINEAR, MG_OP_RECURRENT_CARRY_STEP, MG_OP_RMS_NORM, MeshIRGraph,
    )
    from .sm120_jit_codegen import lower_tile_monoid_to_sm120_cuda
    from .sm120_tc_jit import lower_tc_gemm_to_sm120_cuda, lower_tc_nvfp4_gemm_to_sm120_cuda
    from .solver_dispatch import EMITTERS, lower_solved_tile_graph, solve_and_lower
    from .tile_monoid_ir import ContractNode, LoweringISA, lift_affine_scan_to_tile_ir, lift_contract_to_tile_ir, pass_select_pareto_tile_plans
    from .wave_arena_ir import BufferLifetime, PersistentStatePort, ProgramPageTableEntry, pack_cooperative_page_table, pack_node_page_table

    checks = 0
    assert set(EMITTERS.keys()) == set(LoweringISA)
    checks += 1
    gemm = lambda m, wc=None: replace(lift_contract_to_tile_ir(TensorContract.from_matmul((m, 4096), (4096, 4096), trans_a=False, trans_b=True, a_domain=MixedTensorDomain.uniform(4096, TensorAtom.BF16), b_domain=MixedTensorDomain.uniform(4096, TensorAtom.BF16))), weight_codec=wc)
    for prog, node in ((gemm(2048), M5_MAX_NODE), (gemm(64), RTX_5090_NODE), (gemm(4096), RTX_5090_NODE), (lift_affine_scan_to_tile_ir(16, 2048, 256, is_block_scalar_gain=False), M5_MAX_NODE), (lift_affine_scan_to_tile_ir(32, 2048, 256, is_block_scalar_gain=False), RTX_5090_NODE)):
        assert pass_select_pareto_tile_plans(prog, node).selected_plan is not None
        checks += 1
    for wc in (StreamLutCode(bits_per_index=2), ATOM_LUT4_16, ATOM_RVQ_27B, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), ATOM_WIRE_BF16, ATOM_INT4):
        for node in (M5_MAX_NODE, RTX_5090_NODE):
            assert pass_select_pareto_tile_plans(gemm(64, wc), node).selected_plan is not None
            checks += 1
    art_sk = solve_and_lower(gemm(64), RTX_5090_NODE)
    assert len(art_sk.launch_contracts) >= 1
    checks += 1
    vals = {"x": IRValue("x", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2), "nw": IRValue("nw", (1024,), MG_DTYPE_BF16, 1024 * 2, buf_kind=MG_BUF_WEIGHT), "w1": IRValue("w1", (1024, 1024), MG_DTYPE_BF16, 1024 * 1024 * 2, buf_kind=MG_BUF_WEIGHT), "h0": IRValue("h0", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2), "out": IRValue("out", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2)}
    g = MeshIRGraph([IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["x", None, "nw"], ["h0"], u=[64, 1024, 0, 0, 0, 0, 0, 0], f=[1e-6, 0.0, 0.0, 0.0]), IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h0", "w1"], ["out"], u=[64, 1024, 1024, 0, 0, 0, 0, 0])], vals)
    for node in (M5_MAX_NODE, RTX_5090_NODE):
        sg = compile_to_solved_tile_graph(g, node)
        assert len(sg.ops) >= 2 and sg.total_arena_bytes > 0
        if node is RTX_5090_NODE:
            assert len(lower_solved_tile_graph(sg, node).artifacts) == len(sg.ops)
        checks += 1

    # Issue #2: MG_OP_RECURRENT_CARRY_STEP must lower to recurrent_carry (NOT c2_affine_scan)
    rc_vals = {
        "hb": IRValue("hb", (16, 128), MG_DTYPE_BF16, 16 * 128 * 2),
        "hcq": IRValue("hcq", (16, 128), MG_DTYPE_BF16, 16 * 128),
        "hcs": IRValue("hcs", (16, 2), MG_DTYPE_BF16, 16 * 2 * 2),
        "u": IRValue("u", (16, 128), MG_DTYPE_BF16, 16 * 128 * 2),
        "dec": IRValue("dec", (16, 128), MG_DTYPE_BF16, 16 * 128 * 2),
        "ob": IRValue("ob", (16, 128), MG_DTYPE_BF16, 16 * 128 * 2),
        "ocq": IRValue("ocq", (16, 128), MG_DTYPE_BF16, 16 * 128),
        "ocs": IRValue("ocs", (16, 2), MG_DTYPE_BF16, 16 * 2 * 2),
    }
    rc_g = MeshIRGraph([IRNode(MG_OP_RECURRENT_CARRY_STEP, MG_DTYPE_BF16, ["hb", "hcq", "hcs", "u", "dec"], ["ob", "ocq", "ocs"], u=[16, 128, 1, 0, 0, 0, 0, 0])], rc_vals)
    rc_sg = compile_to_solved_tile_graph(rc_g, RTX_5090_NODE)
    assert len(rc_sg.ops) == 1 and rc_sg.ops[0].op_kind == "recurrent_carry" and rc_sg.ops[0].op_kind != "c2_affine_scan", f"Expected recurrent_carry, got {rc_sg.ops[0].op_kind!r}"
    assert rc_sg.ops[0].tile_program is not None and rc_sg.ops[0].tile_program.kind == "recurrent_carry"
    rc_low = lower_solved_tile_graph(rc_sg, RTX_5090_NODE)
    assert rc_low.artifacts[0][1].cuda_sources[0].program_kind == "recurrent_carry"
    checks += 1

    # Issue #5: linear -> silu must fuse into 1 ContractNode with act='silu' epilogue
    fus_vals = {
        "x": IRValue("x", (128, 1024), MG_DTYPE_BF16, 128 * 1024 * 2),
        "w": IRValue("w", (1024, 1024), MG_DTYPE_BF16, 1024 * 1024 * 2, buf_kind=MG_BUF_WEIGHT),
        "h": IRValue("h", (128, 1024), MG_DTYPE_BF16, 128 * 1024 * 2),
        "y": IRValue("y", (128, 1024), MG_DTYPE_BF16, 128 * 1024 * 2),
    }
    fus_g = MeshIRGraph([
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w"], ["h"], u=[128, 1024, 1024, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["h"], ["y"], u=[128 * 1024, MG_EW_SILU, 0, 0, 0, 0, 0, 0]),
    ], fus_vals)
    fus_sg = compile_to_solved_tile_graph(fus_g, RTX_5090_NODE)
    assert len(fus_sg.ops) == 1, f"Expected linear->silu to fuse into 1 op, got {len(fus_sg.ops)}"
    fus_tp = fus_sg.ops[0].tile_program
    assert fus_tp is not None and any(isinstance(n, ContractNode) for n in fus_tp.fold.body)
    assert dict(fus_tp.epilogue.params).get("act") == "silu" or "silu" in fus_sg.ops[0].fused_epilogue_ops
    fus_low = lower_solved_tile_graph(fus_sg, RTX_5090_NODE)
    assert any("expf(-" in s.cuda_source for s in fus_low.artifacts[0][1].cuda_sources), "Fused silu missing from SM120 CUDA output"
    checks += 1

    # Issues #3 & #6: SM120 vectorized M-batched decode GEMV, NVFP4 m16n8k64, and multi-stratum BlockSplit TC GEMM
    dec_src = lower_tile_monoid_to_sm120_cuda(gemm(8))
    assert "uint4" in dec_src.cuda_source and dict(dec_src.tile_config).get("m_tile") == 8
    nv4_src = lower_tc_nvfp4_gemm_to_sm120_cuda(bm=64, bn=64, bk=128)
    assert "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3" in nv4_src.cuda_source
    ms_dom = MixedTensorDomain(strata=(StratumSpec(0, 64, TensorAtom.BF16, 0, "id", 0), StratumSpec(64, 192, TensorAtom.NVFP4_E2M1, 16, "id", 1)))
    ms_prog = lift_contract_to_tile_ir(TensorContract.from_matmul((64, 256), (64, 256), trans_a=False, trans_b=True, a_domain=ms_dom, b_domain=ms_dom))
    ms_src = lower_tc_gemm_to_sm120_cuda(ms_prog, bm=64, bn=64, bk=64)
    assert "multi_stratum" in ms_src.features and "mma_bf16_m16n8k16" in ms_src.cuda_source and "mma_nvfp4_e2m1_m16n8k64" in ms_src.cuda_source
    checks += 3
    port = PersistentStatePort("carry", "c_in", "c_out", 4096)
    e0 = ProgramPageTableEntry("p0", 0, (BufferLifetime("a", 8192, 0, 1),), persistent_ports=(port,))
    e1 = ProgramPageTableEntry("p1", 2, (BufferLifetime("b", 8192, 0, 1),), persistent_ports=(port,))
    cpt = pack_cooperative_page_table((e0, e1))
    npt = pack_node_page_table((e0, e1), memory_budget_bytes=1024 * 1024, weight_bytes=65536)
    assert cpt.compression_ratio >= 2.0 and cpt.persistent_offsets["carry"] == 0 and npt.fits_memory_budget
    checks += 1
    return OracleSuiteResult("7_multi_isa_solver_dispatch", True, checks, (time.perf_counter() - t0) * 1000.0, f"{len(EMITTERS)} LoweringISAs + {checks - 1} solver/page-table checks verified")


def check_architecture_lint_oracle(*, repo_root: Path | None = None) -> OracleSuiteResult:
    t0 = time.perf_counter()
    from .architecture_lint import run_architecture_lint

    rep = run_architecture_lint(repo_root=repo_root, strict_ratchets=False)
    if not rep.ok:
        msgs = "; ".join(f"{r.rule}({len(r.violations)}: {r.violations[0].path}:{r.violations[0].lineno} {r.violations[0].message})" for r in rep.failed_rules if r.violations)
        raise AssertionError(f"Architecture lint failed: {msgs}")
    return OracleSuiteResult("8_architecture_lint", True, len(rep.rules), (time.perf_counter() - t0) * 1000.0, f"{len(rep.rules)}/{len(rep.rules)} lint rules passed")


def run_ir_oracle(*, repo_root: Path | None = None) -> OracleReport:
    t0 = time.perf_counter()
    suites = (
        check_abi_oracle(repo_root=repo_root),
        check_ir_interpreters_oracle(),
        check_egraph_rewrite_soundness_oracle(),
        check_adjoint_and_vjp_oracle(),
        check_layout_morphism_oracle(),
        check_vreg_and_zero_numpy_oracle(repo_root=repo_root),
        check_multi_isa_solver_dispatch_oracle(),
        check_architecture_lint_oracle(repo_root=repo_root),
    )
    return OracleReport(all(s.ok for s in suites), suites, (time.perf_counter() - t0) * 1000.0)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-silicon IR & algebraic law oracle.")
    ap.add_argument("--repo-root", type=Path, default=None)
    rep = run_ir_oracle(repo_root=ap.parse_args(argv).repo_root)
    for s in rep.suites:
        print(f"[ir_oracle] {'OK' if s.ok else 'FAIL'}: {s.name} ({s.checks} checks, {s.elapsed_ms:.1f} ms) — {s.detail}")
    print(f"[ir_oracle] {'ALL SUITES PASSED' if rep.ok else 'FAILED'} ({len(rep.suites)} suites, {rep.total_ms:.1f} ms)")
    return 0 if rep.ok else 1


__all__ = [
    "OracleReport", "OracleSuiteResult", "check_abi_oracle", "check_adjoint_and_vjp_oracle",
    "check_architecture_lint_oracle", "check_egraph_rewrite_soundness_oracle", "check_ir_interpreters_oracle",
    "check_layout_morphism_oracle", "check_multi_isa_solver_dispatch_oracle", "check_vreg_and_zero_numpy_oracle",
    "eval_codec_micro_ir", "eval_tile_monoid_ir", "run_ir_oracle",
]

if __name__ == "__main__":
    raise SystemExit(main())
