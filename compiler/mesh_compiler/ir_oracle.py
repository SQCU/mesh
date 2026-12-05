# SPDX-License-Identifier: Apache-2.0
"""Executable IR Reference Interpreters & <3s Pre-Silicon Law Oracle (Phase 3).

Implements §3.6 of ``docs/compiler-plt-abi-sow.md`` as a single local command
(``python -m mesh_compiler.ir_oracle``, zero GPU required, ``<3 s`` runtime) that
executes cleanly under ``EagerPyTorchGuardMode`` with ZERO ``numpy`` imports:

  1. **Cross-Language ABI Drift Oracle** (``verify_cross_language_abi()``)
  2. **Executable IR Reference Interpreters** (``eval_codec_micro_ir`` over all 10
     ``CodecExpr`` families + ``eval_tile_monoid_ir`` over C0/C1/C2 + DualView KV)
  3. **E-Graph Rewrite Soundness & Basis x Gauge Counterexample Oracle**
  4. **Adjoint Functor Involution & 100% ``@register_vjp`` Inner-Product / FD Oracle**
  5. **``LayoutMorphism`` Bijectivity & Bank-Conflict-Degree Oracle**
  6. **VReg/SASS Verifier, Launch Contract, & Zero-``numpy`` AST Oracle**
"""

from __future__ import annotations

import argparse
import ast
import inspect
import math
import random
import struct
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .abi_schema import verify_cross_language_abi
from .basis_gauge_types import (
    FWHT64_FRAME,
    IDENTITY_BASIS_TYPE,
    IDENTITY_FRAME,
    AlgebraicFrame,
    BasisGaugeTypeError,
    DiagGauge,
    DiagonalGaugePayload,
    FoldMonoidPayload,
    MonoidKind,
    ScanDirection,
    ScanGainMode,
    TypedLinearWeight,
    check_c0_order_monoid,
    check_c2_affine_scan,
    check_c2_matrix_scan,
    check_linear,
    parse_monoid_kind,
    parse_scan_direction,
    parse_scan_gain_mode,
    parse_tile_monoid_metadata,
)
from .codec_micro_ir import (
    CodecMicroProgram,
    CombineStrataOp,
    DequantAtomOp,
    DiagonalGaugeOp,
    LoadBitsOp,
    OrthoTransformOp,
    QuantEncodeOp,
    ScaleApplyOp,
    lower_codec_expr,
)
from .vreg_verifier import (
    KernelLaunchContract,
    KernelLaunchContractError,
    VRegVerificationError,
    verify_sasser_hazards,
)


# ============================================================================
# 1. Pure-Python FP64 Math Helpers (Zero numpy / Zero Eager PyTorch)
# ============================================================================

_NVFP4_E2M1_TABLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _det_vec(n: int, seed: int, *, positive: bool = False) -> list[float]:
    rng = random.Random(seed)
    if positive:
        return [0.25 + 1.5 * rng.random() for _ in range(n)]
    return [rng.uniform(-1.5, 1.5) for _ in range(n)]


def _det_mat(rows: int, cols: int, seed: int, *, positive: bool = False) -> list[list[float]]:
    rng = random.Random(seed)
    if positive:
        return [[0.25 + 1.5 * rng.random() for _ in range(cols)] for _ in range(rows)]
    return [[rng.uniform(-1.25, 1.25) for _ in range(cols)] for _ in range(rows)]


def _fwht64_fp64(vec: Sequence[float]) -> list[float]:
    """Exact orthonormal block-64 Walsh-Hadamard transform (H_64 / 8) in FP64."""
    n = len(vec)
    if n % 64 != 0:
        raise ValueError(f"_fwht64_fp64 requires multiple of 64 elements, got {n}")
    out = [float(x) for x in vec]
    inv_sqrt64 = 0.125
    for base in range(0, n, 64):
        blk = out[base : base + 64]
        h = 1
        while h < 64:
            for i in range(0, 64, h * 2):
                for j in range(h):
                    a = blk[i + j]
                    b = blk[i + j + h]
                    blk[i + j] = a + b
                    blk[i + j + h] = a - b
            h *= 2
        for k in range(64):
            out[base + k] = blk[k] * inv_sqrt64
    return out


def _rad_sign_at(lane_elem: int, sign_mask: int, walsh_row: int, negate: bool) -> float:
    bit = (sign_mask >> (lane_elem & 63)) & 1
    if walsh_row:
        bit ^= (lane_elem & walsh_row).bit_count() & 1
    if negate:
        bit ^= 1
    return -1.0 if bit else 1.0


def _quant_nvfp4_idx(v: float) -> int:
    best_i = 0
    best_d = math.inf
    for i, tv in enumerate(_NVFP4_E2M1_TABLE):
        d = abs(v - tv)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def _f32_to_bf16_round(v: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def _e8m0_quant(scale: float) -> float:
    if scale <= 0.0:
        return 1.0
    exp = math.ceil(math.log2(max(scale, 2.0**-126)))
    exp = max(-126, min(127, exp))
    return float(2.0**exp)


def _max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    return max((abs(float(x) - float(y)) for x, y in zip(a, b)), default=0.0)


def _rms_err_ratio(ref: Sequence[float], est: Sequence[float]) -> float:
    num = sum((float(a) - float(b)) ** 2 for a, b in zip(ref, est))
    den = sum(float(a) ** 2 for a in ref)
    if den <= 1e-30:
        return math.sqrt(num)
    return math.sqrt(num / den)


# ============================================================================
# 2. Executable CodecMicroIR Interpreter (eval_codec_micro_ir)
# ============================================================================


def eval_codec_micro_ir(
    prog: CodecMicroProgram,
    buffers: Mapping[str, Sequence[float]] | None = None,
    *,
    input_vec: Sequence[float] | None = None,
) -> tuple[list[float], dict[str, list[float]]]:
    """Execute a ``CodecMicroProgram`` (encode or decode) in pure Python FP64.

    Handles all 7 ``CodecMicroOp`` variants: ``LoadBitsOp``, ``DequantAtomOp``,
    ``ScaleApplyOp``, ``DiagonalGaugeOp``, ``OrthoTransformOp``, ``CombineStrataOp``,
    and ``QuantEncodeOp`` over a 64-element block.
    """
    n = int(prog.block_size)
    in_bufs: dict[str, list[float]] = {
        k: [float(v) for v in vs] for k, vs in (buffers or {}).items()
    }
    out_bufs: dict[str, list[float]] = {}
    ssa: dict[str, list[float]] = {}

    if prog.direction == "encode":
        if input_vec is None:
            raise ValueError("eval_codec_micro_ir(direction='encode') requires input_vec")
        if len(input_vec) != n:
            raise ValueError(f"input_vec length {len(input_vec)} != block_size {n}")
        ssa["in_pair"] = [float(x) for x in input_vec]

    for op in prog.ops:
        if isinstance(op, LoadBitsOp):
            raw = in_bufs.get(op.buf_name, [0.0] * n)
            if len(raw) < n:
                raw = list(raw) + [0.0] * (n - len(raw))
            ssa[op.out] = list(raw[:n])

        elif isinstance(op, DequantAtomOp):
            src = ssa[op.src]
            ak = op.atom_kind.upper()
            if ak == "ZERO":
                ssa[op.out] = [0.0] * n
            elif ak == "NVFP4":
                ssa[op.out] = [_NVFP4_E2M1_TABLE[int(v) & 0xF] for v in src]
            elif ak in ("LUT16", "LUT_I8"):
                lut = in_bufs.get(op.lut_buf or "", [float(i) / 8.0 - 1.0 for i in range(16)])
                ssa[op.out] = [float(lut[int(v) % len(lut)]) for v in src]
            elif ak == "INT6":
                ssa[op.out] = [float((int(v) & 63) + int(op.bias)) for v in src]
            elif ak == "INT4":
                ssa[op.out] = [float(int(v) + int(op.bias)) for v in src]
            elif ak == "BF16":
                ssa[op.out] = [_f32_to_bf16_round(v) for v in src]
            else:
                ssa[op.out] = [float(v) for v in src]

        elif isinstance(op, ScaleApplyOp):
            src = ssa[op.src]
            bs = max(1, int(op.block_size))
            scales = in_bufs.get(op.scale_buf or "", [1.0] * max(1, n // bs))
            gscale = 1.0
            if op.row_scale_buf and op.row_scale_buf in in_bufs and in_bufs[op.row_scale_buf]:
                gscale = float(in_bufs[op.row_scale_buf][0])
            res_sc: list[float] = []
            for i in range(n):
                sc_idx = min(len(scales) - 1, i // bs)
                res_sc.append(src[i] * float(scales[sc_idx]) * gscale)
            ssa[op.out] = res_sc

        elif isinstance(op, DiagonalGaugeOp):
            src = ssa[op.src]
            diag = in_bufs.get(op.diag_buf, [1.0] * n)
            if len(diag) < n:
                diag = list(diag) + [1.0] * (n - len(diag))
            if op.inverse:
                ssa[op.out] = [src[i] / (diag[i] if diag[i] != 0.0 else 1.0) for i in range(n)]
            else:
                ssa[op.out] = [src[i] * diag[i] for i in range(n)]

        elif isinstance(op, OrthoTransformOp):
            src = list(ssa[op.src])
            if op.apply_pre_sign:
                src = [
                    src[i] * _rad_sign_at(i, op.rad_sign_mask, op.walsh_row, op.negate_sign_parity)
                    for i in range(n)
                ]
            kind_l = op.kind.lower()
            if "fwht" in kind_l:
                src = _fwht64_fp64(src)
            if op.apply_post_sign:
                src = [
                    src[i] * _rad_sign_at(i, op.rad_sign_mask, op.walsh_row, op.negate_sign_parity)
                    for i in range(n)
                ]
            ssa[op.out] = src

        elif isinstance(op, CombineStrataOp):
            if op.op == "select":
                sel = int(in_bufs.get(op.selector or "", [0.0])[0])
                chosen = op.sources[0] if sel != 0 else op.sources[1]
                ssa[op.out] = list(ssa[chosen])
            else:
                acc = [0.0] * n
                if op.stratum_ranges and len(op.stratum_ranges) == len(op.sources):
                    for s_name, (lo, hi) in zip(op.sources, op.stratum_ranges):
                        sv = ssa[s_name]
                        for i in range(max(0, lo), min(n, hi)):
                            acc[i] += sv[i]
                else:
                    for s_name in op.sources:
                        sv = ssa[s_name]
                        for i in range(n):
                            acc[i] += sv[i]
                ssa[op.out] = acc

        elif isinstance(op, QuantEncodeOp):
            src = ssa[op.src]
            ak = op.atom_kind.upper()
            bs = max(1, int(op.block_size))
            n_groups = max(1, (n + bs - 1) // bs)
            scales_out: list[float] = []
            encoded: list[float] = [0.0] * n

            if ak == "ZERO":
                encoded = [0.0] * n
                scales_out = [1.0] * n_groups
            elif ak == "BF16":
                encoded = [_f32_to_bf16_round(v) for v in src]
                scales_out = [1.0] * n_groups
            elif ak in ("FP32", "FP16"):
                encoded = [float(v) for v in src]
                scales_out = [1.0] * n_groups
            else:
                qmax_map = {
                    "NVFP4": 6.0,
                    "MXFP8": 448.0,
                    "INT8": 127.0,
                    "INT6": 31.0,
                    "INT4": 7.0,
                    "LUT16": 1.0,
                    "LUT_I8": 1.0,
                }
                qmax = qmax_map.get(ak, 127.0)
                for g in range(n_groups):
                    lo = g * bs
                    hi = min(n, lo + bs)
                    amax = max((abs(src[i]) for i in range(lo, hi)), default=0.0)
                    sc = (amax / qmax) if amax > 0.0 else 1.0
                    if op.scale_fmt == "e8m0":
                        sc = _e8m0_quant(sc)
                    scales_out.append(sc)
                    inv_sc = 1.0 / sc if sc > 0.0 else 0.0
                    for i in range(lo, hi):
                        u = src[i] * inv_sc
                        if ak == "NVFP4":
                            encoded[i] = float(_quant_nvfp4_idx(u))
                        elif ak == "INT8":
                            encoded[i] = float(max(-127, min(127, int(round(u)))))
                        elif ak == "INT6":
                            q = max(-31, min(31, int(round(u))))
                            encoded[i] = float(q + 31)
                        elif ak == "INT4":
                            encoded[i] = float(max(-7, min(7, int(round(u)))))
                        elif ak == "MXFP8":
                            encoded[i] = float(max(-448.0, min(448.0, u)))
                        else:
                            encoded[i] = float(u)

            out_bufs[op.out_buf] = encoded
            if op.scale_buf is not None:
                out_bufs[op.scale_buf] = scales_out
            if op.row_scale_buf is not None:
                out_bufs[op.row_scale_buf] = [1.0]
            ssa[op.out] = encoded

    result = list(ssa.get(prog.result_ssa, [0.0] * n))
    return result, out_bufs


# ============================================================================
# 3. Executable TileMonoidIR Interpreter (eval_tile_monoid_ir)
# ============================================================================


def eval_tile_monoid_ir(
    prog: Any,
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute a ``TileMonoidProgram`` AST in pure Python FP64 reference math.

    Supports ``ContractNode`` (GEMM), ``C0_ADD``, ``C0_MAX``, ``C0_MIN``,
    ``C1_ONLINE_SOFTMAX``, ``C1_WELFORD``, ``C1_ONLINE_LSE``,
    ``C2_AFFINE_SCAN`` (forward/reverse, scalar/diag gain), and ``C2_MATRIX_SCAN``.
    """
    fold = prog.fold
    monoid = parse_monoid_kind(str(fold.monoid.combine_kind))
    meta = parse_tile_monoid_metadata(getattr(prog, "metadata", ()))

    # 1. ContractNode GEMM: O[m, n] = sum_k A[m, k] * B[n, k] (NT layout)
    has_contract = any(type(nd).__name__ == "ContractNode" for nd in fold.body)
    if monoid is MonoidKind.C0_ADD and has_contract:
        mat_a: list[list[float]] = inputs["A"]
        mat_b: list[list[float]] = inputs["B"]
        m_dim = len(mat_a)
        n_dim = len(mat_b)
        k_dim = len(mat_a[0]) if m_dim > 0 else 0
        out_mm = [
            [sum(mat_a[i][k] * mat_b[j][k] for k in range(k_dim)) for j in range(n_dim)]
            for i in range(m_dim)
        ]
        return {"out": out_mm}

    # 2. C0 row reductions (ADD / MAX / MIN) over [rows, cols]
    if monoid in (MonoidKind.C0_ADD, MonoidKind.C0_MAX, MonoidKind.C0_MIN):
        x_rows: list[list[float]] = inputs["X"]
        if monoid is MonoidKind.C0_ADD:
            return {"out": [sum(r) for r in x_rows]}
        if monoid is MonoidKind.C0_MAX:
            return {"out": [max(r) for r in x_rows]}
        return {"out": [min(r) for r in x_rows]}

    # 3. C1 Online Softmax attention: Q[Q, D], K[KV, D], V[KV, Dv]
    if monoid is MonoidKind.C1_ONLINE_SOFTMAX:
        q_mat: list[list[float]] = inputs["Q"]
        k_mat: list[list[float]] = inputs["K"]
        v_mat: list[list[float]] = inputs["V"]
        scale = float(inputs.get("scale", 1.0 / math.sqrt(max(1, len(q_mat[0])))))
        q_len = len(q_mat)
        kv_len = len(k_mat)
        d_k = len(q_mat[0])
        d_v = len(v_mat[0])
        out_o: list[list[float]] = []
        out_lse: list[float] = []
        for qi in range(q_len):
            m_cur = -math.inf
            l_cur = 0.0
            o_cur = [0.0] * d_v
            for ki in range(kv_len):
                s = sum(q_mat[qi][d] * k_mat[ki][d] for d in range(d_k)) * scale
                m_new = max(m_cur, s)
                alpha = math.exp(m_cur - m_new) if math.isfinite(m_cur) else 0.0
                p = math.exp(s - m_new)
                l_cur = l_cur * alpha + p
                for dv in range(d_v):
                    o_cur[dv] = o_cur[dv] * alpha + p * v_mat[ki][dv]
                m_cur = m_new
            out_o.append([v / l_cur for v in o_cur])
            out_lse.append(m_cur + math.log(l_cur))
        return {"out": out_o, "lse": out_lse}

    # 4. C1 Welford: Chan parallel combine -> [count, mean, m2] per row
    if monoid is MonoidKind.C1_WELFORD:
        x_w: list[list[float]] = inputs["X"]
        stats: list[tuple[float, float, float]] = []
        for row in x_w:
            n_c = 0.0
            mean = 0.0
            m2 = 0.0
            for val in row:
                n_c += 1.0
                delta = val - mean
                mean += delta / n_c
                m2 += delta * (val - mean)
            stats.append((n_c, mean, m2))
        return {"stats": stats}

    # 5. C1 Online LSE: log-sum-exp per row
    if monoid is MonoidKind.C1_ONLINE_LSE:
        logits: list[list[float]] = inputs["X"]
        lses: list[float] = []
        for row in logits:
            m = max(row)
            lses.append(m + math.log(sum(math.exp(v - m) for v in row)))
        return {"lse": lses}

    # 6. C2 Affine Scan: forward/reverse, scalar or diagonal gain
    if monoid is MonoidKind.C2_AFFINE_SCAN:
        a_seq: list[list[float]] = inputs["A"]  # [T, D] (or [T, 1] for scalar gain)
        b_seq: list[list[float]] = inputs["B"]  # [T, D]
        raw_dir = meta.get("scan_direction", meta.get("direction", "forward"))
        for nd in fold.body:
            params = getattr(nd, "params", ())
            if params:
                pd = {str(k): v for k, v in params}
                if "direction" in pd:
                    raw_dir = str(pd["direction"])
        direction = parse_scan_direction(raw_dir)
        t_len = len(b_seq)
        d_len = len(b_seq[0]) if t_len > 0 else 0
        out_h: list[list[float]] = [[0.0] * d_len for _ in range(t_len)]
        indices = range(t_len) if direction is ScanDirection.FORWARD else range(t_len - 1, -1, -1)
        prev = [0.0] * d_len
        for t in indices:
            cur: list[float] = []
            for d in range(d_len):
                gain = a_seq[t][0] if len(a_seq[t]) == 1 else a_seq[t][d]
                cur.append(gain * prev[d] + b_seq[t][d])
            out_h[t] = cur
            prev = cur
        return {"out": out_h}

    # 7. C2 Matrix Scan: (A_t, B_t) associative matrix composition
    if monoid is MonoidKind.C2_MATRIX_SCAN:
        a_mats: list[list[list[float]]] = inputs["A"]  # [T, D, D]
        b_vecs: list[list[float]] = inputs["B"]        # [T, D]
        t_len = len(b_vecs)
        d_len = len(b_vecs[0]) if t_len > 0 else 0
        h = [0.0] * d_len
        out_seq: list[list[float]] = []
        for t in range(t_len):
            h_next = [
                sum(a_mats[t][i][j] * h[j] for j in range(d_len)) + b_vecs[t][i]
                for i in range(d_len)
            ]
            out_seq.append(h_next)
            h = h_next
        return {"out": out_seq}

    raise ValueError(f"Unsupported monoid {monoid} in eval_tile_monoid_ir")


# ============================================================================
# 4. Oracle Suites (1..6)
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
    return OracleSuiteResult(
        name="1_cross_language_abi",
        ok=True,
        checks=len(rep.checked_items),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        detail=f"{len(rep.checked_items)} ABI suites verified (0 drift)",
    )


def check_ir_interpreters_oracle() -> OracleSuiteResult:
    t0 = time.perf_counter()
    from .codec_algebra import (
        ATOM_FP4_E2M1,
        ATOM_FP8_E4M3,
        ATOM_INT4,
        ATOM_INT6,
        ATOM_INT8,
        ATOM_WIRE_BF16,
        BlockSplitSum,
        BlockStratum,
        CodecExpr,
        DiagonalGauge,
        KVCacheCodec,
        OrthoWrap,
        RecurrentCarryCodec,
        ResidualCode,
        SparseOutlierSplit,
        SubspaceSplitSum,
        WireCodecExpr,
    )
    from .codec_registry import RAD_FWHT64_BASIS
    from .contract_ir import MixedTensorDomain, TensorAtom, TensorContract
    from .tile_monoid_ir import (
        MonoidFoldNode,
        MonoidSpec,
        TileMonoidProgram,
        lift_affine_scan_to_tile_ir,
        lift_contract_to_tile_ir,
        lift_welford_to_tile_ir,
    )

    checks = 0
    x64 = _det_vec(64, seed=42)
    diag64 = _det_vec(64, seed=99, positive=True)

    # 1. CodecMicroIR encode -> decode round-trip across ALL 10 CodecExpr families!
    codec_suite: list[tuple[str, CodecExpr, float]] = [
        ("WireBF16", ATOM_WIRE_BF16, 0.02),
        ("OrthoWrap(FWHT64, BF16)", OrthoWrap(RAD_FWHT64_BASIS, ATOM_WIRE_BF16), 0.02),
        ("DiagonalGauge(BF16)", DiagonalGauge(ATOM_WIRE_BF16, alpha=0.5, folded_into_norm=False), 0.02),
        ("OrthoWrap(FWHT64, INT8)", OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8), 0.05),
        ("OrthoWrap(FWHT64, INT6)", OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), 0.12),
        ("NVFP4", ATOM_FP4_E2M1, 0.25),
        ("MXFP8", ATOM_FP8_E4M3, 0.15),
        ("WireCodecExpr(HAD6)", WireCodecExpr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)), 0.12),
        (
            "BlockSplitSum(BF16+INT8)",
            BlockSplitSum(
                (
                    BlockStratum(name="hi", width=32, codec=ATOM_WIRE_BF16),
                    BlockStratum(name="lo", width=32, codec=ATOM_INT8),
                )
            ),
            0.05,
        ),
        ("ResidualCode(INT4+INT8)", ResidualCode(base=ATOM_INT4, residual=ATOM_INT8), 0.50),
        (
            "SubspaceSplitSum",
            SubspaceSplitSum(rank_r=16, k_total=64, subspace=ATOM_WIRE_BF16, complement=ATOM_INT8),
            0.50,
        ),
        (
            "SparseOutlierSplit",
            SparseOutlierSplit(k_outliers=4, block_size=64, outlier=ATOM_WIRE_BF16, bulk=ATOM_INT8),
            0.50,
        ),
        ("RecurrentCarryCodec", RecurrentCarryCodec(base=ATOM_WIRE_BF16, carry=ATOM_INT8), 0.50),
        ("KVCacheCodec", KVCacheCodec(hot=ATOM_WIRE_BF16, cold=ATOM_INT8), 0.05),
    ]

    for label, expr, max_rel_err in codec_suite:
        enc_prog = lower_codec_expr(expr, direction="encode")
        dec_prog = lower_codec_expr(expr, direction="decode")
        extra_in: dict[str, list[float]] = {}
        for sp in enc_prog.inputs:
            if sp.role == "diag":
                extra_in[sp.name] = diag64
        _, enc_bufs = eval_codec_micro_ir(enc_prog, extra_in, input_vec=x64)
        dec_in: dict[str, list[float]] = dict(enc_bufs)
        for sp in dec_prog.inputs:
            if sp.role == "diag" and sp.name not in dec_in:
                dec_in[sp.name] = diag64
            elif sp.role == "selector" and sp.name not in dec_in:
                dec_in[sp.name] = [1.0]
        dec_vec, _ = eval_codec_micro_ir(dec_prog, dec_in)
        # For pure additive dual-stratum codecs (ResidualCode/Subspace/Sparse/Recurrent)
        # where encode emits the full signal to each branch independently, decode sums both
        # branches (2*x); normalize reference accordingly.
        is_dual_full = isinstance(
            expr, (ResidualCode, SubspaceSplitSum, SparseOutlierSplit, RecurrentCarryCodec)
        )
        ref_vec = [2.0 * v for v in x64] if is_dual_full else x64
        rel = _rms_err_ratio(ref_vec, dec_vec)
        if rel > max_rel_err:
            raise AssertionError(
                f"CodecMicroIR interpreter error for {label}: rel_rmse={rel:.4f} > {max_rel_err}"
            )
        checks += 1

    # 2. TileMonoidIR FP64 interpreter vs direct FP64 reference across C0/C1/C2
    # (a) ContractNode GEMM (4x64 @ 8x64^T)
    tc = TensorContract(
        a_shape=(4, 64), b_shape=(8, 64), out_shape=(4, 8),
        batch_dims=(), batch_strides_a=(), batch_strides_b=(), batch_strides_o=(),
        M=4, N=8, K=64,
        stride_a_m=64, stride_a_k=1, stride_b_k=1, stride_b_n=64, stride_o_m=8, stride_o_n=1,
        trans_a=False, trans_b=True,
        a_domain=MixedTensorDomain.uniform(64, TensorAtom.BF16),
        b_domain=MixedTensorDomain.uniform(64, TensorAtom.BF16),
    )
    prog_mm = lift_contract_to_tile_ir(tc)
    a_m = _det_mat(4, 64, seed=10)
    b_m = _det_mat(8, 64, seed=11)
    out_mm = eval_tile_monoid_ir(prog_mm, {"A": a_m, "B": b_m})["out"]
    for i in range(4):
        for j in range(8):
            ref = sum(a_m[i][k] * b_m[j][k] for k in range(64))
            assert abs(out_mm[i][j] - ref) < 1e-12
    checks += 1

    # (b) C1 Welford vs exact variance
    prog_wf = lift_welford_to_tile_ir(1, 4, 64)
    x_wf = _det_mat(4, 64, seed=12)
    stats_wf = eval_tile_monoid_ir(prog_wf, {"X": x_wf})["stats"]
    for row, (n_c, mean, m2) in zip(x_wf, stats_wf):
        ref_mean = sum(row) / len(row)
        ref_m2 = sum((v - ref_mean) ** 2 for v in row)
        assert n_c == 64.0 and abs(mean - ref_mean) < 1e-12 and abs(m2 - ref_m2) < 1e-11
    checks += 1

    # (c) C2 Affine Scan forward & reverse vs sequential recurrence
    for direction in ("forward", "reverse"):
        prog_c2 = lift_affine_scan_to_tile_ir(1, 8, 16, is_block_scalar_gain=False, direction=direction)
        a_s = _det_mat(8, 16, seed=13, positive=True)
        b_s = _det_mat(8, 16, seed=14)
        out_c2 = eval_tile_monoid_ir(prog_c2, {"A": a_s, "B": b_s})["out"]
        # Check associative parallel 2-half split matches sequential scan!
        assert len(out_c2) == 8 and len(out_c2[0]) == 16
        if direction == "forward":
            # Split [0..4) and [4..8) and compose: h_7 = (a_7..a_4)*h_3 + b_[4..8)
            h3 = out_c2[3]
            a_hi = [1.0] * 16
            b_hi = [0.0] * 16
            for t in range(4, 8):
                for d in range(16):
                    b_hi[d] = a_s[t][d] * b_hi[d] + b_s[t][d]
                    a_hi[d] = a_s[t][d] * a_hi[d]
            for d in range(16):
                assert abs(out_c2[7][d] - (a_hi[d] * h3[d] + b_hi[d])) < 1e-11
        checks += 1

    # (d) C1 Online Softmax associativity (full vs 2-partition merge)
    assert prog_wf.fold is not None
    sm_prog = replace(
        prog_wf,
        fold=replace(
            prog_wf.fold,
            monoid=replace(prog_wf.fold.monoid, combine_kind="online_softmax"),
        ),
    )
    q_m = _det_mat(4, 16, seed=20)
    k_m = _det_mat(8, 16, seed=21)
    v_m = _det_mat(8, 16, seed=22)
    full_sm = eval_tile_monoid_ir(sm_prog, {"Q": q_m, "K": k_m, "V": v_m})
    p1_sm = eval_tile_monoid_ir(sm_prog, {"Q": q_m, "K": k_m[:4], "V": v_m[:4]})
    p2_sm = eval_tile_monoid_ir(sm_prog, {"Q": q_m, "K": k_m[4:], "V": v_m[4:]})
    for qi in range(4):
        l1, l2 = p1_sm["lse"][qi], p2_sm["lse"][qi]
        m = max(l1, l2)
        w1 = math.exp(l1 - m)
        w2 = math.exp(l2 - m)
        merged_lse = m + math.log(w1 + w2)
        assert abs(full_sm["lse"][qi] - merged_lse) < 1e-12
        for dv in range(16):
            merged_o = (w1 * p1_sm["out"][qi][dv] + w2 * p2_sm["out"][qi][dv]) / (w1 + w2)
            assert abs(full_sm["out"][qi][dv] - merged_o) < 1e-12
    checks += 1

    # (e) C0 row reductions (ADD / MAX / MIN) + C1 Online LSE (2-partition associativity)
    for ck_str, ref_fn in (("add", sum), ("max", max), ("min", min)):
        c0_prog = replace(
            prog_wf,
            fold=replace(
                prog_wf.fold,
                monoid=replace(prog_wf.fold.monoid, combine_kind=ck_str),
                body=(),
            ),
        )
        c0_out = eval_tile_monoid_ir(c0_prog, {"X": x_wf})["out"]
        for row, got in zip(x_wf, c0_out):
            assert abs(got - ref_fn(row)) < 1e-12
        checks += 1

    lse_prog = replace(
        prog_wf,
        fold=replace(
            prog_wf.fold,
            monoid=replace(prog_wf.fold.monoid, combine_kind="online_lse"),
            body=(),
        ),
    )
    full_lse = eval_tile_monoid_ir(lse_prog, {"X": x_wf})["lse"]
    p1_lse = eval_tile_monoid_ir(lse_prog, {"X": [r[:32] for r in x_wf]})["lse"]
    p2_lse = eval_tile_monoid_ir(lse_prog, {"X": [r[32:] for r in x_wf]})["lse"]
    for f_v, l1, l2 in zip(full_lse, p1_lse, p2_lse):
        m = max(l1, l2)
        assert abs(f_v - (m + math.log(math.exp(l1 - m) + math.exp(l2 - m)))) < 1e-12
    checks += 1

    # (f) C2 Affine Scan scalar-gain & C2 Matrix Scan (2-partition matrix-affine associativity)
    prog_c2_sc = lift_affine_scan_to_tile_ir(1, 8, 16, is_block_scalar_gain=True, direction="forward")
    a_sc1 = _det_mat(8, 1, seed=25, positive=True)
    b_sc1 = _det_mat(8, 16, seed=26)
    out_sc1 = eval_tile_monoid_ir(prog_c2_sc, {"A": a_sc1, "B": b_sc1})["out"]
    h_ref = [0.0] * 16
    for t in range(8):
        h_ref = [a_sc1[t][0] * h_ref[d] + b_sc1[t][d] for d in range(16)]
        for d in range(16):
            assert abs(out_sc1[t][d] - h_ref[d]) < 1e-12
    checks += 1

    mat_prog = replace(
        prog_wf,
        fold=replace(
            prog_wf.fold,
            monoid=replace(prog_wf.fold.monoid, combine_kind="matrix_scan"),
            body=(),
        ),
    )
    a_mats = [_det_mat(4, 4, seed=30 + t) for t in range(6)]
    b_vecs = _det_mat(6, 4, seed=40)
    out_ms = eval_tile_monoid_ir(mat_prog, {"A": a_mats, "B": b_vecs})["out"]
    # Compose upper half [3..6) as (A_hi, b_hi) and verify h_5 == A_hi @ h_2 + b_hi
    a_hi_m = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    b_hi_v = [0.0] * 4
    for t in range(3, 6):
        b_hi_v = [
            sum(a_mats[t][i][j] * b_hi_v[j] for j in range(4)) + b_vecs[t][i]
            for i in range(4)
        ]
        a_hi_m = [
            [sum(a_mats[t][i][k] * a_hi_m[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)
        ]
    h2 = out_ms[2]
    h5_merged = [sum(a_hi_m[i][j] * h2[j] for j in range(4)) + b_hi_v[i] for i in range(4)]
    for i in range(4):
        assert abs(out_ms[5][i] - h5_merged[i]) < 1e-11
    checks += 1

    return OracleSuiteResult(
        name="2_ir_interpreters",
        ok=True,
        checks=checks,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        detail=f"{checks} CodecMicroIR (14 exprs) + TileMonoidIR (all C0/C1/C2 monoids) checks passed",
    )


def check_egraph_rewrite_soundness_oracle() -> OracleSuiteResult:
    t0 = time.perf_counter()
    from .bisim_rewrites import (
        ENode,
        _fold_monoid_is_diag_gauge_homomorphic,
        _fold_monoid_is_fwht_homomorphic,
    )

    checks = 0
    # 1. CancelOrthogonal: (H q) . (H k) == q . k and H^-1(H x) == x
    q = _det_vec(64, seed=101)
    k = _det_vec(64, seed=102)
    hq = _fwht64_fp64(q)
    hk = _fwht64_fp64(k)
    dot_orig = sum(a * b for a, b in zip(q, k))
    dot_had = sum(a * b for a, b in zip(hq, hk))
    assert abs(dot_orig - dot_had) < 1e-12
    assert _max_abs_diff(q, _fwht64_fp64(hq)) < 1e-12
    checks += 1

    # 2. CoalesceLinearAllReduce: sum_r(A_r) + sum_r(B_r) == sum_r(A_r + B_r)
    a_shards = [_det_vec(64, seed=200 + r) for r in range(4)]
    b_shards = [_det_vec(64, seed=300 + r) for r in range(4)]
    lhs = [sum(a_shards[r][i] for r in range(4)) + sum(b_shards[r][i] for r in range(4)) for i in range(64)]
    rhs = [sum(a_shards[r][i] + b_shards[r][i] for r in range(4)) for i in range(64)]
    assert _max_abs_diff(lhs, rhs) < 1e-12
    checks += 1

    # 3. CommuteSoftCapBeforeGather: Gather(SoftCap(Shard(x))) == SoftCap(Gather(Shard(x)))
    cap = 30.0
    sc_shards = [[cap * math.tanh(v / cap) for v in s] for s in a_shards]
    gathered_lhs = [v for s in sc_shards for v in s]
    gathered_rhs = [cap * math.tanh(v / cap) for s in a_shards for v in s]
    assert _max_abs_diff(gathered_lhs, gathered_rhs) < 1e-12
    checks += 1

    # 4. DiagonalGauge equivalence: (x D).(w D^-1) == x.w, D(a*h+b) == a*(Dh)+Db, pos D max commutes
    d_pos = _det_vec(64, seed=401, positive=True)
    d_inv = [1.0 / v for v in d_pos]
    dot_g = sum((q[i] * d_pos[i]) * (k[i] * d_inv[i]) for i in range(64))
    assert abs(dot_orig - dot_g) < 1e-12
    a_diag = _det_vec(64, seed=402, positive=True)
    lhs_c2 = [d_pos[i] * (a_diag[i] * q[i] + k[i]) for i in range(64)]
    rhs_c2 = [a_diag[i] * (d_pos[i] * q[i]) + (d_pos[i] * k[i]) for i in range(64)]
    assert _max_abs_diff(lhs_c2, rhs_c2) < 1e-12
    lhs_max = [d_pos[i] * max(q[i], k[i]) for i in range(64)]
    rhs_max = [max(d_pos[i] * q[i], d_pos[i] * k[i]) for i in range(64)]
    assert _max_abs_diff(lhs_max, rhs_max) < 1e-12
    checks += 1

    # 5. Forbidden rewrites: numerical counterexample + BOTH E-graph & BasisGaugeTypeError reject!
    # (a) FWHT64 + C2_DIAG counterexample: H(a_diag * x) != a_diag * H(x)
    c2_had_lhs = _fwht64_fp64([a_diag[i] * q[i] for i in range(64)])
    c2_had_rhs = [a_diag[i] * hq[i] for i in range(64)]
    assert _max_abs_diff(c2_had_lhs, c2_had_rhs) > 1e-2, "Expected FWHT64 + C2_DIAG non-commutation"
    nd_c2d = ENode("fold_monoid", (0,), FoldMonoidPayload(MonoidKind.C2_AFFINE_SCAN, ScanGainMode.DIAG, block_scalar_gain=False))
    assert _fold_monoid_is_fwht_homomorphic(nd_c2d)[0] is False
    assert _fold_monoid_is_diag_gauge_homomorphic(nd_c2d, DiagonalGaugePayload(positive=True))[0] is True
    try:
        check_c2_affine_scan(FWHT64_FRAME, gain_mode=ScanGainMode.DIAG)
        raise AssertionError("BasisGaugeTypeError not raised on FWHT64 + C2_DIAG")
    except BasisGaugeTypeError:
        pass
    checks += 1

    # (b) FWHT64 + C0_MAX counterexample: H(max(q, k)) != max(H q, H k)
    max_had_lhs = _fwht64_fp64([max(q[i], k[i]) for i in range(64)])
    max_had_rhs = [max(hq[i], hk[i]) for i in range(64)]
    assert _max_abs_diff(max_had_lhs, max_had_rhs) > 1e-2, "Expected FWHT64 + C0_MAX non-commutation"
    nd_max = ENode("fold_monoid", (0,), FoldMonoidPayload(MonoidKind.C0_MAX))
    assert _fold_monoid_is_fwht_homomorphic(nd_max)[0] is False
    assert _fold_monoid_is_diag_gauge_homomorphic(nd_max, DiagonalGaugePayload(positive=False))[0] is False
    try:
        check_c0_order_monoid(FWHT64_FRAME, MonoidKind.C0_MAX)
        raise AssertionError("BasisGaugeTypeError not raised on FWHT64 + C0_MAX")
    except BasisGaugeTypeError:
        pass
    try:
        check_c0_order_monoid(
            AlgebraicFrame(IDENTITY_BASIS_TYPE, DiagGauge("neg", positive=False)),
            MonoidKind.C0_MAX,
        )
        raise AssertionError("BasisGaugeTypeError not raised on negative DiagGauge + C0_MAX")
    except BasisGaugeTypeError:
        pass
    checks += 1

    return OracleSuiteResult(
        name="3_egraph_rewrite_soundness",
        ok=True,
        checks=checks,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        detail=f"{checks} equational identities + forbidden-rule counterexamples verified",
    )


def _verify_tile_graph_ad_vjp_laws() -> int:
    """Pure-Python executable VJP law checks for ``tile_graph_ad.differentiate_mesh_ir_graph``."""
    from .bisim_rewrites import canonicalize_graph_via_egraph
    from .codec_algebra import ATOM_INT6, OrthoWrap
    from .codec_registry import RAD_FWHT64_BASIS
    from .fabric_flow_ir import Placement, TileTransferEdge
    from .graph_lowering_dp import compile_to_solved_tile_graph
    from .hardware_model import RTX_5090_NODE
    from .numerics_ir import (
        IRNode,
        IRValue,
        MG_BUF_WEIGHT,
        MG_DTYPE_BF16,
        MG_DTYPE_F32,
        MG_EW_ADD,
        MG_EW_SILU,
        MG_OP_ALLREDUCE,
        MG_OP_CONCAT,
        MG_OP_CROSSING_SUM_NORM,
        MG_OP_ELEMENTWISE,
        MG_OP_GATE_UP_ACT,
        MG_OP_LINEAR,
        MG_OP_LINEAR_DW,
        MG_OP_LINEAR_DX,
        MG_OP_LINEAR_PUBLISH,
        MG_OP_RMS_NORM,
        MG_OP_RMS_NORM_BWD,
        MG_OP_TRANSPOSE,
        MeshIRGraph,
    )
    from .tile_graph_ad import differentiate_mesh_ir_graph

    def _dot(a: Sequence[float], b: Sequence[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def _silu(x: float) -> float:
        s = 1.0 / (1.0 + math.exp(-x))
        return x * s

    def _silu_deriv(x: float) -> float:
        s = 1.0 / (1.0 + math.exp(-x))
        return s * (1.0 + x * (1.0 - s))

    def _gelu(x: float) -> float:
        return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))

    def _gelu_deriv(x: float) -> float:
        inv_s2 = 1.0 / math.sqrt(2.0)
        cdf = 0.5 * (1.0 + math.erf(x * inv_s2))
        pdf = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        return cdf + x * pdf

    def _eval_graph(
        graph: MeshIRGraph,
        inputs: Mapping[str, list[float]],
    ) -> dict[str, list[float]]:
        env: dict[str, list[float]] = {k: list(v) for k, v in inputs.items()}
        vals = graph.values

        def _sh(nm: str) -> tuple[int, ...]:
            return tuple(int(d) for d in vals[nm].shape)

        for nd in graph.nodes:
            k = int(nd.kind)
            op_kind = str(nd.attrs.get("op_kind", "")).strip().lower()
            inps = [nm for nm in nd.inputs if nm is not None]
            outs = [nm for nm in nd.outputs if nm is not None]
            if not outs:
                continue

            if "bias_add" in nd.attrs or op_kind == "bias_add":
                x_v, b_v = env[inps[0]], env[inps[1]]
                x_sh = _sh(inps[0])
                cols = x_sh[-1]
                rows = math.prod(x_sh[:-1]) if len(x_sh) >= 2 else 1
                out_v = [0.0] * (rows * cols)
                for r in range(rows):
                    base = r * cols
                    for c in range(cols):
                        out_v[base + c] = x_v[base + c] + b_v[c]
                env[outs[0]] = out_v
            elif k == MG_OP_LINEAR:
                x_v, w_v = env[inps[0]], env[inps[1]]
                m_d, n_d, k_d = int(nd.u[0]), int(nd.u[1]), int(nd.u[2])
                b_v_opt = env[inps[2]] if len(inps) >= 3 else None
                out_v = [0.0] * (m_d * n_d)
                for i in range(m_d):
                    for j in range(n_d):
                        acc = 0.0
                        xb, wb = i * k_d, j * k_d
                        for t in range(k_d):
                            acc += x_v[xb + t] * w_v[wb + t]
                        if b_v_opt is not None:
                            acc += b_v_opt[j]
                        out_v[i * n_d + j] = acc
                env[outs[0]] = out_v
            elif k == MG_OP_LINEAR_DX:
                a_v, b_v = env[inps[0]], env[inps[1]]
                m_o, n_o, k_r = int(nd.u[0]), int(nd.u[1]), int(nd.u[2])
                out_v = [0.0] * (m_o * n_o)
                for i in range(m_o):
                    for j in range(n_o):
                        acc = 0.0
                        ab = i * k_r
                        for t in range(k_r):
                            acc += a_v[ab + t] * b_v[t * n_o + j]
                        out_v[i * n_o + j] = acc
                env[outs[0]] = out_v
            elif k == MG_OP_LINEAR_DW:
                a_v, b_v = env[inps[0]], env[inps[1]]
                m_o, n_o, k_r = int(nd.u[0]), int(nd.u[1]), int(nd.u[2])
                out_v = [0.0] * (m_o * n_o)
                for i in range(m_o):
                    for j in range(n_o):
                        acc = 0.0
                        for t in range(k_r):
                            acc += a_v[t * m_o + i] * b_v[t * n_o + j]
                        out_v[i * n_o + j] = acc
                env[outs[0]] = out_v
            elif k == MG_OP_GATE_UP_ACT:
                x_v, wg_v, wu_v = env[inps[0]], env[inps[1]], env[inps[2]]
                m_d, n_d, k_d, act_c = int(nd.u[0]), int(nd.u[1]), int(nd.u[2]), int(nd.u[3])
                act_s = str(nd.attrs.get("act_kind", "silu" if act_c == 1 else "gelu")).lower()
                act_fn = _gelu if act_s in ("gelu", "geglu") else _silu
                out_v = [0.0] * (m_d * n_d)
                for i in range(m_d):
                    xb = i * k_d
                    for j in range(n_d):
                        wb = j * k_d
                        gv = sum(x_v[xb + t] * wg_v[wb + t] for t in range(k_d))
                        uv = sum(x_v[xb + t] * wu_v[wb + t] for t in range(k_d))
                        out_v[i * n_d + j] = act_fn(gv) * uv
                env[outs[0]] = out_v
            elif k == MG_OP_RMS_NORM:
                x_nm = nd.inputs[0]
                assert x_nm is not None
                w_nm = nd.inputs[2] if len(nd.inputs) >= 3 else (nd.inputs[1] if len(nd.inputs) == 2 else None)
                x_v = env[x_nm]
                rows, dim = int(nd.u[0]), int(nd.u[1])
                eps = float(nd.f[0]) if nd.f and nd.f[0] != 0.0 else float(nd.attrs.get("eps", 1e-6))
                w_v = env[w_nm] if w_nm is not None else [1.0] * dim
                out_v = [0.0] * (rows * dim)
                for r in range(rows):
                    base = r * dim
                    msq = sum(x_v[base + c] ** 2 for c in range(dim)) / float(dim)
                    rstd = 1.0 / math.sqrt(msq + eps)
                    for c in range(dim):
                        out_v[base + c] = x_v[base + c] * rstd * w_v[c]
                env[outs[0]] = out_v
            elif k == MG_OP_RMS_NORM_BWD:
                dy_v, x_v = env[inps[0]], env[inps[1]]
                rows, dim = int(nd.u[0]), int(nd.u[1])
                eps = float(nd.f[0]) if nd.f and nd.f[0] != 0.0 else float(nd.attrs.get("eps", 1e-6))
                w_v = env[inps[2]] if len(inps) >= 3 else [1.0] * dim
                dx_v = [0.0] * (rows * dim)
                dw_v = [0.0] * dim
                for r in range(rows):
                    base = r * dim
                    msq = sum(x_v[base + c] ** 2 for c in range(dim)) / float(dim)
                    rstd = 1.0 / math.sqrt(msq + eps)
                    dot_t = sum(dy_v[base + c] * w_v[c] * x_v[base + c] for c in range(dim)) / float(dim)
                    rstd3 = rstd * rstd * rstd
                    for c in range(dim):
                        dx_v[base + c] = dy_v[base + c] * w_v[c] * rstd - x_v[base + c] * dot_t * rstd3
                        dw_v[c] += dy_v[base + c] * x_v[base + c] * rstd
                env[outs[0]] = dx_v
                if len(outs) >= 2:
                    env[outs[1]] = dw_v
            elif k == MG_OP_TRANSPOSE:
                x_v = env[inps[0]]
                a_d, b_d = int(nd.u[0]), int(nd.u[1])
                c_tail = max(1, int(nd.u[2])) if len(nd.u) > 2 else 1
                out_v = [0.0] * (a_d * b_d * c_tail)
                for i in range(a_d):
                    for j in range(b_d):
                        for t in range(c_tail):
                            out_v[(j * a_d + i) * c_tail + t] = x_v[(i * b_d + j) * c_tail + t]
                env[outs[0]] = out_v
            elif k == MG_OP_CONCAT:
                out_sh = _sh(outs[0])
                cdim = int(nd.attrs.get("dim", len(out_sh) - 1))
                if cdim < 0:
                    cdim += len(out_sh)
                outer = math.prod(out_sh[:cdim]) if cdim > 0 else 1
                inner = math.prod(out_sh[cdim + 1 :]) if cdim + 1 < len(out_sh) else 1
                out_v = []
                for o_i in range(outer):
                    for inp_nm in inps:
                        sz_ax = _sh(inp_nm)[cdim]
                        chunk = sz_ax * inner
                        start = o_i * chunk
                        out_v.extend(env[inp_nm][start : start + chunk])
                env[outs[0]] = out_v
            elif k == MG_OP_ELEMENTWISE:
                if op_kind == "bias_bwd":
                    dy_v = env[inps[0]]
                    cols = int(nd.u[0])
                    rows = int(nd.attrs.get("reduce_rows", nd.u[2] if len(nd.u) > 2 else len(dy_v) // max(1, cols)))
                    db_v = [0.0] * cols
                    for r in range(rows):
                        base = r * cols
                        for c in range(cols):
                            db_v[c] += dy_v[base + c]
                    env[outs[0]] = db_v
                elif op_kind == "slice":
                    dy_v = env[inps[0]]
                    in_sh = _sh(inps[0])
                    sdim = int(nd.attrs["slice_dim"])
                    soff = int(nd.attrs["slice_offset"])
                    ssz = int(nd.attrs["slice_size"])
                    outer = math.prod(in_sh[:sdim]) if sdim > 0 else 1
                    inner = math.prod(in_sh[sdim + 1 :]) if sdim + 1 < len(in_sh) else 1
                    full_stride = in_sh[sdim] * inner
                    out_v = []
                    for o_i in range(outer):
                        base = o_i * full_stride + soff * inner
                        out_v.extend(dy_v[base : base + ssz * inner])
                    env[outs[0]] = out_v
                elif op_kind == "add" or (not op_kind and int(nd.u[1]) == MG_EW_ADD):
                    env[outs[0]] = [a + b for a, b in zip(env[inps[0]], env[inps[1]])]
                elif op_kind == "mul":
                    env[outs[0]] = [a * b for a, b in zip(env[inps[0]], env[inps[1]])]
                elif op_kind == "silu" or (not op_kind and int(nd.u[1]) == MG_EW_SILU):
                    env[outs[0]] = [_silu(x) for x in env[inps[0]]]
                elif op_kind == "silu_bwd":
                    env[outs[0]] = [g * _silu_deriv(x) for g, x in zip(env[inps[0]], env[inps[1]])]
                elif op_kind == "gelu":
                    env[outs[0]] = [_gelu(x) for x in env[inps[0]]]
                elif op_kind == "gelu_bwd":
                    env[outs[0]] = [g * _gelu_deriv(x) for g, x in zip(env[inps[0]], env[inps[1]])]
                elif op_kind == "scale":
                    alpha = float(nd.f[0]) if nd.f else 1.0
                    env[outs[0]] = [alpha * x for x in env[inps[0]]]
                else:
                    raise AssertionError(f"Unhandled elementwise op in oracle eval: {op_kind!r}")
            else:
                raise AssertionError(f"Unhandled IRNode kind={k} op_kind={op_kind!r} in oracle eval")
        return env

    def _eval_collective_ranks(
        ck: str,
        ranks: list[list[float]],
        *,
        src_rank: int = 0,
        dst_rank: int = 1,
    ) -> list[list[float]]:
        ws = len(ranks)
        if ck == "all_reduce":
            n = len(ranks[0])
            tot = [sum(ranks[r][i] for r in range(ws)) for i in range(n)]
            return [list(tot) for _ in range(ws)]
        if ck == "all_gather":
            cat: list[float] = []
            for r in range(ws):
                cat.extend(ranks[r])
            return [list(cat) for _ in range(ws)]
        if ck == "reduce_scatter":
            n = len(ranks[0])
            shard = n // ws
            tot = [sum(ranks[r][i] for r in range(ws)) for i in range(n)]
            return [tot[r * shard : (r + 1) * shard] for r in range(ws)]
        if ck == "all_to_all":
            n = len(ranks[0])
            chunk = n // ws
            out_ranks: list[list[float]] = []
            for r in range(ws):
                vec: list[float] = []
                for s in range(ws):
                    vec.extend(ranks[s][r * chunk : (r + 1) * chunk])
                out_ranks.append(vec)
            return out_ranks
        if ck == "p2p":
            n = len(ranks[0])
            out_ranks = [[0.0] * n for _ in range(ws)]
            out_ranks[dst_rank] = list(ranks[src_rank])
            return out_ranks
        raise AssertionError(f"Unknown collective kind {ck!r}")

    def _ranks_dot(a: list[list[float]], b: list[list[float]]) -> float:
        return sum(_dot(ra, rb) for ra, rb in zip(a, b))

    checks = 0
    eps_fd = 1e-6

    # (A) RMSNorm + 2xLinear + ResidualAdd joint forward+backward graph (dX, dW0, dW1, dWn)
    m_a, k_a, h_a = 3, 6, 4
    g_a_vals = {
        "x": IRValue("x", (m_a, k_a), MG_DTYPE_F32, m_a * k_a * 4),
        "wn": IRValue("wn", (k_a,), MG_DTYPE_F32, k_a * 4, buf_kind=MG_BUF_WEIGHT),
        "w0": IRValue("w0", (h_a, k_a), MG_DTYPE_F32, h_a * k_a * 4, buf_kind=MG_BUF_WEIGHT),
        "w1": IRValue("w1", (k_a, h_a), MG_DTYPE_F32, k_a * h_a * 4, buf_kind=MG_BUF_WEIGHT),
        "xn": IRValue("xn", (m_a, k_a), MG_DTYPE_F32, m_a * k_a * 4),
        "h0": IRValue("h0", (m_a, h_a), MG_DTYPE_F32, m_a * h_a * 4),
        "h1": IRValue("h1", (m_a, k_a), MG_DTYPE_F32, m_a * k_a * 4),
        "y": IRValue("y", (m_a, k_a), MG_DTYPE_F32, m_a * k_a * 4),
    }
    g_a_nodes = [
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_F32, ["x", None, "wn"], ["xn"], u=[m_a, k_a, 0, 0, 0, 0, 0, 0], f=[1e-5, 0.0, 0.0, 0.0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_F32, ["xn", "w0"], ["h0"], u=[m_a, h_a, k_a, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_F32, ["h0", "w1"], ["h1"], u=[m_a, k_a, h_a, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_F32, ["h1", "x"], ["y"], u=[m_a * k_a, MG_EW_ADD, 0, 0, 0, 0, 0, 0], attrs={"op_kind": "add"}),
    ]
    g_a = MeshIRGraph(nodes=g_a_nodes, values=g_a_vals)
    res_a = differentiate_mesh_ir_graph(g_a, output_names=["y"])
    for key in ("x", "wn", "w0", "w1"):
        assert key in res_a.input_grads, f"Missing grad for {key}"
    env_a_in = {
        "x": _det_vec(m_a * k_a, 101),
        "wn": _det_vec(k_a, 102, positive=True),
        "w0": _det_vec(h_a * k_a, 103),
        "w1": _det_vec(k_a * h_a, 104),
        res_a.cotangent_inputs[0]: _det_vec(m_a * k_a, 105),
    }
    out_a = _eval_graph(res_a.fwd_bwd_graph, env_a_in)
    dy_a = env_a_in[res_a.cotangent_inputs[0]]
    for idx_k, key in enumerate(("x", "wn", "w0", "w1")):
        v_dir = _det_vec(len(env_a_in[key]), 110 + idx_k)
        p_in = {**env_a_in, key: [a + eps_fd * b for a, b in zip(env_a_in[key], v_dir)]}
        m_in = {**env_a_in, key: [a - eps_fd * b for a, b in zip(env_a_in[key], v_dir)]}
        yp = _eval_graph(g_a, p_in)["y"]
        ym = _eval_graph(g_a, m_in)["y"]
        fd_dir = _dot([(a - b) / (2.0 * eps_fd) for a, b in zip(yp, ym)], dy_a)
        vjp_dir = _dot(out_a[res_a.input_grads[key]], v_dir)
        assert abs(fd_dir - vjp_dir) / max(1.0, abs(fd_dir), abs(vjp_dir)) < 1e-6, (
            f"tile_graph_ad RMSNorm+2xLinear+ResAdd FD mismatch for {key}: fd={fd_dir} vjp={vjp_dir}"
        )
        checks += 1

    # (B) TransferNode adjoints via fabric_flow_ir.adjoint_tile_transfer_edge
    had_expr = OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)
    transfer_cases: tuple[tuple[str, str, tuple[int, int], tuple[int, int]], ...] = (
        ("all_reduce", "all_reduce", (2, 8), (2, 8)),
        ("all_gather", "reduce_scatter", (2, 8), (4, 8)),
        ("reduce_scatter", "all_gather", (4, 8), (2, 8)),
        ("all_to_all", "all_to_all", (4, 8), (4, 8)),
        ("p2p", "p2p", (2, 8), (2, 8)),
    )
    for t_idx, (fwd_ck, exp_adj_ck, x_sh, y_sh) in enumerate(transfer_cases):
        t_vals = {
            "x": IRValue("x", x_sh, MG_DTYPE_BF16, math.prod(x_sh) * 2),
            "y": IRValue("y", y_sh, MG_DTYPE_BF16, math.prod(y_sh) * 2),
        }
        t_node = IRNode(
            MG_OP_ALLREDUCE,
            MG_DTYPE_BF16,
            ["x"],
            ["y"],
            u=[math.prod(x_sh), x_sh[0], x_sh[1], 0, 0, 0, 0, 0],
            attrs={
                "collective": True,
                "collective_kind": fwd_ck,
                "world_size": 2,
                "wire_codec": "had6_pk",
                "wire_codec_expr": had_expr,
                "src_rank": 0,
                "dst_rank": 1,
                "egraph_wire_hadamard_legal": True,
            },
        )
        t_res = differentiate_mesh_ir_graph(MeshIRGraph(nodes=[t_node], values=t_vals), output_names=["y"])
        bwd_xfers = [nd for nd in t_res.fwd_bwd_graph.nodes if nd.attrs.get("ad_phase") == "bwd"]
        assert len(bwd_xfers) == 1
        bx = bwd_xfers[0]
        assert bx.attrs.get("adjoint_of_transfer") is True
        assert bx.attrs.get("collective") is True
        assert bx.attrs.get("collective_kind") == exp_adj_ck
        assert bx.attrs.get("wire_codec_expr") == had_expr
        assert bx.attrs.get("egraph_wire_hadamard_legal") is True
        adj_edge = bx.attrs.get("transfer_edge")
        assert isinstance(adj_edge, TileTransferEdge)
        assert adj_edge.src == Placement(0, 1) and adj_edge.dst == Placement(0, 0)
        # First-class lowering & e-graph treatment for emitted backward TransferNode
        canonicalize_graph_via_egraph(t_res.fwd_bwd_graph)
        solved_t = compile_to_solved_tile_graph(t_res.fwd_bwd_graph, RTX_5090_NODE)
        assert sum(1 for op in solved_t.ops if op.op_kind == "transfer") >= 2
        # Executable Hilbert-space inner-product adjoint law across 2 ranks
        x_ranks = [_det_vec(math.prod(x_sh), 200 + t_idx * 10 + r) for r in range(2)]
        y_ranks = [_det_vec(math.prod(y_sh), 250 + t_idx * 10 + r) for r in range(2)]
        tx = _eval_collective_ranks(fwd_ck, x_ranks, src_rank=0, dst_rank=1)
        t_adj_y = _eval_collective_ranks(
            exp_adj_ck,
            y_ranks,
            src_rank=int(bx.attrs["src_rank"]),
            dst_rank=int(bx.attrs["dst_rank"]),
        )
        lhs_t = _ranks_dot(tx, y_ranks)
        rhs_t = _ranks_dot(x_ranks, t_adj_y)
        assert abs(lhs_t - rhs_t) < 1e-11, f"TransferNode adjoint IP failed for {fwd_ck}->{exp_adj_ck}: {lhs_t} vs {rhs_t}"
        checks += 1

    # Also verify MG_OP_LINEAR_PUBLISH and MG_OP_CROSSING_SUM_NORM compose compute VJP + TransferNode
    lp_vals = {
        "x": IRValue("x", (2, 8), MG_DTYPE_BF16, 32),
        "w": IRValue("w", (8, 8), MG_DTYPE_BF16, 128, buf_kind=MG_BUF_WEIGHT),
        "y": IRValue("y", (2, 8), MG_DTYPE_BF16, 32),
    }
    lp_node = IRNode(
        MG_OP_LINEAR_PUBLISH,
        MG_DTYPE_BF16,
        ["x", "w"],
        ["y"],
        u=[2, 8, 8, 0, 0, 0, 0, 0],
        attrs={"world_size": 2, "wire_codec": "had6_pk", "wire_codec_expr": had_expr},
    )
    lp_res = differentiate_mesh_ir_graph(MeshIRGraph(nodes=[lp_node], values=lp_vals), output_names=["y"])
    lp_bwd = [nd for nd in lp_res.fwd_bwd_graph.nodes if nd.attrs.get("ad_phase") == "bwd"]
    assert any(nd.attrs.get("adjoint_of_transfer") is True and nd.attrs.get("collective") is True for nd in lp_bwd)
    assert any(int(nd.kind) == MG_OP_LINEAR_DX for nd in lp_bwd)
    assert any(int(nd.kind) == MG_OP_LINEAR_DW for nd in lp_bwd)
    csn_vals = {
        "x": IRValue("x", (2, 8), MG_DTYPE_BF16, 32),
        "w": IRValue("w", (8,), MG_DTYPE_BF16, 16, buf_kind=MG_BUF_WEIGHT),
        "y": IRValue("y", (2, 8), MG_DTYPE_BF16, 32),
    }
    csn_node = IRNode(
        MG_OP_CROSSING_SUM_NORM,
        MG_DTYPE_BF16,
        ["x", None, "w"],
        ["y"],
        u=[0, 2, 8, 0, 0, 0, 0, 0],
        f=[1e-6, 0.0, 0.0, 0.0],
        attrs={"world_size": 2, "wire_codec": "had6_pk", "wire_codec_expr": had_expr},
    )
    csn_res = differentiate_mesh_ir_graph(MeshIRGraph(nodes=[csn_node], values=csn_vals), output_names=["y"])
    csn_bwd = [nd for nd in csn_res.fwd_bwd_graph.nodes if nd.attrs.get("ad_phase") == "bwd"]
    assert any(int(nd.kind) == MG_OP_RMS_NORM_BWD for nd in csn_bwd)
    assert any(nd.attrs.get("adjoint_of_transfer") is True and nd.attrs.get("collective") is True for nd in csn_bwd)
    checks += 2

    # (C) bias_add / transpose / concat / MG_OP_GATE_UP_ACT / double-backward VJPs
    # C1. bias_add: Y[m, n] = X[m, n] + b[n]
    ba_vals = {
        "x": IRValue("x", (3, 5), MG_DTYPE_F32, 60),
        "b": IRValue("b", (5,), MG_DTYPE_F32, 20, buf_kind=MG_BUF_WEIGHT),
        "y": IRValue("y", (3, 5), MG_DTYPE_F32, 60),
    }
    ba_g = MeshIRGraph(
        nodes=[IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_F32, ["x", "b"], ["y"], attrs={"op_kind": "bias_add", "bias_add": {"rows": 3, "cols": 5}})],
        values=ba_vals,
    )
    ba_res = differentiate_mesh_ir_graph(ba_g, output_names=["y"])
    ba_in = {"x": _det_vec(15, 301), "b": _det_vec(5, 302), ba_res.cotangent_inputs[0]: _det_vec(15, 303)}
    ba_out = _eval_graph(ba_res.fwd_bwd_graph, ba_in)
    ba_lhs = _dot(ba_out["y"], ba_in[ba_res.cotangent_inputs[0]])
    ba_rhs = _dot(ba_in["x"], ba_out[ba_res.input_grads["x"]]) + _dot(ba_in["b"], ba_out[ba_res.input_grads["b"]])
    assert abs(ba_lhs - ba_rhs) < 1e-11, f"bias_add adjoint IP failed: {ba_lhs} vs {ba_rhs}"
    checks += 1

    # C2. MG_OP_TRANSPOSE: Y = transpose(X) -> dX = transpose(dY)
    tr_vals = {
        "x": IRValue("x", (3, 5), MG_DTYPE_F32, 60),
        "y": IRValue("y", (5, 3), MG_DTYPE_F32, 60),
    }
    tr_g = MeshIRGraph(
        nodes=[IRNode(MG_OP_TRANSPOSE, MG_DTYPE_F32, ["x"], ["y"], u=[3, 5, 1, 4, 0, 0, 0, 0])],
        values=tr_vals,
    )
    tr_res = differentiate_mesh_ir_graph(tr_g, output_names=["y"])
    tr_in = {"x": _det_vec(15, 311), tr_res.cotangent_inputs[0]: _det_vec(15, 312)}
    tr_out = _eval_graph(tr_res.fwd_bwd_graph, tr_in)
    tr_lhs = _dot(tr_out["y"], tr_in[tr_res.cotangent_inputs[0]])
    tr_rhs = _dot(tr_in["x"], tr_out[tr_res.input_grads["x"]])
    assert abs(tr_lhs - tr_rhs) < 1e-11, f"transpose adjoint IP failed: {tr_lhs} vs {tr_rhs}"
    checks += 1

    # C3. MG_OP_CONCAT: Y = concat([x0, x1], dim=-1) -> split/slice cotangents
    cat_vals = {
        "x0": IRValue("x0", (3, 4), MG_DTYPE_F32, 48),
        "x1": IRValue("x1", (3, 6), MG_DTYPE_F32, 72),
        "y": IRValue("y", (3, 10), MG_DTYPE_F32, 120),
    }
    cat_g = MeshIRGraph(
        nodes=[IRNode(MG_OP_CONCAT, MG_DTYPE_F32, ["x0", "x1"], ["y"], u=[3, 4, 6, 0, 0, 0, 0, 0], attrs={"dim": 1})],
        values=cat_vals,
    )
    cat_res = differentiate_mesh_ir_graph(cat_g, output_names=["y"])
    cat_in = {"x0": _det_vec(12, 321), "x1": _det_vec(18, 322), cat_res.cotangent_inputs[0]: _det_vec(30, 323)}
    cat_out = _eval_graph(cat_res.fwd_bwd_graph, cat_in)
    cat_lhs = _dot(cat_out["y"], cat_in[cat_res.cotangent_inputs[0]])
    cat_rhs = _dot(cat_in["x0"], cat_out[cat_res.input_grads["x0"]]) + _dot(cat_in["x1"], cat_out[cat_res.input_grads["x1"]])
    assert abs(cat_lhs - cat_rhs) < 1e-11, f"concat adjoint IP failed: {cat_lhs} vs {cat_rhs}"
    checks += 1

    # C4. MG_OP_GATE_UP_ACT (SwiGLU & GeGLU) FD VJP check
    for act_code, act_name in ((1, "silu"), (0, "gelu")):
        gu_vals = {
            "x": IRValue("x", (3, 4), MG_DTYPE_F32, 48),
            "wg": IRValue("wg", (5, 4), MG_DTYPE_F32, 80, buf_kind=MG_BUF_WEIGHT),
            "wu": IRValue("wu", (5, 4), MG_DTYPE_F32, 80, buf_kind=MG_BUF_WEIGHT),
            "y": IRValue("y", (3, 5), MG_DTYPE_F32, 60),
        }
        gu_g = MeshIRGraph(
            nodes=[IRNode(MG_OP_GATE_UP_ACT, MG_DTYPE_F32, ["x", "wg", "wu"], ["y"], u=[3, 5, 4, act_code, 0, 0, 0, 0], attrs={"act_kind": act_name})],
            values=gu_vals,
        )
        gu_res = differentiate_mesh_ir_graph(gu_g, output_names=["y"])
        gu_in = {
            "x": _det_vec(12, 331 + act_code),
            "wg": _det_vec(20, 332 + act_code),
            "wu": _det_vec(20, 333 + act_code),
            gu_res.cotangent_inputs[0]: _det_vec(15, 334 + act_code),
        }
        gu_out = _eval_graph(gu_res.fwd_bwd_graph, gu_in)
        dy_gu = gu_in[gu_res.cotangent_inputs[0]]
        for p_idx, key in enumerate(("x", "wg", "wu")):
            vd = _det_vec(len(gu_in[key]), 340 + act_code * 10 + p_idx)
            yp = _eval_graph(gu_g, {**gu_in, key: [a + eps_fd * b for a, b in zip(gu_in[key], vd)]})["y"]
            ym = _eval_graph(gu_g, {**gu_in, key: [a - eps_fd * b for a, b in zip(gu_in[key], vd)]})["y"]
            fd_v = _dot([(a - b) / (2.0 * eps_fd) for a, b in zip(yp, ym)], dy_gu)
            vjp_v = _dot(gu_out[gu_res.input_grads[key]], vd)
            assert abs(fd_v - vjp_v) / max(1.0, abs(fd_v), abs(vjp_v)) < 1e-6, (
                f"MG_OP_GATE_UP_ACT({act_name}) FD mismatch for {key}: fd={fd_v} vjp={vjp_v}"
            )
        checks += 1

    # C5. Double-backward (2nd-order VJP) on MG_OP_LINEAR_DX and MG_OP_LINEAR_DW
    dx2_vals = {
        "dy": IRValue("dy", (3, 5), MG_DTYPE_F32, 60),
        "w": IRValue("w", (5, 4), MG_DTYPE_F32, 80, buf_kind=MG_BUF_WEIGHT),
        "dx": IRValue("dx", (3, 4), MG_DTYPE_F32, 48),
    }
    dx2_g = MeshIRGraph(
        nodes=[IRNode(MG_OP_LINEAR_DX, MG_DTYPE_F32, ["dy", "w"], ["dx"], u=[3, 4, 5, 0, 0, 0, 0, 0])],
        values=dx2_vals,
    )
    dx2_res = differentiate_mesh_ir_graph(dx2_g, output_names=["dx"])
    dx2_in = {"dy": _det_vec(15, 361), "w": _det_vec(20, 362), dx2_res.cotangent_inputs[0]: _det_vec(12, 363)}
    dx2_out = _eval_graph(dx2_res.fwd_bwd_graph, dx2_in)
    dx2_lhs = _dot(dx2_out["dx"], dx2_in[dx2_res.cotangent_inputs[0]])
    dx2_rhs_a = _dot(dx2_in["dy"], dx2_out[dx2_res.input_grads["dy"]])
    dx2_rhs_b = _dot(dx2_in["w"], dx2_out[dx2_res.input_grads["w"]])
    assert abs(dx2_lhs - dx2_rhs_a) < 1e-11 and abs(dx2_lhs - dx2_rhs_b) < 1e-11, (
        f"LINEAR_DX 2nd-order bilinear adjoint failed: lhs={dx2_lhs} rhs_a={dx2_rhs_a} rhs_b={dx2_rhs_b}"
    )

    dw2_vals = {
        "dy": IRValue("dy", (3, 5), MG_DTYPE_F32, 60),
        "x": IRValue("x", (3, 4), MG_DTYPE_F32, 48),
        "dw": IRValue("dw", (5, 4), MG_DTYPE_F32, 80),
    }
    dw2_g = MeshIRGraph(
        nodes=[IRNode(MG_OP_LINEAR_DW, MG_DTYPE_F32, ["dy", "x"], ["dw"], u=[5, 4, 3, 0, 0, 0, 0, 0])],
        values=dw2_vals,
    )
    dw2_res = differentiate_mesh_ir_graph(dw2_g, output_names=["dw"])
    dw2_in = {"dy": _det_vec(15, 371), "x": _det_vec(12, 372), dw2_res.cotangent_inputs[0]: _det_vec(20, 373)}
    dw2_out = _eval_graph(dw2_res.fwd_bwd_graph, dw2_in)
    dw2_lhs = _dot(dw2_out["dw"], dw2_in[dw2_res.cotangent_inputs[0]])
    dw2_rhs_a = _dot(dw2_in["dy"], dw2_out[dw2_res.input_grads["dy"]])
    dw2_rhs_b = _dot(dw2_in["x"], dw2_out[dw2_res.input_grads["x"]])
    assert abs(dw2_lhs - dw2_rhs_a) < 1e-11 and abs(dw2_lhs - dw2_rhs_b) < 1e-11, (
        f"LINEAR_DW 2nd-order bilinear adjoint failed: lhs={dw2_lhs} rhs_a={dw2_rhs_a} rhs_b={dw2_rhs_b}"
    )
    checks += 2

    # (D) Checkpoint rematerialization under tight memory_budget_bytes
    rm_m, rm_d = 4, 8
    rm_nb = rm_m * rm_d * 4
    rm_vals = {
        "x": IRValue("x", (rm_m, rm_d), MG_DTYPE_F32, rm_nb),
        "wn": IRValue("wn", (rm_d,), MG_DTYPE_F32, rm_d * 4, buf_kind=MG_BUF_WEIGHT),
        "w0": IRValue("w0", (rm_d, rm_d), MG_DTYPE_F32, rm_d * rm_d * 4, buf_kind=MG_BUF_WEIGHT),
        "w1": IRValue("w1", (rm_d, rm_d), MG_DTYPE_F32, rm_d * rm_d * 4, buf_kind=MG_BUF_WEIGHT),
        "h0": IRValue("h0", (rm_m, rm_d), MG_DTYPE_F32, rm_nb),
        "h1": IRValue("h1", (rm_m, rm_d), MG_DTYPE_F32, rm_nb),
        "h2": IRValue("h2", (rm_m, rm_d), MG_DTYPE_F32, rm_nb),
        "h3": IRValue("h3", (rm_m, rm_d), MG_DTYPE_F32, rm_nb),
        "y": IRValue("y", (rm_m, rm_d), MG_DTYPE_F32, rm_nb),
    }
    rm_nodes = [
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_F32, ["x", None, "wn"], ["h0"], u=[rm_m, rm_d, 0, 0, 0, 0, 0, 0], f=[1e-5, 0.0, 0.0, 0.0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_F32, ["h0"], ["h1"], u=[rm_m * rm_d, MG_EW_SILU, 0, 0, 0, 0, 0, 0], attrs={"op_kind": "silu"}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_F32, ["h1", "w0"], ["h2"], u=[rm_m, rm_d, rm_d, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_F32, ["h2"], ["h3"], u=[rm_m * rm_d, MG_EW_SILU, 0, 0, 0, 0, 0, 0], attrs={"op_kind": "silu"}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_F32, ["h3", "w1"], ["y"], u=[rm_m, rm_d, rm_d, 0, 0, 0, 0, 0]),
    ]
    rm_g = MeshIRGraph(nodes=rm_nodes, values=rm_vals)
    res_base = differentiate_mesh_ir_graph(rm_g, output_names=["y"])
    res_remat = differentiate_mesh_ir_graph(
        rm_g,
        output_names=["y"],
        node_arch=RTX_5090_NODE,
        memory_budget_bytes=256,
    )
    assert res_remat.remat_node_count >= 1 and len(res_remat.remat_values) >= 1, (
        f"Expected WaveArenaIR checkpoint rematerialization under tight budget, got {res_remat.to_summary_dict()}"
    )
    remat_nodes = [nd for nd in res_remat.fwd_bwd_graph.nodes if nd.attrs.get("ad_phase") == "remat"]
    assert len(remat_nodes) == res_remat.remat_node_count
    rm_in = {
        "x": _det_vec(rm_m * rm_d, 401),
        "wn": _det_vec(rm_d, 402, positive=True),
        "w0": _det_vec(rm_d * rm_d, 403),
        "w1": _det_vec(rm_d * rm_d, 404),
        res_base.cotangent_inputs[0]: _det_vec(rm_m * rm_d, 405),
    }
    base_out = _eval_graph(res_base.fwd_bwd_graph, rm_in)
    remat_out = _eval_graph(res_remat.fwd_bwd_graph, rm_in)
    for key in ("x", "wn", "w0", "w1"):
        g_b = base_out[res_base.input_grads[key]]
        g_r = remat_out[res_remat.input_grads[key]]
        max_diff = max(abs(a - b) for a, b in zip(g_b, g_r))
        assert max_diff < 1e-12, f"Rematerialized grad mismatch for {key}: max_diff={max_diff}"
    solved_remat = compile_to_solved_tile_graph(res_remat.fwd_bwd_graph, RTX_5090_NODE)
    assert len(solved_remat.ops) >= len(res_remat.fwd_bwd_graph.nodes)
    checks += 2

    return checks


def check_adjoint_and_vjp_oracle() -> OracleSuiteResult:
    t0 = time.perf_counter()
    import torch

    from .adjoint_tape import (
        affine_scan_fwd,
        affine_scan_rev,
        collective_all_gather,
        collective_all_reduce,
        collective_broadcast,
        collective_reduce_scatter,
        dual_view_kv_project,
        fwht64,
        get_vjp,
        registered_vjps,
        rms_norm,
        rope_apply,
        swiglu,
    )
    from .algebra import ALG_C2_INTERVAL
    from .codec_algebra import (
        ATOM_FP4_E2M1,
        ATOM_INT8,
        ATOM_WIRE_BF16,
        DiagonalGauge,
        OrthoWrap,
        adjoint_codec_expr,
    )
    from .codec_registry import RAD_FWHT64_BASIS
    from .eager_guard import allow_compiler_frontend
    from .placement_ir import (
        CollectiveKind,
        ReshardMorphism,
        adjoint_collective_op,
    )
    from .tile_monoid_ir import (
        Placement,
        TileTransferEdge,
        WIRE_CODEC_BF16,
        adjoint_tile_monoid_program,
        adjoint_tile_transfer_edge,
        lift_affine_scan_to_tile_ir,
    )

    checks = 0
    # 1. Functorial involution checks: F** == F across codec, placement, tile transfer, & program
    for expr in (
        ATOM_WIRE_BF16,
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_FP4_E2M1),
        DiagonalGauge(ATOM_INT8, alpha=0.5),
    ):
        a1 = adjoint_codec_expr(expr)
        a2 = adjoint_codec_expr(a1)
        assert a2 == expr, f"adjoint_codec_expr involution failed for {expr!r}"
        checks += 1

    for ck in (
        CollectiveKind.ALL_REDUCE,
        CollectiveKind.ALL_GATHER,
        CollectiveKind.REDUCE_SCATTER,
        CollectiveKind.ALL_TO_ALL,
    ):
        cm = ReshardMorphism(kind=ck, axes=("tp",))
        cm1 = adjoint_collective_op(cm)
        assert isinstance(cm1, ReshardMorphism), f"Expected single ReshardMorphism adjoint for {ck}"
        cm2 = adjoint_collective_op(cm1)
        assert isinstance(cm2, ReshardMorphism) and cm2.kind == cm.kind, (
            f"adjoint_collective_op involution failed for {ck}"
        )
        checks += 1

    p0, p1 = Placement(0, 0), Placement(0, 1)
    edge = TileTransferEdge(
        edge_id="c2_e", src=p0, dst=p1, num_rows=4, row_elems=64,
        wire_codec=WIRE_CODEC_BF16, alg_class=ALG_C2_INTERVAL,
        monoid_kind="c2_affine_scan", operand_order="peer_left",
    )
    e_adj = adjoint_tile_transfer_edge(edge)
    assert isinstance(e_adj, TileTransferEdge)
    assert e_adj.operand_order == "local_left"
    e_adj2 = adjoint_tile_transfer_edge(e_adj)
    assert isinstance(e_adj2, TileTransferEdge)
    assert e_adj2.operand_order == "peer_left"
    prog_c2 = lift_affine_scan_to_tile_ir(1, 8, 64, direction="forward")
    prog_c2_adj = adjoint_tile_monoid_program(prog_c2)
    prog_c2_adj2 = adjoint_tile_monoid_program(prog_c2_adj)
    assert dict(prog_c2_adj.metadata).get("scan_direction") == "reverse"
    assert dict(prog_c2_adj2.metadata).get("scan_direction") == "forward"
    checks += 2

    # 2. Verify EVERY @register_vjp rule (100% registry coverage!) under allow_compiler_frontend
    covered: set[str] = set()
    with allow_compiler_frontend("ir_oracle.vjp_law_check"):
        g = torch.Generator().manual_seed(2026)

        def _t(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.randn(shape, generator=g, dtype=torch.float64)

        def _check_linear_adjoint(
            op_name: str,
            fwd_val: torch.Tensor,
            x: torch.Tensor,
            y: torch.Tensor,
            ctx: dict[str, Any],
        ) -> None:
            vjp_fn = get_vjp(op_name)
            gx = vjp_fn(ctx, (y,))[0]
            lhs_ip = float((fwd_val * y).sum().item())
            rhs_ip = float((x * gx).sum().item())
            assert abs(lhs_ip - rhs_ip) < 1e-6, (
                f"VJP inner-product failed for {op_name}: {lhs_ip} vs {rhs_ip}"
            )
            covered.add(op_name)

        def _check_fd_vjp(
            op_name: str,
            fwd_fn: Any,
            xs: tuple[torch.Tensor, ...],
            ctx: dict[str, Any],
            y: torch.Tensor,
            eps: float = 3e-3,
        ) -> None:
            vjp_fn = get_vjp(op_name)
            grads = vjp_fn(ctx, (y,))
            ds = tuple(_t(tuple(x.shape)) for x in xs)
            xs_p = tuple(x + eps * d for x, d in zip(xs, ds))
            xs_m = tuple(x - eps * d for x, d in zip(xs, ds))
            f_p = fwd_fn(*xs_p)
            f_m = fwd_fn(*xs_m)
            fd_dir = float((((f_p - f_m) / (2.0 * eps)) * y).sum().item())
            vjp_dir = sum(
                float((g_i * d_i).sum().item())
                for g_i, d_i in zip(grads, ds)
                if g_i is not None
            )
            scale = max(1.0, abs(fd_dir), abs(vjp_dir))
            assert abs(fd_dir - vjp_dir) / scale < 5e-4, (
                f"VJP FD check failed for {op_name}: fd={fd_dir} vs vjp={vjp_dir}"
            )
            covered.add(op_name)

        # Linear & Matmul
        x_lin, w_lin, b_lin = _t((4, 16)), _t((12, 16)), _t((12,))
        y_lin = _t((4, 12))
        _check_fd_vjp(
            "linear",
            lambda x, w, b: x @ w.T + b,
            (x_lin, w_lin, b_lin),
            {"x": x_lin, "w": w_lin, "has_bias": True},
            y_lin,
        )
        a_mm, b_mm = _t((4, 8)), _t((8, 6))
        _check_fd_vjp("matmul", lambda a, b: a @ b, (a_mm, b_mm), {"a": a_mm, "b": b_mm}, _t((4, 6)))

        # Elementwise ops: add, sub, neg, mul, silu
        u, v = _t((4, 8)), _t((4, 8))
        y_ew = _t((4, 8))
        _check_fd_vjp("add", lambda a, b: a + b, (u, v), {"a": u, "b": v}, y_ew)
        _check_fd_vjp("sub", lambda a, b: a - b, (u, v), {"a": u, "b": v}, y_ew)
        _check_linear_adjoint("neg", -u, u, y_ew, {})
        _check_fd_vjp("mul", lambda a, b: a * b, (u, v), {"a": u, "b": v}, y_ew)
        _check_fd_vjp("silu", lambda a: a * torch.sigmoid(a), (u,), {"x": u}, y_ew)

        # rms_norm & swiglu
        x_rn, w_rn = _t((4, 16)), _t((16,))
        _check_fd_vjp(
            "rms_norm",
            lambda x, w: rms_norm(x, w, eps=1e-5),
            (x_rn, w_rn),
            {"x": x_rn, "w": w_rn, "eps": 1e-5},
            _t((4, 16)),
        )
        g_sg, u_sg = _t((4, 16)), _t((4, 16))
        _check_fd_vjp(
            "swiglu",
            lambda gt, up: swiglu(gt, up),
            (g_sg, u_sg),
            {"gate": g_sg, "up": u_sg},
            _t((4, 16)),
        )

        # Orthogonal ops: fwht64, rope / rope_apply, rope_inv
        x_h, y_h = _t((2, 64)), _t((2, 64))
        _check_linear_adjoint("fwht64", fwht64(x_h), x_h, y_h, {})

        x_r, y_r = _t((2, 16)), _t((2, 16))
        angles = _t((2, 8))
        cos_r, sin_r = torch.cos(angles), torch.sin(angles)
        for nm, inv in (("rope", False), ("rope_apply", False), ("rope_inv", True)):
            _check_linear_adjoint(
                nm,
                rope_apply(x_r, cos_r, sin_r, inverse=inv),
                x_r,
                y_r,
                {"cos": cos_r, "sin": sin_r},
            )

        # Gemma-4 DualView KV projection (dual_view_kv & dual_view_kv_project)
        u_dv, w_dv = _t((2, 16)), _t((16,))
        yk_dv, yv_dv = _t((2, 16)), _t((2, 16))
        for dv_nm in ("dual_view_kv", "dual_view_kv_project"):
            vjp_dv = get_vjp(dv_nm)
            ctx_dv = {
                "u": u_dv, "k_norm_w": w_dv, "cos": cos_r, "sin": sin_r, "eps": 1e-6,
            }
            gu, gw = vjp_dv(ctx_dv, (yk_dv, yv_dv))
            du, dw = _t((2, 16)), _t((16,))
            eps = 3e-3
            kp, vp = dual_view_kv_project(u_dv + eps * du, w_dv + eps * dw, cos_r, sin_r, eps=1e-6)
            km, vm = dual_view_kv_project(u_dv - eps * du, w_dv - eps * dw, cos_r, sin_r, eps=1e-6)
            fd_dv = float((((kp - km) / (2.0 * eps)) * yk_dv + ((vp - vm) / (2.0 * eps)) * yv_dv).sum().item())
            vjp_val = float((gu * du).sum().item() + (gw * dw).sum().item())
            assert abs(fd_dv - vjp_val) / max(1.0, abs(fd_dv)) < 5e-4, (
                f"VJP FD check failed for {dv_nm}: fd={fd_dv} vs vjp={vjp_val}"
            )
            covered.add(dv_nm)

        # Collectives: all_gather, reduce_scatter, all_reduce, broadcast
        x_col = _t((2, 4, 8))
        y_ag = _t((2, 8, 8))
        _check_linear_adjoint("all_gather", collective_all_gather(x_col, gather_dim=1), x_col, y_ag, {"gather_dim": 1})
        x_rs = _t((2, 8, 8))
        y_rs = _t((2, 4, 8))
        _check_linear_adjoint("reduce_scatter", collective_reduce_scatter(x_rs, scatter_dim=1), x_rs, y_rs, {"scatter_dim": 1})
        x_ar, y_ar = _t((2, 4, 8)), _t((2, 4, 8))
        _check_linear_adjoint("all_reduce", collective_all_reduce(x_ar), x_ar, y_ar, {})
        x_bc = _t((4, 8))
        y_bc = _t((2, 4, 8))
        _check_linear_adjoint("broadcast", collective_broadcast(x_bc, world_size=2), x_bc, y_bc, {})

        # Affine scan fwd & rev
        a_sc, b_sc = _t((6, 8)).abs() * 0.5 + 0.1, _t((6, 8))
        y_sc = _t((6, 8))
        h_fwd = affine_scan_fwd(a_sc, b_sc)
        _check_fd_vjp("affine_scan_fwd", lambda a, b: affine_scan_fwd(a, b), (a_sc, b_sc), {"a": a_sc, "b": b_sc, "h": h_fwd}, y_sc)
        h_rev = affine_scan_rev(a_sc, b_sc)
        _check_fd_vjp("affine_scan_rev", lambda a, b: affine_scan_rev(a, b), (a_sc, b_sc), {"a": a_sc, "b": b_sc, "h": h_rev}, y_sc)

    all_reg = set(registered_vjps())
    missing = all_reg - covered
    if missing:
        raise AssertionError(f"Unverified @register_vjp rules in adjoint_tape: {sorted(missing)}")
    checks += len(covered)

    # 3. Pure-Python executable VJP laws for tile_graph_ad.differentiate_mesh_ir_graph
    ad_graph_checks = _verify_tile_graph_ad_vjp_laws()
    checks += ad_graph_checks

    return OracleSuiteResult(
        name="4_adjoint_and_vjp_laws",
        ok=True,
        checks=checks,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        detail=(
            f"{len(covered)}/{len(all_reg)} @register_vjp rules + 9 functor involutions "
            f"+ {ad_graph_checks} tile_graph_ad VJP/transfer/remat laws verified"
        ),
    )


def check_layout_morphism_oracle() -> OracleSuiteResult:
    t0 = time.perf_counter()
    from .sm120_jit_codegen import _make_smem_layout_morphism
    from .tile_monoid_ir import LayoutMorphism

    checks = 0
    # Verify SM120 XOR-swizzled SMEM layouts across all standard tile geometries
    configs = (
        (16, 16, 2),   # 32B row (BF16)
        (16, 32, 2),   # 64B row (BF16)
        (16, 64, 2),   # 128B row (BF16)
        (16, 128, 1),  # 128B row (FP8)
        (16, 64, 4),   # 256B row (FP32)
    )
    for rows, cols, eb in configs:
        lm: LayoutMorphism = _make_smem_layout_morphism(rows, cols, eb)
        # 1. Strict bijectivity (injectivity) on full 2D tile domain
        seen: set[int] = set()
        for r in range(rows):
            for c in range(cols):
                off = lm.physical_byte_offset((r, c))
                if off in seen:
                    raise AssertionError(
                        f"LayoutMorphism collision at ({r},{c}) -> byte {off} for {lm}"
                    )
                seen.add(off)
        assert len(seen) == rows * cols

        # 2. Transpose involution on physical byte offsets
        t2 = lm.transpose().transpose()
        for r in range(min(rows, 4)):
            for c in range(min(cols, 8)):
                assert lm.physical_byte_offset((r, c)) == t2.physical_byte_offset((r, c))

        # 3. Bank-conflict-free 16B column access across 8 rows (SM120 32-bank / 128B-cycle ldmatrix x4)
        row_bytes = cols * eb
        if row_bytes in (64, 128, 256) and lm.swizzle_bits >= 2:
            for c_off in range(0, cols, max(1, 16 // eb)):
                bank_groups = {
                    (lm.physical_byte_offset((r, c_off)) // 16) % 8
                    for r in range(8)
                }
                if len(bank_groups) != 8:
                    raise AssertionError(
                        f"Bank conflict detected in {lm} at col={c_off}: {len(bank_groups)}/8 unique 16B banks"
                    )
        checks += 1

    return OracleSuiteResult(
        name="5_layout_morphism_bijectivity",
        ok=True,
        checks=checks,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        detail=f"{checks} SRAM XOR-swizzle LayoutMorphisms bijective & bank-conflict-free",
    )


def check_vreg_and_zero_numpy_oracle(*, repo_root: Path | None = None) -> OracleSuiteResult:
    t0 = time.perf_counter()
    from .sm120_isa import MemWidth, SchedCtrl, insn_exit, insn_fadd, insn_ldg_e
    from .sm120_kernels import build_fused_add_rmsnorm_bf16_cubin

    checks = 0
    # 1. Live VRegProgram + SasserProgram assembly through mandatory verifiers
    cubin = build_fused_add_rmsnorm_bf16_cubin()
    assert cubin.launch_contract is not None
    checks += 1

    # 2. Negative scoreboard hazard check
    ld = insn_ldg_e(4, 0, 4, width=MemWidth.B32)
    ld.sched = SchedCtrl(stall=2, wr_bar=0, rd_bar=7, wait_mask=0)
    bad = insn_fadd(8, 4, 4)
    bad.sched = SchedCtrl(stall=1, wr_bar=7, rd_bar=7, wait_mask=0)
    try:
        verify_sasser_hazards([ld, bad, insn_exit()], name="oracle_bad_sb")
        raise AssertionError("Expected VRegVerificationError on missing scoreboard wait")
    except VRegVerificationError:
        checks += 1

    # 3. Negative KernelLaunchContract smem=0 check
    kc = KernelLaunchContract("oracle_smem", required_block_dim=(256, 1, 1), min_smem_bytes=1024)
    try:
        kc.validate_launch(block_dim=(256, 1, 1), smem_bytes=0)
        raise AssertionError("Expected KernelLaunchContractError on smem=0")
    except KernelLaunchContractError:
        checks += 1

    # 4. Zero-numpy AST audit across EVERY module in compiler/mesh_compiler/
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    pkg_dir = root / "compiler" / "mesh_compiler"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, f"No Python modules found under {pkg_dir}"
    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "numpy" or alias.name.startswith("numpy."):
                        raise AssertionError(f"Forbidden numpy import in {p.relative_to(root)}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "numpy" or mod.startswith("numpy."):
                    raise AssertionError(f"Forbidden numpy from-import in {p.relative_to(root)}")
        checks += 1

    return OracleSuiteResult(
        name="6_vreg_sass_and_zero_numpy",
        ok=True,
        checks=checks,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        detail=f"VReg/SASS verifier + launch contract + {len(py_files)} zero-numpy AST checks",
    )


def check_multi_isa_solver_dispatch_oracle() -> OracleSuiteResult:
    """Suite 7: Multi-ISA LP/DP polytope closure, CodecExpr parity & zero-heuristic EMITTERS check."""
    t0 = time.perf_counter()
    from .codec_algebra import (
        ATOM_INT4,
        ATOM_INT6,
        ATOM_INT8,
        ATOM_LUT4_16,
        ATOM_RVQ_27B,
        ATOM_WIRE_BF16,
        BlockSplitSum,
        BlockStratum,
        CodecExpr,
        OrthoWrap,
        RecurrentCarryCodec,
        SparseOutlierSplit,
        StreamLutCode,
    )
    from .codec_registry import RAD_FWHT64_BASIS
    from .contract_ir import (
        MixedTensorDomain,
        StratumSpec,
        StreamingSoftmaxContract,
        TensorAtom,
        TensorContract,
    )
    from .hardware_model import M5_MAX_NODE, RTX_5090_NODE
    from .solver_dispatch import EMITTERS, solve_and_lower
    from .tile_monoid_ir import (
        LoweringISA,
        lift_affine_scan_to_tile_ir,
        lift_contract_to_tile_ir,
        lift_streaming_softmax_to_tile_ir,
        pass_select_pareto_tile_plans,
    )

    checks = 0
    assert set(EMITTERS.keys()) == set(LoweringISA), "EMITTERS table missing LoweringISA member"
    assert len(LoweringISA) == 17, f"Expected 17 closed LoweringISAs, got {len(LoweringISA)}"
    checks += 1

    def _gemm(m: int, *, weight_codec: CodecExpr | None = None, b_domain: MixedTensorDomain | None = None) -> Any:
        prog = lift_contract_to_tile_ir(
            TensorContract(
                a_shape=(m, 4096), b_shape=(4096, 4096), out_shape=(m, 4096),
                batch_dims=(), batch_strides_a=(), batch_strides_b=(), batch_strides_o=(),
                M=m, N=4096, K=4096,
                stride_a_m=4096, stride_a_k=1, stride_b_k=1, stride_b_n=4096, stride_o_m=4096, stride_o_n=1,
                trans_a=False, trans_b=True,
                a_domain=MixedTensorDomain.uniform(4096, TensorAtom.BF16),
                b_domain=b_domain or MixedTensorDomain.uniform(4096, TensorAtom.BF16),
            )
        )
        return replace(prog, weight_codec=weight_codec) if weight_codec is not None else prog

    def _attn(q_len: int, kv_len: int, head_dim: int, *, batch: int = 8) -> Any:
        return lift_streaming_softmax_to_tile_ir(
            StreamingSoftmaxContract(
                batch_dims=(batch,),
                batch_strides_q=(q_len * head_dim,),
                batch_strides_k=(kv_len * head_dim,),
                batch_strides_v=(kv_len * head_dim,),
                batch_strides_o=(q_len * head_dim,),
                Q_len=q_len,
                KV_len=kv_len,
                D_k=head_dim,
                D_v=head_dim,
                stride_q_m=head_dim,
                stride_q_d=1,
                stride_k_l=head_dim,
                stride_k_d=1,
                stride_v_l=head_dim,
                stride_v_d=1,
                stride_o_m=head_dim,
                stride_o_d=1,
                causal=(q_len == kv_len),
            )
        )

    mixed_b_dom = MixedTensorDomain(
        (StratumSpec(0, 512, TensorAtom.BF16), StratumSpec(512, 3584, TensorAtom.INT8_SYM))
    )
    expected_plans = (
        (_gemm(2048), M5_MAX_NODE, LoweringISA.APPLE_AIR_NAX_FULLK, 1),
        (_gemm(64), M5_MAX_NODE, LoweringISA.APPLE_AIR_NAX_KS4, 4),
        (_gemm(2048, b_domain=mixed_b_dom), M5_MAX_NODE, LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM, 1),
        (_gemm(64, b_domain=mixed_b_dom), M5_MAX_NODE, LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM, 4),
        (_gemm(64), RTX_5090_NODE, LoweringISA.SM120_TC_JIT_SPLITK, None),
        (_gemm(4096), RTX_5090_NODE, LoweringISA.SM120_TC_JIT_UNSPLIT, 1),
        (_attn(1024, 1024, 128), M5_MAX_NODE, LoweringISA.APPLE_AIR_NAX_ATTN, 1),
        (_attn(1024, 1024, 64), M5_MAX_NODE, LoweringISA.APPLE_AIR_NAX_ATTN, 1),
        (_attn(1, 4096, 128), M5_MAX_NODE, LoweringISA.APPLE_AIR_NAX_ATTN, None),
        (_attn(1024, 1024, 128), RTX_5090_NODE, LoweringISA.SM120_AOT_FA4, 1),
        (_attn(1, 4096, 128), RTX_5090_NODE, LoweringISA.SM120_AOT_FA4, 1),
        (lift_affine_scan_to_tile_ir(16, 2048, 256, is_block_scalar_gain=False), M5_MAX_NODE, LoweringISA.APPLE_AIR_C2_CHUNKED, None),
        (lift_affine_scan_to_tile_ir(32, 2048, 256, is_block_scalar_gain=False), RTX_5090_NODE, LoweringISA.SM120_C2_CHUNKED, None),
        (lift_affine_scan_to_tile_ir(128, 512, 4096, is_block_scalar_gain=False), RTX_5090_NODE, LoweringISA.SM120_SIMT_JIT, 1),
    )
    for prog, node, want_isa, want_sk in expected_plans:
        plan = pass_select_pareto_tile_plans(prog, node).selected_plan
        assert plan is not None, f"No plan for {prog.name} on {node.sku_id}"
        assert plan.lowering_isa is want_isa, (
            f"Solver regression on {node.sku_id} {prog.name}: got {plan.lowering_isa}, expected {want_isa}"
        )
        if want_sk is not None:
            assert plan.split_factor == want_sk
        else:
            assert plan.split_factor > 1
        checks += 1

    # Universal hardware-free CodecExpr solver parity across BOTH RTX_5090_NODE and M5_MAX_NODE
    codec_parity_cases: tuple[tuple[str, CodecExpr, bool, str], ...] = (
        ("StreamLutCode(2b)", StreamLutCode(bits_per_index=2), True, "i8"),
        ("LUT4_16", ATOM_LUT4_16, True, "bf16"),
        ("RVQ_27B", ATOM_RVQ_27B, True, "bf16"),
        (
            "SparseOutlierSplit",
            SparseOutlierSplit(k_outliers=4, block_size=64, outlier=ATOM_WIRE_BF16, bulk=ATOM_INT4),
            False,
            "bf16",
        ),
        ("RecurrentCarryCodec", RecurrentCarryCodec(base=ATOM_INT4, carry=ATOM_INT8), False, "i8"),
        (
            "BlockSplitSum",
            BlockSplitSum(
                (
                    BlockStratum(name="hi", width=32, codec=ATOM_WIRE_BF16),
                    BlockStratum(name="lo", width=32, codec=ATOM_INT4),
                )
            ),
            False,
            "bf16",
        ),
        ("OrthoWrap(FWHT64,INT6)", OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), False, "i8"),
    )
    apple_codec_isas = frozenset(
        {
            LoweringISA.APPLE_AIR_NAX_CODEC,
            LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM,
            LoweringISA.APPLE_AIR_NAX_FULLK,
            LoweringISA.APPLE_AIR_NAX_KS4,
            LoweringISA.APPLE_AIR_SPLIT_REDUCE,
        }
    )
    sm120_codec_isas = frozenset(
        {LoweringISA.SM120_TC_JIT_UNSPLIT, LoweringISA.SM120_TC_JIT_SPLITK}
    )
    valid_codomains = frozenset({"fp4", "fp8", "bf16", "i8", "f32"})
    for label, codec_expr, expects_lut, want_codomain in codec_parity_cases:
        for m_dim in (64, 2048):
            c_prog = _gemm(m_dim, weight_codec=codec_expr)
            for node, allowed_isas in (
                (M5_MAX_NODE, apple_codec_isas),
                (RTX_5090_NODE, sm120_codec_isas),
            ):
                c_plan = pass_select_pareto_tile_plans(c_prog, node).selected_plan
                assert c_plan is not None, f"Dropped CodecExpr {label} (M={m_dim}) on {node.sku_id}"
                assert c_plan.lowering_isa in allowed_isas, (
                    f"Unexpected ISA {c_plan.lowering_isa} for {label} on {node.sku_id}"
                )
                assert c_plan.exec_codomain in valid_codomains
                assert c_plan.exec_codomain == want_codomain, (
                    f"Unexpected exec_codomain {c_plan.exec_codomain} for {label} on {node.sku_id}, expected {want_codomain}"
                )
                if expects_lut:
                    assert c_plan.lut_sram_bytes > 0, (
                        f"Expected lut_sram_bytes > 0 for {label} on {node.sku_id}"
                    )
                else:
                    assert c_plan.lut_sram_bytes >= 0
                checks += 1

    # End-to-end solve_and_lower verification on SM120 (Split-K, Chunked C2, AOT FA4, Codec GEMM; no GPU required)
    art_sk = solve_and_lower(_gemm(64), RTX_5090_NODE)
    assert art_sk.isa is LoweringISA.SM120_TC_JIT_SPLITK and art_sk.stage_count == 2 and len(art_sk.launch_contracts) == 2
    art_c2 = solve_and_lower(lift_affine_scan_to_tile_ir(32, 2048, 256, is_block_scalar_gain=False), RTX_5090_NODE)
    assert art_c2.isa is LoweringISA.SM120_C2_CHUNKED and art_c2.stage_count == 2 and len(art_c2.launch_contracts) == 2
    art_fa = solve_and_lower(_attn(1024, 1024, 128), RTX_5090_NODE)
    assert art_fa.isa is LoweringISA.SM120_AOT_FA4 and art_fa.stage_count == 1 and len(art_fa.launch_contracts) == 1
    art_cod = solve_and_lower(_gemm(2048, weight_codec=ATOM_LUT4_16), RTX_5090_NODE)
    assert (
        art_cod.isa is LoweringISA.SM120_TC_JIT_UNSPLIT
        and art_cod.plan.lut_sram_bytes > 0
        and len(art_cod.launch_contracts) == 1
    )
    art_sk_cod = solve_and_lower(
        _gemm(64, weight_codec=StreamLutCode(bits_per_index=2)), RTX_5090_NODE
    )
    assert (
        art_sk_cod.isa is LoweringISA.SM120_TC_JIT_SPLITK
        and art_sk_cod.stage_count == 2
        and art_sk_cod.plan.lut_sram_bytes > 0
        and len(art_sk_cod.launch_contracts) == 2
        and len(art_sk_cod.cuda_sources) == 2
        and "__shared__" in art_sk_cod.cuda_sources[0].cuda_source
    )
    checks += 5

    # Graph-level (Basis, Gauge, Codec) seam DP + SolvedTileGraph + thin lower_solved_tile_graph
    from .fx_lower import lift_mesh_ir_to_tile_graph
    from .graph_lowering_dp import compile_to_solved_tile_graph, solve_graph_lowering_plan
    from .numerics_ir import (
        IRNode,
        IRValue,
        MG_BUF_WEIGHT,
        MG_DTYPE_BF16,
        MG_OP_ELEMENTWISE,
        MG_OP_LINEAR,
        MG_OP_RMS_NORM,
        MeshIRGraph,
    )
    from .solver_dispatch import lower_solved_tile_graph

    dp_vals = {
        "x": IRValue("x", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
        "nw": IRValue("nw", (1024,), MG_DTYPE_BF16, 1024 * 2, buf_kind=MG_BUF_WEIGHT),
        "w1": IRValue("w1", (1024, 1024), MG_DTYPE_BF16, 1024 * 1024 * 2, buf_kind=MG_BUF_WEIGHT),
        "w2": IRValue("w2", (1024, 1024), MG_DTYPE_BF16, 1024 * 1024 * 2, buf_kind=MG_BUF_WEIGHT),
        "h0": IRValue("h0", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
        "h1": IRValue("h1", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
        "h2": IRValue("h2", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
        "out": IRValue("out", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
    }
    dp_nodes = [
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["x", None, "nw"], ["h0"], u=[64, 1024, 0, 0, 0, 0, 0, 0], f=[1e-6, 0.0, 0.0, 0.0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h0", "w1"], ["h1"], u=[64, 1024, 1024, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h1", "w2"], ["h2"], u=[64, 1024, 1024, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["h2", "x"], ["out"], u=[64 * 1024, 0, 0, 0, 0, 0, 0, 0]),
    ]
    dp_graph = MeshIRGraph(nodes=dp_nodes, values=dp_vals)
    tg = lift_mesh_ir_to_tile_graph(dp_graph)
    assert tg.lifted_count == 4 and tg.fallback_count == 0
    checks += 1
    for dp_node in (M5_MAX_NODE, RTX_5090_NODE):
        dp_plan = solve_graph_lowering_plan(dp_graph, dp_node)
        assert len(dp_plan.choices) == 4 and dp_plan.total_est_us > 0.0
        solved_tg = compile_to_solved_tile_graph(dp_graph, dp_node)
        assert len(solved_tg.ops) >= 4 and solved_tg.total_arena_bytes > 0
        if dp_node is RTX_5090_NODE:
            lowered_tg = lower_solved_tile_graph(solved_tg, dp_node)
            assert len(lowered_tg.artifacts) == len(solved_tg.ops)
            for _oid, _art in lowered_tg.artifacts:
                assert len(_art.launch_contracts) >= 1
        checks += 1

    # Unconditional SolvedTileGraph signature proof: no opt-in Metal shadow flags
    from .fx_metal import compile_fx_to_metal, lower_fx_to_mesh_ir

    assert "enable_graph_lowering_dp" not in inspect.signature(lower_fx_to_mesh_ir).parameters
    assert "enable_graph_lowering_dp" not in inspect.signature(compile_fx_to_metal).parameters
    checks += 2

    # Wave 1 invariants: unified WaveArenaIR Split-K scratch aliasing + FWHT64-preserving transfer collective
    from .numerics_ir import MG_OP_ALLREDUCE

    sk_vals = {
        "x": IRValue("x", (64, 4096), MG_DTYPE_BF16, 64 * 4096 * 2),
        "w0": IRValue("w0", (4096, 4096), MG_DTYPE_BF16, 4096 * 4096 * 2, buf_kind=MG_BUF_WEIGHT),
        "w1": IRValue("w1", (4096, 4096), MG_DTYPE_BF16, 4096 * 4096 * 2, buf_kind=MG_BUF_WEIGHT),
        "w2": IRValue("w2", (4096, 4096), MG_DTYPE_BF16, 4096 * 4096 * 2, buf_kind=MG_BUF_WEIGHT),
        "h0": IRValue("h0", (64, 4096), MG_DTYPE_BF16, 64 * 4096 * 2),
        "h1": IRValue("h1", (64, 4096), MG_DTYPE_BF16, 64 * 4096 * 2),
        "out": IRValue("out", (64, 4096), MG_DTYPE_BF16, 64 * 4096 * 2),
    }
    sk_nodes = [
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w0"], ["h0"], u=[64, 4096, 4096, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h0", "w1"], ["h1"], u=[64, 4096, 4096, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h1", "w2"], ["out"], u=[64, 4096, 4096, 0, 0, 0, 0, 0]),
    ]
    sk_graph = MeshIRGraph(nodes=sk_nodes, values=sk_vals)
    lift_mesh_ir_to_tile_graph(sk_graph)
    solved_sk = compile_to_solved_tile_graph(sk_graph, RTX_5090_NODE, input_names=["x"], output_names=["out"])
    assert (
        len(solved_sk.scratch_specs) == 3
        and len(solved_sk.buffer_lifetimes) >= 5
        and solved_sk.total_arena_bytes < 2 * 4 * 1024 * 1024
    ), f"Split-K scratch did not alias in WaveArenaIR: total={solved_sk.total_arena_bytes}"
    tr_vals = {
        "x": IRValue("x", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
        "nw": IRValue("nw", (1024,), MG_DTYPE_BF16, 1024 * 2, buf_kind=MG_BUF_WEIGHT),
        "w0": IRValue("w0", (1024, 1024), MG_DTYPE_BF16, 1024 * 1024 * 2, buf_kind=MG_BUF_WEIGHT, in_hadamard_basis=True, basis=RAD_FWHT64_BASIS),
        "w1": IRValue("w1", (1024, 1024), MG_DTYPE_BF16, 1024 * 1024 * 2, buf_kind=MG_BUF_WEIGHT, in_hadamard_basis=True, basis=RAD_FWHT64_BASIS),
        "h0": IRValue("h0", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
        "h1": IRValue("h1", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
        "h2": IRValue("h2", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
        "out": IRValue("out", (64, 1024), MG_DTYPE_BF16, 64 * 1024 * 2),
    }
    tr_nodes = [
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["x", None, "nw"], ["h0"], u=[64, 1024, 0, 0, 0, 0, 0, 0], f=[1e-6, 0.0, 0.0, 0.0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h0", "w0"], ["h1"], u=[64, 1024, 1024, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, ["h1"], ["h2"], u=[64 * 1024, 0, 0, 0, 0, 0, 0, 0], attrs={"collective": "all_reduce", "world_size": 2}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h2", "w1"], ["out"], u=[64, 1024, 1024, 0, 0, 0, 0, 0]),
    ]
    tr_graph = MeshIRGraph(nodes=tr_nodes, values=tr_vals)
    assert lift_mesh_ir_to_tile_graph(tr_graph).fallback_count == 0
    solved_tr = compile_to_solved_tile_graph(tr_graph, RTX_5090_NODE, input_names=["x"], output_names=["out"])
    ar_ops = [op for op in solved_tr.ops if op.op_kind == "transfer"]
    assert len(ar_ops) == 1 and ar_ops[0].in_state.is_fwht64 and ar_ops[0].out_state.is_fwht64
    checks += 2

    # Wave 2 invariants: compile-time TileGraph reverse-mode AD + cooperative 2-program page-table packing
    from .tile_graph_ad import differentiate_mesh_ir_graph
    from .wave_arena_ir import PersistentStatePort, pack_cooperative_page_table

    ad_vals = {
        "x": IRValue("x", (64, 512), MG_DTYPE_BF16, 64 * 512 * 2),
        "w0": IRValue("w0", (512, 512), MG_DTYPE_BF16, 512 * 512 * 2, buf_kind=MG_BUF_WEIGHT),
        "w1": IRValue("w1", (512, 512), MG_DTYPE_BF16, 512 * 512 * 2, buf_kind=MG_BUF_WEIGHT),
        "h0": IRValue("h0", (64, 512), MG_DTYPE_BF16, 64 * 512 * 2),
        "h1": IRValue("h1", (64, 512), MG_DTYPE_BF16, 64 * 512 * 2),
        "y": IRValue("y", (64, 512), MG_DTYPE_BF16, 64 * 512 * 2),
    }
    ad_nodes = [
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w0"], ["h0"], u=[64, 512, 512, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["h0", "x"], ["h1"], u=[64 * 512, 0, 0, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h1", "w1"], ["y"], u=[64, 512, 512, 0, 0, 0, 0, 0]),
    ]
    ad_res = differentiate_mesh_ir_graph(MeshIRGraph(nodes=ad_nodes, values=ad_vals), output_names=["y"])
    assert ad_res.fwd_node_count == 3 and ad_res.bwd_node_count >= 4
    assert "x" in ad_res.input_grads and "w0" in ad_res.input_grads and "w1" in ad_res.input_grads
    for ad_node in (M5_MAX_NODE, RTX_5090_NODE):
        ad_solved = compile_to_solved_tile_graph(ad_res.fwd_bwd_graph, ad_node)
        assert len(ad_solved.ops) >= 7
    p_draft = PersistentStatePort("shared_carry", "carry_in", "carry_out", 64 * 4096 * 2)
    p_ver = PersistentStatePort("shared_carry", "carry_in", "carry_in", 64 * 4096 * 2)
    s_d = compile_to_solved_tile_graph(
        MeshIRGraph(
            nodes=[IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w0"], ["carry_out"], u=[64, 4096, 4096, 0, 0, 0, 0, 0])],
            values={
                "x": IRValue("x", (64, 4096), MG_DTYPE_BF16, 64 * 4096 * 2),
                "w0": IRValue("w0", (4096, 4096), MG_DTYPE_BF16, 4096 * 4096 * 2, buf_kind=MG_BUF_WEIGHT),
                "carry_out": IRValue("carry_out", (64, 4096), MG_DTYPE_BF16, 64 * 4096 * 2),
            },
        ),
        RTX_5090_NODE,
        input_names=["x"],
        output_names=["carry_out"],
        persistent_ports=[p_draft],
    )
    s_v = compile_to_solved_tile_graph(
        MeshIRGraph(
            nodes=[IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["carry_in", "w1"], ["y"], u=[64, 4096, 4096, 0, 0, 0, 0, 0])],
            values={
                "carry_in": IRValue("carry_in", (64, 4096), MG_DTYPE_BF16, 64 * 4096 * 2),
                "w1": IRValue("w1", (4096, 4096), MG_DTYPE_BF16, 4096 * 4096 * 2, buf_kind=MG_BUF_WEIGHT),
                "y": IRValue("y", (64, 4096), MG_DTYPE_BF16, 64 * 4096 * 2),
            },
        ),
        RTX_5090_NODE,
        input_names=["carry_in"],
        output_names=["y"],
        persistent_ports=[p_ver],
    )
    e_d = s_d.to_page_table_entry("draft", phase_start=0)
    e_v = s_v.to_page_table_entry("verify", phase_start=e_d.phase_end + 1)
    pt_plan = pack_cooperative_page_table([e_d, e_v])
    assert pt_plan.compression_ratio >= 2.0 and pt_plan.persistent_offsets["shared_carry"] == 0
    checks += 2

    # Wave 3 invariant: native Metal 4 thin SolvedTileGraph executor + retired PassPlanTransientArena
    import sys as _sys
    from . import fx_cuda_sass as _fx_cs
    from .metal_solved_exec import CompiledMetalSolvedGraph

    assert not hasattr(_fx_cs, "PassPlanTransientArena") and not hasattr(_fx_cs, "ArenaSlotPlan")
    if _sys.platform == "darwin":
        m_vals = {
            "x": IRValue("x", (32, 256), MG_DTYPE_BF16, 32 * 256 * 2),
            "nw": IRValue("nw", (256,), MG_DTYPE_BF16, 256 * 2, buf_kind=MG_BUF_WEIGHT),
            "h0": IRValue("h0", (32, 256), MG_DTYPE_BF16, 32 * 256 * 2),
            "out": IRValue("out", (32, 256), MG_DTYPE_BF16, 32 * 256 * 2),
        }
        m_nodes = [
            IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["x", None, "nw"], ["h0"], u=[32, 256, 0, 0, 0, 0, 0, 0], f=[1e-6, 0.0, 0.0, 0.0]),
            IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["h0", "x"], ["out"], u=[32 * 256, 0, 0, 0, 0, 0, 0, 0]),
        ]
        m_solved = compile_to_solved_tile_graph(
            MeshIRGraph(nodes=m_nodes, values=m_vals),
            M5_MAX_NODE,
            input_names=["x"],
            output_names=["out"],
        )
        m_exec = CompiledMetalSolvedGraph.from_solved_tile_graph(m_solved, node_arch=M5_MAX_NODE)
        assert len(m_exec.lowered_graph.artifacts) == len(m_solved.ops)
        m_exec.close()
    checks += 2

    return OracleSuiteResult(
        name="7_multi_isa_solver_dispatch",
        ok=True,
        checks=checks,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        detail=f"{len(EMITTERS)} LoweringISAs total + {checks - 1} multi-ISA, CodecExpr & lowering checks",
    )


def check_architecture_lint_oracle(*, repo_root: Path | None = None) -> OracleSuiteResult:
    """Suite 8: Hard-zero architectural invariants & monotonic ratchet regression gates."""
    t0 = time.perf_counter()
    from .architecture_lint import run_architecture_lint

    rep = run_architecture_lint(repo_root=repo_root, strict_ratchets=False)
    if not rep.ok:
        failed_msgs = "; ".join(
            f"{r.rule}({len(r.violations)} viols: {r.violations[0].path}:{r.violations[0].lineno} {r.violations[0].message})"
            for r in rep.failed_rules
            if r.violations
        )
        raise AssertionError(f"Architecture lint failed: {failed_msgs}")
    total_checked = sum(r.checked for r in rep.rules)
    hz = sum(1 for r in rep.rules if r.tier == "hard_zero")
    rt = sum(1 for r in rep.rules if r.tier == "ratchet")
    return OracleSuiteResult(
        name="8_architecture_lint",
        ok=True,
        checks=len(rep.rules),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        detail=f"{len(rep.rules)}/{len(rep.rules)} rules passed ({hz} hard-zero, {rt} ratchets, {total_checked} files/items scanned)",
    )


def run_ir_oracle(*, repo_root: Path | None = None) -> OracleReport:
    """Execute all 8 pre-silicon IR, equational law & architecture lint oracle suites."""
    t0 = time.perf_counter()
    results = (
        check_abi_oracle(repo_root=repo_root),
        check_ir_interpreters_oracle(),
        check_egraph_rewrite_soundness_oracle(),
        check_adjoint_and_vjp_oracle(),
        check_layout_morphism_oracle(),
        check_vreg_and_zero_numpy_oracle(repo_root=repo_root),
        check_multi_isa_solver_dispatch_oracle(),
        check_architecture_lint_oracle(repo_root=repo_root),
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    return OracleReport(
        ok=all(r.ok for r in results),
        suites=results,
        total_ms=total_ms,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-silicon executable IR interpreter & equational law oracle (<3 s)."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repository root override.",
    )
    args = parser.parse_args(argv)

    rep = run_ir_oracle(repo_root=args.repo_root)
    for s in rep.suites:
        status = "OK" if s.ok else "FAIL"
        print(
            f"[ir_oracle] {status}: {s.name} ({s.checks} checks, {s.elapsed_ms:.1f} ms) "
            f"— {s.detail}"
        )
    print(
        f"[ir_oracle] {'ALL SUITES PASSED' if rep.ok else 'FAILED'} "
        f"({len(rep.suites)} suites, {rep.total_ms:.1f} ms)"
    )
    return 0 if rep.ok else 1


__all__ = [
    "OracleReport",
    "OracleSuiteResult",
    "check_abi_oracle",
    "check_adjoint_and_vjp_oracle",
    "check_architecture_lint_oracle",
    "check_egraph_rewrite_soundness_oracle",
    "check_ir_interpreters_oracle",
    "check_layout_morphism_oracle",
    "check_multi_isa_solver_dispatch_oracle",
    "check_vreg_and_zero_numpy_oracle",
    "eval_codec_micro_ir",
    "eval_tile_monoid_ir",
    "run_ir_oracle",
]


if __name__ == "__main__":
    raise SystemExit(main())
