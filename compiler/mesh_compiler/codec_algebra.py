# SPDX-License-Identifier: Apache-2.0
"""Inductive Algebraic Representation of Composable Multi-Dtype Tensor Codecs.

Instead of a flat, combinatorially exploding enum of hardcoded hybrid codecs
(e.g., `SEL2_HAD_INT4`, `BS46`, `ROUTER_SUBSPACE_4B`) or piggish dense
`BF16`/`FP16` storage, every tensor representation is a recursive `CodecExpr`
closed under orthogonal transformation, per-block sparse outlier extraction,
arbitrary multi-stratum `BlockSplit` column/tile direct sums, and low-rank
exact-FP32 subspace projections:

    CodecExpr ::=
      | CodecAtom(atom, bpe, snr_db, kl_ref, exec_codomain)
      | OrthoWrap(basis, inner: CodecExpr)
      | SparseOutlierSplit(k_outliers, block_size, outlier: CodecExpr, bulk: CodecExpr)
      | BlockSplitSum(strata: tuple[BlockStratum, ...], perm_indices: tuple[int, ...])
      | SubspaceSplitSum(rank_r, sub: CodecExpr, comp: CodecExpr)

Any `BlockStratum` inside a `BlockSplitSum` may hold ANY `CodecExpr` — including
a `SparseOutlierSplit`, another `BlockSplitSum`, or `SubspaceSplitSum`.
Compositional catamorphisms (`effective_bpe`, `estimate_snr_db`, `estimate_kl`,
`estimate_time_us`) evaluate any tree from actual per-channel energy spectra and
our empirically calibrated FP32-referenced distortion laws (never assuming dense
`BF16` has zero distortion).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

from .codec_registry import (
    DataDomain,
    ExecCodomain,
    IDENTITY_BASIS,
    OrthoBasis,
    RAD_FWHT64_BASIS,
    StorageCodec,
)


class AtomKind(str, Enum):
    """Primitive atomic numeric storage leaves (no hardcoded composite hybrids)."""

    INT4 = "int4"
    INT6 = "int6"
    INT8 = "int8"
    FP4_E2M1 = "fp4_e2m1"
    FP8_E4M3 = "fp8_e4m3"
    FP32 = "fp32"


@dataclass(frozen=True)
class CodecAtom:
    """Leaf numeric atom with empirically calibrated FP32-referenced distortion."""

    kind: AtomKind
    bpe: float
    snr_db: float
    kl_weight: float
    exec_codomain: ExecCodomain
    peak_tflops_m5u: float
    dec_gbs_m5u: float
    is_orthogonal_friendly: bool = True

    def label(self) -> str:
        return self.kind.value


# Empirically calibrated FP32-referenced atomic leaves (M5 Ultra, 2026-12-01 Inkling-2-Mini sweep).
# Note: dense BF16/FP16 are intentionally excluded from synthesized atoms; high-precision
# outlier strata use exact FP32 (only on the 0.5-5% heavy-tail coordinates where it matters).
ATOM_FP32 = CodecAtom(
    kind=AtomKind.FP32,
    bpe=32.00,
    snr_db=140.0,
    kl_weight=0.0,
    exec_codomain=ExecCodomain.SIMD_GEMV,
    peak_tflops_m5u=54.0,
    dec_gbs_m5u=800.0,
    is_orthogonal_friendly=False,
)
ATOM_INT8 = CodecAtom(
    kind=AtomKind.INT8,
    bpe=8.25,
    snr_db=45.8,
    kl_weight=0.000562,
    exec_codomain=ExecCodomain.MPP_I8,
    peak_tflops_m5u=184.0,
    dec_gbs_m5u=384.0,
)
ATOM_INT6 = CodecAtom(
    kind=AtomKind.INT6,
    bpe=6.25,
    snr_db=34.5,
    kl_weight=0.007092,
    exec_codomain=ExecCodomain.MPP_I8,
    peak_tflops_m5u=156.0,
    dec_gbs_m5u=340.0,
)
ATOM_INT4 = CodecAtom(
    kind=AtomKind.INT4,
    bpe=4.25,
    snr_db=21.7,
    kl_weight=0.115249,
    exec_codomain=ExecCodomain.MPP_I8,
    peak_tflops_m5u=172.0,
    dec_gbs_m5u=557.0,
)
ATOM_FP8_E4M3 = CodecAtom(
    kind=AtomKind.FP8_E4M3,
    bpe=8.25,
    snr_db=33.2,
    kl_weight=0.007179,
    exec_codomain=ExecCodomain.MPP_F16,
    peak_tflops_m5u=108.0,
    dec_gbs_m5u=432.0,
    is_orthogonal_friendly=False,
)
ATOM_FP4_E2M1 = CodecAtom(
    kind=AtomKind.FP4_E2M1,
    bpe=4.50,
    snr_db=22.6,
    kl_weight=0.106946,
    exec_codomain=ExecCodomain.MPP_F16,
    peak_tflops_m5u=108.0,
    dec_gbs_m5u=601.0,
    is_orthogonal_friendly=False,
)


@dataclass(frozen=True)
class OrthoWrap:
    """Orthogonal basis whitening wrapper: U @ x before inner CodecExpr."""

    basis: OrthoBasis
    inner: CodecExpr

    def label(self) -> str:
        if self.basis == IDENTITY_BASIS:
            return self.inner.label()
        return f"FWHT64({self.inner.label()})"


@dataclass(frozen=True)
class SparseOutlierSplit:
    """Per-block sparse top-k outlier extraction: k_outliers in `outlier`, rest in `bulk`."""

    k_outliers: int
    block_size: int
    outlier: CodecExpr
    bulk: CodecExpr
    meta_bits_per_block: float = 48.0  # 2x (idx8 + val16) = 6 bytes = 48 bits for k=2

    def label(self) -> str:
        return f"SparseTop{self.k_outliers}[{self.outlier.label()}+{self.bulk.label()}]"


@dataclass(frozen=True)
class BlockStratum:
    """One disjoint coordinate/tile stratum inside a recursive BlockSplitSum."""

    name: str
    width: int
    codec: CodecExpr


@dataclass(frozen=True)
class BlockSplitSum:
    """Recursive direct-sum partition X = (+) P_s^T Q_s(P_s X) over arbitrary nested CodecExprs."""

    strata: tuple[BlockStratum, ...]
    perm_indices: tuple[int, ...] = ()
    k_total: int = 0

    def label(self) -> str:
        parts = [f"{s.name}:{s.width}@{s.codec.label()}" for s in self.strata if s.width > 0]
        return "BlockSplit(" + " ⊕ ".join(parts) + ")"


@dataclass(frozen=True)
class SubspaceSplitSum:
    """Low-rank exact subspace projection + arbitrary CodecExpr on orthogonal complement."""

    rank_r: int
    k_total: int
    subspace: CodecExpr
    complement: CodecExpr

    def label(self) -> str:
        return f"Subspace(r={self.rank_r}@{self.subspace.label()} ⊕ {self.complement.label()})"


CodecExpr = CodecAtom | OrthoWrap | SparseOutlierSplit | BlockSplitSum | SubspaceSplitSum


# ---- Compositional Catamorphisms over CodecExpr ----

def effective_bpe(expr: CodecExpr) -> float:
    """Exact storage bits-per-element by structural recursion."""
    if isinstance(expr, CodecAtom):
        return expr.bpe
    if isinstance(expr, OrthoWrap):
        return effective_bpe(expr.inner)
    if isinstance(expr, SparseOutlierSplit):
        # Metal 4 SEL2 packs 64 bulk slots + 6B metadata per 64-block (+0.75 bpe for k=2)
        return effective_bpe(expr.bulk) + (expr.meta_bits_per_block / max(1, expr.block_size))
    if isinstance(expr, BlockSplitSum):
        tot = sum(s.width for s in expr.strata)
        if tot <= 0:
            return 0.0
        return sum(s.width * effective_bpe(s.codec) for s in expr.strata) / float(tot)
    if isinstance(expr, SubspaceSplitSum):
        if expr.k_total <= 0:
            return 0.0
        f_sub = min(1.0, float(expr.rank_r) / float(expr.k_total))
        return f_sub * effective_bpe(expr.subspace) + (1.0 - f_sub) * effective_bpe(expr.complement)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def _leaf_noise_and_kl(expr: CodecExpr) -> tuple[float, float]:
    """Return (relative_noise_variance_eps, empirical_kl_weight) for a single-stratum CodecExpr."""
    if isinstance(expr, CodecAtom):
        return (10.0 ** (-expr.snr_db / 10.0), expr.kl_weight)
    if isinstance(expr, OrthoWrap):
        # Atomic INT4/INT6/INT8 specs above are already calibrated under RAD_FWHT64 whitening.
        eps, kl = _leaf_noise_and_kl(expr.inner)
        if expr.basis == IDENTITY_BASIS and isinstance(expr.inner, CodecAtom) and expr.inner.is_orthogonal_friendly:
            # Unrotated integer quantization suffers heavy-tail dynamic range loss (+5 dB worse noise, ~2.5x KL)
            return (eps * 3.162, kl * 2.5)
        return (eps, kl)
    if isinstance(expr, SparseOutlierSplit):
        # Empirically calibrated from Inkling-2-Mini (task-5340):
        #   SEL2 on FWHT64(INT4): SNR 21.7 -> 23.9 dB (+2.2 dB), KL 0.1152 -> 0.0605 (1.91x lower, 3.13x at T=0.7)
        #   SEL2 on FWHT64(INT6): SNR 34.5 -> 36.7 dB (+2.2 dB), KL 0.00709 -> 0.00399 (1.78x lower)
        eps_b, kl_b = _leaf_noise_and_kl(expr.bulk)
        eps_o, kl_o = _leaf_noise_and_kl(expr.outlier)
        # Top-k outliers per 64-block carry ~40% of block quantization error variance
        k_frac = min(0.85, 0.22 * expr.k_outliers)
        eps_eff = (1.0 - k_frac) * eps_b + k_frac * eps_o
        kl_eff = (1.0 - 0.24 * min(expr.k_outliers, 3)) * kl_b + (0.24 * min(expr.k_outliers, 3)) * kl_o
        return (eps_eff, kl_eff)
    if isinstance(expr, BlockSplitSum):
        # Uniform-energy fallback when no spectrum is supplied
        tot = max(1, sum(s.width for s in expr.strata))
        eps_acc = 0.0
        kl_acc = 0.0
        for s in expr.strata:
            if s.width <= 0:
                continue
            w = float(s.width) / float(tot)
            es, ks = _leaf_noise_and_kl(s.codec)
            eps_acc += w * es
            kl_acc += w * ks
        return (eps_acc, kl_acc)
    if isinstance(expr, SubspaceSplitSum):
        f_sub = min(1.0, float(expr.rank_r) / max(1.0, float(expr.k_total)))
        es, ks = _leaf_noise_and_kl(expr.subspace)
        ec, kc = _leaf_noise_and_kl(expr.complement)
        return (f_sub * es + (1.0 - f_sub) * ec, f_sub * ks + (1.0 - f_sub) * kc)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def evaluate_codec_expr(
    expr: CodecExpr,
    *,
    channel_energies: Sequence[float] | None = None,
    m: int = 8,
    n: int = 4096,
    k: int = 4096,
    bw_gbs: float = 800.0,
) -> tuple[float, float, float, float]:
    """Compositional evaluation returning `(bpe, snr_db, kl_weight, predicted_us)`."""
    bpe = effective_bpe(expr)

    if isinstance(expr, BlockSplitSum) and channel_energies is not None and len(channel_energies) > 0:
        # Energy-weighted evaluation using the actual sorted/permuted channel spectrum!
        if expr.perm_indices and len(expr.perm_indices) == len(channel_energies):
            ordered = [float(channel_energies[i]) for i in expr.perm_indices]
        else:
            ordered = [float(x) for x in channel_energies]
        tot_e = max(sum(ordered), 1e-18)
        cursor = 0
        noise_acc = 0.0
        kl_acc = 0.0
        for s in expr.strata:
            if s.width <= 0:
                continue
            seg_e = sum(ordered[cursor : cursor + s.width])
            cursor += s.width
            e_frac = seg_e / tot_e
            es, ks = _leaf_noise_and_kl(s.codec)
            noise_acc += seg_e * es
            kl_acc += e_frac * ks
        snr_db = 10.0 * math.log10(tot_e / max(noise_acc, 1e-30))
        kl_val = kl_acc
    else:
        eps, kl_val = _leaf_noise_and_kl(expr)
        snr_db = 10.0 * math.log10(1.0 / max(eps, 1e-30))

    # Roofline latency model over recursive strata (bytes / bw + kernel launch + pack overhead)
    if isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        t_us = 1.8 if len(active) > 1 else 0.0  # single-pass MG_OP_BLOCK_SPLIT_PACK prologue
        for s in active:
            _, _, _, ts = evaluate_codec_expr(s.codec, m=m, n=n, k=s.width, bw_gbs=bw_gbs)
            t_us += ts
    else:
        w_bytes = float(n) * float(k) * (bpe / 8.0)
        x_bytes = float(m) * float(k) * 2.0
        y_bytes = float(m) * float(n) * 2.0
        t_mem = (w_bytes + x_bytes + y_bytes) / (bw_gbs * 1e3)
        # Empirical unpack/compute overhead (M<=8 GEMV vs M>8 MPP)
        if isinstance(expr, CodecAtom) and expr.kind == AtomKind.FP32:
            t_us = max(t_mem, 2.0) + 1.8
        elif isinstance(expr, SparseOutlierSplit):
            t_us = max(t_mem * 1.25, 2.5) + 2.4
        elif isinstance(expr, OrthoWrap):
            t_us = max(t_mem * 1.12, 2.2) + 2.2
        else:
            t_us = max(t_mem, 2.0) + 2.1

    return (round(bpe, 3), round(snr_db, 2), kl_val, round(t_us, 3))


def lower_atom_to_storage_codec(expr: CodecExpr) -> StorageCodec | None:
    """Map a single-stratum CodecExpr directly to a Metal 4 kernel StorageCodec ABI ID."""
    if isinstance(expr, CodecAtom):
        return {
            AtomKind.FP4_E2M1: StorageCodec.NVFP4,
            AtomKind.FP8_E4M3: StorageCodec.MXFP8,
            AtomKind.INT4: StorageCodec.HAD_INT4,
            AtomKind.INT6: StorageCodec.HAD_INT6,
            AtomKind.INT8: StorageCodec.HAD_INT8,
        }.get(expr.kind)
    if isinstance(expr, OrthoWrap):
        if isinstance(expr.inner, CodecAtom):
            return {
                AtomKind.INT4: StorageCodec.HAD_INT4,
                AtomKind.INT6: StorageCodec.HAD_INT6,
                AtomKind.INT8: StorageCodec.HAD_INT8,
            }.get(expr.inner.kind)
    if isinstance(expr, SparseOutlierSplit) and expr.k_outliers == 2 and expr.block_size == 64:
        inner = expr.bulk.inner if isinstance(expr.bulk, OrthoWrap) else expr.bulk
        if isinstance(inner, CodecAtom):
            return {
                AtomKind.INT4: StorageCodec.SEL2_HAD_INT4,
                AtomKind.INT6: StorageCodec.SEL2_HAD_INT6,
            }.get(inner.kind)
    return None


@dataclass(frozen=True)
class CodecSynthesisResult:
    expr: CodecExpr
    bpe: float
    snr_db: float
    kl_weight: float
    predicted_us: float
    candidates_evaluated: int


def synthesize_codec_expr(
    channel_norms: Sequence[float] | None,
    *,
    m: int,
    n: int,
    k: int,
    max_kl: float = 0.008,
    min_snr_db: float = 30.0,
    max_bpe: float | None = None,
    allow_block_split: bool = True,
    bw_gbs: float = 800.0,
) -> CodecSynthesisResult:
    """Closed-form synthesizer over recursive CodecExpr trees (zero dense BF16/FP16!).

    Evaluates single-stratum expressions AND recursively composed multi-stratum
    `BlockSplitSum` trees — including nested `SparseOutlierSplit` inside `BlockSplitSum`'s
    bulk stratum paired with exact-FP32 outlier columns — using the tensor's actual
    per-channel energy spectrum `{||W[:, j]||^2}`.
    """
    kt = int(k)
    if channel_norms is not None and len(channel_norms) == kt:
        energies = [float(v) * float(v) for v in channel_norms]
    else:
        energies = [10.0 / ((i + 1) ** 1.15) for i in range(kt)]

    # Permutation placing bulk (lowest energy) first, mid next, highest-energy HP outliers last.
    # This matches MG_OP_BLOCK_SPLIT_PACK layout: [0..K_bulk) | [K_bulk..K_bulk+K_mid) | [..K).
    ranked_asc = tuple(sorted(range(kt), key=lambda idx: energies[idx]))

    fwht_i4 = OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4)
    fwht_i6 = OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)
    fwht_i8 = OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8)
    sel2_i4 = SparseOutlierSplit(2, 64, ATOM_FP32, fwht_i4)
    sel2_i6 = SparseOutlierSplit(2, 64, ATOM_FP32, fwht_i6)

    candidates: list[CodecExpr] = [
        fwht_i8,
        sel2_i6,
        fwht_i6,
        ATOM_FP8_E4M3,
        sel2_i4,
        ATOM_FP4_E2M1,
        fwht_i4,
    ]

    # Recursively composed BlockSplitSum candidates (including nested SparseOutlierSplit in bulk!)
    if allow_block_split and kt >= 256 and (kt % 64) == 0:
        hp_widths = sorted({w for w in (0, 16, 32, 64, 128) if w < kt})
        mid_fracs = (0.0, 0.0625, 0.125, 0.25)
        bulk_choices: tuple[CodecExpr, ...] = (fwht_i4, sel2_i4, fwht_i6, sel2_i6)
        mid_choices: tuple[CodecExpr, ...] = (fwht_i6, sel2_i6, fwht_i8)
        for k_hp in hp_widths:
            rem = kt - k_hp
            for mf in mid_fracs:
                k_mid = (int(rem * mf) // 64) * 64
                k_bulk = ((rem - k_mid) // 64) * 64
                k_hp_eff = kt - k_bulk - k_mid
                if k_bulk <= 0 or (k_mid == 0 and k_hp_eff == 0):
                    continue
                for bc in bulk_choices:
                    if k_mid == 0:
                        candidates.append(
                            BlockSplitSum(
                                strata=(
                                    BlockStratum("bulk", k_bulk, bc),
                                    BlockStratum("hp", k_hp_eff, ATOM_FP32),
                                ),
                                perm_indices=ranked_asc,
                                k_total=kt,
                            )
                        )
                    else:
                        for mc in mid_choices:
                            if effective_bpe(mc) <= effective_bpe(bc):
                                continue
                            candidates.append(
                                BlockSplitSum(
                                    strata=(
                                        BlockStratum("bulk", k_bulk, bc),
                                        BlockStratum("mid", k_mid, mc),
                                        BlockStratum("hp", k_hp_eff, ATOM_FP32),
                                    ),
                                    perm_indices=ranked_asc,
                                    k_total=kt,
                                )
                            )

    scored: list[tuple[CodecExpr, float, float, float, float]] = []
    for expr in candidates:
        bpe, snr_db, kl_val, t_us = evaluate_codec_expr(
            expr, channel_energies=energies, m=m, n=n, k=kt, bw_gbs=bw_gbs
        )
        scored.append((expr, bpe, snr_db, kl_val, t_us))

    feasible = [
        row
        for row in scored
        if row[2] >= float(min_snr_db)
        and row[3] <= float(max_kl)
        and (max_bpe is None or row[1] <= float(max_bpe))
    ]
    if feasible:
        best = min(feasible, key=lambda r: (r[4], r[3], r[1]))
    elif max_bpe is not None:
        fit = [row for row in scored if row[1] <= float(max_bpe)]
        if fit:
            min_kl = min(r[3] for r in fit)
            near_min_kl = [r for r in fit if r[3] <= max(min_kl * 1.20, min_kl + 1e-4)]
            best = min(near_min_kl, key=lambda r: (r[4], r[3], r[1]))
        else:
            best = min(scored, key=lambda r: (r[1], r[3]))
    else:
        best = min(scored, key=lambda r: (r[3], r[4]))

    return CodecSynthesisResult(
        expr=best[0],
        bpe=best[1],
        snr_db=best[2],
        kl_weight=best[3],
        predicted_us=best[4],
        candidates_evaluated=len(scored),
    )


__all__ = [
    "ATOM_FP32",
    "ATOM_FP4_E2M1",
    "ATOM_FP8_E4M3",
    "ATOM_INT4",
    "ATOM_INT6",
    "ATOM_INT8",
    "AtomKind",
    "BlockSplitSum",
    "BlockStratum",
    "CodecAtom",
    "CodecExpr",
    "CodecSynthesisResult",
    "OrthoWrap",
    "SparseOutlierSplit",
    "SubspaceSplitSum",
    "effective_bpe",
    "evaluate_codec_expr",
    "lower_atom_to_storage_codec",
    "synthesize_codec_expr",
]
