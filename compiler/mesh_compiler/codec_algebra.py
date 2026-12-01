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
    OrthoKind,
    RAD_FWHT64_BASIS,
    StorageCodec,
)


def walsh_row_mask64(row_idx: int) -> int:
    """Return the exact 64-bit sign mask of the `row_idx % 64`-th Walsh-Hadamard row.

    Across any power-of-2 depth window `L = 2^m`, the XORed Rademacher masks
    `RAD_FWHT64_BASIS.rad_sign_mask ^ walsh_row_mask64(depth)` satisfy
    `sum_{l=0}^{L-1} s_l == 0`, forcing cross-layer bias correlation `rho_bar <= 0`
    at `+0.00 bpe` and zero extra runtime FLOPs.
    """
    r = int(row_idx) & 63
    mask = 0
    for j in range(64):
        if ((r & j).bit_count() & 1) != 0:
            mask |= 1 << j
    return mask


def antithetic_fwht64_basis(depth_idx: int, *, axis: int = -1) -> OrthoBasis:
    """Depth-indexed Walsh-antithetic Rademacher-FWHT64 basis (zero extra BPE)."""
    d = int(depth_idx) & 63
    return OrthoBasis(
        kind=OrthoKind.RADEMACHER_FWHT,
        axis=int(axis),
        block_size=64,
        block_origin=0,
        perm_id=None,
        rad_sign_mask=(RAD_FWHT64_BASIS.rad_sign_mask ^ walsh_row_mask64(d)),
        norm_factor=RAD_FWHT64_BASIS.norm_factor,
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


@dataclass(frozen=True)
class ResidualCode:
    """Recursive multi-stage static residual codec: W ≈ g * (Q_base(W) + Q_res(W - Q_base(W))).

    When `rank_r > 0`, `residual` encodes a rank-`r` spectral factor (U_r @ V_r^T) of the
    quantization defect `R = W - Q_base(W)`, annihilating Fisher-aligned outlier bias in
    `O(r*(N+K))` parameters (~0.1–0.3 bpe). When `mmse_gauge=True`, folds the exact
    Hilbert-projection gain `g = <W, W_hat> / ||W_hat||^2` so `<W - g*W_hat, g*W_hat> == 0`.
    """

    base: CodecExpr
    residual: CodecExpr
    rank_r: int = 0
    n_total: int = 0
    k_total: int = 0
    mmse_gauge: bool = True

    def label(self) -> str:
        g = "MMSE·" if self.mmse_gauge else ""
        if self.rank_r > 0:
            return f"{g}Residual({self.base.label()} ⊕ LR[r={self.rank_r}@{self.residual.label()}])"
        return f"{g}Residual({self.base.label()} ⊕ {self.residual.label()})"


@dataclass(frozen=True)
class RecurrentCarryCodec:
    """Recurrently-typed ΣΔ error-feedback product state H_t = (c_t, ξ_t) ∈ C_base × C_carry.

    Applies uniformly to ANY gated affine recurrence `h_{t+1} = a_t ⊙ h_t + u_t`:
      - Pre-Norm ResNets / MTP drafters: a_t ≡ 1
      - minGRU filtering probes: a_t = 1 - z_t
      - Diagonal SSM / EMA filters: a_t = exp(-Δ_t α)

    By Theorem 3 (`design/rate-distortion-resnet-fixed-points.md`), updating
    `s = a_t * (h_base + h_carry) + u_t; h_base' = Q_base(s); h_carry' = Q_carry(s - h_base')`
    telescopes first-order quantization bias identically (`h̃_T - h_T = -ξ_T`) and
    yields additive effective mantissa precision `b_base + b_carry` without dense FP32.
    """

    base: CodecExpr
    carry: CodecExpr
    decay_aware: bool = True
    block_size: int = 64

    def label(self) -> str:
        mode = "DecayΣΔ" if self.decay_aware else "ΣΔ"
        return f"{mode}({self.base.label()} × carry:{self.carry.label()})"


CodecExpr = (
    CodecAtom
    | OrthoWrap
    | SparseOutlierSplit
    | BlockSplitSum
    | SubspaceSplitSum
    | ResidualCode
    | RecurrentCarryCodec
)


@dataclass(frozen=True)
class OperatorMoments:
    """Local O(NK) distortion moments separating coherent bias from unbiased variance."""

    bpe: float
    bias_rms: float
    variance_eps: float
    cross_layer_rho: float
    lyapunov_shift: float
    snr_db: float

    def analytical_kl(
        self,
        *,
        depth_L: int = 1,
        temperature: float = 0.7,
        kappa_bias: float = 18.0,
        kappa_var: float = 14.0,
    ) -> float:
        """Theorem 2 closed-form on-policy KL bound at depth L and temperature T > 0."""
        t = max(float(temperature), 0.05)
        L = max(1, int(depth_L))
        # Coherent bias scales with max(0, rho_bar * L); antithetic bases drive rho_bar <= 0!
        coherent_factor = max(0.0, self.cross_layer_rho * float(L))
        bias_term = kappa_bias * coherent_factor * (self.bias_rms * self.bias_rms)
        var_term = kappa_var * self.variance_eps
        return (bias_term + var_term) / (2.0 * t * t)

    def lyapunov_stable(self, max_shift: float = 0.015) -> bool:
        return self.lyapunov_shift <= float(max_shift)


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
    if isinstance(expr, ResidualCode):
        b_base = effective_bpe(expr.base)
        b_res = effective_bpe(expr.residual)
        if expr.rank_r > 0 and expr.n_total > 0 and expr.k_total > 0:
            frac = float(expr.rank_r * (expr.n_total + expr.k_total)) / float(expr.n_total * expr.k_total)
            return b_base + frac * b_res
        return b_base + b_res
    if isinstance(expr, RecurrentCarryCodec):
        return effective_bpe(expr.base) + effective_bpe(expr.carry)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def _leaf_moments(expr: CodecExpr) -> tuple[float, float, float, float]:
    """Return `(bias_rms, variance_eps, cross_layer_rho, lyapunov_shift)` by structural recursion."""
    if isinstance(expr, CodecAtom):
        eps = 10.0 ** (-expr.snr_db / 10.0)
        if expr.kind == AtomKind.FP32:
            return (0.0, 1e-14, 0.0, 0.0)
        if expr.kind in (AtomKind.FP4_E2M1, AtomKind.FP8_E4M3):
            # Unrotated block-floating-point formats retain outlier-aligned bias & scale-jump shift
            b_rms = math.sqrt(eps) * (0.48 if expr.kind == AtomKind.FP4_E2M1 else 0.34)
            rho = 0.45 if expr.kind == AtomKind.FP4_E2M1 else 0.30
            lyap = 0.018 if expr.kind == AtomKind.FP4_E2M1 else 0.006
            return (b_rms, eps * 0.85, rho, lyap)
        # Integer leaves (assumed symmetric)
        b_rms = math.sqrt(eps) * 0.14
        return (b_rms, eps, 0.15, 0.004 * math.sqrt(eps) * 10.0)
    if isinstance(expr, OrthoWrap):
        b_in, eps_in, rho_in, lyap_in = _leaf_moments(expr.inner)
        if expr.basis == IDENTITY_BASIS and isinstance(expr.inner, CodecAtom) and expr.inner.is_orthogonal_friendly:
            return (b_in * 2.0, eps_in * 3.162, max(rho_in, 0.40), lyap_in * 2.5)
        # Walsh-antithetic basis (mask != default) cancels cross-layer bias correlation rho_bar <= 0!
        is_antithetic = (
            expr.basis.kind == OrthoKind.RADEMACHER_FWHT
            and expr.basis.rad_sign_mask != RAD_FWHT64_BASIS.rad_sign_mask
        )
        eff_rho = 0.0 if is_antithetic else min(rho_in, 0.12)
        return (b_in * 0.55, eps_in, eff_rho, lyap_in * 0.45)
    if isinstance(expr, SparseOutlierSplit):
        b_b, eps_b, rho_b, lyap_b = _leaf_moments(expr.bulk)
        b_o, eps_o, rho_o, lyap_o = _leaf_moments(expr.outlier)
        k_frac = min(0.85, 0.22 * expr.k_outliers)
        # Top-k exact outlier extraction zeroes the high-curvature outlier feedback!
        out_cut = max(0.15, 1.0 - 0.38 * expr.k_outliers)
        return (
            b_b * out_cut + k_frac * b_o,
            (1.0 - k_frac) * eps_b + k_frac * eps_o,
            min(rho_b, 0.08) + k_frac * rho_o,
            lyap_b * out_cut + k_frac * lyap_o,
        )
    if isinstance(expr, BlockSplitSum):
        tot = max(1, sum(s.width for s in expr.strata))
        b_acc = eps_acc = rho_acc = lyap_acc = 0.0
        for s in expr.strata:
            if s.width <= 0:
                continue
            w = float(s.width) / float(tot)
            bs, es, rs, ls = _leaf_moments(s.codec)
            b_acc += w * bs
            eps_acc += w * es
            rho_acc += w * rs
            lyap_acc += w * ls
        return (b_acc, eps_acc, rho_acc, lyap_acc)
    if isinstance(expr, SubspaceSplitSum):
        f_sub = min(1.0, float(expr.rank_r) / max(1.0, float(expr.k_total)))
        bs, es, rs, ls = _leaf_moments(expr.subspace)
        bc, ec, rc, lc = _leaf_moments(expr.complement)
        # Capturing the top-r singular subspace cuts coherent bias & Lyapunov shift dramatically
        return (
            f_sub * bs + (1.0 - f_sub) * bc * 0.25,
            f_sub * es + (1.0 - f_sub) * ec,
            rc * 0.25,
            f_sub * ls + (1.0 - f_sub) * lc * 0.20,
        )
    if isinstance(expr, ResidualCode):
        b_b, eps_b, rho_b, lyap_b = _leaf_moments(expr.base)
        b_r, eps_r, rho_r, lyap_r = _leaf_moments(expr.residual)
        # Second-stage residual code encodes R = W - Q_base(W): variance multiplies by residual distortion!
        if expr.rank_r > 0:
            # Low-rank spectral residual strips coherent outlier bias while leaving bulk tail variance
            r_eff = min(0.85, 0.35 + 0.02 * expr.rank_r)
            b_eff = b_b * (1.0 - r_eff) + b_r * r_eff
            eps_eff = eps_b * (1.0 - 0.55 * r_eff) + eps_b * eps_r
            lyap_eff = lyap_b * (1.0 - r_eff) + lyap_r * r_eff
        else:
            b_eff = b_b * math.sqrt(max(eps_r, 1e-12)) + b_r * math.sqrt(max(eps_b, 1e-12))
            eps_eff = eps_b * eps_r
            lyap_eff = lyap_b * math.sqrt(max(eps_r, 1e-12))
        if expr.mmse_gauge:
            b_eff *= 0.60
            lyap_eff *= 0.50
        return (b_eff, eps_eff, min(rho_b, rho_r) * 0.35, lyap_eff)
    if isinstance(expr, RecurrentCarryCodec):
        # Theorem 3: ΣΔ carry telescopes first-order bias identically -> second-order carry error only!
        _, eps_b, _, _ = _leaf_moments(expr.base)
        b_c, eps_c, _, lyap_c = _leaf_moments(expr.carry)
        eps_2nd = eps_b * eps_c
        return (b_c * math.sqrt(max(eps_b, 1e-12)), eps_2nd, 0.0, lyap_c * math.sqrt(max(eps_b, 1e-12)))
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def evaluate_operator_moments(
    expr: CodecExpr,
    *,
    channel_energies: Sequence[float] | None = None,
) -> OperatorMoments:
    """Compute local O(NK) bias/variance/Lyapunov moments for any recursive CodecExpr."""
    bpe = effective_bpe(expr)
    if isinstance(expr, BlockSplitSum) and channel_energies is not None and len(channel_energies) > 0:
        if expr.perm_indices and len(expr.perm_indices) == len(channel_energies):
            ordered = [float(channel_energies[i]) for i in expr.perm_indices]
        else:
            ordered = [float(x) for x in channel_energies]
        tot_e = max(sum(ordered), 1e-18)
        cursor = 0
        b2_acc = eps_acc = rho_acc = lyap_acc = 0.0
        for s in expr.strata:
            if s.width <= 0:
                continue
            seg_e = sum(ordered[cursor : cursor + s.width])
            cursor += s.width
            e_frac = seg_e / tot_e
            bs, es, rs, ls = _leaf_moments(s.codec)
            b2_acc += e_frac * (bs * bs)
            eps_acc += e_frac * es
            rho_acc += e_frac * rs
            lyap_acc += e_frac * ls
        b_rms = math.sqrt(max(b2_acc, 0.0))
        snr_db = 10.0 * math.log10(1.0 / max(eps_acc + b2_acc, 1e-30))
        return OperatorMoments(
            bpe=round(bpe, 3),
            bias_rms=b_rms,
            variance_eps=eps_acc,
            cross_layer_rho=rho_acc,
            lyapunov_shift=lyap_acc,
            snr_db=round(snr_db, 2),
        )
    b_rms, eps, rho, lyap = _leaf_moments(expr)
    snr_db = 10.0 * math.log10(1.0 / max(eps + b_rms * b_rms, 1e-30))
    return OperatorMoments(
        bpe=round(bpe, 3),
        bias_rms=b_rms,
        variance_eps=eps,
        cross_layer_rho=rho,
        lyapunov_shift=lyap,
        snr_db=round(snr_db, 2),
    )


def _leaf_noise_and_kl(expr: CodecExpr) -> tuple[float, float]:
    """Return `(relative_noise_variance_eps, analytical_kl_T1)` via local operator moments."""
    mom = evaluate_operator_moments(expr)
    return (mom.variance_eps + mom.bias_rms * mom.bias_rms, mom.analytical_kl(depth_L=3, temperature=1.0))


def evaluate_codec_expr(
    expr: CodecExpr,
    *,
    channel_energies: Sequence[float] | None = None,
    m: int = 8,
    n: int = 4096,
    k: int = 4096,
    bw_gbs: float = 800.0,
    depth_L: int = 3,
    temperature: float = 0.7,
) -> tuple[float, float, float, float]:
    """Compositional evaluation returning `(bpe, snr_db, analytical_kl, predicted_us)`."""
    mom = evaluate_operator_moments(expr, channel_energies=channel_energies)
    bpe = mom.bpe
    snr_db = mom.snr_db
    kl_val = mom.analytical_kl(depth_L=depth_L, temperature=temperature)

    # Calibrated roofline latency model over recursive strata (bytes / bw + dispatch + unpack cost)
    if isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        # MG_OP_BLOCK_SPLIT_PACK prologue + per-stratum dispatch barrier overhead
        t_us = 18.0 if len(active) > 1 else 0.0
        for s in active:
            _, _, _, ts = evaluate_codec_expr(
                s.codec, m=m, n=n, k=s.width, bw_gbs=bw_gbs, depth_L=depth_L, temperature=temperature
            )
            t_us += ts
    elif isinstance(expr, ResidualCode):
        _, _, _, t_base = evaluate_codec_expr(
            expr.base, m=m, n=n, k=k, bw_gbs=bw_gbs, depth_L=depth_L, temperature=temperature
        )
        if expr.rank_r > 0:
            # Tiny rank-r correction: X @ V_r^T ([M, r]) + (X V_r^T) @ U_r^T ([M, N])
            r_bytes = float(expr.rank_r * (n + k)) * (effective_bpe(expr.residual) / 8.0)
            t_us = t_base + max(r_bytes / (bw_gbs * 1e3), 2.5) + 3.0
        else:
            _, _, _, t_res = evaluate_codec_expr(
                expr.residual, m=m, n=n, k=k, bw_gbs=bw_gbs, depth_L=depth_L, temperature=temperature
            )
            t_us = t_base + t_res
    elif isinstance(expr, RecurrentCarryCodec):
        # Single fused MG_OP_RECURRENT_CARRY_STEP kernel: reads/writes base + carry once
        elem_bytes = float(m) * float(k) * (bpe / 8.0) * 2.0
        t_us = max(elem_bytes / (bw_gbs * 1e3), 1.5) + 1.5
    else:
        w_bytes = float(n) * float(k) * (bpe / 8.0)
        x_bytes = float(m) * float(k) * 2.0
        y_bytes = float(m) * float(n) * 2.0
        t_mem = (w_bytes + x_bytes + y_bytes) / (bw_gbs * 1e3)
        # Calibrated against M5 Ultra Metal 4 GEMV kernels (specialized fast-path vs generic scalar loop)
        if isinstance(expr, CodecAtom) and expr.kind == AtomKind.FP4_E2M1:
            t_us = max(t_mem, 2.0) + 2.1
        elif isinstance(expr, CodecAtom) and expr.kind == AtomKind.FP32:
            t_us = max(t_mem * 2.5, 4.0) + 4.0
        elif isinstance(expr, SparseOutlierSplit):
            t_us = max(t_mem * 3.8, 5.0) + 6.0
        elif isinstance(expr, OrthoWrap):
            t_us = max(t_mem * 2.4, 4.0) + 4.5
        else:
            t_us = max(t_mem * 1.4, 2.5) + 2.5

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
    allow_residual_code: bool = True,
    depth_L: int = 3,
    depth_idx: int = 0,
    temperature: float = 0.7,
    max_lyapunov_shift: float = 0.015,
    bw_gbs: float = 800.0,
) -> CodecSynthesisResult:
    """Closed-form synthesizer over recursive CodecExpr trees (zero dense BF16/FP16!).

    Uses Theorem 2's local O(NK) operator-moment KL bound and Lyapunov stability gate
    (`design/rate-distortion-resnet-fixed-points.md`) over:
      - depth-indexed Walsh-antithetic `OrthoWrap(antithetic_fwht64_basis(depth_idx), ...)`
      - per-block `SparseOutlierSplit`
      - static multi-stage `ResidualCode(base ⊕ low-rank spectral residual)` with MMSE gauge
      - recursive multi-stratum `BlockSplitSum` with exact-FP32 outlier columns.
    """
    kt = int(k)
    nt = int(n)
    if channel_norms is not None and len(channel_norms) == kt:
        energies = [float(v) * float(v) for v in channel_norms]
    else:
        energies = [10.0 / ((i + 1) ** 1.15) for i in range(kt)]

    # Permutation placing bulk (lowest energy) first, mid next, highest-energy HP outliers last.
    # This matches MG_OP_BLOCK_SPLIT_PACK layout: [0..K_bulk) | [K_bulk..K_bulk+K_mid) | [..K).
    ranked_asc = tuple(sorted(range(kt), key=lambda idx: energies[idx]))

    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    fwht_i4 = OrthoWrap(basis, ATOM_INT4)
    fwht_i6 = OrthoWrap(basis, ATOM_INT6)
    fwht_i8 = OrthoWrap(basis, ATOM_INT8)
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

    # Static multi-stage ResidualCode candidates: low-rank spectral residual eliminates coherent
    # outlier bias + Lyapunov shift in ~0.1–0.3 bpe while preserving fast single-pass bulk GEMV!
    if allow_residual_code and min(nt, kt) >= 128:
        for base_c in (ATOM_FP4_E2M1, fwht_i4, fwht_i6):
            for r in (16, 32):
                if r * 4 < min(nt, kt):
                    candidates.append(
                        ResidualCode(
                            base=base_c,
                            residual=ATOM_INT8,
                            rank_r=r,
                            n_total=nt,
                            k_total=kt,
                            mmse_gauge=True,
                        )
                    )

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

    scored: list[tuple[CodecExpr, float, float, float, float, bool]] = []
    for expr in candidates:
        mom = evaluate_operator_moments(expr, channel_energies=energies)
        bpe, snr_db, kl_val, t_us = evaluate_codec_expr(
            expr,
            channel_energies=energies,
            m=m,
            n=nt,
            k=kt,
            bw_gbs=bw_gbs,
            depth_L=depth_L,
            temperature=temperature,
        )
        scored.append((expr, bpe, snr_db, kl_val, t_us, mom.lyapunov_stable(max_lyapunov_shift)))

    stable = [row for row in scored if row[5]] or scored
    feasible = [
        row
        for row in stable
        if row[2] >= float(min_snr_db)
        and row[3] <= float(max_kl)
        and (max_bpe is None or row[1] <= float(max_bpe))
    ]
    if feasible:
        best = min(feasible, key=lambda r: (r[4], r[3], r[1]))
    elif max_bpe is not None:
        fit = [row for row in stable if row[1] <= float(max_bpe)]
        if fit:
            min_kl = min(r[3] for r in fit)
            near_min_kl = [r for r in fit if r[3] <= max(min_kl * 1.25, min_kl + 5e-4)]
            best = min(near_min_kl, key=lambda r: (r[4], r[3], r[1]))
        else:
            best = min(stable, key=lambda r: (r[1], r[3]))
    else:
        best = min(stable, key=lambda r: (r[3], r[4]))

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
    "OperatorMoments",
    "OrthoWrap",
    "RecurrentCarryCodec",
    "ResidualCode",
    "SparseOutlierSplit",
    "SubspaceSplitSum",
    "antithetic_fwht64_basis",
    "effective_bpe",
    "evaluate_codec_expr",
    "evaluate_operator_moments",
    "lower_atom_to_storage_codec",
    "synthesize_codec_expr",
    "walsh_row_mask64",
]
