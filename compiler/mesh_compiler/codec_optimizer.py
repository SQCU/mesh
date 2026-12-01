# SPDX-License-Identifier: Apache-2.0
"""Global Multi-Layer Higher-Order Codec Composition Optimizer & Offline Packers.

Builds on ``hardware_model.NodeArch`` and ``codec_algebra.CodecExpr`` to provide:
  1. Global multi-layer Lagrangian / convex-hull bit & latency allocation across
     an entire network (``optimize_network_codecs``), replacing greedy per-layer
     thresholds with globally Pareto-optimal Fisher-weighted composition.
  2. Real offline parameter compression algorithms that compose multiplicatively
     at +0.00 bpe / +0.00 us runtime cost:
       - ``solve_diagonal_gauge``: SmoothQuant/AWQ diagonal pre-conditioning
         foldable into preceding RMSNorm/LayerNorm weights.
       - ``quantize_block64_ldlq``: Block-64 Cholesky LDLQ Hessian-weighted
         error-diffusion rounding for uniform INT4/INT6/INT8 and Lloyd-Max
         16-level Gaussian ``LUT4_16``.
       - ``pack_residual_svd_mmse``: Low-rank spectral defect factorization +
         exact Hilbert-projection MMSE gauge for ``ResidualCode``.
       - ``fwht64_antithetic_torch``: Depth-indexed Walsh-antithetic FWHT-64
         for O(sqrt(L)) cross-layer coherent bias cancellation.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .codec_algebra import (
    ATOM_FP4_E2M1,
    ATOM_FP8_E4M3,
    ATOM_FP32,
    ATOM_INT4,
    ATOM_INT6,
    ATOM_INT8,
    ATOM_LUT4_16,
    BlockSplitSum,
    BlockStratum,
    CodecExpr,
    DiagonalGauge,
    OrthoWrap,
    RecurrentCarryCodec,
    ResidualCode,
    RoundingMode,
    SparseOutlierSplit,
    SubspaceSplitSum,
    antithetic_fwht64_basis,
    effective_bpe,
    evaluate_codec_expr,
    evaluate_operator_moments,
    walsh_row_mask64,
)
from .codec_registry import RAD_FWHT64_BASIS
from .hardware_model import (
    HwOperand,
    M5_ULTRA_NODE,
    NodeArch,
    get_node_arch,
)

# Exact 16-level standard-Gaussian Lloyd-Max codebook matching rdma/mesh-kvcodec.h:353
LLOYD_MAX_G16: tuple[float, ...] = (
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9424, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9424,
     1.2562,  1.6180,  2.0690,  2.7326,
)


# ---------------------------------------------------------------------------
# 1. Global Multi-Layer Lagrangian / Convex-Hull Network Composition Optimizer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LayerCodecSpec:
    """Per-layer / per-projection specification for whole-network codec synthesis."""

    name: str
    layer_idx: int
    m: int
    n: int
    k: int
    fisher_sensitivity: float = 1.0
    channel_norms: tuple[float, ...] | None = None
    is_recurrent: bool = False
    allow_diagonal_gauge: bool = True
    allow_subspace_split: bool = False


@dataclass(frozen=True)
class LayerCodecCandidate:
    """One Pareto-undominated composed ``CodecExpr`` point for a single layer."""

    expr: CodecExpr
    bpe: float
    total_bytes: float
    snr_db: float
    weighted_kl: float
    time_us: float
    lyapunov_shift: float


@dataclass(frozen=True)
class LayerCodecAssignment:
    """Selected composed ``CodecExpr`` (+ optional ``RecurrentCarryCodec``) for one layer."""

    name: str
    layer_idx: int
    depth_idx: int
    expr: CodecExpr
    carry_codec: RecurrentCarryCodec | None
    bpe: float
    total_bytes: float
    snr_db: float
    weighted_kl: float
    time_us: float


@dataclass(frozen=True)
class NetworkCodecPlan:
    """Globally optimal multi-layer codec composition plan on ``NodeArch``."""

    node_sku: str
    assignments: tuple[LayerCodecAssignment, ...]
    avg_bpe: float
    total_weight_bytes: float
    total_weighted_kl: float
    total_time_us: float
    all_lyapunov_stable: bool


def _lower_convex_hull_kl_vs_cost(
    pts: list[LayerCodecCandidate],
    cost_key: str = "total_bytes",
) -> list[LayerCodecCandidate]:
    """Return lower convex hull minimizing ``(cost, weighted_kl)`` sorted by ascending cost."""
    # Deduplicate by cost (keeping min KL at each cost) and prune dominated points.
    ordered = sorted(pts, key=lambda p: (getattr(p, cost_key), p.weighted_kl, p.time_us))
    pareto: list[LayerCodecCandidate] = []
    best_kl = math.inf
    for p in ordered:
        if p.weighted_kl < best_kl - 1e-12:
            pareto.append(p)
            best_kl = p.weighted_kl
    if len(pareto) <= 2:
        return pareto
    hull: list[LayerCodecCandidate] = []
    for p in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            ca, cb, cp = getattr(a, cost_key), getattr(b, cost_key), getattr(p, cost_key)
            # Slope (kl_b - kl_a) / (cb - ca) must be strictly increasing (less negative).
            lhs = (b.weighted_kl - a.weighted_kl) * (cp - cb)
            rhs = (p.weighted_kl - b.weighted_kl) * (cb - ca)
            if lhs >= rhs:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def _build_layer_frontier(
    spec: LayerCodecSpec,
    node: NodeArch,
    *,
    depth_L: int,
    depth_idx: int,
    temperature: float,
    max_lyapunov_shift: float,
    allow_ldlq: bool,
    allow_lut_atoms: bool,
    cost_objective: str,
) -> list[LayerCodecCandidate]:
    """Generate the Pareto lower-convex-hull of higher-order ``CodecExpr``s for one layer."""
    nt, kt, mt = int(spec.n), int(spec.k), int(spec.m)
    if spec.channel_norms is not None and len(spec.channel_norms) == kt:
        energies = [float(v) * float(v) for v in spec.channel_norms]
    else:
        energies = [10.0 / ((i + 1) ** 1.15) for i in range(kt)]
    ranked_asc = tuple(sorted(range(kt), key=lambda i: energies[i]))

    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    rmode = RoundingMode.LDLQ_HESSIAN if allow_ldlq else RoundingMode.RTN

    a_i4 = ATOM_INT4.with_rounding(rmode)
    a_i6 = ATOM_INT6.with_rounding(rmode)
    a_i8 = ATOM_INT8.with_rounding(rmode)
    a_fp4 = ATOM_FP4_E2M1.with_rounding(rmode)
    a_fp8 = ATOM_FP8_E4M3.with_rounding(rmode)
    a_lut4 = ATOM_LUT4_16.with_rounding(rmode)

    def _g(ex: CodecExpr) -> CodecExpr:
        return DiagonalGauge(ex, alpha=0.5, folded_into_norm=True) if spec.allow_diagonal_gauge else ex

    fwht_i4 = _g(OrthoWrap(basis, a_i4))
    fwht_i6 = _g(OrthoWrap(basis, a_i6))
    fwht_i8 = _g(OrthoWrap(basis, a_i8))
    fwht_lut4 = _g(OrthoWrap(basis, a_lut4))
    g_fp4 = _g(a_fp4)
    g_fp8 = _g(a_fp8)

    sel2_i4 = SparseOutlierSplit(2, 64, ATOM_FP32, fwht_i4)
    sel2_i6 = SparseOutlierSplit(2, 64, ATOM_FP32, fwht_i6)

    cands: list[CodecExpr] = [
        fwht_i4,
        g_fp4,
        sel2_i4,
        fwht_i6,
        sel2_i6,
        g_fp8,
        fwht_i8,
    ]
    if allow_lut_atoms:
        cands.extend([fwht_lut4, SparseOutlierSplit(2, 64, ATOM_FP32, fwht_lut4)])

    # Higher-order ResidualCode (both low-rank SVD and 2-term full-rank)
    if min(nt, kt) >= 128:
        res_bases = [g_fp4, fwht_i4, fwht_i6] + ([fwht_lut4] if allow_lut_atoms else [])
        for bc in res_bases:
            for r in (16, 32):
                if r * 4 < min(nt, kt):
                    cands.append(
                        ResidualCode(base=bc, residual=ATOM_INT8, rank_r=r, n_total=nt, k_total=kt, mmse_gauge=True)
                    )
        cands.append(ResidualCode(base=g_fp4, residual=g_fp4, rank_r=0, n_total=nt, k_total=kt, mmse_gauge=True))

    # Higher-order SubspaceSplitSum (exact sensitive subspace + compressed complement)
    if spec.allow_subspace_split and kt >= 256:
        for r in (16, 32, 64):
            if r * 8 <= kt:
                for comp in (fwht_i4, sel2_i4, fwht_i6, g_fp4):
                    cands.append(SubspaceSplitSum(rank_r=r, k_total=kt, subspace=ATOM_FP32, complement=comp))

    # Nested BlockSplitSum (including ResidualCode & SparseOutlierSplit bulk with k_hp=0 and k_hp>0)
    if kt >= 256 and (kt % 64) == 0:
        bulk_opts: list[CodecExpr] = [fwht_i4, sel2_i4, g_fp4]
        if allow_lut_atoms:
            bulk_opts.append(fwht_lut4)
        if min(nt, kt) >= 256:
            bulk_opts.append(
                ResidualCode(
                    base=g_fp4 if node.supports_mma(HwOperand.FP4) else fwht_i4,
                    residual=ATOM_INT8,
                    rank_r=16,
                    n_total=nt,
                    k_total=kt,
                    mmse_gauge=True,
                )
            )
        for k_hp in (0, 64):
            if k_hp >= kt:
                continue
            rem = kt - k_hp
            for mf in (0.125, 0.25):
                k_mid = (int(rem * mf) // 64) * 64
                k_bulk = ((rem - k_mid) // 64) * 64
                k_hp_eff = kt - k_bulk - k_mid
                if k_bulk <= 0 or k_mid <= 0:
                    continue
                for bc in bulk_opts:
                    for mc in (fwht_i6, fwht_i8):
                        if effective_bpe(mc) <= effective_bpe(bc):
                            continue
                        strata = [BlockStratum("bulk", k_bulk, bc), BlockStratum("mid", k_mid, mc)]
                        if k_hp_eff > 0:
                            strata.append(BlockStratum("hp", k_hp_eff, ATOM_FP32))
                        cands.append(BlockSplitSum(strata=tuple(strata), perm_indices=ranked_asc, k_total=kt))

    n_params = float(nt * kt)
    pts: list[LayerCodecCandidate] = []
    stable_pts: list[LayerCodecCandidate] = []
    for ex in cands:
        mom = evaluate_operator_moments(ex, channel_energies=energies)
        bpe, snr_db, kl_val, t_us = evaluate_codec_expr(
            ex,
            channel_energies=energies,
            m=mt,
            n=nt,
            k=kt,
            node_arch=node,
            basis_hoisted=True,
            depth_L=depth_L,
            temperature=temperature,
        )
        cand = LayerCodecCandidate(
            expr=ex,
            bpe=bpe,
            total_bytes=n_params * (bpe / 8.0),
            snr_db=snr_db,
            weighted_kl=spec.fisher_sensitivity * kl_val,
            time_us=t_us,
            lyapunov_shift=mom.lyapunov_shift,
        )
        pts.append(cand)
        if mom.lyapunov_stable(max_lyapunov_shift):
            stable_pts.append(cand)

    pool = stable_pts or pts
    return _lower_convex_hull_kl_vs_cost(pool, cost_key=cost_objective)


def optimize_network_codecs(
    layers: Sequence[LayerCodecSpec],
    target: str | NodeArch = M5_ULTRA_NODE,
    *,
    max_avg_bpe: float | None = 5.5,
    max_total_bytes: float | None = None,
    max_total_kl: float | None = None,
    temperature: float = 0.7,
    max_lyapunov_shift: float = 0.015,
    allow_ldlq: bool = True,
    allow_lut_atoms: bool = True,
    cost_objective: str = "total_bytes",  # "total_bytes" | "time_us"
    vram_headroom_frac: float = 0.80,
) -> NetworkCodecPlan:
    """Global multi-layer Lagrangian optimizer over higher-order ``CodecExpr`` frontiers.

    Allocates higher-precision / ``SubspaceSplitSum`` / ``ResidualCode`` budgets
    to high-Fisher layers (e.g. ``lm_head``, router, Layer 0, ``minGRU`` gates)
    and tighter ``DiagonalGauge ∘ OrthoWrap(antithetic_d)`` compositions to
    insensitive mid-depth layers, guaranteed globally optimal on the convex hull.
    """
    node = get_node_arch(target)
    depth_L = max(1, len(layers))
    total_params = sum(float(l.n) * float(l.k) for l in layers)

    # Compute effective byte budget (respecting node.total_dram_bytes R9 bound).
    byte_cap = node.total_dram_bytes * vram_headroom_frac
    if max_total_bytes is not None:
        byte_cap = min(byte_cap, float(max_total_bytes))
    if max_avg_bpe is not None and total_params > 0.0:
        byte_cap = min(byte_cap, total_params * (float(max_avg_bpe) / 8.0))

    frontiers: list[list[LayerCodecCandidate]] = [
        _build_layer_frontier(
            spec,
            node,
            depth_L=depth_L,
            depth_idx=idx,
            temperature=temperature,
            max_lyapunov_shift=max_lyapunov_shift,
            allow_ldlq=allow_ldlq,
            allow_lut_atoms=allow_lut_atoms,
            cost_objective=cost_objective,
        )
        for idx, spec in enumerate(layers)
    ]

    # Start every layer at its lowest-cost convex-hull point, then greedily advance
    # along the steepest global marginal (-ΔKL / Δcost) heap (exact Lagrangian ascent).
    pos = [0] * len(layers)
    cur_bytes = sum(frontiers[i][0].total_bytes for i in range(len(layers)))
    cur_kl = sum(frontiers[i][0].weighted_kl for i in range(len(layers)))

    heap: list[tuple[float, int, int]] = []

    def _push_edge(i: int) -> None:
        j = pos[i]
        if j + 1 < len(frontiers[i]):
            a, b = frontiers[i][j], frontiers[i][j + 1]
            d_kl = a.weighted_kl - b.weighted_kl
            d_cost = max(getattr(b, cost_objective) - getattr(a, cost_objective), 1e-9)
            if d_kl > 0.0:
                heapq.heappush(heap, (-(d_kl / d_cost), i, j))

    for i in range(len(layers)):
        _push_edge(i)

    while heap:
        if max_total_kl is not None and cur_kl <= float(max_total_kl):
            break
        _, i, j = heapq.heappop(heap)
        if pos[i] != j:
            continue
        nxt = frontiers[i][j + 1]
        cur = frontiers[i][j]
        delta_b = nxt.total_bytes - cur.total_bytes
        if cur_bytes + delta_b > byte_cap + 1e-6:
            # Skip upgrades that exceed the hard byte/BPE/VRAM budget.
            continue
        pos[i] = j + 1
        cur_bytes += delta_b
        cur_kl += nxt.weighted_kl - cur.weighted_kl
        _push_edge(i)

    assignments: list[LayerCodecAssignment] = []
    tot_time = 0.0
    all_stable = True
    for i, spec in enumerate(layers):
        chosen = frontiers[i][pos[i]]
        carry = (
            RecurrentCarryCodec(base=ATOM_INT8, carry=ATOM_INT8, decay_aware=True, block_size=64)
            if spec.is_recurrent
            else None
        )
        all_stable = all_stable and (chosen.lyapunov_shift <= max_lyapunov_shift)
        tot_time += chosen.time_us
        assignments.append(
            LayerCodecAssignment(
                name=spec.name,
                layer_idx=spec.layer_idx,
                depth_idx=i,
                expr=chosen.expr,
                carry_codec=carry,
                bpe=chosen.bpe,
                total_bytes=chosen.total_bytes,
                snr_db=chosen.snr_db,
                weighted_kl=chosen.weighted_kl,
                time_us=chosen.time_us,
            )
        )

    avg_bpe = (cur_bytes * 8.0 / total_params) if total_params > 0.0 else 0.0
    return NetworkCodecPlan(
        node_sku=node.sku_id,
        assignments=tuple(assignments),
        avg_bpe=round(avg_bpe, 3),
        total_weight_bytes=cur_bytes,
        total_weighted_kl=cur_kl,
        total_time_us=round(tot_time, 3),
        all_lyapunov_stable=all_stable,
    )


# ---------------------------------------------------------------------------
# 2. Offline Parameter Compression Algorithms (Exact PyTorch FP32 Math)
# ---------------------------------------------------------------------------

def solve_diagonal_gauge(
    weight: torch.Tensor,
    act_channel_max: torch.Tensor,
    *,
    alpha: float = 0.5,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute SmoothQuant/AWQ diagonal gauge ``d`` and scaled weight ``W' = W * d``.

    Functional equivalence: ``X @ W^T == (X / d) @ (W * d)^T``.
    Folding ``1 / d`` into the preceding RMSNorm weight ``gamma' = gamma / d``
    equalizes heavy-tail input channels at +0.00 bpe and +0.00 us runtime cost.

    Args:
        weight: ``[N, K]`` weight tensor.
        act_channel_max: ``[K]`` per-input-channel activation magnitude statistic.
        alpha: Migration exponent in ``[0, 1]`` (default ``0.5``).

    Returns:
        ``(d_scale [K], weight_scaled [N, K])`` in FP32.
    """
    w = weight.detach().to(torch.float32)
    a_max = act_channel_max.detach().to(torch.float32).abs().clamp_min(eps)
    w_max = w.abs().amax(dim=0).clamp_min(eps)
    d = (a_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1e-3, max=1e3)
    return d, w * d.unsqueeze(0)


def fwht64_antithetic_torch(
    x: torch.Tensor,
    *,
    depth_idx: int = 0,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact depth-indexed Walsh-antithetic Rademacher-FWHT64 on the last dimension.

    Forward (``inverse=False``): ``H @ diag(s_d) @ x`` (pre-sign then normalized FWHT).
    Inverse (``inverse=True``):  ``diag(s_d) @ H @ x`` (normalized FWHT then post-sign).
    Matches ``mg_rad_fwht64_simd(..., walsh_row=depth_idx)`` in ``rdma/mesh-wcodec.h``
    bit-for-bit, with exact orthogonality ``inverse(forward(x)) == x``.
    """
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % 64 != 0:
        raise ValueError(f"Last dimension must be a multiple of 64, got {k}")
    mask = RAD_FWHT64_BASIS.rad_sign_mask ^ walsh_row_mask64(depth_idx)
    signs = torch.tensor(
        [1.0 if ((mask >> j) & 1) else -1.0 for j in range(64)],
        dtype=torch.float32,
        device=x.device,
    )
    y = x.to(torch.float32).reshape(-1, k // 64, 64)
    if not inverse:
        y = y * signs
    step = 1
    while step < 64:
        y = y.reshape(-1, k // 64, 64 // (2 * step), 2, step)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(-1, k // 64, 64)
        step <<= 1
    y = y * 0.125
    if inverse:
        y = y * signs
    return y.reshape(orig_shape)


def quantize_block64_ldlq(
    weight_rot: torch.Tensor,
    hessian_64: torch.Tensor | None = None,
    *,
    bits: int = 4,
    codebook: Sequence[float] | None = None,
    damp_frac: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offline Block-64 Cholesky LDLQ Hessian-weighted error-diffusion quantizer.

    Quantizes each ``[N, 64]`` block of ``weight_rot`` using exact LDL^T Cholesky
    feedback from the empirical 64x64 input Hessian ``H = X_blk^T X_blk``.
    Supports both uniform symmetric integer grids (``bits in {4, 6, 8}``) and
    arbitrary non-uniform codebooks such as 16-level Gaussian ``LLOYD_MAX_G16``
    (``LUT4_16``). Runs strictly offline at pack time (+0.00 bpe, +0.00 us runtime).

    Returns:
        ``(w_dequant [N, K], codes [N, K] int32, scales [N, K//64] fp32)``.
    """
    w = weight_rot.detach().to(torch.float32)
    n, k = w.shape
    if k % 64 != 0:
        raise ValueError(f"K={k} must be a multiple of 64")
    n_blks = k // 64
    w_blks = w.reshape(n, n_blks, 64)

    # Compute exact forward-order GPTQ/LDLQ upper-triangular Cholesky factor U of H^{-1}
    # satisfying H^{-1} = U^T U, so diffusing (w_j - q_j) * (U[j, j+1:] / U[j, j])
    # into future columns j+1..63 minimizes the exact Hessian quadratic (w - q)^T H (w - q).
    if hessian_64 is not None:
        h = hessian_64.detach().to(torch.float32)
        if h.ndim == 2:
            h = h.unsqueeze(0).expand(n_blks, 64, 64)
        elif h.ndim != 3 or h.shape != (n_blks, 64, 64):
            raise ValueError(f"Expected hessian_64 shape [64,64] or [{n_blks},64,64], got {tuple(h.shape)}")
        eye = torch.eye(64, dtype=torch.float32, device=w.device).unsqueeze(0)
        diag_mean = h.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        h_damped = h + (damp_frac * diag_mean) * eye
        h_inv = torch.linalg.inv(h_damped)
        # Standard GPTQ/LDLQ upper Cholesky U = cholesky(H^{-1})^T satisfies U^T U = H^{-1}:
        # U[j, j+1:] / U[j, j] is the exact Schur-complement feedback weight for column j.
        u_inv = torch.linalg.cholesky(h_inv).transpose(-2, -1)  # [n_blks, 64, 64] upper-triangular
        diag_u = u_inv.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8)
        fb_rows = u_inv / diag_u.unsqueeze(-1)  # fb_rows[:, j, j+1:] = U[j, j+1:] / U[j, j]
    else:
        fb_rows = None

    use_lut = codebook is not None
    if use_lut:
        cb = torch.tensor(list(codebook), dtype=torch.float32, device=w.device)
        # Normalize each 64-block by its RMS std for Gaussian Lloyd-Max codebook.
        scales = w_blks.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)  # [N, n_blks]
    else:
        qmax = float((1 << (bits - 1)) - 1)
        scales = (w_blks.abs().amax(dim=-1) / qmax).clamp_min(1e-8)  # [N, n_blks]

    inv_s = 1.0 / scales  # [N, n_blks]
    work = w_blks.clone()
    q_out = torch.empty_like(w_blks)
    codes = torch.empty((n, n_blks, 64), dtype=torch.int32, device=w.device)

    for j in range(64):
        col = work[:, :, j]  # [N, n_blks]
        z = col * inv_s
        if use_lut:
            # Nearest Lloyd-Max centroid lookup
            idx = (z.unsqueeze(-1) - cb).abs().argmin(dim=-1)
            q_val = cb[idx] * scales
            codes[:, :, j] = idx.to(torch.int32)
        else:
            q_int = torch.round(z).clamp(-qmax, qmax)
            q_val = q_int * scales
            codes[:, :, j] = (q_int + qmax).to(torch.int32)
        q_out[:, :, j] = q_val
        if fb_rows is not None and j + 1 < 64:
            err = col - q_val  # [N, n_blks]
            # Exact GPTQ/LDLQ Schur-complement diffusion into remaining columns k > j:
            w_fb = fb_rows[:, j, j + 1 :]  # [n_blks, 63 - j]
            work[:, :, j + 1 :] = work[:, :, j + 1 :] - err.unsqueeze(-1) * w_fb.unsqueeze(0)

    return q_out.reshape(n, k), codes.reshape(n, k), scales


def pack_residual_svd_mmse(
    weight: torch.Tensor,
    weight_hat_base: torch.Tensor,
    rank_r: int,
    *,
    residual_bits: int = 8,
    mmse_gauge: bool = True,
) -> dict[str, torch.Tensor | float]:
    """Pack low-rank spectral defect ``R = W - W_hat_base ≈ U_r @ V_r^T`` + MMSE gauge.

    Computes exact rank-``rank_r`` truncated SVD of the quantization defect,
    quantizes ``(U_r, V_r)`` symmetrically at ``residual_bits``, and optionally
    computes the exact Hilbert-projection MMSE gauge ``g = <W, W_hat> / ||W_hat||^2``.
    """
    w = weight.detach().to(torch.float32)
    wb = weight_hat_base.detach().to(torch.float32)
    r = max(1, min(int(rank_r), min(w.shape) - 1))
    defect = w - wb
    u, s, vh = torch.linalg.svd(defect, full_matrices=False)
    s_sqrt = s[:r].clamp_min(0.0).sqrt()
    u_r = u[:, :r] * s_sqrt.unsqueeze(0)   # [N, r]
    v_r = vh[:r, :] * s_sqrt.unsqueeze(1)  # [r, K]

    qmax = float((1 << (residual_bits - 1)) - 1)
    su = (u_r.abs().amax(dim=0, keepdim=True) / qmax).clamp_min(1e-8)
    sv = (v_r.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-8)
    u_q = torch.round(u_r / su).clamp(-qmax, qmax)
    v_q = torch.round(v_r / sv).clamp(-qmax, qmax)
    u_hat = u_q * su
    v_hat = v_q * sv

    w_hat = wb + u_hat @ v_hat
    gain = 1.0
    if mmse_gauge:
        denom = float((w_hat * w_hat).sum().item())
        if denom > 1e-12:
            gain = float((w * w_hat).sum().item()) / denom
            w_hat = w_hat * gain

    return {
        "w_hat": w_hat,
        "u_int": u_q.to(torch.int8),
        "u_scale": su.squeeze(0),
        "v_int": v_q.to(torch.int8),
        "v_scale": sv.squeeze(1),
        "mmse_gain": gain,
    }


__all__ = [
    "LLOYD_MAX_G16",
    "LayerCodecAssignment",
    "LayerCodecCandidate",
    "LayerCodecSpec",
    "NetworkCodecPlan",
    "fwht64_antithetic_torch",
    "optimize_network_codecs",
    "pack_residual_svd_mmse",
    "quantize_block64_ldlq",
    "solve_diagonal_gauge",
]
