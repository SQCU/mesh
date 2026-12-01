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
    ATOM_RVQ_27B,
    ATOM_WIRE_BF16,
    BlockSplitSum,
    BlockStratum,
    CodecExpr,
    DiagonalGauge,
    KVCacheCodec,
    OrthoWrap,
    RecurrentCarryCodec,
    ResidualCode,
    RoundingMode,
    SparseOutlierSplit,
    SubspaceSplitSum,
    WireCodecExpr,
    antithetic_fwht64_basis,
    effective_bpe,
    evaluate_codec_expr,
    evaluate_operator_moments,
    walsh_row_mask64,
)
from .codec_registry import RAD_FWHT64_BASIS, DataDomain, NoFeasiblePlanError, StorageCodec
from .hardware_model import (
    ClusterGraph,
    HwOperand,
    M5_ULTRA_NODE,
    NodeArch,
    derive_cut_comm_cost,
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
    """Per-layer / per-domain specification for whole-network codec synthesis.

    Covers all four data domains uniformly:
      - ``DataDomain.WEIGHT``: linear projection ``[N, K]`` at batch ``M``
      - ``DataDomain.KV_HOT`` / ``DataDomain.KV_COLD``: paged KV cache (``n=H_kv``, ``k=head_dim``, ``seq_len``, ``hot_window``, ``key_value_tied``)
      - ``DataDomain.WIRE_ACT``: cross-node collective wire edge over ``ClusterGraph`` cut ``(comm_cut_left, comm_cut_right)``
    """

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
    domain: DataDomain = DataDomain.WEIGHT
    # KV-cache domain parameters (used when domain in {KV_HOT, KV_COLD})
    seq_len: int = 4096
    hot_window: int = 128
    key_value_tied: bool = False
    kv_mode: str = "standard"  # "standard" | "tied_kv" | "mla_latent" | "sliding"
    kv_storage_factor: float | None = None
    window_len: int = 0
    basis_hoisted_qk: bool = True
    # Wire collective domain parameters (used when domain == WIRE_ACT)
    comm_cut_left: tuple[Any, ...] = ()
    comm_cut_right: tuple[Any, ...] = ()
    link_gbs: float = 10.0
    link_latency_us: float = 1.5
    pipelined: bool = True
    in_switch_reduce: bool = False
    error_feedback: bool = False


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
    domain: DataDomain = DataDomain.WEIGHT


@dataclass(frozen=True)
class NetworkCodecPlan:
    """Globally optimal multi-layer, multi-domain codec composition plan on ``NodeArch`` / ``ClusterGraph``."""

    node_sku: str
    assignments: tuple[LayerCodecAssignment, ...]
    avg_bpe: float
    total_weight_bytes: float
    total_weighted_kl: float
    total_time_us: float
    all_lyapunov_stable: bool
    domain_bytes: tuple[tuple[str, float], ...] = ()
    domain_time_us: tuple[tuple[str, float], ...] = ()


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


def _build_kv_frontier(
    spec: LayerCodecSpec,
    node: NodeArch,
    *,
    depth_L: int,
    temperature: float,
    max_lyapunov_shift: float,
    allow_lut_atoms: bool,
    cost_objective: str,
) -> list[LayerCodecCandidate]:
    """Build Pareto lower-convex-hull over first-class ``KVCacheCodec`` (hot/cold/K=V) candidates."""
    hot_opts: list[CodecExpr] = [ATOM_WIRE_BF16, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8)]
    cold_opts: list[CodecExpr] = [
        ATOM_WIRE_BF16,
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8),
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6),
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4),
        ATOM_RVQ_27B,
    ]
    if allow_lut_atoms:
        cold_opts.append(OrthoWrap(RAD_FWHT64_BASIS, ATOM_LUT4_16))

    cands: list[CodecExpr] = []
    for hc in hot_opts:
        for cc in cold_opts:
            if effective_bpe(cc) > effective_bpe(hc) + 1e-6:
                continue
            cands.append(
                KVCacheCodec(
                    hot=hc,
                    cold=cc,
                    hot_window=int(spec.hot_window),
                    max_seq_len=max(1, int(spec.seq_len)),
                    key_value_tied=bool(spec.key_value_tied),
                    kv_mode=str(spec.kv_mode),
                    kv_storage_factor=spec.kv_storage_factor,
                    window_len=int(spec.window_len),
                    basis_hoisted_qk=bool(spec.basis_hoisted_qk),
                )
            )

    # Storage elements = 2 * effective_seq_len * H_kv * head_dim (effective_bpe applies kv_storage_factor).
    eff_seq = min(max(1, int(spec.seq_len)), int(spec.window_len)) if int(spec.window_len) > 0 else max(1, int(spec.seq_len))
    n_elems = 2.0 * float(eff_seq) * float(max(1, spec.n)) * float(max(1, spec.k))
    pts: list[LayerCodecCandidate] = []
    stable_pts: list[LayerCodecCandidate] = []
    for ex in cands:
        mom = evaluate_operator_moments(ex)
        bpe, snr_db, kl_val, t_us = evaluate_codec_expr(
            ex,
            m=max(1, spec.m),
            n=max(1, spec.n),
            k=max(1, spec.k),
            node_arch=node,
            basis_hoisted=False,
            depth_L=depth_L,
            temperature=temperature,
        )
        cand = LayerCodecCandidate(
            expr=ex,
            bpe=bpe,
            total_bytes=n_elems * (bpe / 8.0),
            snr_db=snr_db,
            weighted_kl=spec.fisher_sensitivity * kl_val,
            time_us=round(t_us, 3),
            lyapunov_shift=mom.lyapunov_shift,
        )
        pts.append(cand)
        if mom.lyapunov_stable(max_lyapunov_shift):
            stable_pts.append(cand)
    return _lower_convex_hull_kl_vs_cost(stable_pts or pts, cost_key=cost_objective)


def _build_wire_frontier(
    spec: LayerCodecSpec,
    node: NodeArch,
    *,
    cluster: ClusterGraph | None,
    depth_L: int,
    temperature: float,
    max_lyapunov_shift: float,
    allow_lut_atoms: bool,
    cost_objective: str,
) -> list[LayerCodecCandidate]:
    """Build Pareto lower-convex-hull over first-class ``WireCodecExpr`` candidates on ``ClusterGraph``."""
    eff_link_gbs = float(spec.link_gbs)
    eff_lat_us = float(spec.link_latency_us)
    use_cut = (
        cluster is not None
        and len(spec.comm_cut_left) > 0
        and len(spec.comm_cut_right) > 0
    )
    if use_cut:
        assert cluster is not None
        cap = cluster.cut_capacity_gbs(spec.comm_cut_left, spec.comm_cut_right)
        if cap <= 0.0:
            raise NoFeasiblePlanError(
                f"Disconnected cut for wire spec {spec.name!r}: "
                f"{spec.comm_cut_left} -> {spec.comm_cut_right}"
            )
        eff_link_gbs = cap
        eff_lat_us = cluster.subgroup_diameter_us(
            tuple(dict.fromkeys((*spec.comm_cut_left, *spec.comm_cut_right)))
        )

    payloads: list[CodecExpr] = [
        ATOM_WIRE_BF16,
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8),
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6),
        SparseOutlierSplit(2, 64, ATOM_FP32, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)),
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4),
    ]
    if allow_lut_atoms:
        payloads.append(OrthoWrap(RAD_FWHT64_BASIS, ATOM_LUT4_16))

    n_elems = float(max(1, spec.m) * max(1, spec.n))
    pts: list[LayerCodecCandidate] = []
    stable_pts: list[LayerCodecCandidate] = []
    for pl in payloads:
        ex = WireCodecExpr(
            payload=pl,
            link_gbs=eff_link_gbs,
            latency_us=eff_lat_us,
            pipelined=bool(spec.pipelined),
            in_switch_reduce=bool(spec.in_switch_reduce),
            error_feedback=bool(spec.error_feedback),
        )
        mom = evaluate_operator_moments(ex)
        bpe, snr_db, kl_val, t_us = evaluate_codec_expr(
            ex,
            m=max(1, spec.m),
            n=max(1, spec.n),
            k=max(1, spec.k),
            node_arch=node,
            basis_hoisted=False,
            depth_L=depth_L,
            temperature=temperature,
        )
        if use_cut:
            assert cluster is not None
            from .codec_algebra import _codec_expr_structure

            sub = tuple(dict.fromkeys((*spec.comm_cut_left, *spec.comm_cut_right)))
            cc = derive_cut_comm_cost(
                cluster,
                sub,
                int(n_elems),
                _codec_expr_structure(pl),
                pipelined=bool(spec.pipelined),
            )
            t_us = round(cc.time_us, 3)
            wire_bytes = cc.wire_bytes
        else:
            wire_bytes = n_elems * (bpe / 8.0)
        cand = LayerCodecCandidate(
            expr=ex,
            bpe=bpe,
            total_bytes=wire_bytes,
            snr_db=snr_db,
            weighted_kl=spec.fisher_sensitivity * kl_val,
            time_us=t_us,
            lyapunov_shift=mom.lyapunov_shift,
        )
        pts.append(cand)
        if mom.lyapunov_stable(max_lyapunov_shift):
            stable_pts.append(cand)
    return _lower_convex_hull_kl_vs_cost(stable_pts or pts, cost_key=cost_objective)


def _build_layer_frontier(
    spec: LayerCodecSpec,
    node: NodeArch,
    *,
    cluster: ClusterGraph | None = None,
    depth_L: int,
    depth_idx: int,
    temperature: float,
    max_lyapunov_shift: float,
    allow_ldlq: bool,
    allow_lut_atoms: bool,
    cost_objective: str,
) -> list[LayerCodecCandidate]:
    """Generate the Pareto lower-convex-hull of higher-order ``CodecExpr``s for one layer/domain."""
    if spec.domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
        return _build_kv_frontier(
            spec,
            node,
            depth_L=depth_L,
            temperature=temperature,
            max_lyapunov_shift=max_lyapunov_shift,
            allow_lut_atoms=allow_lut_atoms,
            cost_objective=cost_objective,
        )
    if spec.domain == DataDomain.WIRE_COMM:
        return _build_wire_frontier(
            spec,
            node,
            cluster=cluster,
            depth_L=depth_L,
            temperature=temperature,
            max_lyapunov_shift=max_lyapunov_shift,
            allow_lut_atoms=allow_lut_atoms,
            cost_objective=cost_objective,
        )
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
    cluster: ClusterGraph | None = None,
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
    """Global multi-layer, multi-domain Lagrangian optimizer over ``CodecExpr`` frontiers.

    Jointly allocates precision and latency across:
      - ``DataDomain.WEIGHT`` projections (``LUT4_16``, ``ResidualCode``, ``BlockSplitSum``, ``DiagonalGauge``)
      - ``DataDomain.KV_HOT`` / ``DataDomain.KV_COLD`` paged & ``K=V`` tied caches (``KVCacheCodec``)
      - ``DataDomain.WIRE_ACT`` cross-node collective edges over ``ClusterGraph`` (``WireCodecExpr``)
    under one shared VRAM/byte/latency/KL convex hull.
    """
    if cluster is not None and not cluster.is_connected():
        raise NoFeasiblePlanError(
            f"ClusterGraph with nodes={cluster.node_ids} is disconnected; cannot solve multi-domain codec plan"
        )
    node = get_node_arch(target)
    depth_L = max(1, len(layers))

    def _spec_elems(l: LayerCodecSpec) -> float:
        if l.domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
            eff_seq = min(max(1, int(l.seq_len)), int(l.window_len)) if int(l.window_len) > 0 else max(1, int(l.seq_len))
            return 2.0 * float(eff_seq) * float(max(1, l.n)) * float(max(1, l.k))
        if l.domain == DataDomain.WIRE_COMM:
            return float(max(1, l.m) * max(1, l.n))
        return float(l.n) * float(l.k)

    total_params = sum(_spec_elems(l) for l in layers)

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
            cluster=cluster,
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
    dom_bytes: dict[str, float] = {}
    dom_time: dict[str, float] = {}
    for i, spec in enumerate(layers):
        chosen = frontiers[i][pos[i]]
        carry = (
            RecurrentCarryCodec(base=ATOM_INT8, carry=ATOM_INT8, decay_aware=True, block_size=64)
            if spec.is_recurrent
            else None
        )
        all_stable = all_stable and (chosen.lyapunov_shift <= max_lyapunov_shift)
        tot_time += chosen.time_us
        dkey = spec.domain.value
        dom_bytes[dkey] = dom_bytes.get(dkey, 0.0) + chosen.total_bytes
        dom_time[dkey] = dom_time.get(dkey, 0.0) + chosen.time_us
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
                domain=spec.domain,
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
        domain_bytes=tuple(sorted((k, round(v, 1)) for k, v in dom_bytes.items())),
        domain_time_us=tuple(sorted((k, round(v, 3)) for k, v in dom_time.items())),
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
        # Quantize scale to FP16 before LDLQ so error diffusion compensates scale rounding too.
        scales_raw = w_blks.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
        scales = scales_raw.to(torch.float16).float().clamp_min(1e-8)  # [N, n_blks]
    else:
        qmax = float((1 << (bits - 1)) - 1)
        scales_raw = (w_blks.abs().amax(dim=-1) / qmax).clamp_min(1e-8)
        scales = scales_raw.to(torch.float16).float().clamp_min(1e-8)  # [N, n_blks]

    inv_s = 1.0 / scales  # [N, n_blks]
    if fb_rows is None:
        # Vectorized RTN fast path (no sequential column dependence).
        z = w_blks * inv_s.unsqueeze(-1)
        if use_lut:
            idx = (z.unsqueeze(-1) - cb).abs().argmin(dim=-1)
            q_out = cb[idx] * scales.unsqueeze(-1)
            codes = idx.to(torch.int32)
        else:
            q_int = torch.round(z).clamp(-qmax, qmax)
            q_out = q_int * scales.unsqueeze(-1)
            codes = (q_int + qmax).to(torch.int32)
        return q_out.reshape(n, k), codes.reshape(n, k), scales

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
        if j + 1 < 64:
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


def pack_wcodec_2d(
    weight: torch.Tensor,
    codec: StorageCodec,
    *,
    depth_idx: int = 0,
    hessian_64: torch.Tensor | None = None,
    use_ldlq: bool = True,
    codebook: Sequence[float] = LLOYD_MAX_G16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``[N, K]`` weight into exact Metal 4 ``(w_data, w_scale, w_meta)`` tensors.

    Composes Walsh-antithetic ``FWHT64(depth_idx)``, optional SEL-2 outlier extraction,
    and Block-64 Cholesky LDLQ (or vectorized RTN when ``hessian_64 is None``) for:
      - ``LUT4_16`` (Lloyd-Max 16-level codebook, 4.25 bpe)
      - ``HAD_INT4`` / ``SEL2_HAD_INT4`` (4.25 / 5.0 bpe)
      - ``HAD_INT6`` / ``SEL2_HAD_INT6`` (6.25 / 7.0 bpe)
      - ``HAD_INT8`` (8.25 bpe)
      - ``NVFP4`` (4.5 bpe, delegates to ``quantize_nvfp4_2d``)
      - ``MXFP8`` (8.25 bpe, block-32 E8M0 + FP8 E4M3)
    """
    codec = StorageCodec(codec)
    w_f = weight.detach().to(torch.float32).contiguous()
    n_out, k_in = int(w_f.shape[0]), int(w_f.shape[1])

    if codec == StorageCodec.NVFP4:
        from .fx_metal import quantize_nvfp4_2d

        return quantize_nvfp4_2d(w_f.to(torch.bfloat16))

    if codec == StorageCodec.MXFP8:
        if (k_in % 32) != 0:
            raise ValueError(f"MXFP8 requires K % 32 == 0, got K={k_in}")
        blks = w_f.reshape(n_out, k_in // 32, 32)
        amax = blks.abs().amax(dim=-1).clamp_min(1e-12)
        exp_i = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32).clamp(-126, 127)
        s_u8 = (exp_i + 127).to(torch.uint8)
        scale_f = torch.pow(2.0, exp_i.float()).unsqueeze(-1)
        q_fp8 = (blks / scale_f).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_data = q_fp8.view(torch.uint8).reshape(n_out, k_in).contiguous()
        w_meta = torch.ones((16,), dtype=torch.float32, device=w_f.device)
        return w_data, s_u8.contiguous(), w_meta

    if (k_in % 64) != 0:
        raise ValueError(f"Codec {codec.name} requires K % 64 == 0, got K={k_in}")
    n_blks = k_in // 64
    eff_h = hessian_64 if use_ldlq else None

    # 1. Exact Walsh-antithetic FWHT-64 matching mg_rad_sign64_walsh(..., depth_idx).
    w_rot = fwht64_antithetic_torch(w_f, depth_idx=int(depth_idx) & 63, inverse=False)

    # 2. Optional SEL-2 top-2 outlier extraction per 64-block (matches rdma/mesh-wcodec.h:643).
    if codec in (StorageCodec.SEL2_HAD_INT4, StorageCodec.SEL2_HAD_INT6):
        wb = w_rot.reshape(n_out, n_blks, 64).clone()
        top_idx = torch.topk(wb.abs(), k=2, dim=-1, largest=True, sorted=True).indices  # [N, n_blks, 2]
        top_val = torch.gather(wb, dim=-1, index=top_idx)  # [N, n_blks, 2]
        wb.scatter_(dim=-1, index=top_idx, value=0.0)
        w_rot = wb.reshape(n_out, k_in)
        v_bf16_u16 = top_val.to(torch.bfloat16).contiguous().view(torch.uint16).to(torch.int32)
        meta = torch.empty((n_out, n_blks, 6), dtype=torch.uint8, device=w_f.device)
        meta[..., 0] = top_idx[..., 0].to(torch.uint8)
        meta[..., 1] = top_idx[..., 1].to(torch.uint8)
        meta[..., 2] = (v_bf16_u16[..., 0] & 0xFF).to(torch.uint8)
        meta[..., 3] = ((v_bf16_u16[..., 0] >> 8) & 0xFF).to(torch.uint8)
        meta[..., 4] = (v_bf16_u16[..., 1] & 0xFF).to(torch.uint8)
        meta[..., 5] = ((v_bf16_u16[..., 1] >> 8) & 0xFF).to(torch.uint8)
        w_meta = meta.reshape(n_out, n_blks * 6).contiguous()
    elif codec == StorageCodec.LUT4_16:
        w_meta = torch.tensor(list(codebook)[:16], dtype=torch.float32, device=w_f.device).contiguous()
    else:
        w_meta = torch.ones((16,), dtype=torch.float32, device=w_f.device)

    # 3. Quantize (LDLQ Hessian-diffused when hessian_64 is supplied, vectorized RTN otherwise).
    if codec == StorageCodec.LUT4_16:
        _, codes, scales = quantize_block64_ldlq(w_rot, eff_h, bits=4, codebook=codebook)
        c_pair = codes.reshape(n_out, n_blks, 32, 2)
        w_data = ((c_pair[..., 0] & 0xF) | ((c_pair[..., 1] & 0xF) << 4)).to(torch.uint8).reshape(n_out, n_blks * 32)
        return w_data.contiguous(), scales.to(torch.float16).contiguous(), w_meta

    if codec in (StorageCodec.HAD_INT4, StorageCodec.SEL2_HAD_INT4):
        _, codes, scales = quantize_block64_ldlq(w_rot, eff_h, bits=4)
        # quantize_block64_ldlq returns q_signed + 7 in [0..14]; Metal expects q_signed + 8 in [1..15].
        u4 = (codes + 1).clamp(0, 15)
        c_pair = u4.reshape(n_out, n_blks, 32, 2)
        w_data = ((c_pair[..., 0] & 0xF) | ((c_pair[..., 1] & 0xF) << 4)).to(torch.uint8).reshape(n_out, n_blks * 32)
        return w_data.contiguous(), scales.to(torch.float16).contiguous(), w_meta

    if codec in (StorageCodec.HAD_INT6, StorageCodec.SEL2_HAD_INT6):
        _, codes, scales = quantize_block64_ldlq(w_rot, eff_h, bits=6)
        # quantize_block64_ldlq returns q_signed + 31 in [0..62], matching Metal's +31 offset.
        c = codes.clamp(0, 62).reshape(n_out, n_blks, 4, 8, 2).to(torch.int64)
        p = (c[..., 0] & 63) | ((c[..., 1] & 63) << 6)  # [N, n_blks, 4, 8] 12-bit pairs
        w0 = p[..., 0] | (p[..., 1] << 12) | ((p[..., 2] & 0xFF) << 24)
        w1 = (p[..., 2] >> 8) | (p[..., 3] << 4) | (p[..., 4] << 16) | ((p[..., 5] & 0xF) << 28)
        w2 = (p[..., 5] >> 4) | (p[..., 6] << 8) | (p[..., 7] << 20)
        words = torch.stack((w0, w1, w2), dim=-1)  # [N, n_blks, 4, 3]
        b = torch.stack(
            (
                words & 0xFF,
                (words >> 8) & 0xFF,
                (words >> 16) & 0xFF,
                (words >> 24) & 0xFF,
            ),
            dim=-1,
        ).to(torch.uint8)
        w_data = b.reshape(n_out, n_blks * 48).contiguous()
        return w_data, scales.to(torch.float16).contiguous(), w_meta

    if codec == StorageCodec.HAD_INT8:
        _, codes, scales = quantize_block64_ldlq(w_rot, eff_h, bits=8)
        q_i8 = (codes - 127).clamp(-127, 127).to(torch.int8)
        w_data = q_i8.view(torch.uint8).reshape(n_out, k_in).contiguous()
        return w_data, scales.to(torch.float16).contiguous(), w_meta

    raise ValueError(f"Unsupported codec for pack_wcodec_2d: {codec.name}")


def extract_codec_pack_spec(expr: CodecExpr) -> dict[str, Any]:
    """Unwrap any composed ``CodecExpr`` into concrete packing parameters for frontends."""
    from .codec_algebra import CodecAtom, lower_atom_to_storage_codec

    cur: Any = expr
    use_diag = False
    gauge_alpha = 0.5
    depth_idx = 0
    use_ldlq = False

    def _scan_meta(node: Any) -> None:
        nonlocal use_diag, gauge_alpha, depth_idx, use_ldlq
        if isinstance(node, DiagonalGauge):
            use_diag = True
            gauge_alpha = float(node.alpha)
            _scan_meta(node.inner)
        elif isinstance(node, OrthoWrap):
            xor_mask = int(node.basis.rad_sign_mask) ^ int(RAD_FWHT64_BASIS.rad_sign_mask)
            if xor_mask != 0:
                d_rec = sum((((xor_mask >> (1 << k)) & 1) << k) for k in range(6))
                if walsh_row_mask64(d_rec) == xor_mask:
                    depth_idx = d_rec
            _scan_meta(node.inner)
        elif isinstance(node, SparseOutlierSplit):
            _scan_meta(node.dense_inner)
        elif isinstance(node, CodecAtom):
            if node.rounding == RoundingMode.LDLQ_HESSIAN:
                use_ldlq = True
        elif isinstance(node, ResidualCode):
            _scan_meta(node.base)
        elif isinstance(node, SubspaceSplitSum):
            _scan_meta(node.complement)
        elif isinstance(node, BlockSplitSum):
            for st in node.strata:
                _scan_meta(st.codec)

    _scan_meta(expr)

    # Peel outer DiagonalGauge / OrthoWrap to classify top-level structural operator.
    while isinstance(cur, (DiagonalGauge, OrthoWrap)):
        cur = cur.inner

    if isinstance(cur, BlockSplitSum):
        return {
            "kind": "block_split",
            "expr": cur,
            "base_codec": lower_atom_to_storage_codec(cur.strata[0].codec) or StorageCodec.HAD_INT4,
            "depth_idx": depth_idx,
            "use_ldlq": use_ldlq,
            "use_diagonal_gauge": use_diag,
            "gauge_alpha": gauge_alpha,
            "rank_r": 0,
            "mmse_gauge": False,
        }
    if isinstance(cur, (ResidualCode, SubspaceSplitSum)):
        base_expr = cur.base if isinstance(cur, ResidualCode) else cur.complement
        base_sc = lower_atom_to_storage_codec(base_expr) or StorageCodec.HAD_INT4
        return {
            "kind": "residual",
            "expr": cur,
            "base_codec": base_sc,
            "depth_idx": depth_idx,
            "use_ldlq": use_ldlq,
            "use_diagonal_gauge": use_diag,
            "gauge_alpha": gauge_alpha,
            "rank_r": int(cur.rank_r) if int(cur.rank_r) > 0 else 16,
            "mmse_gauge": bool(getattr(cur, "mmse_gauge", True)),
        }
    base_sc = lower_atom_to_storage_codec(cur) or StorageCodec.HAD_INT6
    return {
        "kind": "wcodec",
        "expr": cur,
        "base_codec": base_sc,
        "depth_idx": depth_idx,
        "use_ldlq": use_ldlq,
        "use_diagonal_gauge": use_diag,
        "gauge_alpha": gauge_alpha,
        "rank_r": 0,
        "mmse_gauge": False,
    }


__all__ = [
    "LLOYD_MAX_G16",
    "LayerCodecAssignment",
    "LayerCodecCandidate",
    "LayerCodecSpec",
    "NetworkCodecPlan",
    "extract_codec_pack_spec",
    "fwht64_antithetic_torch",
    "optimize_network_codecs",
    "pack_residual_svd_mmse",
    "pack_wcodec_2d",
    "quantize_block64_ldlq",
    "solve_diagonal_gauge",
]
