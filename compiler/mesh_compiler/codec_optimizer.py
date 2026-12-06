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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from .abi_schema import (
    EDGE_BUFFER_ALIGN_BYTES,
    align_up_bytes,
    tail_scale_offset_bytes,
)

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
    ATOM_ZERO,
    AtomId,
    BasisKind,
    BlockSplitSum,
    BlockStratum,
    CodecAtom,
    CodecDescriptor,
    CodecExpr,
    DEFAULT_MINIMAL_ACT_CODEC,
    DEFAULT_MINIMAL_WEIGHT_CODEC,
    DiagonalGauge,
    KVCacheCodec,
    LutKind,
    OrthoWrap,
    RecurrentCarryCodec,
    ResidualCode,
    RoundingMode,
    ScaleFmt,
    SparseDtype,
    SparseOutlierSplit,
    StreamLutCode,
    SubspaceSplitSum,
    TensorMoments,
    WireCodecExpr,
    antithetic_fwht64_basis,
    effective_bpe,
    evaluate_codec_expr,
    evaluate_operator_moments,
    lower_expr_to_descriptor,
    make_default_minimal_act_codec,
    make_default_minimal_weight_codec,
    recover_walsh_row64,
    resolve_target_node,
    walsh_row_mask64,
)
from .codec_registry import (
    RAD_FWHT64_BASIS,
    DataDomain,
    ExecCodomain,
    NoFeasiblePlanError,
    OrthoBasis,
    OrthoKind,
    StorageCodec,
)
from .hardware_model import (
    ClusterGraph,
    CrossingTransportPlan,
    DmaDriverCaps,
    HwOperand,
    M5_ULTRA_NODE,
    NodeArch,
    TilePlan,
    derive_cut_comm_cost,
    get_node_arch,
    solve_tile_plan,
)

if TYPE_CHECKING:
    from .graph_lowering_dp import SolvedTileGraph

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
    tensor_moments: TensorMoments | None = None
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
    # Honest LDLQ availability: LDLQ credit is ONLY granted when Hessian rows exist.
    has_hessian: bool = False
    hessian_64: Any = None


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
    byte_time: float = 0.0
    realized_rounding: str = "rtn"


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
    realized_rounding: str = "rtn"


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
    feasible: bool = True
    violations: tuple[str, ...] = ()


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


def _select_stable_pool(
    spec_name: str,
    pts: list[LayerCodecCandidate],
    stable_pts: list[LayerCodecCandidate],
    *,
    max_lyapunov_shift: float,
    fail_closed: bool,
    violations: list[str] | None = None,
) -> list[LayerCodecCandidate]:
    """Return Lyapunov-stable candidates, failing closed instead of silently bypassing."""
    if stable_pts:
        return stable_pts
    min_lyap = min((p.lyapunov_shift for p in pts), default=math.inf)
    msg = (
        f"lyapunov_unstable({spec_name}): min_shift={min_lyap:.6g} > "
        f"max_lyapunov_shift={max_lyapunov_shift:.6g}"
    )
    if fail_closed:
        raise NoFeasiblePlanError(msg)
    if violations is not None:
        violations.append(msg)
    return pts


def _build_kv_frontier(
    spec: LayerCodecSpec,
    node: NodeArch,
    *,
    depth_L: int,
    temperature: float,
    max_lyapunov_shift: float,
    allow_lut_atoms: bool,
    cost_objective: str,
    fail_closed: bool = True,
    violations: list[str] | None = None,
) -> list[LayerCodecCandidate]:
    """Build Pareto lower-convex-hull over first-class ``KVCacheCodec`` (hot/cold/K=V) candidates."""
    hp_kv = ATOM_FP8_E4M3 if node.supports_mma(HwOperand.FP8) else OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8)
    hot_opts: list[CodecExpr] = [
        hp_kv,
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8),
        SparseOutlierSplit(2, 64, hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)),
    ]
    cold_opts: list[CodecExpr] = [
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8),
        SparseOutlierSplit(2, 64, hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)),
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6),
        SparseOutlierSplit(2, 64, hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4)),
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
        eff_bw_bps = node.total_dram_bw_gbs * node.mem_bw_efficiency * 1e9
        tot_b = n_elems * (bpe / 8.0)
        cand = LayerCodecCandidate(
            expr=ex,
            bpe=bpe,
            total_bytes=tot_b,
            snr_db=snr_db,
            weighted_kl=spec.fisher_sensitivity * kl_val,
            time_us=round(t_us, 3),
            lyapunov_shift=mom.lyapunov_shift,
            byte_time=tot_b + (t_us * 1e-6) * eff_bw_bps,
        )
        pts.append(cand)
        if mom.lyapunov_stable(max_lyapunov_shift):
            stable_pts.append(cand)
    pool = _select_stable_pool(
        spec.name,
        pts,
        stable_pts,
        max_lyapunov_shift=max_lyapunov_shift,
        fail_closed=fail_closed,
        violations=violations,
    )
    return _lower_convex_hull_kl_vs_cost(pool, cost_key=cost_objective)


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
    fail_closed: bool = True,
    violations: list[str] | None = None,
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

    hp_wire = ATOM_FP8_E4M3 if node.supports_mma(HwOperand.FP8) else OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8)
    payloads: list[CodecExpr] = [
        SparseOutlierSplit(2, 64, hp_wire, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)),
        SparseOutlierSplit(2, 64, hp_wire, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4)),
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8),
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6),
        OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4),
    ]
    if allow_lut_atoms:
        payloads.append(SparseOutlierSplit(2, 64, hp_wire, OrthoWrap(RAD_FWHT64_BASIS, ATOM_LUT4_16)))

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
        eff_bw_bps = node.total_dram_bw_gbs * node.mem_bw_efficiency * 1e9
        cand = LayerCodecCandidate(
            expr=ex,
            bpe=bpe,
            total_bytes=wire_bytes,
            snr_db=snr_db,
            weighted_kl=spec.fisher_sensitivity * kl_val,
            time_us=t_us,
            lyapunov_shift=mom.lyapunov_shift,
            byte_time=wire_bytes + (t_us * 1e-6) * eff_bw_bps,
        )
        pts.append(cand)
        if mom.lyapunov_stable(max_lyapunov_shift):
            stable_pts.append(cand)
    pool = _select_stable_pool(
        spec.name,
        pts,
        stable_pts,
        max_lyapunov_shift=max_lyapunov_shift,
        fail_closed=fail_closed,
        violations=violations,
    )
    return _lower_convex_hull_kl_vs_cost(pool, cost_key=cost_objective)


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
    partner_bases: Sequence[OrthoBasis] | None = None,
    fail_closed: bool = True,
    violations: list[str] | None = None,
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
            fail_closed=fail_closed,
            violations=violations,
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
            fail_closed=fail_closed,
            violations=violations,
        )
    nt, kt, mt = int(spec.n), int(spec.k), int(spec.m)
    if spec.channel_norms is not None and len(spec.channel_norms) == kt:
        energies = [float(v) * float(v) for v in spec.channel_norms]
    else:
        energies = [10.0 / ((i + 1) ** 1.15) for i in range(kt)]
    ranked_asc = tuple(sorted(range(kt), key=lambda i: energies[i]))

    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    # Honest LDLQ accounting: NEVER credit LDLQ bias/variance reduction without Hessian rows.
    effective_ldlq = bool(allow_ldlq) and (
        bool(spec.has_hessian) or spec.hessian_64 is not None
    )
    rmode = RoundingMode.LDLQ_HESSIAN if effective_ldlq else RoundingMode.RTN
    realized_rounding = "ldlq" if effective_ldlq else "rtn"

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
    fwht_fp4 = _g(OrthoWrap(basis, a_fp4))
    fwht_fp8 = _g(OrthoWrap(basis, a_fp8))
    g_fp4 = _g(a_fp4)
    g_fp8 = _g(a_fp8)

    hp_outlier = g_fp8 if node.supports_mma(HwOperand.FP8) else fwht_i8
    base_leaves: list[CodecExpr] = [fwht_i4, g_fp4, fwht_fp4, fwht_i6, g_fp8, fwht_fp8, fwht_i8]
    if allow_lut_atoms:
        base_leaves.insert(1, fwht_lut4)
        if int(spec.m) >= 16:
            base_leaves.append(
                _g(
                    OrthoWrap(
                        basis,
                        StreamLutCode(
                            bits_per_index=2,
                            codebook_codomain="int8",
                            dyadic_default=True,
                            scale_fmt=ScaleFmt.PER_ROW_FP32,
                        ),
                    )
                )
            )

    # Include compressed sub-8-bit leaves (zero uniform BF16) plus multi-dtype stratified
    # plans (SparseOutlierSplit / BlockSplitSum / ResidualCode / SubspaceSplitSum) so budgets
    # down to 4.25 bpe remain feasible across all batch sizes (including M < 16 decode).
    cands: list[CodecExpr] = (
        [fwht_i4, g_fp4, fwht_fp4] + ([fwht_lut4] if allow_lut_atoms else [])
        if kt >= 64
        else list(base_leaves)
    )
    # Compositional SparseOutlierSplit(k) with certified non-BF16 outlier stratum over every bulk leaf
    for k_out in (1, 2, 4):
        for bulk_leaf in base_leaves:
            cands.append(SparseOutlierSplit(k_out, 64, hp_outlier, bulk_leaf))
    sel2_i4 = SparseOutlierSplit(2, 64, hp_outlier, fwht_i4)
    sel2_lut4 = SparseOutlierSplit(2, 64, hp_outlier, fwht_lut4)
    sel2_i6 = SparseOutlierSplit(2, 64, hp_outlier, fwht_i6)

    # Higher-order ResidualCode (both low-rank SVD and 2-term full-rank)
    if min(nt, kt) >= 128:
        res_bases = [g_fp4, fwht_i4, sel2_i4, fwht_i6, sel2_i6] + (
            [fwht_lut4, sel2_lut4] if allow_lut_atoms else []
        )
        for bc in res_bases:
            for r in (16, 32):
                if r * 4 < min(nt, kt):
                    cands.append(
                        ResidualCode(base=bc, residual=ATOM_INT8, rank_r=r, n_total=nt, k_total=kt, mmse_gauge=True)
                    )
        cands.append(ResidualCode(base=g_fp4, residual=g_fp8, rank_r=0, n_total=nt, k_total=kt, mmse_gauge=True))

    # Higher-order SubspaceSplitSum (high-precision non-BF16 sensitive subspace + compressed complement)
    if spec.allow_subspace_split and kt >= 256:
        for r in (16, 32, 64):
            if r * 8 <= kt:
                for comp in (fwht_i4, sel2_i4, fwht_lut4, sel2_lut4, fwht_i6, sel2_i6, g_fp4):
                    cands.append(SubspaceSplitSum(rank_r=r, k_total=kt, subspace=hp_outlier, complement=comp))

    # Nested BlockSplitSum (multi-dtype-per-tensor stratified columns, zero dense BF16 strata)
    if kt >= 128 and (kt % 64) == 0:
        bulk_opts: list[CodecExpr] = [fwht_i4, sel2_i4, g_fp4]
        if allow_lut_atoms:
            bulk_opts.extend([fwht_lut4, sel2_lut4])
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
                if k_bulk <= 0 or (k_mid <= 0 and k_hp_eff <= 0):
                    continue
                for bc in bulk_opts:
                    if k_mid <= 0:
                        strata = [BlockStratum("bulk", k_bulk, bc), BlockStratum("hp", k_hp_eff, hp_outlier)]
                        cands.append(BlockSplitSum(strata=tuple(strata), perm_indices=ranked_asc, k_total=kt))
                        continue
                    for mc in (fwht_i6, sel2_i6, g_fp8, fwht_i8):
                        if effective_bpe(mc) <= effective_bpe(bc):
                            continue
                        strata = [BlockStratum("bulk", k_bulk, bc), BlockStratum("mid", k_mid, mc)]
                        if k_hp_eff > 0:
                            strata.append(BlockStratum("hp", k_hp_eff, hp_outlier))
                        cands.append(BlockSplitSum(strata=tuple(strata), perm_indices=ranked_asc, k_total=kt))

    n_params = float(nt * kt)
    eff_bw_bps = node.total_dram_bw_gbs * node.mem_bw_efficiency * 1e9
    pts: list[LayerCodecCandidate] = []
    stable_pts: list[LayerCodecCandidate] = []
    for ex in cands:
        mom = evaluate_operator_moments(
            ex,
            channel_energies=energies,
            tensor_moments=spec.tensor_moments,
            partner_bases=partner_bases,
        )
        bpe, snr_db, kl_val, t_us = evaluate_codec_expr(
            ex,
            channel_energies=energies,
            tensor_moments=spec.tensor_moments,
            partner_bases=partner_bases,
            m=mt,
            n=nt,
            k=kt,
            node_arch=node,
            basis_hoisted=True,
            depth_L=depth_L,
            temperature=temperature,
        )
        tot_b = n_params * (bpe / 8.0)
        cand = LayerCodecCandidate(
            expr=ex,
            bpe=bpe,
            total_bytes=tot_b,
            snr_db=snr_db,
            weighted_kl=spec.fisher_sensitivity * kl_val,
            time_us=t_us,
            lyapunov_shift=mom.lyapunov_shift,
            byte_time=tot_b + (t_us * 1e-6) * eff_bw_bps,
            realized_rounding=realized_rounding,
        )
        pts.append(cand)
        if mom.lyapunov_stable(max_lyapunov_shift):
            stable_pts.append(cand)

    pool = _select_stable_pool(
        spec.name,
        pts,
        stable_pts,
        max_lyapunov_shift=max_lyapunov_shift,
        fail_closed=fail_closed,
        violations=violations,
    )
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
    cost_objective: str = "total_bytes",  # "total_bytes" | "time_us" | "byte_time"
    vram_headroom_frac: float = 0.80,
    fail_closed: bool = True,
) -> NetworkCodecPlan:
    """Global multi-layer, multi-domain Lagrangian optimizer over ``CodecExpr`` frontiers.

    Jointly allocates precision and latency across:
      - ``DataDomain.WEIGHT`` projections (``LUT4_16``, ``ResidualCode``, ``BlockSplitSum``, ``DiagonalGauge``)
      - ``DataDomain.KV_HOT`` / ``DataDomain.KV_COLD`` paged & ``K=V`` tied caches (``KVCacheCodec``)
      - ``DataDomain.WIRE_COMM`` cross-node collective edges over ``ClusterGraph`` (``WireCodecExpr``)
    under one shared VRAM/byte/latency/KL convex hull, failing closed on infeasible
    byte, KL, or Lyapunov-stability constraints.
    """
    if cluster is not None and not cluster.is_connected():
        raise NoFeasiblePlanError(
            f"ClusterGraph with nodes={cluster.node_ids} is disconnected; cannot solve multi-domain codec plan"
        )
    node = resolve_target_node(target)
    if not layers:
        return NetworkCodecPlan(
            node_sku=node.sku_id,
            assignments=(),
            avg_bpe=0.0,
            total_weight_bytes=0.0,
            total_weighted_kl=0.0,
            total_time_us=0.0,
            all_lyapunov_stable=True,
            feasible=True,
            violations=(),
        )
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

    # Track actual depth indices present across weight layers so antithetic partner
    # cancellation is ONLY credited when the paired depth `(d ^ 1)` actually exists.
    weight_depths = {
        int(spec.layer_idx) & 63
        for spec in layers
        if spec.domain == DataDomain.WEIGHT
    }
    violations: list[str] = []
    frontiers: list[list[LayerCodecCandidate]] = []
    for spec in layers:
        d_idx = int(spec.layer_idx) & 63
        partners = (
            (antithetic_fwht64_basis(d_idx ^ 1),)
            if (spec.domain == DataDomain.WEIGHT and (d_idx ^ 1) in weight_depths)
            else None
        )
        frontiers.append(
            _build_layer_frontier(
                spec,
                node,
                cluster=cluster,
                depth_L=depth_L,
                depth_idx=d_idx,
                temperature=temperature,
                max_lyapunov_shift=max_lyapunov_shift,
                allow_ldlq=allow_ldlq,
                allow_lut_atoms=allow_lut_atoms,
                cost_objective=cost_objective,
                partner_bases=partners,
                fail_closed=fail_closed,
                violations=violations,
            )
        )

    # Start every layer at its lowest-cost convex-hull point. If a non-byte objective
    # starts above byte_cap, fall back to each frontier's minimum-byte point first.
    pos = [0] * len(layers)
    cur_bytes = sum(frontiers[i][0].total_bytes for i in range(len(layers)))
    if cur_bytes > byte_cap + 1e-6 and cost_objective != "total_bytes":
        pos = [
            min(range(len(frontiers[i])), key=lambda k: frontiers[i][k].total_bytes)
            for i in range(len(layers))
        ]
        cur_bytes = sum(frontiers[i][pos[i]].total_bytes for i in range(len(layers)))
    cur_kl = sum(frontiers[i][pos[i]].weighted_kl for i in range(len(layers)))

    # Check initial byte budget BEFORE upgrades (never silently ignore infeasible init!).
    if cur_bytes > byte_cap + 1e-6:
        min_avg_bpe = (cur_bytes * 8.0 / total_params) if total_params > 0.0 else 0.0
        violations.append(
            f"byte_budget_exceeded: min_bytes={cur_bytes:.1f} > byte_cap={byte_cap:.1f} "
            f"(min_avg_bpe={min_avg_bpe:.3f})"
        )
    else:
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
    max_seen_shift = 0.0
    dom_bytes: dict[str, float] = {}
    dom_time: dict[str, float] = {}
    for i, spec in enumerate(layers):
        chosen = frontiers[i][pos[i]]
        carry = (
            RecurrentCarryCodec(base=ATOM_INT8, carry=ATOM_INT8, decay_aware=True, block_size=64)
            if spec.is_recurrent
            else None
        )
        max_seen_shift = max(max_seen_shift, chosen.lyapunov_shift)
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
                realized_rounding=chosen.realized_rounding,
            )
        )

    if max_total_kl is not None and cur_kl > float(max_total_kl) + 1e-12:
        violations.append(
            f"kl_budget_exceeded: total_kl={cur_kl:.6g} > max_total_kl={float(max_total_kl):.6g}"
        )
    if not all_stable and not any(v.startswith("lyapunov_unstable") for v in violations):
        violations.append(
            f"lyapunov_unstable: max_shift={max_seen_shift:.6g} > "
            f"max_lyapunov_shift={max_lyapunov_shift:.6g}"
        )

    if violations and fail_closed:
        raise NoFeasiblePlanError(
            "No feasible network codec plan: " + "; ".join(violations)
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
        feasible=(len(violations) == 0),
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# 2. Offline Parameter Compression Algorithms (Exact PyTorch FP32 Math)
# ---------------------------------------------------------------------------

@dataclass
class CalibrationStats:
    """Empirical per-projection activation statistics collected from real inputs."""

    act_rms: torch.Tensor        # [K] float32 sqrt(E[x_j^2])
    act_max: torch.Tensor        # [K] float32 max(|x_j|)
    hessian_64: torch.Tensor     # [K // 64, 64, 64] float32 E[x_blk x_blk^T]
    n_tokens: int


def accumulate_block64_hessian(
    x: torch.Tensor,
    h_acc: torch.Tensor | None = None,
    sum_x2: torch.Tensor | None = None,
    max_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Accumulate unnormalized sum(x_blk^T x_blk), sum(x^2), max(|x|), and token count."""
    xf = x.detach().to(torch.float32)
    k = int(xf.shape[-1])
    xf2 = xf.reshape(-1, k)
    t_cnt = int(xf2.shape[0])
    if t_cnt == 0:
        assert h_acc is not None and sum_x2 is not None and max_x is not None
        return h_acc, sum_x2, max_x, 0
    s2 = xf2.pow(2).sum(dim=0)
    mx = xf2.abs().amax(dim=0)
    if (k % 64) == 0:
        xb = xf2.reshape(t_cnt, k // 64, 64)
        hb = torch.einsum("tbi,tbj->bij", xb, xb)
    else:
        hb = torch.zeros((0, 64, 64), dtype=torch.float32, device=xf.device)
    if h_acc is None:
        return hb, s2, mx, t_cnt
    assert sum_x2 is not None and max_x is not None
    return h_acc + hb, sum_x2 + s2, torch.maximum(max_x, mx), t_cnt


def finalize_calibration_stats(
    h_acc: torch.Tensor,
    sum_x2: torch.Tensor,
    max_x: torch.Tensor,
    n_tokens: int,
) -> CalibrationStats:
    denom = float(max(1, n_tokens))
    return CalibrationStats(
        act_rms=(sum_x2 / denom).clamp_min(1e-12).sqrt().cpu().contiguous(),
        act_max=max_x.clamp_min(1e-6).cpu().contiguous(),
        hessian_64=(h_acc / denom).cpu().contiguous(),
        n_tokens=int(n_tokens),
    )


def rotate_hessian_64(hessian_64: torch.Tensor, depth_idx: int = 0) -> torch.Tensor:
    """Exact orthogonal conjugation H_rot = Q H Q^T for Walsh-antithetic FWHT64(depth_idx)."""
    h = hessian_64.detach().to(torch.float32)
    hq_t = fwht64_antithetic_torch(h, depth_idx=depth_idx, inverse=False)
    h_rot = fwht64_antithetic_torch(hq_t.transpose(-2, -1).contiguous(), depth_idx=depth_idx, inverse=False)
    return 0.5 * (h_rot + h_rot.transpose(-2, -1))


def fit_weighted_lloyd_max_16(
    w_work: torch.Tensor,
    *,
    h_diag: torch.Tensor | None = None,
    init_codebook: Sequence[float] = LLOYD_MAX_G16,
    iters: int = 10,
    max_samples: int = 262144,
) -> tuple[float, ...]:
    """Fit a layer-specific symmetric 16-centroid weighted Lloyd-Max codebook (0 extra bpe/us)."""
    w = w_work.detach().to(torch.float32)
    n, k = int(w.shape[0]), int(w.shape[1])
    n_blks = k // 64
    wb = w.reshape(n, n_blks, 64)
    sc = wb.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    z = (wb / sc).abs().reshape(-1)
    if h_diag is not None:
        hd = h_diag.detach().to(torch.float32).clamp_min(1e-8)
        hd_mean = float(hd.mean().item())
        hd_smooth = (hd + 0.15 * max(hd_mean, 1e-6)).sqrt()
        wt = hd_smooth.reshape(1, n_blks, 64).expand(n, n_blks, 64).reshape(-1)
    else:
        wt = torch.ones_like(z)
    nz = z > 1e-6
    if bool(nz.any()):
        z = z[nz]
        wt = wt[nz]
    if z.numel() > max_samples:
        step = max(1, z.numel() // max_samples)
        z = z[::step]
        wt = wt[::step]
    cb_init = sorted(float(c) for c in init_codebook)
    pos = torch.tensor(cb_init[8:16], dtype=torch.float32, device=w.device)
    for _ in range(max(1, int(iters))):
        idx = (z.unsqueeze(-1) - pos.unsqueeze(0)).abs().argmin(dim=-1)
        new_pos = pos.clone()
        for ci in range(8):
            mask = idx == ci
            if bool(mask.any()):
                wm = wt[mask]
                wsum = float(wm.sum().item())
                if wsum > 1e-12:
                    new_pos[ci] = (z[mask] * wm).sum() / wsum
        pos = torch.sort(new_pos)[0]
    pos_list = [float(x) for x in pos.tolist()]
    sym = [-x for x in reversed(pos_list)] + pos_list
    return tuple(sym)


def solve_diagonal_gauge(
    weight: torch.Tensor,
    act_channel_max: torch.Tensor,
    *,
    alpha: float = 0.5,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Cauchy-Schwarz / SmoothQuant diagonal gauge ``d`` and scaled weight ``W' = W * d``.

    Functional equivalence: ``X @ W^T == (X / d) @ (W * d)^T``.
    Folding ``1 / d`` into the preceding RMSNorm (or SwiGLU ``up_proj``) weight
    equalizes heavy-tail input channels at +0.00 bpe and +0.00 us runtime cost.
    """
    w = weight.detach().to(torch.float32)
    a_stat = act_channel_max.detach().to(torch.float32).abs().clamp_min(eps)
    w_rms = w.pow(2).mean(dim=0).sqrt()
    w_floor = max(eps, 0.1 * float(w_rms.median().item()))
    w_stat = w_rms.clamp_min(w_floor)
    d = a_stat.pow(alpha) / w_stat.pow(1.0 - alpha)
    # Geometric-mean normalize so overall weight/activation scale stays invariant.
    d = d / torch.exp(d.clamp_min(1e-6).log().mean())
    d = d.clamp(min=0.125, max=8.0)
    return d, w * d.unsqueeze(0)


def solve_optimal_diagonal_gauge(
    w_stack: torch.Tensor,
    act_rms: torch.Tensor,
    *,
    hessian_64: torch.Tensor | None = None,
    desc: CodecDescriptor | None = None,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75),
) -> tuple[torch.Tensor, float]:
    """Pick the strictly lowest-Hessian-MSE diagonal gauge ``d`` over ``alphas`` (monotonic vs identity)."""
    from .eager_guard import allow_compiler_frontend

    with allow_compiler_frontend("solve_optimal_diagonal_gauge"):
        w = w_stack.detach().to(torch.float32)
        k = int(w.shape[1])
        if hessian_64 is None or (k % 64) != 0:
            d, _ = solve_diagonal_gauge(w, act_rms, alpha=0.5)
            return d, 0.5
        n_sample = min(int(w.shape[0]), 256)
        step = max(1, int(w.shape[0]) // n_sample)
        ws = w[::step].contiguous()
        h64 = hessian_64.detach().to(torch.float32)
        if h64.ndim == 2:
            h64 = h64.unsqueeze(0).expand(k // 64, 64, 64)
        eval_desc = desc if desc is not None else CodecDescriptor(AtomId.LUT4_16, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, 0, 0)
        best_d = torch.ones((k,), dtype=torch.float32, device=w.device)
        best_alpha = 0.0
        best_loss = float("inf")
        for alpha in alphas:
            if alpha <= 0.0:
                d_cand = torch.ones((k,), dtype=torch.float32, device=w.device)
            else:
                d_cand, _ = solve_diagonal_gauge(w, act_rms, alpha=float(alpha))
            w_try = ws * d_cand.unsqueeze(0)
            inv_d = (1.0 / d_cand).reshape(k // 64, 64)
            h_try = h64 * inv_d.unsqueeze(2) * inv_d.unsqueeze(1)
            wd, wsc, wm = pack_codec_descriptor(w_try, eval_desc, hessian_64=None, use_ldlq=False)
            w_hat = dequant_codec_descriptor(wd, wsc, wm, eval_desc, int(w_try.shape[0]), k)
            diff = (w_try - w_hat).reshape(int(w_try.shape[0]), k // 64, 64)
            # Exact quadratic loss sum_n sum_b diff[n,b]^T H_try[b] diff[n,b]
            hd = torch.einsum("nbi,bij->nbj", diff, h_try)
            loss = float((hd * diff).sum().item())
            if loss < best_loss:
                best_loss = loss
                best_d = d_cand
                best_alpha = float(alpha)
        return best_d, best_alpha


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


def measure_tensor_moments(weight: Any, *, max_rows: int = 512) -> TensorMoments:
    """Measure exact raw & FWHT-64 block-64 outlier moments in O(min(N, max_rows) * K)."""
    w = weight.detach().to(torch.float32)
    if w.ndim != 2:
        w = w.reshape(-1, w.shape[-1])
    n_out, k_in = int(w.shape[0]), int(w.shape[1])
    if k_in < 64 or (k_in % 64) != 0:
        return TensorMoments()
    if n_out > max_rows:
        stride = max(1, n_out // max_rows)
        w = w[::stride][:max_rows]
    w = w.contiguous()

    def _stats_64(t: torch.Tensor) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
        b2 = t.reshape(-1, 64).pow(2)
        rms2 = float(b2.mean().clamp_min(1e-18))
        top5 = torch.topk(b2, k=5, dim=-1, largest=True, sorted=True).values  # [B, 5]
        # After stripping top-k outliers (k in 0,1,2,4), the new block max^2 is top5[:, k]
        p0 = float(top5[:, 0].mean()) / rms2
        p1 = float(top5[:, 1].mean()) / rms2
        p2 = float(top5[:, 2].mean()) / rms2
        p4 = float(top5[:, 4].mean()) / rms2
        tot_b = b2.sum(dim=-1).clamp_min(1e-18)
        e1 = float((top5[:, :1].sum(dim=-1) / tot_b).mean())
        e2 = float((top5[:, :2].sum(dim=-1) / tot_b).mean())
        e4 = float((top5[:, :4].sum(dim=-1) / tot_b).mean())
        return (
            (max(p0, 1.0), max(p1, 1.0), max(p2, 1.0), max(p4, 1.0)),
            (0.0, min(max(e1, 0.0), 0.95), min(max(e2, 0.0), 0.98), min(max(e4, 0.0), 0.99)),
        )

    raw_p, raw_e = _stats_64(w)
    w_rot = fwht64_antithetic_torch(w, depth_idx=0, inverse=False)
    rot_p, rot_e = _stats_64(w_rot)
    return TensorMoments(
        raw_bulk_peak_to_rms2=raw_p,
        raw_topk_energy_frac=raw_e,
        rot_bulk_peak_to_rms2=rot_p,
        rot_topk_energy_frac=rot_e,
    )


def quantize_block64_ldlq(
    weight_rot: torch.Tensor,
    hessian_64: torch.Tensor | None = None,
    *,
    bits: int = 4,
    codebook: Sequence[float] | None = None,
    damp_frac: float = 0.15,
    per_row_scale: bool = False,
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

    cb: torch.Tensor | None = None
    if codebook is not None:
        cb = torch.tensor(list(codebook), dtype=torch.float32, device=w.device)
        # Quantize scale to FP16 before LDLQ so error diffusion compensates scale rounding too.
        scales_raw = w_blks.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
        scales = scales_raw.to(torch.float16).float().clamp_min(1e-8)  # [N, n_blks]
    else:
        qmax = float((1 << (bits - 1)) - 1)
        if per_row_scale:
            row_sc = (w.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
            scales = row_sc.expand(n, n_blks).contiguous()  # [N, n_blks] exact FP32 per-row
        else:
            scales_raw = (w_blks.abs().amax(dim=-1) / qmax).clamp_min(1e-8)
            scales = scales_raw.to(torch.float16).float().clamp_min(1e-8)  # [N, n_blks]

    inv_s = 1.0 / scales  # [N, n_blks]
    if fb_rows is None:
        # Vectorized RTN fast path (no sequential column dependence).
        z = w_blks * inv_s.unsqueeze(-1)
        if cb is not None:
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
        if cb is not None:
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


def _pack_sparse_outliers_blk64(
    wb: torch.Tensor,
    sparse_k: int,
    sparse_dt: SparseDtype,
    *,
    h_diag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract top-k outliers per 64-block (Hessian-weighted when h_diag is supplied)."""
    n_out, n_blks, _ = wb.shape
    wb_res = wb.clone()
    if h_diag is not None:
        h_sqrt = h_diag.detach().to(dtype=torch.float32, device=wb.device).clamp_min(1e-8).sqrt()
        score = wb_res.abs() * h_sqrt.unsqueeze(0)
    else:
        score = wb_res.abs()
    top_idx = torch.topk(score, k=sparse_k, dim=-1, largest=True, sorted=True).indices
    top_val = torch.gather(wb_res, dim=-1, index=top_idx)
    wb_res.scatter_(dim=-1, index=top_idx, value=0.0)
    idx_u8 = top_idx.to(torch.uint8)
    if sparse_dt == SparseDtype.FP32:
        val_u8 = top_val.to(torch.float32).contiguous().view(torch.uint8).reshape(n_out, n_blks, sparse_k * 4)
    elif sparse_dt == SparseDtype.FP16:
        val_u8 = top_val.to(torch.float16).contiguous().view(torch.uint8).reshape(n_out, n_blks, sparse_k * 2)
    else:
        val_u8 = top_val.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(n_out, n_blks, sparse_k * 2)
    return wb_res, torch.cat([idx_u8, val_u8], dim=-1).contiguous()


def quantize_nvfp4_ldlq_2d(
    weight: torch.Tensor,
    hessian_64: torch.Tensor,
    *,
    damp_frac: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-64 Cholesky LDLQ quantizer onto the exact NVFP4 (block-16 FP8 + FP4_E2M1) grid."""
    wf = weight.detach().to(torch.float32).contiguous()
    n_out, k_in = int(wf.shape[0]), int(wf.shape[1])
    if (k_in % 64) != 0:
        from .fx_metal import quantize_nvfp4_2d

        return quantize_nvfp4_2d(wf.to(torch.bfloat16))
    n_blks = k_in // 64
    amax = float(wf.abs().amax().item())
    rsc = max(amax / (6.0 * 448.0), 1e-12)
    blocks16 = wf.reshape(n_out, k_in // 16, 16)
    sb_amax = blocks16.abs().amax(dim=-1)
    sf_f = (sb_amax * (1.0 / 6.0) / rsc).clamp(0.0, 448.0)
    sf_e4m3 = sf_f.to(torch.float8_e4m3fn)
    sf_u8 = sf_e4m3.view(torch.uint8).contiguous()
    sf_val = (sf_e4m3.float() * rsc).reshape(n_out, n_blks, 4)  # [N, n_blks, 4]
    inv_sf = torch.where(sf_val > 0.0, 1.0 / sf_val, torch.zeros_like(sf_val))

    h = hessian_64.detach().to(dtype=torch.float32, device=wf.device)
    if h.ndim == 2:
        h = h.unsqueeze(0).expand(n_blks, 64, 64)
    eye = torch.eye(64, dtype=torch.float32, device=wf.device).unsqueeze(0)
    diag_mean = h.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    h_inv = torch.linalg.inv(h + (damp_frac * diag_mean) * eye)
    u_inv = torch.linalg.cholesky(h_inv).transpose(-2, -1)
    fb_rows = u_inv / u_inv.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8).unsqueeze(-1)

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=wf.device,
    )
    work = wf.reshape(n_out, n_blks, 64).clone()
    nibs = torch.empty((n_out, n_blks, 64), dtype=torch.uint8, device=wf.device)
    for j in range(64):
        sub = j >> 4
        col = work[:, :, j]
        q_in = col * inv_sf[:, :, sub]
        av = q_in.abs()
        sign = (q_in < 0).to(torch.uint8) << 3
        mag = (
            (av > 0.25).to(torch.uint8)
            + (av >= 0.75).to(torch.uint8)
            + (av > 1.25).to(torch.uint8)
            + (av >= 1.75).to(torch.uint8)
            + (av > 2.5).to(torch.uint8)
            + (av >= 3.5).to(torch.uint8)
            + (av > 5.0).to(torch.uint8)
        )
        nib = sign | mag
        nibs[:, :, j] = nib
        q_val = lut[nib.to(torch.int64)] * sf_val[:, :, sub]
        if j + 1 < 64:
            err = col - q_val
            w_fb = fb_rows[:, j, j + 1 :]
            work[:, :, j + 1 :] = work[:, :, j + 1 :] - err.unsqueeze(-1) * w_fb.unsqueeze(0)

    nib_pair = nibs.reshape(n_out, k_in // 2, 2)
    w_data = (nib_pair[..., 0] | (nib_pair[..., 1] << 4)).contiguous()
    w_meta = torch.tensor([rsc], dtype=torch.float32, device=wf.device)
    return w_data, sf_u8, w_meta


def _unpack_sparse_outliers_blk64(
    w_meta: torch.Tensor,
    desc: CodecDescriptor,
    n_out: int,
    n_blks: int,
    device: torch.device,
) -> torch.Tensor:
    """Decode sparse top-k outlier overlay into [N, n_blks, 64] float32 residual."""
    out = torch.zeros((n_out, n_blks, 64), dtype=torch.float32, device=device)
    if desc.sparse_k <= 0:
        return out
    k = desc.sparse_k
    hdr = desc.meta_header_bytes()
    rec_b = desc.block64_sparse_bytes()
    raw = w_meta.contiguous().view(torch.uint8).reshape(-1)
    sp = raw[hdr : hdr + n_out * n_blks * rec_b].reshape(n_out, n_blks, rec_b)
    idx = sp[..., :k].to(torch.int64).clamp(0, 63)
    vb = sp[..., k:].contiguous()
    if desc.sparse_dt == SparseDtype.FP32:
        vals = vb.view(torch.float32).reshape(n_out, n_blks, k)
    elif desc.sparse_dt == SparseDtype.FP16:
        vals = vb.view(torch.float16).reshape(n_out, n_blks, k).to(torch.float32)
    else:
        vals = vb.view(torch.bfloat16).reshape(n_out, n_blks, k).to(torch.float32)
    out.scatter_add_(dim=-1, index=idx, src=vals)
    return out


def pack_codec_descriptor(
    weight: torch.Tensor,
    desc: CodecDescriptor,
    *,
    hessian_64: torch.Tensor | None = None,
    use_ldlq: bool = True,
    codebook: Sequence[float] = LLOYD_MAX_G16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factorized orthogonal packer for ANY ``CodecDescriptor`` (Atom x ScaleFmt x Basis x SparseK).

    Eliminates monolithic composite packing paths:
      1. Applies ``desc.basis`` (``IDENTITY`` / ``FWHT64(walsh_row)`` / ``RHT64``).
      2. Extracts ``desc.sparse_k`` exact per-64-block outliers in ``desc.sparse_dt``
         (composing natively with ``LUT4_16``, ``FP4_E2M1``, ``FP8_E4M3``, ``INT4/6/8``!).
      3. Quantizes the bulk residual with ``desc.atom`` (with Cholesky LDLQ when supplied).
      4. Packs ``w_meta`` cleanly as ``[optional 64B LUT / 16B gscale header] || [per-block sparse]``.
    """
    w_f = weight.detach().to(torch.float32).contiguous()
    n_out, k_in = int(w_f.shape[0]), int(w_f.shape[1])
    if desc.atom in (AtomId.BF16, AtomId.FP16, AtomId.FP32) and desc.basis == BasisKind.IDENTITY and desc.sparse_k == 0:
        w_data = w_f.contiguous() if desc.atom == AtomId.FP32 else w_f.to(torch.bfloat16).contiguous()
        w_scale = torch.ones((1,), dtype=torch.float16, device=w_f.device)
        w_meta = torch.zeros((64,), dtype=torch.uint8, device=w_f.device)
        return w_data, w_scale, w_meta

    if (k_in % 64) != 0 and not (
        desc.basis == BasisKind.IDENTITY and desc.sparse_k == 0 and desc.atom in (AtomId.FP4_E2M1, AtomId.FP8_E4M3)
    ):
        raise ValueError(f"CodecDescriptor {desc.label()} requires K % 64 == 0, got K={k_in}")

    # 1. Orthogonal basis transform (and exact Hessian conjugation H_rot = Q H Q^T!)
    eff_h_raw = hessian_64.to(device=w_f.device, dtype=torch.float32) if (hessian_64 is not None and use_ldlq) else None
    if desc.basis in (BasisKind.FWHT64, BasisKind.RHT64):
        wr = int(desc.walsh_row) & 63
        w_work = fwht64_antithetic_torch(w_f, depth_idx=wr, inverse=False)
        eff_h = rotate_hessian_64(eff_h_raw, depth_idx=wr) if eff_h_raw is not None else None
    else:
        w_work = w_f
        eff_h = eff_h_raw

    # 2. Orthogonal per-block sparse outlier extraction (Hessian-weighted when calibrated!)
    n_blks = k_in // 64
    h_diag = None
    if eff_h is not None and n_blks > 0:
        if eff_h.ndim == 2:
            h_diag = eff_h.diagonal(dim1=-2, dim2=-1).unsqueeze(0).expand(n_blks, 64)
        elif eff_h.ndim == 3 and eff_h.shape[0] == n_blks:
            h_diag = eff_h.diagonal(dim1=-2, dim2=-1)
    sparse_u8: torch.Tensor | None = None
    if desc.sparse_k > 0:
        wb_res, sp = _pack_sparse_outliers_blk64(
            w_work.reshape(n_out, n_blks, 64), desc.sparse_k, desc.sparse_dt, h_diag=h_diag
        )
        w_work = wb_res.reshape(n_out, k_in)
        sparse_u8 = sp.reshape(-1)

    # 3. Terminal atom quantization
    hdr_u8: torch.Tensor | None = None
    if desc.atom == AtomId.FP4_E2M1:
        if eff_h is not None and (k_in % 64) == 0:
            w_data, w_scale, w_g = quantize_nvfp4_ldlq_2d(w_work, eff_h)
        else:
            from .fx_metal import quantize_nvfp4_2d

            w_data, w_scale, w_g = quantize_nvfp4_2d(w_work.to(torch.bfloat16))
        if desc.lut_kind == LutKind.NVFP4_GSCALE:
            hdr = torch.zeros((16,), dtype=torch.uint8, device=w_f.device)
            hdr[:4].copy_(w_g.to(torch.float32).reshape(1).view(torch.uint8))
            hdr_u8 = hdr
        if sparse_u8 is None:
            return w_data, w_scale, w_g
    elif desc.atom == AtomId.FP8_E4M3:
        if (k_in % 32) != 0:
            raise ValueError(f"FP8_E4M3 requires K % 32 == 0, got K={k_in}")
        blks = w_work.reshape(n_out, k_in // 32, 32)
        amax = blks.abs().amax(dim=-1).clamp_min(1e-12)
        exp_i = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32).clamp(-126, 127)
        w_scale = (exp_i + 127).to(torch.uint8).contiguous()
        scale_f = torch.pow(2.0, exp_i.float()).unsqueeze(-1)
        q_fp8 = (blks / scale_f).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_data = q_fp8.view(torch.uint8).reshape(n_out, k_in).contiguous()
    elif desc.atom == AtomId.LUT4_16:
        eff_cb = (
            fit_weighted_lloyd_max_16(w_work, h_diag=h_diag, init_codebook=codebook)
            if (use_ldlq and (eff_h is not None or desc.sparse_k > 0))
            else tuple(codebook)[:16]
        )
        _, codes, scales = quantize_block64_ldlq(w_work, eff_h, bits=4, codebook=eff_cb)
        c_pair = codes.reshape(n_out, n_blks, 32, 2)
        w_data = ((c_pair[..., 0] & 0xF) | ((c_pair[..., 1] & 0xF) << 4)).to(torch.uint8).reshape(n_out, n_blks * 32).contiguous()
        w_scale = scales.to(torch.float16).contiguous()
        hdr_u8 = torch.tensor(list(eff_cb)[:16], dtype=torch.float32, device=w_f.device).view(torch.uint8).contiguous()
    elif desc.atom == AtomId.INT4_SYM:
        is_row_sc = desc.scale_fmt == ScaleFmt.PER_ROW_FP32
        _, codes, scales = quantize_block64_ldlq(w_work, eff_h, bits=4, per_row_scale=is_row_sc)
        u4 = (codes + 1).clamp(0, 15)
        c_pair = u4.reshape(n_out, n_blks, 32, 2)
        w_data = ((c_pair[..., 0] & 0xF) | ((c_pair[..., 1] & 0xF) << 4)).to(torch.uint8).reshape(n_out, n_blks * 32).contiguous()
        w_scale = scales[:, 0].to(torch.float32).contiguous() if is_row_sc else scales.to(torch.float16).contiguous()
    elif desc.atom == AtomId.INT4_ASYM_ZP:
        wb = w_work.reshape(n_out, n_blks, 64)
        w_min = wb.amin(dim=-1)
        w_max = wb.amax(dim=-1)
        sc = ((w_max - w_min) / 15.0).clamp_min(1e-7)
        q = torch.round((wb - w_min.unsqueeze(-1)) / sc.unsqueeze(-1)).clamp(0, 15).to(torch.int64)
        c_pair = q.reshape(n_out, n_blks, 32, 2)
        w_data = ((c_pair[..., 0] & 0xF) | ((c_pair[..., 1] & 0xF) << 4)).to(torch.uint8).reshape(n_out, n_blks * 32).contiguous()
        w_scale = torch.stack((sc.to(torch.float16), w_min.to(torch.float16)), dim=-1).contiguous()
    elif desc.atom == AtomId.INT6_SYM:
        is_row_sc = desc.scale_fmt == ScaleFmt.PER_ROW_FP32
        _, codes, scales = quantize_block64_ldlq(w_work, eff_h, bits=6, per_row_scale=is_row_sc)
        c = codes.clamp(0, 62).reshape(n_out, n_blks, 4, 8, 2).to(torch.int64)
        p = (c[..., 0] & 63) | ((c[..., 1] & 63) << 6)
        w0 = p[..., 0] | (p[..., 1] << 12) | ((p[..., 2] & 0xFF) << 24)
        w1 = (p[..., 2] >> 8) | (p[..., 3] << 4) | (p[..., 4] << 16) | ((p[..., 5] & 0xF) << 28)
        w2 = (p[..., 5] >> 4) | (p[..., 6] << 8) | (p[..., 7] << 20)
        words = torch.stack((w0, w1, w2), dim=-1)
        b = torch.stack(
            (words & 0xFF, (words >> 8) & 0xFF, (words >> 16) & 0xFF, (words >> 24) & 0xFF),
            dim=-1,
        ).to(torch.uint8)
        w_data = b.reshape(n_out, n_blks * 48).contiguous()
        w_scale = scales[:, 0].to(torch.float32).contiguous() if is_row_sc else scales.to(torch.float16).contiguous()
    elif desc.atom == AtomId.INT8_SYM:
        is_row_sc = desc.scale_fmt == ScaleFmt.PER_ROW_FP32
        _, codes, scales = quantize_block64_ldlq(w_work, eff_h, bits=8, per_row_scale=is_row_sc)
        q_i8 = (codes - 127).clamp(-127, 127).to(torch.int8)
        w_data = q_i8.view(torch.uint8).reshape(n_out, k_in).contiguous()
        w_scale = scales[:, 0].to(torch.float32).contiguous() if is_row_sc else scales.to(torch.float16).contiguous()
    elif desc.atom == AtomId.STREAM_LUT_I8:
        # 2-bit symmetric Gaussian Lloyd-Max int8 SRAM-LUT ([-127, -38, 38, 127] / 127.0) with PER_ROW_FP32 scale.
        lut_i8 = torch.tensor([-127, -38, 38, 127], dtype=torch.int8, device=w_f.device)
        row_rms = w_work.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
        row_sc = (row_rms * (1.5104 / 127.0)).clamp_min(1e-8).to(torch.float32)  # optimal 4-level Gaussian outer centroid
        cb_f = lut_i8.float() * (127.0 / 127.0)
        z = w_work / row_sc.unsqueeze(-1)
        idx = (z.unsqueeze(-1) - cb_f).abs().argmin(dim=-1).to(torch.uint8)
        idx4 = idx.reshape(n_out, n_blks, 16, 4)
        w_data = (
            (idx4[..., 0] & 3)
            | ((idx4[..., 1] & 3) << 2)
            | ((idx4[..., 2] & 3) << 4)
            | ((idx4[..., 3] & 3) << 6)
        ).reshape(n_out, n_blks * 16).contiguous()
        w_scale = row_sc.contiguous()
        hdr = torch.zeros((64,), dtype=torch.uint8, device=w_f.device)
        hdr[:4].copy_(lut_i8.view(torch.uint8))
        hdr_u8 = hdr
    elif desc.atom == AtomId.BF16:
        w_data = w_work.to(torch.bfloat16).contiguous()
        w_scale = torch.ones((n_out, max(1, n_blks)), dtype=torch.float16, device=w_f.device)
    else:
        raise ValueError(f"Unsupported atom in pack_codec_descriptor: {desc.atom.name}")

    # 4. Assemble w_meta = [optional header] || [optional sparse outlier records]
    parts: list[torch.Tensor] = []
    if hdr_u8 is not None:
        parts.append(hdr_u8.reshape(-1))
    if sparse_u8 is not None:
        parts.append(sparse_u8.reshape(-1))
    if not parts:
        w_meta = torch.ones((16,), dtype=torch.float32, device=w_f.device)
    elif hdr_u8 is not None and sparse_u8 is None and desc.lut_kind == LutKind.LUT16_F32:
        w_meta = hdr_u8.view(torch.float32).contiguous()
    else:
        w_meta = torch.cat(parts, dim=0).contiguous()
    return w_data, w_scale, w_meta


def dequant_codec_descriptor(
    w_data: torch.Tensor,
    w_scale: torch.Tensor,
    w_meta: torch.Tensor,
    desc: CodecDescriptor,
    n_out: int,
    k_in: int,
) -> torch.Tensor:
    """Exact reference dequantizer mirroring ``pack_codec_descriptor`` and Metal/SM120 kernels."""
    dev = w_data.device
    n_blks = k_in // 64
    if desc.atom in (AtomId.BF16, AtomId.FP16):
        wb = w_data.view(torch.bfloat16).to(torch.float32).reshape(n_out, k_in)
    elif desc.atom == AtomId.FP32:
        wb = w_data.view(torch.float32).reshape(n_out, k_in)
    elif desc.atom == AtomId.FP4_E2M1:
        _fp4_lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
            device=dev,
        )
        b = w_data.reshape(n_out, k_in // 2).to(torch.int64)
        idx = torch.stack((b & 0xF, (b >> 4) & 0xF), dim=-1).reshape(n_out, k_in // 16, 16)
        q = _fp4_lut[idx]
        s_fp8 = w_scale.contiguous().view(torch.float8_e4m3fn).to(torch.float32).reshape(n_out, k_in // 16, 1)
        if desc.lut_kind == LutKind.NVFP4_GSCALE:
            g_s = float(w_meta.contiguous().view(torch.uint8).reshape(-1)[:4].view(torch.float32).item())
        else:
            g_s = 1.0
        wb = (q * s_fp8 * g_s).reshape(n_out, k_in)
    elif desc.atom == AtomId.FP8_E4M3:
        q = w_data.contiguous().view(torch.float8_e4m3fn).to(torch.float32).reshape(n_out, k_in // 32, 32)
        sc = torch.pow(2.0, (w_scale.to(torch.int32) - 127).float()).unsqueeze(-1)
        wb = (q * sc).reshape(n_out, k_in)
    elif desc.atom == AtomId.LUT4_16:
        cb = w_meta.contiguous().view(torch.uint8).reshape(-1)[:64].view(torch.float32)
        b = w_data.reshape(n_out, n_blks, 32).to(torch.int64)
        idx = torch.stack((b & 0xF, (b >> 4) & 0xF), dim=-1).reshape(n_out, n_blks, 64)
        sc = w_scale.to(torch.float32).reshape(n_out, n_blks, 1)
        wb = (cb[idx] * sc).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT4_SYM:
        b = w_data.reshape(n_out, n_blks, 32).to(torch.int32)
        q = torch.stack((b & 0xF, (b >> 4) & 0xF), dim=-1).reshape(n_out, n_blks, 64) - 8
        sc = (
            w_scale.to(torch.float32).reshape(n_out, 1, 1)
            if desc.scale_fmt == ScaleFmt.PER_ROW_FP32
            else w_scale.to(torch.float32).reshape(n_out, n_blks, 1)
        )
        wb = (q.float() * sc).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT4_ASYM_ZP:
        b = w_data.reshape(n_out, n_blks, 32).to(torch.int32)
        q = torch.stack((b & 0xF, (b >> 4) & 0xF), dim=-1).reshape(n_out, n_blks, 64).float()
        s2 = w_scale.to(torch.float32).reshape(n_out, n_blks, 2)
        wb = (q * s2[..., 0:1] + s2[..., 1:2]).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT6_SYM:
        raw = w_data.reshape(n_out, n_blks, 4, 3, 4).to(torch.int64)
        words = raw[..., 0] | (raw[..., 1] << 8) | (raw[..., 2] << 16) | (raw[..., 3] << 24)
        w0, w1, w2 = words[..., 0], words[..., 1], words[..., 2]
        vals = [
            w0 & 63, (w0 >> 6) & 63, (w0 >> 12) & 63, (w0 >> 18) & 63,
            (w0 >> 24) & 63, ((w0 >> 30) & 3) | ((w1 & 15) << 2),
            (w1 >> 4) & 63, (w1 >> 10) & 63, (w1 >> 16) & 63, (w1 >> 22) & 63,
            ((w1 >> 28) & 15) | ((w2 & 3) << 4), (w2 >> 2) & 63,
            (w2 >> 8) & 63, (w2 >> 14) & 63, (w2 >> 20) & 63, (w2 >> 26) & 63,
        ]
        q = (torch.stack(vals, dim=-1).reshape(n_out, n_blks, 64) - 31).float()
        sc = (
            w_scale.to(torch.float32).reshape(n_out, 1, 1)
            if desc.scale_fmt == ScaleFmt.PER_ROW_FP32
            else w_scale.to(torch.float32).reshape(n_out, n_blks, 1)
        )
        wb = (q * sc).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT8_SYM:
        q = w_data.contiguous().view(torch.int8).float().reshape(n_out, n_blks, 64)
        sc = (
            w_scale.to(torch.float32).reshape(n_out, 1, 1)
            if desc.scale_fmt == ScaleFmt.PER_ROW_FP32
            else w_scale.to(torch.float32).reshape(n_out, n_blks, 1)
        )
        wb = (q * sc).reshape(n_out, k_in)
    elif desc.atom == AtomId.STREAM_LUT_I8:
        lut_i8 = w_meta.contiguous().view(torch.uint8).reshape(-1)[:4].view(torch.int8).float()
        b = w_data.reshape(n_out, n_blks, 16).to(torch.int64)
        idx = torch.stack((b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3), dim=-1).reshape(n_out, n_blks, 64)
        sc = w_scale.to(torch.float32).reshape(n_out, 1, 1)
        wb = (lut_i8[idx] * sc).reshape(n_out, k_in)
    else:
        raise ValueError(f"Unsupported atom in dequant_codec_descriptor: {desc.atom.name}")

    if desc.sparse_k > 0:
        wb = (wb.reshape(n_out, n_blks, 64) + _unpack_sparse_outliers_blk64(w_meta, desc, n_out, n_blks, dev)).reshape(n_out, k_in)
    if desc.basis in (BasisKind.FWHT64, BasisKind.RHT64):
        wb = fwht64_antithetic_torch(wb, depth_idx=int(desc.walsh_row) & 63, inverse=True)
    return wb


def pack_wcodec_2d(
    weight: torch.Tensor,
    codec: StorageCodec | CodecDescriptor | int,
    *,
    depth_idx: int = 0,
    hessian_64: torch.Tensor | None = None,
    use_ldlq: bool = True,
    codebook: Sequence[float] = LLOYD_MAX_G16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``[N, K]`` weight into ``(w_data, w_scale, w_meta)`` via ``CodecDescriptor``."""
    desc = codec if isinstance(codec, CodecDescriptor) else CodecDescriptor.from_legacy(codec, depth_idx=depth_idx)
    return pack_codec_descriptor(weight, desc, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)


@dataclass
class PackedCodecTree:
    """Recursive packed representation of ANY composed ``CodecExpr``."""

    kind: str  # "descriptor" | "residual" | "block_split" | "subspace"
    expr: CodecExpr
    n_out: int
    k_in: int
    desc: CodecDescriptor | None = None
    w_data: torch.Tensor | None = None
    w_scale: torch.Tensor | None = None
    w_meta: torch.Tensor | None = None
    # Residual / Subspace fields
    base_tree: PackedCodecTree | None = None
    res_tree: PackedCodecTree | None = None
    u_res: torch.Tensor | None = None
    v_res: torch.Tensor | None = None
    mmse_gain: float = 1.0
    # BlockSplit fields
    perm: torch.Tensor | None = None
    strata: tuple[tuple[str, int, PackedCodecTree], ...] = ()
    realized_rounding: str = "rtn"


_LDLQ_CAPABLE_ATOMS = frozenset(
    {
        AtomId.INT4_SYM,
        AtomId.INT6_SYM,
        AtomId.INT8_SYM,
        AtomId.LUT4_16,
        AtomId.FP4_E2M1,
    }
)


def pack_codec_expr(
    weight: torch.Tensor,
    expr: CodecExpr,
    *,
    hessian_64: torch.Tensor | None = None,
    use_ldlq: bool = True,
    codebook: Sequence[float] = LLOYD_MAX_G16,
) -> PackedCodecTree:
    """Recursively pack ANY arbitrary composed ``CodecExpr`` into a ``PackedCodecTree``."""
    w_f = weight.detach().to(torch.float32).contiguous()
    n_out, k_in = int(w_f.shape[0]), int(w_f.shape[1])

    desc = lower_expr_to_descriptor(expr)
    if desc is not None:
        wd, ws, wm = pack_codec_descriptor(w_f, desc, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)
        used_ldlq = bool(
            use_ldlq
            and hessian_64 is not None
            and desc.atom in _LDLQ_CAPABLE_ATOMS
            and (k_in % 64) == 0
        )
        return PackedCodecTree(
            kind="descriptor",
            expr=expr,
            n_out=n_out,
            k_in=k_in,
            desc=desc,
            w_data=wd,
            w_scale=ws,
            w_meta=wm,
            realized_rounding="ldlq" if used_ldlq else "rtn",
        )

    cur: Any = expr.unwrap_transforms().core

    if isinstance(cur, BlockSplitSum):
        perm = (
            torch.tensor(list(cur.perm_indices), dtype=torch.int64, device=w_f.device)
            if cur.perm_indices and len(cur.perm_indices) == k_in
            else torch.arange(k_in, dtype=torch.int64, device=w_f.device)
        )
        w_p = w_f[:, perm].contiguous()
        cursor = 0
        packed_strata: list[tuple[str, int, PackedCodecTree]] = []
        for st in cur.strata:
            if st.width <= 0:
                continue
            seg = w_p[:, cursor : cursor + st.width].contiguous()
            cursor += st.width
            packed_strata.append((st.name, st.width, pack_codec_expr(seg, st.codec, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)))
        return PackedCodecTree(
            kind="block_split", expr=expr, n_out=n_out, k_in=k_in, perm=perm, strata=tuple(packed_strata)
        )

    if isinstance(cur, ResidualCode):
        base_tree = pack_codec_expr(w_f, cur.base, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)
        w_base = dequant_codec_tree(base_tree)
        if cur.rank_r > 0:
            res_info = pack_residual_svd_mmse(w_f, w_base, rank_r=int(cur.rank_r), mmse_gauge=bool(cur.mmse_gauge))
            u_int = res_info["u_int"]
            u_scale = res_info["u_scale"]
            v_int = res_info["v_int"]
            v_scale = res_info["v_scale"]
            assert (
                isinstance(u_int, torch.Tensor)
                and isinstance(u_scale, torch.Tensor)
                and isinstance(v_int, torch.Tensor)
                and isinstance(v_scale, torch.Tensor)
            )
            u_res = (u_int.float() * u_scale.unsqueeze(0)).to(torch.bfloat16).contiguous()
            v_res = (v_int.float() * v_scale.unsqueeze(1)).to(torch.bfloat16).contiguous()
            return PackedCodecTree(
                kind="residual",
                expr=expr,
                n_out=n_out,
                k_in=k_in,
                base_tree=base_tree,
                u_res=u_res,
                v_res=v_res,
                mmse_gain=float(res_info["mmse_gain"]),
            )
        r_mat = w_f - w_base
        res_tree = pack_codec_expr(r_mat, cur.residual, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)
        return PackedCodecTree(kind="residual", expr=expr, n_out=n_out, k_in=k_in, base_tree=base_tree, res_tree=res_tree)

    if isinstance(cur, SubspaceSplitSum):
        r = max(1, min(int(cur.rank_r), n_out, k_in))
        u_s, s_s, vh_s = torch.linalg.svd(w_f, full_matrices=False)
        u_r = (u_s[:, :r] * s_s[:r].unsqueeze(0)).to(torch.bfloat16).contiguous()
        v_r = vh_s[:r, :].to(torch.bfloat16).contiguous()
        w_comp = w_f - (u_r.float() @ v_r.float())
        base_tree = pack_codec_expr(w_comp, cur.complement, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)
        return PackedCodecTree(
            kind="subspace", expr=expr, n_out=n_out, k_in=k_in, base_tree=base_tree, u_res=u_r, v_res=v_r
        )

    raise ValueError(f"Unsupported CodecExpr in pack_codec_expr: {type(expr).__name__}")


def dequant_codec_tree(tree: PackedCodecTree) -> torch.Tensor:
    """Recursively dequantize any ``PackedCodecTree`` back to ``[N, K]`` float32."""
    if tree.kind == "descriptor":
        assert tree.desc is not None and tree.w_data is not None and tree.w_scale is not None and tree.w_meta is not None
        return dequant_codec_descriptor(tree.w_data, tree.w_scale, tree.w_meta, tree.desc, tree.n_out, tree.k_in)
    if tree.kind == "block_split":
        assert tree.perm is not None
        segs = [dequant_codec_tree(st_tree) for _, _, st_tree in tree.strata]
        w_p = torch.cat(segs, dim=1)
        out = torch.empty_like(w_p)
        out[:, tree.perm] = w_p
        return out
    if tree.kind in ("residual", "subspace"):
        assert tree.base_tree is not None
        w_b = dequant_codec_tree(tree.base_tree)
        if tree.u_res is not None and tree.v_res is not None:
            return (w_b + tree.u_res.float() @ tree.v_res.float()) * float(tree.mmse_gain)
        assert tree.res_tree is not None
        return w_b + dequant_codec_tree(tree.res_tree)
    raise ValueError(f"Unknown PackedCodecTree kind: {tree.kind}")


def extract_codec_pack_spec(
    expr: CodecExpr,
    *,
    has_hessian: bool | None = None,
) -> dict[str, Any]:
    """Unwrap any composed ``CodecExpr`` into concrete packing parameters + factorized ``CodecDescriptor``."""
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
            d_rec = recover_walsh_row64(xor_mask)
            if d_rec is not None:
                depth_idx = d_rec
            _scan_meta(node.inner)
        elif isinstance(node, SparseOutlierSplit):
            _scan_meta(node.bulk)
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
    eff_ldlq = use_ldlq if has_hessian is None else (use_ldlq and bool(has_hessian))
    realized_rounding = "ldlq" if eff_ldlq else "rtn"

    # First check direct factorized descriptor lowering (handles ALL Atom x Basis x SparseK!)
    direct_desc = lower_expr_to_descriptor(expr)
    if direct_desc is not None:
        legacy_sc = direct_desc.to_legacy_storage_codec()
        return {
            "kind": "wcodec",
            "expr": expr,
            "codec_desc": direct_desc,
            "base_codec": legacy_sc if legacy_sc is not None else StorageCodec.LUT4_16,
            "depth_idx": direct_desc.walsh_row,
            "use_ldlq": eff_ldlq,
            "realized_rounding": realized_rounding,
            "use_diagonal_gauge": use_diag,
            "gauge_alpha": gauge_alpha,
            "rank_r": 0,
            "mmse_gauge": False,
        }

    cur = expr.unwrap_transforms().core

    if isinstance(cur, BlockSplitSum):
        s0_desc = lower_expr_to_descriptor(cur.strata[0].codec) if cur.strata else None
        s0_legacy = s0_desc.to_legacy_storage_codec() if s0_desc is not None else None
        return {
            "kind": "block_split",
            "expr": cur,
            "codec_desc": s0_desc,
            "base_codec": s0_legacy if s0_legacy is not None else StorageCodec.HAD_INT4,
            "depth_idx": depth_idx,
            "use_ldlq": eff_ldlq,
            "realized_rounding": realized_rounding,
            "use_diagonal_gauge": use_diag,
            "gauge_alpha": gauge_alpha,
            "rank_r": 0,
            "mmse_gauge": False,
        }
    if isinstance(cur, (ResidualCode, SubspaceSplitSum)):
        base_expr = cur.base if isinstance(cur, ResidualCode) else cur.complement
        base_desc = lower_expr_to_descriptor(base_expr)
        base_legacy = base_desc.to_legacy_storage_codec() if base_desc is not None else None
        base_sc = base_legacy if base_legacy is not None else StorageCodec.HAD_INT4
        return {
            "kind": "residual",
            "expr": cur,
            "codec_desc": base_desc,
            "base_codec": base_sc,
            "depth_idx": base_desc.walsh_row if base_desc is not None else depth_idx,
            "use_ldlq": eff_ldlq,
            "realized_rounding": realized_rounding,
            "use_diagonal_gauge": use_diag,
            "gauge_alpha": gauge_alpha,
            "rank_r": int(cur.rank_r) if int(cur.rank_r) > 0 else 16,
            "mmse_gauge": bool(getattr(cur, "mmse_gauge", True)),
        }
    resolved_sc = lower_atom_to_storage_codec(cur)
    base_sc = resolved_sc if resolved_sc is not None else StorageCodec.HAD_INT6
    return {
        "kind": "wcodec",
        "expr": cur,
        "codec_desc": CodecDescriptor.from_legacy(base_sc, depth_idx),
        "base_codec": base_sc,
        "depth_idx": depth_idx,
        "use_ldlq": eff_ldlq,
        "realized_rounding": realized_rounding,
        "use_diagonal_gauge": use_diag,
        "gauge_alpha": gauge_alpha,
        "rank_r": 0,
        "mmse_gauge": False,
    }


def solve_representations(
    alg_ir: Any,
    target: str | NodeArch = M5_ULTRA_NODE,
    *,
    max_total_kl: float | None = None,
    timing_duals: Mapping[str, Any] | None = None,
    temperature: float = 0.7,
    max_fixed_point_iters: int = 3,
    link_gbs: float = 10.0,
    link_latency_us: float = 1.5,
    allow_ldlq: bool = True,
    allow_lut_atoms: bool = True,
    cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None,
    src_rank: Any = 0,
) -> Any:
    """Sole sealed solver transforming ``AlgIR[Unencoded] -> CodedIR``.

    Implements Sections 2.2, 2.4, 2.5, and 2.6 of
    ``design/SPEC-total-closure-extensive-magnitudes.md``:
      1. Measure-zero values (``is_measure_zero=True``) receive ``ATOM_ZERO`` (0 payload bytes).
      2. Uncontracted edges (no ``DistortionContract`` on value or consumer and no global
         ``max_total_kl``) receive the honest bottom-of-lattice default:
         2-bit SRAM-LUT weight @ 4-bit split activation -> ``INT8@INT8`` NAX
         (never silent ``BF16`` or ``FP32``).
      3. Contracted edges run a concurrency-aware dual-price fixed-point loop coupled
         with ``graph_solver.extract_edge_timing_duals``:
           - Off-critical-path slack edges absorb free extra rate (``D_e -> 0`` at ``ΔT = 0``),
             releasing distortion budget ``ε`` to compress critical-path bottlenecks harder.
           - Critical-path edges minimize ``shadow_price * bytes_e + excess_us`` under the
             remaining KL budget.
      4. Jointly attaches AOT-solved ``TilePlan`` and certificate-verified
         ``CrossingTransportPlan`` metadata via ``graph_solver.solve_crossing_transports_for_dag``.
    """
    from .graph_solver import extract_edge_timing_duals, solve_crossing_transports_for_dag
    from .magnitude_ir import (
        AlgContractNode,
        AlgCrossingNode,
        AlgOnlineMonoidNode,
        CodedIR,
        EdgeRepresentation,
        EdgeTimingDual,
        _mint_coded_ir,
    )

    node = resolve_target_node(target)
    depth_L = max(1, len(alg_ir.nodes))
    supplied_duals: dict[str, EdgeTimingDual] = dict(alg_ir.timing_duals)
    if timing_duals is not None:
        supplied_duals.update(timing_duals)

    # Map each value/crossing edge to its geometry and optional distortion contract.
    edge_meta: dict[str, dict[str, Any]] = {}
    for vid, mv in alg_ir.values.items():
        m_dim = int(mv.shape[0]) if len(mv.shape) >= 2 else 1
        k_dim = int(mv.shape[-1]) if len(mv.shape) >= 1 else 64
        n_dim = int(mv.shape[-2]) if len(mv.shape) >= 2 else max(1, mv.numel // max(1, k_dim))
        edge_meta[vid] = {
            "kind": "value",
            "domain": mv.domain,
            "m": m_dim,
            "n": n_dim,
            "k": k_dim,
            "numel": mv.numel,
            "layer_idx": 0,
            "is_zero": mv.is_measure_zero,
            "moments": mv.moments,
            "contract": mv.distortion_contract,
            "sensitivity": mv.sensitivity,
        }

    for nd in alg_ir.nodes:
        if isinstance(nd, AlgContractNode):
            for role, eid, dom in (("weight", nd.rhs, DataDomain.WEIGHT), ("act", nd.lhs, DataDomain.RESIDUAL_ACT)):
                if eid in edge_meta:
                    edge_meta[eid]["m"] = nd.m
                    edge_meta[eid]["n"] = nd.n
                    edge_meta[eid]["k"] = nd.k
                    edge_meta[eid]["layer_idx"] = nd.layer_idx
                    if edge_meta[eid]["contract"] is None and nd.distortion_contract is not None:
                        edge_meta[eid]["contract"] = nd.distortion_contract
                    if role == "weight":
                        edge_meta[eid]["domain"] = DataDomain.WEIGHT
                else:
                    edge_meta[eid] = {
                        "kind": "value",
                        "domain": dom,
                        "m": nd.m,
                        "n": nd.n,
                        "k": nd.k,
                        "numel": (nd.n * nd.k) if role == "weight" else (nd.m * nd.k),
                        "layer_idx": nd.layer_idx,
                        "is_zero": False,
                        "moments": TensorMoments(),
                        "contract": nd.distortion_contract,
                        "sensitivity": nd.sensitivity,
                    }
            if nd.out not in edge_meta:
                edge_meta[nd.out] = {
                    "kind": "value",
                    "domain": DataDomain.RESIDUAL_ACT,
                    "m": nd.m,
                    "n": nd.n,
                    "k": nd.n,
                    "numel": nd.m * nd.n,
                    "layer_idx": nd.layer_idx,
                    "is_zero": False,
                    "moments": TensorMoments(),
                    "contract": nd.distortion_contract,
                    "sensitivity": nd.sensitivity,
                }
        elif isinstance(nd, AlgCrossingNode):
            src_zero = bool(edge_meta.get(nd.src, {}).get("is_zero", False))
            edge_meta[nd.node_id] = {
                "kind": "crossing",
                "domain": DataDomain.WIRE_COMM,
                "m": 1,
                "n": nd.num_elems,
                "k": 64,
                "numel": nd.num_elems,
                "layer_idx": nd.layer_idx,
                "is_zero": src_zero,
                "moments": edge_meta.get(nd.src, {}).get("moments", TensorMoments()),
                "contract": nd.distortion_contract or edge_meta.get(nd.src, {}).get("contract"),
                "sensitivity": float(edge_meta.get(nd.src, {}).get("sensitivity", 1.0)),
            }

    def _candidate_pool(meta: dict[str, Any], dual: EdgeTimingDual | None) -> list[tuple[CodecExpr, float, float, float, float, ExecCodomain]]:
        """Return ``(expr, bpe, snr_db, kl, time_us, exec_codomain)`` ordered by bpe ascending."""
        dom = meta["domain"]
        d_idx = int(meta["layer_idx"]) & 63
        basis = antithetic_fwht64_basis(d_idx) if d_idx > 0 else RAD_FWHT64_BASIS
        m_v, n_v, k_v = max(1, int(meta["m"])), max(1, int(meta["n"])), max(64, int(meta["k"]))
        mom = meta["moments"]
        eff_link_gbs = dual.link_gbs if (dual is not None and dual.link_gbs > 0.0) else link_gbs
        eff_link_lat = dual.link_latency_us if (dual is not None and dual.link_latency_us > 0.0) else link_latency_us

        exprs: list[CodecExpr] = []
        if dom == DataDomain.WIRE_COMM:
            for leaf in (
                StreamLutCode(bits_per_index=2, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.PER_ROW_FP32),
                ATOM_FP4_E2M1,
                OrthoWrap(basis, ATOM_INT4),
                OrthoWrap(basis, ATOM_INT6),
                OrthoWrap(basis, ATOM_INT8),
                ATOM_WIRE_BF16,
            ):
                exprs.append(WireCodecExpr(payload=leaf, link_gbs=eff_link_gbs, latency_us=eff_link_lat))
        elif dom == DataDomain.WEIGHT:
            exprs.append(make_default_minimal_weight_codec(k_v, depth_idx=d_idx))
            for b_lut in (2, 3, 4, 6):
                lut_c = OrthoWrap(basis, StreamLutCode(bits_per_index=b_lut, codebook_codomain="int8", dyadic_default=(b_lut <= 2)))
                exprs.append(lut_c)
                exprs.append(SparseOutlierSplit(2, 64, ATOM_INT8, lut_c))
            exprs.extend([
                OrthoWrap(basis, ATOM_INT4),
                SparseOutlierSplit(2, 64, ATOM_INT8, OrthoWrap(basis, ATOM_INT4)),
                ATOM_FP4_E2M1,
                OrthoWrap(basis, ATOM_INT6),
                OrthoWrap(basis, ATOM_INT8),
                ATOM_FP8_E4M3,
            ])
        else:
            exprs.append(make_default_minimal_act_codec(k_v, depth_idx=d_idx))
            exprs.extend([
                OrthoWrap(basis, ATOM_INT4),
                ATOM_FP4_E2M1,
                OrthoWrap(basis, ATOM_INT6),
                OrthoWrap(basis, ATOM_INT8),
                ATOM_FP8_E4M3,
                ATOM_WIRE_BF16,
            ])

        out: list[tuple[CodecExpr, float, float, float, float, ExecCodomain]] = []
        eff_dram_bw = max(node.total_dram_bw_gbs * node.mem_bw_efficiency * 1e9, 1.0)
        for ex in exprs:
            bpe, snr, kl, t_us = evaluate_codec_expr(
                ex,
                tensor_moments=mom,
                m=m_v,
                n=n_v,
                k=k_v,
                node_arch=node,
                depth_L=depth_L,
                temperature=temperature,
            )
            if dom == DataDomain.WIRE_COMM:
                wire_bytes = float(meta["numel"]) * (bpe / 8.0)
                t_us = eff_link_lat + (wire_bytes / max(eff_link_gbs * 1e9, 1.0)) * 1e6
            elif dom != DataDomain.WEIGHT:
                act_bytes = float(meta["numel"]) * (bpe / 8.0)
                t_us = (act_bytes / eff_dram_bw) * 1e6
            ec = ExecCodomain.MPP_I8
            if isinstance(ex, CodecAtom):
                ec = ex.exec_codomain
            elif isinstance(ex, StreamLutCode):
                ec = ex.exec_codomain
            elif isinstance(ex, WireCodecExpr) and isinstance(ex.payload, CodecAtom):
                ec = ex.payload.exec_codomain
            out.append((ex, bpe, snr, kl * float(meta["sensitivity"]), t_us, ec))
        out.sort(key=lambda r: (r[1], r[4], r[3]))
        return out

    # Seed initial representations (measure-zero -> ATOM_ZERO; uncontracted -> 2@4 honest default).
    reps: dict[str, EdgeRepresentation] = {}
    edge_us: dict[str, float] = {}
    edge_bytes: dict[str, float] = {}

    for eid, meta in edge_meta.items():
        if meta["is_zero"]:
            reps[eid] = EdgeRepresentation(
                edge_id=eid,
                codec=ATOM_ZERO,
                exec_codomain=ExecCodomain.MPP_I8,
                effective_bpe=0.0,
                predicted_us=0.0,
                analytical_kl=0.0,
                snr_db=140.0,
                used_honest_default=False,
                is_measure_zero=True,
            )
            edge_us[eid] = 0.0
            edge_bytes[eid] = 0.0
            continue

        pool = _candidate_pool(meta, supplied_duals.get(eid))
        if meta["contract"] is None and max_total_kl is None:
            # Honest bottom-of-lattice default (2-bit SRAM-LUT weight w/ outlier+block split
            # @ 4-bit split-block activation -> INT@INT).
            d_idx = int(meta["layer_idx"]) & 63
            k_v = max(64, int(meta["k"]))
            if meta["domain"] == DataDomain.WEIGHT:
                def_ex = make_default_minimal_weight_codec(k_v, depth_idx=d_idx)
            elif meta["domain"] == DataDomain.WIRE_COMM:
                def_ex = WireCodecExpr(
                    payload=make_default_minimal_act_codec(k_v, depth_idx=d_idx),
                    link_gbs=link_gbs,
                    latency_us=link_latency_us,
                )
            else:
                def_ex = make_default_minimal_act_codec(k_v, depth_idx=d_idx)
            bpe, snr, kl, t_us = evaluate_codec_expr(
                def_ex,
                tensor_moments=meta["moments"],
                m=max(1, int(meta["m"])),
                n=max(1, int(meta["n"])),
                k=k_v,
                node_arch=node,
                depth_L=depth_L,
                temperature=temperature,
            )
            if meta["domain"] == DataDomain.WIRE_COMM:
                t_us = link_latency_us + (float(meta["numel"]) * (bpe / 8.0) / max(link_gbs * 1e9, 1.0)) * 1e6
            elif meta["domain"] != DataDomain.WEIGHT:
                t_us = (float(meta["numel"]) * (bpe / 8.0) / max(node.total_dram_bw_gbs * node.mem_bw_efficiency * 1e9, 1.0)) * 1e6
            reps[eid] = EdgeRepresentation(
                edge_id=eid,
                codec=def_ex,
                exec_codomain=ExecCodomain.MPP_I8,
                effective_bpe=bpe,
                predicted_us=t_us,
                analytical_kl=kl * float(meta["sensitivity"]),
                snr_db=snr,
                used_honest_default=True,
                is_measure_zero=False,
            )
        else:
            # Initial feasible point meeting local contract (refined by dual-price fixed point below).
            c = meta["contract"]
            chosen = pool[-1]
            for cand in pool:
                if c is None or (cand[3] <= c.max_kl and cand[2] >= c.min_snr_db):
                    chosen = cand
                    break
            ex, bpe, snr, kl, t_us, ec = chosen
            reps[eid] = EdgeRepresentation(
                edge_id=eid,
                codec=ex,
                exec_codomain=ec,
                effective_bpe=bpe,
                predicted_us=t_us,
                analytical_kl=kl,
                snr_db=snr,
                used_honest_default=False,
                is_measure_zero=False,
            )
        edge_us[eid] = reps[eid].predicted_us
        edge_bytes[eid] = float(meta["numel"]) * (reps[eid].effective_bpe / 8.0)

    # Fixed-point schedule-codec loop (latency-concealing concurrency via timing duals).
    makespan_us = 0.0
    iters_run = 0
    for it in range(max(1, int(max_fixed_point_iters))):
        iters_run = it + 1
        makespan_us, duals = extract_edge_timing_duals(
            alg_ir,
            edge_us,
            edge_bytes,
            dram_bw_gbs=node.total_dram_bw_gbs * node.mem_bw_efficiency,
            link_gbs=link_gbs,
            link_latency_us=link_latency_us,
        )
        # Preserve explicit pre-supplied timing duals on iter 0 (or when AlgIR has no nodes).
        if not duals and supplied_duals:
            duals = dict(supplied_duals)
            makespan_us = max(edge_us.values(), default=0.0)
        elif it == 0 and timing_duals:
            merged_duals = dict(duals)
            merged_duals.update(timing_duals)
            duals = merged_duals

        changed = False
        # Step A: Slack edges get FREE extra rate up to their slack cap (D_e -> 0 at ΔT = 0!).
        slack_kl_used = 0.0
        crit_eids: list[str] = []
        for eid, meta in edge_meta.items():
            rep = reps[eid]
            if rep.is_measure_zero or rep.used_honest_default:
                continue
            d = duals.get(eid)
            c = meta["contract"]
            pool = _candidate_pool(meta, d)
            if d is not None and not d.is_critical and d.slack_us > 1e-6:
                max_t = rep.predicted_us + d.slack_us
                feasible_slack = [cand for cand in pool if cand[4] <= max_t + 1e-6]
                best = min(feasible_slack, key=lambda r: (r[3], -r[2], r[4])) if feasible_slack else pool[0]
                ex, bpe, snr, kl, t_us, ec = best
                if ex != rep.codec or abs(d.slack_us - rep.slack_us) > 1e-6:
                    changed = changed or (ex != rep.codec)
                reps[eid] = EdgeRepresentation(
                    edge_id=eid,
                    codec=ex,
                    exec_codomain=ec,
                    effective_bpe=bpe,
                    predicted_us=t_us,
                    analytical_kl=kl,
                    snr_db=snr,
                    shadow_price_us_per_byte=0.0,
                    slack_us=d.slack_us,
                    used_honest_default=False,
                    is_measure_zero=False,
                )
                edge_us[eid] = t_us
                edge_bytes[eid] = float(meta["numel"]) * (bpe / 8.0)
                slack_kl_used += kl
            else:
                crit_eids.append(eid)

        # Step B: Critical-path edges minimize latency under remaining global + per-edge KL budget.
        rem_kl = (float(max_total_kl) - slack_kl_used) if max_total_kl is not None else None
        if crit_eids:
            # Start each critical edge at its fastest (lowest-time) locally-SNR-feasible point,
            # then greedily upgrade highest (-ΔKL / Δt_us) slope until total KL <= rem_kl.
            crit_pools: dict[str, list[tuple[CodecExpr, float, float, float, float, ExecCodomain]]] = {}
            crit_idx: dict[str, int] = {}
            for eid in crit_eids:
                meta = edge_meta[eid]
                d = duals.get(eid)
                c = meta["contract"]
                pool = _candidate_pool(meta, d)
                # Filter by local per-edge contract when specified; sort by time_us ascending.
                filt = [r for r in pool if (c is None or (r[3] <= c.max_kl and r[2] >= c.min_snr_db))]
                if not filt:
                    filt = [min(pool, key=lambda r: (r[3], r[4]))]
                filt.sort(key=lambda r: (r[4], r[3]))
                crit_pools[eid] = filt
                crit_idx[eid] = 0

            if rem_kl is not None:
                cur_kl = sum(crit_pools[eid][crit_idx[eid]][3] for eid in crit_eids)
                while cur_kl > rem_kl + 1e-12:
                    best_eid: str | None = None
                    best_next: int = -1
                    best_ratio = -1.0
                    for eid in crit_eids:
                        p_list = crit_pools[eid]
                        ci = crit_idx[eid]
                        cur_c = p_list[ci]
                        for ni in range(ci + 1, len(p_list)):
                            nxt_c = p_list[ni]
                            dkl = cur_c[3] - nxt_c[3]
                            if dkl <= 1e-12:
                                continue
                            dt = max(nxt_c[4] - cur_c[4], 1e-4)
                            ratio = dkl / dt
                            if ratio > best_ratio:
                                best_ratio = ratio
                                best_eid = eid
                                best_next = ni
                    if best_eid is None:
                        break
                    cur_kl -= crit_pools[best_eid][crit_idx[best_eid]][3] - crit_pools[best_eid][best_next][3]
                    crit_idx[best_eid] = best_next

            for eid in crit_eids:
                meta = edge_meta[eid]
                d = duals.get(eid)
                ex, bpe, snr, kl, t_us, ec = crit_pools[eid][crit_idx[eid]]
                if ex != reps[eid].codec:
                    changed = True
                reps[eid] = EdgeRepresentation(
                    edge_id=eid,
                    codec=ex,
                    exec_codomain=ec,
                    effective_bpe=bpe,
                    predicted_us=t_us,
                    analytical_kl=kl,
                    snr_db=snr,
                    shadow_price_us_per_byte=d.shadow_price_us_per_byte if d is not None else 0.0,
                    slack_us=0.0,
                    used_honest_default=False,
                    is_measure_zero=False,
                )
                edge_us[eid] = t_us
                edge_bytes[eid] = float(meta["numel"]) * (bpe / 8.0)

        if not changed and it >= 1:
            break

    final_makespan, final_duals = extract_edge_timing_duals(
        alg_ir,
        edge_us,
        edge_bytes,
        dram_bw_gbs=node.total_dram_bw_gbs * node.mem_bw_efficiency,
        link_gbs=link_gbs,
        link_latency_us=link_latency_us,
    )
    if not final_duals and supplied_duals:
        final_makespan = max(edge_us.values(), default=0.0)
        final_duals = dict(supplied_duals)
    for eid, rep in list(reps.items()):
        fd = final_duals.get(eid)
        if fd is not None:
            reps[eid] = EdgeRepresentation(
                edge_id=rep.edge_id,
                codec=rep.codec,
                exec_codomain=rep.exec_codomain,
                effective_bpe=rep.effective_bpe,
                predicted_us=rep.predicted_us,
                analytical_kl=rep.analytical_kl,
                snr_db=rep.snr_db,
                shadow_price_us_per_byte=fd.shadow_price_us_per_byte,
                slack_us=fd.slack_us,
                used_honest_default=rep.used_honest_default,
                is_measure_zero=rep.is_measure_zero,
            )
    eff_dma_caps = dma_caps if dma_caps is not None else DmaDriverCaps.default_mesh0()
    tile_plans, crossing_plans = solve_crossing_transports_for_dag(
        alg_ir,
        cluster=cluster,
        node_arch=node,
        dma_caps=eff_dma_caps,
        src_rank=src_rank,
        link_gbs=link_gbs,
        link_latency_us=link_latency_us,
        edge_bytes=edge_bytes,
        edge_durations_us=edge_us,
    )
    edge_tile_map: dict[str, TilePlan] = {}
    for nd in alg_ir.nodes:
        if isinstance(nd, AlgContractNode) and nd.node_id in tile_plans:
            tp_nd = tile_plans[nd.node_id]
            edge_tile_map[nd.rhs] = tp_nd
            edge_tile_map[nd.out] = tp_nd
    for eid, rep in reps.items():
        object.__setattr__(rep, "tile_plan", edge_tile_map.get(eid))
        object.__setattr__(rep, "crossing_plan", crossing_plans.get(eid))

    total_kl = sum(r.analytical_kl for r in reps.values())
    base_coded = _mint_coded_ir(
        alg_ir=alg_ir.with_timing_duals(final_duals) if final_duals else alg_ir,
        representations=reps,
        target_name=node.sku_id,
        total_kl=total_kl,
        predicted_makespan_us=final_makespan,
        fixed_point_iters=iters_run,
    )

    class _CertifiedCodedIR(CodedIR):
        __slots__ = ("tile_plans", "crossing_plans", "dma_caps")

        def __init__(self) -> None:
            super().__init__(
                _seal=base_coded._seal,
                alg_ir=base_coded.alg_ir,
                representations=base_coded.representations,
                target_name=base_coded.target_name,
                total_kl=base_coded.total_kl,
                predicted_makespan_us=base_coded.predicted_makespan_us,
                fixed_point_iters=base_coded.fixed_point_iters,
            )
            self.tile_plans: dict[str, TilePlan] = dict(tile_plans)
            self.crossing_plans: dict[str, CrossingTransportPlan] = dict(crossing_plans)
            self.dma_caps: DmaDriverCaps = eff_dma_caps

    return _CertifiedCodedIR()


# ---------------------------------------------------------------------------
# 3. Unified Offline Weight Packing for SolvedTileGraph (#23)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedWeightEntry:
    """Offline-packed metadata for one parameter/weight edge in ``SolvedTileGraph``."""

    edge_name: str
    state_dict_key: str
    shape: tuple[int, ...]
    num_elems: int
    codec_label: str
    exec_codomain: str
    basis: str
    fwht64_absorbed: bool
    raw_bytes: int
    packed_bytes: int
    aligned_bytes: int
    byte_offset: int
    tail_scale_offset_bytes: int | None
    align_bytes: int = EDGE_BUFFER_ALIGN_BYTES
    storage_dtype: str = "bf16"
    scale_count: int = 0


@dataclass(frozen=True)
class PackedWeightBundle:
    """Deterministic offline-packed weight bundle for a ``SolvedTileGraph``."""

    node_sku: str
    packed_tensors: dict[str, Any]
    entries: dict[str, PackedWeightEntry]
    packed_bytes: int
    raw_bytes: int
    aligned_packed_bytes: int = 0
    fwht64_absorbed_edges: tuple[str, ...] = ()
    align_bytes: int = EDGE_BUFFER_ALIGN_BYTES

    @property
    def compression_ratio(self) -> float:
        if self.packed_bytes <= 0:
            return 1.0
        return float(self.raw_bytes) / float(self.packed_bytes)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of packed weights and byte offsets."""
        return {
            "node_sku": self.node_sku,
            "num_weights": len(self.entries),
            "raw_bytes": int(self.raw_bytes),
            "packed_bytes": int(self.packed_bytes),
            "aligned_packed_bytes": int(self.aligned_packed_bytes),
            "compression_ratio": round(self.compression_ratio, 4),
            "align_bytes": int(self.align_bytes),
            "fwht64_absorbed_edges": list(self.fwht64_absorbed_edges),
            "entries": {
                k: {
                    "state_dict_key": e.state_dict_key,
                    "shape": list(e.shape),
                    "num_elems": int(e.num_elems),
                    "codec_label": e.codec_label,
                    "exec_codomain": e.exec_codomain,
                    "basis": e.basis,
                    "fwht64_absorbed": e.fwht64_absorbed,
                    "raw_bytes": int(e.raw_bytes),
                    "packed_bytes": int(e.packed_bytes),
                    "aligned_bytes": int(e.aligned_bytes),
                    "byte_offset": int(e.byte_offset),
                    "tail_scale_offset_bytes": e.tail_scale_offset_bytes,
                    "align_bytes": int(e.align_bytes),
                    "storage_dtype": e.storage_dtype,
                    "scale_count": int(e.scale_count),
                }
                for k, e in self.entries.items()
            },
        }


def _resolve_weight_state_dict_key(
    edge_name: str,
    state_dict: Mapping[str, Any],
    weight_key_map: Mapping[str, str] | None = None,
) -> str:
    if edge_name in state_dict:
        return edge_name
    if weight_key_map is not None:
        mapped = weight_key_map.get(edge_name)
        if mapped is not None and mapped in state_dict:
            return mapped

    norm_to_keys: dict[str, list[str]] = {}
    for sd_key in state_dict:
        norm = str(sd_key).replace(".", "_")
        norm_to_keys.setdefault(norm, []).append(str(sd_key))

    candidates = [edge_name, edge_name.replace(".", "_")]
    for prefix in ("p_", "b_", "c_", "l__self___"):
        if edge_name.startswith(prefix):
            stripped = edge_name[len(prefix) :]
            candidates.append(stripped)
            candidates.append(stripped.replace(".", "_"))
    for cand in candidates:
        matches = norm_to_keys.get(cand)
        if matches is not None and len(matches) == 1:
            return matches[0]

    raise KeyError(
        f"Weight edge {edge_name!r} not found in state_dict "
        f"(available={sorted(str(k) for k in state_dict)})"
    )


def _find_edge_codec_expr(
    edge_name: str,
    sd_key: str,
    solved: SolvedTileGraph,
    codec_exprs: Mapping[str, CodecExpr] | None,
) -> CodecExpr | None:
    if codec_exprs is not None:
        if edge_name in codec_exprs:
            return codec_exprs[edge_name]
        if sd_key in codec_exprs:
            return codec_exprs[sd_key]
    for op in solved.ops:
        if edge_name not in op.in_edges:
            continue
        attr_map = dict(op.attrs)
        ce = attr_map.get("codec_expr")
        if isinstance(ce, CodecExpr):
            return ce
        orig = op.orig_ir_node
        if orig is not None:
            orig_attrs = getattr(orig, "attrs", None)
            if isinstance(orig_attrs, Mapping):
                oce = orig_attrs.get("codec_expr")
                if isinstance(oce, CodecExpr):
                    return oce
    return None


def _codec_expr_requests_fwht64(expr: CodecExpr | None) -> bool:
    if expr is None:
        return False
    unwrapped = expr.unwrap_transforms()
    if not unwrapped.ortho_wraps:
        return False
    return any(
        b.kind in (OrthoKind.PLAIN_FWHT, OrthoKind.RADEMACHER_FWHT)
        and int(b.block_size) == 64
        for b in unwrapped.ortho_bases
    )


def pack_weights_for_solved_graph(
    solved: SolvedTileGraph,
    state_dict: Mapping[str, Any],
    *,
    absorb_fwht64: bool = True,
    weight_key_map: Mapping[str, str] | None = None,
    codec_exprs: Mapping[str, CodecExpr] | None = None,
) -> PackedWeightBundle:
    """Deterministically offline-pack all weights of a ``SolvedTileGraph``.

    Inspects every parameter/weight edge in ``solved`` (its ``EdgeReprState``,
    optional ``CodecExpr``, basis, dtype, and ``abi_schema`` alignment), delegates
    orthogonal ``FWHT64`` basis absorption cleanly to ``ortho_weight_absorb``, and
    packs into the solved target representation (``BF16``, ``FP16``, ``FP32``,
    tail-scaled ``INT8_SYM``/``HAD64_I8`` and ``FP8_E4M3``/``HAD64_FP8`` via
    ``abi_schema.tail_scale_offset_bytes``, or ``ZERO``).
    """
    from .eager_guard import allow_compiler_frontend
    from .ortho_weight_absorb import (
        absorb_fwht64_into_linear_weight,
        fwht64_blocks,
    )

    ordered_weight_edges: list[str] = []
    seen_edges: set[str] = set()
    for ename in solved.weight_edges:
        if ename not in seen_edges and ename in solved.edges:
            ordered_weight_edges.append(ename)
            seen_edges.add(ename)
    for ename in sorted(solved.edges):
        if ename not in seen_edges and solved.edges[ename].is_weight:
            ordered_weight_edges.append(ename)
            seen_edges.add(ename)

    packed_tensors: dict[str, Any] = {}
    entries: dict[str, PackedWeightEntry] = {}
    fwht64_absorbed_edges: list[str] = []
    cursor = 0
    total_packed_bytes = 0
    total_raw_bytes = 0

    with allow_compiler_frontend("pack_weights_for_solved_graph"):
        for ename in ordered_weight_edges:
            edge = solved.edges[ename]
            state = edge.state
            sd_key = _resolve_weight_state_dict_key(ename, state_dict, weight_key_map)
            raw_obj = state_dict[sd_key]
            if not isinstance(raw_obj, torch.Tensor):
                raise TypeError(
                    f"Weight edge {ename!r} (state_dict[{sd_key!r}]) must be a "
                    f"torch.Tensor, got {type(raw_obj).__name__}"
                )

            w_raw = raw_obj.detach()
            shape = tuple(int(d) for d in w_raw.shape)
            num_elems = int(w_raw.numel())
            raw_bytes = int(num_elems * w_raw.element_size())

            cexpr = _find_edge_codec_expr(ename, sd_key, solved, codec_exprs)
            cod_key = state.exec_codomain.strip().lower()
            label_key = state.codec_label.strip().lower()
            in_hadamard_basis = (
                bool(state.is_fwht64)
                or label_key.startswith("had")
                or cod_key.startswith("had")
                or _codec_expr_requests_fwht64(cexpr)
            )
            basis_str = (
                "fwht64"
                if in_hadamard_basis
                else ("rope" if state.is_rope else "identity")
            )

            w_work = w_raw
            did_absorb_fwht = False
            if in_hadamard_basis and absorb_fwht64 and num_elems > 0:
                if w_work.ndim >= 2:
                    w_work = absorb_fwht64_into_linear_weight(w_work, side="in")
                else:
                    w_work = fwht64_blocks(w_work, dim=-1)
                did_absorb_fwht = True
                fwht64_absorbed_edges.append(ename)

            tail_scale_off: int | None = None
            scale_count = 0
            storage_dtype: str
            packed_t: torch.Tensor

            if cod_key in ("zero", "null", "null_support", "atom_zero"):
                packed_t = torch.empty((0,), dtype=torch.uint8, device=w_raw.device)
                p_bytes = 0
                storage_dtype = "zero"
            elif cod_key in (
                "i8",
                "int8",
                "mpp_i8",
                "had_int8",
                "had64_i8",
                "int8_sym",
            ) or label_key in ("i8", "int8", "had_int8", "had64_i8", "int8_sym"):
                rows = int(math.prod(shape[:-1])) if len(shape) >= 2 else (1 if num_elems > 0 else 0)
                cols = int(shape[-1]) if len(shape) >= 1 else num_elems
                wf = w_work.to(torch.float32).reshape(rows, cols) if num_elems > 0 else torch.empty((0, 0), dtype=torch.float32, device=w_raw.device)
                scales = (
                    (wf.abs().amax(dim=-1).clamp_min(1e-8) / 127.0).to(torch.float32).contiguous()
                    if rows > 0
                    else torch.empty((0,), dtype=torch.float32, device=w_raw.device)
                )
                q_i8 = (
                    torch.round(wf / scales.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
                    if num_elems > 0
                    else torch.empty((0,), dtype=torch.int8, device=w_raw.device)
                )
                scale_off = tail_scale_offset_bytes(num_elems, elem_bytes=1)
                p_bytes = scale_off + rows * 4
                buf = torch.zeros((p_bytes,), dtype=torch.uint8, device=w_raw.device)
                if num_elems > 0:
                    buf[:num_elems].copy_(q_i8.reshape(-1).view(torch.uint8))
                if rows > 0:
                    buf[scale_off : scale_off + rows * 4].copy_(scales.view(torch.uint8))
                packed_t = buf
                tail_scale_off = scale_off
                scale_count = rows
                storage_dtype = "int8_tail_f32"
            elif cod_key in (
                "fp8",
                "fp8_e4m3",
                "mxfp8",
                "had_fp8",
                "had64_fp8",
            ) or label_key in ("fp8", "fp8_e4m3", "mxfp8", "had_fp8", "had64_fp8"):
                rows = int(math.prod(shape[:-1])) if len(shape) >= 2 else (1 if num_elems > 0 else 0)
                cols = int(shape[-1]) if len(shape) >= 1 else num_elems
                wf = w_work.to(torch.float32).reshape(rows, cols) if num_elems > 0 else torch.empty((0, 0), dtype=torch.float32, device=w_raw.device)
                scales = (
                    (wf.abs().amax(dim=-1).clamp_min(1e-12) / 448.0).to(torch.float32).contiguous()
                    if rows > 0
                    else torch.empty((0,), dtype=torch.float32, device=w_raw.device)
                )
                q_fp8 = (
                    (wf / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                    if num_elems > 0
                    else torch.empty((0,), dtype=torch.float8_e4m3fn, device=w_raw.device)
                )
                scale_off = tail_scale_offset_bytes(num_elems, elem_bytes=1)
                p_bytes = scale_off + rows * 4
                buf = torch.zeros((p_bytes,), dtype=torch.uint8, device=w_raw.device)
                if num_elems > 0:
                    buf[:num_elems].copy_(q_fp8.reshape(-1).view(torch.uint8))
                if rows > 0:
                    buf[scale_off : scale_off + rows * 4].copy_(scales.view(torch.uint8))
                packed_t = buf
                tail_scale_off = scale_off
                scale_count = rows
                storage_dtype = "fp8_e4m3_tail_f32"
            elif cod_key in ("f32", "fp32", "float32"):
                packed_t = w_work.to(torch.float32).contiguous()
                p_bytes = int(packed_t.numel() * packed_t.element_size())
                storage_dtype = "fp32"
            elif cod_key in ("f16", "fp16", "float16", "mpp_f16"):
                packed_t = w_work.to(torch.float16).contiguous()  # mesh-dtype-allow: offline weight packer honoring solved FP16 EdgeReprState
                p_bytes = int(packed_t.numel() * packed_t.element_size())
                storage_dtype = "fp16"
            elif cod_key in ("i32", "u32", "i64"):
                packed_t = w_work.contiguous()
                p_bytes = int(packed_t.numel() * packed_t.element_size())
                storage_dtype = cod_key
            else:
                packed_t = w_work.to(torch.bfloat16).contiguous()
                p_bytes = int(packed_t.numel() * packed_t.element_size())
                storage_dtype = "bf16"

            byte_offset = align_up_bytes(cursor, EDGE_BUFFER_ALIGN_BYTES)
            aligned_bytes = align_up_bytes(p_bytes, EDGE_BUFFER_ALIGN_BYTES)
            cursor = byte_offset + aligned_bytes
            total_packed_bytes += p_bytes
            total_raw_bytes += raw_bytes

            packed_tensors[ename] = packed_t
            entries[ename] = PackedWeightEntry(
                edge_name=ename,
                state_dict_key=sd_key,
                shape=shape,
                num_elems=num_elems,
                codec_label=state.codec_label,
                exec_codomain=state.exec_codomain,
                basis=basis_str,
                fwht64_absorbed=did_absorb_fwht,
                raw_bytes=raw_bytes,
                packed_bytes=p_bytes,
                aligned_bytes=aligned_bytes,
                byte_offset=byte_offset,
                tail_scale_offset_bytes=tail_scale_off,
                align_bytes=EDGE_BUFFER_ALIGN_BYTES,
                storage_dtype=storage_dtype,
                scale_count=scale_count,
            )

    return PackedWeightBundle(
        node_sku=str(solved.node_sku),
        packed_tensors=packed_tensors,
        entries=entries,
        packed_bytes=total_packed_bytes,
        raw_bytes=total_raw_bytes,
        aligned_packed_bytes=cursor,
        fwht64_absorbed_edges=tuple(fwht64_absorbed_edges),
        align_bytes=EDGE_BUFFER_ALIGN_BYTES,
    )


__all__ = [
    "LLOYD_MAX_G16",
    "LayerCodecAssignment",
    "LayerCodecCandidate",
    "LayerCodecSpec",
    "NetworkCodecPlan",
    "NoFeasiblePlanError",
    "PackedCodecTree",
    "PackedWeightBundle",
    "PackedWeightEntry",
    "dequant_codec_descriptor",
    "dequant_codec_tree",
    "extract_codec_pack_spec",
    "fwht64_antithetic_torch",
    "measure_tensor_moments",
    "optimize_network_codecs",
    "pack_codec_descriptor",
    "pack_codec_expr",
    "pack_residual_svd_mmse",
    "pack_wcodec_2d",
    "pack_weights_for_solved_graph",
    "quantize_block64_ldlq",
    "solve_diagonal_gauge",
    "solve_representations",
]
