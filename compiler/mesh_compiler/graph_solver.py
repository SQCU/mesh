# SPDX-License-Identifier: Apache-2.0
"""Critical-Path Timing Dual Extractor, Adjoint & E-Graph Comm Scheduler,
Certified Crossing-Transport Solver, and Joint Cluster/Tile Fixed-Point Driver.

Pure scheduling over ``AlgIR``, ``MeshIRGraph``, ``CollectivePlan``, and ``ClusterGraph``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil, isfinite
from typing import TYPE_CHECKING, Any

from .bisim_rewrites import EGraph, ENode, ExtractedExpr, FabricCodecCostModel
from .codec_algebra import CodecExpr, DataDomain, EquivalenceWitness, NoFeasiblePlanError
from .hardware_model import (
    ClusterGraph, CrossingLinkSummary, CrossingSpec, CrossingTransportPlan,
    DmaDriverCaps, NodeArch, TilePlan, TransportProfile,
    extract_link_summary_from_cluster, resolve_transport_profile,
    solve_graph_transport_plan, solve_tile_plan,
)
from .magnitude_ir import AlgContractNode, AlgCrossingNode, AlgIR, AlgOnlineMonoidNode, CodedIR, EdgeTimingDual
from .placement_ir import (
    AdjointCollectiveDecomposition, CollectiveKind, CollectivePlan,
    DeviceMesh, ReshardMorphism, adjoint_collective_plan,
)
from .tile_monoid_ir import TileTransferGraph, adjoint_tile_transfer_graph

if TYPE_CHECKING:
    from .graph_lowering_dp import SolvedTileGraph

_EGRAPH_COLLECTIVE_OPS: frozenset[str] = frozenset({
    "allreduce_sum", "allreduce", "allgather", "reducescatter_sum", "reducescatter",
    "broadcast", "alltoall", "alltoall_t", "ep_dispatch", "online_softmax_cp",
    "c0_sum_dq_rs_dkv", "affine_scan_fwd", "affine_scan_rev",
})


@dataclass(frozen=True)
class ScheduledClusterNode:
    """Node descriptor in a scheduled cluster DAG."""

    node_id: str
    arch: NodeArch | None = None
    role: str = "compute"


ClusterNode = ScheduledClusterNode


@dataclass(frozen=True)
class ClusterEdge:
    """Directed edge in a scheduled cluster DAG with latency and byte volume."""

    edge_id: str
    src: str
    dst: str
    nbytes: float
    est_us: float = 0.0
    is_comm: bool = False


@dataclass(frozen=True)
class AdjointSchedulePlan:
    """Paired forward & automatically derived adjoint backward collective/tile plans."""

    forward_collective_plans: tuple[CollectivePlan, ...]
    backward_collective_plans: tuple[CollectivePlan, ...]
    forward_tile_graphs: tuple[TileTransferGraph, ...]
    backward_tile_graphs: tuple[TileTransferGraph, ...]
    decompositions: tuple[AdjointCollectiveDecomposition, ...]
    estimated_fwd_comm_us: float
    estimated_bwd_comm_us: float
    is_involutive: bool
    metadata: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class EGraphOptimizedCommPlan:
    """Cost-optimal collective, wire-codec, and Hadamard plan extracted via ``EGraph``."""

    extracted_expr: ExtractedExpr
    pretty_plan: str
    extracted_cost_us: float
    baseline_cost_us: float
    selected_codec: str
    selected_codec_expr: CodecExpr | None
    selected_bpe: float
    selected_kl: float
    lyapunov_stable: bool
    witnesses: tuple[EquivalenceWitness, ...]
    egraph_iters: int
    feasible: bool


@dataclass(frozen=True)
class JointSolvedPlan:
    """Coupled dual-price fixed-point solution spanning ``AlgIR -> CodedIR -> SolvedTileGraph``."""

    coded_ir: CodedIR
    solved_tile_graph: SolvedTileGraph
    timing_duals: dict[str, EdgeTimingDual]
    converged_iters: int
    predicted_makespan_us: float
    solved_tile_us: float
    converged: bool = True
    makespan_history_us: tuple[float, ...] = ()


# ---------------------------------------------------------------------------
# 1. Reverse-Mode Adjoint Schedule & E-Graph Comm Plan Optimization
# ---------------------------------------------------------------------------

def _extract_plans_and_tiles(fwd_plans: Any, tile_transfer_graphs: Sequence[TileTransferGraph]) -> tuple[list[CollectivePlan], list[TileTransferGraph]]:
    c_plans, t_graphs = [], list(tile_transfer_graphs)
    def _collect(item: Any) -> None:
        if item is None: return
        if isinstance(item, CollectivePlan): c_plans.append(item)
        elif isinstance(item, TileTransferGraph): t_graphs.append(item)
        elif isinstance(item, ReshardMorphism): c_plans.append(CollectivePlan("collective_plan", (item,)))
        elif isinstance(item, Mapping):
            c_plans.append(CollectivePlan("edge_morphisms", tuple(m for ms in item.values() for m in (ms if isinstance(ms, (tuple, list)) else (ms,)) if isinstance(m, ReshardMorphism) and m.kind != CollectiveKind.LOCAL_SLICE)))
        elif isinstance(item, (tuple, list)):
            if item and all(isinstance(x, ReshardMorphism) for x in item): c_plans.append(CollectivePlan("collective_plan", tuple(m for m in item if m.kind != CollectiveKind.LOCAL_SLICE)))
            else:
                for sub in item: _collect(sub)
        elif hasattr(item, "edge_morphisms"):
            c_plans.append(CollectivePlan(getattr(getattr(item, "lowered_graph", None), "name", "solved_graph"), tuple(m for ms in item.edge_morphisms.values() for m in ms if m.kind != CollectiveKind.LOCAL_SLICE)))
        else: raise TypeError(f"derive_adjoint_schedule received unsupported plan type: {type(item).__name__}")
    _collect(fwd_plans)
    return c_plans, t_graphs


def _estimate_plan_comm_us(plans: Sequence[CollectivePlan], mesh: DeviceMesh | None, logical_bytes: float) -> float:
    if mesh is None:
        return 0.0
    return sum(
        us for p in plans for m in p.ops
        if m.kind != CollectiveKind.LOCAL_SLICE and m.axes and isfinite(us := m.estimate_comm_us(mesh, logical_bytes))
    )


def derive_adjoint_schedule(fwd_plans: Any, *, tile_transfer_graphs: Sequence[TileTransferGraph] = (), mesh: DeviceMesh | None = None, logical_bytes: float | None = None) -> AdjointSchedulePlan:
    """Derive exact reverse-mode backward collective & tile-transfer schedules."""
    c_plans, t_graphs = _extract_plans_and_tiles(fwd_plans, tile_transfer_graphs)
    bwd_c, decomps, involutive = [], [], True
    for cp in c_plans:
        bwd_cp = adjoint_collective_plan(cp); bwd_c.append(bwd_cp)
        cp_d = next((tuple(v) for k, v in bwd_cp.metadata if k == "decompositions"), ())
        if cp_d: decomps.extend(cp_d); involutive = False
        elif adjoint_collective_plan(bwd_cp).ops != cp.ops: involutive = False
    bwd_t = []
    for tg in t_graphs:
        btg = adjoint_tile_transfer_graph(tg); bwd_t.append(btg)
        if any(e.monoid_kind.lower() in ("c1_online_softmax", "online_softmax") for e in tg.edges) or adjoint_tile_transfer_graph(btg) != tg: involutive = False
    eff_b = float(1024 * 1024 if logical_bytes is None else logical_bytes)
    return AdjointSchedulePlan(tuple(c_plans), tuple(bwd_c), tuple(t_graphs), tuple(bwd_t), tuple(decomps), round(_estimate_plan_comm_us(c_plans, mesh, eff_b), 4), round(_estimate_plan_comm_us(bwd_c, mesh, eff_b), 4), involutive, (("num_collective_plans", len(c_plans)), ("num_tile_graphs", len(t_graphs)), ("num_decompositions", len(decomps))))


_RESHARD_KIND_MAP: dict[CollectiveKind, str] = {
    CollectiveKind.ALL_REDUCE: "allreduce_sum", CollectiveKind.ALL_GATHER: "allgather",
    CollectiveKind.REDUCE_SCATTER: "reducescatter_sum", CollectiveKind.BROADCAST: "broadcast",
    CollectiveKind.ALL_TO_ALL: "alltoall", CollectiveKind.ALL_TO_ALL_DISPATCH: "ep_dispatch",
    CollectiveKind.ALL_TO_ALL_COMBINE: "alltoall_t", CollectiveKind.HIER_SOFTMAX_REDUCE: "online_softmax_cp",
    CollectiveKind.BASIS_TRANSFORM: "fwht64",
}


def _normalize_comm_ops(comm_ops: Any) -> list[tuple[str, dict[str, Any]]]:
    raw = comm_ops.ops if isinstance(comm_ops, CollectivePlan) else ((comm_ops,) if isinstance(comm_ops, (ReshardMorphism, str)) else tuple(comm_ops))
    steps: list[tuple[str, dict[str, Any]]] = []
    for item in raw:
        if isinstance(item, ReshardMorphism):
            if item.kind == CollectiveKind.LOCAL_SLICE: continue
            op = ("affine_scan_rev" if item.scan_direction == "reverse" else "affine_scan_fwd") if item.kind == CollectiveKind.AFFINE_SCAN else _RESHARD_KIND_MAP.get(item.kind, item.kind.value)
            pay = {**({"axis": item.axes[0]} if item.axes and op in _EGRAPH_COLLECTIVE_OPS else {}), **({"codec": item.wire_codec} if item.wire_codec and op in _EGRAPH_COLLECTIVE_OPS else {})}
            steps.append((op, pay))
        elif isinstance(item, str): steps.append((item, {}))
        elif isinstance(item, Mapping): steps.append((str(item["op"]), {str(k): v for k, v in item.items() if k != "op"}))
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str): steps.append((item[0], dict(item[1]) if isinstance(item[1], Mapping) else {}))
        else: raise TypeError(f"Unsupported comm_ops entry: {item!r}")
    return steps


def _extract_selected_codec_name(tree: ExtractedExpr, codec_exprs: Mapping[str, CodecExpr]) -> str | None:
    pd = dict(tree.payload)
    for k in ("codec", "wire_codec"):
        if isinstance(pd.get(k), str) and pd[k] in codec_exprs:
            return pd[k]
    return next((r for c in tree.children if (r := _extract_selected_codec_name(c, codec_exprs)) is not None), None)


def optimize_comm_plan_with_egraph(
    comm_ops: Any, fabric_or_mesh: Any, codec_exprs: Mapping[str, CodecExpr], *,
    logical_bytes: float, max_kl_budget: float | None = None, require_lyapunov_stable: bool = True,
    max_iters: int = 8, rule_groups: set[str] | frozenset[str] | Sequence[str] | None = None,
    depth_L: int = 3, temperature: float = 0.7, kl_penalty_weight: float = 100.0,
) -> EGraphOptimizedCommPlan:
    """Rewrite and extract a cost-optimal collective/wire/Hadamard plan via ``EGraph``."""
    cmap = dict(codec_exprs)
    steps = _normalize_comm_ops(comm_ops)
    cm = FabricCodecCostModel(fabric=fabric_or_mesh, logical_bytes=float(logical_bytes), codec_exprs=cmap, max_kl_budget=max_kl_budget, require_lyapunov_stable=require_lyapunov_stable, depth_L=depth_L, temperature=temperature, kl_penalty_weight=kl_penalty_weight)
    base_codec = "bf16" if "bf16" in cmap else next(iter(cmap), None)
    if not steps:
        leaf = ExtractedExpr("input_x", eclass_id=0)
        dc = base_codec or "bf16"
        de = cmap.get(dc)
        bpe, kl, ok = cm.evaluate_codec(de) if de is not None else (16.0, 0.0, True)
        return EGraphOptimizedCommPlan(leaf, leaf.pretty(), 0.0, 0.0, dc, de, bpe, kl, ok, (), 0, True)

    beg, eg = EGraph(), EGraph()
    bcur, cur = beg.add(ENode("input_x")), eg.add(ENode("input_x"))
    for idx, (op, pd) in enumerate(steps):
        bp = {**pd, **({"codec": base_codec} if (op in _EGRAPH_COLLECTIVE_OPS and base_codec and pd.get("codec") not in cmap) else {})}
        bpay, pay = tuple(sorted(bp.items())), tuple(sorted(pd.items()))
        if op in ("linear", "matmul"):
            bcur = beg.add(ENode(op, (beg.add(ENode(f"weight_{idx}")), bcur), bpay))
            cur = eg.add(ENode(op, (eg.add(ENode(f"weight_{idx}")), cur), pay))
        else:
            bcur = beg.add(ENode(op, (bcur,), bpay))
            if op in _EGRAPH_COLLECTIVE_OPS and cmap:
                base_p = {k: v for k, v in pd.items() if k not in ("codec", "wire_codec")}
                cids = [eg.add(ENode(op, (cur,), tuple(sorted({**base_p, "codec": cn}.items())))) for cn in cmap]
                for cn, cid in list(zip(cmap, cids))[1:]:
                    eg.union(cids[0], cid, rule=f"egraph:wire_codec_alt:{cn}")
                cur = eg.find(cids[0])
            else:
                cur = eg.add(ENode(op, (cur,), pay))
    base_us, _, _ = beg.extract_with_model(bcur, cm)
    iters = eg.saturate_weak_bisim(max_iters=max_iters, rule_groups=rule_groups)
    best_us, tree, ws = eg.extract_with_model(cur, cm)
    if not isfinite(best_us): raise NoFeasiblePlanError(f"No feasible E-graph comm plan under max_kl_budget={max_kl_budget}")
    sel = _extract_selected_codec_name(tree, cmap) or base_codec or "stream_lut_i8_b2_v1"
    se = cmap.get(sel)
    bpe, kl, ok = cm.evaluate_codec(se) if se is not None else (16.0, 0.0, True)
    return EGraphOptimizedCommPlan(tree, tree.pretty(), round(best_us, 4), round(base_us, 4) if isfinite(base_us) else base_us, sel, se, bpe, kl, ok, ws, iters, True)


# ---------------------------------------------------------------------------
# 2. Link Capability Resolution & Critical-Path Timing Dual Extraction
# ---------------------------------------------------------------------------

def _probe_live_mesh0_bw_and_lat() -> tuple[float | None, float | None]:
    from .bisim_rewrites import _probe_live_mesh0_fabric_stats
    bw, lat, _ = _probe_live_mesh0_fabric_stats()
    return bw, lat


def _resolve_link_capability(
    *, link_gbs: float | None = None, link_latency_us: float | None = None,
    cluster: ClusterGraph | None = None, fabric: Any = None, transport_profile: TransportProfile | None = None,
    node_arch: NodeArch | None = None, dma_caps: DmaDriverCaps | None = None,
    require_bw: bool = True, caller: str = "graph_solver",
) -> tuple[float, float]:
    caps = dma_caps or (DmaDriverCaps.from_transport_profile(transport_profile) if transport_profile is not None else (getattr(fabric, "dma_caps", None) if fabric is not None else None) or DmaDriverCaps.from_live_mesh0())
    bw = float(link_gbs) if (link_gbs is not None and float(link_gbs) > 0.0) else None
    lat = float(link_latency_us) if link_latency_us is not None else None
    if transport_profile is not None:
        bw = bw if bw is not None else (float(transport_profile.rate_gbs) if float(transport_profile.rate_gbs) > 0.0 else None)
        lat = lat if lat is not None else float(transport_profile.eff_hop_alpha_us)
    if cluster is not None and cluster.world_size > 1:
        bw = bw if bw is not None else (float(cluster.topology.bottleneck_rate_gbs(cluster.node_ids)) if cluster.topology.links else None)
        lat = lat if lat is not None else max(float(cluster.subgroup_diameter_us(cluster.node_ids)), float(caps.hop_alpha_us))
    if fabric is not None and (bw is None or lat is None) and (links := getattr(fabric, "links", None)):
        active = [lk for lk in links if not getattr(lk, "is_intra_node", False)] or list(links)
        bws = [float(lk.effective_bw_gbs()) if callable(getattr(lk, "effective_bw_gbs", None)) else float(getattr(lk, "rate_gbs", getattr(lk, "bandwidth_gbs", 0.0))) for lk in active]
        lats = [float(getattr(lk, "latency_us", 0.0)) for lk in active if float(getattr(lk, "latency_us", 0.0)) > 0.0]
        bw = bw if bw is not None else (min((b for b in bws if b > 0.0), default=None))
        lat = lat if lat is not None else (max(max(lats), float(caps.hop_alpha_us)) if lats else None)
    if bw is None and node_arch is not None and node_arch.inter_die_links and isfinite(node_arch.inter_die_bw_gbs) and node_arch.inter_die_bw_gbs > 0.0:
        bw = float(node_arch.inter_die_bw_gbs); lat = lat if lat is not None else max(float(lk.latency_us) for lk in node_arch.inter_die_links)
    if bw is None or lat is None:
        lbw, llat = _probe_live_mesh0_bw_and_lat()
        bw = bw if bw is not None else lbw
        lat = lat if lat is not None else (max(llat, float(caps.hop_alpha_us)) if llat is not None else None)
    lat = float(caps.hop_alpha_us) if lat is None else lat
    if bw is None:
        if require_bw: raise ValueError(f"{caller} requires cluster, fabric, transport_profile, link_gbs, or live /mesh0")
        bw = 0.0
    return bw, lat


def _asap_alap(n: int, preds: dict[int, set[int]], succs: dict[int, set[int]], dur: dict[int, float]) -> tuple[float, dict[int, float], dict[int, float]]:
    ef, lf, ls = {}, {}, {}
    for i in range(n):
        ef[i] = max((ef[p] for p in preds[i]), default=0.0) + dur[i]
    makespan = max(ef.values(), default=0.0)
    for i in range(n - 1, -1, -1):
        lf[i] = min((ls[s] for s in succs[i]), default=makespan)
        ls[i] = lf[i] - dur[i]
    return makespan, ef, lf


def extract_edge_timing_duals(
    alg_ir: Any, edge_durations_us: dict[str, float], edge_bytes: dict[str, float], *,
    dram_bw_gbs: float | None = None, link_gbs: float | None = None, link_latency_us: float | None = None,
    cluster: ClusterGraph | None = None, node_arch: NodeArch | None = None, fabric: Any = None,
    transport_profile: TransportProfile | None = None, dma_caps: DmaDriverCaps | None = None,
) -> tuple[float, dict[str, EdgeTimingDual]]:
    """Exact ASAP/ALAP critical-path makespan and per-edge shadow-price duals for ``AlgIR``."""
    nodes = list(alg_ir.nodes)
    if not nodes:
        return 0.0, {}
    eff_dram = float(dram_bw_gbs) if dram_bw_gbs is not None else (
        float(node_arch.total_dram_bw_gbs) * float(node_arch.mem_bw_efficiency) if node_arch is not None else (
            min(float(a.total_dram_bw_gbs) * float(a.mem_bw_efficiency) for _, a in cluster.nodes) if (cluster is not None and cluster.nodes) else (
                min((float(a.total_dram_bw_gbs) * float(a.mem_bw_efficiency) for a in getattr(fabric, "node_arches", {}).values()), default=0.0) if fabric is not None else 0.0
            )
        )
    )
    if eff_dram <= 0.0:
        raise ValueError("extract_edge_timing_duals requires dram_bw_gbs, node_arch, cluster, or fabric with node_arches")
    eff_link, eff_lat = _resolve_link_capability(link_gbs=link_gbs, link_latency_us=link_latency_us, cluster=cluster, fabric=fabric, transport_profile=transport_profile, node_arch=node_arch, dma_caps=dma_caps, require_bw=any(isinstance(nd, AlgCrossingNode) for nd in nodes), caller="extract_edge_timing_duals")
    prod_of: dict[str, int] = {}
    preds, succs = {i: set() for i in range(len(nodes))}, {i: set() for i in range(len(nodes))}
    node_edges, is_comm = {}, {}
    for i, nd in enumerate(nodes):
        if isinstance(nd, AlgContractNode): ins, out, node_edges[i], is_comm[i] = (nd.lhs, nd.rhs), nd.out, [nd.rhs, nd.lhs, nd.out], False
        elif isinstance(nd, AlgOnlineMonoidNode): ins, out, node_edges[i], is_comm[i] = nd.inputs, nd.out, [*nd.inputs, nd.out], False
        elif isinstance(nd, AlgCrossingNode): ins, out, node_edges[i], is_comm[i] = (nd.src,), nd.dst, [nd.node_id, nd.src, nd.dst], True
        else: ins, out, node_edges[i], is_comm[i] = (), "", [], False
        for nm in ins:
            if nm in prod_of: preds[i].add(prod_of[nm]); succs[prod_of[nm]].add(i)
        if out: prod_of[out] = i
    dur = {i: max(0.0, max((float(edge_durations_us.get(eid, 0.0)) for eid in (nd.node_id, *node_edges[i])), default=0.0)) for i, nd in enumerate(nodes)}
    makespan, ef, lf = _asap_alap(len(nodes), preds, succs, dur)
    duals: dict[str, EdgeTimingDual] = {}
    dram_sp, wire_sp = 1e6 / max(eff_dram * 1e9, 1.0), 1e6 / max(eff_link * 1e9, 1.0)
    for i, nd in enumerate(nodes):
        nslack, comm = max(0.0, lf[i] - ef[i]), is_comm[i]
        unit, base_sp = (("tb5_dma",) if comm else ("dram", "nax_i8")), (wire_sp if comm else dram_sp)
        for eid in (nd.node_id, *node_edges[i]):
            if not eid: continue
            ed, eb = float(edge_durations_us.get(eid, 0.0)), float(edge_bytes.get(eid, 0.0))
            tslack = nslack + max(0.0, dur[i] - ed)
            crit = tslack <= 1e-6 and dur[i] > 0.0
            sp = (max(ed / eb, base_sp) if eb > 0.0 else base_sp) if crit else 0.0
            prev = duals.get(eid)
            if prev is None or (crit and not prev.is_critical) or sp > prev.shadow_price_us_per_byte:
                duals[eid] = EdgeTimingDual(eid, sp, tslack, unit, eff_link if comm else 0.0, eff_lat if comm else 0.0, crit)
    return makespan, duals


def solve_graph_schedule(
    edges: Sequence[ClusterEdge], *, dram_bw_gbs: float = 500.0, link_gbs: float = 9.48, link_latency_us: float = 2.35
) -> tuple[float, dict[str, EdgeTimingDual]]:
    """Pure ASAP/ALAP critical-path schedule and shadow-price duals over ``ClusterEdge`` DAG."""
    if not edges:
        return 0.0, {}
    by_dst: dict[str, list[int]] = {}
    for i, e in enumerate(edges):
        by_dst.setdefault(e.dst, []).append(i)
    preds = {i: set(by_dst.get(e.src, ())) - {i} for i, e in enumerate(edges)}
    succs = {i: set() for i in range(len(edges))}
    for i, ps in preds.items():
        for p in ps: succs[p].add(i)
    makespan, ef, lf = _asap_alap(len(edges), preds, succs, {i: max(0.0, float(e.est_us)) for i, e in enumerate(edges)})
    dram_sp, wire_sp = 1e6 / max(dram_bw_gbs * 1e9, 1.0), 1e6 / max(link_gbs * 1e9, 1.0)
    duals = {}
    for i, e in enumerate(edges):
        slack = max(0.0, lf[i] - ef[i])
        crit, base_sp = (slack <= 1e-6 and e.est_us > 0.0), (wire_sp if e.is_comm else dram_sp)
        sp = (max(e.est_us / e.nbytes, base_sp) if e.nbytes > 0.0 else base_sp) if crit else 0.0
        duals[e.edge_id] = EdgeTimingDual(e.edge_id, sp, slack, ("tb5_dma",) if e.is_comm else ("dram", "nax_i8"), link_gbs if e.is_comm else 0.0, link_latency_us if e.is_comm else 0.0, crit)
    return makespan, duals


# ---------------------------------------------------------------------------
# 3. Certified DAG Crossing Transport & Joint Cluster/Tile Fixed-Point Solver
# ---------------------------------------------------------------------------

def solve_crossing_transports_for_dag(
    dag: Any, *, cluster: ClusterGraph | None = None, node_arch: NodeArch | None = None,
    dma_caps: DmaDriverCaps | None = None, src_rank: Any = 0, world_size: int | None = None,
    link_gbs: float | None = None, link_latency_us: float | None = None, fabric: Any = None,
    transport_profile: TransportProfile | None = None, edge_bytes: Mapping[str, float] | None = None,
    edge_durations_us: Mapping[str, float] | None = None, default_bpe: float = 2.0,
) -> tuple[dict[str, TilePlan], dict[str, CrossingTransportPlan]]:
    """Solve certified AOT tile plans and joint ring-slot Knapsack crossing transports for a DAG."""
    from .numerics_ir import (
        MG_OP_AIR_KERNEL, MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_EP_RDMA_COMBINE,
        MG_OP_EP_RDMA_DISPATCH, MG_OP_HIER_SOFTMAX_REDUCE, MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH,
        MG_OP_MOE_GROUPED_WCODEC, MG_OP_MOE_GROUPED_WCODEC_PUBLISH, MG_OP_WCODEC_LINEAR,
        MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_WEIGHT_RING_FETCH,
    )
    meta = getattr(dag, "metadata", None)
    eff_c = cluster or (meta.get("cluster_graph") if isinstance(meta, Mapping) else None)
    eff_f = fabric or (meta.get("resolved_fabric") if isinstance(meta, Mapping) else None)
    eff_tp = transport_profile or (meta.get("transport_profile") if isinstance(meta, Mapping) else None)
    eff_na = node_arch
    if eff_na is None and eff_c is not None: eff_na = eff_c.node_arch(src_rank) if src_rank in eff_c.node_map else (eff_c.nodes[0][1] if eff_c.nodes else None)
    if eff_na is None and eff_f is not None and getattr(eff_f, "node_arches", None): eff_na = eff_f.node_arches.get(src_rank) or next(iter(eff_f.node_arches.values()), None)
    if eff_na is None and isinstance(meta, Mapping) and isinstance(meta.get("node_arch"), NodeArch): eff_na = meta["node_arch"]
    if eff_na is None: raise ValueError("solve_crossing_transports_for_dag requires node_arch, cluster, or fabric with node_arches")
    caps = dma_caps or (DmaDriverCaps.from_transport_profile(eff_tp) if eff_tp is not None else (getattr(eff_f, "dma_caps", None) if eff_f is not None else None) or DmaDriverCaps.from_live_mesh0())
    eff_lat, eb, ed = (float(caps.hop_alpha_us) if link_latency_us is None else link_latency_us), (edge_bytes or {}), (edge_durations_us or {})
    tile_plans: dict[str, TilePlan] = {}
    prod_tile: dict[str, tuple[int, TilePlan]] = {}
    air_prods: set[str] = set()
    ckeys, cspecs = [], []

    def _ls(peers: Sequence[Any] | None = None, n_hint: int | None = None) -> CrossingLinkSummary:
        if eff_c is not None and eff_c.world_size > 1:
            return extract_link_summary_from_cluster(eff_c, src_rank, tuple(peers) if peers else eff_c.node_ids)
        ws = max(2, int(world_size) if world_size is not None else ((n_hint or 1) + 1))
        n_p, mh = max(1, n_hint if n_hint is not None else (ws - 1)), 1 if (n_hint or (ws - 1)) <= 1 else 2
        bw = max(1e-6, _resolve_link_capability(link_gbs=link_gbs, link_latency_us=eff_lat, cluster=eff_c, fabric=eff_f, transport_profile=eff_tp, node_arch=eff_na, dma_caps=caps, require_bw=True, caller="solve_crossing_transports_for_dag")[0])
        return CrossingLinkSummary(src_rank, tuple(r for r in range(ws) if r != src_rank)[:n_p], n_p, 1, mh, 0 if mh <= 1 else max(1, n_p - 1), 1, bw, bw, 0, bw)

    implicit = {MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE, MG_OP_HIER_SOFTMAX_REDUCE, MG_OP_WEIGHT_RING_FETCH}
    for idx, nd in enumerate(getattr(dag, "nodes", ())):
        if isinstance(nd, AlgContractNode):
            bw = max(0.0, (float(eb[nd.rhs]) * 8.0) / float(nd.n * nd.k)) if (nd.rhs in eb and nd.n > 0 and nd.k > 0) else default_bpe
            tp = solve_tile_plan(eff_na, nd.m, nd.n, nd.k, bpe=bw)
            tile_plans[nd.node_id], prod_tile[nd.out] = tp, (int(nd.m), tp)
        elif isinstance(nd, AlgCrossingNode):
            nb, prod = float(eb.get(nd.node_id, eb.get(nd.src, float(nd.num_elems) * 2.0))), prod_tile.get(nd.src)
            gx, cus = (max(1, (prod[0] + prod[1].tile_m - 1) // prod[1].tile_m), float(ed.get(nd.src, prod[1].est_us))) if prod else (1, float(ed.get(nd.src, 0.0)))
            peers = tuple(dict.fromkeys((*nd.comm_cut_left, *nd.comm_cut_right)))
            ls = extract_link_summary_from_cluster(eff_c, src_rank, peers) if (eff_c is not None and peers) else _ls(peers or None, max(1, len(peers) - 1) if len(peers) > 1 else None)
            ckeys.append(nd.node_id); cspecs.append(CrossingSpec(len(cspecs), max(1, ceil(nb / float(caps.page_bytes))), gx, cus, ls))
        elif hasattr(nd, "kind") and hasattr(nd, "u"):
            opk, u, ad, kv = f"op_{idx}", nd.u, getattr(nd, "attrs", {}) or {}, int(nd.kind)
            if kv in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH) and len(u) >= 3 and min(int(u[0]), int(u[1]), int(u[2])) > 0:
                bpe_u = float((int(u[6]) >> 22) & 0x7) if (kv in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH) and len(u) >= 7 and ((int(u[6]) >> 22) & 0x7) > 0) else (default_bpe * 8.0 if default_bpe <= 4.0 else default_bpe)
                tp = ad.get("tile_plan") if isinstance(ad.get("tile_plan"), TilePlan) else solve_tile_plan(eff_na, int(u[0]), int(u[1]), int(u[2]), bpe=bpe_u)
                tile_plans[opk] = tp; prod_tile.update({o: (int(u[0]), tp) for o in getattr(nd, "outputs", ()) if o is not None})
            elif kv in (MG_OP_MOE_GROUPED_WCODEC, MG_OP_MOE_GROUPED_WCODEC_PUBLISH) and len(u) >= 8 and min(int(u[0]), int(u[1]), int(u[7])) > 0:
                tp = ad.get("tile_plan") if isinstance(ad.get("tile_plan"), TilePlan) else solve_tile_plan(eff_na, int(u[0]), int(u[1]), int(u[7]), bpe=default_bpe * 8.0 if default_bpe <= 4.0 else default_bpe)
                tile_plans[opk] = tp; prod_tile.update({o: (int(u[0]), tp) for o in getattr(nd, "outputs", ()) if o is not None})
            elif kv == MG_OP_AIR_KERNEL and (c := ad.get("contract")) is not None and all(hasattr(c, a) for a in ("M", "N", "K")):
                cm, b_dom = max(1, int(getattr(c, "total_batch", 1)) * int(c.M)), getattr(c, "b_domain", None)
                bpe_c = float(b_dom.effective_bits_per_elem()) if (b_dom is not None and callable(getattr(b_dom, "effective_bits_per_elem", None))) else (float(c.compute_atom.bits) if getattr(c, "compute_atom", None) is not None and hasattr(c.compute_atom, "bits") else (32.0 if int(getattr(nd, "mg_dtype", 0)) == 2 else 16.0))
                tp = ad.get("tile_plan") if isinstance(ad.get("tile_plan"), TilePlan) else solve_tile_plan(eff_na, cm, max(1, int(c.N)), max(1, int(c.K)), bpe=max(1.0, bpe_c))
                tile_plans[opk] = tp
                for o in getattr(nd, "outputs", ()):
                    if o is not None:
                        prod_tile[o] = (cm, tp)
                        if cm >= 64: air_prods.add(o)
            if (cspec := getattr(nd, "crossing_spec", None)) is not None or kv in implicit:
                if cspec is not None: nb = max(1, int(cspec[0])) * max(1, int(cspec[1]))
                elif kv in (MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE): nb = (max(1, int(u[1])) if len(u) > 1 else 1) * (max(1, int(u[2])) if len(u) > 2 else 1) * 2
                elif kv == MG_OP_HIER_SOFTMAX_REDUCE: nb = (max(1, int(u[0])) if len(u) > 0 else 1) * (max(1, int(u[1])) if len(u) > 1 else 1) * 2
                else:
                    rt = ad.get("ring_transfer")
                    nb = int(rt.nbytes) if (rt is not None and getattr(rt, "nbytes", 0) > 0) else max(1, int(u[1]) if len(u) > 1 else 1) * int(caps.page_bytes)
                if (tpc := tile_plans.get(opk)) is not None: gx, cus = max(1, ((int(u[0]) if len(u) > 0 and int(u[0]) > 0 else 1) + tpc.tile_m - 1) // tpc.tile_m), tpc.est_us
                elif (pt := next((prod_tile[nm] for nm in getattr(nd, "inputs", ()) if nm in prod_tile), None)) is not None: gx, cus = max(1, (pt[0] + pt[1].tile_m - 1) // pt[1].tile_m), pt[1].est_us
                else: gx, cus = 1, 0.0
                pmask, pmask_peers = int(ad.get("crossing_peer_mask", 0)), None
                if pmask != 0 and eff_c is not None: pmask_peers = [eff_c.node_ids[r] for r in range(len(eff_c.node_ids)) if (pmask >> r) & 1]
                elif kv == MG_OP_WEIGHT_RING_FETCH and eff_c is not None:
                    rt = ad.get("ring_transfer")
                    donor = int(rt.donor_rank) if rt is not None else (int(u[0]) if len(u) > 0 else -1)
                    if 0 <= donor < len(eff_c.node_ids) and eff_c.node_ids[donor] != src_rank: pmask_peers = [src_rank, eff_c.node_ids[donor]]
                allow_str = kv == MG_OP_WCODEC_LINEAR_PUBLISH or (kv in (MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM) and bool(getattr(nd, "inputs", ())) and nd.inputs[0] in air_prods)
                ckeys.append(opk); cspecs.append(CrossingSpec(len(cspecs), max(1, ceil(float(nb) / float(caps.page_bytes))), gx, cus, _ls(pmask_peers), True, allow_str))
    return tile_plans, (dict(zip(ckeys, solve_graph_transport_plan(cspecs, caps))) if cspecs else {})


def _seed_initial_alg_timings(alg_ir: AlgIR[Any], node_arch: NodeArch, *, dram_bw_gbs: float, link_gbs: float, link_latency_us: float) -> tuple[dict[str, float], dict[str, float]]:
    dram_bps, link_bps = max(dram_bw_gbs * 1e9, 1.0), max(link_gbs * 1e9, 1.0)
    eb = {vid: (0.0 if mv.is_measure_zero else float(mv.numel) * ((4.0 if mv.domain == DataDomain.WEIGHT else 16.0) / 8.0)) for vid, mv in alg_ir.values.items()}
    eus = {vid: (nb / dram_bps) * 1e6 for vid, nb in eb.items()}
    for nd in alg_ir.nodes:
        if isinstance(nd, AlgContractNode):
            if (rv := alg_ir.values.get(nd.rhs)) is not None and rv.is_measure_zero: eb[nd.rhs] = eus[nd.rhs] = eus[nd.node_id] = 0.0
            else:
                wb = eb.get(nd.rhs, float(nd.n * nd.k) * 0.5)
                tp = solve_tile_plan(node_arch, nd.m, nd.n, nd.k, bpe=(wb * 8.0) / float(max(1, nd.n * nd.k)))
                eb[nd.rhs], eus[nd.rhs], eus[nd.node_id] = wb, float(tp.est_us), float(tp.est_us)
        elif isinstance(nd, AlgOnlineMonoidNode):
            ou = (eb.setdefault(nd.out, float(max(1, nd.reduce_extent)) * 2.0) / dram_bps) * 1e6
            eus[nd.node_id], eus[nd.out] = ou, max(eus.get(nd.out, 0.0), ou)
        elif isinstance(nd, AlgCrossingNode):
            if (sv := alg_ir.values.get(nd.src)) is not None and sv.is_measure_zero: eb[nd.node_id] = eus[nd.node_id] = 0.0
            else:
                cb = float(max(0, nd.num_elems)) * 2.0
                eb[nd.node_id], eus[nd.node_id] = cb, link_latency_us + (cb / link_bps) * 1e6
    return eus, eb


def _extract_solved_tile_timings(alg_ir: AlgIR[Any], coded_ir: CodedIR, solved_tg: SolvedTileGraph, *, dram_bw_gbs: float, link_gbs: float, link_latency_us: float) -> tuple[dict[str, float], dict[str, float]]:
    dram_bps, link_bps = max(dram_bw_gbs * 1e9, 1.0), max(link_gbs * 1e9, 1.0)
    eb: dict[str, float] = {eid: float(se.nbytes) for eid, se in solved_tg.edges.items()}
    for eid, rep in coded_ir.representations.items():
        if rep.is_measure_zero: eb[eid] = 0.0
        elif eid not in eb: eb[eid] = float(alg_ir.values[eid].numel if eid in alg_ir.values else 0) * (float(rep.effective_bpe) / 8.0)
    s_out, s_in, op_id_us, op_out_us = {}, {}, {}, {}
    for op in solved_tg.ops:
        if op.is_inserted_seam:
            for e in op.out_edges: s_out[e] = float(op.est_us)
            for e in op.in_edges: s_in[e] = max(s_in.get(e, 0.0), float(op.est_us))
        else:
            tot = float(op.est_us) + sum(s_out.get(e, 0.0) for e in op.in_edges)
            op_id_us[op.op_id] = tot
            for e in op.out_edges: op_out_us[e] = max(op_out_us.get(e, 0.0), tot)
    eus = {eid: (0.0 if (coded_ir.representations.get(eid) is not None and coded_ir.representations[eid].is_measure_zero) else (nb / dram_bps) * 1e6 + s_in.get(eid, 0.0)) for eid, nb in eb.items()}
    cplans = getattr(coded_ir, "crossing_plans", None) or {}
    for nd in alg_ir.nodes:
        if isinstance(nd, AlgContractNode):
            rw = coded_ir.representations.get(nd.rhs)
            if (rw is not None and rw.is_measure_zero) or (eb.get(nd.rhs, 0.0) == 0.0 and nd.rhs in alg_ir.values and alg_ir.values[nd.rhs].is_measure_zero):
                eb[nd.rhs] = eus[nd.rhs] = eus[nd.node_id] = 0.0
            else:
                ou = op_id_us.get(nd.node_id, op_out_us.get(nd.out, 0.0))
                eus[nd.node_id], eus[nd.rhs] = ou, max(eus.get(nd.rhs, 0.0), ou)
        elif isinstance(nd, AlgOnlineMonoidNode):
            ou = op_id_us.get(nd.node_id, op_out_us.get(nd.out, 0.0))
            eus[nd.node_id], eus[nd.out] = ou, max(eus.get(nd.out, 0.0), ou)
        elif isinstance(nd, AlgCrossingNode):
            rc = coded_ir.representations.get(nd.node_id)
            if rc is not None and rc.is_measure_zero: eb[nd.node_id] = eus[nd.node_id] = 0.0
            else:
                cb = float(max(0, nd.num_elems)) * ((float(rc.effective_bpe) if rc is not None else 16.0) / 8.0)
                eb[nd.node_id], cp = cb, cplans.get(nd.node_id)
                eus[nd.node_id] = max(link_latency_us + (cb / link_bps) * 1e6, float(cp.est_us) if (cp is not None and hasattr(cp, "est_us")) else 0.0, op_id_us.get(nd.node_id, 0.0))
    return eus, eb


def solve_joint_cluster_and_tile_graph(
    alg_ir: AlgIR[Any], node_arch: NodeArch, *, max_total_kl: float | None = 0.05, max_iters: int = 3,
    enforce_weight_basis: bool = True, temperature: float = 0.7, link_gbs: float | None = None,
    link_latency_us: float | None = None, cluster: ClusterGraph | None = None, fabric: Any = None,
    transport_profile: TransportProfile | None = None, dma_caps: DmaDriverCaps | None = None,
    src_rank: Any = 0, memory_budget_bytes: int | None = None, run_egraph: bool = True,
    input_names: Sequence[str] | None = None, output_names: Sequence[str] | None = None,
    convergence_tol_us: float = 1e-3,
) -> JointSolvedPlan:
    """Couple dual-price timing extraction, codec allocation, and ``SolvedTileGraph`` lowering."""
    from .codec_optimizer import solve_representations
    from .graph_lowering_dp import compile_coded_ir_to_solved_tile_graph

    dram_bw = max(node_arch.total_dram_bw_gbs * node_arch.mem_bw_efficiency, 1e-6)
    eff_link, eff_lat = _resolve_link_capability(link_gbs=link_gbs, link_latency_us=link_latency_us, cluster=cluster, fabric=fabric, transport_profile=transport_profile, node_arch=node_arch, dma_caps=dma_caps, require_bw=any(isinstance(nd, AlgCrossingNode) for nd in alg_ir.nodes), caller="solve_joint_cluster_and_tile_graph")
    if alg_ir.timing_duals:
        cur_duals, prev_ms = dict(alg_ir.timing_duals), 0.0
    else:
        ius, ib = _seed_initial_alg_timings(alg_ir, node_arch, dram_bw_gbs=dram_bw, link_gbs=eff_link, link_latency_us=eff_lat)
        prev_ms, cur_duals = extract_edge_timing_duals(alg_ir, ius, ib, dram_bw_gbs=dram_bw, link_gbs=eff_link or None, link_latency_us=eff_lat, cluster=cluster, node_arch=node_arch, fabric=fabric, transport_profile=transport_profile, dma_caps=dma_caps)

    coded_ir: CodedIR | None = None
    solved_tg: SolvedTileGraph | None = None
    hist, prev_csig, prev_ksig, final_ms, converged, iters_run = [], None, None, prev_ms, len(alg_ir.nodes) == 0, 0
    for it in range(1, max(1, int(max_iters)) + 1):
        iters_run = it
        coded_ir = solve_representations(alg_ir, target=node_arch, timing_duals=cur_duals or None, max_total_kl=max_total_kl, temperature=temperature, max_fixed_point_iters=1, link_gbs=eff_link if eff_link > 0.0 else (link_gbs or 0.0), link_latency_us=eff_lat, cluster=cluster, dma_caps=dma_caps, src_rank=src_rank)
        solved_tg = compile_coded_ir_to_solved_tile_graph(coded_ir, node_arch, input_names=input_names, output_names=output_names, memory_budget_bytes=memory_budget_bytes, enforce_weight_basis=enforce_weight_basis, run_egraph=run_egraph, timing_duals=cur_duals or None, cluster=cluster, dma_caps=dma_caps, fabric=fabric, transport_profile=transport_profile)
        tus, tb = _extract_solved_tile_timings(alg_ir, coded_ir, solved_tg, dram_bw_gbs=dram_bw, link_gbs=eff_link, link_latency_us=eff_lat)
        nms, nduals = extract_edge_timing_duals(alg_ir, tus, tb, dram_bw_gbs=dram_bw, link_gbs=eff_link or None, link_latency_us=eff_lat, cluster=cluster, node_arch=node_arch, fabric=fabric, transport_profile=transport_profile, dma_caps=dma_caps)
        if not nduals and cur_duals: nduals, nms = dict(cur_duals), max(tus.values(), default=0.0)
        hist.append(float(nms))
        csig = tuple((eid, repr(rep.codec)) for eid, rep in sorted(coded_ir.representations.items()))
        ksig = tuple(sorted(eid for eid, d in nduals.items() if d.is_critical))
        cur_duals, final_ms = nduals, float(nms)
        if it >= 2 and csig == prev_csig and ksig == prev_ksig and abs(final_ms - prev_ms) <= float(convergence_tol_us):
            converged = True; break
        prev_csig, prev_ksig, prev_ms = csig, ksig, final_ms
    assert coded_ir is not None and solved_tg is not None
    summary = {eid: {"shadow_price_us_per_byte": round(float(d.shadow_price_us_per_byte), 12), "slack_us": round(float(d.slack_us), 6), "contended_units": tuple(d.contended_units), "is_critical": bool(d.is_critical)} for eid, d in cur_duals.items()} if cur_duals else None
    final_stg = replace(solved_tg, timing_duals_summary=summary)
    return JointSolvedPlan(coded_ir, final_stg, dict(cur_duals), iters_run, final_ms, float(final_stg.dp_plan.total_est_us), converged, tuple(hist))


__all__ = [
    "AdjointSchedulePlan", "ClusterEdge", "ClusterGraph", "ClusterNode",
    "EGraphOptimizedCommPlan", "EdgeTimingDual", "JointSolvedPlan",
    "derive_adjoint_schedule", "extract_edge_timing_duals", "optimize_comm_plan_with_egraph",
    "solve_crossing_transports_for_dag", "solve_graph_schedule", "solve_joint_cluster_and_tile_graph",
]
