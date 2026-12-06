# SPDX-License-Identifier: Apache-2.0
"""E-Graph Equality Saturation, Tier-1 Weak-Bisim Rewrites, Ortho Absorption,
and Quality-Monoid ``ErrorCertificate`` Propagation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any

from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, RED_SUM_F32
from .basis_gauge_types import (
    FWHT64_FRAME, IDENTITY_BASIS_TYPE, AlgebraicFrame, BasisGaugeTypeError,
    CollectiveAxisPayload, DiagGauge, DiagonalGaugePayload, ENodePayload,
    ErrorBudget, ErrorCertificate, FoldMonoidPayload, GenericENodePayload,
    OrthoBasisPayload, WitnessTier, check_monoid_fold, parse_enode_payload,
)
from .codec_algebra import (
    ATOM_FP4_E2M1, ATOM_FP8_E4M3, ATOM_INT6, ATOM_WIRE_BF16,
    IDENTITY_BASIS, RAD_FWHT64_BASIS, BlockSplitSum, CodecExpr, DataDomain,
    DiagonalGauge, EquivalenceWitness, KVCacheCodec, KVViewMode, OrthoBasis,
    OrthoWrap, WireCodecExpr, can_absorb_ortho_into_weight, effective_bpe,
    evaluate_operator_moments, is_homomorphic_for_monoid, is_ortho_invariant_op,
)
from .hardware_model import (
    ClusterGraph, DmaDriverCaps, NodeArch, TransportProfile,
    resolve_node_arch_from_model, resolve_transport_profile,
)
from .placement_ir import (
    DeviceMesh, OpAlgebraicKind, ReshardMorphism, TensorType,
    TypedIRNode, TypedLayerGraph, type_check_graph,
)


def certificate_for_witnesses(witnesses: Sequence[EquivalenceWitness]) -> ErrorCertificate:
    """Fold ``EquivalenceWitness`` records into a composable ``ErrorCertificate`` monoid."""
    tmap = {"exact": WitnessTier.EXACT, "weak_bisim": WitnessTier.WEAK_BISIM, "rate_distortion": WitnessTier.RATE_DISTORTION}
    cert = ErrorCertificate.identity()
    for w in witnesses:
        rmse = 0.0 if w.achieved_snr_db >= 100.0 else 10.0 ** (-max(0.0, float(w.achieved_snr_db)) / 20.0)
        cert = cert.compose(ErrorCertificate(max(0.0, float(w.eps_kl)), rmse, tmap.get(w.kind, WitnessTier.EMPIRICAL), 32, (w.rule,)))
    return cert


# ---------------------------------------------------------------------------
# 1. Tier-1 Weak-Bisim Graph Passes over TypedLayerGraph
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RewriteResult:
    graph: TypedLayerGraph
    edge_morphisms: dict[tuple[str, str], tuple[ReshardMorphism, ...]]
    witnesses: tuple[EquivalenceWitness, ...]
    applied_rules: tuple[str, ...]
    iterations: int
    error_certificate: ErrorCertificate = field(default_factory=ErrorCertificate.identity)


def _kv_codec_ortho_basis(kv_codec: Any) -> OrthoBasis:
    if isinstance(kv_codec, KVCacheCodec):
        cb = _kv_codec_ortho_basis(kv_codec.cold)
        return cb if cb != IDENTITY_BASIS else _kv_codec_ortho_basis(kv_codec.hot)
    if isinstance(kv_codec, WireCodecExpr):
        return _kv_codec_ortho_basis(kv_codec.payload)
    if isinstance(kv_codec, BlockSplitSum):
        for st in kv_codec.strata:
            sb = _kv_codec_ortho_basis(st.codec)
            if sb != IDENTITY_BASIS:
                return sb
        return IDENTITY_BASIS
    if callable(unw_fn := getattr(kv_codec, "unwrap_transforms", None)):
        for b in getattr(unw_fn(), "ortho_bases", ()):
            if isinstance(b, OrthoBasis) and b != IDENTITY_BASIS:
                return b
        return IDENTITY_BASIS
    if isinstance(kv_codec, str) and kv_codec.strip():
        kl = kv_codec.strip().lower()
        if any(tok in kl for tok in ("had", "fwht", "bs46", "kalomaze")):
            return RAD_FWHT64_BASIS
    return IDENTITY_BASIS


def _rewrite_cancel_orthogonal_kv(graph: TypedLayerGraph) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    out, ws, rs = [], [], []
    for nd in graph.nodes:
        kv_codec = nd.attrs.get("kv_codec")
        kv_basis = _kv_codec_ortho_basis(kv_codec) if (nd.op_kind == OpAlgebraicKind.PAGED_ATTENTION and not nd.attrs.get("ortho_cancelled", False) and kv_codec) else IDENTITY_BASIS
        kv_v = nd.out_type.kv_view
        if kv_basis != IDENTITY_BASIS and ((kv_v is not None and kv_v.mode == KVViewMode.IDENTICAL) or (kv_v is None and nd.attrs.get("independent_kv") is True)):
            bv = kv_basis.kind.value
            out.append(replace(nd, attrs={**nd.attrs, "ortho_cancelled": True, "q_pre_rotate": bv, "o_post_inv_rotate": bv, "per_token_inv_fwht": False}))
            ws.append(EquivalenceWitness("weak_bisim", f"cancel_orthogonal_kv:{nd.name}:{bv}", 60.0, 0.0, (f"{nd.name}.q_rotate", f"{nd.name}.o_inv_rotate"))); rs.append(f"cancel_orthogonal_kv:{nd.name}")
        else: out.append(nd)
    return replace(graph, nodes=tuple(out)), ws, rs


def _rewrite_coalesce_linear_allreduce(graph: TypedLayerGraph) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    ptypes = {**graph.input_types, **{n.output: n.out_type for n in graph.nodes}}
    consumed, out, ws, rs = {v for n in graph.nodes for v in n.inputs} - set(graph.outputs), [], [], []
    for nd in graph.nodes:
        if nd.op_kind == OpAlgebraicKind.RESIDUAL_ADD and len(nd.inputs) == 2 and nd.output in consumed and nd.in_types == (nd.out_type, nd.out_type) and not nd.out_type.reduction.is_partial:
            inputs, types = list(nd.inputs), [ptypes[v] for v in nd.inputs]
            partials = [t for t in types if t.reduction.is_partial]
            if partials and partials[0].reduction.alg_class == ALG_C0_COMM and partials[0].reduction.red_op == RED_SUM_F32 and all(t == partials[0] for t in partials) and all(replace(t, reduction=nd.out_type.reduction) == nd.out_type for t in types):
                nt, axes = partials[0], partials[0].reduction.pending_axes
                for i, t in enumerate(types):
                    if not t.reduction.is_partial:
                        val = f"{nd.name}_rank_zero_{i}"
                        while val in ptypes: val += "_"
                        out.append(TypedIRNode(val, OpAlgebraicKind.RANK_ZERO_INJECT, (inputs[i],), val, (t,), nt, attrs={"axes": axes}))
                        ptypes[val], inputs[i] = nt, val
                out.append(replace(nd, inputs=tuple(inputs), in_types=(nt, nt), out_type=nt, allow_partial_input=True, attrs={**nd.attrs, "coalesced_linear_allreduce_axes": axes}))
                ptypes[nd.output] = nt
                ws.append(EquivalenceWitness("weak_bisim", f"coalesce_linear_allreduce:{nd.name}:{axes}", 60.0, 0.0, (f"{nd.name}.sum_before_ar",))); rs.append(f"coalesce_linear_allreduce:{nd.name}")
                continue
        out.append(nd)
    return replace(graph, nodes=tuple(out)), ws, rs


def _rewrite_commute_softcap_before_gather(graph: TypedLayerGraph) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    ptypes = {**graph.input_types, **{n.output: n.out_type for n in graph.nodes}}
    consumed, out, ws, rs = {v for n in graph.nodes for v in n.inputs} - set(graph.outputs), [], [], []
    for nd in graph.nodes:
        if nd.op_kind == OpAlgebraicKind.ROW_LOCAL_NONLINEAR and nd.output in consumed and len(nd.inputs) == 1 and nd.attrs.get("elementwise_op") == "softcap" and not nd.attrs.get("commuted_before_gather", False):
            st, rt = ptypes.get(nd.inputs[0]), nd.in_types[0]
            if st is not None and not st.reduction.is_partial and nd.out_type == rt and st.placement != rt.placement and all(isinstance(d, int) for d, _ in st.placement.dim_map) and all(st.placement.axes_for(d)[: len(ax)] == ax for d, ax in rt.placement.dim_map):
                nout = replace(nd.out_type, placement=st.placement)
                out.append(replace(nd, in_types=(replace(rt, placement=st.placement),), out_type=nout, attrs={**nd.attrs, "commuted_before_gather": True}))
                ptypes[nd.output] = nout
                ws.append(EquivalenceWitness("weak_bisim", f"commute_softcap_before_gather:{nd.name}", 60.0, 0.0, (f"{nd.name}.shard_local_softcap",))); rs.append(f"commute_softcap_before_gather:{nd.name}")
                continue
        out.append(nd)
    return replace(graph, nodes=tuple(out)), ws, rs


def _rewrite_unify_lifted_softmax_tree(graph: TypedLayerGraph) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    out, ws, rs = [], [], []
    for nd in graph.nodes:
        if nd.op_kind == OpAlgebraicKind.PAGED_ATTENTION and nd.out_type.reduction.alg_class == ALG_C1_LIFTED and nd.out_type.reduction.is_partial and not nd.attrs.get("unified_c1_lifted_tree", False):
            axes = nd.out_type.reduction.pending_axes
            out.append(replace(nd, attrs={**nd.attrs, "unified_c1_lifted_tree": True, "empty_partition_safe": True, "merge_levels": ("sm_split_k", *axes)}))
            ws.append(EquivalenceWitness("weak_bisim", f"unify_c1_lifted_softmax_tree:{nd.name}:{axes}", 60.0, 0.0, (f"{nd.name}.c1_lifted_tree",))); rs.append(f"unify_c1_lifted_softmax_tree:{nd.name}")
        else: out.append(nd)
    return replace(graph, nodes=tuple(out)), ws, rs


def _rewrite_commute_quant_before_dispatch(graph: TypedLayerGraph) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    out, ws, rs = [], [], []
    for nd in graph.nodes:
        is_disp = (nd.op_kind == OpAlgebraicKind.MOE_BLOCK and nd.attrs.get("ep_dispatch", True) is not False) or nd.attrs.get("ep_dispatch") is True
        width_ok = not (nd.in_types and nd.in_types[0].shape and isinstance(nd.in_types[0].shape[-1], int) and nd.in_types[0].shape[-1] % 16 != 0)
        if is_disp and width_ok and nd.attrs.get("input_quant_dtype") == "nvfp4" and not nd.attrs.get("quant_commuted_before_dispatch", False) and bool(nd.attrs.get("regime_accepts_nvfp4", True)) and not bool(nd.attrs.get("cross_row_input_op", False)):
            out.append(replace(nd, wire_codec="nvfp4_wire_v1", attrs={**nd.attrs, "quant_commuted_before_dispatch": True, "dispatch_wire_codec": "nvfp4_wire_v1", "dispatch_bytes_per_elem": 0.5625, "post_dispatch_quant_eliminated": True}))
            ws.append(EquivalenceWitness("weak_bisim", f"commute_quant_before_dispatch:{nd.name}:nvfp4", 60.0, 0.0, (f"{nd.name}.pre_dispatch_nvfp4_quant",))); rs.append(f"commute_quant_before_dispatch:{nd.name}")
        else: out.append(nd)
    return replace(graph, nodes=tuple(out)), ws, rs


PassCommuteQuantBeforeDispatch = _rewrite_commute_quant_before_dispatch


def run_weak_bisim_rewrites(graph: TypedLayerGraph, mesh: DeviceMesh, *, max_iterations: int = 8, error_budget: ErrorBudget | None = None) -> RewriteResult:
    type_check_graph(graph, mesh)
    cur, all_ws, all_rs, iters = graph, [], [], 0
    for iters in range(1, max_iterations + 1):
        changed = False
        for fn in (_rewrite_cancel_orthogonal_kv, _rewrite_coalesce_linear_allreduce, _rewrite_commute_softcap_before_gather, _rewrite_unify_lifted_softmax_tree, _rewrite_commute_quant_before_dispatch):
            nxt, ws, rs = fn(cur)
            if rs: cur, changed = nxt, True; all_ws.extend(ws); all_rs.extend(rs)
        if not changed: break
    edges, cert = type_check_graph(cur, mesh), certificate_for_witnesses(all_ws)
    if error_budget is not None: cert.verify_within_budget(error_budget, context="run_weak_bisim_rewrites")
    return RewriteResult(cur, edges, tuple(all_ws), tuple(all_rs), iters, cert)


# ---------------------------------------------------------------------------
# 2. Typed E-Node Payloads, Homomorphism Judgments & FabricCodecCostModel
# ---------------------------------------------------------------------------

DEFAULT_EGRAPH_RULE_GROUPS: frozenset[str] = frozenset({"weak_bisim", "collective_monoid", "ortho_hadamard", "adjoint", "rope_so2", "diag_gauge", "quant_gather_layout"})
_ADJOINT_OP_MAP: dict[str, str] = {"fwht64": "fwht64", "fwht": "fwht", "ifwht64": "ifwht64", "inv_fwht": "inv_fwht", "rope": "rope_inv", "rope_inv": "rope", "diag_gauge": "diag_gauge", "diag_gauge_inv": "diag_gauge_inv", "allgather": "reducescatter_sum", "reducescatter_sum": "allgather", "broadcast": "allreduce_sum", "allreduce_sum": "allreduce_sum", "allreduce": "allreduce", "alltoall": "alltoall_t", "alltoall_t": "alltoall", "affine_scan_fwd": "affine_scan_rev", "affine_scan_rev": "affine_scan_fwd", "online_softmax_cp": "c0_sum_dq_rs_dkv"}
_REV_ADJOINT_1ARY_MAP: dict[str, str] = {"reducescatter_sum": "allgather", "allgather": "reducescatter_sum", "allreduce_sum": "allreduce_sum", "alltoall_t": "alltoall", "alltoall": "alltoall_t", "affine_scan_rev": "affine_scan_fwd", "affine_scan_fwd": "affine_scan_rev", "fwht64": "fwht64", "rope_inv": "rope", "rope": "rope_inv", "diag_gauge": "diag_gauge", "diag_gauge_inv": "diag_gauge_inv"}
_FWHT_OPS = frozenset({"fwht64", "ifwht64", "fwht", "inv_fwht"})
_COLLECTIVE_OPS = frozenset({"allreduce_sum", "allreduce", "reducescatter_sum", "reducescatter", "allgather", "broadcast", "alltoall", "alltoall_t", "ep_dispatch", "affine_scan_fwd", "affine_scan_rev", "online_softmax_cp", "c0_sum_dq_rs_dkv"})
_QUANT_CODEC_OPS = frozenset({"quant", "quant_nvfp4", "codec", "wire_encode", "wire_codec"})
_NON_LEAF_OPS = _COLLECTIVE_OPS | _FWHT_OPS | _QUANT_CODEC_OPS | frozenset({"compose", "adjoint", "fold_monoid", "linear", "matmul", "rope", "rope_inv", "diag_gauge", "diag_gauge_inv"})
_NORM_OPS = frozenset({"rms_norm", "rmsnorm", "l2_norm", "l2norm", "grad_norm_sq", "norm_sq"})
_LOCAL_DRAM_OPS = _NORM_OPS | frozenset({"add", "dot", "dot_qk", "dot_rel_rope", "softmax_qk", "linear", "linear_layout", "matmul", "rope", "rope_inv", "diag_gauge", "diag_gauge_inv", "gather", "transpose", "t"})


def adjoint_op(op_name: str) -> str | None:
    return _ADJOINT_OP_MAP.get(str(op_name).strip().lower())


def _payload_to_dict(payload: Any) -> dict[str, Any]:
    if not payload: return {}
    if isinstance(payload, FoldMonoidPayload): return {"monoid_kind": payload.monoid_kind.value, "scan_gain_mode": payload.scan_gain_mode.value, "block_scalar_gain": payload.block_scalar_gain, "codec_expr": payload.codec_expr, "positive": payload.positive}
    if isinstance(payload, DiagonalGaugePayload): return {"scale_id": payload.scale_id, "positive": payload.positive, "folded_into_norm": payload.folded_into_norm}
    if isinstance(payload, OrthoBasisPayload): return {"basis": payload.basis, "group_size": payload.group_size}
    if isinstance(payload, CollectiveAxisPayload): return {"axis": payload.axis, "group_name": payload.group_name, "wire_codec": payload.wire_codec}
    if isinstance(payload, GenericENodePayload): return dict(payload.items)
    if isinstance(payload, dict): return dict(payload)
    if isinstance(payload, (tuple, list)): return {it[0]: it[1] for it in payload if isinstance(it, tuple) and len(it) == 2 and isinstance(it[0], str)}
    return {"axis": payload, "value": payload} if isinstance(payload, str) else {}


def _payload_as_pairs(payload: tuple[tuple[str, object], ...] | ENodePayload) -> tuple[tuple[str, object], ...]:
    return payload if isinstance(payload, tuple) else tuple(sorted(_payload_to_dict(payload).items()))


def _same_collective_group(p1: Any, p2: Any) -> bool:
    if p1 == p2: return True
    d1, d2 = _payload_to_dict(p1), _payload_to_dict(p2)
    keys = ("axis", "axes", "group", "group_name")
    return any(k in d1 or k in d2 for k in keys) and all(d1.get(k) == d2.get(k) for k in keys)


def _fold_monoid_is_fwht_homomorphic(fold_nd: ENode) -> tuple[bool, str]:
    pd = _payload_to_dict(fold_nd.payload)
    mk = str(pd.get("monoid_kind", pd.get("monoid", pd.get("kind", "c0_add"))))
    typed = parse_enode_payload("fold_monoid", fold_nd.payload)
    if not isinstance(typed, FoldMonoidPayload): return False, mk
    try: check_monoid_fold(FWHT64_FRAME, typed.monoid_kind, gain_mode=typed.scan_gain_mode)
    except BasisGaugeTypeError: return False, mk
    re = typed.codec_expr
    oe: CodecExpr = re if isinstance(re, (OrthoWrap, WireCodecExpr)) else OrthoWrap(RAD_FWHT64_BASIS, re if re is not None else ATOM_WIRE_BF16)
    return is_homomorphic_for_monoid(oe, mk, block_scalar_gain=typed.block_scalar_gain), mk


def _fold_monoid_is_diag_gauge_homomorphic(fold_nd: ENode, gauge_payload: Any = ()) -> tuple[bool, str]:
    pd, gd = _payload_to_dict(fold_nd.payload), _payload_to_dict(gauge_payload)
    mk = str(pd.get("monoid_kind", pd.get("monoid", pd.get("kind", "c0_add")))).strip().lower()
    tf, tg = parse_enode_payload("fold_monoid", fold_nd.payload), parse_enode_payload("diag_gauge", gauge_payload)
    if not isinstance(tf, FoldMonoidPayload): return False, mk
    pos = bool(tg.positive) if (isinstance(tg, DiagonalGaugePayload) and ("positive" in gd or isinstance(gauge_payload, DiagonalGaugePayload))) else bool(gd.get("positive", pd.get("positive", True)))
    try: check_monoid_fold(AlgebraicFrame(IDENTITY_BASIS_TYPE, DiagGauge(tg.scale_id if isinstance(tg, DiagonalGaugePayload) else "default", positive=pos)), tf.monoid_kind, gain_mode=tf.scan_gain_mode)
    except BasisGaugeTypeError: return False, mk
    return is_homomorphic_for_monoid(DiagonalGauge(ATOM_WIRE_BF16, alpha=0.5, folded_into_norm=True), mk, block_scalar_gain=False), mk


@dataclass(frozen=True)
class ENode:
    op: str
    children: tuple[int, ...] = ()
    payload: tuple[tuple[str, object], ...] | ENodePayload = ()

    def typed_payload(self) -> ENodePayload:
        return parse_enode_payload(self.op, self.payload)


@dataclass(frozen=True)
class ExtractedExpr:
    op: str
    children: tuple[ExtractedExpr, ...] = ()
    payload: tuple[tuple[str, object], ...] = ()
    eclass_id: int = -1
    node_cost: float = 0.0
    total_cost: float = 0.0

    def pretty(self) -> str:
        args = [c.pretty() for c in self.children] + [f"{k}={v}" for k, v in self.payload]
        return f"{self.op}({', '.join(args)})" if args else self.op

    def contains_op(self, op_name: str) -> bool:
        return self.op == op_name or any(c.contains_op(op_name) for c in self.children)


def _probe_live_mesh0_fabric_stats() -> tuple[float | None, float | None, NodeArch | None]:
    try:
        from .bridge import probe_live_mesh0_stat
        stat = probe_live_mesh0_stat()
    except (ImportError, OSError, KeyError, ValueError, RuntimeError): return (None, None, None)
    if not (isinstance(stat, Mapping) and stat.get("up")): return (None, None, None)
    pair_bw: dict[tuple[int, int], float] = {}
    max_lat, bw_gbs, alpha_us, narch = 0.0, None, None, None
    for e in (stat.get("map", {}).get("links") or () if isinstance(stat.get("map"), Mapping) else ()):
        if isinstance(e, Sequence) and not isinstance(e, (str, bytes)) and len(e) >= 3 and e[2] and float(e[2]) > 0.0:
            prof = resolve_transport_profile(float(e[2]), str(e[3]) if (len(e) >= 4 and e[3] is not None) else "ibv")
            pair = (min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1])))
            pair_bw[pair], max_lat = pair_bw.get(pair, 0.0) + float(prof.rate_gbs), max(max_lat, float(prof.eff_hop_alpha_us))
    if pair_bw: bw_gbs, alpha_us = min(pair_bw.values()), (max_lat if max_lat > 0.0 else None)
    elif (rates := [resolve_transport_profile(float(pr["bandwidth"]), str(pr.get("transport") or "ibv")) for pr in (stat.get("peers") or ()) if isinstance(pr, Mapping) and pr.get("bandwidth") and float(pr["bandwidth"]) > 0.0]):
        bw_gbs, alpha_us = min(float(p.rate_gbs) for p in rates), max(float(p.eff_hop_alpha_us) for p in rates)
    local_nid = stat.get("node")
    for nd in sorted((n for n in (stat.get("nodes") or ()) if isinstance(n, Mapping)), key=lambda n: 0 if (local_nid is not None and n.get("node") == local_nid) else 1):
        if ms := str(nd.get("model") or "").strip():
            try: narch = resolve_node_arch_from_model(ms); break
            except KeyError: continue
    return bw_gbs, alpha_us, narch


@dataclass(frozen=True)
class FabricCodecCostModel:
    """Physical fabric + codec + Lyapunov/KL cost model for ``EGraph`` extraction."""

    fabric: Any = None
    logical_bytes: float = 1024.0 * 1024.0
    codec_exprs: Mapping[str, CodecExpr] = field(default_factory=dict)
    max_kl_budget: float | None = None
    require_lyapunov_stable: bool = True
    max_lyapunov_shift: float = 0.015
    depth_L: int = 3
    temperature: float = 0.7
    kl_penalty_weight: float = 100.0
    default_bw_gbs: float | None = None
    default_alpha_us: float | None = None
    default_dram_bw_gbs: float | None = None
    default_launch_us: float | None = None
    default_world_size: int = 2
    node_arch: NodeArch | None = None
    transport_profile: TransportProfile | None = None

    def _resolve_node_dram_and_launch(self, fab_arches: Sequence[NodeArch] = ()) -> tuple[float, float]:
        if self.node_arch is not None: return (max(1.0, float(self.node_arch.total_dram_bw_gbs)), float(self.node_arch.launch_alpha_us))
        if fab_arches: return (max(1.0, min(float(a.total_dram_bw_gbs) for a in fab_arches)), max(float(a.launch_alpha_us) for a in fab_arches))
        if self.default_dram_bw_gbs is not None: return (max(1.0, float(self.default_dram_bw_gbs)), float(self.default_launch_us) if self.default_launch_us is not None else 1.0)
        if (probed := _probe_live_mesh0_fabric_stats()[2]) is not None: return (max(1.0, float(probed.total_dram_bw_gbs)), float(probed.launch_alpha_us))
        raise ValueError("FabricCodecCostModel requires node_arch, fabric with node_arches, or default_dram_bw_gbs")

    def _resolve_fallback_bw_and_alpha(self, fab: Any = None) -> tuple[float, float]:
        bw, alpha = self.default_bw_gbs, self.default_alpha_us
        if (tp := self.transport_profile or (fab if isinstance(fab, TransportProfile) else None)) is not None:
            bw, alpha = (bw if bw is not None else (float(tp.rate_gbs) if float(tp.rate_gbs) > 0.0 else None)), (alpha if alpha is not None else float(tp.eff_hop_alpha_us))
        if alpha is None and fab is not None and getattr(fab, "dma_caps", None) is not None: alpha = float(fab.dma_caps.hop_alpha_us)
        if bw is None or alpha is None:
            lbw, lalpha, _ = _probe_live_mesh0_fabric_stats()
            bw, alpha = (bw if bw is not None else lbw), (alpha if alpha is not None else lalpha)
        alpha = float(DmaDriverCaps.from_live_mesh0().hop_alpha_us) if alpha is None else alpha
        if bw is None or float(bw) <= 0.0: raise ValueError("FabricCodecCostModel requires fabric, transport_profile, default_bw_gbs, or live /mesh0")
        return (max(0.05, float(bw)), max(0.0, float(alpha)))

    def _fabric_link_stats(self, fab: Any) -> tuple[float, float, int]:
        links = getattr(fab, "links", ()) or ()
        if not links: return (*self._resolve_fallback_bw_and_alpha(fab), self.default_world_size)
        inter = [lk for lk in links if not getattr(lk, "is_intra_node", False)]
        pair_bw: dict[tuple[Any, ...], float] = {}
        pair_lat: dict[tuple[Any, ...], float] = {}
        nodes: set[Any] = set()
        for lk in (inter or list(links)):
            sn, dn = getattr(lk, "src_node", getattr(lk, "src", 0)), getattr(lk, "dst_node", getattr(lk, "dst", 0))
            nodes.update((sn, dn))
            key: tuple[Any, ...] = (sn, dn) if inter else (sn, int(getattr(lk, "src_device", 0)), dn, int(getattr(lk, "dst_device", 0)))
            bw = float(lk.effective_bw_gbs()) if callable(getattr(lk, "effective_bw_gbs", None)) else float(getattr(lk, "bandwidth_gbs", getattr(lk, "rate_gbs", 0.0)) or 0.0)
            if bw > 0.0:
                pair_bw[key] = pair_bw.get(key, 0.0) + max(0.05, bw * (1.0 if getattr(lk, "full_duplex", True) else 0.5))
                if (rl := getattr(lk, "latency_us", None)) is not None: pair_lat[key] = min(pair_lat.get(key, math.inf), max(0.0, float(rl)))
        world = max(2, len(getattr(fab, "node_shares", ()) or getattr(fab, "nodes", ()) or nodes))
        fb_bw, fb_a = self._resolve_fallback_bw_and_alpha(fab) if (not pair_bw or not pair_lat) else (0.0, 0.0)
        return (max(0.05, min(pair_bw.values()) if pair_bw else fb_bw), max(0.0, max(pair_lat.values()) if pair_lat else fb_a), world)

    def fabric_params(self, axis: str | None = None) -> tuple[float, float, int, float, float]:
        if isinstance(self.fabric, DeviceMesh):
            narch = self.node_arch or self.fabric.rank_node_arch(0)
            dbw, lu = max(1.0, float(narch.total_dram_bw_gbs)), float(narch.launch_alpha_us)
            if axis is not None and axis in self.fabric.communication_axes:
                ax = self.fabric.communication_axes[axis]
                return (max(0.05, float(ax.bw_gBps)), max(0.0, float(ax.latency_us)), max(1, int(ax.size)), dbw, lu)
            return (*self._fabric_link_stats(self.fabric.interconnect_fabric)[:2], max(1, int(self.fabric.world_size)), dbw, lu)
        if isinstance(self.fabric, ClusterGraph):
            dbw, lu = self._resolve_node_dram_and_launch(tuple(a for _, a in self.fabric.nodes))
            bw, a = (max(0.05, float(self.fabric.topology.bottleneck_rate_gbs(self.fabric.node_ids))), max(0.0, float(self.fabric.subgroup_diameter_us(self.fabric.node_ids)))) if (self.fabric.topology.links and self.fabric.world_size > 1) else self._resolve_fallback_bw_and_alpha(self.fabric)
            return (bw, a, max(1, int(self.fabric.world_size)), dbw, lu)
        if self.fabric is not None and hasattr(self.fabric, "links"):
            bw, a, w = self._fabric_link_stats(self.fabric)
            fam = getattr(self.fabric, "node_arches", None)
            return (bw, a, w, *self._resolve_node_dram_and_launch(tuple(fam.values()) if isinstance(fam, Mapping) else ()))
        return (*self._resolve_fallback_bw_and_alpha(self.fabric), self.default_world_size, *self._resolve_node_dram_and_launch())

    def evaluate_codec(self, expr: CodecExpr) -> tuple[float, float, bool]:
        mom = evaluate_operator_moments(expr)
        kl = mom.analytical_kl(depth_L=self.depth_L, temperature=self.temperature)
        return (effective_bpe(expr), kl, (not self.require_lyapunov_stable or mom.lyapunov_stable(self.max_lyapunov_shift)) and (self.max_kl_budget is None or kl <= float(self.max_kl_budget)))

    def resolve_codec_expr(self, nd: ENode, child_nodes: Sequence[ENode] = ()) -> tuple[CodecExpr | None, bool]:
        pd = _payload_to_dict(nd.payload)
        if pd.get("codec_expr") is not None and not isinstance(pd["codec_expr"], str): return (pd["codec_expr"], False)
        for k in ("codec", "wire_codec"):
            if isinstance(pd.get(k), str) and pd[k] in self.codec_exprs: return (self.codec_exprs[pd[k]], False)
        if nd.op in self.codec_exprs: return (self.codec_exprs[nd.op], False)
        if nd.op == "quant_nvfp4" and "nvfp4" in self.codec_exprs: return (self.codec_exprs["nvfp4"], False)
        if nd.op in _COLLECTIVE_OPS:
            for cnd in child_nodes:
                if cnd.op in _QUANT_CODEC_OPS and (ce := self.resolve_codec_expr(cnd)[0]) is not None: return (ce, True)
            for fk in ("default", "wire"):
                if fk in self.codec_exprs: return (self.codec_exprs[fk], False)
        return (None, False)

    def node_cost(self, nd: ENode, child_nodes: Sequence[ENode] = ()) -> float:
        pd, op = _payload_to_dict(nd.payload), nd.op
        n_b = float(pd.get("logical_bytes", self.logical_bytes))
        bw, alpha, p, dbw, lu = self.fabric_params(axis=pd.get("axis") if isinstance(pd.get("axis"), str) else None)
        p, rf = max(1, p), (float(max(1, p) - 1) / float(max(1, p)) if p > 1 else 0.0)
        ce, inh = self.resolve_codec_expr(nd, child_nodes=child_nodes)
        bpe, kl_pen = 16.0, 0.0
        if ce is not None:
            bpe, kl_v, ok = self.evaluate_codec(ce)
            if not ok: return math.inf
            kl_pen = 0.0 if inh else self.kl_penalty_weight * kl_v
            if self.fabric is None and isinstance(ce, WireCodecExpr): bw, alpha = max(0.05, float(ce.link_gbs)), max(0.0, float(ce.latency_us))
        elif op in _QUANT_CODEC_OPS: bpe = float(pd.get("bpe", 4.5 if op == "quant_nvfp4" else 8.0))
        elif op in _COLLECTIVE_OPS:
            qc = next((c for c in child_nodes if c.op in _QUANT_CODEC_OPS), None)
            bpe = float(_payload_to_dict(qc.payload).get("bpe", 4.5 if qc.op == "quant_nvfp4" else 8.0)) if qc else float(pd.get("unquant_bpe", pd.get("bpe", 16.0)))
        tk = float(max(1, int(pd.get("top_k", 1)))) if op == "ep_dispatch" else (float(max(1, int(_payload_to_dict(dc.payload).get("top_k", 1)))) if (op in _QUANT_CODEC_OPS and (dc := next((c for c in child_nodes if c.op == "ep_dispatch"), None))) else 1.0)
        eff_b, wire_b, dram_2x = n_b * tk, n_b * tk * (bpe / 16.0), lu + (2.0 * n_b / (dbw * 1e9)) * 1e6
        no_enc = bpe >= 16.0 or inh or bool(pd.get("skip_fwht", False)) or any(c.op in _FWHT_OPS for c in child_nodes)
        if op in ("allreduce_sum", "allreduce"): return 2.0 * max(1, p - 1) * alpha + (2.0 * rf * wire_b / (bw * 1e9)) * 1e6 + (0.0 if no_enc else dram_2x) + kl_pen
        if op in ("reducescatter_sum", "reducescatter", "allgather", "alltoall", "alltoall_t", "ep_dispatch"): return float(max(1, p - 1)) * alpha + (rf * wire_b / (bw * 1e9)) * 1e6 + (0.0 if (no_enc or any(c.op in _QUANT_CODEC_OPS for c in child_nodes)) else dram_2x) + kl_pen
        if op == "broadcast": return float(max(1, math.ceil(math.log2(max(2, p))))) * alpha + (wire_b / (bw * 1e9)) * 1e6 + (0.0 if no_enc else dram_2x) + kl_pen
        if op in ("affine_scan_fwd", "affine_scan_rev", "online_softmax_cp", "c0_sum_dq_rs_dkv"): return (float(2 * max(1, math.ceil(math.log2(max(2, p))))) if op.startswith("affine_") else float(max(1, p - 1))) * alpha + (rf * wire_b / (bw * 1e9)) * 1e6 + kl_pen
        if op in _QUANT_CODEC_OPS: return lu + ((eff_b + wire_b) / (dbw * 1e9)) * 1e6 + kl_pen
        if op in _FWHT_OPS or op in _LOCAL_DRAM_OPS: return dram_2x
        if op in ("absorb_fwht64", "absorb_diag_gauge", "absorb_diag_gauge_inv", "compose"): return 0.05
        if op == "fold_monoid": return lu + (3.0 * n_b / (dbw * 1e9)) * 1e6 + kl_pen
        if op == "fused_gather_res_norm": return (float(max(1, p - 1)) * alpha + (rf * wire_b / (bw * 1e9)) * 1e6 if pd.get("collective") == "allgather" else 0.0) + lu + (2.5 * n_b / (dbw * 1e9)) * 1e6 + kl_pen
        if op == "seq_barrier": return 4.0 * alpha
        if op == "par": return 0.1
        if op == "adjoint": return 0.1 if (child_nodes and all(not c.children and c.op not in _NON_LEAF_OPS for c in child_nodes)) else 500.0 + alpha
        if op == "softcap": return (lu + (2.0 * n_b * float(p) / (dbw * 1e9)) * 1e6) if (any(c.op == "allgather" for c in child_nodes) and p > 1) else dram_2x
        return 0.0 if not nd.children else lu


# ---------------------------------------------------------------------------
# 3. Hash-Consed E-Graph with Congruence Closure & Multi-Objective Extraction
# ---------------------------------------------------------------------------

_DEFAULT_OP_COSTS: dict[str, float] = {"allreduce": 100.0, "allreduce_sum": 100.0, "allgather": 60.0, "reducescatter_sum": 60.0, "ep_dispatch": 80.0, "gather": 8.0, "fused_gather_res_norm": 5.0, "seq_barrier": 50.0, "par": 0.5, "fwht": 12.0, "inv_fwht": 12.0, "fwht64": 12.0, "ifwht64": 12.0, "absorb_fwht64": 0.1, "rope": 6.0, "rope_inv": 6.0, "dot": 2.0, "dot_qk": 2.0, "dot_rel_rope": 2.0, "diag_gauge": 6.0, "diag_gauge_inv": 6.0, "absorb_diag_gauge": 0.1, "absorb_diag_gauge_inv": 0.1, "transpose": 6.0, "t": 6.0, "linear": 1.0, "linear_layout": 1.0, "rms_norm": 4.0, "rmsnorm": 4.0, "l2_norm": 4.0, "l2norm": 4.0, "quant": 8.0, "quant_nvfp4": 8.0, "softcap": 4.0, "add": 2.0, "adjoint": 500.0, "compose": 0.1}
_UNARY_CANCEL_RULES: dict[tuple[str, str], tuple[str, str, bool]] = {("inv_fwht", "fwht"): ("weak_bisim", "egraph:cancel_fwht", False), ("fwht", "inv_fwht"): ("weak_bisim", "egraph:cancel_fwht", False), ("absorb_fwht64", "absorb_fwht64"): ("ortho_hadamard", "egraph:absorb_fwht64_involution", True), ("rope_inv", "rope"): ("rope_so2", "egraph:cancel_rope", False), ("rope", "rope_inv"): ("rope_so2", "egraph:cancel_rope_inv", False), ("diag_gauge_inv", "diag_gauge"): ("diag_gauge", "egraph:cancel_diag_gauge", False), ("diag_gauge", "diag_gauge_inv"): ("diag_gauge", "egraph:cancel_diag_gauge", False), ("absorb_diag_gauge", "absorb_diag_gauge_inv"): ("diag_gauge", "egraph:cancel_absorb_diag_gauge", True), ("absorb_diag_gauge_inv", "absorb_diag_gauge"): ("diag_gauge", "egraph:cancel_absorb_diag_gauge", True)}


class EGraph:
    """Hash-consed e-graph with congruence closure, equational saturation, and cost extraction."""

    def __init__(self) -> None:
        self._parent: list[int] = []
        self._classes: dict[int, list[ENode]] = {}
        self._hashcons: dict[ENode, int] = {}
        self._witnesses: list[EquivalenceWitness] = []
        self._witness_eclasses: list[tuple[int, EquivalenceWitness]] = []
    def find(self, eid: int) -> int:
        while self._parent[eid] != eid:
            self._parent[eid] = self._parent[self._parent[eid]]; eid = self._parent[eid]
        return eid
    def _canon(self, node: ENode) -> ENode: return ENode(node.op, tuple(self.find(c) for c in node.children), node.payload)
    def _cls(self, eid: int) -> list[ENode]: return self._classes.get(self.find(eid), [])
    def add(self, node: ENode) -> int:
        cn = self._canon(node)
        if cn in self._hashcons: return self.find(self._hashcons[cn])
        eid = len(self._parent); self._parent.append(eid); self._classes[eid], self._hashcons[cn] = [cn], eid
        return eid
    def union(self, a: int, b: int, *, rule: str = "") -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return ra
        if ra > rb: ra, rb = rb, ra
        self._parent[rb] = ra; self._classes[ra].extend(self._classes.pop(rb))
        if rule:
            w = EquivalenceWitness("weak_bisim", rule, 100.0, 0.0)
            self._witnesses.append(w); self._witness_eclasses.append((ra, w))
        return ra
    def rebuild(self) -> None:
        changed = True
        while changed:
            changed = False
            new_hc: dict[ENode, int] = {}
            merges: list[tuple[int, int]] = []
            for cid in list(self._classes):
                if self.find(cid) != cid: continue
                dedup, seen = [], set()
                for nd in self._classes[cid]:
                    cn = self._canon(nd)
                    if cn not in seen:
                        seen.add(cn); dedup.append(cn)
                        if cn in new_hc and self.find(new_hc[cn]) != cid: merges.append((new_hc[cn], cid))
                        else: new_hc[cn] = cid
                self._classes[cid] = dedup
            self._hashcons = new_hc
            for a, b in merges:
                if self.find(a) != self.find(b): self.union(a, b); changed = True
    def _collect_adjoint_spines(self, eid: int, max_depth: int = 6, visited: frozenset[int] = frozenset()) -> list[tuple[list[tuple[str, Any]], int]]:
        cid = self.find(eid)
        if cid in visited or max_depth <= 0: return []
        nv = visited | {cid}
        out: list[tuple[list[tuple[str, Any]], int]] = []
        for nd in self._cls(cid):
            if len(nd.children) == 1 and adjoint_op(nd.op) is not None:
                sub = self._collect_adjoint_spines(nd.children[0], max_depth - 1, nv)
                out.extend(([(nd.op, nd.payload), *sp], b) for sp, b in sub) if sub else out.append(([(nd.op, nd.payload)], nd.children[0]))
        return out

    def saturate_weak_bisim(self, *, max_iters: int = 8, rule_groups: set[str] | frozenset[str] | Sequence[str] | None = None, max_nodes: int = 10000) -> int:
        groups = DEFAULT_EGRAPH_RULE_GROUPS if rule_groups is None else frozenset(str(g) for g in rule_groups)
        en = {g: g in groups for g in DEFAULT_EGRAPH_RULE_GROUPS}
        iters = 0
        for iters in range(1, max_iters + 1):
            pending: list[tuple[int, ENode, str]] = []
            for cid in list(self._classes):
                if self.find(cid) != cid:
                    continue
                for nd in list(self._classes[cid]):
                    op, ch, pay = nd.op, nd.children, nd.payload
                    c0 = self._cls(ch[0]) if len(ch) >= 1 else ()
                    c1 = self._cls(ch[1]) if len(ch) >= 2 else ()

                    if len(ch) == 1:
                        for c in c0:
                            if len(c.children) == 1 and (spec := _UNARY_CANCEL_RULES.get((op, c.op))) is not None and en[spec[0]] and ((pay == c.payload) if spec[2] else (pay == c.payload or not pay or not c.payload)):
                                pending.append((cid, ENode("id", (c.children[0],)), spec[1]))
                    if en["weak_bisim"]:
                        if op == "add" and len(ch) == 2: pending.extend((cid, ENode("allreduce", (self.add(ENode("add", (na.children[0], nb.children[0]))),), na.payload), "egraph:coalesce_ar") for na in c0 if na.op == "allreduce" and len(na.children) == 1 for nb in c1 if nb.op == "allreduce" and len(nb.children) == 1 and na.payload == nb.payload)
                        elif op == "softcap" and len(ch) == 1: pending.extend((cid, ENode("allgather", (self.add(ENode("softcap", (c.children[0],), pay)),), c.payload), "egraph:commute_softcap") for c in c0 if c.op == "allgather" and len(c.children) == 1)
                        elif op == "quant_nvfp4" and len(ch) == 1: pending.extend((cid, ENode("ep_dispatch", (self.add(ENode("quant_nvfp4", (c.children[0],), pay)),), c.payload), "egraph:commute_quant") for c in c0 if c.op == "ep_dispatch" and len(c.children) == 1)
                        elif op == "seq_barrier" and len(ch) == 2 and _payload_to_dict(pay).get("disjoint_extents") is True: pending.append((cid, ENode("par", ch), "egraph:elim_spurious_barrier"))
                    if en["collective_monoid"]:
                        if op == "allreduce_sum" and len(ch) == 1:
                            pending.append((cid, ENode("allgather", (self.add(ENode("reducescatter_sum", ch, pay)),), pay), "egraph:factor_ar_to_ag_rs"))
                            pending.extend((cid, ENode("add", (self.add(ENode("allreduce_sum", (c.children[0],), pay)), self.add(ENode("allreduce_sum", (c.children[1],), pay))), c.payload), "egraph:distribute_ar_sum") for c in c0 if c.op == "add" and len(c.children) == 2)
                        elif op == "add" and len(ch) == 2: pending.extend((cid, ENode("allreduce_sum", (self.add(ENode("add", (na.children[0], nb.children[0]), pay)),), na.payload), "egraph:coalesce_ar_sum") for na in c0 if na.op == "allreduce_sum" and len(na.children) == 1 for nb in c1 if nb.op == "allreduce_sum" and len(nb.children) == 1 and na.payload == nb.payload)
                        elif op == "allgather" and len(ch) == 1:
                            for c in c0:
                                if c.op == "reducescatter_sum" and len(c.children) == 1 and _same_collective_group(pay, c.payload) and pay == c.payload: pending.append((cid, ENode("allreduce_sum", c.children, pay), "egraph:fuse_ag_rs_to_ar"))
                                elif c.op in ("softcap", "quant", "quant_nvfp4") and len(c.children) == 1: pending.append((cid, ENode(c.op, (self.add(ENode("allgather", (c.children[0],), pay)),), c.payload), "egraph:commute_ag_softcap" if c.op == "softcap" else "egraph:commute_ag_quant"))
                        elif op == "reducescatter_sum" and len(ch) == 1: pending.extend((cid, ENode("id", (c.children[0],)), "egraph:cancel_rs_ag") for c in c0 if c.op == "allgather" and len(c.children) == 1 and _same_collective_group(pay, c.payload))
                        elif op in ("quant", "quant_nvfp4") and len(ch) == 1: pending.extend((cid, ENode("allgather", (self.add(ENode(op, (c.children[0],), pay)),), c.payload), "egraph:commute_quant_ag") for c in c0 if c.op == "allgather" and len(c.children) == 1)
                    if en["ortho_hadamard"]:
                        if op in ("fwht64", "ifwht64") and len(ch) == 1:
                            ax = _payload_to_dict(pay).get("axis")
                            for c in c0:
                                if c.op in ("fwht64", "ifwht64") and len(c.children) == 1 and (pay == c.payload or not pay or not c.payload or ax == _payload_to_dict(c.payload).get("axis")): pending.append((cid, ENode("id", (c.children[0],)), "egraph:fwht64_involution"))
                                elif can_absorb_ortho_into_weight(c.op) and len(c.children) == 2 and not any(wn.op == "absorb_fwht64" and _payload_to_dict(wn.payload).get("side") == "out" for wn in self._cls(c.children[0])): pending.append((cid, ENode(c.op, (self.add(ENode("absorb_fwht64", (self.find(c.children[0]),), (("side", "out"),))), c.children[1]), c.payload), f"egraph:absorb_fwht64_out:{c.op}"))
                        if is_ortho_invariant_op(op):
                            if len(ch) == 1: pending.extend((cid, ENode(op, (c.children[0],), pay), f"egraph:ortho_invariant:{op}") for c in c0 if c.op in _FWHT_OPS and len(c.children) == 1)
                            elif len(ch) == 2: pending.extend((cid, ENode(op, (ca.children[0], cb.children[0]), pay), f"egraph:ortho_invariant:{op}") for ca in c0 if ca.op in _FWHT_OPS and len(ca.children) == 1 for cb in c1 if cb.op == ca.op and len(cb.children) == 1 and ca.payload == cb.payload)
                        if can_absorb_ortho_into_weight(op) and len(ch) == 2:
                            wa, xr = [n for n in c0 if n.op == "absorb_fwht64" and len(n.children) == 1], [n for n in c1 if n.op in ("fwht64", "ifwht64") and len(n.children) == 1]
                            pending.extend((cid, ENode(op, (wn.children[0], xn.children[0]), pay), f"egraph:unabsorb_fwht64:{op}") for wn in wa for xn in xr if wn.payload == xn.payload)
                            if not (wa and xr): pending.append((cid, ENode(op, (self.add(ENode("absorb_fwht64", (self.find(ch[0]),))), self.add(ENode("fwht64", (self.find(ch[1]),)))), pay), f"egraph:absorb_fwht64:{op}"))
                        if op == "fold_monoid" and len(ch) == 1 and not _payload_to_dict(pay).get("skip_fwht", False) and (hm_f := _fold_monoid_is_fwht_homomorphic(nd))[0]:
                            lp = tuple(sorted({**_payload_to_dict(pay), "skip_fwht": True}.items()))
                            pending.extend((cid, ENode(c.op, (self.add(ENode("fold_monoid", (c.children[0],), lp)),), c.payload), f"egraph:homomorphic_skip_fwht:{hm_f[1]}") for c in c0 if c.op in ("ifwht64", "fwht64", "inv_fwht") and len(c.children) == 1)
                        if op in _COLLECTIVE_OPS and len(ch) == 1 and not _payload_to_dict(pay).get("skip_fwht", False) and any(can_absorb_ortho_into_weight(c.op) and len(c.children) == 2 and any(wn.op == "absorb_fwht64" for wn in self._cls(c.children[0])) for c in c0):
                            pending.append((cid, ENode(op, ch, tuple(sorted({**_payload_to_dict(pay), "skip_fwht": True}.items()))), f"egraph:skip_encode_fwht:{op}"))
                        if op in ("ifwht64", "fwht64", "inv_fwht") and len(ch) == 1:
                            for fnd in c0:
                                if fnd.op == "fold_monoid" and fnd.children and (hm := _fold_monoid_is_fwht_homomorphic(fnd))[0]:
                                    unw = [next((cn.children[0] for cn in self._cls(fc) if cn.op in ("fwht64", "ifwht64", "fwht") and len(cn.children) == 1 and (cn.payload == pay or not cn.payload)), None) for fc in fnd.children]
                                    if all(u is not None for u in unw): pending.append((cid, ENode("fold_monoid", tuple(u for u in unw if u is not None), fnd.payload), f"egraph:homomorphic_fwht_cancel:{hm[1]}"))
                    if en["adjoint"]:
                        if op == "adjoint" and len(ch) == 1:
                            if inners := [c for c in c0 if c.op == "adjoint" and len(c.children) == 1]: pending.extend((cid, ENode("id", (c.children[0],)), "egraph:adjoint_involution") for c in inners)
                            else:
                                for c in c0:
                                    if c.op == "compose" and len(c.children) >= 2: pending.append((cid, ENode("compose", tuple(self.add(ENode("adjoint", (k,))) for k in reversed(c.children)), c.payload), "egraph:adjoint_contravariant"))
                                    elif not c.children and (d := adjoint_op(c.op)) is not None: pending.append((cid, ENode(d, (), c.payload), f"egraph:adjoint_{c.op}_to_{d}"))
                                for spine, base_eid in self._collect_adjoint_spines(ch[0]):
                                    cur = self.add(ENode("adjoint", (base_eid,)))
                                    for oi, pi in spine[:-1]: cur = self.add(ENode(adjoint_op(oi) or oi, (cur,), pi))
                                    oo, opay = spine[-1]; od = adjoint_op(oo) or oo
                                    pending.append((cid, ENode(od, (cur,), opay), f"egraph:adjoint_{oo}_to_{od}" if len(spine) == 1 else "egraph:adjoint_contravariant_chain"))
                        elif op in _REV_ADJOINT_1ARY_MAP and len(ch) == 1 and not (op == "allreduce_sum" and any(n.op == "adjoint" and len(n.children) == 1 and any(b.op == "broadcast" for b in self._cls(n.children[0])) for n in self._cls(cid))):
                            orig = _REV_ADJOINT_1ARY_MAP[op]
                            pending.extend((cid, ENode("adjoint", (self.add(ENode(orig, (c.children[0],), pay)),)), f"egraph:adjoint_pull_{op}_to_{orig}") for c in c0 if c.op == "adjoint" and len(c.children) == 1 and not any(len(x.children) == 1 and adjoint_op(x.op) is not None for x in self._cls(c.children[0])))
                    if en["rope_so2"]:
                        if op in _NORM_OPS and len(ch) == 1: pending.extend((cid, ENode(op, (c.children[0],), pay), f"egraph:rope_invariant:{op}") for c in c0 if c.op in ("rope", "rope_inv") and len(c.children) == 1)
                        elif op in ("dot", "dot_qk", "qk_dot") and len(ch) == 2: pending.extend((cid, ENode("dot_rel_rope", (cq.children[0], ck.children[0]), pay), "egraph:rope_rel_dot") for cq in c0 if cq.op == "rope" and len(cq.children) == 1 for ck in c1 if ck.op == "rope" and len(ck.children) == 1)
                        elif op == "adjoint" and len(ch) == 1: pending.extend((cid, ENode("rope_inv" if c.op == "rope" else "rope", (self.add(ENode("adjoint", (c.children[0],))),), c.payload), f"egraph:adjoint_{c.op}_to_{'rope_inv' if c.op == 'rope' else 'rope'}") for c in c0 if c.op in ("rope", "rope_inv") and len(c.children) == 1)
                    if en["diag_gauge"]:
                        if can_absorb_ortho_into_weight(op) and len(ch) == 2:
                            wc, xc = self.find(ch[0]), self.find(ch[1])
                            if not any(w.op in ("absorb_diag_gauge", "absorb_diag_gauge_inv") for w in c0):
                                pending.extend((cid, ENode(op, (self.add(ENode("absorb_diag_gauge" if x.op == "diag_gauge_inv" else "absorb_diag_gauge_inv", (wc,), x.payload)), x.children[0]), pay), f"egraph:{'absorb_diag_gauge' if x.op == 'diag_gauge_inv' else 'absorb_diag_gauge_inv'}:{op}") for x in c1 if x.op in ("diag_gauge", "diag_gauge_inv") and len(x.children) == 1)
                            if not any(x.op in ("diag_gauge", "diag_gauge_inv") for x in c1):
                                pending.extend((cid, ENode(op, (w.children[0], self.add(ENode("diag_gauge_inv" if w.op == "absorb_diag_gauge" else "diag_gauge", (xc,), w.payload))), pay), f"egraph:un{w.op}:{op}") for w in c0 if w.op in ("absorb_diag_gauge", "absorb_diag_gauge_inv") and len(w.children) == 1)
                        if op in ("dot", "dot_qk", "qk_dot", "softmax_qk") and len(ch) == 2: pending.extend((cid, ENode(op, (ca.children[0], cb.children[0]), pay), f"egraph:diag_gauge_qk_cancel:{op}") for ca in c0 if ca.op in ("diag_gauge", "diag_gauge_inv") and len(ca.children) == 1 for cb in c1 if cb.op == ("diag_gauge_inv" if ca.op == "diag_gauge" else "diag_gauge") and len(cb.children) == 1 and (ca.payload == cb.payload or not ca.payload or not cb.payload))
                        if op in ("diag_gauge_inv", "diag_gauge") and len(ch) == 1:
                            idg = "diag_gauge" if op == "diag_gauge_inv" else "diag_gauge_inv"
                            for fnd in c0:
                                if fnd.op == "fold_monoid" and fnd.children and (hm := _fold_monoid_is_diag_gauge_homomorphic(fnd, pay))[0]:
                                    unw = [next((cn.children[0] for cn in self._cls(fc) if cn.op == idg and len(cn.children) == 1 and (cn.payload == pay or not cn.payload or not pay) and not (hm[1] in ("c0_max", "max", "c0_min", "min") and _payload_to_dict(cn.payload).get("positive") is False)), None) for fc in fnd.children]
                                    if all(u is not None for u in unw): pending.append((cid, ENode("fold_monoid", tuple(u for u in unw if u is not None), fnd.payload), f"egraph:homomorphic_diag_gauge_cancel:{hm[1]}"))
                        if op == "adjoint" and len(ch) == 1: pending.extend((cid, ENode(c.op, (self.add(ENode("adjoint", (c.children[0],))),), c.payload), f"egraph:adjoint_{c.op}_to_{c.op}") for c in c0 if c.op in ("diag_gauge", "diag_gauge_inv") and len(c.children) == 1)
                    if en["quant_gather_layout"]:
                        if op in ("quant", "quant_nvfp4") and len(ch) == 1: pending.extend((cid, ENode(c.op, (self.add(ENode(op, (c.children[0],), pay)),), c.payload), "egraph:commute_quant_ep_dispatch" if c.op == "ep_dispatch" else "egraph:commute_quant_gather") for c in c0 if c.op in ("ep_dispatch", "gather", "allgather") and len(c.children) == 1)
                        elif op in ("ep_dispatch", "gather", "allgather") and len(ch) == 1: pending.extend((cid, ENode(c.op, (self.add(ENode(op, (c.children[0],), pay)),), c.payload), "egraph:uncommute_quant_ep_dispatch" if op == "ep_dispatch" else "egraph:uncommute_quant_gather") for c in c0 if c.op in ("quant", "quant_nvfp4") and len(c.children) == 1)
                        elif op in ("rms_norm", "rmsnorm") and len(ch) == 1:
                            for add_nd in c0:
                                if add_nd.op == "add" and len(add_nd.children) == 2:
                                    for gp, rp in ((0, 1), (1, 0)):
                                        pending.extend((cid, ENode("fused_gather_res_norm", (gnd.children[0], add_nd.children[rp]), tuple(sorted({**_payload_to_dict(pay), **_payload_to_dict(gnd.payload), **({"collective": "allgather"} if gnd.op == "allgather" else {})}.items()))), "egraph:fuse_gather_res_norm") for gnd in self._cls(add_nd.children[gp]) if gnd.op in ("gather", "allgather") and len(gnd.children) == 1)
                        elif op == "fused_gather_res_norm" and len(ch) == 2:
                            fp = _payload_to_dict(pay); gpay = tuple((k, v) for k, v in fp.items() if k != "collective")
                            pending.append((cid, ENode("rms_norm", (self.add(ENode("add", (self.add(ENode("allgather" if fp.get("collective") == "allgather" else "gather", (ch[0],), gpay)), ch[1]))),), gpay), "egraph:unfuse_gather_res_norm"))
                        elif op in ("linear", "matmul", "gemm") and len(ch) == 2: pending.extend((cid, ENode("linear_layout", (ch[0], tnd.children[0]), tuple(sorted({**_payload_to_dict(pay), **_payload_to_dict(tnd.payload), "layout_transposed": True}.items()))), "egraph:absorb_transpose_layout") for tnd in c1 if tnd.op in ("transpose", "t") and len(tnd.children) == 1)
                        elif op == "linear_layout" and len(ch) == 2: pending.append((cid, ENode("linear", (ch[0], self.add(ENode("transpose", (ch[1],)))), tuple((k, v) for k, v in _payload_to_dict(pay).items() if k != "layout_transposed")), "egraph:unabsorb_transpose_layout"))
            before = len(self._hashcons) + len(self._witnesses)
            for cid, rhs, rule in pending:
                if len(self._hashcons) >= max_nodes: break
                self.union(cid, rhs.children[0] if (rhs.op == "id" and len(rhs.children) == 1) else self.add(rhs), rule=rule)
            self.rebuild()
            if len(self._hashcons) + len(self._witnesses) == before: break
        return iters

    def extract(self, root_eid: int, cost_fn: Callable[[ENode], float] | None = None) -> tuple[float, ENode]:
        def _def_cost(nd: ENode) -> float:
            if nd.op == "adjoint" and len(nd.children) == 1 and (cc := self._cls(nd.children[0])) and all(not n.children and n.op not in _NON_LEAF_OPS for n in cc): return 0.1
            if nd.op == "ep_dispatch" and any(n.op in ("quant_nvfp4", "quant") for c in nd.children for n in self._cls(c)): return 22.5
            return _DEFAULT_OP_COSTS.get(nd.op, 1.0)
        cfn = cost_fn or _def_cost
        best: dict[int, tuple[float, ENode]] = {}
        for _ in range(len(self._classes) + 2):
            changed = False
            for cid, nodes in self._classes.items():
                if self.find(cid) == cid:
                    for nd in nodes:
                        if all(self.find(c) in best for c in nd.children):
                            ct = cfn(nd) + sum(best[self.find(c)][0] for c in nd.children)
                            if cid not in best or ct < best[cid][0]: best[cid], changed = (ct, nd), True
            if not changed: break
        return best[self.find(root_eid)]

    def extract_with_model(self, root_eid: int, cost_model: FabricCodecCostModel) -> tuple[float, ExtractedExpr, tuple[EquivalenceWitness, ...]]:
        best: dict[int, tuple[float, ENode, float, int]] = {}
        for _ in range(max(4, len(self._classes) + 4)):
            changed = False
            for cid, nodes in self._classes.items():
                if self.find(cid) == cid:
                    for nd in nodes:
                        cids = tuple(self.find(c) for c in nd.children)
                        if all(c != cid and c in best for c in cids):
                            nc = float(cost_model.node_cost(nd, child_nodes=tuple(best[c][1] for c in cids)))
                            ct, depth = nc + sum(best[c][0] for c in cids), 1 + max((best[c][3] for c in cids), default=0)
                            if (prev := best.get(cid)) is None or ct < prev[0] or (ct == prev[0] and depth < prev[3]): best[cid], changed = (ct, nd, nc, depth), True
            if not changed: break
        rcid = self.find(root_eid)
        best.setdefault(rcid, (math.inf, self._classes[rcid][0], math.inf, 1))
        visited, seen_w = set(), set()
        def _build(eid: int, stack: frozenset[int]) -> ExtractedExpr:
            cid = self.find(eid); visited.add(cid); tot, nd, nc, _ = best[cid]
            return ExtractedExpr(nd.op, () if cid in stack else tuple(_build(c, stack | {cid}) for c in nd.children), _payload_as_pairs(nd.payload), cid, nc, tot)
        tree = _build(rcid, frozenset())
        out_ws: list[EquivalenceWitness] = []
        for we, w in self._witness_eclasses:
            if self.find(we) in visited and w not in seen_w:
                seen_w.add(w)
                out_ws.append(w)
        return (best[rcid][0], tree, tuple(out_ws))

    witnesses = property(lambda self: tuple(self._witnesses))
    error_certificate = property(lambda self: certificate_for_witnesses(self._witnesses))


# ---------------------------------------------------------------------------
# 4. E-Graph Graph Canonicalizer & Orthogonal Weight Absorption Planner
# ---------------------------------------------------------------------------

def decide_quant_commutation_via_egraph(*, num_tokens: int, hidden_dim: int, top_k: int, fabric_or_mesh: Any, codec_expr: CodecExpr | None = None, quant_bpe: float = 4.5, unquant_bpe: float = 16.0, max_kl_budget: float | None = None) -> tuple[bool, float, float]:
    lb = float(max(1, int(num_tokens)) * max(1, int(hidden_dim)) * 2)
    eff_bpe = float(effective_bpe(codec_expr)) if codec_expr is not None else float(quant_bpe)
    eff_c = codec_expr if (codec_expr is not None or max_kl_budget is None) else (ATOM_FP4_E2M1 if eff_bpe <= 5.0 else (ATOM_INT6 if eff_bpe <= 6.5 else (ATOM_FP8_E4M3 if eff_bpe <= 9.0 else ATOM_WIRE_BF16)))
    cmap = {"quant_wire": eff_c} if eff_c is not None else {}
    cm = FabricCodecCostModel(fabric=fabric_or_mesh, logical_bytes=lb, codec_exprs=cmap, max_kl_budget=max_kl_budget)
    dp, qp = (("logical_bytes", lb), ("top_k", max(1, int(top_k))), ("unquant_bpe", float(unquant_bpe))), tuple(sorted([("bpe", eff_bpe), ("logical_bytes", lb), *([("codec", "quant_wire")] if eff_c is not None else [])]))
    ok, beg = (cm.evaluate_codec(eff_c)[2] if eff_c is not None else True), EGraph()
    bd = beg.add(ENode("ep_dispatch", (beg.add(ENode("x")),), dp))
    u_us, _, _ = beg.extract_with_model(beg.add(ENode("quant", (bd,), qp)) if ok else bd, FabricCodecCostModel(fabric=fabric_or_mesh, logical_bytes=lb, codec_exprs=cmap if ok else {}, max_kl_budget=max_kl_budget if ok else None, require_lyapunov_stable=ok))
    if not ok: return (False, math.inf, round(float(u_us), 4))
    seg, ceg = EGraph(), EGraph()
    sroot = seg.add(ENode("quant", (seg.add(ENode("ep_dispatch", (seg.add(ENode("x")),), dp)),), qp))
    seg.saturate_weak_bisim(max_iters=4, rule_groups={"weak_bisim", "quant_gather_layout"})
    _, btree, _ = seg.extract_with_model(sroot, cm)
    c_us, _, _ = ceg.extract_with_model(ceg.add(ENode("ep_dispatch", (ceg.add(ENode("quant", (ceg.add(ENode("x")),), qp)),), dp)), cm)
    return (bool(btree.op == "ep_dispatch" and math.isfinite(c_us) and math.isfinite(u_us) and c_us < u_us), round(float(c_us), 4) if math.isfinite(c_us) else c_us, round(float(u_us), 4) if math.isfinite(u_us) else u_us)


@dataclass(frozen=True)
class EGraphCanonicalizationReport:
    cancelled_ortho_pairs: tuple[tuple[str, str], ...]
    shared_norm_gauge_groups: tuple[tuple[str, tuple[str, ...]], ...]
    collective_commutation_decisions: tuple[tuple[str, bool, str], ...]
    nodes_removed: int
    rewrites_applied: int
    graph: Any = field(default=None, compare=False, hash=False, repr=False)
    def to_summary_dict(self) -> dict[str, Any]:
        return {"cancelled_ortho_pairs": [list(p) for p in self.cancelled_ortho_pairs], "shared_norm_gauge_groups": [{"norm_node_id": n, "consumers": list(c)} for n, c in self.shared_norm_gauge_groups], "collective_commutation_decisions": [{"node_id": n, "stays_in_hadamard_on_wire": bool(s), "reason": r} for n, s, r in self.collective_commutation_decisions], "nodes_removed": int(self.nodes_removed), "rewrites_applied": int(self.rewrites_applied)}


_COLL_KIND_ALIASES = {"allreduce": "all_reduce", "allreduce_sum": "all_reduce", "all_reduce": "all_reduce", "reducescatter": "reduce_scatter", "reducescatter_sum": "reduce_scatter", "reduce_scatter": "reduce_scatter", "allgather": "all_gather", "all_gather": "all_gather", "ep_combine": "reduce_scatter", "alltoall": "all_to_all", "all2all": "all_to_all", "all_to_all": "all_to_all", "ep_dispatch": "all_to_all", "p2p": "p2p"}
def _ir_node_id(node: Any, idx: int) -> str:
    ad = getattr(node, "attrs", None)
    raw = (ad.get("node_id") or ad.get("fx_node") or ad.get("name")) if isinstance(ad, Mapping) else None
    return str(raw) if raw else f"n{idx}"
def _norm_basis_tag(raw: Any) -> str:
    s = str(raw or "identity").strip().lower()
    return "identity" if s in ("", "id", "identity", "canonical") else ("fwht64" if ("fwht" in s or "hadamard" in s) else s)
def _extract_repr_convert_spec(node: Any, repr_kinds: frozenset[int]) -> tuple[str, str, str, str, str, str] | None:
    ad, tp = getattr(node, "attrs", None) or {}, (getattr(node, "attrs", None) or {}).get("tile_program")
    opk = str(ad.get("op_kind", "")).strip().lower()
    if not (int(getattr(node, "kind", -1)) in repr_kinds or opk in ("repr_convert", "fwht64", "ifwht64", "fwht", "inv_fwht") or (tp is not None and str(getattr(tp, "kind", "")).strip().lower() == "repr_convert")): return None
    tm = dict(getattr(tp, "metadata", ())) if tp is not None else {}
    g = lambda k, d: str(ad.get(k, tm.get(k, d))).strip().lower()
    sb, db = (_norm_basis_tag(g("src_basis", "identity")), _norm_basis_tag(g("dst_basis", "identity"))) if any(k in ad or k in tm for k in ("src_basis", "dst_basis")) else (("identity", "fwht64") if opk in ("fwht64", "fwht") else (("fwht64", "identity") if opk in ("ifwht64", "inv_fwht") else ("", "")))
    return (sb, db, g("src_codomain", "bf16"), g("dst_codomain", "bf16"), g("src_gauge", "unit"), g("dst_gauge", "unit")) if sb else None
def _egraph_proves_fwht_involution(sb_a: str, db_a: str, sb_b: str, db_b: str) -> bool:
    if sb_a == db_a or db_a != sb_b or db_b != sb_a or {sb_a, db_a} != {"identity", "fwht64"}: return False
    eg = EGraph(); x = eg.add(ENode("x"))
    b = eg.add(ENode("ifwht64" if db_b == "identity" else "fwht64", (eg.add(ENode("fwht64" if db_a == "fwht64" else "ifwht64", (x,))),)))
    eg.saturate_weak_bisim(max_iters=2, rule_groups={"ortho_hadamard"})
    return eg.find(b) == eg.find(x)


def _ir_op_sets() -> tuple[frozenset[int], frozenset[int], frozenset[int], Any]:
    from . import numerics_ir as nir
    return (
        frozenset({nir.MG_OP_ACT_WIRE_CODEC, nir.MG_OP_WIRE_TO_WCODEC_ACT, nir.MG_OP_QUANT_MATERIALIZE}),
        frozenset({nir.MG_OP_LINEAR, nir.MG_OP_LINEAR_PUBLISH, nir.MG_OP_WCODEC_LINEAR, nir.MG_OP_WCODEC_LINEAR_PUBLISH, nir.MG_OP_GATE_UP_ACT, nir.MG_OP_MOE_GROUPED_WCODEC}),
        frozenset({nir.MG_OP_ALLREDUCE, nir.MG_OP_CROSSING_SUM_NORM, nir.MG_OP_ROUTER_SUBSPACE_ALLREDUCE, nir.MG_OP_EP_RDMA_DISPATCH, nir.MG_OP_EP_RDMA_COMBINE}),
        nir,
    )


def _has_non_cancellable_effects(nd: Any) -> bool:
    eff = getattr(nd, "effects", None)
    if eff is None:
        return False
    fence = str(getattr(eff, "fence_scope", "NONE") or "NONE").strip().upper()
    if fence not in ("", "NONE"):
        return True
    if getattr(eff, "mutates", ()) or getattr(eff, "collective", None) is not None:
        return True
    eng = str(getattr(eff, "engine", "default") or "default").strip().lower()
    if eng not in ("", "default"):
        return True
    outs = {o for o in (getattr(nd, "outputs", ()) or ()) if o is not None}
    extra_writes = [w for w in (getattr(eff, "writes", ()) or ()) if w and w not in outs]
    return bool(extra_writes)


def _clone_node_for_egraph(nd: Any, nir: Any) -> Any:
    if isinstance(nd, nir.IRNode):
        return _clone_ir_node_for_fusion(nd, nir)
    if is_dataclass(nd) and not isinstance(nd, type):
        kw: dict[str, Any] = {}
        inps = getattr(nd, "inputs", None)
        if isinstance(inps, list):
            kw["inputs"] = list(inps)
        outs = getattr(nd, "outputs", None)
        if isinstance(outs, list):
            kw["outputs"] = list(outs)
        attrs = getattr(nd, "attrs", None)
        if isinstance(attrs, dict):
            kw["attrs"] = dict(attrs)
        eff = getattr(nd, "effects", None)
        if eff is not None and is_dataclass(eff) and not isinstance(eff, type):
            kw["effects"] = replace(eff)
        return replace(nd, **kw)
    return nd


def _remap_dead_ledger_keys(ledger: Any, dead_to_live: Mapping[str, str], *, reason: str) -> Any:
    if ledger is None or not dead_to_live:
        return ledger
    if not hasattr(ledger, "items") or not hasattr(ledger, "remap_target"):
        return ledger
    cur = ledger
    for old_k, new_k in dead_to_live.items():
        if not old_k or not new_k or old_k == new_k:
            continue
        matching_domains = [d for (d, tid), _ in cur.items() if tid == old_k]
        for d in matching_domains:
            existing = cur.get_property(d, new_k)
            if existing is not None:
                cur = cur.with_property(
                    d,
                    new_k,
                    existing.value,
                    producer=existing.producer,
                    consumer_scope=existing.consumer_scope,
                    derived_from=tuple(dict.fromkeys((*existing.derived_from, (d, old_k)))),
                    supersedes=tuple(dict.fromkeys((*existing.supersedes, (d, old_k)))),
                    allow_refine=True,
                )
            else:
                cur = cur.remap_target(old_k, new_k, reason=reason, domains=frozenset({d}))
    return cur


def canonicalize_graph_via_egraph(ir_graph: Any) -> EGraphCanonicalizationReport:
    repr_k, lin_k, coll_k, nir = _ir_op_sets()
    raw_nodes = list(getattr(ir_graph, "nodes", ()) or ())
    nodes = [_clone_node_for_egraph(nd, nir) for nd in raw_nodes]
    raw_values = getattr(ir_graph, "values", None)
    values_d: dict[str, Any] = {
        k: (replace(v) if (is_dataclass(v) and not isinstance(v, type)) else v)
        for k, v in raw_values.items()
    } if isinstance(raw_values, Mapping) else {}
    raw_meta = getattr(ir_graph, "metadata", None)
    meta_d: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    pass_log: list[str] = list(getattr(ir_graph, "pass_log", ()) or ())
    ledger = getattr(ir_graph, "solver_ledger", None)
    cancelled: list[tuple[str, str]] = []
    dead: set[str] = set()
    edge_replacements: dict[str, str] = {}
    n_rem, n_rew, changed = 0, 0, True
    while changed:
        changed = False
        prod = {nm: i for i, nd in enumerate(nodes) for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None}
        uses: dict[str, int] = {}
        for nd in nodes:
            for nm in getattr(nd, "inputs", ()) or ():
                if nm is not None: uses[nm] = uses.get(nm, 0) + 1
        for ib, nd_b in enumerate(nodes):
            sb, inb, outb = _extract_repr_convert_spec(nd_b, repr_k), getattr(nd_b, "inputs", ()) or (), getattr(nd_b, "outputs", ()) or ()
            if sb is None or not inb or not outb or inb[0] is None or outb[0] is None: continue
            ia = prod.get(inb[0])
            if ia is None or ia == ib or uses.get(inb[0], 0) != 1 or any(v in values_d and bool(getattr(values_d[v], "is_persistent", False)) for v in (inb[0], outb[0])): continue
            if _has_non_cancellable_effects(nodes[ia]) or _has_non_cancellable_effects(nd_b): continue
            sa, ina = _extract_repr_convert_spec(nodes[ia], repr_k), getattr(nodes[ia], "inputs", ()) or ()
            if sa is None or not ina or ina[0] is None or not (sa[2] == sa[3] == sb[2] == sb[3] and sa[4] == sa[5] == sb[4] == sb[5] and _egraph_proves_fwht_involution(sa[0], sa[1], sb[0], sb[1])): continue
            src_nm, mid_nm, dst_nm = ina[0], inb[0], outb[0]
            for ic, nd_c in enumerate(nodes):
                if ic not in (ia, ib):
                    ci = getattr(nd_c, "inputs", None)
                    if isinstance(ci, list): ci[:] = [src_nm if nm == dst_nm else nm for nm in ci]
                    elif isinstance(ci, tuple) and dst_nm in ci: nd_c.inputs = tuple(src_nm if nm == dst_nm else nm for nm in ci)
                    ceff = getattr(nd_c, "effects", None)
                    if ceff is not None and is_dataclass(ceff) and not isinstance(ceff, type):
                        c_reads = getattr(ceff, "reads", ()) or ()
                        c_writes = getattr(ceff, "writes", ()) or ()
                        c_muts = getattr(ceff, "mutates", ()) or ()
                        if dst_nm in c_reads or dst_nm in c_writes or dst_nm in c_muts:
                            nd_c.effects = replace(
                                ceff,
                                reads=tuple(src_nm if nm == dst_nm else nm for nm in c_reads),
                                writes=tuple(src_nm if nm == dst_nm else nm for nm in c_writes),
                                mutates=tuple(src_nm if nm == dst_nm else nm for nm in c_muts),
                            )
            for vk, vv in list(values_d.items()):
                if getattr(vv, "alias_of", None) == dst_nm:
                    if is_dataclass(vv) and not isinstance(vv, type):
                        values_d[vk] = replace(vv, alias_of=src_nm)
                    else:
                        vv.alias_of = src_nm
            edge_replacements[mid_nm] = src_nm
            edge_replacements[dst_nm] = src_nm
            cancelled.append((_ir_node_id(nodes[ia], ia), _ir_node_id(nd_b, ib))); dead.update((mid_nm, dst_nm))
            nodes = [nd for i, nd in enumerate(nodes) if i not in (ia, ib)]
            n_rem, n_rew, changed = n_rem + 2, n_rew + 1, True
            break
    if n_rem > 0 and dead:
        live = {nm for nd in nodes for nm in (*(getattr(nd, "inputs", ()) or ()), *(getattr(nd, "outputs", ()) or ())) if nm is not None}
        truly_dead = dead - live
        def _resolve_tgt(nm: str) -> str:
            cur, seen = nm, set()
            while cur in edge_replacements and cur not in seen:
                seen.add(cur)
                cur = edge_replacements[cur]
            return cur
        dead_to_live = {dv: _resolve_tgt(dv) for dv in truly_dead}
        for dv in truly_dead:
            values_d.pop(dv, None)
        if isinstance(raw_cer := meta_d.get("coded_edge_reps"), Mapping):
            cer = dict(raw_cer)
            for dv, tgt in dead_to_live.items():
                if dv in cer:
                    rv = cer.pop(dv)
                    if tgt not in cer:
                        cer[tgt] = rv
            meta_d["coded_edge_reps"] = cer
        ledger = _remap_dead_ledger_keys(ledger, dead_to_live, reason="egraph_cancel_ortho_pair")
    nids, shared_g, comm_dec = [_ir_node_id(nd, i) for i, nd in enumerate(nodes)], [], []
    for i, nd in enumerate(nodes):
        ad, outs, kind = getattr(nd, "attrs", None) or {}, getattr(nd, "outputs", ()) or (), int(getattr(nd, "kind", -1))
        opk = str(ad.get("op_kind", "")).strip().lower()
        if (kind == nir.MG_OP_RMS_NORM or opk == "rms_norm") and outs and outs[0] is not None:
            cons = [nids[ci] for ci, cn in enumerate(nodes) if ci != i and outs[0] in (getattr(cn, "inputs", ()) or ()) and (int(getattr(cn, "kind", -1)) in lin_k or "contract" in (getattr(cn, "attrs", None) or {}) or str((getattr(cn, "attrs", None) or {}).get("op_kind", "")).strip().lower() in ("linear", "wcodec_linear", "gemm", "contract"))]
            if len(cons) >= 2:
                shared_g.append((nids[i], tuple(cons))); n_rew += 1
                if isinstance(getattr(nd, "attrs", None), dict): nd.attrs["egraph_shared_gauge_group"] = tuple(cons)
        if kind in coll_k or ad.get("collective") or ad.get("transfer_edge") or opk in _COLL_KIND_ALIASES or opk == "transfer":
            raw_ck = ad.get("collective_kind") or (ad.get("collective") if isinstance(ad.get("collective"), str) else None) or (ad.get("transfer_edge") if isinstance(ad.get("transfer_edge"), str) else None) or opk
            ck = _COLL_KIND_ALIASES.get(str(raw_ck or "").strip().lower(), "") or ("all_reduce" if kind in (nir.MG_OP_ALLREDUCE, nir.MG_OP_CROSSING_SUM_NORM, nir.MG_OP_ROUTER_SUBSPACE_ALLREDUCE) else ("all_to_all" if kind == nir.MG_OP_EP_RDMA_DISPATCH else ("reduce_scatter" if kind == nir.MG_OP_EP_RDMA_COMBINE else "p2p")))
            mk = str(ad.get("monoid_kind", ad.get("monoid", "c0_add"))).strip().lower()
            if not (ck in ("all_gather", "all_to_all", "p2p") or _fold_monoid_is_fwht_homomorphic(ENode("fold_monoid", (), (("monoid_kind", mk),)))[0]):
                stays, reason = False, f"{ck}_non_homomorphic_monoid:{mk}"
            elif (fab := ad.get("fabric") or meta_d.get("fabric") or meta_d.get("mesh")) is not None:
                in0 = (getattr(nd, "inputs", ()) or (None,))[0]
                u_s: Sequence[Any] = getattr(nd, "u", None) or ()
                sh = tuple(int(d) for d in getattr(values_d.get(in0), "shape", ()) or ()) if in0 else ()
                ntok, hdim = (math.prod(sh[:-1]) if len(sh) >= 2 else (int(u_s[1]) if len(u_s) > 1 and u_s[1] else 1)), (sh[-1] if sh else (int(u_s[2]) if len(u_s) > 2 and u_s[2] else 64))
                we = ad.get("wire_codec_expr") if isinstance(ad.get("wire_codec_expr"), CodecExpr) else OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)
                stays, c_us, u_us = decide_quant_commutation_via_egraph(num_tokens=max(1, int(ntok)), hidden_dim=max(1, int(hdim)), top_k=max(1, int(ad.get("top_k", 1))), fabric_or_mesh=fab, codec_expr=we, max_kl_budget=ad.get("max_kl_budget", meta_d.get("max_kl_budget")))
                reason = f"{ck}_hadamard_homomorphic({mk};comm={c_us}us<base={u_us}us)" if stays else f"{ck}_wire_rejected({mk};comm={c_us}us,base={u_us}us)"
            else:
                stays, reason = True, f"{ck}_hadamard_homomorphic({mk})"
            if isinstance(getattr(nd, "attrs", None), dict): nd.attrs["egraph_wire_hadamard_legal"] = stays
            comm_dec.append((nids[i], stays, reason)); n_rew += int(stays)
    summary_rep = EGraphCanonicalizationReport(tuple(cancelled), tuple(shared_g), tuple(comm_dec), n_rem, n_rew)
    meta_d["egraph_canonicalization"] = summary_rep.to_summary_dict()
    if n_rew > 0:
        pass_log.append(f"egraph_canonicalize(ortho_pairs={len(cancelled)},shared_norms={len(shared_g)},wire_had={sum(1 for _, s, _ in comm_dec if s)})")
    derived_graph = (
        ir_graph.derive(
            nodes=nodes,
            values=values_d,
            pass_log=pass_log,
            metadata=meta_d,
            solver_ledger=ledger,
            pass_name="canonicalize_graph_via_egraph",
        )
        if hasattr(ir_graph, "derive")
        else None
    )
    return EGraphCanonicalizationReport(tuple(cancelled), tuple(shared_g), tuple(comm_dec), n_rem, n_rew, graph=derived_graph)


@dataclass(frozen=True)
class AbsorbedLinearSpec:
    node_id: str
    weight_key: str
    side: str
    norm_node_id: str | None = None
    norm_weight_key: str | None = None
    bias_key: str | None = None
    basis: str = "fwht64"
    gauge_group_id: str | None = None
    eliminated_runtime_fwhts: int = 0
    egraph_rule: str = "egraph:absorb_fwht64:linear"


@dataclass(frozen=True)
class OrthoAbsorptionPlan:
    basis: str
    absorbed_linears: tuple[AbsorbedLinearSpec, ...]
    norm_to_weights: tuple[tuple[str, tuple[str, ...]], ...]
    shared_norm_gauge_groups: tuple[tuple[str, tuple[str, ...]], ...]
    rotated_weight_keys: tuple[str, ...]
    rotated_bias_keys: tuple[str, ...]
    absorbed_norm_keys: tuple[str, ...]
    embed_weight_key: str | None = None
    lm_head_weight_key: str | None = None
    final_norm_weight_key: str | None = None
    cancelled_ortho_pairs: tuple[tuple[str, str], ...] = ()
    homomorphic_edge_ids: tuple[str, ...] = ()
    refused_edge_ids: tuple[tuple[str, str], ...] = ()
    eliminated_runtime_fwhts: int = 0
    layers_processed: int = 0
    witnesses: tuple[EquivalenceWitness, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {"basis": self.basis, "layers_processed": int(self.layers_processed), "absorbed_linears": [{"node_id": s.node_id, "weight_key": s.weight_key, "side": s.side, "norm_node_id": s.norm_node_id, "norm_weight_key": s.norm_weight_key, "bias_key": s.bias_key, "basis": s.basis, "gauge_group_id": s.gauge_group_id, "eliminated_runtime_fwhts": int(s.eliminated_runtime_fwhts), "egraph_rule": s.egraph_rule} for s in self.absorbed_linears], "norm_to_weights": {nk: list(wks) for nk, wks in self.norm_to_weights}, "shared_norm_gauge_groups": [{"norm_node_id": n, "consumers": list(c)} for n, c in self.shared_norm_gauge_groups], "rotated_weight_keys": list(self.rotated_weight_keys), "rotated_bias_keys": list(self.rotated_bias_keys), "absorbed_norm_keys": list(self.absorbed_norm_keys), "embed_weight_key": self.embed_weight_key, "lm_head_weight_key": self.lm_head_weight_key, "final_norm_weight_key": self.final_norm_weight_key, "cancelled_ortho_pairs": [list(p) for p in self.cancelled_ortho_pairs], "homomorphic_edge_ids": list(self.homomorphic_edge_ids), "refused_edge_ids": [{"edge_id": eid, "reason": r} for eid, r in self.refused_edge_ids], "eliminated_runtime_fwhts": int(self.eliminated_runtime_fwhts)}


def _egraph_prove_ortho_absorption(*, has_norm: bool, side: str) -> tuple[bool, str, tuple[EquivalenceWitness, ...]]:
    eg = EGraph(); x, w = eg.add(ENode("x")), eg.add(ENode("w"))
    if side == "out": root, rule = eg.add(ENode("fwht64", (eg.add(ENode("linear", (w, x))),))), "egraph:absorb_fwht64_out:linear"
    else:
        hx = eg.add(ENode("fwht64", (x,))); lin = eg.add(ENode("linear", (w, eg.add(ENode("rms_norm", (hx,))) if has_norm else hx)))
        root, rule = (eg.add(ENode("fwht64", (lin,))) if side == "both" else lin), ("egraph:absorb_fwht64_both:linear" if side == "both" else ("egraph:absorb_fwht64_norm_linear" if has_norm else "egraph:absorb_fwht64:linear"))
    eg.saturate_weak_bisim(max_iters=4, rule_groups={"ortho_hadamard", "diag_gauge"})
    return (eg.extract(root)[0] < 12.0 * (2 if side == "both" else 1) + (4.0 if has_norm else 0.0) + 1.0), rule, eg.witnesses
def _classify_transfer_edge_fwht_homomorphic(edge: Any) -> tuple[bool, str]:
    mk, gm = str(getattr(edge, "monoid_kind", "c0_add")).strip().lower(), str(getattr(edge, "scan_gain_mode", "scalar")).strip().lower()
    bs = bool(getattr(edge, "is_block_scalar_gain", True)) and gm not in ("diag", "diagonal", "per_channel", "vector", "matrix_wy", "matrix")
    ok = is_homomorphic_for_monoid(OrthoWrap(RAD_FWHT64_BASIS, ATOM_WIRE_BF16), mk, block_scalar_gain=bs)
    return (True, f"homomorphic:{mk}:block_scalar_gain={bs}") if ok else (False, f"non_homomorphic:{mk}:block_scalar_gain={bs}:scan_gain_mode={gm}")
def _spec_attr(spec: Any, key: str, default: Any = None) -> Any: return spec.get(key, default) if isinstance(spec, Mapping) else getattr(spec, key, default)


def _plan_ortho_from_layer_specs(layer_specs: Sequence[Any], *, norm_basis: str, embed_weight_key: str | None, lm_head_weight_key: str | None, final_norm_weight_key: str | None, tile_transfer_edges: Sequence[Any], selected_layer_indices: Sequence[int] | None) -> OrthoAbsorptionPlan:
    eff_e, eff_lm, eff_fn = embed_weight_key, lm_head_weight_key, final_norm_weight_key
    for sp in layer_specs: eff_e, eff_lm, eff_fn = eff_e or _spec_attr(sp, "embed_weight_key"), eff_lm or _spec_attr(sp, "lm_head_weight_key"), eff_fn or _spec_attr(sp, "final_norm_weight_key")
    absorbed: list[AbsorbedLinearSpec] = []
    norm_wmap: dict[str, list[str]] = {}
    shared_g: list[tuple[str, tuple[str, ...]]] = []
    rot_w: list[str] = [eff_e] if eff_e else []
    rot_b: list[str] = []
    abs_n: list[str] = []
    ws_all: list[EquivalenceWitness] = []
    seen_w: set[EquivalenceWitness] = set()
    rt_elim = 0
    rot_ws = set(rot_w)
    def _add_ws(ws: Sequence[EquivalenceWitness]) -> None:
        for w in ws:
            if w not in seen_w:
                seen_w.add(w)
                ws_all.append(w)
    for idx, sp in enumerate(layer_specs):
        ln, nk, has_ar = str(_spec_attr(sp, "layer_name", f"layer_{idx}")), _spec_attr(sp, "norm_weight_key"), bool(_spec_attr(sp, "has_tp_allreduce", True))
        gid, ncons = (f"{ln}.norm" if nk else None), []
        for side, wks, bks, el in (("in", tuple(_spec_attr(sp, "in_weight_keys", ()) or ()), (), int(has_ar)), ("both", tuple(_spec_attr(sp, "both_weight_keys", ()) or ()), tuple(_spec_attr(sp, "both_bias_keys", ()) or ()), 2 * int(has_ar)), ("out", tuple(_spec_attr(sp, "out_weight_keys", ()) or ()), tuple(_spec_attr(sp, "out_bias_keys", ()) or ()), int(has_ar))):
            if wks:
                hn = (nk is not None) and (side != "out")
                _, rule, ws = _egraph_prove_ortho_absorption(has_norm=hn, side=side)
                _add_ws(ws)
                for wi, wk in enumerate(wks):
                    nid = f"{ln}:{wk}"
                    absorbed.append(AbsorbedLinearSpec(nid, wk, side, gid if hn else None, nk if hn else None, bks[wi] if wi < len(bks) else None, norm_basis, gid if hn else None, el, rule))
                    if wk not in rot_ws: rot_w.append(wk); rot_ws.add(wk)
                    if hn and nk: norm_wmap.setdefault(nk, []).append(wk); ncons.append(nid)
                rot_b.extend(bks)
        if nk:
            abs_n.append(nk)
            if len(ncons) >= 2 and gid: shared_g.append((gid, tuple(ncons)))
        rt_elim += 2 if has_ar else 0
    if eff_lm:
        _add_ws(_egraph_prove_ortho_absorption(has_norm=eff_fn is not None, side="in")[2])
        if eff_lm not in rot_ws: rot_w.append(eff_lm)
        if eff_fn: abs_n.append(eff_fn); norm_wmap.setdefault(eff_fn, []).append(eff_lm)
    cands = sorted(((i, str(_spec_attr(s, "layer_name", ""))) for i, s in enumerate(layer_specs) if _spec_attr(s, "layer_name", "")), key=lambda kv: len(kv[1]), reverse=True)
    sel, hom_e, ref_e = (set(selected_layer_indices) if selected_layer_indices is not None else set(range(len(layer_specs)))), [], []
    for edge in tile_transfer_edges:
        m = next((i for i, ln in cands if any(h and ln in h for h in (getattr(edge, "edge_id", ""), getattr(edge, "hop_parent_id", "")))), None)
        if (m in sel) if m is not None else bool(sel):
            ok, reason = _classify_transfer_edge_fwht_homomorphic(edge)
            (hom_e.append(str(getattr(edge, "edge_id", ""))) if ok else ref_e.append((str(getattr(edge, "edge_id", "")), reason)))
    return OrthoAbsorptionPlan(norm_basis, tuple(absorbed), tuple((k, tuple(v)) for k, v in norm_wmap.items()), tuple(shared_g), tuple(rot_w), tuple(rot_b), tuple(abs_n), eff_e, eff_lm, eff_fn, (), tuple(hom_e), tuple(ref_e), rt_elim, len(layer_specs), tuple(ws_all))


def plan_ortho_weight_absorption(ir_graph: Any, *, basis: str = "hadamard64", embed_weight_key: str | None = None, lm_head_weight_key: str | None = None, final_norm_weight_key: str | None = None, tile_transfer_edges: Sequence[Any] = (), selected_layer_indices: Sequence[int] | None = None) -> OrthoAbsorptionPlan:
    """Pure hardware-free E-graph planner for offline FWHT-64 weight & RMSNorm absorption."""
    nb = _norm_basis_tag(basis)
    if nb != "fwht64": raise ValueError(f"plan_ortho_weight_absorption supports 'hadamard64'/'fwht64', got {basis!r}")
    if not hasattr(ir_graph, "nodes"):
        if isinstance(ir_graph, Sequence) and not isinstance(ir_graph, (str, bytes)):
            return _plan_ortho_from_layer_specs(ir_graph, norm_basis=nb, embed_weight_key=embed_weight_key, lm_head_weight_key=lm_head_weight_key, final_norm_weight_key=final_norm_weight_key, tile_transfer_edges=tile_transfer_edges, selected_layer_indices=selected_layer_indices)
        raise TypeError(f"Expected MeshIRGraph or layer-spec sequence, got {type(ir_graph).__name__}")
    repr_k, lin_k, coll_k, nir = _ir_op_sets()
    nodes = list(getattr(ir_graph, "nodes", ()) or ())
    raw_vals = getattr(ir_graph, "values", None)
    vmap: Mapping[str, Any] = raw_vals if isinstance(raw_vals, Mapping) else {}
    nids = [_ir_node_id(nd, i) for i, nd in enumerate(nodes)]
    is_lin = lambda nd: int(getattr(nd, "kind", -1)) in lin_k or "contract" in (getattr(nd, "attrs", None) or {}) or str((getattr(nd, "attrs", None) or {}).get("op_kind", "")).strip().lower() in ("linear", "wcodec_linear", "gemm", "contract", "gate_up_act", "moe")
    is_norm = lambda nd: int(getattr(nd, "kind", -1)) == nir.MG_OP_RMS_NORM or str((getattr(nd, "attrs", None) or {}).get("op_kind", "")).strip().lower() in ("rms_norm", "rmsnorm")
    def _wkey(nd: Any) -> str | None:
        ad, inps = getattr(nd, "attrs", None) or {}, [nm for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None]
        if isinstance(ad.get("weight_key"), str): return str(ad["weight_key"])
        return next((nm for nm in inps[1:] if (v := vmap.get(nm)) is not None and (str(getattr(getattr(v, "domain", None), "value", "")).lower() == "weight" or int(getattr(v, "buf_kind", -1)) == nir.MG_BUF_WEIGHT)), inps[1] if len(inps) >= 2 else None)
    prod_i: dict[str, int] = {}
    cons_i: dict[str, list[int]] = {}
    for i, nd in enumerate(nodes):
        for o in getattr(nd, "outputs", ()) or ():
            if o is not None: prod_i[o] = i
        for x in getattr(nd, "inputs", ()) or ():
            if x is not None: cons_i.setdefault(x, []).append(i)
    rspecs = {i: sp for i, nd in enumerate(nodes) if (sp := _extract_repr_convert_spec(nd, repr_k)) is not None}
    cancelled = [(nids[ia], nids[ib]) for ib, sb in rspecs.items() if (inb := getattr(nodes[ib], "inputs", ()) or ()) and inb[0] is not None and (ia := prod_i.get(inb[0])) is not None and ia in rspecs and ia != ib and _egraph_proves_fwht_involution(rspecs[ia][0], rspecs[ia][1], sb[0], sb[1])]
    l_side: dict[int, str] = {}
    l_nnid: dict[int, str] = {}
    l_nwk: dict[int, str | None] = {}
    l_gid: dict[int, str] = {}
    l_elim: dict[int, int] = {}
    l_rule: dict[int, str] = {}
    ws_all: list[EquivalenceWitness] = []
    seen_w: set[EquivalenceWitness] = set()
    shared_g: list[tuple[str, tuple[str, ...]]] = []
    norm_wmap: dict[str, list[str]] = {}
    abs_n: list[str] = []
    norm_idxs: set[int] = set()
    def add_ws(ws: Sequence[EquivalenceWitness]) -> None:
        for w in ws:
            if w not in seen_w:
                seen_w.add(w)
                ws_all.append(w)
    sel_set: set[int] | None = {int(x) for x in selected_layer_indices} if selected_layer_indices is not None else None
    def _node_selected(nd: Any) -> bool:
        if sel_set is None:
            return True
        if not sel_set:
            return False
        ad_n = getattr(nd, "attrs", None) or {}
        lidx = ad_n.get("layer_idx")
        return (int(lidx) in sel_set) if lidx is not None else (0 in sel_set)
    mside = lambda old, new: new if (old is None or old == new) else "both"
    for i, nd in enumerate(nodes):
        outs = getattr(nd, "outputs", ()) or ()
        if not is_norm(nd) or not outs or outs[0] is None or not _node_selected(nd): continue
        ad, inps = getattr(nd, "attrs", None) or {}, [nm for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None]
        nwk = str(ad["norm_weight_key"]) if isinstance(ad.get("norm_weight_key"), str) else (inps[1] if len(inps) >= 2 else None)
        lcons = [ci for ci in cons_i.get(outs[0], ()) if ci != i and is_lin(nodes[ci]) and _node_selected(nodes[ci])] + [cj for ci in cons_i.get(outs[0], ()) if ci != i and ci in rspecs and rspecs[ci][1] == "fwht64" and (co := getattr(nodes[ci], "outputs", ()) or ()) and co[0] is not None for cj in cons_i.get(co[0], ()) if is_lin(nodes[cj]) and _node_selected(nodes[cj])]
        if lcons and (pr := _egraph_prove_ortho_absorption(has_norm=True, side="in"))[0]:
            add_ws(pr[2]); norm_idxs.add(i)
            for ci in lcons:
                l_side[ci], l_nnid[ci], l_nwk[ci], l_gid[ci], l_elim[ci], l_rule[ci] = mside(l_side.get(ci), "in"), nids[i], nwk, nids[i], l_elim.get(ci, 0) + 1, pr[1]
                if nwk and (wk := _wkey(nodes[ci])) and wk not in norm_wmap.setdefault(nwk, []): norm_wmap[nwk].append(wk)
            if nwk and nwk not in abs_n: abs_n.append(nwk)
            if len(lcons) >= 2: shared_g.append((nids[i], tuple(nids[ci] for ci in lcons)))
    for i, nd in enumerate(nodes):
        if not is_lin(nd) or not _node_selected(nd): continue
        inps, outs, ad = [nm for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None], [nm for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None], getattr(nd, "attrs", None) or {}
        if inps and i not in l_side:
            pi, val = prod_i.get(inps[0]), vmap.get(inps[0])
            if ((pi in rspecs and rspecs[pi][1] == "fwht64") or (val is not None and (bool(getattr(val, "in_hadamard_basis", False)) or getattr(getattr(val, "basis", None), "is_hadamard", False))) or _norm_basis_tag(ad.get("in_basis", ad.get("ortho_wrap", ""))) == "fwht64") and (pr := _egraph_prove_ortho_absorption(has_norm=False, side="in"))[0]:
                add_ws(pr[2]); l_side[i], l_elim[i], l_rule[i] = "in", l_elim.get(i, 0) + 1, pr[1]
        if outs:
            feeds = _norm_basis_tag(ad.get("out_basis", "")) == "fwht64" or any((ci in rspecs and rspecs[ci][1] == "fwht64") or ci in norm_idxs or ((int(getattr(nodes[ci], "kind", -1)) in (nir.MG_OP_ELEMENTWISE, nir.MG_OP_ALLREDUCE, nir.MG_OP_CROSSING_SUM_NORM) or str((getattr(nodes[ci], "attrs", None) or {}).get("op_kind", "")).strip().lower() in ("add", "c0_add", "residual_add", "transfer")) and any(cj in norm_idxs for co in (getattr(nodes[ci], "outputs", ()) or ()) if co is not None for cj in cons_i.get(co, ()))) for ci in cons_i.get(outs[0], ()))
            if feeds and (pr := _egraph_prove_ortho_absorption(has_norm=l_nwk.get(i) is not None, side=(ns := mside(l_side.get(i), "out"))))[0]:
                add_ws(pr[2]); l_side[i], l_elim[i], l_rule[i] = ns, l_elim.get(i, 0) + 1, pr[1]
    eff_e, eff_lm, eff_fn, lm_idx = embed_weight_key, lm_head_weight_key, final_norm_weight_key, None
    def _is_lm_head_node(nd: Any, nid: str) -> bool:
        ad_l = getattr(nd, "attrs", None) or {}
        if bool(ad_l.get("is_lm_head", False)) or str(ad_l.get("role", "")).strip().lower() == "lm_head":
            return True
        wk_c = _wkey(nd)
        if wk_c is not None and (wv := vmap.get(wk_c)) is not None and getattr(wv, "domain", None) == DataDomain.LM_HEAD_PROJ:
            return True
        for onm in getattr(nd, "outputs", ()) or ():
            if onm is not None and (ov := vmap.get(onm)) is not None and getattr(ov, "domain", None) == DataDomain.LM_HEAD_PROJ:
                return True
        return "lm_head" in nid.lower()
    for i, nd in enumerate(nodes):
        ad = getattr(nd, "attrs", None) or {}
        if eff_e is None and (int(getattr(nd, "kind", -1)) == nir.MG_OP_EMBEDDING or str(ad.get("op_kind", "")).strip().lower() == "embedding"): eff_e = _wkey(nd)
        if eff_lm is None and is_lin(nd) and _is_lm_head_node(nd, nids[i]): eff_lm, lm_idx, eff_fn = _wkey(nd), i, eff_fn or l_nwk.get(i)
    specs, rot_w, rot_b = [], ([eff_e] if eff_e else []), []
    rot_ws = set(rot_w)
    for i in sorted(l_side):
        if i != lm_idx and (wk := _wkey(nodes[i])) is not None:
            side, ad, inps = l_side[i], getattr(nodes[i], "attrs", None) or {}, [nm for nm in (getattr(nodes[i], "inputs", ()) or ()) if nm is not None]
            bk = (str(ad["bias_key"]) if isinstance(ad.get("bias_key"), str) else (inps[2] if len(inps) >= 3 else None)) if side in ("out", "both") else None
            specs.append(AbsorbedLinearSpec(nids[i], wk, side, l_nnid.get(i), l_nwk.get(i), bk, nb, l_gid.get(i), l_elim.get(i, 1), l_rule.get(i, "egraph:absorb_fwht64:linear")))
            if wk not in rot_ws: rot_w.append(wk); rot_ws.add(wk)
            if bk: rot_b.append(bk)
    if eff_lm and eff_lm not in rot_ws: rot_w.append(eff_lm)
    hom_e, ref_e = [], []
    for i, nd in enumerate(nodes):
        if not _node_selected(nd): continue
        ad = getattr(nd, "attrs", None) or {}
        opk = str(ad.get("op_kind", "")).strip().lower()
        if int(getattr(nd, "kind", -1)) in coll_k or ad.get("collective") or ad.get("transfer_edge") or opk in _COLL_KIND_ALIASES or opk == "transfer":
            mk = str(ad.get("monoid_kind", ad.get("monoid", "c0_add"))).strip().lower()
            (hom_e.append(nids[i]) if _fold_monoid_is_fwht_homomorphic(ENode("fold_monoid", (), (("monoid_kind", mk),)))[0] else ref_e.append((nids[i], f"non_homomorphic:{mk}")))
    for edge in tile_transfer_edges:
        if sel_set is not None:
            if not sel_set:
                continue
            elidx = getattr(edge, "layer_idx", None)
            if elidx is not None and int(elidx) not in sel_set:
                continue
        ok, reason = _classify_transfer_edge_fwht_homomorphic(edge)
        (hom_e.append(str(getattr(edge, "edge_id", ""))) if ok else ref_e.append((str(getattr(edge, "edge_id", "")), reason)))
    return OrthoAbsorptionPlan(nb, tuple(specs), tuple((k, tuple(v)) for k, v in norm_wmap.items()), tuple(shared_g), tuple(rot_w), tuple(rot_b), tuple(abs_n), eff_e, eff_lm, eff_fn, tuple(cancelled), tuple(hom_e), tuple(ref_e), 2 * len(cancelled) + sum(s.eliminated_runtime_fwhts for s in specs), max(len(norm_idxs), len(specs)), tuple(ws_all))


_FUSIBLE_CONTRACT_OP_KINDS = frozenset({"linear", "gemm", "matmul", "wcodec_linear"})
_FUSIBLE_ACT_OPS = frozenset({"silu", "gelu", "relu", "tanh"})
_FUSIBLE_POINTWISE_OPS = _FUSIBLE_ACT_OPS | frozenset({"softcap", "scale"})
_STRIP_PUBLISH_COLL_KINDS = frozenset({"all_reduce", "allreduce", "reduce_scatter", "reducescatter", "tile_publish", "transfer"})


def _clone_ir_node_for_fusion(nd: Any, nir: Any) -> Any:
    return nir.IRNode(
        int(nd.kind), int(nd.mg_dtype), list(nd.inputs), list(nd.outputs),
        list(nd.u), list(nd.f), nd.crossing_spec, dict(nd.attrs),
        int(nd.region_id), int(nd.branch_id), replace(nd.effects), nd.numerics, nd.cert,
    )


def _is_fusible_contract_node(nd: Any, contract_kinds: frozenset[int]) -> bool:
    ad = getattr(nd, "attrs", None) or {}
    opk = str(ad.get("op_kind", "")).strip().lower()
    if opk in ("linear_dx", "linear_dw", "gate_up_act", "moe"):
        return False
    if int(getattr(nd, "kind", -1)) in contract_kinds or opk in _FUSIBLE_CONTRACT_OP_KINDS or "contract" in ad:
        return True
    tp = ad.get("tile_program")
    return tp is not None and str(getattr(tp, "kind", "")).strip().lower() in ("gemm", "contract")


def _extract_fusible_unary_pointwise(nd: Any, nir: Any) -> tuple[str, float] | None:
    ad = getattr(nd, "attrs", None) or {}
    eff = getattr(nd, "effects", None)
    if eff is not None:
        fence = str(getattr(eff, "fence_scope", "NONE") or "NONE").strip().upper()
        if eff.mutates or eff.collective is not None or fence not in ("", "NONE"):
            return None
    non_none_in = [x for x in (getattr(nd, "inputs", ()) or ()) if x is not None]
    non_none_out = [x for x in (getattr(nd, "outputs", ()) or ()) if x is not None]
    if len(non_none_in) != 1 or len(non_none_out) != 1:
        return None
    opk = str(ad.get("op_kind", "")).strip().lower()
    tp = ad.get("tile_program")
    if (not opk or opk in ("elementwise", "pointwise")) and tp is not None and str(getattr(tp, "kind", "")).strip().lower() == "pointwise":
        opk = str(dict(getattr(tp, "metadata", ())).get("op_kind", "")).strip().lower()
    if (not opk or opk in ("elementwise", "pointwise")) and int(getattr(nd, "kind", -1)) == nir.MG_OP_ELEMENTWISE:
        u: Sequence[Any] = getattr(nd, "u", None) or ()
        sub = int(u[1]) if len(u) > 1 else -1
        opk = {
            nir.MG_EW_SILU: "silu", nir.MG_EW_GELU: "gelu", nir.MG_EW_RELU: "relu",
            nir.MG_EW_TANH: "tanh", nir.MG_EW_SOFTCAP: "softcap", nir.MG_EW_SCALE: "scale",
        }.get(sub, "")
    if opk not in _FUSIBLE_POINTWISE_OPS:
        return None
    f_vals: Sequence[Any] = getattr(nd, "f", None) or ()
    param = 1.0 if opk == "scale" else 0.0
    if opk == "scale":
        if "alpha" in ad or "scale" in ad:
            param = float(ad.get("alpha", ad.get("scale", 1.0)))
        elif f_vals:
            param = float(f_vals[0])
    elif opk == "softcap":
        if "softcap" in ad or "cap" in ad:
            param = float(ad.get("softcap", ad.get("cap", 0.0)))
        elif f_vals:
            param = float(f_vals[0])
    return opk, param


def _is_strip_publish_transfer_node(nd: Any, transfer_kinds: frozenset[int]) -> bool:
    ad = getattr(nd, "attrs", None) or {}
    kind = int(getattr(nd, "kind", -1))
    opk = str(ad.get("op_kind", "")).strip().lower()
    ck = str(ad.get("collective_kind", "") or (ad.get("collective") if isinstance(ad.get("collective"), str) else "")).strip().lower()
    return bool(
        kind in transfer_kinds
        or ad.get("collective")
        or ad.get("transfer_edge")
        or opk in _STRIP_PUBLISH_COLL_KINDS
        or ck in _STRIP_PUBLISH_COLL_KINDS
    )


def fuse_epilogue_and_transfer_ops(
    ir_graph: Any, *, node: NodeArch | None = None, output_names: Sequence[str] | None = None
) -> Any:
    """Algebraic producer-consumer fusion over ``MeshIRGraph``.

    Rule 1 (Contract -> Pointwise Epilogue Absorption): absorbs single-use unary
    pointwise ops (``silu``, ``gelu``, ``relu``, ``tanh``, ``softcap``, ``scale``)
    directly into the producer contraction's epilogue attributes and rewires output.
    Rule 2 (Contract -> TransferEdge Strip-Publish Tagging): tags contractions
    feeding collective/transfer ops for direct strip-publish streaming.
    """
    from . import numerics_ir as nir
    from .contract_ir import MixedTensorDomain, TensorAtom, TensorContract
    from .tile_monoid_ir import TileMonoidProgram

    raw_nodes = list(getattr(ir_graph, "nodes", ()) or ())
    if not raw_nodes:
        return ir_graph
    contract_kinds = frozenset({
        nir.MG_OP_LINEAR, nir.MG_OP_LINEAR_PUBLISH,
        nir.MG_OP_WCODEC_LINEAR, nir.MG_OP_WCODEC_LINEAR_PUBLISH,
    })
    transfer_kinds = frozenset({
        nir.MG_OP_ALLREDUCE, nir.MG_OP_ROUTER_SUBSPACE_ALLREDUCE, nir.MG_OP_EP_RDMA_COMBINE,
    })
    num_rank = {
        nir.NumericsContract.BIT_EXACT: 0,
        nir.NumericsContract.BOUNDED_ROUNDING: 1,
        nir.NumericsContract.TRUTH_RELATIVE_REFINEMENT: 2,
        nir.NumericsContract.APPROX_VARIANT: 3,
    }
    nodes = [_clone_ir_node_for_fusion(nd, nir) for nd in raw_nodes]
    values = {k: replace(v) for k, v in (getattr(ir_graph, "values", {}) or {}).items()}
    meta = dict(getattr(ir_graph, "metadata", {}) or {})
    ledger = getattr(ir_graph, "solver_ledger", None)
    explicit_outs: set[str] = set(str(nm) for nm in (output_names or ()))
    if isinstance(mo := meta.get("output_names"), (list, tuple, set, frozenset)):
        explicit_outs.update(str(nm) for nm in mo)
    for nd in nodes:
        if nd.attrs.get("is_graph_output"):
            explicit_outs.update(nm for nm in nd.inputs if nm is not None)

    n_ep_fused = 0
    dead_vals: set[str] = set()
    dead_to_live_ep: dict[str, str] = {}
    changed = True
    while changed:
        changed = False
        uses: dict[str, list[int]] = {}
        for idx, nd in enumerate(nodes):
            for inp in nd.inputs:
                if inp is not None:
                    uses.setdefault(inp, []).append(idx)
        for pi, p_nd in enumerate(nodes):
            if not _is_fusible_contract_node(p_nd, contract_kinds):
                continue
            p_outs = [o for o in p_nd.outputs if o is not None]
            if len(p_outs) != 1:
                continue
            p_out = p_outs[0]
            if p_out in explicit_outs:
                continue
            if p_out in values and bool(getattr(values[p_out], "is_persistent", False)):
                continue
            cons = uses.get(p_out, [])
            if len(cons) != 1 or cons[0] == pi:
                continue
            ci = cons[0]
            c_nd = nodes[ci]
            pw_info = _extract_fusible_unary_pointwise(c_nd, nir)
            if pw_info is None:
                continue
            pw_op, param = pw_info
            prev_act = str(p_nd.attrs.get("act", p_nd.attrs.get("act_kind", ""))).strip().lower()
            if pw_op in _FUSIBLE_ACT_OPS and prev_act in _FUSIBLE_ACT_OPS and prev_act != pw_op:
                continue
            c_out = next(o for o in c_nd.outputs if o is not None)
            ep_list = [str(e).strip().lower() for e in (p_nd.attrs.get("epilogue_ops", ()) if isinstance(p_nd.attrs.get("epilogue_ops"), (list, tuple)) else ()) if str(e).strip()]
            if pw_op not in ep_list:
                ep_list.append(pw_op)
            p_nd.attrs["epilogue_ops"] = tuple(ep_list)
            if pw_op in _FUSIBLE_ACT_OPS:
                p_nd.attrs["act"] = pw_op
                p_nd.attrs["act_kind"] = pw_op
            elif pw_op == "softcap":
                p_nd.attrs["softcap"] = float(param)
            elif pw_op == "scale":
                new_sc = float(p_nd.attrs.get("alpha", p_nd.attrs.get("scale", 1.0))) * float(param)
                p_nd.attrs["alpha"] = new_sc
                p_nd.attrs["scale"] = new_sc
            # Transduce consumer metadata, effects, numerics contract, and certificate
            if (c_rep := c_nd.attrs.get("coded_out_rep")) is not None:
                p_nd.attrs["coded_out_rep"] = c_rep
            if c_nd.attrs.get("unfolded_diag"):
                p_nd.attrs["unfolded_diag"] = True
            p_eff, c_eff = p_nd.effects, c_nd.effects
            merged_reads = tuple(dict.fromkeys((*p_eff.reads, *(r for r in c_eff.reads if r != p_out))))
            mapped_writes = tuple(c_out if w == p_out else w for w in p_eff.writes)
            merged_writes = tuple(dict.fromkeys((*mapped_writes, *c_eff.writes)))
            merged_muts = tuple(dict.fromkeys((*p_eff.mutates, *c_eff.mutates)))
            merged_fence = p_eff.fence_scope if str(p_eff.fence_scope or "NONE").strip().upper() not in ("", "NONE") else c_eff.fence_scope
            merged_coll = p_eff.collective if p_eff.collective is not None else c_eff.collective
            merged_eng = p_eff.engine if str(p_eff.engine or "default").strip().lower() not in ("", "default") else c_eff.engine
            p_nd.effects = replace(
                p_eff,
                reads=merged_reads,
                writes=merged_writes,
                mutates=merged_muts,
                fence_scope=merged_fence,
                collective=merged_coll,
                engine=merged_eng,
            )
            if num_rank.get(c_nd.numerics, 0) > num_rank.get(p_nd.numerics, 0):
                p_nd.numerics = c_nd.numerics
            if c_nd.cert is not None:
                if p_nd.cert is None:
                    p_nd.cert = c_nd.cert
                else:
                    p_nd.cert = replace(
                        p_nd.cert,
                        witnesses=tuple(dict.fromkeys((*p_nd.cert.witnesses, *c_nd.cert.witnesses))),
                        uniform_barrier_ok=bool(p_nd.cert.uniform_barrier_ok and c_nd.cert.uniform_barrier_ok),
                        p2p_sync_cert=p_nd.cert.p2p_sync_cert or c_nd.cert.p2p_sync_cert,
                        alignment_ok=bool(p_nd.cert.alignment_ok and c_nd.cert.alignment_ok),
                        workspace_scope_id=p_nd.cert.workspace_scope_id or c_nd.cert.workspace_scope_id,
                    )
            if isinstance(ec := p_nd.attrs.get("contract"), TensorContract):
                new_ep = replace(
                    ec.epilogue,
                    act=str(p_nd.attrs.get("act", ec.epilogue.act)),
                    softcap=float(p_nd.attrs.get("softcap", ec.epilogue.softcap)),
                    scale=float(p_nd.attrs.get("scale", ec.epilogue.scale)),
                )
                p_nd.attrs["contract"] = replace(ec, epilogue=new_ep)
            p_nd.attrs.pop("tile_plan", None)
            if isinstance(tp := p_nd.attrs.get("tile_program"), TileMonoidProgram):
                ep_d = dict(tp.epilogue.params)
                ep_d["act"] = str(p_nd.attrs.get("act", ep_d.get("act", "")))
                ep_d["softcap"] = float(p_nd.attrs.get("softcap", ep_d.get("softcap", 0.0)))
                ep_d["alpha"] = float(p_nd.attrs.get("alpha", ep_d.get("alpha", 1.0)))
                ep_d["epilogue_ops"] = tuple(ep_list)
                md_d = dict(tp.metadata)
                md_d["epilogue_op_kinds"] = tuple(ep_list)
                md_d.pop("tile_plan", None)
                new_out_type = tp.epilogue.out_type
                c_tp = c_nd.attrs.get("tile_program")
                if isinstance(c_tp, TileMonoidProgram) and c_tp.epilogue.out_type is not None:
                    new_out_type = c_tp.epilogue.out_type
                elif new_out_type is not None and c_out in values:
                    cv = values[c_out]
                    c_atom = TensorAtom.FP32 if int(cv.mg_dtype) == nir.MG_DTYPE_F32 else TensorAtom.BF16
                    if isinstance(getattr(cv, "mixed_domain", None), MixedTensorDomain):
                        new_dom = cv.mixed_domain
                    else:
                        c_basis = "fwht64" if bool(getattr(cv, "in_hadamard_basis", False)) else "id"
                        new_dom = MixedTensorDomain.uniform(max(1, int(tp.n)), c_atom, basis=c_basis)
                    new_eb = 4 if new_dom.primary_atom == TensorAtom.FP32 else 2
                    new_out_type = replace(
                        new_out_type,
                        domain=new_dom,
                        layout=replace(new_out_type.layout, elem_bytes=new_eb),
                    )
                p_nd.attrs["tile_program"] = replace(
                    tp,
                    epilogue=replace(tp.epilogue, params=tuple(ep_d.items()), out_type=new_out_type),
                    metadata=tuple(md_d.items()),
                    pareto_frontier=(),
                    selected_plan=None,
                )
            p_nd.outputs = [c_out if o == p_out else o for o in p_nd.outputs]
            nodes.pop(ci)
            dead_vals.add(p_out)
            dead_to_live_ep[p_out] = c_out
            n_ep_fused += 1
            changed = True
            break

    # Rule 2: Contract -> TransferEdge strip-publish tagging
    uses_after: dict[str, list[int]] = {}
    for idx, nd in enumerate(nodes):
        for inp in nd.inputs:
            if inp is not None:
                uses_after.setdefault(inp, []).append(idx)
    is_apple = (
        str(getattr(node, "backend", "")).strip().lower() in ("apple_metal", "metal", "apple_air", "as5_metal4")
        or str(getattr(node, "sku_id", "")).strip().lower().startswith(("m4", "m5", "m6", "apple", "as5"))
    ) if node is not None else None
    n_tx_tagged = 0
    for pi, p_nd in enumerate(nodes):
        if not _is_fusible_contract_node(p_nd, contract_kinds):
            continue
        p_outs = [o for o in p_nd.outputs if o is not None]
        if not p_outs:
            continue
        for ti in uses_after.get(p_outs[0], ()):
            if ti != pi and _is_strip_publish_transfer_node(nodes[ti], transfer_kinds):
                if (is_apple is None or is_apple) and "direct_ring_publish" not in p_nd.attrs:
                    p_nd.attrs["direct_ring_publish"] = True
                if (is_apple is None or not is_apple) and not str(p_nd.attrs.get("transfer_mode", "") or "").strip():
                    p_nd.attrs["transfer_mode"] = "signal_vc"
                p_nd.attrs["strip_publish_target"] = _ir_node_id(nodes[ti], ti)
                n_tx_tagged += 1
                break

    if dead_vals:
        live = {nm for nd in nodes for nm in (*nd.inputs, *nd.outputs) if nm is not None}
        truly_dead_ep = dead_vals - live
        def _resolve_ep_tgt(nm: str) -> str:
            cur, seen = nm, set()
            while cur in dead_to_live_ep and cur not in seen:
                seen.add(cur)
                cur = dead_to_live_ep[cur]
            return cur
        ep_remap = {dv: _resolve_ep_tgt(dv) for dv in truly_dead_ep}
        for dv in truly_dead_ep:
            values.pop(dv, None)
        ledger = _remap_dead_ledger_keys(ledger, ep_remap, reason="fuse_epilogue_and_transfer_ops")
    pass_log = list(getattr(ir_graph, "pass_log", ()) or ())
    if n_ep_fused > 0 or n_tx_tagged > 0:
        pass_log.append(f"fuse_epilogue_and_transfer_ops(epilogue_fusions={n_ep_fused},transfer_tags={n_tx_tagged})")
        meta["algebraic_fusion"] = {"epilogue_fusions": n_ep_fused, "transfer_tags": n_tx_tagged}
    return ir_graph.derive(
        nodes=nodes,
        values=values,
        pass_log=pass_log,
        metadata=meta,
        solver_ledger=ledger,
        pass_name="fuse_epilogue_and_transfer_ops",
    )


__all__ = [
    "AbsorbedLinearSpec", "DEFAULT_EGRAPH_RULE_GROUPS", "EGraph", "EGraphCanonicalizationReport",
    "ENode", "ErrorBudget", "ErrorCertificate", "ExtractedExpr", "FabricCodecCostModel",
    "OrthoAbsorptionPlan", "PassCommuteQuantBeforeDispatch", "RewriteResult", "WitnessTier",
    "_fold_monoid_is_diag_gauge_homomorphic", "_fold_monoid_is_fwht_homomorphic",
    "adjoint_op", "canonicalize_graph_via_egraph", "certificate_for_witnesses",
    "decide_quant_commutation_via_egraph", "fuse_epilogue_and_transfer_ops",
    "plan_ortho_weight_absorption", "run_weak_bisim_rewrites",
]
