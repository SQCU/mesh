# SPDX-License-Identifier: Apache-2.0
"""E-Graph Equality Saturation, Tier-1 Weak-Bisim Rewrites, and Epilogue Fusion."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any

from .algebra import (
    RMS_SQ_SUM_COMBINE_IR, ContractOp, FrameCastOp, IndexMapOp, PointwiseOp, RowFoldOp,
    ScalarBinary, ScalarConst, ScalarExpr, ScalarUnary, ScalarVar, TileOp, TransferOp,
    scalar_expr_from_op, scalar_expr_subst, scalar_expr_unary_activation, scalar_expr_vars, tile_op_label,
)
from .basis_gauge_types import (
    FWHT64_FRAME, IDENTITY_BASIS_TYPE, AlgebraicFrame, BasisGaugeTypeError,
    CollectiveAxisPayload, DiagGauge, DiagonalGaugePayload, ENodePayload,
    ErrorBudget, ErrorCertificate, FoldMonoidPayload, GenericENodePayload,
    OrthoBasisPayload, WitnessTier, check_monoid_fold, parse_enode_payload,
)
from .codec_algebra import (
    ATOM_WIRE_BF16, RAD_FWHT64_BASIS, CodecExpr, DiagonalGauge, EquivalenceWitness,
    OrthoWrap, can_absorb_ortho_into_weight, effective_bpe,
    evaluate_operator_moments, is_homomorphic_for_monoid, is_ortho_invariant_op,
)
from .hardware_model import ClusterGraph, NodeArch, TransportProfile, extract_fabric_link_envelope
from .numerics_ir import COLLECTIVE_ALIASES as _COLLECTIVE_ALIASES

DEFAULT_EGRAPH_RULE_GROUPS: frozenset[str] = frozenset({"weak_bisim", "collective_monoid", "ortho_hadamard", "adjoint", "rope_so2", "diag_gauge", "quant_gather_layout", "cut_vs_replicate", "factor_commute"})
_ADJOINT_OP_MAP: dict[str, str] = {"fwht64": "fwht64", "fwht": "fwht", "ifwht64": "ifwht64", "inv_fwht": "inv_fwht", "rope": "rope_inv", "rope_inv": "rope", "diag_gauge": "diag_gauge", "diag_gauge_inv": "diag_gauge_inv", "allgather": "reducescatter_sum", "reducescatter_sum": "allgather", "broadcast": "allreduce_sum", "allreduce_sum": "allreduce_sum", "allreduce": "allreduce", "alltoall": "alltoall_t", "alltoall_t": "alltoall", "affine_scan_fwd": "affine_scan_rev", "affine_scan_rev": "affine_scan_fwd", "online_softmax_cp": "c0_sum_dq_rs_dkv"}
_REV_ADJOINT_1ARY_MAP: dict[str, str] = {k: v for k, v in _ADJOINT_OP_MAP.items() if k in ("reducescatter_sum", "allgather", "allreduce_sum", "alltoall_t", "alltoall", "affine_scan_rev", "affine_scan_fwd", "fwht64", "rope_inv", "rope", "diag_gauge", "diag_gauge_inv")}
_FWHT_OPS = frozenset({"fwht64", "ifwht64", "fwht", "inv_fwht"})
_COLLECTIVE_OPS = frozenset({"allreduce_sum", "allreduce", "reducescatter_sum", "reducescatter", "allgather", "broadcast", "alltoall", "alltoall_t", "ep_dispatch", "affine_scan_fwd", "affine_scan_rev", "online_softmax_cp", "c0_sum_dq_rs_dkv"})
_QUANT_CODEC_OPS = frozenset({"quant", "quant_nvfp4", "codec", "wire_encode", "wire_codec"})
_NON_LEAF_OPS = _COLLECTIVE_OPS | _FWHT_OPS | _QUANT_CODEC_OPS | frozenset({"compose", "adjoint", "fold_monoid", "linear", "matmul", "rope", "rope_inv", "diag_gauge", "diag_gauge_inv"})
_EXTRA_LOCAL_DRAM_OPS = frozenset({"add", "dot_rel_rope", "linear_layout", "rope_inv", "diag_gauge", "diag_gauge_inv", "gather", "t"})
_DEFAULT_OP_COSTS: dict[str, float] = {"allreduce": 100.0, "allreduce_sum": 100.0, "allgather": 60.0, "reducescatter_sum": 60.0, "ep_dispatch": 80.0, "gather": 8.0, "fused_gather_res_norm": 5.0, "seq_barrier": 50.0, "par": 0.5, "fwht": 12.0, "inv_fwht": 12.0, "fwht64": 12.0, "ifwht64": 12.0, "absorb_fwht64": 0.1, "rope": 6.0, "rope_inv": 6.0, "dot": 2.0, "dot_qk": 2.0, "dot_rel_rope": 2.0, "diag_gauge": 6.0, "diag_gauge_inv": 6.0, "absorb_diag_gauge": 0.1, "absorb_diag_gauge_inv": 0.1, "transpose": 6.0, "t": 6.0, "contract": 1.0, "linear": 1.0, "linear_layout": 1.0, "matmul": 1.0, "gemm": 1.0, "rms_norm": 4.0, "rmsnorm": 4.0, "l2_norm": 4.0, "l2norm": 4.0, "lifted_norm": 4.0, "inv_norm": 2.0, "scale_factor": 2.0, "sharded_subgraph": 10.0, "replicated_subgraph": 25.0, "quant": 8.0, "quant_nvfp4": 8.0, "softcap": 4.0, "add": 2.0, "adjoint": 500.0, "compose": 0.1}
_UNARY_CANCEL_RULES: dict[tuple[str, str], tuple[str, str, bool]] = {("inv_fwht", "fwht"): ("weak_bisim", "egraph:cancel_fwht", False), ("fwht", "inv_fwht"): ("weak_bisim", "egraph:cancel_fwht", False), ("absorb_fwht64", "absorb_fwht64"): ("ortho_hadamard", "egraph:absorb_fwht64_involution", True), ("rope_inv", "rope"): ("rope_so2", "egraph:cancel_rope", False), ("rope", "rope_inv"): ("rope_so2", "egraph:cancel_rope_inv", False), ("diag_gauge_inv", "diag_gauge"): ("diag_gauge", "egraph:cancel_diag_gauge", False), ("diag_gauge", "diag_gauge_inv"): ("diag_gauge", "egraph:cancel_diag_gauge", False), ("absorb_diag_gauge", "absorb_diag_gauge_inv"): ("diag_gauge", "egraph:cancel_absorb_diag_gauge", True), ("absorb_diag_gauge_inv", "absorb_diag_gauge"): ("diag_gauge", "egraph:cancel_absorb_diag_gauge", True)}
_UNARY_COMMUTE_RULES: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("softcap", "allgather"): (("weak_bisim", "egraph:commute_softcap"),), ("allgather", "softcap"): (("collective_monoid", "egraph:commute_ag_softcap"),),
    ("quant_nvfp4", "ep_dispatch"): (("weak_bisim", "egraph:commute_quant"), ("quant_gather_layout", "egraph:commute_quant_ep_dispatch")),
    ("quant", "ep_dispatch"): (("quant_gather_layout", "egraph:commute_quant_ep_dispatch"),),
    **{(a, q): (("collective_monoid", "egraph:commute_ag_quant"), ("quant_gather_layout", "egraph:uncommute_quant_gather")) for a in ("allgather",) for q in ("quant", "quant_nvfp4")},
    **{(q, "allgather"): (("collective_monoid", "egraph:commute_quant_ag"), ("quant_gather_layout", "egraph:commute_quant_gather")) for q in ("quant", "quant_nvfp4")},
    **{(q, "gather"): (("quant_gather_layout", "egraph:commute_quant_gather"),) for q in ("quant", "quant_nvfp4")},
    **{(d, q): (("quant_gather_layout", "egraph:uncommute_quant_ep_dispatch" if d == "ep_dispatch" else "egraph:uncommute_quant_gather"),) for d in ("ep_dispatch", "gather") for q in ("quant", "quant_nvfp4")},
}
_COLL_KIND_ALIASES: dict[str, str] = {k: v[0] for k, v in _COLLECTIVE_ALIASES.items()}


def certificate_for_witnesses(witnesses: Sequence[EquivalenceWitness]) -> ErrorCertificate:
    tmap = {"exact": WitnessTier.EXACT, "weak_bisim": WitnessTier.WEAK_BISIM, "rate_distortion": WitnessTier.RATE_DISTORTION}
    cert = ErrorCertificate.identity()
    for w in witnesses:
        rmse = 0.0 if w.achieved_snr_db >= 100.0 else 10.0 ** (-max(0.0, float(w.achieved_snr_db)) / 20.0)
        cert = cert.compose(ErrorCertificate(max(0.0, float(w.eps_kl)), rmse, tmap.get(w.kind, WitnessTier.EMPIRICAL), 32, (w.rule,)))
    return cert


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
    if p1 == p2:
        return True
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
    oe: CodecExpr = re if isinstance(re, OrthoWrap) else OrthoWrap(RAD_FWHT64_BASIS, re if re is not None else ATOM_WIRE_BF16)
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
    tile_op: TileOp | None = None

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


@dataclass(frozen=True)
class FabricCodecCostModel:
    """Physical fabric + codec + Lyapunov/KL cost model for ``EGraph`` extraction."""

    fabric: Any = None
    logical_bytes: float = 1024.0 * 1024.0
    codec_exprs: Mapping[str, CodecExpr] = field(default_factory=dict)
    max_kl_budget: float | None = None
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
        if self.default_dram_bw_gbs is not None and self.default_launch_us is not None: return (max(1.0, float(self.default_dram_bw_gbs)), float(self.default_launch_us))
        raise ValueError("FabricCodecCostModel requires explicit node_arch, fabric with node_arches, or (default_dram_bw_gbs, default_launch_us)")

    def _fabric_link_stats(self, fab: Any) -> tuple[float, float, int]:
        env = extract_fabric_link_envelope(
            fabric=fab,
            transport_profile=self.transport_profile,
            default_world_size=self.default_world_size,
            fallback_bw_gbs=self.default_bw_gbs,
            fallback_alpha_us=self.default_alpha_us,
            context="FabricCodecCostModel",
        )
        return (env.bw_gbs, env.latency_us, env.world_size)

    def fabric_params(self, axis: str | None = None) -> tuple[float, float, int, float, float]:
        _ = axis
        env = extract_fabric_link_envelope(
            cluster=self.fabric if isinstance(self.fabric, ClusterGraph) else None,
            fabric=None if isinstance(self.fabric, ClusterGraph) else self.fabric,
            transport_profile=self.transport_profile,
            node=self.node_arch,
            default_world_size=self.default_world_size,
            link_bw_hint_gbs=self.default_bw_gbs,
            fallback_bw_gbs=self.default_bw_gbs,
            fallback_alpha_us=self.default_alpha_us,
            context="FabricCodecCostModel",
        )
        if isinstance(self.fabric, ClusterGraph):
            fab_arches: Sequence[NodeArch] = tuple(a for _, a in self.fabric.nodes)
        elif self.fabric is not None and isinstance(fam := getattr(self.fabric, "node_arches", None), Mapping):
            fab_arches = tuple(fam.values())
        else:
            fab_arches = ()
        return (env.bw_gbs, env.latency_us, env.world_size, *self._resolve_node_dram_and_launch(fab_arches))

    def evaluate_codec(self, expr: CodecExpr) -> tuple[float, float, bool]:
        mom = evaluate_operator_moments(expr)
        mse = mom.rel_mse(depth_L=self.depth_L)
        return (effective_bpe(expr), mse, mom.lyapunov_stable(self.max_lyapunov_shift) and (self.max_kl_budget is None or mse <= float(self.max_kl_budget)))

    def resolve_codec_expr(self, nd: ENode, child_nodes: Sequence[ENode] = ()) -> tuple[CodecExpr | None, bool]:
        pd = _payload_to_dict(nd.payload)
        if pd.get("codec_expr") is not None and not isinstance(pd["codec_expr"], str): return (pd["codec_expr"], False)
        for k in (pd.get("codec"), pd.get("wire_codec"), nd.op, "nvfp4" if nd.op == "quant_nvfp4" else None):
            if isinstance(k, str) and k in self.codec_exprs: return (self.codec_exprs[k], False)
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
        elif op in _QUANT_CODEC_OPS: bpe = float(pd.get("bpe", 4.5 if op == "quant_nvfp4" else 8.0))
        elif op in _COLLECTIVE_OPS:
            qc = next((c for c in child_nodes if c.op in _QUANT_CODEC_OPS), None)
            bpe = float(_payload_to_dict(qc.payload).get("bpe", 4.5 if qc.op == "quant_nvfp4" else 8.0)) if qc else float(pd.get("unquant_bpe", pd.get("bpe", 16.0)))
        tk = float(max(1, int(pd.get("top_k", 1)))) if op == "ep_dispatch" else (float(max(1, int(_payload_to_dict(dc.payload).get("top_k", 1)))) if (op in _QUANT_CODEC_OPS and (dc := next((c for c in child_nodes if c.op == "ep_dispatch"), None))) else 1.0)
        eff_b, wire_b, dram_2x = n_b * tk, n_b * tk * (bpe / 16.0), lu + (2.0 * n_b / (dbw * 1e9)) * 1e6
        no_enc = bpe >= 16.0 or inh or bool(pd.get("skip_fwht", False)) or any(c.op in _FWHT_OPS for c in child_nodes)
        hop_s, wire_s = float(max(1, p - 1)) * alpha, (rf * wire_b / (bw * 1e9)) * 1e6
        if op in ("allreduce_sum", "allreduce"): return 2.0 * (hop_s + wire_s) + (0.0 if no_enc else dram_2x) + kl_pen
        if op in ("reducescatter_sum", "reducescatter", "allgather", "alltoall", "alltoall_t", "ep_dispatch"): return hop_s + wire_s + (0.0 if (no_enc or any(c.op in _QUANT_CODEC_OPS for c in child_nodes)) else dram_2x) + kl_pen
        if op == "broadcast": return float(max(1, math.ceil(math.log2(max(2, p))))) * alpha + (wire_b / (bw * 1e9)) * 1e6 + (0.0 if no_enc else dram_2x) + kl_pen
        if op in ("affine_scan_fwd", "affine_scan_rev", "online_softmax_cp", "c0_sum_dq_rs_dkv"): return (float(2 * max(1, math.ceil(math.log2(max(2, p))))) * alpha if op.startswith("affine_") else hop_s) + wire_s + kl_pen
        if op in _QUANT_CODEC_OPS: return lu + ((eff_b + wire_b) / (dbw * 1e9)) * 1e6 + kl_pen
        if op == "sharded_subgraph":
            sb, cu = float(pd.get("state_bytes", n_b)), float(pd.get("compute_us", 0.0))
            return lu + ((sb / float(p)) / (dbw * 1e9)) * 1e6 + (cu / float(p))
        if op == "replicated_subgraph":
            sb, cu = float(pd.get("state_bytes", n_b)), float(pd.get("compute_us", 0.0))
            return lu + (sb / (dbw * 1e9)) * 1e6 + cu
        if op == "inv_norm": return lu + (n_b / (dbw * 1e9)) * 1e6
        if op == "scale_factor":
            return 0.05 if (len(child_nodes) >= 2 and isinstance(child_nodes[1].tile_op, ContractOp)) else dram_2x
        if op in _FWHT_OPS or op in _EXTRA_LOCAL_DRAM_OPS or isinstance(nd.tile_op, (ContractOp, RowFoldOp, IndexMapOp, FrameCastOp)): return dram_2x
        if op in ("absorb_diag_gauge", "absorb_diag_gauge_inv"):
            fdr = float(pd.get("fold_distortion_ratio", 1.0))
            if fdr > 1.001:
                base_eps = float(pd.get("base_quant_mse", 0.005))
                t_eff = max(float(self.temperature), 0.05)
                fold_kl = 14.0 * max(0.0, fdr - 1.0) * base_eps / (2.0 * t_eff * t_eff)
                if self.max_kl_budget is not None and fold_kl > float(self.max_kl_budget): return math.inf
                return 0.05 + self.kl_penalty_weight * fold_kl
            return 0.05
        if op in ("absorb_fwht64", "compose"): return 0.05
        if op == "fold_monoid": return lu + (3.0 * n_b / (dbw * 1e9)) * 1e6 + kl_pen
        if op == "fused_gather_res_norm": return (hop_s + wire_s if pd.get("collective") == "allgather" else 0.0) + lu + (2.5 * n_b / (dbw * 1e9)) * 1e6 + kl_pen
        if op == "seq_barrier": return 4.0 * alpha
        if op == "par": return 0.1
        if op == "adjoint": return 0.1 if (child_nodes and all(not c.children and c.op not in _NON_LEAF_OPS for c in child_nodes)) else 500.0 + alpha
        if op == "softcap": return (lu + (2.0 * n_b * float(p) / (dbw * 1e9)) * 1e6) if (any(c.op == "allgather" for c in child_nodes) and p > 1) else dram_2x
        return 0.0 if not nd.children else lu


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

    def _canon(self, node: ENode) -> ENode: return ENode(node.op, tuple(self.find(c) for c in node.children), node.payload, node.tile_op)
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
        res: list[tuple[list[tuple[str, Any]], int]] = []
        for nd in self._cls(cid):
            if len(nd.children) == 1 and adjoint_op(nd.op) is not None:
                sub = self._collect_adjoint_spines(nd.children[0], max_depth - 1, nv)
                res.extend(([(nd.op, nd.payload), *sp], b) for sp, b in sub) if sub else res.append(([(nd.op, nd.payload)], nd.children[0]))
        return res

    def saturate_weak_bisim(self, *, max_iters: int = 8, max_nodes: int = 10000) -> int:
        en = {g: True for g in DEFAULT_EGRAPH_RULE_GROUPS}
        iters = 0
        for iters in range(1, max_iters + 1):
            pending: list[tuple[int, ENode, str]] = []
            for cid in list(self._classes):
                if self.find(cid) != cid: continue
                for nd in list(self._classes[cid]):
                    op, ch, pay = nd.op, nd.children, nd.payload
                    c0 = self._cls(ch[0]) if len(ch) >= 1 else ()
                    c1 = self._cls(ch[1]) if len(ch) >= 2 else ()
                    if len(ch) == 1:
                        for c in c0:
                            if len(c.children) != 1: continue
                            if (sp := _UNARY_CANCEL_RULES.get((op, c.op))) is not None and en[sp[0]] and (pay == c.payload):
                                pending.append((cid, ENode("id", (c.children[0],)), sp[1]))
                            pending.extend((cid, ENode(c.op, (self.add(ENode(op, (c.children[0],), pay)),), c.payload), rn) for grp, rn in _UNARY_COMMUTE_RULES.get((op, c.op), ()) if en[grp])
                    if op == "add" and len(ch) == 2:
                        for ar_op, grp, rname in (("allreduce", "weak_bisim", "egraph:coalesce_ar"), ("allreduce_sum", "collective_monoid", "egraph:coalesce_ar_sum")):
                            if en[grp]: pending.extend((cid, ENode(ar_op, (self.add(ENode("add", (na.children[0], nb.children[0]), pay if ar_op == "allreduce_sum" else ())),), na.payload), rname) for na in c0 if na.op == ar_op and len(na.children) == 1 for nb in c1 if nb.op == ar_op and len(nb.children) == 1 and na.payload == nb.payload)
                    if en["weak_bisim"] and op == "seq_barrier" and len(ch) == 2 and _payload_to_dict(pay).get("disjoint_extents") is True:
                        pending.append((cid, ENode("par", ch), "egraph:elim_spurious_barrier"))
                    if en["collective_monoid"] and len(ch) == 1:
                        if op == "allreduce_sum":
                            pending.append((cid, ENode("allgather", (self.add(ENode("reducescatter_sum", ch, pay)),), pay), "egraph:factor_ar_to_ag_rs"))
                            pending.extend((cid, ENode("add", (self.add(ENode("allreduce_sum", (c.children[0],), pay)), self.add(ENode("allreduce_sum", (c.children[1],), pay))), c.payload), "egraph:distribute_ar_sum") for c in c0 if c.op == "add" and len(c.children) == 2)
                        elif op == "allgather": pending.extend((cid, ENode("allreduce_sum", c.children, pay), "egraph:fuse_ag_rs_to_ar") for c in c0 if c.op == "reducescatter_sum" and len(c.children) == 1 and _same_collective_group(pay, c.payload) and pay == c.payload)
                        elif op == "reducescatter_sum": pending.extend((cid, ENode("id", (c.children[0],)), "egraph:cancel_rs_ag") for c in c0 if c.op == "allgather" and len(c.children) == 1 and _same_collective_group(pay, c.payload))
                    if en["ortho_hadamard"]:
                        if op in ("fwht64", "ifwht64") and len(ch) == 1:
                            ax = _payload_to_dict(pay).get("axis")
                            for c in c0:
                                if c.op in ("fwht64", "ifwht64") and len(c.children) == 1 and (pay == c.payload or (ax is not None and ax == _payload_to_dict(c.payload).get("axis") and _payload_to_dict(pay).get("walsh_row") == _payload_to_dict(c.payload).get("walsh_row") and _payload_to_dict(pay).get("rad_sign_mask") == _payload_to_dict(c.payload).get("rad_sign_mask"))): pending.append((cid, ENode("id", (c.children[0],)), "egraph:fwht64_involution"))
                                elif can_absorb_ortho_into_weight(c.tile_op) and len(c.children) == 2 and not any(wn.op == "absorb_fwht64" and _payload_to_dict(wn.payload).get("side") == "out" for wn in self._cls(c.children[0])): pending.append((cid, ENode(c.op, (self.add(ENode("absorb_fwht64", (self.find(c.children[0]),), (("side", "out"),))), c.children[1]), c.payload, c.tile_op), f"egraph:absorb_fwht64_out:{c.op}"))
                        if is_ortho_invariant_op(nd.tile_op):
                            if len(ch) == 1: pending.extend((cid, ENode(op, (c.children[0],), pay, nd.tile_op), f"egraph:ortho_invariant:{op}") for c in c0 if c.op in _FWHT_OPS and len(c.children) == 1)
                            elif len(ch) == 2: pending.extend((cid, ENode(op, (ca.children[0], cb.children[0]), pay, nd.tile_op), f"egraph:ortho_invariant:{op}") for ca in c0 if ca.op in _FWHT_OPS and len(ca.children) == 1 for cb in c1 if cb.op == ca.op and len(cb.children) == 1 and ca.payload == cb.payload)
                        if can_absorb_ortho_into_weight(nd.tile_op) and len(ch) == 2:
                            wa, xr = [n for n in c0 if n.op == "absorb_fwht64" and len(n.children) == 1], [n for n in c1 if n.op in ("fwht64", "ifwht64") and len(n.children) == 1]
                            pending.extend((cid, ENode(op, (wn.children[0], xn.children[0]), pay, nd.tile_op), f"egraph:unabsorb_fwht64:{op}") for wn in wa for xn in xr if wn.payload == xn.payload)
                            if not (wa and xr): pending.append((cid, ENode(op, (self.add(ENode("absorb_fwht64", (self.find(ch[0]),))), self.add(ENode("fwht64", (self.find(ch[1]),)))), pay, nd.tile_op), f"egraph:absorb_fwht64:{op}"))
                        if op == "fold_monoid" and len(ch) == 1 and not _payload_to_dict(pay).get("skip_fwht", False) and (hm_f := _fold_monoid_is_fwht_homomorphic(nd))[0]:
                            lp = tuple(sorted({**_payload_to_dict(pay), "skip_fwht": True}.items()))
                            pending.extend((cid, ENode(c.op, (self.add(ENode("fold_monoid", (c.children[0],), lp)),), c.payload, c.tile_op), f"egraph:homomorphic_skip_fwht:{hm_f[1]}") for c in c0 if c.op in ("ifwht64", "fwht64", "inv_fwht") and len(c.children) == 1)
                        if op in _COLLECTIVE_OPS and len(ch) == 1 and not _payload_to_dict(pay).get("skip_fwht", False) and any(can_absorb_ortho_into_weight(c.tile_op) and len(c.children) == 2 and any(wn.op == "absorb_fwht64" for wn in self._cls(c.children[0])) for c in c0):
                            pending.append((cid, ENode(op, ch, tuple(sorted({**_payload_to_dict(pay), "skip_fwht": True}.items()))), f"egraph:skip_encode_fwht:{op}"))
                        if op in ("ifwht64", "fwht64", "inv_fwht") and len(ch) == 1:
                            for fnd in c0:
                                if fnd.op == "fold_monoid" and fnd.children and (hm := _fold_monoid_is_fwht_homomorphic(fnd))[0]:
                                    unw = [next((cn.children[0] for cn in self._cls(fc) if cn.op in ("fwht64", "ifwht64", "fwht") and len(cn.children) == 1 and (cn.payload == pay or not cn.payload)), None) for fc in fnd.children]
                                    if all(u is not None for u in unw): pending.append((cid, ENode("fold_monoid", tuple(u for u in unw if u is not None), fnd.payload), f"egraph:homomorphic_fwht_cancel:{hm[1]}"))
                    if en["adjoint"] and len(ch) == 1:
                        if op == "adjoint":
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
                        elif op in _REV_ADJOINT_1ARY_MAP and not (op == "allreduce_sum" and any(n.op == "adjoint" and len(n.children) == 1 and any(b.op == "broadcast" for b in self._cls(n.children[0])) for n in self._cls(cid))):
                            orig = _REV_ADJOINT_1ARY_MAP[op]
                            pending.extend((cid, ENode("adjoint", (self.add(ENode(orig, (c.children[0],), pay)),)), f"egraph:adjoint_pull_{op}_to_{orig}") for c in c0 if c.op == "adjoint" and len(c.children) == 1 and not any(len(x.children) == 1 and adjoint_op(x.op) is not None for x in self._cls(c.children[0])))
                    if en["rope_so2"]:
                        if isinstance(nd.tile_op, RowFoldOp) and nd.tile_op.is_euclidean_norm and len(ch) == 1: pending.extend((cid, ENode(op, (c.children[0],), pay, nd.tile_op), f"egraph:rope_invariant:{op}") for c in c0 if c.op in ("rope", "rope_inv") and len(c.children) == 1)
                        elif op in ("dot", "dot_qk", "qk_dot") and len(ch) == 2: pending.extend((cid, ENode("dot_rel_rope", (cq.children[0], ck.children[0]), pay), "egraph:rope_rel_dot") for cq in c0 if cq.op == "rope" and len(cq.children) == 1 for ck in c1 if ck.op == "rope" and len(ck.children) == 1)
                        elif op == "adjoint" and len(ch) == 1: pending.extend((cid, ENode("rope_inv" if c.op == "rope" else "rope", (self.add(ENode("adjoint", (c.children[0],))),), c.payload), f"egraph:adjoint_{c.op}_to_{'rope_inv' if c.op == 'rope' else 'rope'}") for c in c0 if c.op in ("rope", "rope_inv") and len(c.children) == 1)
                    if en["diag_gauge"]:
                        if can_absorb_ortho_into_weight(nd.tile_op) and len(ch) == 2:
                            wc, xc = self.find(ch[0]), self.find(ch[1])
                            if not any(w.op in ("absorb_diag_gauge", "absorb_diag_gauge_inv") for w in c0): pending.extend((cid, ENode(op, (self.add(ENode("absorb_diag_gauge" if x.op == "diag_gauge_inv" else "absorb_diag_gauge_inv", (wc,), x.payload)), x.children[0]), pay, nd.tile_op), f"egraph:{'absorb_diag_gauge' if x.op == 'diag_gauge_inv' else 'absorb_diag_gauge_inv'}:{op}") for x in c1 if x.op in ("diag_gauge", "diag_gauge_inv") and len(x.children) == 1)
                            if not any(x.op in ("diag_gauge", "diag_gauge_inv") for x in c1): pending.extend((cid, ENode(op, (w.children[0], self.add(ENode("diag_gauge_inv" if w.op == "absorb_diag_gauge" else "diag_gauge", (xc,), w.payload))), pay, nd.tile_op), f"egraph:un{w.op}:{op}") for w in c0 if w.op in ("absorb_diag_gauge", "absorb_diag_gauge_inv") and len(w.children) == 1)
                        if op in ("dot", "dot_qk", "qk_dot", "softmax_qk") and len(ch) == 2: pending.extend((cid, ENode(op, (ca.children[0], cb.children[0]), pay), f"egraph:diag_gauge_qk_cancel:{op}") for ca in c0 if ca.op in ("diag_gauge", "diag_gauge_inv") and len(ca.children) == 1 for cb in c1 if cb.op == ("diag_gauge_inv" if ca.op == "diag_gauge" else "diag_gauge") and len(cb.children) == 1 and (ca.payload == cb.payload))
                        if op in ("diag_gauge_inv", "diag_gauge") and len(ch) == 1:
                            idg = "diag_gauge" if op == "diag_gauge_inv" else "diag_gauge_inv"
                            for fnd in c0:
                                if fnd.op == "fold_monoid" and fnd.children and (hm := _fold_monoid_is_diag_gauge_homomorphic(fnd, pay))[0]:
                                    unw = [next((cn.children[0] for cn in self._cls(fc) if cn.op == idg and len(cn.children) == 1 and (cn.payload == pay) and not (hm[1] in ("c0_max", "max", "c0_min", "min") and _payload_to_dict(cn.payload).get("positive") is False)), None) for fc in fnd.children]
                                    if all(u is not None for u in unw): pending.append((cid, ENode("fold_monoid", tuple(u for u in unw if u is not None), fnd.payload), f"egraph:homomorphic_diag_gauge_cancel:{hm[1]}"))
                        if op == "adjoint" and len(ch) == 1: pending.extend((cid, ENode(c.op, (self.add(ENode("adjoint", (c.children[0],))),), c.payload), f"egraph:adjoint_{c.op}_to_{c.op}") for c in c0 if c.op in ("diag_gauge", "diag_gauge_inv") and len(c.children) == 1)
                    if en["quant_gather_layout"]:
                        if op in ("rms_norm", "rmsnorm") and len(ch) == 1:
                            for add_nd in c0:
                                if add_nd.op == "add" and len(add_nd.children) == 2:
                                    for gp, rp in ((0, 1), (1, 0)): pending.extend((cid, ENode("fused_gather_res_norm", (gnd.children[0], add_nd.children[rp]), tuple(sorted({**_payload_to_dict(pay), **_payload_to_dict(gnd.payload), **({"collective": "allgather"} if gnd.op == "allgather" else {})}.items()))), "egraph:fuse_gather_res_norm") for gnd in self._cls(add_nd.children[gp]) if gnd.op in ("gather", "allgather") and len(gnd.children) == 1)
                        elif op == "fused_gather_res_norm" and len(ch) == 2:
                            fp = _payload_to_dict(pay); gpay = tuple((k, v) for k, v in fp.items() if k != "collective")
                            pending.append((cid, ENode("rms_norm", (self.add(ENode("add", (self.add(ENode("allgather" if fp.get("collective") == "allgather" else "gather", (ch[0],), gpay)), ch[1]))),), gpay), "egraph:unfuse_gather_res_norm"))
                        elif op in ("linear", "matmul", "gemm") and len(ch) == 2: pending.extend((cid, ENode("linear_layout", (ch[0], tnd.children[0]), tuple(sorted({**_payload_to_dict(pay), **_payload_to_dict(tnd.payload), "layout_transposed": True}.items()))), "egraph:absorb_transpose_layout") for tnd in c1 if tnd.op in ("transpose", "t") and len(tnd.children) == 1)
                        elif op == "linear_layout" and len(ch) == 2: pending.append((cid, ENode("linear", (ch[0], self.add(ENode("transpose", (ch[1],)))), tuple((k, v) for k, v in _payload_to_dict(pay).items() if k != "layout_transposed")), "egraph:unabsorb_transpose_layout"))
                    if en["cut_vs_replicate"]:
                        if op in ("allreduce", "allreduce_sum") and len(ch) == 1:
                            for c in c0:
                                if c.op == "sharded_subgraph" and _payload_to_dict(c.payload).get("replicated_input", True) is not False:
                                    pending.append((cid, ENode("replicated_subgraph", c.children, c.payload), "egraph:cut_to_replicated_subgraph"))
                        elif op == "replicated_subgraph" and not any(n.op in ("allreduce", "allreduce_sum") for n in self._cls(cid)):
                            ar_pay = tuple(sorted((k, v) for k, v in _payload_to_dict(pay).items() if k in ("axis", "group", "group_name", "logical_bytes", "wire_codec", "bpe", "codec_expr")))
                            pending.append((cid, ENode("allreduce_sum", (self.add(ENode("sharded_subgraph", ch, pay)),), ar_pay), "egraph:replicate_to_cut_subgraph"))
                    if en["factor_commute"]:
                        if isinstance(nd.tile_op, ContractOp) and len(ch) == 2 and not any(n.op == "scale_factor" for n in self._cls(cid)):
                            for xn in c1:
                                xpd = _payload_to_dict(xn.payload)
                                if xn.op == "scale_factor" and len(xn.children) == 2 and xpd.get("k_invariant", True) is not False:
                                    pending.append((cid, ENode("scale_factor", (xn.children[0], self.add(ENode(op, (ch[0], xn.children[1]), pay, nd.tile_op))), xn.payload), f"egraph:commute_uniform_factor:{op}"))
                                elif isinstance(xn.tile_op, RowFoldOp) and xn.tile_op.is_norm and len(xn.children) == 1 and xpd.get("has_nonuniform_gamma", False) is not True:
                                    s_eid = self.add(ENode("inv_norm", (xn.children[0],), xn.payload))
                                    pending.append((cid, ENode("scale_factor", (s_eid, self.add(ENode(op, (ch[0], xn.children[0]), pay, nd.tile_op))), (("k_invariant", True),)), f"egraph:commute_lifted_norm:{op}"))
                        elif op == "scale_factor" and len(ch) == 2 and _payload_to_dict(pay).get("k_invariant", True) is not False:
                            for cn in c1:
                                if isinstance(cn.tile_op, ContractOp) and len(cn.children) == 2 and not any(n.op == cn.op for n in self._cls(cid)):
                                    pending.append((cid, ENode(cn.op, (cn.children[0], self.add(ENode("scale_factor", (ch[0], cn.children[1]), pay))), cn.payload, cn.tile_op), f"egraph:uncommute_uniform_factor:{cn.op}"))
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
        res_best: dict[int, tuple[float, ENode]] = {}
        for _ in range(len(self._classes) + 2):
            changed = False
            for cid, nodes in self._classes.items():
                if self.find(cid) == cid:
                    for nd in nodes:
                        if all(self.find(c) in res_best for c in nd.children):
                            ct = cfn(nd) + sum(res_best[self.find(c)][0] for c in nd.children)
                            if cid not in res_best or ct < res_best[cid][0]: res_best[cid], changed = (ct, nd), True
            if not changed: break
        return res_best[self.find(root_eid)]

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
                seen_w.add(w); out_ws.append(w)
        return (best[rcid][0], tree, tuple(out_ws))

    witnesses = property(lambda self: tuple(self._witnesses))
    error_certificate = property(lambda self: certificate_for_witnesses(self._witnesses))


@dataclass(frozen=True)
class EGraphCanonicalizationReport:
    cancelled_ortho_pairs: tuple[tuple[str, str], ...]
    shared_norm_gauge_groups: tuple[tuple[str, tuple[str, ...]], ...]
    collective_commutation_decisions: tuple[tuple[str, bool, str], ...]
    nodes_removed: int
    rewrites_applied: int
    graph: Any = field(default=None, compare=False, hash=False, repr=False)
    extracted_root_ops: tuple[tuple[str, str, float], ...] = ()
    witnesses: tuple[EquivalenceWitness, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {"cancelled_ortho_pairs": [list(p) for p in self.cancelled_ortho_pairs], "shared_norm_gauge_groups": [{"norm_node_id": n, "consumers": list(c)} for n, c in self.shared_norm_gauge_groups], "collective_commutation_decisions": [{"node_id": n, "stays_in_hadamard_on_wire": bool(s), "reason": r} for n, s, r in self.collective_commutation_decisions], "nodes_removed": int(self.nodes_removed), "rewrites_applied": int(self.rewrites_applied), "extracted_root_ops": [{"value": v, "op": o, "cost": round(float(c), 4)} for v, o, c in self.extracted_root_ops], "witness_count": len(self.witnesses)}


def _ir_node_id(node: Any, idx: int) -> str:
    ad = getattr(node, "attrs", None)
    raw = (ad.get("node_id") or ad.get("fx_node") or ad.get("name")) if isinstance(ad, Mapping) else None
    return str(raw) if raw else f"n{idx}"


def _norm_basis_tag(raw: Any) -> str:
    s = str(raw or "identity").strip().lower()
    return "identity" if s in ("", "id", "identity", "canonical") else ("fwht64" if ("fwht" in s or "hadamard" in s) else s)


def _extract_repr_convert_spec(node: Any) -> tuple[str, str, str, str, str, str] | None:
    op = node.op
    if not isinstance(op, FrameCastOp) or op.is_rope: return None
    sb, db = _norm_basis_tag(op.src_basis), _norm_basis_tag(op.dst_basis)
    return (sb, db, op.src_codomain, op.dst_codomain, op.src_gauge, op.dst_gauge) if sb else None


def mesh_ir_to_egraph(
    nodes: Sequence[Any],
) -> tuple[EGraph, dict[str, int], dict[int, int]]:
    """Ingest a full MeshIRGraph node sequence into a single EGraph for global saturation & extraction."""
    eg = EGraph()
    val_eid: dict[str, int] = {}
    node_eid: dict[int, int] = {}

    def _get_val(nm: str) -> int:
        if nm not in val_eid:
            val_eid[nm] = eg.add(ENode("input", (), (("name", nm),)))
        return val_eid[nm]

    for idx, nd in enumerate(nodes):
        inps = [nm for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None]
        outs = [nm for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None]
        ad = getattr(nd, "attrs", None) or {}
        op = getattr(nd, "op", None)
        ch = tuple(_get_val(nm) for nm in inps)
        eid: int
        if isinstance(op, FrameCastOp) and len(ch) >= 1:
            sb, db = _norm_basis_tag(op.src_basis), _norm_basis_tag(op.dst_basis)
            if op.is_rope:
                en_op = "rope_inv" if bool(getattr(op, "rope_inverse", False)) else "rope"
                pay: tuple[tuple[str, Any], ...] = (("theta_id", str(ad.get("theta_id", "default"))),)
            elif (
                sb != db
                and {sb, db} == {"identity", "fwht64"}
                and op.src_codomain == op.dst_codomain
                and op.src_gauge == op.dst_gauge
            ):
                en_op = "fwht64" if db == "fwht64" else "ifwht64"
                pay = (
                    ("axis", int(ad.get("axis", -1))),
                    ("walsh_row", int(ad.get("walsh_row", 0))),
                    ("rad_sign_mask", int(ad.get("rad_sign_mask", 0))),
                )
            else:
                en_op = "frame_cast"
                pay = (("src_basis", sb), ("dst_basis", db), ("src_codomain", op.src_codomain), ("dst_codomain", op.dst_codomain), ("src_gauge", op.src_gauge), ("dst_gauge", op.dst_gauge))
            eid = eg.add(ENode(en_op, (ch[0],), pay, op))
        elif isinstance(op, RowFoldOp) and op.is_norm and len(ch) >= 1:
            has_nonunif = bool(ad.get("has_nonuniform_gamma", False))
            eid = eg.add(ENode("lifted_norm", (ch[0],), (("has_nonuniform_gamma", has_nonunif),), op))
        elif isinstance(op, ContractOp) and len(ch) >= 2:
            # EGraph contract convention puts (w_gate/weight, activation, *extra_inputs) so
            # 2-input factor_commute matches ch[1]=lifted_norm(x) while dual gate/up preserves w_up.
            eid = eg.add(ENode("contract", (ch[1], ch[0], *ch[2:]), (("node_idx", idx),), op))
        elif isinstance(op, TransferOp) and len(ch) >= 1:
            ck = _COLL_KIND_ALIASES.get(str(op.collective_kind or "").strip().lower(), "p2p")
            mk = str(ad.get("monoid_kind", ad.get("monoid", "c0_add"))).strip().lower()
            en_op = "allreduce_sum" if (ck == "all_reduce" and mk in ("c0_add", "c0_sum", "sum", "add")) else (
                "reducescatter_sum" if (ck == "reduce_scatter" and mk in ("c0_add", "c0_sum", "sum", "add")) else ck.replace("_", "")
            )
            pay_t = (("monoid_kind", mk), ("group", str(ad.get("group", "tp"))))
            eid = eg.add(ENode(en_op, (ch[0],), pay_t, op))
        else:
            op_tag = str(ad.get("op_kind") or (type(op).__name__ if op is not None else "op"))
            eid = eg.add(ENode(op_tag, ch, (("node_idx", idx),), op))
        node_eid[idx] = eid
        if outs:
            val_eid[outs[0]] = eid
            for oi, onm in enumerate(outs[1:], 1):
                val_eid[onm] = eg.add(ENode("proj", (eid,), (("out_idx", oi),)))
    return eg, val_eid, node_eid


def _has_non_cancellable_effects(nd: Any) -> bool:
    eff = getattr(nd, "effects", None)
    if eff is None: return False
    if str(getattr(eff, "fence_scope", "NONE") or "NONE").strip().upper() not in ("", "NONE") or bool(getattr(eff, "mutates", ())) or getattr(eff, "collective", None) is not None or str(getattr(eff, "engine", "default") or "default").strip().lower() not in ("", "default"): return True
    outs = {o for o in (getattr(nd, "outputs", ()) or ()) if o is not None}
    return any(w and w not in outs for w in (getattr(eff, "writes", ()) or ()))


def _clone_ir_node(nd: Any, nir: Any) -> Any:
    if isinstance(nd, nir.IRNode):
        return nd.clone()
    if is_dataclass(nd) and not isinstance(nd, type):
        kw: dict[str, Any] = {k: fn(v) for k, fn in (("inputs", list), ("outputs", list), ("attrs", dict)) if isinstance(v := getattr(nd, k, None), (list, dict))}
        if (eff := getattr(nd, "effects", None)) is not None and is_dataclass(eff) and not isinstance(eff, type): kw["effects"] = replace(eff)
        return replace(nd, **kw)
    return nd


def _resolve_chain(repl: Mapping[str, str], nm: str) -> str:
    cur, seen = nm, set()
    while cur in repl and cur not in seen: seen.add(cur); cur = repl[cur]
    return cur


def _remap_dead_ledger_keys(ledger: Any, dead_to_live: Mapping[str, str], *, reason: str) -> Any:
    if ledger is None or not dead_to_live or not (hasattr(ledger, "items") and hasattr(ledger, "remap_target")): return ledger
    cur = ledger
    for old_k, new_k in dead_to_live.items():
        if not old_k or not new_k or old_k == new_k: continue
        for d in [dom for (dom, tid), _ in cur.items() if tid == old_k]:
            if (ex := cur.get_property(d, new_k)) is not None:
                cur = cur.with_property(d, new_k, ex.value, producer=ex.producer, consumer_scope=ex.consumer_scope, derived_from=tuple(dict.fromkeys((*ex.derived_from, (d, old_k)))), supersedes=tuple(dict.fromkeys((*ex.supersedes, (d, old_k)))), allow_refine=True)
            else:
                cur = cur.remap_target(old_k, new_k, reason=reason, domains=frozenset({d}))
    return cur


def canonicalize_graph_via_egraph(
    ir_graph: Any,
    *,
    node: NodeArch | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
    cost_model: FabricCodecCostModel | None = None,
) -> EGraphCanonicalizationReport:
    from . import numerics_ir as nir
    nodes = [_clone_ir_node(nd, nir) for nd in (getattr(ir_graph, "nodes", ()) or ())]
    raw_values = getattr(ir_graph, "values", None)
    values_d: dict[str, Any] = {k: (replace(v) if (is_dataclass(v) and not isinstance(v, type)) else v) for k, v in raw_values.items()} if isinstance(raw_values, Mapping) else {}
    meta_d, pass_log, ledger = dict(getattr(ir_graph, "metadata", None) or {}), list(getattr(ir_graph, "pass_log", ()) or ()), getattr(ir_graph, "solver_ledger", None)
    cancelled: list[tuple[str, str]] = []
    dead: set[str] = set()
    edge_repl: dict[str, str] = {}
    n_rem = n_rew = 0
    changed = True
    # Global whole-graph EGraph ingestion + saturation: proves multi-hop ortho/gauge/factor
    # equivalences in one shared e-graph instead of throwaway 3-node toy e-graphs.
    while changed:
        changed = False
        eg_pass, val_eids, _node_eids = mesh_ir_to_egraph(nodes)
        eg_pass.saturate_weak_bisim(max_iters=4)
        prod = {nm: i for i, nd in enumerate(nodes) for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None}
        uses: dict[str, int] = {}
        for nd in nodes:
            for nm in getattr(nd, "inputs", ()) or ():
                if nm is not None: uses[nm] = uses.get(nm, 0) + 1
        for ib, nd_b in enumerate(nodes):
            sb, inb, outb = _extract_repr_convert_spec(nd_b), getattr(nd_b, "inputs", ()) or (), getattr(nd_b, "outputs", ()) or ()
            if sb is None or not inb or not outb or inb[0] is None or outb[0] is None: continue
            ia = prod.get(inb[0])
            if ia is None or ia == ib or any(v in values_d and bool(getattr(values_d[v], "is_persistent", False)) for v in (outb[0],)) or _has_non_cancellable_effects(nd_b): continue
            mid_single_use = (uses.get(inb[0], 0) == 1) and not (inb[0] in values_d and bool(getattr(values_d[inb[0]], "is_persistent", False))) and not _has_non_cancellable_effects(nodes[ia])
            sa, ina = _extract_repr_convert_spec(nodes[ia]), getattr(nodes[ia], "inputs", ()) or ()
            if sa is None or not ina or ina[0] is None: continue
            src_nm, mid_nm, dst_nm = ina[0], inb[0], outb[0]
            if not (sa[2] == sa[3] == sb[2] == sb[3] and sa[4] == sa[5] == sb[4] == sb[5]):
                continue
            if src_nm not in val_eids or dst_nm not in val_eids or eg_pass.find(val_eids[dst_nm]) != eg_pass.find(val_eids[src_nm]):
                continue
            drop_idxs = {ia, ib} if mid_single_use else {ib}
            for ic, nd_c in enumerate(nodes):
                if ic not in drop_idxs:
                    ci = getattr(nd_c, "inputs", None)
                    if isinstance(ci, list): ci[:] = [src_nm if nm == dst_nm else nm for nm in ci]
                    elif isinstance(ci, tuple) and dst_nm in ci: nd_c.inputs = tuple(src_nm if nm == dst_nm else nm for nm in ci)
                    ceff = getattr(nd_c, "effects", None)
                    if ceff is not None and is_dataclass(ceff) and not isinstance(ceff, type):
                        rwm = tuple(getattr(ceff, k, ()) or () for k in ("reads", "writes", "mutates"))
                        if any(dst_nm in s for s in rwm): nd_c.effects = replace(ceff, reads=tuple(src_nm if nm == dst_nm else nm for nm in rwm[0]), writes=tuple(src_nm if nm == dst_nm else nm for nm in rwm[1]), mutates=tuple(src_nm if nm == dst_nm else nm for nm in rwm[2]))
            for vk, vv in list(values_d.items()):
                if getattr(vv, "alias_of", None) == dst_nm:
                    if is_dataclass(vv) and not isinstance(vv, type): values_d[vk] = replace(vv, alias_of=src_nm)
                    else: vv.alias_of = src_nm
            edge_repl[dst_nm] = src_nm
            if mid_single_use:
                edge_repl[mid_nm] = src_nm
                dead.add(mid_nm)
            dead.add(dst_nm)
            cancelled.append((_ir_node_id(nodes[ia], ia), _ir_node_id(nd_b, ib)))
            nodes = [nd for i, nd in enumerate(nodes) if i not in drop_idxs]
            n_rem, n_rew, changed = n_rem + len(drop_idxs), n_rew + 1, True; break
    if n_rem > 0 and dead:
        live = {nm for nd in nodes for nm in (*(getattr(nd, "inputs", ()) or ()), *(getattr(nd, "outputs", ()) or ())) if nm is not None}
        dead_to_live = {dv: _resolve_chain(edge_repl, dv) for dv in (dead - live)}
        for dv in dead_to_live: values_d.pop(dv, None)
        if isinstance(raw_cer := meta_d.get("coded_edge_reps"), Mapping):
            cer = dict(raw_cer)
            for dv, tgt in dead_to_live.items():
                if dv in cer: cer.setdefault(tgt, cer.pop(dv))
            meta_d["coded_edge_reps"] = cer
        ledger = _remap_dead_ledger_keys(ledger, dead_to_live, reason="egraph_cancel_ortho_pair")
    # Saturate & extract the canonicalized whole-graph EGraph once with FabricCodecCostModel (when hardware context is available)
    eg_final, final_val_eids, final_node_eids = mesh_ir_to_egraph(nodes)
    eg_final.saturate_weak_bisim(max_iters=4)
    eff_cm = cost_model
    if eff_cm is None and (node is not None or fabric is not None or transport_profile is not None):
        def_bw = max(1.0, float(node.total_dram_bw_gbs)) if (node is not None and fabric is None and transport_profile is None) else None
        def_alpha = float(node.launch_alpha_us) if (node is not None and fabric is None and transport_profile is None) else None
        eff_cm = FabricCodecCostModel(fabric=fabric, node_arch=node, transport_profile=transport_profile, default_bw_gbs=def_bw, default_alpha_us=def_alpha)
    all_consumed = {nm for nd in nodes for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None}
    root_vals = [nm for nd in nodes for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None and nm not in all_consumed]
    extracted_roots: list[tuple[str, str, float]] = []
    all_witnesses: list[EquivalenceWitness] = []
    seen_w: set[EquivalenceWitness] = set()
    for rnm in root_vals:
        if rnm in final_val_eids:
            if eff_cm is not None:
                rcost, rtree, rws = eg_final.extract_with_model(final_val_eids[rnm], eff_cm)
                extracted_roots.append((rnm, rtree.op, float(rcost)))
                for w in rws:
                    if w not in seen_w:
                        seen_w.add(w); all_witnesses.append(w)
            else:
                rcost, rnd = eg_final.extract(final_val_eids[rnm])
                extracted_roots.append((rnm, rnd.op, float(rcost)))
                for w in eg_final.witnesses:
                    if w not in seen_w:
                        seen_w.add(w); all_witnesses.append(w)

    nids, shared_g, comm_dec = [_ir_node_id(nd, i) for i, nd in enumerate(nodes)], [], []
    node_ops = [nd.op for nd in nodes]
    for i, nd in enumerate(nodes):
        ad, outs, op = getattr(nd, "attrs", None) or {}, getattr(nd, "outputs", ()) or (), node_ops[i]
        if isinstance(op, RowFoldOp) and op.is_norm and outs and outs[0] is not None:
            cons_pairs = [(ci, nids[ci]) for ci, cn in enumerate(nodes) if ci != i and outs[0] in (getattr(cn, "inputs", ()) or ()) and isinstance(node_ops[ci], ContractOp)]
            cons = [cid_s for _, cid_s in cons_pairs]
            if len(cons) >= 2:
                shared_g.append((nids[i], tuple(cons))); n_rew += 1
                if isinstance(getattr(nd, "attrs", None), dict): nd.attrs["egraph_shared_gauge_group"] = tuple(cons)
            # Query actual saturated consumer contract e-classes for scale_factor commutation
            comm_cons = tuple(
                cid_s for ci, cid_s in cons_pairs
                if ci in final_node_eids and any(en.op == "scale_factor" for en in eg_final._cls(final_node_eids[ci]))
            )
            if comm_cons and isinstance(getattr(nd, "attrs", None), dict):
                nd.attrs["egraph_uniform_factor_commutable"] = comm_cons
        if isinstance(op, TransferOp):
            ck = _COLL_KIND_ALIASES.get(str(op.collective_kind or "").strip().lower(), "p2p")
            mk = str(ad.get("monoid_kind", ad.get("monoid", "c0_add"))).strip().lower()
            stays = ck in ("all_gather", "all_to_all", "p2p") or _fold_monoid_is_fwht_homomorphic(ENode("fold_monoid", (), (("monoid_kind", mk),)))[0]
            if isinstance(getattr(nd, "attrs", None), dict): nd.attrs["egraph_wire_hadamard_legal"] = stays
            comm_dec.append((nids[i], stays, f"{ck}_hadamard_homomorphic({mk})" if stays else f"{ck}_non_homomorphic_monoid:{mk}")); n_rew += int(stays)
    summary_rep = EGraphCanonicalizationReport(tuple(cancelled), tuple(shared_g), tuple(comm_dec), n_rem, n_rew, extracted_root_ops=tuple(extracted_roots), witnesses=tuple(all_witnesses))
    meta_d["egraph_canonicalization"] = summary_rep.to_summary_dict()
    if n_rew > 0: pass_log.append(f"egraph_canonicalize(ortho_pairs={len(cancelled)},shared_norms={len(shared_g)},wire_had={sum(1 for _, s, _ in comm_dec if s)})")
    derived = ir_graph.derive(nodes=nodes, values=values_d, pass_log=pass_log, metadata=meta_d, solver_ledger=ledger, pass_name="canonicalize_graph_via_egraph") if hasattr(ir_graph, "derive") else None
    return EGraphCanonicalizationReport(tuple(cancelled), tuple(shared_g), tuple(comm_dec), n_rem, n_rew, graph=derived, extracted_root_ops=tuple(extracted_roots), witnesses=tuple(all_witnesses))


def _is_fusible_contract_node(nd: Any) -> bool:
    op = nd.op
    return isinstance(op, ContractOp) and not op.is_dual and not op.is_grouped


def _extract_fusible_unary_pointwise(nd: Any) -> tuple[str, ScalarExpr] | None:
    eff = getattr(nd, "effects", None)
    if eff is not None and (eff.mutates or eff.collective is not None or str(getattr(eff, "fence_scope", "NONE") or "NONE").strip().upper() not in ("", "NONE")): return None
    if len([x for x in (getattr(nd, "inputs", ()) or ()) if x is not None]) != 1 or len([x for x in (getattr(nd, "outputs", ()) or ()) if x is not None]) != 1: return None
    op = nd.op
    if not isinstance(op, PointwiseOp) or not op.is_fusible_unary_epilogue: return None
    return (tile_op_label(op), op.expr)


def _contract_base_epilogue_expr(attrs: Mapping[str, Any]) -> ScalarExpr:
    if isinstance(ex := attrs.get("epilogue_expr"), (ScalarConst, ScalarVar, ScalarUnary, ScalarBinary)):
        return ex
    cur: ScalarExpr = ScalarVar("x")
    sc = float(attrs.get("alpha", attrs.get("scale", 1.0)) or 1.0)
    if sc != 1.0:
        cur = ScalarBinary("mul", ScalarConst(sc), cur)
    cap = float(attrs.get("softcap", 0.0) or 0.0)
    if cap != 0.0:
        cur = ScalarBinary("mul", ScalarConst(cap), ScalarUnary("tanh", ScalarBinary("div", cur, ScalarConst(cap))))
    act = str(attrs.get("act", attrs.get("act_kind", "")) or "").strip().lower()
    if act and scalar_expr_unary_activation(scalar_expr_from_op(act)) is not None:
        cur = ScalarUnary(act, cur)  # type: ignore[arg-type]
    return cur


def _classify_simple_epilogue(expr: ScalarExpr) -> tuple[str, float, float] | None:
    if (act := scalar_expr_unary_activation(expr)) is not None:
        return (act, 0.0, 1.0)
    if isinstance(expr, ScalarBinary) and expr.op == "mul":
        if isinstance(expr.a, ScalarConst) and expr.b == ScalarVar("x"):
            return ("", 0.0, float(expr.a.value))
        if isinstance(expr.b, ScalarConst) and expr.a == ScalarVar("x"):
            return ("", 0.0, float(expr.b.value))
        if isinstance(expr.a, ScalarConst) and isinstance(expr.b, ScalarUnary) and expr.b.op == "tanh":
            inner = expr.b.x
            if isinstance(inner, ScalarBinary) and inner.op == "div" and inner.a == ScalarVar("x") and isinstance(inner.b, ScalarConst) and abs(float(inner.b.value) - float(expr.a.value)) < 1e-6:
                return ("", float(expr.a.value), 1.0)
    return None


def fuse_epilogue_and_transfer_ops(ir_graph: Any, *, node: NodeArch | None = None, output_names: Sequence[str] | None = None) -> Any:
    """Absorb single-use unary pointwise ops into producer contraction epilogues."""
    from . import numerics_ir as nir
    from .contract_ir import MixedTensorDomain, TensorAtom, TensorContract
    from .tile_monoid_ir import TileMonoidProgram

    raw_nodes = list(getattr(ir_graph, "nodes", ()) or ())
    if not raw_nodes: return ir_graph
    num_rank = {nir.NumericsContract.BIT_EXACT: 0, nir.NumericsContract.BOUNDED_ROUNDING: 1, nir.NumericsContract.TRUTH_RELATIVE_REFINEMENT: 2, nir.NumericsContract.APPROX_VARIANT: 3}
    nodes = [_clone_ir_node(nd, nir) for nd in raw_nodes]
    values = {k: replace(v) for k, v in (getattr(ir_graph, "values", {}) or {}).items()}
    meta, ledger = dict(getattr(ir_graph, "metadata", {}) or {}), getattr(ir_graph, "solver_ledger", None)
    explicit_outs: set[str] = {str(nm) for nm in (output_names or ())}
    if isinstance(mo := meta.get("output_names"), (list, tuple, set, frozenset)): explicit_outs.update(str(nm) for nm in mo)
    explicit_outs.update(nm for nd in nodes if nd.attrs.get("is_graph_output") for nm in nd.inputs if nm is not None)
    n_ep_fused, dead_vals, dead_to_live_ep, changed = 0, set(), {}, True
    while changed:
        changed = False
        uses: dict[str, list[int]] = {}
        for idx, nd in enumerate(nodes):
            for inp in nd.inputs:
                if inp is not None: uses.setdefault(inp, []).append(idx)
        for pi, p_nd in enumerate(nodes):
            if not _is_fusible_contract_node(p_nd): continue
            p_outs = [o for o in p_nd.outputs if o is not None]
            if len(p_outs) != 1 or (p_out := p_outs[0]) in explicit_outs or (p_out in values and bool(getattr(values[p_out], "is_persistent", False))): continue
            cons = uses.get(p_out, [])
            if len(cons) != 1 or cons[0] == pi or (pw_info := _extract_fusible_unary_pointwise(c_nd := nodes[ci := cons[0]])) is None: continue
            pw_op, pw_expr = pw_info
            base_expr = _contract_base_epilogue_expr(p_nd.attrs)
            fvars = scalar_expr_vars(pw_expr)
            composed = scalar_expr_subst(pw_expr, next(iter(fvars)), base_expr) if fvars else pw_expr
            c_out = next(o for o in c_nd.outputs if o is not None)
            ep_list = [str(e).strip().lower() for e in (p_nd.attrs.get("epilogue_ops", ()) if isinstance(p_nd.attrs.get("epilogue_ops"), (list, tuple)) else ()) if str(e).strip()]
            if pw_op not in ep_list: ep_list.append(pw_op)
            p_nd.attrs["epilogue_ops"] = tuple(ep_list)
            simple = _classify_simple_epilogue(composed)
            if simple is not None:
                s_act, s_cap, s_sc = simple
                p_nd.attrs.pop("epilogue_expr", None)
                p_nd.attrs["act"] = p_nd.attrs["act_kind"] = s_act
                p_nd.attrs["softcap"] = float(s_cap)
                p_nd.attrs["alpha"] = p_nd.attrs["scale"] = float(s_sc)
            else:
                p_nd.attrs["epilogue_expr"] = composed
                p_nd.attrs["act"] = p_nd.attrs["act_kind"] = ""
                p_nd.attrs["softcap"] = 0.0
                p_nd.attrs["alpha"] = p_nd.attrs["scale"] = 1.0
            if (c_rep := c_nd.attrs.get("coded_out_rep")) is not None: p_nd.attrs["coded_out_rep"] = c_rep
            if c_nd.attrs.get("unfolded_diag"): p_nd.attrs["unfolded_diag"] = True
            p_eff, c_eff = p_nd.effects, c_nd.effects
            p_nd.effects = replace(p_eff, reads=tuple(dict.fromkeys((*p_eff.reads, *(r for r in c_eff.reads if r != p_out)))), writes=tuple(dict.fromkeys((*(c_out if w == p_out else w for w in p_eff.writes), *c_eff.writes))), mutates=tuple(dict.fromkeys((*p_eff.mutates, *c_eff.mutates))), fence_scope=p_eff.fence_scope if str(p_eff.fence_scope or "NONE").strip().upper() not in ("", "NONE") else c_eff.fence_scope, collective=p_eff.collective if p_eff.collective is not None else c_eff.collective, engine=p_eff.engine if str(p_eff.engine or "default").strip().lower() not in ("", "default") else c_eff.engine)
            if num_rank.get(c_nd.numerics, 0) > num_rank.get(p_nd.numerics, 0): p_nd.numerics = c_nd.numerics
            if c_nd.cert is not None:
                p_nd.cert = c_nd.cert if p_nd.cert is None else replace(p_nd.cert, witnesses=tuple(dict.fromkeys((*p_nd.cert.witnesses, *c_nd.cert.witnesses))), uniform_barrier_ok=bool(p_nd.cert.uniform_barrier_ok and c_nd.cert.uniform_barrier_ok), p2p_sync_cert=p_nd.cert.p2p_sync_cert or c_nd.cert.p2p_sync_cert, alignment_ok=bool(p_nd.cert.alignment_ok and c_nd.cert.alignment_ok), workspace_scope_id=p_nd.cert.workspace_scope_id or c_nd.cert.workspace_scope_id)
            eff_ep_expr = p_nd.attrs.get("epilogue_expr")
            if isinstance(ec := p_nd.attrs.get("contract"), TensorContract):
                p_nd.attrs["contract"] = replace(ec, epilogue=replace(ec.epilogue, act=str(p_nd.attrs.get("act", ec.epilogue.act)), softcap=float(p_nd.attrs.get("softcap", ec.epilogue.softcap)), scale=float(p_nd.attrs.get("scale", ec.epilogue.scale)), expr=eff_ep_expr))
            p_nd.attrs.pop("tile_plan", None)
            if isinstance(tp := p_nd.attrs.get("tile_program"), TileMonoidProgram):
                prev_ep = dict(tp.epilogue.params)
                ep_d = {**prev_ep, "act": str(p_nd.attrs.get("act", "")), "softcap": float(p_nd.attrs.get("softcap", 0.0)), "alpha": float(p_nd.attrs.get("alpha", 1.0)), "epilogue_ops": tuple(ep_list)}
                if eff_ep_expr is not None: ep_d["epilogue_expr"] = eff_ep_expr
                else: ep_d.pop("epilogue_expr", None)
                md_d = {**{k: v for k, v in tp.metadata if k not in ("tile_plan", "epilogue_expr")}, "epilogue_op_kinds": tuple(ep_list)}
                if eff_ep_expr is not None: md_d["epilogue_expr"] = eff_ep_expr
                new_out_type, c_tp = tp.epilogue.out_type, c_nd.attrs.get("tile_program")
                if isinstance(c_tp, TileMonoidProgram) and c_tp.epilogue.out_type is not None: new_out_type = c_tp.epilogue.out_type
                elif new_out_type is not None and c_out in values:
                    cv = values[c_out]
                    c_atom = TensorAtom.FP32 if int(cv.mg_dtype) == nir.MG_DTYPE_F32 else TensorAtom.BF16
                    new_dom = cv.mixed_domain if isinstance(getattr(cv, "mixed_domain", None), MixedTensorDomain) else MixedTensorDomain.uniform(max(1, int(tp.n)), c_atom, basis="fwht64" if bool(getattr(cv, "in_hadamard_basis", False)) else "id")
                    new_out_type = replace(new_out_type, domain=new_dom, layout=replace(new_out_type.layout, elem_bytes=4 if new_dom.primary_atom == TensorAtom.FP32 else 2))
                p_nd.attrs["tile_program"] = replace(tp, epilogue=replace(tp.epilogue, params=tuple(ep_d.items()), out_type=new_out_type), metadata=tuple(md_d.items()), pareto_frontier=(), selected_plan=None)
            p_nd.outputs = [c_out if o == p_out else o for o in p_nd.outputs]
            nodes.pop(ci); dead_vals.add(p_out); dead_to_live_ep[p_out] = c_out; n_ep_fused += 1; changed = True; break
    if dead_vals:
        live = {nm for nd in nodes for nm in (*nd.inputs, *nd.outputs) if nm is not None}
        ep_remap = {dv: _resolve_chain(dead_to_live_ep, dv) for dv in (dead_vals - live)}
        for dv in ep_remap: values.pop(dv, None)
        ledger = _remap_dead_ledger_keys(ledger, ep_remap, reason="fuse_epilogue_and_transfer_ops")
    pass_log = list(getattr(ir_graph, "pass_log", ()) or ())
    if n_ep_fused > 0:
        pass_log.append(f"fuse_epilogue_and_transfer_ops(epilogue_fusions={n_ep_fused},transfer_tags=0)")
        meta["algebraic_fusion"] = {"epilogue_fusions": n_ep_fused, "transfer_tags": 0}
    return ir_graph.derive(nodes=nodes, values=values, pass_log=pass_log, metadata=meta, solver_ledger=ledger, pass_name="fuse_epilogue_and_transfer_ops")


__all__ = [
    "DEFAULT_EGRAPH_RULE_GROUPS", "EGraph", "EGraphCanonicalizationReport",
    "ENode", "ErrorBudget", "ErrorCertificate", "ExtractedExpr", "FabricCodecCostModel",
    "WitnessTier", "_fold_monoid_is_diag_gauge_homomorphic", "_fold_monoid_is_fwht_homomorphic",
    "adjoint_op", "canonicalize_graph_via_egraph", "certificate_for_witnesses",
    "fuse_epilogue_and_transfer_ops",
]
