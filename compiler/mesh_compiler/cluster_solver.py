# SPDX-License-Identifier: Apache-2.0
"""Stratum-Factored Joint (Placement, Collective, Codec) Cluster Optimizer."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import product
from typing import TYPE_CHECKING, Any

from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, ALG_NONE, RED_NONE, RED_ONLINE_SOFTMAX_F32, RED_SUM_F32
from .bisim_rewrites import run_weak_bisim_rewrites
from .codec_algebra import (
    ATOM_FP4_E2M1, ATOM_FP8_E4M3, ATOM_INT4, ATOM_INT6, ATOM_INT8, ATOM_WIRE_BF16,
    RAD_FWHT64_BASIS, BlockSplitSum, CodecExpr, EffectSpec, EquivalenceWitness,
    KVViewMode, KVViewSpec, NoFeasiblePlanError, OrthoWrap, SparseOutlierSplit,
    WireCodecExpr, codec_expr_structure, codec_expr_to_wire_codec_name, effective_bpe,
    evaluate_operator_moments, infer_wire_codec_expr, make_fractional_rope_kv_codec,
    make_lm_head_block_split_codec, select_wire_codec_expr, synthesize_codec_frontier,
)
from .hardware_model import ClusterGraph, HwOperand, derive_cut_comm_cost, derive_heterogeneous_shares, derive_local_linear_cost
from .numerics_ir import IRNode, MeshIRGraph
from .placement_ir import (
    AdjointCollectiveDecomposition, CollectiveKind, CollectivePlan, DeviceMesh,
    OpAlgebraicKind, PlacementSpec, ReductionState, ReshardMorphism, TensorType,
    TypedIRNode, TypedLayerGraph, adjoint_collective_plan,
)
from .tile_monoid_ir import TileTransferGraph, pass_schedule_prefix_scan_c2
from .topology import AcyclicDirectSchedule, TopologyGraph, solve_acyclic_direct_phases
from .wave_arena_ir import (
    ModelWeightSpec, TenancyConfig, VRAMBreakdown, WorkloadRegime,
    compute_vram_breakdown, ipc_peer_workspace,
)

if TYPE_CHECKING:
    from .graph_solver import AdjointSchedulePlan, EGraphOptimizedCommPlan, JointSolvedPlan
    from .magnitude_ir import AlgIR


def _resolve_stratum_codec(codec: str | CodecExpr, *, head_dim: int = 512, hidden_size: int = 2816) -> CodecExpr:
    if isinstance(codec, CodecExpr):
        return codec
    low = str(codec).strip().lower()
    if "blocksplit" in low and "rope" in low:
        return make_fractional_rope_kv_codec(head_dim)
    if "blocksplit" in low or "lm_head" in low:
        return make_lm_head_block_split_codec(hidden_size)
    if "kalomaze" in low or "bs46" in low:
        return make_fractional_rope_kv_codec(head_dim)
    return infer_wire_codec_expr(codec, -1.0, "fwht64" if ("had" in low or "lut" in low) else "id")


def _kv_slot_bytes(codec: str | CodecExpr, head_dim: int, *, is_keqv: bool) -> int:
    expr = _resolve_stratum_codec(codec, head_dim=head_dim)
    nv = 1 if is_keqv else 2
    return max(64, int(round(nv * head_dim * effective_bpe(expr) / 8.0)))


@dataclass(frozen=True)
class QualityBudgetContract:
    max_total_kl: float = 0.012
    min_sliding_kv_snr_db: float = 18.0
    min_global_kv_snr_db: float = 24.0
    min_lm_head_snr_db: float = 20.0
    min_wire_snr_db: float = 20.0
    w_sliding_kv: float = 1.0
    w_global_kv: float = 1.0
    w_lm_head: float = 1.0
    w_wire_comm: float = 0.25


@dataclass(frozen=True)
class QualityBudgetReport:
    total_weighted_kl: float
    max_total_kl: float
    min_snr_margin_db: float
    stratum_codecs: tuple[tuple[str, str, float, float], ...]
    passes: bool


def evaluate_quality_budget(tenancy: TenancyConfig, wire_codec: str | CodecExpr, contract: QualityBudgetContract, *, has_wire_collectives: bool) -> QualityBudgetReport:
    sw_e = _resolve_stratum_codec(tenancy.sliding_kv_codec)
    gl_e = _resolve_stratum_codec(tenancy.global_kv_codec)
    hd_e = _resolve_stratum_codec(tenancy.lm_head_codec)
    wr_e = _resolve_stratum_codec(wire_codec)
    sw, gl, hd, wr = (evaluate_operator_moments(e) for e in (sw_e, gl_e, hd_e, wr_e))
    sw_kl, gl_kl = sw.analytical_kl(depth_L=1), gl.analytical_kl(depth_L=1)
    hd_kl = 0.0 if (tenancy.lm_head_codec == "bf16" or isinstance(hd_e, BlockSplitSum)) else hd.analytical_kl(depth_L=1)
    wr_tag = codec_expr_to_wire_codec_name(wr_e)
    wr_kl = wr.analytical_kl(depth_L=1) if has_wire_collectives else 0.0
    tot_kl = contract.w_sliding_kv * sw_kl + contract.w_global_kv * gl_kl + contract.w_lm_head * hd_kl + contract.w_wire_comm * wr_kl
    margins = [sw.snr_db - contract.min_sliding_kv_snr_db, gl.snr_db - contract.min_global_kv_snr_db, (100.0 if tenancy.lm_head_codec == "bf16" else hd.snr_db) - contract.min_lm_head_snr_db]
    if has_wire_collectives and wr_tag != "bf16":
        margins.append(wr.snr_db - contract.min_wire_snr_db)
    mm = min(margins)
    wr_lbl = wr_tag if has_wire_collectives else "none"
    strata = (("sliding_kv", str(tenancy.sliding_kv_codec), sw_kl, sw.snr_db), ("global_kv", str(tenancy.global_kv_codec), gl_kl, gl.snr_db), ("lm_head", str(tenancy.lm_head_codec), hd_kl, hd.snr_db), ("wire_comm", wr_lbl, wr_kl, wr.snr_db))
    return QualityBudgetReport(tot_kl, contract.max_total_kl, mm, strata, tot_kl <= contract.max_total_kl and mm >= 0.0)


@dataclass(frozen=True)
class AxisAssignment:
    label: str
    tp_axes: tuple[str, ...]
    ep_axes: tuple[str, ...]
    cp_axes: tuple[str, ...]
    dp_axes: tuple[str, ...]


@dataclass(frozen=True)
class RuntimeCapabilityMatrix:
    allow_mesh_ipc_p2p: bool = False
    allow_experimental_wire_codecs: bool = False
    allow_metal_rdma_ep: bool = False
    metal_wire_codecs: tuple[str, ...] = ("bf16", "had8", "had6_pk", "had4", "nvfp4_pk", "sp2_had4", "had_int8", "had_int6_pk")

    def backends(self, assign: AxisAssignment, mesh: DeviceMesh) -> tuple[str, ...]:
        if mesh.group_size(assign.cp_axes) != 1:
            return ()
        if mesh.group_size(assign.ep_axes) == 1:
            return ("none",)
        is_rdma = all(mesh.axis(a).domain in ("tb5_rdma", "mesh0_one_sided_write") for a in assign.ep_axes)
        if set(assign.ep_axes).issubset(assign.dp_axes):
            if is_rdma:
                from .metal_ep_rdma import SUPPORTED_EP_SIZES

                if mesh.group_size(assign.ep_axes) in SUPPORTED_EP_SIZES:
                    return ("metal_rdma_ep",)
            if self.allow_mesh_ipc_p2p and all(mesh.axis(a).domain in ("intra_node_pcie", "intra_node_nvlink") for a in assign.ep_axes):
                return ("mesh_ipc_p2p",)
        return ("metal_rdma_ep",) if is_rdma else ("ag_rs_bf16",)

    def admits_wire(self, backend: str, wire: str | CodecExpr) -> bool:
        expr = _resolve_stratum_codec(wire)
        tag = codec_expr_to_wire_codec_name(expr)
        if backend == "metal_rdma_ep":
            return self.allow_metal_rdma_ep and (tag == "bf16" or tag in self.metal_wire_codecs or str(wire) in self.metal_wire_codecs)
        return tag == "bf16" or (self.allow_experimental_wire_codecs and backend != "ag_rs_bf16" and effective_bpe(expr) <= 16.0)


def enumerate_axis_assignments(mesh: DeviceMesh) -> tuple[AxisAssignment, ...]:
    names = tuple(ax.name for ax in mesh.axes)
    if mesh.world_size == 1:
        return (AxisAssignment("TP1_EP1_DP1", (), (), (), ()),)
    if len(names) == 1:
        g, w = names[0], mesh.world_size
        return (
            AxisAssignment(f"DP{w}_TP1_EP1", (), (), (), (g,)),
            AxisAssignment(f"TP{w}_EP{w}", (g,), (g,), (), ()),
            AxisAssignment(f"TP1_Dense_EP{w}", (), (g,), (), (g,)),
            AxisAssignment(f"TP1_Dense_EP{w}_CP{w}", (), (g,), (g,), ()),
        )
    na, ga = names[0], names[1]
    both = (na, ga)
    ns, gs = mesh.axis(na).size, mesh.axis(ga).size
    ws = ns * gs
    return (
        AxisAssignment(f"DP{ws}_TP1_EP1", (), (), (), both),
        AxisAssignment(f"DP{ns}_x_TP{gs}_EP{gs}", (ga,), (ga,), (), (na,)),
        AxisAssignment(f"TP{ws}_EP{ws}", both, both, (), ()),
        AxisAssignment(f"TP1_Dense_EP{gs}_DP{ws}", (), (ga,), (), both),
        AxisAssignment(f"TP1_Dense_EP{ws}_DP{ws}", (), both, (), both),
        AxisAssignment(f"TP1_Dense_EP{ws}_CP{gs}_DP{ns}", (), both, (ga,), (na,)),
        AxisAssignment(f"TP1_Dense_EP{gs}_CP{gs}_DP{ns}", (), (ga,), (ga,), (na,)),
        AxisAssignment(f"TP1_Dense_EP{ws}_CP{ws}", (), both, both, ()),
    )


def build_typed_layer_graph(assign: AxisAssignment, tenancy: TenancyConfig, wire_codec: str, *, is_global_layer: bool, model: ModelWeightSpec | None = None) -> TypedLayerGraph:
    h = model.hidden_size if model else 2816
    nh = model.num_heads if model else 16
    hd = (model.global_head_dim if is_global_layer else model.sliding_head_dim) if model else (512 if is_global_layer else 256)
    keqv = is_global_layer and (model.global_k_eq_v if model else True)
    has_moe = (model.expert_moe_bytes > 0 and model.moe_topk > 0) if model else True
    topk = model.moe_topk if model else 8
    dp = PlacementSpec.shard(0, *assign.dp_axes) if assign.dp_axes else PlacementSpec.replicated()
    t_h = TensorType(("B", h), dp)
    kv_c = tenancy.global_kv_codec if is_global_layer else tenancy.sliding_kv_codec
    kv_v = KVViewSpec(KVViewMode.SHARED_PAYLOAD_DUAL_VIEW, has_k_norm=True, has_k_rope=True) if keqv else None
    ap = PlacementSpec(dp.dim_map + (((1, assign.tp_axes),) if assign.tp_axes else ()))
    a_out = TensorType(("B", nh, hd), ap, ReductionState.partial_online_softmax(*assign.cp_axes) if assign.cp_axes else ReductionState.concrete(), kv_view=kv_v)
    o_in = replace(a_out, reduction=ReductionState.concrete())
    tp_part = TensorType(("B", h), dp, ReductionState.partial_sum(*assign.tp_axes) if assign.tp_axes else ReductionState.concrete())

    kv_expr = _resolve_stratum_codec(kv_c, head_dim=hd)
    kv_bases = kv_expr.unwrap_transforms().ortho_bases
    kv_basis_val = kv_bases[0].kind.value if kv_bases else ("rademacher_fwht" if isinstance(kv_expr, BlockSplitSum) else "none")
    nlist = [
        TypedIRNode("rms1", OpAlgebraicKind.ROW_REDUCE_NONLINEAR, ("x_in",), "h1", (t_h,), t_h),
        TypedIRNode("paged_attn", OpAlgebraicKind.PAGED_ATTENTION, ("h1",), "attn_o", (t_h,), a_out, attrs={"kv_codec": kv_c, "kv_codec_expr": kv_expr, "kv_basis": kv_basis_val, "independent_kv": not keqv}),
        TypedIRNode("o_proj", OpAlgebraicKind.CONTRACTION, ("attn_o",), "o_out", (o_in,), tp_part, wire_codec=wire_codec),
        TypedIRNode("rms2", OpAlgebraicKind.ROW_REDUCE_NONLINEAR, ("o_out",), "h2", (t_h,), t_h, wire_codec=wire_codec),
        TypedIRNode("dense_mlp", OpAlgebraicKind.CONTRACTION, ("h2",), "mlp_out", (t_h,), tp_part, wire_codec=wire_codec),
    ]
    if has_moe:
        outer_dp = tuple(a for a in assign.dp_axes if a not in assign.ep_axes)
        mp = PlacementSpec.shard(0, *outer_dp)
        if tenancy.ep_backend == "mesh_ipc_p2p":
            mi = mo = replace(t_h, placement=PlacementSpec((*mp.dim_map, ("expert", assign.ep_axes))))
        else:
            mi = replace(t_h, placement=mp)
            mo = replace(mi, reduction=ReductionState.partial_sum(*assign.ep_axes))
        nlist.extend([
            TypedIRNode("moe_experts", OpAlgebraicKind.MOE_BLOCK, ("h2",), "moe_out", (mi,), mo, wire_codec=wire_codec, top_k=topk),
            TypedIRNode("residual_add", OpAlgebraicKind.RESIDUAL_ADD, ("mlp_out", "moe_out"), "residual", (t_h, t_h), t_h, wire_codec=wire_codec, top_k=topk),
        ])
    else:
        nlist.append(TypedIRNode("residual_add", OpAlgebraicKind.RESIDUAL_ADD, ("h2", "mlp_out"), "residual", (t_h, t_h), t_h, wire_codec=wire_codec))
    nlist.append(TypedIRNode("post_norm", OpAlgebraicKind.ROW_REDUCE_NONLINEAR, ("residual",), "x_out", (t_h,), t_h, wire_codec=wire_codec))
    nodes = tuple(nlist)
    if has_moe and tenancy.ep_backend == "mesh_ipc_p2p":
        eff = MeshIRGraph([IRNode(0, 0, list(n.inputs), [n.output], effects=EffectSpec(reads=n.inputs, writes=(n.output,), mutates=("ep_peer_windows",) if n.op_kind == OpAlgebraicKind.MOE_BLOCK else ())) for n in nodes], {})
        eff.build_partial_order()
        di, mi_ = next(i for i, n in enumerate(nodes) if n.name == "dense_mlp"), next(i for i, n in enumerate(nodes) if n.name == "moe_experts")
        if eff.are_independent(di, mi_):
            sc = list(nodes)
            sc[mi_] = replace(nodes[mi_], attrs={**nodes[mi_].attrs, "stream_key": "moe", "wait_for": nodes[mi_].inputs})
            for i, n in enumerate(nodes):
                if nodes[mi_].output in n.inputs:
                    sc[i] = replace(n, attrs={**n.attrs, "wait_for": (nodes[mi_].output,)})
            nodes = tuple(sc)
    return TypedLayerGraph(f"{assign.label}_{'global' if is_global_layer else 'sliding'}", {"x_in": t_h}, nodes)


@dataclass(frozen=True)
class RegimeMetrics:
    regime_name: str
    step_ms: float
    compute_ms: float
    kv_attn_ms: float
    comm_ms: float
    lm_head_ms: float
    tok_s_stream: float
    tok_s_cluster: float
    tok_s_gpu: float
    collectives_per_step: int
    vram: VRAMBreakdown


@dataclass(frozen=True)
class ClusterPlan:
    plan_version: str
    model_id: str
    label: str
    assignment: AxisAssignment
    tenancy: TenancyConfig
    wire_codec: str
    mesh: DeviceMesh
    sliding_edges: tuple[tuple[str, str, tuple[ReshardMorphism, ...]], ...]
    global_edges: tuple[tuple[str, str, tuple[ReshardMorphism, ...]], ...]
    regime_metrics: tuple[RegimeMetrics, ...]
    quality_report: QualityBudgetReport
    weighted_objective_ms: float
    witnesses: tuple[EquivalenceWitness, ...]
    capabilities: RuntimeCapabilityMatrix = RuntimeCapabilityMatrix()
    model_spec: ModelWeightSpec | None = None
    acyclic_direct_schedule: AcyclicDirectSchedule | None = None

    @property
    def ep_backend(self) -> str:
        return self.tenancy.ep_backend

    @property
    def phase_peer_masks(self) -> tuple[dict[int, int], ...]:
        return tuple(dict(p.peer_masks) for p in self.acyclic_direct_schedule.phases) if self.acyclic_direct_schedule else ()

    @property
    def digest(self) -> str:
        payload = {
            "version": self.plan_version, "model": self.model_id, "label": self.label, "assignment": asdict(self.assignment),
            "tenancy": asdict(self.tenancy), "mesh_axes": [asdict(a) for a in self.mesh.axes], "capabilities": asdict(self.capabilities),
            "wire_codec": self.wire_codec, "ep_backend": self.ep_backend, "regimes": [asdict(m) for m in self.regime_metrics],
            "objective": self.weighted_objective_ms, "quality": asdict(self.quality_report), "witnesses": [asdict(w) for w in self.witnesses],
            "collectives": [[(u, v, [asdict(m) for m in ms]) for u, v, ms in es] for es in (self.sliding_edges, self.global_edges)],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]

    def metric(self, regime_name: str) -> RegimeMetrics:
        for m in self.regime_metrics:
            if m.regime_name == regime_name:
                return m
        raise KeyError(f"Regime {regime_name!r} not in ClusterPlan")

    def verify(self, model: ModelWeightSpec | None = None) -> None:
        t = self.tenancy
        if tuple(self.mesh.group_size(ax) for ax in (self.assignment.tp_axes, self.assignment.ep_axes, self.assignment.cp_axes, self.assignment.dp_axes)) != (t.tp_dense, t.ep_size, t.cp_size, t.dp_size):
            raise NoFeasiblePlanError("Tenancy sizes differ from assigned axes")
        if self.ep_backend not in self.capabilities.backends(self.assignment, self.mesh) or not self.capabilities.admits_wire(self.ep_backend, self.wire_codec):
            raise NoFeasiblePlanError("Runtime cannot execute this EP/CP/wire combination")
        if not self.quality_report.passes or any(not m.vram.fits for m in self.regime_metrics):
            raise NoFeasiblePlanError(f"ClusterPlan {self.label!r} violates quality or VRAM contract")
        eff_m = model if model is not None else self.model_spec
        for is_gl in (False, True):
            edges = run_weak_bisim_rewrites(build_typed_layer_graph(self.assignment, t, self.wire_codec, is_global_layer=is_gl, model=eff_m), self.mesh).edge_morphisms
            if tuple((u, v, ms) for (u, v), ms in edges.items() if ms) != (self.global_edges if is_gl else self.sliding_edges):
                raise NoFeasiblePlanError("Collectives differ from rewritten graph")

    def to_solved_tile_graph(
        self, alg_ir: AlgIR[Any], *, rank: int = 0, max_total_kl: float | None = None, max_iters: int = 3,
        enforce_weight_basis: bool = True, cluster: ClusterGraph | None = None, memory_budget_bytes: int | None = None, run_egraph: bool = True,
    ) -> JointSolvedPlan:
        from .graph_solver import solve_joint_cluster_and_tile_graph

        if not (0 <= rank < self.mesh.world_size):
            raise ValueError(f"rank {rank} out of range")
        caxes = [ax for ax in self.mesh.axes if ax.size > 1]
        return solve_joint_cluster_and_tile_graph(
            alg_ir, self.mesh.rank_node_arch(rank),
            max_total_kl=float(max_total_kl) if max_total_kl is not None else float(self.quality_report.max_total_kl),
            max_iters=max_iters, enforce_weight_basis=enforce_weight_basis,
            link_gbs=min((float(a.bw_gBps) for a in caxes), default=10.0),
            link_latency_us=max((float(a.latency_us) for a in caxes), default=1.5),
            cluster=cluster or (self.mesh.to_cluster_graph() if self.mesh.world_size > 1 else None),
            src_rank=rank, memory_budget_bytes=memory_budget_bytes, run_egraph=run_egraph,
        )


def _estimate_regime_metrics(
    model: ModelWeightSpec, assign: AxisAssignment, tenancy: TenancyConfig, moe_side: bool,
    mesh: DeviceMesh, reg: WorkloadRegime, sw_e: Mapping[tuple[str, str], tuple[ReshardMorphism, ...]], gl_e: Mapping[tuple[str, str], tuple[ReshardMorphism, ...]],
) -> RegimeMetrics:
    vram = compute_vram_breakdown(model, tenancy, mesh, reg)
    bs_rep = max(1, (reg.batch_seqs + tenancy.dp_size - 1) // tenancy.dp_size)
    mt, h, gib = bs_rep * reg.query_tokens_per_seq, model.hidden_size, 1024**3
    ref = min((mesh.rank_node_arch(r) for r in range(mesh.world_size)), key=lambda n: n.total_dram_bw_gbs)
    hbw = ref.total_dram_bw_gbs
    dbw, mbw = hbw * ref.mem_bw_efficiency * 0.90, hbw * ref.mem_bw_efficiency * 0.84
    bf16_tf = ref.mma_tflops(HwOperand.BF16) or ref.alu_f32_tflops
    fp4_tf = ref.mma_tflops(HwOperand.FP4) or bf16_tf
    dense_ms = max((model.dense_attn_mlp_bytes / tenancy.tp_dense) / (dbw * 1e6), (mt * 2.2e9 * (model.dense_attn_mlp_bytes / int(1.10 * gib)) / tenancy.tp_dense) / (max(bf16_tf * 1.24, ref.alu_f32_tflops) * 1e9)) + 0.35

    ep_b = tuple(a for a in assign.dp_axes if a in assign.ep_axes)
    dp_in_ep = mesh.group_size(ep_b)
    ag_rs = tenancy.ep_backend == "ag_rs_bf16" and dp_in_ep > 1
    if model.expert_moe_bytes > 0 and model.moe_topk > 0:
        gt = ((reg.batch_seqs + tenancy.dp_size // dp_in_ep - 1) // (tenancy.dp_size // dp_in_ep)) * reg.query_tokens_per_seq if tenancy.ep_backend == "mesh_ipc_p2p" else mt * dp_in_ep
        act_f = 1.0 - (1.0 - min(1.0, model.moe_topk / 128.0)) ** gt
        m_tf = max(1.0, fp4_tf * (0.0187 if reg.query_tokens_per_seq == 1 else (0.0317 if tenancy.tp_dense == 1 else 0.0192)))
        moe_ms = max(((model.expert_moe_bytes / tenancy.ep_size) * act_f) / (mbw * 1e6), (gt if ag_rs else gt / tenancy.ep_size) * 6.2 * (model.expert_moe_bytes / int(13.43 * gib)) / m_tf) + 0.45
    else:
        moe_ms = 0.0

    eff_sw, q_am = (min(reg.ctx_len, model.sliding_window) if model.sliding_window > 0 else reg.ctx_len), min(8.0, float(reg.query_tokens_per_seq))
    sw_expr = _resolve_stratum_codec(tenancy.sliding_kv_codec, head_dim=model.sliding_head_dim)
    gl_expr = _resolve_stratum_codec(tenancy.global_kv_codec, head_dim=model.global_head_dim)
    hd_expr = _resolve_stratum_codec(tenancy.lm_head_codec, hidden_size=model.hidden_size)
    sw_ms = 0.0
    if model.num_sliding_layers > 0 and model.sliding_kv_heads > 0:
        sw_kb = model.num_sliding_layers * bs_rep * (eff_sw / tenancy.cp_size) * max(1, model.sliding_kv_heads // tenancy.tp_dense) * _kv_slot_bytes(sw_expr, model.sliding_head_dim, is_keqv=False) * (reg.query_tokens_per_seq / q_am)
        sw_ms = (sw_kb / (hbw * 0.715 * 1e6) + (0.23 if reg.query_tokens_per_seq == 1 else 0.35 * (reg.query_tokens_per_seq / 8.0))) if effective_bpe(sw_expr) <= 6.5 else (sw_kb / (hbw * 0.547 * 1e6) + 0.85)
    gl_ms = 0.0
    if model.num_global_layers > 0 and model.global_kv_heads > 0:
        gl_kb = model.num_global_layers * bs_rep * (reg.ctx_len / tenancy.cp_size) * max(1, model.global_kv_heads // tenancy.tp_dense) * _kv_slot_bytes(gl_expr, model.global_head_dim, is_keqv=model.global_k_eq_v) * (reg.query_tokens_per_seq / q_am)
        gl_bw = hbw * (0.681 if isinstance(gl_expr, BlockSplitSum) else 0.659)
        gl_ms = gl_kb / (gl_bw * 1e6) + 0.32
    lm_w = (model.embed_and_head_bytes / tenancy.tp_dense) * (effective_bpe(hd_expr) / 16.0)
    lm_ms = max(lm_w / (mbw * 1e6), (bs_rep * 2.0 * model.vocab_size * h / tenancy.tp_dense) / (max(bf16_tf * 1.43, ref.alu_f32_tflops) * 1e9)) + 0.08

    pay, comm_us, colls = mt * h * 2, 0.0, 0
    for lcnt, emap in ((model.num_sliding_layers, sw_e), (model.num_global_layers, gl_e)):
        lc, ln = 0.0, 0
        for ms in emap.values():
            for m in ms:
                if m.kind != CollectiveKind.LOCAL_SLICE:
                    is_ag = ag_rs and m.axes == ep_b and m.kind in (CollectiveKind.ALL_GATHER, CollectiveKind.REDUCE_SCATTER)
                    lc += m.estimate_comm_us(mesh, pay * dp_in_ep if is_ag else pay) + (3.0 if m.kind == CollectiveKind.ALL_REDUCE else 0.0) + (8.0 if is_ag else 0.0)
                    ln += 1
        comm_us += lcnt * lc
        colls += lcnt * ln
    if tenancy.tp_dense > 1:
        tp_ax = mesh.axis(assign.tp_axes[0])
        comm_us += tp_ax.latency_us + (bs_rep * model.vocab_size * 2 / tenancy.tp_dense) / (tp_ax.bw_gBps * 1e3)
        colls += 1
    comm_ms = comm_us / 1000.0 + (0.66 if ag_rs else 0.0)
    cpre = (4.0 + (bs_rep * reg.query_tokens_per_seq * (model.num_sliding_layers * model.num_heads * model.sliding_head_dim * eff_sw + model.num_global_layers * model.num_heads * model.global_head_dim * reg.ctx_len) * 4.0 / (tenancy.tp_dense * tenancy.cp_size)) / (160.0 * 1e9)) if reg.query_tokens_per_seq > 1 else 0.0
    pffn = 0.60 * dense_ms if moe_side else 0.0
    comp_ms = dense_ms - pffn + max(pffn, moe_ms) + cpre
    step_ms = comp_ms + sw_ms + gl_ms + comm_ms + lm_ms + 0.70
    t_cl = (reg.batch_seqs * reg.query_tokens_per_seq) / (step_ms / 1000.0)
    return RegimeMetrics(reg.name, step_ms, comp_ms, sw_ms + gl_ms, comm_ms, lm_ms, reg.query_tokens_per_seq / (step_ms / 1000.0), t_cl, t_cl / mesh.world_size, colls, vram)


def solve_cluster_plans(
    model: ModelWeightSpec, mesh: DeviceMesh, regimes: tuple[WorkloadRegime, ...], *,
    quality_contract: QualityBudgetContract | None = None, sliding_kv_candidates: tuple[str, ...] | None = None,
    global_kv_candidates: tuple[str, ...] | None = None, lm_head_candidates: tuple[str, ...] | None = None,
    wire_codec_candidates: tuple[str, ...] = ("bf16", "had6_pk", "sp2_had4", "nvfp4_pk"),
    assignments: tuple[AxisAssignment, ...] | None = None, capabilities: RuntimeCapabilityMatrix | None = None, dma_caps: Any = None,
) -> list[ClusterPlan]:
    if not regimes:
        raise ValueError("regimes must be non-empty")
    caps, qc = capabilities or RuntimeCapabilityMatrix(), quality_contract or QualityBudgetContract()
    sw_cands = sliding_kv_candidates or (("fp8", "had6_pk", "had4") if model.num_sliding_layers > 0 else ("bf16",))
    gl_bs_lbl = make_fractional_rope_kv_codec(model.global_head_dim).label()
    gl_cands = global_kv_candidates or (("had6_pk", gl_bs_lbl) if model.global_k_eq_v else ("fp8", "bf16"))
    hd_bs_lbl = make_lm_head_block_split_codec(model.hidden_size).label()
    hd_cands = lm_head_candidates or ("bf16", hd_bs_lbl)
    if assignments is not None:
        cands = assignments
    else:
        raw = enumerate_axis_assignments(mesh)
        if model.expert_moe_bytes > 0:
            cands = raw
        else:
            seen, dens = set(), []
            for a in raw:
                if (k := (a.tp_axes, a.cp_axes, a.dp_axes)) in seen:
                    continue
                seen.add(k)
                if a.ep_axes:
                    tpn, cpn, dpn = mesh.group_size(a.tp_axes), mesh.group_size(a.cp_axes), mesh.group_size(a.dp_axes)
                    lbl = "_".join(([f"DP{dpn}"] if dpn > 1 else []) + [f"TP{tpn}"] + ([f"CP{cpn}"] if cpn > 1 else []) + ["EP1"])
                    dens.append(AxisAssignment(lbl, a.tp_axes, (), a.cp_axes, a.dp_axes))
                else:
                    dens.append(a)
            cands = tuple(dens)
    acyc = solve_cluster_acyclic_direct_schedule(mesh, msg_bytes=max(4096, max(1, regimes[0].batch_seqs * regimes[0].query_tokens_per_seq) * model.hidden_size * 2), dma_caps=dma_caps) if (mesh.topology and len(mesh.topology.nodes) >= 2) else None
    feasible: list[ClusterPlan] = []
    for assign in cands:
        tp, ep, cp, dp = (mesh.group_size(ax) for ax in (assign.tp_axes, assign.ep_axes, assign.cp_axes, assign.dp_axes))
        has_comm = (tp > 1) or (ep > 1) or (cp > 1)
        for backend, wr in product(caps.backends(assign, mesh), wire_codec_candidates):
            if not caps.admits_wire(backend, wr) or (not has_comm and wr != "bf16"):
                continue
            ws = ipc_peer_workspace(max(((r.batch_seqs + dp - 1) // dp) * r.query_tokens_per_seq for r in regimes), ep, wr, hidden=model.hidden_size, top_k=model.moe_topk) if backend == "mesh_ipc_p2p" else None
            for sw, gl, hd in product(sw_cands, gl_cands, hd_cands):
                ten = TenancyConfig(tp, ep, cp, dp, sw, gl, hd, ep_backend=backend, ipc_workspace=ws)
                if any(not compute_vram_breakdown(model, ten, mesh, r).fits for r in regimes):
                    continue
                qrep = evaluate_quality_budget(ten, wr, qc, has_wire_collectives=has_comm)
                if not qrep.passes:
                    continue
                sw_rw = run_weak_bisim_rewrites(build_typed_layer_graph(assign, ten, wr, is_global_layer=False, model=model), mesh)
                gl_rw = run_weak_bisim_rewrites(build_typed_layer_graph(assign, ten, wr, is_global_layer=True, model=model), mesh)
                moe_side = any(n.attrs.get("stream_key") == "moe" for n in sw_rw.graph.nodes)
                mets = [_estimate_regime_metrics(model, assign, ten, moe_side, mesh, r, sw_rw.edge_morphisms, gl_rw.edge_morphisms) for r in regimes]
                if any(r.latency_sla_ms is not None and m.step_ms > r.latency_sla_ms for r, m in zip(regimes, mets)):
                    continue
                hd_m = evaluate_operator_moments(_resolve_stratum_codec(hd, hidden_size=model.hidden_size))
                sw_m = evaluate_operator_moments(_resolve_stratum_codec(sw, head_dim=model.sliding_head_dim))
                gl_m = evaluate_operator_moments(_resolve_stratum_codec(gl, head_dim=model.global_head_dim))
                is_bs_hd = isinstance(_resolve_stratum_codec(hd, hidden_size=model.hidden_size), BlockSplitSum)
                wits = (*sw_rw.witnesses, *gl_rw.witnesses, EquivalenceWitness("truth_relative_refinement" if is_bs_hd else "bounded_rounding", f"lm_head:{hd}", hd_m.snr_db, 0.0), EquivalenceWitness("approx_variant", f"kv:{gl}+{sw}_wire:{wr}", min(sw_m.snr_db, gl_m.snr_db), qrep.total_weighted_kl))
                feasible.append(ClusterPlan(
                    "mesh_cluster_plan_v1", model.model_id, f"{assign.label}|{gl}+{sw}|{hd}|w={wr}|ep={backend}", assign, ten, wr, mesh,
                    tuple((u, v, m) for (u, v), m in sw_rw.edge_morphisms.items() if m),
                    tuple((u, v, m) for (u, v), m in gl_rw.edge_morphisms.items() if m),
                    tuple(mets), qrep, sum(r.priority_weight * m.step_ms for r, m in zip(regimes, mets)), wits, caps, model, acyc if has_comm else None,
                ))
    if not feasible:
        raise NoFeasiblePlanError(f"No feasible ClusterPlan for {model.model_id} on {mesh.world_size} ranks")
    return sorted(feasible, key=lambda p: p.weighted_objective_ms)


def pareto_frontier(plans: list[ClusterPlan], regime_name: str) -> list[ClusterPlan]:
    scored = [(p.metric(regime_name), p) for p in plans]
    front = [pi for mi, pi in scored if not any(pj is not pi and mj.tok_s_gpu >= mi.tok_s_gpu and mj.tok_s_stream >= mi.tok_s_stream and (mj.tok_s_gpu > mi.tok_s_gpu or mj.tok_s_stream > mi.tok_s_stream) for mj, pj in scored)]
    return sorted(front, key=lambda p: p.metric(regime_name).tok_s_gpu)


@dataclass(frozen=True)
class HeterogeneousCutPlan:
    nodes: tuple[object, ...]
    role: str
    bottleneck_gbs: float
    diameter_us: float
    wire_codec: str
    comm_time_us: float


@dataclass(frozen=True)
class HeterogeneousClusterPlan:
    connected: bool
    tight_subgroups: tuple[tuple[object, ...], ...]
    node_weight_codecs: dict[object, CodecExpr]
    node_shares: dict[object, float]
    node_local_us: dict[object, float]
    subgroup_plans: tuple[HeterogeneousCutPlan, ...]
    global_cut_plan: HeterogeneousCutPlan
    step_time_us: float
    acyclic_direct_schedule: AcyclicDirectSchedule | None = None

    @property
    def phase_peer_masks(self) -> tuple[dict[int, int], ...]:
        return tuple(dict(p.peer_masks) for p in self.acyclic_direct_schedule.phases) if self.acyclic_direct_schedule else ()


def solve_cluster_acyclic_direct_schedule(cluster_or_mesh: ClusterGraph | DeviceMesh | TopologyGraph, *, ranks: Sequence[Any] | None = None, msg_bytes: int = 8 * 1024 * 1024, dma_caps: Any = None, compute_us: float | None = None) -> AcyclicDirectSchedule:
    if isinstance(cluster_or_mesh, TopologyGraph):
        topo, er = cluster_or_mesh, tuple(cluster_or_mesh.nodes if ranks is None else ranks)
    elif isinstance(cluster_or_mesh, ClusterGraph):
        topo, er = cluster_or_mesh.topology, tuple(cluster_or_mesh.node_ids if ranks is None else ranks)
    else:
        topo = cluster_or_mesh.topology
        if topo is None:
            return solve_acyclic_direct_phases(TopologyGraph((), []), (), msg_bytes=msg_bytes, dma_caps=dma_caps, compute_us=compute_us)
        er = tuple(ranks) if ranks is not None else (tuple(range(cluster_or_mesh.world_size)) if all(r in topo.nodes for r in range(cluster_or_mesh.world_size)) else tuple(topo.nodes[: cluster_or_mesh.world_size]))
    return solve_acyclic_direct_phases(topo, er, msg_bytes=msg_bytes, dma_caps=dma_caps, compute_us=compute_us)


def solve_heterogeneous_cluster_plan(
    cluster: ClusterGraph, *, m: int, n_total: int, k: int, total_resident_bytes: float = 0.0,
    max_weight_kl: float = 0.015, max_wire_kl: float = 0.010,
    candidate_weight_codecs: tuple[CodecExpr, ...] | None = None,
    candidate_wire_codecs: tuple[CodecExpr | str, ...] | None = None,
    basis_hoisted: bool = True, dma_caps: Any = None,
) -> HeterogeneousClusterPlan:
    ids = cluster.node_ids
    if not cluster.is_connected(ids):
        raise NoFeasiblePlanError(f"ClusterGraph {ids} is disconnected")
    tight, probe_n = cluster.discover_tight_subgroups(), max(64, n_total // max(1, len(ids)))
    ncodecs: dict[object, CodecExpr] = {}
    for nid in ids:
        arch = cluster.node_arch(nid)
        if candidate_weight_codecs is not None:
            pool_w: Sequence[CodecExpr] = candidate_weight_codecs
        else:
            fr = synthesize_codec_frontier(arch, max_bulk_bpe=4.5, allow_high_prec_fallback=True, m=m, n=probe_n, k=k)
            pool_w = tuple(pt.expr for pt in fr) or (ATOM_WIRE_BF16,)
        elig = [ex for ex in pool_w if evaluate_operator_moments(ex).analytical_kl(depth_L=1) <= max_weight_kl] or list(pool_w)
        ncodecs[nid] = min(elig, key=lambda ex: derive_local_linear_cost(arch, codec_expr_structure(ex), m, probe_n, k, basis_hoisted=basis_hoisted).time_us)
    nstructs = {nid: codec_expr_structure(c) for nid, c in ncodecs.items()}
    shares = derive_heterogeneous_shares(cluster, ids, nstructs, m=m, n_total=n_total, k=k, total_resident_bytes=total_resident_bytes)
    lus = {nid: round(derive_local_linear_cost(cluster.node_arch(nid), nstructs[nid], m, max(64, int(round(n_total * shares[nid]))), k, basis_hoisted=basis_hoisted).time_us, 3) for nid in ids}

    def _best_wire(sub: tuple[object, ...], role: str) -> HeterogeneousCutPlan:
        if candidate_wire_codecs is not None:
            w_exprs = [_resolve_stratum_codec(w) for w in candidate_wire_codecs]
        else:
            arch0 = cluster.node_arch(sub[0])
            bn = max(0.1, cluster.topology.bottleneck_rate_gbs(sub))
            lat = cluster.subgroup_diameter_us(sub)
            sel = select_wire_codec_expr(max(128, int(m) * int(k) * 2), bn, lat, node=arch0, max_kl=max_wire_kl)
            w_exprs = [sel.payload, ATOM_WIRE_BF16, OrthoWrap(RAD_FWHT64_BASIS, SparseOutlierSplit(2, 64, ATOM_WIRE_BF16, ATOM_INT4)), OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8)]
        scored = []
        for ex in w_exprs:
            if evaluate_operator_moments(ex).analytical_kl(depth_L=1) <= max_wire_kl + 1e-12:
                has_had = any(b.is_hadamard for b in ex.unwrap_transforms().ortho_bases)
                cost = derive_cut_comm_cost(cluster, sub, m * k, codec_expr_structure(ex), op_kind="allreduce", shares=shares, basis_hoisted=basis_hoisted and has_had)
                scored.append((cost, codec_expr_to_wire_codec_name(ex)))
        if not scored:
            cost = derive_cut_comm_cost(cluster, sub, m * k, codec_expr_structure(ATOM_WIRE_BF16), op_kind="allreduce", shares=shares, basis_hoisted=False)
            scored.append((cost, "bf16"))
        bc, bw = min(scored, key=lambda x: x[0].time_us)
        return HeterogeneousCutPlan(sub, role, round(bc.bottleneck_gbs, 2), round(cluster.subgroup_diameter_us(sub), 2), bw, round(bc.time_us, 3))

    subs, glob, max_l = tuple(_best_wire(g, "tight_tp") for g in tight), _best_wire(ids, "thin_cut_comm"), max(lus.values(), default=0.0)
    acyc = solve_acyclic_direct_phases(cluster.topology, ids, msg_bytes=max(4096, int(m) * int(k) * 2), dma_caps=dma_caps, compute_us=max_l)
    return HeterogeneousClusterPlan(True, tight, ncodecs, {nid: round(shares[nid], 4) for nid in ids}, lus, subs, glob, round(max_l + glob.comm_time_us, 3), acyc)


@dataclass(frozen=True)
class ClusterFwdBwdPlan:
    mesh: DeviceMesh
    forward_plan: ClusterPlan
    tp_fwd_plan: CollectivePlan
    tp_bwd_plan: CollectivePlan
    cp_fwd_plan: CollectivePlan | None
    cp_bwd_plan: CollectivePlan | None
    cp_decompositions: tuple[AdjointCollectiveDecomposition, ...]
    ssm_scan_fwd: TileTransferGraph | None
    ssm_scan_bwd: TileTransferGraph | None
    sliding_adjoint: AdjointSchedulePlan
    global_adjoint: AdjointSchedulePlan
    egraph_fwd_comm: EGraphOptimizedCommPlan
    egraph_bwd_comm: EGraphOptimizedCommPlan
    selected_fwd_wire_codec: str
    selected_bwd_wire_codec: str
    fwd_step_ms: float
    bwd_step_ms: float
    total_step_ms: float
    witnesses: tuple[EquivalenceWitness, ...]


def solve_cluster_fwd_bwd_plan(
    model: ModelWeightSpec, mesh: DeviceMesh, regimes: tuple[WorkloadRegime, ...], *,
    quality_contract: QualityBudgetContract | None = None, capabilities: RuntimeCapabilityMatrix | None = None,
    assignments: tuple[AxisAssignment, ...] | None = None, fwd_plan: ClusterPlan | None = None,
    tp_axes: tuple[str, ...] | None = None, cp_axes: tuple[str, ...] | None = None,
    include_cp: bool = True, include_ssm_scan: bool = True, ssm_d_state: int = 64, ssm_gain_mode: str = "scalar",
    codec_exprs: Mapping[str, CodecExpr] | None = None, max_kl_budget: float | None = None, require_lyapunov_stable: bool = True,
) -> ClusterFwdBwdPlan:
    from .graph_solver import derive_adjoint_schedule, optimize_comm_plan_with_egraph

    if not regimes:
        raise ValueError("regimes must be non-empty")
    qc = quality_contract or QualityBudgetContract()
    eff_kl = qc.max_total_kl if max_kl_budget is None else float(max_kl_budget)
    fp = fwd_plan or solve_cluster_plans(model, mesh, regimes, quality_contract=qc, capabilities=capabilities, assignments=assignments)[0]
    r0 = regimes[0]
    mt = max(1, max(1, (r0.batch_seqs + fp.tenancy.dp_size - 1) // max(1, fp.tenancy.dp_size)) * r0.query_tokens_per_seq)
    lb = float(max(4096, mt * model.hidden_size * 2))
    sw_adj = derive_adjoint_schedule(CollectivePlan(f"{fp.label}_sliding", tuple(m for _, _, ms in fp.sliding_edges for m in ms if m.kind != CollectiveKind.LOCAL_SLICE)), mesh=mesh, logical_bytes=lb)
    gl_adj = derive_adjoint_schedule(CollectivePlan(f"{fp.label}_global", tuple(m for _, _, ms in fp.global_edges for m in ms if m.kind != CollectiveKind.LOCAL_SLICE)), mesh=mesh, logical_bytes=lb)

    act_ax = tuple(ax.name for ax in mesh.axes if ax.size > 1)
    etp = tp_axes if tp_axes is not None else (fp.assignment.tp_axes or ((act_ax[-1],) if act_ax else ()))
    if etp and mesh.group_size(etp) > 1:
        tp_f = CollectivePlan(f"{model.model_id}_tp_fwd", (ReshardMorphism(CollectiveKind.ALL_GATHER, etp, -1, ALG_NONE, fp.wire_codec, red_op=RED_NONE), ReshardMorphism(CollectiveKind.REDUCE_SCATTER, etp, 0, ALG_C0_COMM, fp.wire_codec, red_op=RED_SUM_F32)))
        tp_b = adjoint_collective_plan(tp_f)
    else:
        tp_f = tp_b = CollectivePlan(f"{model.model_id}_tp_none", ())
    ecp = cp_axes if cp_axes is not None else (fp.assignment.cp_axes or (act_ax if include_cp and act_ax else ()))
    cp_f = cp_b = None
    cp_d: tuple[AdjointCollectiveDecomposition, ...] = ()
    if include_cp and ecp and mesh.group_size(ecp) > 1:
        cp_f = CollectivePlan(f"{model.model_id}_cp_c1_fwd", (ReshardMorphism(CollectiveKind.HIER_SOFTMAX_REDUCE, ecp, 1, ALG_C1_LIFTED, fp.wire_codec, red_op=RED_ONLINE_SOFTMAX_F32),))
        ca_ = derive_adjoint_schedule(cp_f, mesh=mesh, logical_bytes=lb)
        cp_b, cp_d = ca_.backward_collective_plans[0], ca_.decompositions
    ssm_f = pass_schedule_prefix_scan_c2(ranks=mesh.world_size, num_rows=mt, row_elems=int(ssm_d_state), direction="forward", gain_mode=ssm_gain_mode, fabric=mesh.interconnect_fabric, collective_id=f"{model.model_id}_ssm_c2") if (include_ssm_scan and int(ssm_d_state) > 0) else None
    ssm_b = derive_adjoint_schedule(ssm_f).backward_tile_graphs[0] if ssm_f is not None else None

    ra = mesh.axes[0] if mesh.axes else None
    lg, ll = (float(ra.bw_gBps), float(ra.latency_us)) if ra else (29.5, 1.5)
    ecs = dict(codec_exprs) if codec_exprs is not None else {
        "bf16": WireCodecExpr(ATOM_WIRE_BF16, link_gbs=lg, latency_us=ll),
        "had_int8": WireCodecExpr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8), link_gbs=lg, latency_us=ll),
        "had_int6": WireCodecExpr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), link_gbs=lg, latency_us=ll),
        "had_int4": WireCodecExpr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4), link_gbs=lg, latency_us=ll),
        "fp8": WireCodecExpr(ATOM_FP8_E4M3, link_gbs=lg, latency_us=ll),
    }
    ef = optimize_comm_plan_with_egraph((*tp_f.ops, *(cp_f.ops if cp_f else ())), mesh, ecs, logical_bytes=lb, max_kl_budget=eff_kl, require_lyapunov_stable=require_lyapunov_stable)
    eb = optimize_comm_plan_with_egraph((*tp_b.ops, *(cp_b.ops if cp_b else ())), mesh, ecs, logical_bytes=lb, max_kl_budget=eff_kl, require_lyapunov_stable=require_lyapunov_stable)
    m0 = fp.metric(r0.name)
    b_ms = round(2.0 * m0.compute_ms + 1.5 * m0.kv_attn_ms + max(m0.comm_ms, max(1, model.num_sliding_layers + model.num_global_layers) * eb.extracted_cost_us / 1000.0) + m0.lm_head_ms, 4)
    return ClusterFwdBwdPlan(mesh, fp, tp_f, tp_b, cp_f, cp_b, cp_d, ssm_f, ssm_b, sw_adj, gl_adj, ef, eb, ef.selected_codec, eb.selected_codec, round(m0.step_ms, 4), b_ms, round(m0.step_ms + b_ms, 4), (*fp.witnesses, *ef.witnesses, *eb.witnesses))


def solve_cluster_to_tile_graphs(
    plan: ClusterPlan, alg_ir: AlgIR[Any] | Mapping[int, AlgIR[Any]], *, ranks: Sequence[int] | None = None,
    max_total_kl: float | None = None, max_iters: int = 3, enforce_weight_basis: bool = True,
    cluster: ClusterGraph | None = None, memory_budget_bytes: int | None = None, run_egraph: bool = True,
) -> dict[int, JointSolvedPlan]:
    tranks = tuple(int(r) for r in ranks) if ranks is not None else tuple(range(plan.mesh.world_size))
    ec = cluster or (plan.mesh.to_cluster_graph() if plan.mesh.world_size > 1 else None)
    dedup = (ec is None) or (not plan.mesh.is_heterogeneous and plan.mesh.topology is None)
    out, memo = {}, {}
    for r in tranks:
        ra = alg_ir[r] if isinstance(alg_ir, Mapping) else alg_ir
        k = (plan.mesh.rank_node_arch(r).sku_id, ra.structural_hash())
        out[r] = memo[k] if (dedup and k in memo) else memo.setdefault(k, plan.to_solved_tile_graph(ra, rank=r, max_total_kl=max_total_kl, max_iters=max_iters, enforce_weight_basis=enforce_weight_basis, cluster=ec, memory_budget_bytes=memory_budget_bytes, run_egraph=run_egraph))
    return out
