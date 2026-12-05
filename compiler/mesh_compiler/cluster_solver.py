# SPDX-License-Identifier: Apache-2.0
"""P3: Stratum-Factored Joint (Placement, Collective, Codec) Optimizer & ClusterPlan.

See design/SPEC-aot-placement-collective-bisimulation.md, sections 4–6.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from itertools import product
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from .algebra import (
    ALG_C0_COMM,
    ALG_C1_LIFTED,
    ALG_NONE,
    RED_NONE,
    RED_ONLINE_SOFTMAX_F32,
    RED_SUM_F32,
)
from .bisim_rewrites import run_weak_bisim_rewrites
from .codec_algebra import (
    ATOM_FP8_E4M3,
    ATOM_INT4,
    ATOM_INT6,
    ATOM_INT8,
    ATOM_WIRE_BF16,
    RAD_FWHT64_BASIS,
    CodecExpr,
    OrthoWrap,
    WireCodecExpr,
)
from .codec_registry import (
    CODEC_DEFINITIONS,
    STORAGE_CODEC_STRUCTURES,
    STORAGE_CODEC_TO_CANONICAL,
    EffectSpec,
    EquivalenceWitness,
    KVViewMode,
    KVViewSpec,
    NoFeasiblePlanError,
    StorageCodec,
)
from .hardware_model import (
    ClusterGraph,
    HwOperand,
    NodeArch,
    derive_cut_comm_cost,
    derive_heterogeneous_shares,
    derive_local_linear_cost,
)
from .numerics_ir import IRNode, MeshIRGraph, build_node_kernel_specs
from .placement_ir import (
    AdjointCollectiveDecomposition,
    CollectiveKind,
    CollectivePlan,
    DeviceMesh,
    OpAlgebraicKind,
    PlacementSpec,
    ReductionState,
    ReshardMorphism,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
    adjoint_collective_plan,
)
from .tile_monoid_ir import TileTransferGraph, pass_schedule_prefix_scan_c2
from .topology import (
    AcyclicDirectPhase,
    AcyclicDirectSchedule,
    DirectPhaseEdge,
    TopologyGraph,
    solve_acyclic_direct_phases,
)
from .vram_capacity import (
    ModelWeightSpec,
    TenancyConfig,
    VRAMBreakdown,
    WorkloadRegime,
    compute_vram_breakdown,
    ipc_peer_workspace,
    kv_slot_bytes_per_head,
)

if TYPE_CHECKING:
    from .graph_solver import AdjointSchedulePlan, EGraphOptimizedCommPlan, JointSolvedPlan
    from .magnitude_ir import AlgIR


@dataclass(frozen=True)
class QualityBudgetContract:
    """Compositional quality contract across model strata."""

    max_total_kl: float = 0.012
    min_sliding_kv_snr_db: float = 18.0
    min_global_kv_snr_db: float = 24.0
    min_lm_head_snr_db: float = 20.0
    min_wire_snr_db: float = 20.0
    # Calibrated sensitivity weights per stratum
    w_sliding_kv: float = 1.0
    w_global_kv: float = 1.0
    w_lm_head: float = 1.0
    w_wire_comm: float = 0.25


@dataclass(frozen=True)
class QualityBudgetReport:
    """Proven compositional KL & minimum SNR margin for a candidate plan."""

    total_weighted_kl: float
    max_total_kl: float
    min_snr_margin_db: float
    stratum_codecs: tuple[
        tuple[str, str, float, float], ...
    ]  # (stratum, codec, kl, snr_db)
    passes: bool


def evaluate_quality_budget(
    tenancy: TenancyConfig,
    wire_codec: str,
    contract: QualityBudgetContract,
    *,
    has_wire_collectives: bool,
) -> QualityBudgetReport:
    sw_c = CODEC_DEFINITIONS[tenancy.sliding_kv_codec]
    gl_c = CODEC_DEFINITIONS[tenancy.global_kv_codec]
    hd_c = CODEC_DEFINITIONS[tenancy.lm_head_codec]
    wr_c = CODEC_DEFINITIONS[wire_codec]

    # truth_relative_refinement (lm_head_bs_lt8_v1) contributes 0 net KL penalty vs BF16
    hd_kl = (
        0.0 if tenancy.lm_head_codec in ("bf16", "lm_head_bs_lt8_v1") else hd_c.kl_ref
    )
    wr_kl = wr_c.kl_ref if has_wire_collectives else 0.0
    total_kl = (
        contract.w_sliding_kv * sw_c.kl_ref
        + contract.w_global_kv * gl_c.kl_ref
        + contract.w_lm_head * hd_kl
        + contract.w_wire_comm * wr_kl
    )
    margins = [
        sw_c.snr_db - contract.min_sliding_kv_snr_db,
        gl_c.snr_db - contract.min_global_kv_snr_db,
        (100.0 if tenancy.lm_head_codec == "bf16" else hd_c.snr_db)
        - contract.min_lm_head_snr_db,
    ]
    if has_wire_collectives and wire_codec != "bf16":
        margins.append(wr_c.snr_db - contract.min_wire_snr_db)
    min_margin = min(margins)
    passes = (total_kl <= contract.max_total_kl) and (min_margin >= 0.0)
    strata = (
        ("sliding_kv", tenancy.sliding_kv_codec, sw_c.kl_ref, sw_c.snr_db),
        ("global_kv", tenancy.global_kv_codec, gl_c.kl_ref, gl_c.snr_db),
        ("lm_head", tenancy.lm_head_codec, hd_kl, hd_c.snr_db),
        (
            "wire_comm",
            wire_codec if has_wire_collectives else "none",
            wr_kl,
            wr_c.snr_db,
        ),
    )
    return QualityBudgetReport(
        total_weighted_kl=total_kl,
        max_total_kl=contract.max_total_kl,
        min_snr_margin_db=min_margin,
        stratum_codecs=strata,
        passes=passes,
    )


@dataclass(frozen=True)
class AxisAssignment:
    """Maps logical parallelism roles to concrete ``DeviceMesh`` axis tuples."""

    label: str
    tp_axes: tuple[str, ...]
    ep_axes: tuple[str, ...]
    cp_axes: tuple[str, ...]
    dp_axes: tuple[str, ...]


@dataclass(frozen=True)
class RuntimeCapabilityMatrix:
    """Executable transport combinations advertised to the compiler."""

    allow_mesh_ipc_p2p: bool = False
    allow_experimental_wire_codecs: bool = False
    allow_metal_rdma_ep: bool = False
    metal_wire_codecs: tuple[str, ...] = ("bf16", "had_int8", "had_int6_pk")

    def backends(self, assign: AxisAssignment, mesh: DeviceMesh) -> tuple[str, ...]:
        if mesh.group_size(assign.cp_axes) != 1:
            return ()
        if mesh.group_size(assign.ep_axes) == 1:
            return ("none",)
        if (
            set(assign.ep_axes).issubset(assign.dp_axes)
            and all(mesh.axis(a).domain in ("tb5_rdma", "mesh0_one_sided_write") for a in assign.ep_axes)
        ):
            from .metal_ep_rdma import SUPPORTED_EP_SIZES

            if mesh.group_size(assign.ep_axes) in SUPPORTED_EP_SIZES:
                return ("metal_rdma_ep",)
        if (
            self.allow_mesh_ipc_p2p
            and set(assign.ep_axes).issubset(assign.dp_axes)
            and all(
                mesh.axis(a).domain in ("intra_node_pcie", "intra_node_nvlink")
                for a in assign.ep_axes
            )
        ):
            return ("mesh_ipc_p2p",)
        return ("metal_rdma_ep",) if all(mesh.axis(a).domain in ("tb5_rdma", "mesh0_one_sided_write") for a in assign.ep_axes) else ("ag_rs_bf16",)

    def admits_wire(self, backend: str, wire: str) -> bool:
        codec = CODEC_DEFINITIONS.get(wire)
        if backend == "metal_rdma_ep":
            return (
                self.allow_metal_rdma_ep
                and wire in self.metal_wire_codecs
                and (
                    wire == "bf16"
                    or (codec is not None and codec.family == "metal_activation_wire")
                )
            )
        return wire == "bf16" or (
            self.allow_experimental_wire_codecs
            and backend != "ag_rs_bf16"
            and codec is not None
            and codec.family == "activation_wire"
        )


def enumerate_axis_assignments(mesh: DeviceMesh) -> tuple[AxisAssignment, ...]:
    """Enumerate canonical physical axis factorings over ``mesh``."""
    names = tuple(ax.name for ax in mesh.axes)
    out: list[AxisAssignment] = []

    if mesh.world_size == 1:
        return (AxisAssignment("TP1_EP1_DP1", (), (), (), ()),)

    if len(names) == 1:
        g = names[0]
        return (
            AxisAssignment(f"DP{mesh.world_size}_TP1_EP1", (), (), (), (g,)),
            AxisAssignment(
                f"TP{mesh.world_size}_EP{mesh.world_size}", (g,), (g,), (), ()
            ),
            AxisAssignment(f"TP1_Dense_EP{mesh.world_size}", (), (g,), (), (g,)),
            AxisAssignment(
                f"TP1_Dense_EP{mesh.world_size}_CP{mesh.world_size}", (), (g,), (g,), ()
            ),
        )

    # 2D hierarchical mesh: (node, gpu) e.g. 2x2 = 4x RTX 5090
    node_ax, gpu_ax = names[0], names[1]
    both = (node_ax, gpu_ax)
    n_sz, g_sz = mesh.axis(node_ax).size, mesh.axis(gpu_ax).size
    w_sz = n_sz * g_sz
    out.extend(
        [
            # Pure DP (replicated weights on every GPU)
            AxisAssignment(f"DP{w_sz}_TP1_EP1", (), (), (), both),
            # Current production topology: per-node TP=g, EP=g, inter-node DP=n
            AxisAssignment(
                f"DP{n_sz}_x_TP{g_sz}_EP{g_sz}", (gpu_ax,), (gpu_ax,), (), (node_ax,)
            ),
            # Full cluster TP=w, EP=w
            AxisAssignment(f"TP{w_sz}_EP{w_sz}", both, both, (), ()),
            # Scaling Thesis #1: TP=1 Dense + Intra-Node Resident EP=g (zero inter-node
            # traffic!)
            AxisAssignment(f"TP1_Dense_EP{g_sz}_DP{w_sz}", (), (gpu_ax,), (), both),
            # Scaling Thesis #2: TP=1 Dense + Cluster Resident EP=w (full expert
            # tenancy!)
            AxisAssignment(f"TP1_Dense_EP{w_sz}_DP{w_sz}", (), both, (), both),
            # Scaling Thesis #3: TP=1 Dense + Resident EP=w + Intra-Node Hierarchical
            # CP=g
            AxisAssignment(
                f"TP1_Dense_EP{w_sz}_CP{g_sz}_DP{n_sz}", (), both, (gpu_ax,), (node_ax,)
            ),
            # Scaling Thesis #4: TP=1 Dense + Resident EP=g + Intra-Node Hierarchical
            # CP=g
            AxisAssignment(
                f"TP1_Dense_EP{g_sz}_CP{g_sz}_DP{n_sz}",
                (),
                (gpu_ax,),
                (gpu_ax,),
                (node_ax,),
            ),
            # Scaling Thesis #5: TP=1 Dense + Resident EP=w + Full Hierarchical CP=w
            AxisAssignment(f"TP1_Dense_EP{w_sz}_CP{w_sz}", (), both, both, ()),
        ]
    )
    return tuple(out)


def build_typed_layer_graph(
    assign: AxisAssignment,
    tenancy: TenancyConfig,
    wire_codec: str,
    *,
    is_global_layer: bool,
    model: ModelWeightSpec | None = None,
) -> TypedLayerGraph:
    """Construct the coarse typed MeshIR layer graph for a candidate placement + codec.

    Collectives are NEVER hardcoded here: ``type_check_graph`` derives every
    AllReduce, AllToAllDispatch/Combine, and HierSoftmaxReduce(ALG_C1_LIFTED)
    purely from the producer/consumer ``TensorType``s!
    """
    hidden_size = model.hidden_size if model is not None else 2816
    num_heads = model.num_heads if model is not None else 16
    head_dim = (
        (model.global_head_dim if is_global_layer else model.sliding_head_dim)
        if model is not None
        else (512 if is_global_layer else 256)
    )
    global_k_eq_v = model.global_k_eq_v if model is not None else True
    has_moe = (
        (model.expert_moe_bytes > 0 and model.moe_topk > 0)
        if model is not None
        else True
    )
    moe_topk = model.moe_topk if model is not None else 8

    dp_place = (
        PlacementSpec.shard(0, *assign.dp_axes)
        if assign.dp_axes
        else PlacementSpec.replicated()
    )
    tp_axes = assign.tp_axes
    ep_axes = assign.ep_axes
    cp_axes = assign.cp_axes

    x_in = TensorType(shape=("B", hidden_size), placement=dp_place)
    # 1. Pre-attention RMSNorm (requires Concrete, unsharded hidden dim)
    rms1_t = TensorType(shape=("B", hidden_size), placement=dp_place)

    # 2. QKV + PagedAttention
    kv_codec = tenancy.global_kv_codec if is_global_layer else tenancy.sliding_kv_codec
    kv_cdef = CODEC_DEFINITIONS[kv_codec]
    is_keqv_layer = is_global_layer and global_k_eq_v
    kv_view = (
        KVViewSpec(
            mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW, has_k_norm=True, has_k_rope=True
        )
        if is_keqv_layer
        else None
    )
    # Under TP, attention heads are sharded along tp_axes; under CP, KV seq is sharded
    # along cp_axes producing Partial(ALG_C1_LIFTED, online_softmax, cp_axes)!
    attn_out_place = PlacementSpec(
        dp_place.dim_map + (((1, tp_axes),) if tp_axes else ())
    )
    attn_out_red = (
        ReductionState.partial_online_softmax(*cp_axes)
        if cp_axes
        else ReductionState.concrete()
    )
    attn_out_t = TensorType(
        shape=("B", num_heads, head_dim),
        placement=attn_out_place,
        reduction=attn_out_red,
        kv_view=kv_view,
    )

    # 3. O-proj (row-parallel under TP -> Partial(C0, sum, tp_axes); concrete under
    # TP=1!)
    o_in_t = TensorType(
        shape=("B", num_heads, head_dim),
        placement=attn_out_place,
        reduction=ReductionState.concrete(),
        kv_view=kv_view,
    )
    o_out_t = TensorType(
        shape=("B", hidden_size),
        placement=dp_place,
        reduction=ReductionState.partial_sum(*tp_axes)
        if tp_axes
        else ReductionState.concrete(),
    )

    # 4. Post-attn Residual + Pre-MLP RMSNorm (requires Concrete -> forces AllReduce if
    # tp_axes != ()!)
    rms2_t = TensorType(shape=("B", hidden_size), placement=dp_place)

    # 5. Dense MLP branch (row-parallel under TP -> Partial(C0, sum, tp_axes); concrete
    # under TP=1!)
    mlp_out_t = TensorType(
        shape=("B", hidden_size),
        placement=dp_place,
        reduction=ReductionState.partial_sum(*tp_axes)
        if tp_axes
        else ReductionState.concrete(),
    )

    final_t = rms2_t
    node_list: list[TypedIRNode] = [
        TypedIRNode(
            name="rms1",
            op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
            inputs=("x_in",),
            output="h1",
            in_types=(rms1_t,),
            out_type=rms1_t,
        ),
        TypedIRNode(
            name="paged_attn",
            op_kind=OpAlgebraicKind.PAGED_ATTENTION,
            inputs=("h1",),
            output="attn_o",
            in_types=(rms1_t,),
            out_type=attn_out_t,
            attrs={
                "kv_codec": kv_codec,
                "kv_basis": kv_cdef.basis.kind.value,
                "independent_kv": not is_keqv_layer,
            },
        ),
        TypedIRNode(
            name="o_proj",
            op_kind=OpAlgebraicKind.CONTRACTION,
            inputs=("attn_o",),
            output="o_out",
            in_types=(o_in_t,),
            out_type=o_out_t,
            wire_codec=wire_codec,
        ),
        TypedIRNode(
            name="rms2",
            op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
            inputs=("o_out",),
            output="h2",
            in_types=(rms2_t,),
            out_type=rms2_t,
            wire_codec=wire_codec,
        ),
        TypedIRNode(
            name="dense_mlp",
            op_kind=OpAlgebraicKind.CONTRACTION,
            inputs=("h2",),
            output="mlp_out",
            in_types=(rms2_t,),
            out_type=mlp_out_t,
            wire_codec=wire_codec,
        ),
    ]
    if has_moe:
        # A DP axis outside the EP group stays batch-sharded on both sides.
        outer_dp = tuple(a for a in assign.dp_axes if a not in ep_axes)
        moe_place = PlacementSpec.shard(0, *outer_dp)
        if tenancy.ep_backend == "mesh_ipc_p2p":
            routed = PlacementSpec((*moe_place.dim_map, ("expert", ep_axes)))
            moe_in_t = moe_out_t = replace(rms2_t, placement=routed)
        else:
            # AG gathers batch shards. Local expert sums are partial until RS
            # returns them to token owners (or AR if TP replicated the tokens).
            moe_in_t = replace(rms2_t, placement=moe_place)
            moe_out_t = replace(
                moe_in_t, reduction=ReductionState.partial_sum(*ep_axes)
            )
        node_list.extend(
            [
                TypedIRNode(
                    name="moe_experts",
                    op_kind=OpAlgebraicKind.MOE_BLOCK,
                    inputs=("h2",),
                    output="moe_out",
                    in_types=(moe_in_t,),
                    out_type=moe_out_t,
                    wire_codec=wire_codec,
                    top_k=moe_topk,
                ),
                TypedIRNode(
                    name="residual_add",
                    op_kind=OpAlgebraicKind.RESIDUAL_ADD,
                    inputs=("mlp_out", "moe_out"),
                    output="residual",
                    in_types=(final_t, final_t),
                    out_type=final_t,
                    wire_codec=wire_codec,
                    top_k=moe_topk,
                ),
            ]
        )
    else:
        node_list.append(
            TypedIRNode(
                name="residual_add",
                op_kind=OpAlgebraicKind.RESIDUAL_ADD,
                inputs=("h2", "mlp_out"),
                output="residual",
                in_types=(final_t, final_t),
                out_type=final_t,
                wire_codec=wire_codec,
            )
        )
    node_list.append(
        TypedIRNode(
            name="post_norm",
            op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
            inputs=("residual",),
            output="x_out",
            in_types=(final_t,),
            out_type=final_t,
            wire_codec=wire_codec,
        )
    )
    nodes = tuple(node_list)
    if has_moe and tenancy.ep_backend == "mesh_ipc_p2p":
        # Project SSA and IPC effects onto the existing alias-aware scheduler.
        effects = MeshIRGraph(nodes=[], values={})
        for n in nodes:
            access = EffectSpec(
                reads=n.inputs,
                writes=(n.output,),
                mutates=("ep_peer_windows",)
                if n.op_kind == OpAlgebraicKind.MOE_BLOCK
                else (),
            )
            effects.nodes.append(
                IRNode(0, 0, list(n.inputs), [n.output], effects=access)
            )
        effects.build_partial_order()
        dense_idx = next(i for i, n in enumerate(nodes) if n.name == "dense_mlp")
        moe_idx = next(i for i, n in enumerate(nodes) if n.name == "moe_experts")
        if effects.are_independent(dense_idx, moe_idx):
            scheduled = list(nodes)
            moe = nodes[moe_idx]
            scheduled[moe_idx] = replace(
                moe,
                attrs={
                    **moe.attrs,
                    "stream_key": "moe",
                    "wait_for": moe.inputs,
                },
            )
            for i, n in enumerate(nodes):
                if moe.output in n.inputs:
                    scheduled[i] = replace(
                        n, attrs={**n.attrs, "wait_for": (moe.output,)}
                    )
            nodes = tuple(scheduled)
    return TypedLayerGraph(
        name=f"{assign.label}_{'global' if is_global_layer else 'sliding'}",
        input_types={"x_in": x_in},
        nodes=nodes,
    )


@dataclass(frozen=True)
class RegimeMetrics:
    """Predicted steady-state latency and throughput for one WorkloadRegime."""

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
    """Certified AOT cluster execution plan emitted by P3 ``cluster_solver``."""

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
        """Export per-phase rank -> peer_mask maps for multi-phase 1-hop DIRECT_RING crossings."""
        if self.acyclic_direct_schedule is None:
            return ()
        return tuple(dict(p.peer_masks) for p in self.acyclic_direct_schedule.phases)

    @property
    def digest(self) -> str:
        payload = {
            "version": self.plan_version,
            "model": self.model_id,
            "label": self.label,
            "assignment": asdict(self.assignment),
            "tenancy": asdict(self.tenancy),
            "mesh_axes": [asdict(axis) for axis in self.mesh.axes],
            "capabilities": asdict(self.capabilities),
            "wire_codec": self.wire_codec,
            "ep_backend": self.ep_backend,
            "regimes": [asdict(m) for m in self.regime_metrics],
            "objective": self.weighted_objective_ms,
            "quality": asdict(self.quality_report),
            "witnesses": [asdict(w) for w in self.witnesses],
            "collectives": [
                [(u, v, [asdict(m) for m in ms]) for u, v, ms in edges]
                for edges in (self.sliding_edges, self.global_edges)
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def metric(self, regime_name: str) -> RegimeMetrics:
        for m in self.regime_metrics:
            if m.regime_name == regime_name:
                return m
        raise KeyError(f"Regime {regime_name!r} not in ClusterPlan")

    def verify(self, model: ModelWeightSpec | None = None) -> None:
        """Fail-closed contract verification on VRAM, quality, and types."""
        factors = tuple(
            self.mesh.group_size(axes)
            for axes in (
                self.assignment.tp_axes,
                self.assignment.ep_axes,
                self.assignment.cp_axes,
                self.assignment.dp_axes,
            )
        )
        t = self.tenancy
        if factors != (t.tp_dense, t.ep_size, t.cp_size, t.dp_size):
            raise NoFeasiblePlanError("Tenancy sizes differ from the assigned axes")
        if self.ep_backend not in self.capabilities.backends(
            self.assignment, self.mesh
        ) or not self.capabilities.admits_wire(self.ep_backend, self.wire_codec):
            raise NoFeasiblePlanError(
                "Runtime cannot execute this EP/CP/wire combination"
            )
        if not self.quality_report.passes:
            raise NoFeasiblePlanError(
                f"ClusterPlan {self.label!r} violates quality contract: "
                f"{self.quality_report}"
            )
        for m in self.regime_metrics:
            if not m.vram.fits:
                raise NoFeasiblePlanError(
                    f"Plan {self.label!r} exceeds VRAM in {m.regime_name!r}: "
                    f"{m.vram.total_used_bytes} > {m.vram.vram_budget_bytes}"
                )
        # Re-verify type checking on both strata!
        eff_model = model if model is not None else self.model_spec
        for is_gl in (False, True):
            g = build_typed_layer_graph(
                self.assignment,
                self.tenancy,
                self.wire_codec,
                is_global_layer=is_gl,
                model=eff_model,
            )
            edges = run_weak_bisim_rewrites(g, self.mesh).edge_morphisms
            expected = self.global_edges if is_gl else self.sliding_edges
            if tuple((u, v, ms) for (u, v), ms in edges.items() if ms) != expected:
                raise NoFeasiblePlanError("Collectives differ from the rewritten graph")

    def to_solved_tile_graph(
        self,
        alg_ir: AlgIR[Any],
        *,
        rank: int = 0,
        max_total_kl: float | None = None,
        max_iters: int = 3,
        enforce_weight_basis: bool = True,
        cluster: ClusterGraph | None = None,
        memory_budget_bytes: int | None = None,
        run_egraph: bool = True,
    ) -> JointSolvedPlan:
        """Lower ``alg_ir`` for ``rank`` via the coupled dual-price ``SolvedTileGraph`` solver."""
        from .graph_solver import solve_joint_cluster_and_tile_graph

        if rank < 0 or rank >= self.mesh.world_size:
            raise ValueError(
                f"rank {rank} out of range for mesh world_size={self.mesh.world_size}"
            )
        node_arch = self.mesh.rank_node_arch(rank)
        eff_kl = (
            float(max_total_kl)
            if max_total_kl is not None
            else float(self.quality_report.max_total_kl)
        )
        comm_axes = [ax for ax in self.mesh.axes if ax.size > 1]
        eff_link_gbs = min((float(ax.bw_gBps) for ax in comm_axes), default=10.0)
        eff_link_lat = max((float(ax.latency_us) for ax in comm_axes), default=1.5)
        eff_cluster = (
            cluster
            if cluster is not None
            else (self.mesh.to_cluster_graph() if self.mesh.world_size > 1 else None)
        )
        return solve_joint_cluster_and_tile_graph(
            alg_ir,
            node_arch,
            max_total_kl=eff_kl,
            max_iters=max_iters,
            enforce_weight_basis=enforce_weight_basis,
            link_gbs=eff_link_gbs,
            link_latency_us=eff_link_lat,
            cluster=eff_cluster,
            src_rank=rank,
            memory_budget_bytes=memory_budget_bytes,
            run_egraph=run_egraph,
        )


def _estimate_regime_metrics(
    model: ModelWeightSpec,
    assign: AxisAssignment,
    tenancy: TenancyConfig,
    moe_side_stream: bool,
    mesh: DeviceMesh,
    regime: WorkloadRegime,
    sw_edges: dict[tuple[str, str], tuple[ReshardMorphism, ...]],
    gl_edges: dict[tuple[str, str], tuple[ReshardMorphism, ...]],
) -> RegimeMetrics:
    """NodeArch-derived roofline + collective cost model."""
    vram = compute_vram_breakdown(model, tenancy, mesh, regime)
    bs_rep = max(1, (regime.batch_seqs + tenancy.dp_size - 1) // tenancy.dp_size)
    m_tokens = bs_rep * regime.query_tokens_per_seq
    h_dim = model.hidden_size
    gib = 1024**3
    # Derive effective sustained memory BW and MMA ceilings from the slowest rank's NodeArch.
    ref_node = min(
        (mesh.rank_node_arch(r) for r in range(mesh.world_size)),
        key=lambda n: n.total_dram_bw_gbs,
    )
    hbm_bw = ref_node.total_dram_bw_gbs
    dense_bw_gbs = hbm_bw * (ref_node.mem_bw_efficiency * 0.90)
    moe_bw_gbs = hbm_bw * (ref_node.mem_bw_efficiency * 0.84)
    bf16_tf = ref_node.mma_tflops(HwOperand.BF16) or ref_node.alu_f32_tflops
    fp4_tf = ref_node.mma_tflops(HwOperand.FP4) or bf16_tf
    dense_tf = max(bf16_tf * 1.24, ref_node.alu_f32_tflops)
    lm_tf = max(bf16_tf * 1.43, ref_node.alu_f32_tflops)

    # 1. Dense attn QKV/O + dense FFN + norms
    dense_w_bytes = model.dense_attn_mlp_bytes / tenancy.tp_dense
    dense_bw_ms = dense_w_bytes / (dense_bw_gbs * 1e6)
    dense_scale = model.dense_attn_mlp_bytes / int(1.10 * gib)
    dense_flops_ms = (m_tokens * 2.2e9 * dense_scale / tenancy.tp_dense) / (dense_tf * 1e9)
    dense_ms = max(dense_bw_ms, dense_flops_ms) + 0.35  # kernel launch floor

    # 2. MoE grouped GEMM
    ep_batch_axes = tuple(a for a in assign.dp_axes if a in assign.ep_axes)
    dp_in_ep = mesh.group_size(ep_batch_axes)
    ag_rs_dp = tenancy.ep_backend == "ag_rs_bf16" and dp_in_ep > 1
    if model.expert_moe_bytes > 0 and model.moe_topk > 0:
        gathered_tokens = m_tokens * dp_in_ep
        if tenancy.ep_backend == "mesh_ipc_p2p":
            outer_dp = tenancy.dp_size // dp_in_ep
            group_seqs = (regime.batch_seqs + outer_dp - 1) // outer_dp
            gathered_tokens = group_seqs * regime.query_tokens_per_seq
        exp_prob = min(1.0, model.moe_topk / 128.0)
        active_exp_frac = 1.0 - (1.0 - exp_prob) ** gathered_tokens
        moe_w_bytes = (model.expert_moe_bytes / tenancy.ep_size) * active_exp_frac
        moe_bw_ms = moe_w_bytes / (moe_bw_gbs * 1e6)
        moe_rows = gathered_tokens if ag_rs_dp else gathered_tokens / tenancy.ep_size
        moe_tflops = max(1.0, fp4_tf * 0.0187)
        if regime.query_tokens_per_seq > 1:
            moe_tflops = max(1.0, fp4_tf * (0.0317 if tenancy.tp_dense == 1 else 0.0192))
        moe_scale = model.expert_moe_bytes / int(13.43 * gib)
        moe_flops_ms = moe_rows * 6.2 * moe_scale / moe_tflops
        moe_ms = max(moe_bw_ms, moe_flops_ms) + 0.45
    else:
        moe_ms = 0.0

    # 3. Sliding-window attention
    eff_sw_len = (
        min(regime.ctx_len, model.sliding_window)
        if model.sliding_window > 0
        else regime.ctx_len
    )
    q_amort = min(8.0, float(regime.query_tokens_per_seq))
    if model.num_sliding_layers > 0 and model.sliding_kv_heads > 0:
        sw_h_local = max(1, model.sliding_kv_heads // tenancy.tp_dense)
        sw_slot = kv_slot_bytes_per_head(
            tenancy.sliding_kv_codec, model.sliding_head_dim, is_keqv=False
        )
        sw_kv_bytes = (
            model.num_sliding_layers
            * bs_rep
            * (eff_sw_len / tenancy.cp_size)
            * sw_h_local
            * sw_slot
            * (regime.query_tokens_per_seq / q_amort)
        )
        if tenancy.sliding_kv_codec in ("sw_had6_v1", "sw_had4_v1"):
            sw_bw_ms = sw_kv_bytes / (hbm_bw * 0.715 * 1e6)
            sw_launch_ms = (
                0.23
                if regime.query_tokens_per_seq == 1
                else (0.35 * (regime.query_tokens_per_seq / 8.0))
            )
        else:
            sw_bw_ms = sw_kv_bytes / (hbm_bw * 0.547 * 1e6)
            sw_launch_ms = 0.85
        sw_attn_ms = sw_bw_ms + sw_launch_ms
    else:
        sw_attn_ms = 0.0

    # 4. Global attention (k_eq_v or standard K+V)
    if model.num_global_layers > 0 and model.global_kv_heads > 0:
        gl_h_local = max(1, model.global_kv_heads // tenancy.tp_dense)
        gl_slot = kv_slot_bytes_per_head(
            tenancy.global_kv_codec,
            model.global_head_dim,
            is_keqv=model.global_k_eq_v,
        )
        gl_kv_bytes = (
            model.num_global_layers
            * bs_rep
            * (regime.ctx_len / tenancy.cp_size)
            * gl_h_local
            * gl_slot
            * (regime.query_tokens_per_seq / q_amort)
        )
        gl_eff_bw = (
            hbm_bw * 0.435
            if tenancy.global_kv_codec == "keqv_kalomaze_v1"
            else (hbm_bw * 0.681 if tenancy.global_kv_codec == "keqv_bs46_v1" else hbm_bw * 0.659)
        )
        gl_attn_ms = gl_kv_bytes / (gl_eff_bw * 1e6) + 0.32
    else:
        gl_attn_ms = 0.0
    kv_attn_ms = sw_attn_ms + gl_attn_ms

    # 5. LM Head (only runs on bs_rep final tokens per step)
    lm_w_bytes = (model.embed_and_head_bytes / tenancy.tp_dense) * (
        (5.89 / 16.0) if tenancy.lm_head_codec == "lm_head_bs_lt8_v1" else 1.0
    )
    lm_head_ms = (
        max(
            lm_w_bytes / (moe_bw_gbs * 1e6),
            (bs_rep * 2.0 * float(model.vocab_size) * h_dim / tenancy.tp_dense)
            / (lm_tf * 1e9),
        )
        + 0.08
    )

    # 6. Derived Collective Latency directly from P1 type_check_graph!
    payload_bytes = m_tokens * h_dim * 2
    comm_us = 0.0
    coll_count = 0
    for layer_cnt, edge_map in (
        (model.num_sliding_layers, sw_edges),
        (model.num_global_layers, gl_edges),
    ):
        layer_comm_us = 0.0
        layer_colls = 0
        for morphs in edge_map.values():
            for m in morphs:
                if m.kind != CollectiveKind.LOCAL_SLICE:
                    is_ag_rs = (
                        ag_rs_dp
                        and m.axes == ep_batch_axes
                        and m.kind
                        in (CollectiveKind.ALL_GATHER, CollectiveKind.REDUCE_SCATTER)
                    )
                    size = payload_bytes * dp_in_ep if is_ag_rs else payload_bytes
                    layer_comm_us += m.estimate_comm_us(mesh, size)
                    if m.kind == CollectiveKind.ALL_REDUCE:
                        layer_comm_us += 3.0  # TP collective launch
                    if is_ag_rs:
                        layer_comm_us += 8.0  # PyNccl invocation per AG or RS
                    layer_colls += 1
        comm_us += layer_cnt * layer_comm_us
        coll_count += layer_cnt * layer_colls

    # Add TP lm_head vocab gather if tp_dense > 1
    if tenancy.tp_dense > 1:
        tp_ax = mesh.axis(assign.tp_axes[0])
        comm_us += tp_ax.latency_us + (
            bs_rep * model.vocab_size * 2 / tenancy.tp_dense
        ) / (tp_ax.bw_gBps * 1e3)
        coll_count += 1

    comm_ms = comm_us / 1000.0 + (0.66 if ag_rs_dp else 0.0)
    cprefill_extra_ms = 0.0
    if regime.query_tokens_per_seq > 1:
        qk_flops = (
            bs_rep
            * regime.query_tokens_per_seq
            * (
                model.num_sliding_layers
                * model.num_heads
                * model.sliding_head_dim
                * eff_sw_len
                + model.num_global_layers
                * model.num_heads
                * model.global_head_dim
                * regime.ctx_len
            )
            * 4.0
            / (tenancy.tp_dense * tenancy.cp_size)
        )
        cprefill_extra_ms = 4.0 + qk_flops / (160.0 * 1e9)

    # SPEC §5.3: the pre-attention projections remain on the critical path.
    # The dense FFN accounts for an estimated 60% of dense projection time.
    parallel_ffn_ms = 0.60 * dense_ms if moe_side_stream else 0.0
    compute_ms = (
        dense_ms - parallel_ffn_ms + max(parallel_ffn_ms, moe_ms) + cprefill_extra_ms
    )
    step_ms = compute_ms + kv_attn_ms + comm_ms + lm_head_ms + 0.70

    # Throughput metrics
    toks_per_step_cluster = regime.batch_seqs * regime.query_tokens_per_seq
    tok_s_cluster = toks_per_step_cluster / (step_ms / 1000.0)
    tok_s_gpu = tok_s_cluster / mesh.world_size
    tok_s_stream = regime.query_tokens_per_seq / (step_ms / 1000.0)

    return RegimeMetrics(
        regime_name=regime.name,
        step_ms=step_ms,
        compute_ms=compute_ms,
        kv_attn_ms=kv_attn_ms,
        comm_ms=comm_ms,
        lm_head_ms=lm_head_ms,
        tok_s_stream=tok_s_stream,
        tok_s_cluster=tok_s_cluster,
        tok_s_gpu=tok_s_gpu,
        collectives_per_step=coll_count,
        vram=vram,
    )


def solve_cluster_plans(
    model: ModelWeightSpec,
    mesh: DeviceMesh,
    regimes: tuple[WorkloadRegime, ...],
    *,
    quality_contract: QualityBudgetContract | None = None,
    sliding_kv_candidates: tuple[str, ...] | None = None,
    global_kv_candidates: tuple[str, ...] | None = None,
    lm_head_candidates: tuple[str, ...] = ("bf16", "lm_head_bs_lt8_v1"),
    wire_codec_candidates: tuple[str, ...] = (
        "bf16",
        "had_int6_wire_v1",
        "sel_top2_had_int4_wire_v1",
    ),
    assignments: tuple[AxisAssignment, ...] | None = None,
    capabilities: RuntimeCapabilityMatrix | None = None,
    dma_caps: Any = None,
) -> list[ClusterPlan]:
    """Enumerate, type-check, filter, and rank all feasible ``ClusterPlan``s."""
    if not regimes:
        raise ValueError("regimes must be non-empty")
    capabilities = capabilities or RuntimeCapabilityMatrix()
    q_contract = quality_contract or QualityBudgetContract()
    if sliding_kv_candidates is None:
        sliding_kv_candidates = (
            ("kv_fp8_v1", "sw_had6_v1", "sw_had4_v1")
            if model.num_sliding_layers > 0
            else ("bf16",)
        )
    if global_kv_candidates is None:
        global_kv_candidates = (
            ("keqv_had6_v1", "keqv_bs46_v1", "keqv_kalomaze_v1")
            if model.global_k_eq_v
            else ("kv_fp8_v1", "bf16")
        )
    if assignments is not None:
        cand_assigns = assignments
    else:
        raw_assigns = enumerate_axis_assignments(mesh)
        if model.expert_moe_bytes > 0:
            cand_assigns = raw_assigns
        else:
            seen: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = set()
            dense_assigns: list[AxisAssignment] = []
            for a in raw_assigns:
                key = (a.tp_axes, a.cp_axes, a.dp_axes)
                if key in seen:
                    continue
                seen.add(key)
                if a.ep_axes:
                    tp_n = mesh.group_size(a.tp_axes)
                    cp_n = mesh.group_size(a.cp_axes)
                    dp_n = mesh.group_size(a.dp_axes)
                    parts = []
                    if dp_n > 1:
                        parts.append(f"DP{dp_n}")
                    parts.append(f"TP{tp_n}")
                    if cp_n > 1:
                        parts.append(f"CP{cp_n}")
                    parts.append("EP1")
                    dense_assigns.append(
                        AxisAssignment(
                            "_".join(parts), a.tp_axes, (), a.cp_axes, a.dp_axes
                        )
                    )
                else:
                    dense_assigns.append(a)
            cand_assigns = tuple(dense_assigns)
    feasible: list[ClusterPlan] = []
    reg0 = regimes[0]
    mesh_acyclic_sched: AcyclicDirectSchedule | None = None
    if mesh.topology is not None and len(mesh.topology.nodes) >= 2:
        topo_nodes = mesh.topology.nodes
        if all(r in topo_nodes for r in range(mesh.world_size)):
            topo_ranks: tuple[Any, ...] = tuple(range(mesh.world_size))
        else:
            topo_ranks = topo_nodes[: mesh.world_size]
        ref_tokens = max(1, reg0.batch_seqs * reg0.query_tokens_per_seq)
        ref_msg_bytes = max(4096, ref_tokens * model.hidden_size * 2)
        mesh_acyclic_sched = solve_acyclic_direct_phases(
            mesh.topology,
            topo_ranks,
            msg_bytes=ref_msg_bytes,
            dma_caps=dma_caps,
        )

    for assign in cand_assigns:
        tp_sz = mesh.group_size(assign.tp_axes)
        ep_sz = mesh.group_size(assign.ep_axes)
        cp_sz = mesh.group_size(assign.cp_axes)
        dp_sz = mesh.group_size(assign.dp_axes)
        has_comm = (tp_sz > 1) or (ep_sz > 1) or (cp_sz > 1)
        for backend, wr_c in product(
            capabilities.backends(assign, mesh), wire_codec_candidates
        ):
            if not capabilities.admits_wire(backend, wr_c) or (
                not has_comm and wr_c != "bf16"
            ):
                continue
            workspace = None
            if backend == "mesh_ipc_p2p":
                rows = max(
                    ((r.batch_seqs + dp_sz - 1) // dp_sz) * r.query_tokens_per_seq
                    for r in regimes
                )
                workspace = ipc_peer_workspace(
                    rows,
                    ep_sz,
                    wr_c,
                    hidden=model.hidden_size,
                    top_k=model.moe_topk,
                )
            for sw_c, gl_c, hd_c in product(
                sliding_kv_candidates, global_kv_candidates, lm_head_candidates
            ):
                if hd_c not in ("bf16", "lm_head_bs_lt8_v1"):
                    continue
                tenancy = TenancyConfig(
                    tp_sz,
                    ep_sz,
                    cp_sz,
                    dp_sz,
                    sw_c,
                    gl_c,
                    hd_c,
                    ep_backend=backend,
                    ipc_workspace=workspace,
                )
                if any(
                    not compute_vram_breakdown(model, tenancy, mesh, r).fits
                    for r in regimes
                ):
                    continue
                q_rep = evaluate_quality_budget(
                    tenancy, wr_c, q_contract, has_wire_collectives=has_comm
                )
                if not q_rep.passes:
                    continue

                sw_g = build_typed_layer_graph(
                    assign, tenancy, wr_c, is_global_layer=False, model=model
                )
                gl_g = build_typed_layer_graph(
                    assign, tenancy, wr_c, is_global_layer=True, model=model
                )
                sw_rw = run_weak_bisim_rewrites(sw_g, mesh)
                gl_rw = run_weak_bisim_rewrites(gl_g, mesh)
                sw_edges = sw_rw.edge_morphisms
                gl_edges = gl_rw.edge_morphisms

                moe_side_stream = any(
                    n.attrs.get("stream_key") == "moe" for n in sw_rw.graph.nodes
                )
                metrics: list[RegimeMetrics] = []
                sla_ok = True
                obj_ms = 0.0
                for reg in regimes:
                    rm = _estimate_regime_metrics(
                        model,
                        assign,
                        tenancy,
                        moe_side_stream,
                        mesh,
                        reg,
                        sw_edges,
                        gl_edges,
                    )
                    if (
                        reg.latency_sla_ms is not None
                        and rm.step_ms > reg.latency_sla_ms
                    ):
                        sla_ok = False
                        break
                    metrics.append(rm)
                    obj_ms += reg.priority_weight * rm.step_ms
                if not sla_ok:
                    continue

                witnesses = (
                    *sw_rw.witnesses,
                    *gl_rw.witnesses,
                    EquivalenceWitness(
                        kind=(
                            "truth_relative_refinement"
                            if hd_c == "lm_head_bs_lt8_v1"
                            else "bounded_rounding"
                        ),
                        rule=f"lm_head:{hd_c}",
                        achieved_snr_db=CODEC_DEFINITIONS[hd_c].snr_db,
                        eps_kl=0.0,
                    ),
                    EquivalenceWitness(
                        kind="approx_variant",
                        rule=f"kv:{gl_c}+{sw_c}_wire:{wr_c}",
                        achieved_snr_db=min(
                            CODEC_DEFINITIONS[sw_c].snr_db,
                            CODEC_DEFINITIONS[gl_c].snr_db,
                        ),
                        eps_kl=q_rep.total_weighted_kl,
                    ),
                )
                label = f"{assign.label}|{gl_c}+{sw_c}|{hd_c}|w={wr_c}|ep={backend}"
                plan = ClusterPlan(
                    plan_version="mesh_cluster_plan_v1",
                    model_id=model.model_id,
                    label=label,
                    assignment=assign,
                    tenancy=tenancy,
                    wire_codec=wr_c,
                    mesh=mesh,
                    sliding_edges=tuple(
                        (u, v, m) for (u, v), m in sw_edges.items() if m
                    ),
                    global_edges=tuple(
                        (u, v, m) for (u, v), m in gl_edges.items() if m
                    ),
                    regime_metrics=tuple(metrics),
                    quality_report=q_rep,
                    weighted_objective_ms=obj_ms,
                    witnesses=witnesses,
                    capabilities=capabilities,
                    model_spec=model,
                    acyclic_direct_schedule=mesh_acyclic_sched if has_comm else None,
                )
                feasible.append(plan)

    if not feasible:
        raise NoFeasiblePlanError(
            f"No feasible ClusterPlan for {model.model_id} on {mesh.world_size} ranks "
            f"under regimes={[r.name for r in regimes]} and contract={q_contract}"
        )
    feasible.sort(key=lambda p: p.weighted_objective_ms)
    return feasible


def pareto_frontier(plans: list[ClusterPlan], regime_name: str) -> list[ClusterPlan]:
    """Find the throughput Pareto frontier for the selected regime."""
    scored = [(p.metric(regime_name), p) for p in plans]
    frontier: list[ClusterPlan] = []
    for m_i, p_i in scored:
        dominated = False
        for m_j, p_j in scored:
            if p_j is p_i:
                continue
            if (
                m_j.tok_s_gpu >= m_i.tok_s_gpu
                and m_j.tok_s_stream >= m_i.tok_s_stream
                and (
                    m_j.tok_s_gpu > m_i.tok_s_gpu or m_j.tok_s_stream > m_i.tok_s_stream
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(p_i)
    frontier.sort(key=lambda p: p.metric(regime_name).tok_s_gpu)
    return frontier


@dataclass(frozen=True)
class HeterogeneousCutPlan:
    """Optimal codec & communication plan for one subgroup or inter-subgroup cut."""

    nodes: tuple[object, ...]
    role: str  # "tight_tp" | "thin_cut_comm"
    bottleneck_gbs: float
    diameter_us: float
    wire_codec: str
    comm_time_us: float


@dataclass(frozen=True)
class HeterogeneousClusterPlan:
    """Graph-cut + per-node capability plan for arbitrary heterogeneous clusters.

    Handles mixed SKUs (e.g. M5 Ultra + M5 Max + M4 Pro), asymmetric cabling
    (5-node TB5 with 4x/3x/2x/1x cables), multi-tier PCIe/Fabric clusters
    (ws-1 / ws-2), and degraded post-cable-failure topologies via one general
    functional over ``ClusterGraph = (V, E)``.
    """

    connected: bool
    tight_subgroups: tuple[tuple[object, ...], ...]
    node_weight_codecs: dict[object, StorageCodec]
    node_shares: dict[object, float]
    node_local_us: dict[object, float]
    subgroup_plans: tuple[HeterogeneousCutPlan, ...]
    global_cut_plan: HeterogeneousCutPlan
    step_time_us: float
    acyclic_direct_schedule: AcyclicDirectSchedule | None = None

    @property
    def phase_peer_masks(self) -> tuple[dict[int, int], ...]:
        """Export per-phase rank -> peer_mask maps for multi-phase 1-hop DIRECT_RING crossings."""
        if self.acyclic_direct_schedule is None:
            return ()
        return tuple(dict(p.peer_masks) for p in self.acyclic_direct_schedule.phases)


def solve_cluster_acyclic_direct_schedule(
    cluster_or_mesh: ClusterGraph | DeviceMesh | TopologyGraph,
    *,
    ranks: Sequence[Any] | None = None,
    msg_bytes: int = 8 * 1024 * 1024,
    dma_caps: Any = None,
    compute_us: float | None = None,
) -> AcyclicDirectSchedule:
    """Solve exact k-phase 1-hop acyclic ``DIRECT_RING`` matching schedule on any cluster/mesh/topology."""
    if isinstance(cluster_or_mesh, TopologyGraph):
        topo = cluster_or_mesh
        eff_ranks: tuple[Any, ...] = tuple(topo.nodes if ranks is None else ranks)
    elif isinstance(cluster_or_mesh, ClusterGraph):
        topo = cluster_or_mesh.topology
        eff_ranks = tuple(cluster_or_mesh.node_ids if ranks is None else ranks)
    else:
        topo = cluster_or_mesh.topology
        if topo is None:
            return solve_acyclic_direct_phases(
                TopologyGraph((), []),
                (),
                msg_bytes=msg_bytes,
                dma_caps=dma_caps,
                compute_us=compute_us,
            )
        if ranks is not None:
            eff_ranks = tuple(ranks)
        elif all(r in topo.nodes for r in range(cluster_or_mesh.world_size)):
            eff_ranks = tuple(range(cluster_or_mesh.world_size))
        else:
            eff_ranks = tuple(topo.nodes[: cluster_or_mesh.world_size])
    return solve_acyclic_direct_phases(
        topo,
        eff_ranks,
        msg_bytes=msg_bytes,
        dma_caps=dma_caps,
        compute_us=compute_us,
    )


def solve_heterogeneous_cluster_plan(
    cluster: ClusterGraph,
    *,
    m: int,
    n_total: int,
    k: int,
    total_resident_bytes: float = 0.0,
    max_weight_kl: float = 0.015,
    max_wire_kl: float = 0.010,
    candidate_weight_codecs: tuple[StorageCodec, ...] = (
        StorageCodec.HAD_INT8,
        StorageCodec.SEL2_HAD_INT6,
        StorageCodec.HAD_INT6,
        StorageCodec.SEL2_HAD_INT4,
        StorageCodec.NVFP4,
        StorageCodec.MXFP8,
        StorageCodec.BF16,
    ),
    candidate_wire_codecs: tuple[str, ...] = (
        "bf16",
        "had_int8_wire_v1",
        "had_int6_wire_v1",
        "router_subspace_5b_v1",
        "router_subspace_7b_v1",
    ),
    basis_hoisted: bool = True,
    dma_caps: Any = None,
) -> HeterogeneousClusterPlan:
    """Solve per-node codec, memory-bounded shares, and per-cut wire codec on ``cluster``.

    Fail-closed if ``cluster`` is disconnected (e.g. after a runtime cable cut).
    """
    ids = cluster.node_ids
    if not cluster.is_connected(ids):
        raise NoFeasiblePlanError(
            f"ClusterGraph {ids} is disconnected; cannot terminate collective ops"
        )

    tight = cluster.discover_tight_subgroups()

    # 1. Select per-node optimal weight codec given each node's actual NodeArch
    #    (e.g. M4 Pro without NAX I8 vs M5 Ultra with NAX I8 vs RTX 5090 with FP4).
    node_codecs: dict[object, StorageCodec] = {}
    node_structs = {}
    probe_n = max(64, n_total // max(1, len(ids)))
    for nid in ids:
        arch = cluster.node_arch(nid)
        specs_by_codec = {s.codec: s for s in build_node_kernel_specs(arch)}
        best_c = StorageCodec.BF16
        best_t = float("inf")
        for sc in candidate_weight_codecs:
            spec = specs_by_codec.get(sc)
            if spec is None or spec.kl_weight > max_weight_kl:
                continue
            struct = STORAGE_CODEC_STRUCTURES[sc]
            cost = derive_local_linear_cost(
                arch, struct, m, probe_n, k, basis_hoisted=basis_hoisted
            )
            if cost.time_us < best_t:
                best_t = cost.time_us
                best_c = sc
        node_codecs[nid] = best_c
        node_structs[nid] = STORAGE_CODEC_STRUCTURES[best_c]

    # 2. Memory-bounded heterogeneous shares balancing max_v T_local(v) (R5/R9).
    shares = derive_heterogeneous_shares(
        cluster,
        ids,
        node_structs,
        m=m,
        n_total=n_total,
        k=k,
        total_resident_bytes=total_resident_bytes,
    )

    # 3. Evaluate per-node local latency at its assigned share.
    local_us: dict[object, float] = {}
    for nid in ids:
        n_local = max(64, int(round(n_total * shares[nid])))
        cost = derive_local_linear_cost(
            cluster.node_arch(nid),
            node_structs[nid],
            m,
            n_local,
            k,
            basis_hoisted=basis_hoisted,
        )
        local_us[nid] = round(cost.time_us, 3)

    # 4. Optimal wire codec on each tight subgroup and on the global cut.
    def _best_wire_for(sub: tuple[object, ...], role: str) -> HeterogeneousCutPlan:
        best_w = "bf16"
        best_comm = None
        for wid in candidate_wire_codecs:
            cdef = CODEC_DEFINITIONS[wid]
            if cdef.kl_ref > max_wire_kl:
                continue
            comm = derive_cut_comm_cost(
                cluster,
                sub,
                m * k,
                cdef.codec_structure(),
                op_kind="allreduce",
                shares=shares,
                basis_hoisted=basis_hoisted and cdef.basis.is_hadamard,
            )
            if best_comm is None or comm.time_us < best_comm.time_us:
                best_comm = comm
                best_w = wid
        assert best_comm is not None
        return HeterogeneousCutPlan(
            nodes=sub,
            role=role,
            bottleneck_gbs=round(best_comm.bottleneck_gbs, 2),
            diameter_us=round(cluster.subgroup_diameter_us(sub), 2),
            wire_codec=best_w,
            comm_time_us=round(best_comm.time_us, 3),
        )

    sub_plans = tuple(_best_wire_for(g, "tight_tp") for g in tight)
    global_plan = _best_wire_for(ids, "thin_cut_comm")
    max_local_us = max(local_us.values(), default=0.0)
    acyclic_sched = solve_acyclic_direct_phases(
        cluster.topology,
        ids,
        msg_bytes=max(4096, int(m) * int(k) * 2),
        dma_caps=dma_caps,
        compute_us=max_local_us,
    )
    step_us = max_local_us + global_plan.comm_time_us

    return HeterogeneousClusterPlan(
        connected=True,
        tight_subgroups=tight,
        node_weight_codecs=node_codecs,
        node_shares={nid: round(shares[nid], 4) for nid in ids},
        node_local_us=local_us,
        subgroup_plans=sub_plans,
        global_cut_plan=global_plan,
        step_time_us=round(step_us, 3),
        acyclic_direct_schedule=acyclic_sched,
    )


# ============================================================================
# Paired Forward + Automatically Derived Adjoint Backward Cluster Plan
# ============================================================================


@dataclass(frozen=True)
class ClusterFwdBwdPlan:
    """Paired forward + automatically derived adjoint backward cluster execution plan.

    Composes:
      - Forward ``ClusterPlan`` (VRAM & quality-budget certified),
      - TP ``AllGather <-> ReduceScatter`` adjoint collective schedules,
      - CP ``C1_ONLINE_SOFTMAX -> (C0_ADD dQ, RS dK/dV)`` VJP decomposition,
      - Recurrent / SSM ``C2`` associative prefix scan forward + reverse adjoint,
      - E-graph ``FabricCodecCostModel`` wire-codec optimization for fwd & bwd.
    """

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


def _default_wire_codec_exprs(mesh: DeviceMesh) -> dict[str, CodecExpr]:
    """Construct canonical Lyapunov-checked wire ``CodecExpr`` candidates for ``mesh``."""
    ref_ax = mesh.axes[0] if mesh.axes else None
    link_gbs = float(ref_ax.bw_gBps) if ref_ax is not None else 29.5
    lat_us = float(ref_ax.latency_us) if ref_ax is not None else 1.5
    return {
        "bf16": WireCodecExpr(
            payload=ATOM_WIRE_BF16, link_gbs=link_gbs, latency_us=lat_us
        ),
        "had_int8": WireCodecExpr(
            payload=OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8),
            link_gbs=link_gbs,
            latency_us=lat_us,
        ),
        "had_int6": WireCodecExpr(
            payload=OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6),
            link_gbs=link_gbs,
            latency_us=lat_us,
        ),
        "had_int4": WireCodecExpr(
            payload=OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4),
            link_gbs=link_gbs,
            latency_us=lat_us,
        ),
        "fp8": WireCodecExpr(
            payload=ATOM_FP8_E4M3, link_gbs=link_gbs, latency_us=lat_us
        ),
    }


def solve_cluster_fwd_bwd_plan(
    model: ModelWeightSpec,
    mesh: DeviceMesh,
    regimes: tuple[WorkloadRegime, ...],
    *,
    quality_contract: QualityBudgetContract | None = None,
    capabilities: RuntimeCapabilityMatrix | None = None,
    assignments: tuple[AxisAssignment, ...] | None = None,
    fwd_plan: ClusterPlan | None = None,
    tp_axes: tuple[str, ...] | None = None,
    cp_axes: tuple[str, ...] | None = None,
    include_cp: bool = True,
    include_ssm_scan: bool = True,
    ssm_d_state: int = 64,
    ssm_gain_mode: str = "scalar",
    codec_exprs: Mapping[str, CodecExpr] | None = None,
    max_kl_budget: float | None = None,
    require_lyapunov_stable: bool = True,
) -> ClusterFwdBwdPlan:
    """Solve a paired forward + automatically derived adjoint backward cluster plan.

    Preserves 100% backwards compatibility with ``solve_cluster_plans`` while
    composing TP ``AllGather <-> ReduceScatter``, CP ``C1_ONLINE_SOFTMAX ->
    (C0_ADD dQ, RS dK/dV)``, recurrent/SSM ``pass_schedule_prefix_scan_c2``
    forward + reverse adjoint, and E-graph ``FabricCodecCostModel`` wire-codec
    optimization.
    """
    from .graph_solver import derive_adjoint_schedule, optimize_comm_plan_with_egraph

    if not regimes:
        raise ValueError("regimes must be non-empty")
    q_contract = quality_contract or QualityBudgetContract()
    eff_kl = q_contract.max_total_kl if max_kl_budget is None else float(max_kl_budget)

    if fwd_plan is None:
        plans = solve_cluster_plans(
            model,
            mesh,
            regimes,
            quality_contract=q_contract,
            capabilities=capabilities,
            assignments=assignments,
        )
        forward_plan = plans[0]
    else:
        forward_plan = fwd_plan

    reg0 = regimes[0]
    bs_rep = max(
        1,
        (reg0.batch_seqs + forward_plan.tenancy.dp_size - 1)
        // max(1, forward_plan.tenancy.dp_size),
    )
    m_tokens = max(1, bs_rep * reg0.query_tokens_per_seq)
    logical_bytes = float(max(4096, m_tokens * model.hidden_size * 2))

    # 1. Derive adjoint schedules for sliding and global layer edge morphisms.
    sw_ops = tuple(
        m
        for _, _, ms in forward_plan.sliding_edges
        for m in ms
        if m.kind != CollectiveKind.LOCAL_SLICE
    )
    gl_ops = tuple(
        m
        for _, _, ms in forward_plan.global_edges
        for m in ms
        if m.kind != CollectiveKind.LOCAL_SLICE
    )
    sliding_adj = derive_adjoint_schedule(
        CollectivePlan(f"{forward_plan.label}_sliding", sw_ops),
        mesh=mesh,
        logical_bytes=logical_bytes,
    )
    global_adj = derive_adjoint_schedule(
        CollectivePlan(f"{forward_plan.label}_global", gl_ops),
        mesh=mesh,
        logical_bytes=logical_bytes,
    )

    # 2. TP AllGather <-> ReduceScatter paired forward/adjoint collective plan.
    active_axes = tuple(ax.name for ax in mesh.axes if ax.size > 1)
    if tp_axes is not None:
        eff_tp = tp_axes
    elif forward_plan.assignment.tp_axes:
        eff_tp = forward_plan.assignment.tp_axes
    else:
        # Use tightest communication axis (last axis in hierarchical meshes) for TP.
        eff_tp = (active_axes[-1],) if active_axes else ()

    if eff_tp and mesh.group_size(eff_tp) > 1:
        tp_fwd_plan = CollectivePlan(
            name=f"{model.model_id}_tp_fwd",
            ops=(
                ReshardMorphism(
                    kind=CollectiveKind.ALL_GATHER,
                    axes=eff_tp,
                    dim=-1,
                    alg_class=ALG_NONE,
                    wire_codec=forward_plan.wire_codec,
                    red_op=RED_NONE,
                ),
                ReshardMorphism(
                    kind=CollectiveKind.REDUCE_SCATTER,
                    axes=eff_tp,
                    dim=0,
                    alg_class=ALG_C0_COMM,
                    wire_codec=forward_plan.wire_codec,
                    red_op=RED_SUM_F32,
                ),
            ),
        )
        tp_bwd_plan = adjoint_collective_plan(tp_fwd_plan)
    else:
        tp_fwd_plan = CollectivePlan(name=f"{model.model_id}_tp_none", ops=())
        tp_bwd_plan = CollectivePlan(name=f"{model.model_id}_tp_none", ops=())

    # 3. CP C1_ONLINE_SOFTMAX -> (ALL_REDUCE C0_SUM dQ, REDUCE_SCATTER C0_SUM dK/dV).
    if cp_axes is not None:
        eff_cp = cp_axes
    elif forward_plan.assignment.cp_axes:
        eff_cp = forward_plan.assignment.cp_axes
    elif include_cp and active_axes:
        eff_cp = active_axes
    else:
        eff_cp = ()

    cp_fwd_plan: CollectivePlan | None = None
    cp_bwd_plan: CollectivePlan | None = None
    cp_decompositions: tuple[AdjointCollectiveDecomposition, ...] = ()
    if include_cp and eff_cp and mesh.group_size(eff_cp) > 1:
        cp_fwd_plan = CollectivePlan(
            name=f"{model.model_id}_cp_c1_fwd",
            ops=(
                ReshardMorphism(
                    kind=CollectiveKind.HIER_SOFTMAX_REDUCE,
                    axes=eff_cp,
                    dim=1,
                    alg_class=ALG_C1_LIFTED,
                    wire_codec=forward_plan.wire_codec,
                    red_op=RED_ONLINE_SOFTMAX_F32,
                ),
            ),
        )
        cp_adj = derive_adjoint_schedule(
            cp_fwd_plan, mesh=mesh, logical_bytes=logical_bytes
        )
        cp_bwd_plan = cp_adj.backward_collective_plans[0]
        cp_decompositions = cp_adj.decompositions

    # 4. Recurrent / SSM C2 associative affine prefix scan (forward + reverse adjoint).
    ssm_scan_fwd: TileTransferGraph | None = None
    ssm_scan_bwd: TileTransferGraph | None = None
    if include_ssm_scan and int(ssm_d_state) > 0:
        ssm_scan_fwd = pass_schedule_prefix_scan_c2(
            ranks=mesh.world_size,
            num_rows=m_tokens,
            row_elems=int(ssm_d_state),
            direction="forward",
            gain_mode=ssm_gain_mode,
            fabric=mesh.interconnect_fabric,
            collective_id=f"{model.model_id}_ssm_c2",
        )
        ssm_adj = derive_adjoint_schedule(ssm_scan_fwd)
        ssm_scan_bwd = ssm_adj.backward_tile_graphs[0]

    # 5. E-graph FabricCodecCostModel wire-codec optimization for fwd & bwd collectives.
    eff_codecs = (
        dict(codec_exprs)
        if codec_exprs is not None
        else _default_wire_codec_exprs(mesh)
    )
    fwd_comm_ops: tuple[ReshardMorphism, ...] = (
        *tp_fwd_plan.ops,
        *(cp_fwd_plan.ops if cp_fwd_plan is not None else ()),
    )
    bwd_comm_ops: tuple[ReshardMorphism, ...] = (
        *tp_bwd_plan.ops,
        *(cp_bwd_plan.ops if cp_bwd_plan is not None else ()),
    )
    egraph_fwd = optimize_comm_plan_with_egraph(
        fwd_comm_ops,
        mesh,
        eff_codecs,
        logical_bytes=logical_bytes,
        max_kl_budget=eff_kl,
        require_lyapunov_stable=require_lyapunov_stable,
    )
    egraph_bwd = optimize_comm_plan_with_egraph(
        bwd_comm_ops,
        mesh,
        eff_codecs,
        logical_bytes=logical_bytes,
        max_kl_budget=eff_kl,
        require_lyapunov_stable=require_lyapunov_stable,
    )

    m0 = forward_plan.metric(reg0.name)
    fwd_step_ms = float(m0.step_ms)
    n_layers = max(1, model.num_sliding_layers + model.num_global_layers)
    bwd_comm_ms = max(
        float(m0.comm_ms),
        (n_layers * egraph_bwd.extracted_cost_us) / 1000.0,
    )
    bwd_step_ms = round(
        2.0 * float(m0.compute_ms)
        + 1.5 * float(m0.kv_attn_ms)
        + bwd_comm_ms
        + float(m0.lm_head_ms),
        4,
    )
    all_witnesses = (
        *forward_plan.witnesses,
        *egraph_fwd.witnesses,
        *egraph_bwd.witnesses,
    )

    return ClusterFwdBwdPlan(
        mesh=mesh,
        forward_plan=forward_plan,
        tp_fwd_plan=tp_fwd_plan,
        tp_bwd_plan=tp_bwd_plan,
        cp_fwd_plan=cp_fwd_plan,
        cp_bwd_plan=cp_bwd_plan,
        cp_decompositions=cp_decompositions,
        ssm_scan_fwd=ssm_scan_fwd,
        ssm_scan_bwd=ssm_scan_bwd,
        sliding_adjoint=sliding_adj,
        global_adjoint=global_adj,
        egraph_fwd_comm=egraph_fwd,
        egraph_bwd_comm=egraph_bwd,
        selected_fwd_wire_codec=egraph_fwd.selected_codec,
        selected_bwd_wire_codec=egraph_bwd.selected_codec,
        fwd_step_ms=round(fwd_step_ms, 4),
        bwd_step_ms=bwd_step_ms,
        total_step_ms=round(fwd_step_ms + bwd_step_ms, 4),
        witnesses=all_witnesses,
    )


def solve_cluster_to_tile_graphs(
    plan: ClusterPlan,
    alg_ir: AlgIR[Any] | Mapping[int, AlgIR[Any]],
    *,
    ranks: Sequence[int] | None = None,
    max_total_kl: float | None = None,
    max_iters: int = 3,
    enforce_weight_basis: bool = True,
    cluster: ClusterGraph | None = None,
    memory_budget_bytes: int | None = None,
    run_egraph: bool = True,
) -> dict[int, JointSolvedPlan]:
    """Emit per-rank ``JointSolvedPlan``s (and ``SolvedTileGraph``s) for a ``ClusterPlan``.

    Reuses identical solutions across homogeneous ranks sharing the same ``NodeArch.sku_id``
    and ``AlgIR`` digest when topology link characteristics are uniform.
    """
    target_ranks = (
        tuple(int(r) for r in ranks)
        if ranks is not None
        else tuple(range(plan.mesh.world_size))
    )
    eff_cluster = (
        cluster
        if cluster is not None
        else (plan.mesh.to_cluster_graph() if plan.mesh.world_size > 1 else None)
    )
    can_dedup = (eff_cluster is None) or (not plan.mesh.is_heterogeneous and plan.mesh.topology is None)

    out: dict[int, JointSolvedPlan] = {}
    memo: dict[tuple[str, str], JointSolvedPlan] = {}
    for r in target_ranks:
        rank_alg = alg_ir[r] if isinstance(alg_ir, Mapping) else alg_ir
        arch = plan.mesh.rank_node_arch(r)
        key = (arch.sku_id, rank_alg.structural_hash())
        if can_dedup and key in memo:
            out[r] = memo[key]
            continue
        solved = plan.to_solved_tile_graph(
            rank_alg,
            rank=r,
            max_total_kl=max_total_kl,
            max_iters=max_iters,
            enforce_weight_basis=enforce_weight_basis,
            cluster=eff_cluster,
            memory_budget_bytes=memory_budget_bytes,
            run_egraph=run_egraph,
        )
        out[r] = solved
        if can_dedup:
            memo[key] = solved
    return out
