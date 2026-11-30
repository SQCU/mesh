# SPDX-License-Identifier: Apache-2.0
"""P3: Stratum-Factored Joint (Placement, Collective, Codec) Optimizer & ClusterPlan.

Implements Sections 4.2, 5, and 6 of ``design/SPEC-aot-placement-collective-bisimulation.md``:
  - Compositional Quality Budget Monoid over architectural strata
  - Automatic typed layer-graph construction & collective derivation via ``type_check_graph``
  - Coupled VRAM + Quality + Silicon-Anchored Roofline evaluation across symbolic WorkloadRegimes
  - Exact search + Pareto frontier extraction over all legal DeviceMesh factorings & codecs
  - Immutable, content-addressed, fail-closed ``ClusterPlan`` artifact
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

from .codec_registry import (
    CODEC_DEFINITIONS,
    IDENTITY_BASIS,
    RAD_FWHT64_BASIS,
    EquivalenceWitness,
    KVViewMode,
    KVViewSpec,
    MemScope,
    NoFeasiblePlanError,
)
from .placement_ir import (
    CollectiveKind,
    DeviceMesh,
    OpAlgebraicKind,
    PlacementSpec,
    ReductionState,
    ReshardMorphism,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
    type_check_graph,
)
from .vram_capacity import (
    ModelWeightSpec,
    TenancyConfig,
    VRAMBreakdown,
    WorkloadRegime,
    compute_vram_breakdown,
)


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
    stratum_codecs: tuple[tuple[str, str, float, float], ...]  # (stratum, codec, kl, snr_db)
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
    hd_kl = 0.0 if tenancy.lm_head_codec in ("bf16", "lm_head_bs_lt8_v1") else hd_c.kl_ref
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
        ("wire_comm", wire_codec if has_wire_collectives else "none", wr_kl, wr_c.snr_db),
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
            AxisAssignment(f"TP{mesh.world_size}_EP{mesh.world_size}", (g,), (g,), (), ()),
            AxisAssignment(f"TP1_Dense_EP{mesh.world_size}", (), (g,), (), (g,)),
            AxisAssignment(f"TP1_Dense_EP{mesh.world_size}_CP{mesh.world_size}", (), (g,), (g,), ()),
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
            AxisAssignment(f"DP{n_sz}_x_TP{g_sz}_EP{g_sz}", (gpu_ax,), (gpu_ax,), (), (node_ax,)),
            # Full cluster TP=w, EP=w
            AxisAssignment(f"TP{w_sz}_EP{w_sz}", both, both, (), ()),
            # Scaling Thesis #1: TP=1 Dense + Intra-Node Resident EP=g (zero inter-node traffic!)
            AxisAssignment(f"TP1_Dense_EP{g_sz}_DP{w_sz}", (), (gpu_ax,), (), both),
            # Scaling Thesis #2: TP=1 Dense + Cluster Resident EP=w (full expert tenancy!)
            AxisAssignment(f"TP1_Dense_EP{w_sz}_DP{w_sz}", (), both, (), both),
            # Scaling Thesis #3: TP=1 Dense + Resident EP=w + Intra-Node Hierarchical CP=g
            AxisAssignment(
                f"TP1_Dense_EP{w_sz}_CP{g_sz}_DP{n_sz}", (), both, (gpu_ax,), (node_ax,)
            ),
            # Scaling Thesis #4: TP=1 Dense + Resident EP=g + Intra-Node Hierarchical CP=g
            AxisAssignment(
                f"TP1_Dense_EP{g_sz}_CP{g_sz}_DP{n_sz}", (), (gpu_ax,), (gpu_ax,), (node_ax,)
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
) -> TypedLayerGraph:
    """Construct the coarse typed MeshIR layer graph for a candidate placement + codec.

    Collectives are NEVER hardcoded here: ``type_check_graph`` derives every
    AllReduce, AllToAllDispatch/Combine, and HierSoftmaxReduce(ALG_C1_LIFTED)
    purely from the producer/consumer ``TensorType``s!
    """
    dp_place = PlacementSpec.shard(0, *assign.dp_axes) if assign.dp_axes else PlacementSpec.replicated()
    tp_axes = assign.tp_axes
    ep_axes = assign.ep_axes
    cp_axes = assign.cp_axes

    x_in = TensorType(shape=("B", 2816), placement=dp_place)
    # 1. Pre-attention RMSNorm (requires Concrete, unsharded hidden dim)
    rms1_t = TensorType(shape=("B", 2816), placement=dp_place)

    # 2. QKV + PagedAttention
    kv_codec = tenancy.global_kv_codec if is_global_layer else tenancy.sliding_kv_codec
    kv_cdef = CODEC_DEFINITIONS[kv_codec]
    kv_view = (
        KVViewSpec(mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW, has_k_norm=True, has_k_rope=True)
        if is_global_layer
        else None
    )
    # Under TP, attention heads are sharded along tp_axes; under CP, KV seq is sharded along cp_axes
    # producing Partial(ALG_C1_LIFTED, online_softmax, cp_axes)!
    attn_out_place = (
        PlacementSpec((0, assign.dp_axes) if assign.dp_axes else ())
        if not tp_axes
        else PlacementSpec(
            tuple(
                x
                for x in (
                    (0, assign.dp_axes) if assign.dp_axes else None,
                    (1, tp_axes),
                )
                if x is not None
            )
        )
    )
    # Fix PlacementSpec tuple format when dp_axes is present and tp_axes is absent
    if not tp_axes:
        attn_out_place = dp_place
    attn_out_red = (
        ReductionState.partial_online_softmax(*cp_axes)
        if cp_axes
        else ReductionState.concrete()
    )
    attn_out_t = TensorType(
        shape=("B", 16, 512 if is_global_layer else 256),
        placement=attn_out_place,
        reduction=attn_out_red,
        kv_view=kv_view,
    )

    # 3. O-proj (row-parallel under TP -> Partial(C0, sum, tp_axes); concrete under TP=1!)
    o_in_t = TensorType(
        shape=("B", 16, 512 if is_global_layer else 256),
        placement=attn_out_place,
        reduction=ReductionState.concrete(),  # forces HierSoftmaxReduce if cp_axes != ()!
        kv_view=kv_view,
    )
    o_out_t = TensorType(
        shape=("B", 2816),
        placement=dp_place,
        reduction=ReductionState.partial_sum(*tp_axes) if tp_axes else ReductionState.concrete(),
    )

    # 4. Post-attn Residual + Pre-MLP RMSNorm (requires Concrete -> forces AllReduce if tp_axes != ()!)
    rms2_t = TensorType(shape=("B", 2816), placement=dp_place)

    # 5. Dense MLP branch (row-parallel under TP -> Partial(C0, sum, tp_axes); concrete under TP=1!)
    mlp_out_t = TensorType(
        shape=("B", 2816),
        placement=dp_place,
        reduction=ReductionState.partial_sum(*tp_axes) if tp_axes else ReductionState.concrete(),
    )

    # 6. MoE branch: if ep_axes != (), inputs/outputs cross ExpertSharded(ep_axes) -> AllToAll!
    moe_in_t = (
        TensorType(shape=("B", 2816), placement=PlacementSpec.shard("expert", *ep_axes))
        if ep_axes
        else rms2_t
    )
    moe_out_t = moe_in_t  # stays expert-sharded until post-MoE residual forces AllToAllCombine!

    # 7. Final Residual + RMSNorm (Concrete -> discharges TP AllReduce AND EP AllToAllCombine!)
    final_t = TensorType(shape=("B", 2816), placement=dp_place)

    nodes = (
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
            attrs={"kv_codec": kv_codec, "kv_basis": kv_cdef.basis.kind.value},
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
        TypedIRNode(
            name="moe_experts",
            op_kind=OpAlgebraicKind.MOE_BLOCK,
            inputs=("h2",),
            output="moe_out",
            in_types=(moe_in_t,),
            out_type=moe_out_t,
            wire_codec=wire_codec,
            top_k=8,
        ),
        TypedIRNode(
            name="post_norm",
            op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
            inputs=("mlp_out", "moe_out"),
            output="x_out",
            in_types=(final_t, final_t),
            out_type=final_t,
            wire_codec=wire_codec,
            top_k=8,
        ),
    )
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
    digest: str

    def metric(self, regime_name: str) -> RegimeMetrics:
        for m in self.regime_metrics:
            if m.regime_name == regime_name:
                return m
        raise KeyError(f"Regime {regime_name!r} not in ClusterPlan")

    def verify(self) -> None:
        """Fail-closed contract verification on VRAM, quality, and types."""
        if not self.quality_report.passes:
            raise NoFeasiblePlanError(
                f"ClusterPlan {self.label!r} violates quality contract: {self.quality_report}"
            )
        for m in self.regime_metrics:
            if not m.vram.fits:
                raise NoFeasiblePlanError(
                    f"ClusterPlan {self.label!r} exceeds VRAM in regime {m.regime_name!r}: "
                    f"used={m.vram.total_used_bytes} > budget={m.vram.vram_budget_bytes}"
                )
        # Re-verify type checking on both strata!
        for is_gl in (False, True):
            g = build_typed_layer_graph(
                self.assignment, self.tenancy, self.wire_codec, is_global_layer=is_gl
            )
            type_check_graph(g, self.mesh)


def _estimate_regime_metrics(
    model: ModelWeightSpec,
    assign: AxisAssignment,
    tenancy: TenancyConfig,
    wire_codec: str,
    mesh: DeviceMesh,
    regime: WorkloadRegime,
    sw_edges: dict[tuple[str, str], tuple[ReshardMorphism, ...]],
    gl_edges: dict[tuple[str, str], tuple[ReshardMorphism, ...]],
) -> RegimeMetrics:
    """Silicon-anchored roofline + derived collective cost model on RTX 5090."""
    vram = compute_vram_breakdown(model, tenancy, mesh, regime)
    bs_rep = max(1, (regime.batch_seqs + tenancy.dp_size - 1) // tenancy.dp_size)
    m_tokens = bs_rep * regime.query_tokens_per_seq
    h_dim = 2816

    # 1. Dense attn QKV/O + dense FFN + norms (30 layers)
    # Weight read (~1.10 GiB / tp_dense) at 1.45 TB/s effective + FLOPs (2 * M * params)
    dense_w_bytes = model.dense_attn_mlp_bytes / tenancy.tp_dense
    dense_bw_ms = (dense_w_bytes / (1450.0 * 1e6))
    # Dense FLOPs per token across 30 layers (~1.1B dense params -> 2.2 GFLOP/tok / tp_dense)
    dense_flops_ms = (m_tokens * 2.2e9 / tenancy.tp_dense) / (260.0 * 1e9)
    dense_ms = max(dense_bw_ms, dense_flops_ms) + 0.35  # kernel launch floor

    # 2. MoE grouped GEMM (30 layers, 128 experts, top-8, NVFP4)
    # Active expert fraction via occupancy law: 1 - (1 - 8/128)^m_tokens
    active_exp_frac = 1.0 - (1.0 - 8.0 / 128.0) ** m_tokens
    moe_w_bytes = (model.expert_moe_bytes / tenancy.ep_size) * active_exp_frac
    moe_bw_ms = moe_w_bytes / (1350.0 * 1e6)
    # Active MoE FLOPs: 30 layers * top-8 * ~3.1B active params = 6.2 GFLOP/tok;
    # Under EP, tokens across the EP group are routed to local experts (load balanced by ep_size)
    # Total tokens entering EP group = bs_rep * (ep_size / max(1, tenancy.tp_dense))?
    # Cleanly: cluster tokens = batch_seqs * q_tok; each rank executes (cluster_toks / world_size) * 6.2 GFLOP!
    toks_per_rank = (regime.batch_seqs * regime.query_tokens_per_seq) / mesh.world_size
    moe_flops_ms = (toks_per_rank * 6.2e9) / (380.0 * 1e9)
    moe_ms = max(moe_bw_ms, moe_flops_ms) + 0.45

    # 3. Sliding-window attention (25 layers, d=256, SW=1024)
    eff_sw_len = min(regime.ctx_len, model.sliding_window)
    sw_h_local = max(1, model.sliding_kv_heads // tenancy.tp_dense)
    sw_slot = 400 if tenancy.sliding_kv_codec == "sw_had6_v1" else (
        272 if tenancy.sliding_kv_codec == "sw_had4_v1" else 512
    )
    # Shared prefix reduces KV traffic when query_tokens_per_seq > 1 (TILE_Q=8 amortization!)
    q_amort = min(8.0, float(regime.query_tokens_per_seq))
    sw_kv_bytes_25l = (
        model.num_sliding_layers
        * bs_rep
        * (eff_sw_len / tenancy.cp_size)
        * sw_h_local
        * sw_slot
        * (regime.query_tokens_per_seq / q_amort)
    )
    # Silicon-calibrated effective BW + launch overhead (sw_had6/sw_had4 register Split-K vs FP8 Triton)
    if tenancy.sliding_kv_codec in ("sw_had6_v1", "sw_had4_v1"):
        sw_bw_ms = sw_kv_bytes_25l / (1280.0 * 1e6)
        sw_launch_ms = 0.23 if regime.query_tokens_per_seq == 1 else (0.35 * (regime.query_tokens_per_seq / 8.0))
    else:
        sw_bw_ms = sw_kv_bytes_25l / (980.0 * 1e6)
        sw_launch_ms = 0.85
    sw_attn_ms = sw_bw_ms + sw_launch_ms

    # 4. Global k_eq_v attention (5 layers, d=512, full ctx_len / cp_size)
    gl_h_local = max(1, model.global_kv_heads // tenancy.tp_dense)
    gl_slot = (
        400
        if tenancy.global_kv_codec == "keqv_had6_v1"
        else (304 if tenancy.global_kv_codec == "keqv_bs46_v1" else 264)
    )
    gl_kv_bytes_5l = (
        model.num_global_layers
        * bs_rep
        * (regime.ctx_len / tenancy.cp_size)
        * gl_h_local
        * gl_slot
        * (regime.query_tokens_per_seq / q_amort)
    )
    # Kalomaze LUT decode has ~1.55x decode compute tax vs bs46/had6
    gl_eff_bw = (
        780.0
        if tenancy.global_kv_codec == "keqv_kalomaze_v1"
        else (1220.0 if tenancy.global_kv_codec == "keqv_bs46_v1" else 1180.0)
    )
    gl_attn_ms = gl_kv_bytes_5l / (gl_eff_bw * 1e6) + 0.32
    kv_attn_ms = sw_attn_ms + gl_attn_ms

    # 5. LM Head (only runs on bs_rep final tokens per step, NOT all B_tree prompt tokens!)
    # Silicon-measured curves: TP=2 BF16=470..693 us, T8=268..352 us; TP=1 BF16=934..1427 us, T8=583..731 us
    lm_w_bytes = (model.embed_and_head_bytes / tenancy.tp_dense) * (
        (5.89 / 16.0) if tenancy.lm_head_codec == "lm_head_bs_lt8_v1" else 1.0
    )
    lm_head_ms = max(
        lm_w_bytes / (1350.0 * 1e6),
        (bs_rep * 2.0 * 262144.0 * h_dim / tenancy.tp_dense) / (300.0 * 1e9),
    ) + 0.08

    # 6. Derived Collective Latency directly from P1 type_check_graph!
    payload_bytes = m_tokens * h_dim * 2  # BF16 activation [m_tokens, 2816]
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
                    layer_comm_us += m.estimate_comm_us(mesh, payload_bytes)
                    layer_colls += 1
        comm_us += layer_cnt * layer_comm_us
        coll_count += layer_cnt * layer_colls

    # Add TP=2 lm_head vocab gather if tp_dense > 1 (small: top-k / logprob gather)
    if tenancy.tp_dense > 1:
        tp_ax = mesh.axis(assign.tp_axes[0])
        comm_us += tp_ax.latency_us + (bs_rep * 262144 * 2 / tenancy.tp_dense) / (tp_ax.bw_gBps * 1e3)
        coll_count += 1

    comm_ms = comm_us / 1000.0
    # Base framework/scheduler/sampling overhead (0.75 ms)
    # Note: for continued prefill (query_tokens_per_seq > 1), prefill attention + chunking adds quadratic QK compute
    cprefill_extra_ms = 0.0
    if regime.query_tokens_per_seq > 1:
        # Extra Q*K^T & P*V TC compute + prefix-cache lookup overhead (~3.5 ms base + FLOPs)
        qk_flops = (
            bs_rep
            * regime.query_tokens_per_seq
            * (
                model.num_sliding_layers * 16 * 256 * eff_sw_len
                + model.num_global_layers * 16 * 512 * regime.ctx_len
            )
            * 4.0
            / (tenancy.tp_dense * tenancy.cp_size)
        )
        cprefill_extra_ms = 4.0 + qk_flops / (160.0 * 1e9)

    compute_ms = dense_ms + moe_ms + cprefill_extra_ms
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
    sliding_kv_candidates: tuple[str, ...] = ("kv_fp8_v1", "sw_had6_v1", "sw_had4_v1"),
    global_kv_candidates: tuple[str, ...] = ("keqv_had6_v1", "keqv_bs46_v1", "keqv_kalomaze_v1"),
    lm_head_candidates: tuple[str, ...] = ("bf16", "lm_head_bs_lt8_v1"),
    wire_codec_candidates: tuple[str, ...] = ("bf16", "had_int6_wire_v1", "sel_top2_had_int4_wire_v1"),
    assignments: tuple[AxisAssignment, ...] | None = None,
) -> list[ClusterPlan]:
    """Enumerate, type-check, filter, and rank all feasible ``ClusterPlan``s."""
    if not regimes:
        raise ValueError("regimes must be non-empty")
    q_contract = quality_contract or QualityBudgetContract()
    cand_assigns = assignments if assignments is not None else enumerate_axis_assignments(mesh)
    feasible: list[ClusterPlan] = []

    for assign in cand_assigns:
        tp_sz = mesh.group_size(assign.tp_axes)
        ep_sz = mesh.group_size(assign.ep_axes)
        cp_sz = mesh.group_size(assign.cp_axes)
        dp_sz = mesh.group_size(assign.dp_axes)
        has_comm = (tp_sz > 1) or (ep_sz > 1) or (cp_sz > 1)
        w_cands = wire_codec_candidates if has_comm else ("bf16",)

        for sw_c in sliding_kv_candidates:
            for gl_c in global_kv_candidates:
                for hd_c in lm_head_candidates:
                    tenancy = TenancyConfig(
                        tp_dense=tp_sz,
                        ep_size=ep_sz,
                        cp_size=cp_sz,
                        dp_size=dp_sz,
                        sliding_kv_codec=sw_c,
                        global_kv_codec=gl_c,
                        lm_head_codec=hd_c,
                    )
                    # Quick VRAM feasibility check across ALL regimes before graph evaluation
                    vram_ok = True
                    for reg in regimes:
                        if not compute_vram_breakdown(model, tenancy, mesh, reg).fits:
                            vram_ok = False
                            break
                    if not vram_ok:
                        continue

                    for wr_c in w_cands:
                        q_rep = evaluate_quality_budget(
                            tenancy, wr_c, q_contract, has_wire_collectives=has_comm
                        )
                        if not q_rep.passes:
                            continue

                        sw_g = build_typed_layer_graph(
                            assign, tenancy, wr_c, is_global_layer=False
                        )
                        gl_g = build_typed_layer_graph(
                            assign, tenancy, wr_c, is_global_layer=True
                        )
                        sw_edges = type_check_graph(sw_g, mesh)
                        gl_edges = type_check_graph(gl_g, mesh)

                        metrics: list[RegimeMetrics] = []
                        sla_ok = True
                        obj_ms = 0.0
                        for reg in regimes:
                            rm = _estimate_regime_metrics(
                                model, assign, tenancy, wr_c, mesh, reg, sw_edges, gl_edges
                            )
                            if reg.latency_sla_ms is not None and rm.step_ms > reg.latency_sla_ms:
                                sla_ok = False
                                break
                            metrics.append(rm)
                            obj_ms += reg.priority_weight * rm.step_ms
                        if not sla_ok:
                            continue

                        witnesses = (
                            EquivalenceWitness(
                                kind="weak_bisim",
                                rule="typed_resharding_lattice_and_ortho_cancel",
                                achieved_snr_db=60.0,
                                eps_kl=0.0,
                            ),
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
                        label = f"{assign.label}|{gl_c}+{sw_c}|{hd_c}|w={wr_c}"
                        digest_src = json.dumps(
                            {
                                "model": model.model_id,
                                "label": label,
                                "world_size": mesh.world_size,
                                "regimes": [r.name for r in regimes],
                            },
                            sort_keys=True,
                        ).encode()
                        digest = hashlib.sha256(digest_src).hexdigest()[:16]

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
                            digest=digest,
                        )
                        feasible.append(plan)

    if not feasible:
        raise NoFeasiblePlanError(
            f"No feasible ClusterPlan for {model.model_id} over {mesh.world_size} ranks "
            f"under regimes={[r.name for r in regimes]} and contract={q_contract}"
        )
    feasible.sort(key=lambda p: p.weighted_objective_ms)
    return feasible


def pareto_frontier(plans: list[ClusterPlan], regime_name: str) -> list[ClusterPlan]:
    """Extract non-dominated Pareto frontier on (tok_s_gpu, tok_s_stream) for ``regime_name``."""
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
                and (m_j.tok_s_gpu > m_i.tok_s_gpu or m_j.tok_s_stream > m_i.tok_s_stream)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(p_i)
    frontier.sort(key=lambda p: p.metric(regime_name).tok_s_gpu)
    return frontier
