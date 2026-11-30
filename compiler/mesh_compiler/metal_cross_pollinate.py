# SPDX-License-Identifier: Apache-2.0
"""Metal 4 / M5 Ultra cross-pollination bridge: graph_solver + bisim + metal_ep_rdma + KV/LMHead.

Unifies the SM120 / vLLM ``mesh_compiler`` optimization stack onto Apple Silicon Metal 4:

  1. ``solve_metal_cluster_plan(model_kind, world_size, regimes, ...)``:
     Bridges ``graph_solver.solve_bucketed_ir_graph``, ``bisim_rewrites.run_weak_bisim_rewrites``,
     ``push_mode_solver``, ``metal_lm_head``, and ``metal_ep_rdma`` into an actionable,
     witness-certified ``MetalClusterLoweringPlan`` emitting per-stratum:
       - 1-push vs 2-push attention placement
       - Sub-8-bpe 3-tier BlockSplit LM head tiering + ``PassCommuteSoftCapBeforeGather``
       - Gemma-4 ``SHARED_PAYLOAD_DUAL_VIEW`` (``K==V``) vs Orthogonal-Cancelled FWHT-64 KV
         lowering + ``PassCancelOrthogonalTransforms``
       - EP=2/4 ``had_int6_pk`` / ``had_int8`` / ``bf16`` ``/mesh0`` RDMA lowering specs
         with 16 KiB-aligned ping-pong arenas and ``MTLSharedEvent`` fork/join edges.
  2. ``run_metal_paged_kv_attention(...)``:
     Direct Metal 4 execution helper driving ``MG_OP_KV_COMPRESSED_STORE`` +
     ``MG_OP_PAGED_MIXED_ATTENTION`` with orthogonal-cancelled FWHT-64 and Gemma-4
     ``SHARED_PAYLOAD_DUAL_VIEW`` (``V = U``, ``K = RoPE(RMSNorm(U, k_norm_w))``).
"""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import math
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .cluster_solver import QualityBudgetContract, RuntimeCapabilityMatrix
from .codec_registry import (
    CODEC_DEFINITIONS,
    EquivalenceWitness,
    KVViewMode,
    KVViewSpec,
    StorageCodec,
)
from .compiled_plan import CompiledOpPlan
from .fx_metal import (
    MG_BUF_STATE,
    MG_DTYPE_BF16,
    MG_OP_KV_COMPRESSED_STORE,
    MG_OP_PAGED_MIXED_ATTENTION,
    MeshGraphOpStruct,
    load_libmesh_graph,
)
from .graph_solver import BucketedIRSolution, SolvedIRGraph, solve_bucketed_ir_graph
from .metal_ep_rdma import (
    SUPPORTED_EP_SIZES,
    MetalRdmaEpLoweringSpec,
    build_metal_ep_rdma_compiled_plan,
    emit_metal_ep_rdma_ops,
)
from .metal_lm_head import (
    _metal_packed_bytes,
    certify_softcap_commutation,
    select_metal_lm_head_tiers,
)
from .placement_ir import (
    DeviceMesh,
    OpAlgebraicKind,
    PlacementSpec,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
)
from .push_mode_solver import HardwareProfile, LayerAttnSpec, solve_layer_push_mode
from .topology import TopologyGraph
from .vram_capacity import WorkloadRegime

# Bitmasks matching rdma/mesh-graph.mm MG_OP_PAGED_MIXED_ATTENTION `op.u[7]` (aflags)
METAL_AFLAG_REL_CLAMP = 1 << 0
METAL_AFLAG_SINK_PER_TOK = 1 << 1
METAL_AFLAG_SINK_PER_HEAD = 1 << 2
METAL_AFLAG_COMPACT_SLOTS = 1 << 3
METAL_AFLAG_SINK_BF16 = 1 << 4
METAL_AFLAG_ORTHO_CANCELLED = 1 << 5
METAL_AFLAG_KEQV_ROPE = 1 << 6
METAL_AFLAG_KEQV_K_NORM = 1 << 7


@dataclass(frozen=True)
class MetalModelPreset:
    """Architectural specification for Metal 4 cluster plan solving."""

    model_kind: str
    d_model: int
    vocab_size: int
    softcap: float
    num_sliding_layers: int
    num_global_layers: int
    sliding_window: int
    n_q_heads: int
    sliding_kv_heads: int
    global_kv_heads: int
    sliding_head_dim: int
    global_head_dim: int
    global_dual_view_keqv: bool
    global_rope_half_dim: int
    is_moe: bool
    num_experts: int
    top_k: int
    moe_inter_dim: int
    dense_ffn_dim: int
    weight_bytes_per_param: float = 0.5625  # NVFP4 4.5 bpe


MODEL_PRESETS: dict[str, MetalModelPreset] = {
    "gemma4_26b_a4b": MetalModelPreset(
        model_kind="gemma4_26b_a4b",
        d_model=2816,
        vocab_size=262144,
        softcap=30.0,
        num_sliding_layers=25,
        num_global_layers=5,
        sliding_window=1024,
        n_q_heads=16,
        sliding_kv_heads=8,
        global_kv_heads=2,
        sliding_head_dim=256,
        global_head_dim=512,
        global_dual_view_keqv=True,
        global_rope_half_dim=64,
        is_moe=True,
        num_experts=128,
        top_k=8,
        moe_inter_dim=704,
        dense_ffn_dim=2112,
        weight_bytes_per_param=0.5625,
    ),
    "gemma4_e2b": MetalModelPreset(
        model_kind="gemma4_e2b",
        d_model=1536,
        vocab_size=262144,
        softcap=30.0,
        num_sliding_layers=28,
        num_global_layers=7,
        sliding_window=512,
        n_q_heads=8,
        sliding_kv_heads=4,
        global_kv_heads=2,
        sliding_head_dim=256,
        global_head_dim=512,
        global_dual_view_keqv=True,
        global_rope_half_dim=64,
        is_moe=False,
        num_experts=0,
        top_k=0,
        moe_inter_dim=0,
        dense_ffn_dim=6144,
        weight_bytes_per_param=0.5625,
    ),
    "inkling2_mini": MetalModelPreset(
        model_kind="inkling2_mini",
        d_model=2304,
        vocab_size=200058,
        softcap=0.0,
        num_sliding_layers=18,
        num_global_layers=6,
        sliding_window=1024,
        n_q_heads=16,
        sliding_kv_heads=2,
        global_kv_heads=2,
        sliding_head_dim=128,
        global_head_dim=128,
        global_dual_view_keqv=False,
        global_rope_half_dim=0,
        is_moe=True,
        num_experts=128,
        top_k=8,
        moe_inter_dim=768,
        dense_ffn_dim=2304,
        weight_bytes_per_param=0.5625,
    ),
}


@dataclass(frozen=True)
class MetalStratumLowering:
    """Actionable Metal 4 lowering recommendation for one layer stratum."""

    stratum_name: str
    layer_count: int
    is_global: bool
    push_mode: str
    attn_replicated: bool
    t_1push_us: float
    t_2push_us: float
    kv_codec: str
    kv_view_mode: str
    ortho_cancelled_fwht64: bool
    metal_attn_flags: int
    tp_axes: tuple[str, ...]
    ep_axes: tuple[str, ...]
    dp_axes: tuple[str, ...]
    ep_backend: str
    wire_codec: str
    applied_bisim_rules: tuple[str, ...]
    witnesses: tuple[EquivalenceWitness, ...]


@dataclass(frozen=True)
class MetalLMHeadRecommendation:
    """Actionable Metal 4 <8 bpe BlockSplit LM head lowering recommendation."""

    vocab_size: int
    hidden_size: int
    tp_size: int
    local_vocab: int
    tier_widths: tuple[int, int, int]
    tier_codecs: tuple[str, str, str]
    target_avg_bpe: float
    predicted_avg_bpe: float
    packed_bytes_per_rank: int
    bf16_bytes_per_rank: int
    softcap: float
    commute_softcap_before_gather: bool
    applied_bisim_rules: tuple[str, ...]
    witnesses: tuple[EquivalenceWitness, ...]


@dataclass(frozen=True)
class MetalBucketLowering:
    """Solved Metal 4 lowering plan for one workload regime bucket."""

    regime_name: str
    batch_seqs: int
    query_tokens_per_seq: int
    ctx_len: int
    critical_path_ms: float
    peak_vram_bytes: int
    total_kl: float
    strata: tuple[MetalStratumLowering, ...]
    concurrent_groups: tuple[tuple[str, ...], ...]
    ep_plan: CompiledOpPlan | None
    ep_lowering: MetalRdmaEpLoweringSpec | None
    applied_bisim_rules: tuple[str, ...]
    witnesses: tuple[EquivalenceWitness, ...]


@dataclass(frozen=True)
class MetalClusterLoweringPlan:
    """Complete witness-certified Metal 4 lowering plan across all buckets & strata."""

    model_kind: str
    world_size: int
    hardware: str
    resident_ep_axes: tuple[str, ...]
    weighted_objective_ms: float
    peak_vram_bytes: int
    buckets: dict[str, MetalBucketLowering]
    lm_head: MetalLMHeadRecommendation
    all_witnesses: tuple[EquivalenceWitness, ...]
    plan_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_kind": self.model_kind,
            "world_size": self.world_size,
            "hardware": self.hardware,
            "resident_ep_axes": list(self.resident_ep_axes),
            "weighted_objective_ms": round(self.weighted_objective_ms, 4),
            "peak_vram_bytes": self.peak_vram_bytes,
            "plan_digest": self.plan_digest,
            "lm_head": {
                "vocab_size": self.lm_head.vocab_size,
                "hidden_size": self.lm_head.hidden_size,
                "tp_size": self.lm_head.tp_size,
                "local_vocab": self.lm_head.local_vocab,
                "tier_widths": list(self.lm_head.tier_widths),
                "tier_codecs": list(self.lm_head.tier_codecs),
                "predicted_avg_bpe": round(self.lm_head.predicted_avg_bpe, 4),
                "softcap": self.lm_head.softcap,
                "commute_softcap_before_gather": self.lm_head.commute_softcap_before_gather,
                "applied_bisim_rules": list(self.lm_head.applied_bisim_rules),
            },
            "buckets": {
                bname: {
                    "batch_seqs": b.batch_seqs,
                    "query_tokens_per_seq": b.query_tokens_per_seq,
                    "ctx_len": b.ctx_len,
                    "critical_path_ms": round(b.critical_path_ms, 4),
                    "peak_vram_bytes": b.peak_vram_bytes,
                    "total_kl": round(b.total_kl, 6),
                    "concurrent_groups": [list(g) for g in b.concurrent_groups],
                    "ep_lowering": (
                        {
                            "ep_size": b.ep_lowering.ep_size,
                            "wire_codec": b.ep_lowering.wire_codec,
                            "wire_compression_ratio": round(b.ep_lowering.wire_compression_ratio, 3),
                            "transport": b.ep_lowering.transport,
                            "ring_order": list(b.ep_lowering.ring_schedule.order),
                            "bottleneck_rate_gbs": b.ep_lowering.ring_schedule.bottleneck_rate_gbs,
                            "shared_events": [e.name for e in b.ep_lowering.shared_events],
                            "plan_digest": b.ep_lowering.plan_digest,
                        }
                        if b.ep_lowering is not None
                        else None
                    ),
                    "strata": [
                        {
                            "stratum_name": s.stratum_name,
                            "layer_count": s.layer_count,
                            "is_global": s.is_global,
                            "push_mode": s.push_mode,
                            "attn_replicated": s.attn_replicated,
                            "t_1push_us": s.t_1push_us,
                            "t_2push_us": s.t_2push_us,
                            "kv_codec": s.kv_codec,
                            "kv_view_mode": s.kv_view_mode,
                            "ortho_cancelled_fwht64": s.ortho_cancelled_fwht64,
                            "metal_attn_flags": s.metal_attn_flags,
                            "ep_backend": s.ep_backend,
                            "wire_codec": s.wire_codec,
                            "applied_bisim_rules": list(s.applied_bisim_rules),
                        }
                        for s in b.strata
                    ],
                }
                for bname, b in self.buckets.items()
            },
            "witness_count": len(self.all_witnesses),
        }


def _default_regimes() -> tuple[WorkloadRegime, ...]:
    return (
        WorkloadRegime("decode_b1_4k", ctx_len=4096, batch_seqs=1, query_tokens_per_seq=1, priority_weight=0.5),
        WorkloadRegime("verify_b1_k4_8k", ctx_len=8192, batch_seqs=1, query_tokens_per_seq=4, priority_weight=0.3),
        WorkloadRegime("serve_b8_8k", ctx_len=8192, batch_seqs=8, query_tokens_per_seq=1, priority_weight=0.2),
    )


def _build_stratum_graph(
    preset: MetalModelPreset,
    *,
    is_global: bool,
) -> TypedLayerGraph:
    """Build a coarse ``TypedLayerGraph`` for one sliding or global stratum."""
    d = preset.d_model
    h_q = preset.n_q_heads
    h_kv = preset.global_kv_heads if is_global else preset.sliding_kv_heads
    hd = preset.global_head_dim if is_global else preset.sliding_head_dim
    dual_view = is_global and preset.global_dual_view_keqv
    kv_view = (
        KVViewSpec(
            mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW,
            k_norm_eps=1e-6,
            rope_theta=1_000_000.0,
            has_k_norm=True,
            has_k_rope=True,
        )
        if dual_view
        else None
    )

    rep = PlacementSpec.replicated()
    x_t = TensorType(("B", d), placement=rep)
    q_t = TensorType(("B", h_q, hd), placement=rep)
    attn_out_t = TensorType(("B", h_q, hd), placement=rep, kv_view=kv_view)

    # Attention QKV + O weight bytes (NVFP4)
    qkv_params = d * (h_q * hd + (1 if dual_view else 2) * h_kv * hd)
    o_params = (h_q * hd) * d
    qkv_bytes = int(qkv_params * preset.weight_bytes_per_param)
    o_bytes = int(o_params * preset.weight_bytes_per_param)
    kv_bf16_bpt = (1 if dual_view else 2) * h_kv * hd * 2

    attn_attrs: dict[str, Any] = {
        "num_kv_heads": h_kv,
        "kv_head_dim": hd,
        "kv_bytes_per_token": kv_bf16_bpt,
        "is_global": is_global,
        "independent_kv": not dual_view,
        "head_dim_index": 1,
        "weight_bytes": 0,
    }
    if not is_global and preset.sliding_window > 0:
        attn_attrs["sliding_window"] = preset.sliding_window
    if kv_view is not None:
        attn_attrs["kv_view"] = kv_view

    nodes: list[TypedIRNode] = [
        TypedIRNode(
            name="qkv_proj",
            op_kind=OpAlgebraicKind.CONTRACTION,
            inputs=("hidden",),
            output="q_act",
            in_types=(x_t,),
            out_type=q_t,
            attrs={
                "weight_bytes": qkv_bytes,
                "flops_per_token": 2 * qkv_params,
                "output_feature_dim": 1,
                "weight_bytes_per_param": preset.weight_bytes_per_param,
            },
        ),
        TypedIRNode(
            name="paged_attn",
            op_kind=OpAlgebraicKind.PAGED_ATTENTION,
            inputs=("q_act",),
            output="attn_ctx",
            in_types=(q_t,),
            out_type=attn_out_t,
            attrs=attn_attrs,
        ),
        TypedIRNode(
            name="o_proj",
            op_kind=OpAlgebraicKind.CONTRACTION,
            inputs=("attn_ctx",),
            output="attn_proj",
            in_types=(attn_out_t,),
            out_type=x_t,
            attrs={
                "weight_bytes": o_bytes,
                "flops_per_token": 2 * o_params,
                "input_contract_dim": 1,
                "weight_bytes_per_param": preset.weight_bytes_per_param,
            },
        ),
        TypedIRNode(
            name="attn_res",
            op_kind=OpAlgebraicKind.RESIDUAL_ADD,
            inputs=("hidden", "attn_proj"),
            output="post_attn",
            in_types=(x_t, x_t),
            out_type=x_t,
        ),
    ]

    if preset.is_moe:
        # Parallel shared dense FFN + routed MoE branch (classic Gemma-4 26B / Inkling-2)
        dense_params = 3 * d * preset.dense_ffn_dim
        moe_total_params = preset.num_experts * 3 * d * preset.moe_inter_dim
        moe_active_flops = 2 * preset.top_k * 3 * d * preset.moe_inter_dim
        nodes.extend(
            [
                TypedIRNode(
                    name="shared_ffn",
                    op_kind=OpAlgebraicKind.CONTRACTION,
                    inputs=("post_attn",),
                    output="shared_out",
                    in_types=(x_t,),
                    out_type=x_t,
                    attrs={
                        "weight_bytes": int(dense_params * preset.weight_bytes_per_param),
                        "flops_per_token": 2 * dense_params,
                        "weight_bytes_per_param": preset.weight_bytes_per_param,
                    },
                ),
                TypedIRNode(
                    name="moe_ffn",
                    op_kind=OpAlgebraicKind.MOE_BLOCK,
                    inputs=("post_attn",),
                    output="moe_out",
                    in_types=(x_t,),
                    out_type=x_t,
                    top_k=preset.top_k,
                    attrs={
                        "num_experts": preset.num_experts,
                        "top_k": preset.top_k,
                        "weight_bytes": int(moe_total_params * preset.weight_bytes_per_param),
                        "flops_per_token": moe_active_flops,
                        "weight_bytes_per_param": preset.weight_bytes_per_param,
                    },
                ),
                TypedIRNode(
                    name="ffn_join",
                    op_kind=OpAlgebraicKind.RESIDUAL_ADD,
                    inputs=("shared_out", "moe_out"),
                    output="ffn_sum",
                    in_types=(x_t, x_t),
                    out_type=x_t,
                ),
                TypedIRNode(
                    name="layer_res",
                    op_kind=OpAlgebraicKind.RESIDUAL_ADD,
                    inputs=("post_attn", "ffn_sum"),
                    output="layer_out",
                    in_types=(x_t, x_t),
                    out_type=x_t,
                ),
            ]
        )
    else:
        dense_params = 3 * d * preset.dense_ffn_dim
        nodes.extend(
            [
                TypedIRNode(
                    name="dense_ffn",
                    op_kind=OpAlgebraicKind.CONTRACTION,
                    inputs=("post_attn",),
                    output="ffn_out",
                    in_types=(x_t,),
                    out_type=x_t,
                    attrs={
                        "weight_bytes": int(dense_params * preset.weight_bytes_per_param),
                        "flops_per_token": 2 * dense_params,
                        "weight_bytes_per_param": preset.weight_bytes_per_param,
                    },
                ),
                TypedIRNode(
                    name="layer_res",
                    op_kind=OpAlgebraicKind.RESIDUAL_ADD,
                    inputs=("post_attn", "ffn_out"),
                    output="layer_out",
                    in_types=(x_t, x_t),
                    out_type=x_t,
                ),
            ]
        )

    sname = "global_layers" if is_global else "sliding_layers"
    return TypedLayerGraph(sname, {"hidden": x_t}, tuple(nodes), ("layer_out",))


def _resolve_metal_attn_flags(
    *,
    is_global: bool,
    dual_view_keqv: bool,
    ortho_cancelled: bool,
    rope_half_dim: int,
    page_size: int = 16,
) -> int:
    flags = (int(page_size) << 8) | METAL_AFLAG_COMPACT_SLOTS
    if dual_view_keqv:
        flags |= METAL_AFLAG_KEQV_ROPE | METAL_AFLAG_KEQV_K_NORM | (int(rope_half_dim) << 16)
    elif ortho_cancelled:
        flags |= METAL_AFLAG_ORTHO_CANCELLED
    if not is_global:
        flags |= METAL_AFLAG_REL_CLAMP
    return flags


def solve_metal_cluster_plan(
    model_kind: str,
    world_size: int,
    regimes: Sequence[WorkloadRegime] | None = None,
    *,
    hardware: str = "m5_ultra",
    allow_metal_rdma_ep: bool = True,
    metal_wire_codecs: tuple[str, ...] = ("bf16", "had_int8", "had_int6_pk"),
    quality_contract: QualityBudgetContract | None = None,
    lm_head_target_bpe: float = 7.5,
    topology: TopologyGraph | None = None,
    vram_bytes_per_rank: int | None = None,
) -> MetalClusterLoweringPlan:
    """Solve an end-to-end Metal 4 lowering plan across strata and regimes.

    Bridges ``graph_solver.solve_bucketed_ir_graph`` + ``bisim_rewrites`` +
    ``push_mode_solver`` + ``metal_ep_rdma`` + ``metal_lm_head``.
    """
    if model_kind not in MODEL_PRESETS:
        raise ValueError(f"Unknown model_kind={model_kind!r}; expected one of {sorted(MODEL_PRESETS)}")
    preset = MODEL_PRESETS[model_kind]
    hw = HardwareProfile.m5_max() if hardware == "m5_max" else HardwareProfile.m5_ultra()
    eff_vram = int(vram_bytes_per_rank) if vram_bytes_per_rank is not None else (
        128 * 1024**3 if hardware == "m5_max" else 256 * 1024**3
    )
    mesh = DeviceMesh.m5_ultra_cluster(
        max(1, int(world_size)),
        topology=topology,
        vram_bytes_per_rank=eff_vram,
        hardware_profile=hw,
    )
    eff_regimes = tuple(regimes) if regimes is not None else _default_regimes()
    caps = RuntimeCapabilityMatrix(
        allow_metal_rdma_ep=bool(allow_metal_rdma_ep),
        metal_wire_codecs=metal_wire_codecs,
    )
    qc = quality_contract or QualityBudgetContract(
        max_total_kl=0.25,
        min_sliding_kv_snr_db=18.0,
        min_global_kv_snr_db=24.0,
        min_lm_head_snr_db=20.0,
        min_wire_snr_db=20.0,
    )

    # Represent 1 canonical layer per stratum in graph_solver (scaled by multiplicity in budget/cost)
    stratum_defs: list[tuple[str, int, bool, TypedLayerGraph]] = []
    if preset.num_sliding_layers > 0:
        stratum_defs.append(
            ("sliding_layers", preset.num_sliding_layers, False, _build_stratum_graph(preset, is_global=False))
        )
    if preset.num_global_layers > 0:
        stratum_defs.append(
            ("global_layers", preset.num_global_layers, True, _build_stratum_graph(preset, is_global=True))
        )

    # Use count=1 per canonical stratum inside frontier search (exact per-stratum placement & bisim)
    strata_arg = tuple((name, 1, g) for name, _, _, g in stratum_defs)
    bucketed: BucketedIRSolution = solve_bucketed_ir_graph(
        strata_arg,
        mesh,
        eff_regimes,
        vram_budget_bytes=eff_vram,
        capabilities=caps,
        quality_contract=qc,
    )

    all_witnesses: list[EquivalenceWitness] = []
    buckets_out: dict[str, MetalBucketLowering] = {}

    for reg in eff_regimes:
        sol: SolvedIRGraph = bucketed.buckets[reg.name]
        b_witnesses: list[EquivalenceWitness] = list(sol.witnesses)
        b_rules: list[str] = list(sol.applied_bisim_rules)
        strata_lowerings: list[MetalStratumLowering] = []

        selected_ep_size = 1
        selected_ep_backend = "none"
        selected_wire_codec = "bf16"

        for s_idx, (s_name, layer_cnt, is_gl, _) in enumerate(stratum_defs):
            prefix = f"{s_idx}/{s_name}/0/"
            s_nodes = [n for n in sol.lowered_graph.nodes if n.name.startswith(prefix)]
            attn_node = next((n for n in s_nodes if n.op_kind == OpAlgebraicKind.PAGED_ATTENTION), None)
            moe_node = next((n for n in s_nodes if n.op_kind == OpAlgebraicKind.MOE_BLOCK), None)

            # Analytical 1-push vs 2-push decision from push_mode_solver
            kv_c = str(attn_node.attrs.get("kv_codec", "bf16")) if attn_node else "bf16"
            kv_bpe = CODEC_DEFINITIONS[kv_c].avg_bpe_payload / 8.0 if kv_c in CODEC_DEFINITIONS else 2.0
            dual_view = is_gl and preset.global_dual_view_keqv
            attn_spec = LayerAttnSpec(
                layer_idx=s_idx,
                d_model=preset.d_model,
                n_q_heads=preset.n_q_heads,
                n_kv_heads=preset.global_kv_heads if is_gl else preset.sliding_kv_heads,
                head_dim=preset.global_head_dim if is_gl else preset.sliding_head_dim,
                is_sliding=not is_gl,
                window=preset.sliding_window if not is_gl else 0,
                weight_bytes_per_param=preset.weight_bytes_per_param,
                kv_bytes_per_elem=kv_bpe * (0.5 if dual_view else 1.0),
            )
            push_dec = solve_layer_push_mode(
                attn_spec,
                world_size=mesh.world_size,
                M=reg.batch_seqs * reg.query_tokens_per_seq,
                seq_len=max(1, reg.ctx_len),
                hw=hw,
            )

            ortho_ok = bool(attn_node.attrs.get("ortho_cancelled", False)) if attn_node else False
            s_rules = tuple(r for r in sol.applied_bisim_rules if prefix in r or s_name in r)
            s_wits: list[EquivalenceWitness] = [
                w for w in sol.witnesses if prefix in w.rule or s_name in w.rule
            ]
            if dual_view:
                dv_wit = EquivalenceWitness(
                    kind="approx_variant" if kv_c != "bf16" else "weak_bisim",
                    rule=f"metal_dual_view_keqv:{s_name}:{kv_c}",
                    achieved_snr_db=CODEC_DEFINITIONS[kv_c].snr_db,
                    eps_kl=CODEC_DEFINITIONS[kv_c].kl_ref,
                    avg_bpe=CODEC_DEFINITIONS[kv_c].avg_bpe_payload,
                    cast_points=(f"{s_name}.k_norm_rope_view", f"{s_name}.v_shared_payload"),
                )
                s_wits.append(dv_wit)
                b_witnesses.append(dv_wit)

            tp_ax = tuple(attn_node.attrs.get("tp_axes", ())) if attn_node else ()
            ep_ax = tuple(moe_node.attrs.get("ep_axes", ())) if moe_node else ()
            dp_ax = tuple(moe_node.attrs.get("dp_axes", ())) if moe_node else ()
            ep_be = str(moe_node.attrs.get("ep_backend", "none")) if moe_node else "none"
            w_cod = str(moe_node.wire_codec) if moe_node else "bf16"

            if moe_node is not None and mesh.group_size(ep_ax) > 1:
                selected_ep_size = mesh.group_size(ep_ax)
                selected_ep_backend = ep_be
                selected_wire_codec = w_cod

            m_flags = _resolve_metal_attn_flags(
                is_global=is_gl,
                dual_view_keqv=dual_view,
                ortho_cancelled=ortho_ok,
                rope_half_dim=preset.global_rope_half_dim if dual_view else 0,
            )
            strata_lowerings.append(
                MetalStratumLowering(
                    stratum_name=s_name,
                    layer_count=layer_cnt,
                    is_global=is_gl,
                    push_mode="1-push" if push_dec.use_1push else "2-push",
                    attn_replicated=push_dec.use_1push,
                    t_1push_us=push_dec.t_1push_us,
                    t_2push_us=push_dec.t_2push_us,
                    kv_codec=kv_c,
                    kv_view_mode=(
                        KVViewMode.SHARED_PAYLOAD_DUAL_VIEW.value
                        if dual_view
                        else "independent_kv"
                    ),
                    ortho_cancelled_fwht64=ortho_ok,
                    metal_attn_flags=m_flags,
                    tp_axes=tp_ax,
                    ep_axes=ep_ax,
                    dp_axes=dp_ax,
                    ep_backend=ep_be,
                    wire_codec=w_cod,
                    applied_bisim_rules=s_rules,
                    witnesses=tuple(s_wits),
                )
            )

        # Emit Metal 4 /mesh0 RDMA EP plan + MTLSharedEvent lowering when EP is active
        ep_plan: CompiledOpPlan | None = None
        ep_lowering: MetalRdmaEpLoweringSpec | None = None
        if (
            preset.is_moe
            and allow_metal_rdma_ep
            and selected_ep_backend == "metal_rdma_ep"
            and selected_ep_size in SUPPORTED_EP_SIZES
        ):
            max_toks = max(1, reg.batch_seqs * reg.query_tokens_per_seq)
            eff_wire = selected_wire_codec if selected_wire_codec in ("bf16", "had_int8", "had_int6_pk") else "had_int6_pk"
            ep_plan = build_metal_ep_rdma_compiled_plan(
                max_tokens=max_toks,
                hidden_dim=preset.d_model,
                topk=preset.top_k,
                ep_size=selected_ep_size,
                wire_codec=eff_wire,
                target=hardware if hardware == "m5_ultra" else "m5_ultra",
            )
            ep_lowering = emit_metal_ep_rdma_ops(
                ep_plan,
                concurrent_groups=sol.concurrent_groups,
                topology=mesh.topology,
            )
            b_witnesses.extend(ep_plan.witnesses)

        buckets_out[reg.name] = MetalBucketLowering(
            regime_name=reg.name,
            batch_seqs=reg.batch_seqs,
            query_tokens_per_seq=reg.query_tokens_per_seq,
            ctx_len=reg.ctx_len,
            critical_path_ms=sol.critical_path_ms,
            peak_vram_bytes=sol.peak_vram_bytes,
            total_kl=sol.total_kl,
            strata=tuple(strata_lowerings),
            concurrent_groups=sol.concurrent_groups,
            ep_plan=ep_plan,
            ep_lowering=ep_lowering,
            applied_bisim_rules=tuple(dict.fromkeys(b_rules)),
            witnesses=tuple(b_witnesses),
        )
        all_witnesses.extend(b_witnesses)

    # LM Head < 8 bpe BlockSplit + PassCommuteSoftCapBeforeGather recommendation
    tp_lm = max(1, mesh.world_size)
    local_vocab = (preset.vocab_size + tp_lm - 1) // tp_lm
    tiers = select_metal_lm_head_tiers(local_vocab, preset.d_model, target_avg_bpe=lm_head_target_bpe)
    pk_bytes = _metal_packed_bytes(local_vocab, *tiers)
    pred_bpe = 8.0 * pk_bytes / (local_vocab * preset.d_model)
    lm_rw = (
        certify_softcap_commutation(
            preset.vocab_size, preset.d_model, world_size=tp_lm, softcap=preset.softcap
        )
        if preset.softcap > 0.0
        else None
    )
    lm_wits: list[EquivalenceWitness] = [
        EquivalenceWitness(
            kind="approx_variant",
            rule=f"metal_lm_head_block_split:{model_kind}:lt8bpe",
            achieved_snr_db=30.8,
            eps_kl=0.0,
            avg_bpe=pred_bpe,
            cast_points=("nvfp4_bulk", "mxfp8_mid", "bf16_hp"),
        )
    ]
    if lm_rw is not None:
        lm_wits.extend(lm_rw.witnesses)
    lm_rec = MetalLMHeadRecommendation(
        vocab_size=preset.vocab_size,
        hidden_size=preset.d_model,
        tp_size=tp_lm,
        local_vocab=local_vocab,
        tier_widths=tiers,
        tier_codecs=("nvfp4", "mxfp8", "bf16"),
        target_avg_bpe=lm_head_target_bpe,
        predicted_avg_bpe=pred_bpe,
        packed_bytes_per_rank=pk_bytes,
        bf16_bytes_per_rank=local_vocab * preset.d_model * 2,
        softcap=preset.softcap,
        commute_softcap_before_gather=bool(
            lm_rw is not None and any("commute_softcap_before_gather" in r for r in lm_rw.applied_rules)
        ),
        applied_bisim_rules=lm_rw.applied_rules if lm_rw is not None else (),
        witnesses=tuple(lm_wits),
    )
    all_witnesses.extend(lm_wits)

    tmp_plan = MetalClusterLoweringPlan(
        model_kind=model_kind,
        world_size=mesh.world_size,
        hardware=hardware,
        resident_ep_axes=bucketed.resident_ep_axes,
        weighted_objective_ms=bucketed.weighted_objective_ms,
        peak_vram_bytes=bucketed.peak_vram_bytes,
        buckets=buckets_out,
        lm_head=lm_rec,
        all_witnesses=tuple(all_witnesses),
        plan_digest="",
    )
    digest_payload = json.dumps(tmp_plan.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(digest_payload).hexdigest()[:16]
    return MetalClusterLoweringPlan(
        model_kind=tmp_plan.model_kind,
        world_size=tmp_plan.world_size,
        hardware=tmp_plan.hardware,
        resident_ep_axes=tmp_plan.resident_ep_axes,
        weighted_objective_ms=tmp_plan.weighted_objective_ms,
        peak_vram_bytes=tmp_plan.peak_vram_bytes,
        buckets=tmp_plan.buckets,
        lm_head=tmp_plan.lm_head,
        all_witnesses=tmp_plan.all_witnesses,
        plan_digest=digest,
    )


def _kv_slot_bytes_metal(codec_id: int, head_dim: int, bs46_n_hi: int = 2) -> int:
    n_blks = head_dim // 64
    if codec_id == int(StorageCodec.BF16):
        return head_dim * 2
    if codec_id == int(StorageCodec.HAD_INT8):
        return n_blks * 66
    if codec_id == int(StorageCodec.HAD_INT6):
        return n_blks * 50
    if codec_id == int(StorageCodec.HAD_INT4):
        return n_blks * 34
    if codec_id == int(StorageCodec.BS46):
        nhi = min(bs46_n_hi, n_blks)
        return nhi * 48 + (n_blks - nhi) * 32 + n_blks * 2
    return head_dim * 2


def run_metal_paged_kv_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    *,
    codec: StorageCodec = StorageCodec.HAD_INT6,
    bos_bf16_page0: bool = True,
    page_size: int = 16,
    scale: float | None = None,
    ortho_cancelled: bool = False,
    dual_view_keqv: bool = False,
    k_norm_w: torch.Tensor | None = None,
    k_norm_eps: float = 1e-6,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    n_bench_steps: int = 1,
    warm_steps: int = 0,
    lib_path: str | pathlib.Path | None = None,
) -> tuple[torch.Tensor, float, int]:
    """Execute ``MG_OP_KV_COMPRESSED_STORE`` + ``MG_OP_PAGED_MIXED_ATTENTION`` on Metal 4.

    Supports both:
      - ``ortho_cancelled=True``: pre-rotates ``Q`` once on entry and post-rotates ``O`` once on
        exit, eliminating per-token inverse FWHT-64 across all ``HAD_INT8/6/4`` & ``BS46`` pages.
      - ``dual_view_keqv=True``: Gemma-4 ``SHARED_PAYLOAD_DUAL_VIEW`` (single shared pool ``U``,
        logical ``V = U``, logical ``K = RoPE(RMSNorm(U, k_norm_w, k_norm_eps))``).

    Returns:
        ``(output_bf16 [B*q_len, H_q, D], attn_ms_per_step, pool_bytes)``
    """
    if dual_view_keqv and ortho_cancelled:
        raise ValueError("Orthogonal cancellation is illegal with RoPE/k_norm dual-view K!=V")

    lib = load_libmesh_graph(lib_path)
    q_bf = q.to(torch.bfloat16).contiguous()
    k_bf = k.to(torch.bfloat16).contiguous()
    v_bf = k_bf if (dual_view_keqv or v is None) else v.to(torch.bfloat16).contiguous()

    b_tot, h_q, d_head = int(q_bf.shape[0]), int(q_bf.shape[1]), int(q_bf.shape[2])
    seq_len, h_kv, _ = int(k_bf.shape[0]), int(k_bf.shape[1]), int(k_bf.shape[2])
    n_pages = (seq_len + page_size - 1) // page_size
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(d_head))
    k_eq_v = bool(dual_view_keqv or v is None)

    page_codecs = torch.full((n_pages,), int(codec), dtype=torch.uint8)
    if bos_bf16_page0 and n_pages > 0:
        page_codecs[0] = int(StorageCodec.BF16)

    offsets: list[int] = []
    cur = 0
    for pid in range(n_pages):
        offsets.append(cur)
        sb = _kv_slot_bytes_metal(int(page_codecs[pid].item()), d_head)
        cur += ((page_size * h_kv * sb + 255) // 256) * 256
    page_offsets = torch.tensor(offsets, dtype=torch.int64)
    pool_bytes = cur * (1 if k_eq_v else 2)
    slot_mapping = torch.arange(seq_len, dtype=torch.int64)
    block_table = torch.arange(n_pages, dtype=torch.int32).reshape(1, n_pages)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)

    def _add(h: int, t: torch.Tensor) -> tuple[int, torch.Tensor]:
        tc = t.contiguous()
        bid = lib.mesh_graph_add_buffer(h, tc.nbytes, MG_BUF_STATE, C.c_void_p(tc.data_ptr()), -1, 0)
        if bid < 0:
            raise RuntimeError(f"mesh_graph_add_buffer failed: {bid}")
        return bid, tc

    def _read(h: int, bid: int, shape: tuple[int, ...], dt: torch.dtype) -> torch.Tensor:
        ptr = lib.mesh_graph_buffer_ptr(h, bid)
        nb = math.prod(shape) * dt.itemsize
        raw = (C.c_byte * nb).from_address(ptr)
        return torch.frombuffer(raw, dtype=dt, count=math.prod(shape)).reshape(shape).clone()

    # Step 1: Compress KV pages once into kv_pool
    h_st = lib.mesh_graph_create(1, 0, b"metal_kv_store", 0)
    try:
        bk, _tk = _add(h_st, k_bf)
        bv, _tv = _add(h_st, v_bf)
        bpc, _tpc = _add(h_st, page_codecs)
        bpo, _tpo = _add(h_st, page_offsets)
        bsm, _tsm = _add(h_st, slot_mapping)
        bpool = lib.mesh_graph_add_buffer(h_st, pool_bytes, MG_BUF_STATE, None, -1, 0)
        op_st = MeshGraphOpStruct()
        op_st.kind = MG_OP_KV_COMPRESSED_STORE
        op_st.dtype = MG_DTYPE_BF16
        for i in range(12):
            op_st.in_buf[i] = -1
        for i in range(4):
            op_st.out_buf[i] = -1
        op_st.in_buf[0], op_st.in_buf[1], op_st.in_buf[2], op_st.in_buf[3], op_st.in_buf[4] = (
            bk, bv, bpc, bpo, bsm
        )
        op_st.out_buf[0] = bpool
        op_st.u[0], op_st.u[1], op_st.u[2], op_st.u[3], op_st.u[4], op_st.u[5] = (
            seq_len, h_kv, d_head, 1 if k_eq_v else 0, page_size, 1
        )
        lib.mesh_graph_add_op(h_st, C.byref(op_st))
        if lib.mesh_graph_compile(h_st) != 0:
            raise RuntimeError("mesh_graph_compile failed for KV store")
        wall = C.c_double(0.0)
        lib.mesh_graph_run(h_st, 1, 0, None, 0, C.byref(wall))
        packed_pool = _read(h_st, bpool, (pool_bytes,), torch.uint8)
    finally:
        lib.mesh_graph_destroy(h_st)

    # Step 2: Execute paged mixed attention on Metal 4
    h_at = lib.mesh_graph_create(1, 0, b"metal_kv_attn", 0)
    try:
        bq, _tq = _add(h_at, q_bf)
        bpool2, _tp2 = _add(h_at, packed_pool)
        bpc2, _tpc2 = _add(h_at, page_codecs)
        bpo2, _tpo2 = _add(h_at, page_offsets)
        bbt, _tbt = _add(h_at, block_table)
        bsl, _tsl = _add(h_at, seq_lens)
        bo = lib.mesh_graph_add_buffer(h_at, b_tot * h_q * d_head * 2, MG_BUF_STATE, None, -1, 0)

        op_at = MeshGraphOpStruct()
        op_at.kind = MG_OP_PAGED_MIXED_ATTENTION
        op_at.dtype = MG_DTYPE_BF16
        for i in range(12):
            op_at.in_buf[i] = -1
        for i in range(4):
            op_at.out_buf[i] = -1
        op_at.in_buf[0], op_at.in_buf[1], op_at.in_buf[2], op_at.in_buf[3], op_at.in_buf[4], op_at.in_buf[5] = (
            bq, bpool2, bpc2, bpo2, bbt, bsl
        )
        op_at.out_buf[0] = bo

        aflags = (page_size << 8) | METAL_AFLAG_COMPACT_SLOTS
        if ortho_cancelled:
            aflags |= METAL_AFLAG_ORTHO_CANCELLED
        kept_refs: list[torch.Tensor] = []
        if dual_view_keqv:
            if rope_cos is not None and rope_sin is not None:
                brc, trc = _add(h_at, rope_cos.float())
                brs, trs = _add(h_at, rope_sin.float())
                kept_refs.extend((trc, trs))
                op_at.in_buf[6], op_at.in_buf[7] = brc, brs
                rhd = int(rope_cos.shape[-1])
                aflags |= METAL_AFLAG_KEQV_ROPE | (rhd << 16)
            if k_norm_w is not None:
                bkn, tkn = _add(h_at, k_norm_w.to(torch.bfloat16))
                kept_refs.append(tkn)
                op_at.in_buf[11] = bkn
                aflags |= METAL_AFLAG_KEQV_K_NORM

        packed_cfg = (0 & 0xFFFF) | ((b_tot & 0x7FFF) << 16) | ((1 if k_eq_v else 0) << 31)
        op_at.u[0], op_at.u[1], op_at.u[2], op_at.u[3], op_at.u[4], op_at.u[5], op_at.u[6], op_at.u[7] = (
            b_tot, h_q, h_kv, d_head, 0, 0, packed_cfg, aflags
        )
        op_at.f[0], op_at.f[1], op_at.f[2] = eff_scale, 0.0, float(k_norm_eps)
        lib.mesh_graph_add_op(h_at, C.byref(op_at))
        if lib.mesh_graph_compile(h_at) != 0:
            raise RuntimeError("mesh_graph_compile failed for paged mixed attention")
        wall2 = C.c_double(0.0)
        attn_ms = float(lib.mesh_graph_run(h_at, int(n_bench_steps), int(warm_steps), None, 0, C.byref(wall2)))
        out = _read(h_at, bo, (b_tot, h_q, d_head), torch.bfloat16)
        _ = kept_refs
        return out, attn_ms, pool_bytes
    finally:
        lib.mesh_graph_destroy(h_at)


__all__ = [
    "METAL_AFLAG_COMPACT_SLOTS",
    "METAL_AFLAG_KEQV_K_NORM",
    "METAL_AFLAG_KEQV_ROPE",
    "METAL_AFLAG_ORTHO_CANCELLED",
    "MODEL_PRESETS",
    "MetalBucketLowering",
    "MetalClusterLoweringPlan",
    "MetalLMHeadRecommendation",
    "MetalModelPreset",
    "MetalStratumLowering",
    "run_metal_paged_kv_attention",
    "solve_metal_cluster_plan",
]
