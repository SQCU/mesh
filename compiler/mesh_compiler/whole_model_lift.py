# SPDX-License-Identifier: Apache-2.0
"""P5: Unified Entry-A (FXSubgraph) + Entry-B (CompiledOpPlan) Whole-Model Lifter.

Implements Section 7 (P5) of ``design/SPEC-aot-placement-collective-bisimulation.md``:
  - Lifts either a ``torch.fx.GraphModule`` (splitting at opaque Entry-B ops like
    ``unified_attention_with_output`` / ``fused_moe``) OR a solved ``ClusterPlan``
    into a unified ``LiftedModelGraph`` across all model strata (sliding layers,
    global ``k_eq_v`` layers, and tied/detached ``lm_head``).
  - Applies P4 ``run_weak_bisim_rewrites`` to every stratum, preserving Entry-A/B
    boundaries, ``EffectSpec``, and ``ScopedWorkspacePlan`` byte accounting.
  - Emits a portable, SHA-256 content-addressed JSON ``ClusterPlanBundle`` consumed
    by P6 (``vllm/compilation/cluster_plan_realizer.py``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .abi_schema import EDGE_BUFFER_ALIGN_BYTES
from .bisim_rewrites import RewriteResult, run_weak_bisim_rewrites
from .cluster_solver import (
    ClusterPlan,
    QualityBudgetContract,
    RuntimeCapabilityMatrix,
    build_typed_layer_graph,
    solve_cluster_plans,
)
from .codec_registry import CODEC_DEFINITIONS, EquivalenceWitness
from .compiled_plan import CompiledOpPlan, EntrypointKind, ScopedWorkspacePlan
from .placement_ir import (
    DeviceMesh,
    OpAlgebraicKind,
    PlacementSpec,
    ReductionState,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
    type_check_graph,
)
from .sm120_keqv_attn_sass import build_keqv_had6_compiled_plan
from .vram_capacity import ModelWeightSpec, WorkloadRegime

if TYPE_CHECKING:
    from .codec_algebra import CodecExpr
    from .codec_optimizer import PackedWeightBundle
    from .graph_lowering_dp import EdgeReprState, SolvedTileGraph
    from .hardware_model import NodeArch
    from .numerics_ir import MeshIRGraph
    from .wave_arena_ir import NodePageTablePlan, PersistentStatePort


@dataclass(frozen=True)
class EntrypointRef:
    """Binds a coarse ``TypedIRNode`` to its Entry-A FX or Entry-B Plan owner."""

    node_name: str
    entrypoint: EntrypointKind
    op_kind: str
    plan_digest: str
    workspace_bytes: int


@dataclass(frozen=True)
class LiftedStratum:
    """One rewritten canonical stratum (e.g. 25x sliding, 5x global, 1x lm_head)."""

    name: str
    layer_count: int
    rewrite: RewriteResult
    entry_refs: tuple[EntrypointRef, ...]
    workspace_bytes: int
    workspace_slots: tuple[dict[str, Any], ...] = ()
    tile_algebra_summary: dict[str, Any] | None = None


@dataclass(frozen=True)
class LiftedModelGraph:
    """Whole-model unified Entry-A + Entry-B graph ready for P6 runtime realization."""

    model_id: str
    cluster_plan: ClusterPlan
    strata: tuple[LiftedStratum, ...]
    total_workspace_bytes: int
    total_witnesses: tuple[EquivalenceWitness, ...]
    model_spec: ModelWeightSpec | None = None
    codec_plan: Any = None

    @property
    def bundle_digest(self) -> str:
        return self.to_bundle_dict()["bundle_digest"]

    def to_bundle_dict(self) -> dict[str, Any]:
        """Serialize into the canonical JSON ``ClusterPlanBundle`` for vLLM P6."""
        tenancy = self.cluster_plan.tenancy
        spec = (
            self.model_spec
            or self.cluster_plan.model_spec
            or ModelWeightSpec.gemma4_26b_a4b_nvfp4()
        )
        from .tile_monoid_ir import AS5_METAL4_TILE_ALGEBRA, SM120_TILE_ALGEBRA

        is_metal = tenancy.ep_backend == "metal_rdma_ep" or any(
            "tb5" in ax.domain.lower() or "metal" in ax.domain.lower()
            for ax in self.cluster_plan.mesh.axes
        )
        tile_alg = AS5_METAL4_TILE_ALGEBRA if is_metal else SM120_TILE_ALGEBRA
        has_softcap = spec.logit_softcap is not None and spec.logit_softcap > 0.0
        # Map canonical KV codec pair -> vLLM kv_cache_dtype string
        vllm_kv_dtype = resolve_vllm_kv_cache_dtype(
            tenancy.global_kv_codec, tenancy.sliding_kv_codec
        )
        lm_mode = (
            "block_split_lt8" if tenancy.lm_head_codec == "lm_head_bs_lt8_v1" else "off"
        )
        payload = {
            "bundle_version": "mesh_cluster_plan_bundle_v1",
            "plan_digest": self.cluster_plan.digest,
            "model_id": self.model_id,
            "label": self.cluster_plan.label,
            "tile_algebra": {
                "target": tile_alg.target,
                "quantum": tile_alg.fwht_quantum,
                "mma_m": tile_alg.mma_m,
                "mma_n": tile_alg.mma_n,
                "mma_k_bf16": tile_alg.mma_k_bf16,
                "mma_k_fp8": tile_alg.mma_k_fp8,
                "mma_k_nvfp4": tile_alg.mma_k_nvfp4,
            },
            "model_architecture": {
                "model_id": self.model_id,
                "hidden_size": spec.hidden_size,
                "vocab_size": spec.vocab_size,
                "num_heads": spec.num_heads,
                "moe_topk": spec.moe_topk,
                "moe_activation": spec.moe_activation,
                "logit_softcap": spec.logit_softcap if has_softcap else None,
                "global_k_eq_v": spec.global_k_eq_v,
                "num_sliding_layers": spec.num_sliding_layers,
                "num_global_layers": spec.num_global_layers,
            },
            "vocab_head": {
                "lm_head_codec": tenancy.lm_head_codec,
                "softcap_mode": "fp32_fused_mufu" if has_softcap else "none",
                "logit_softcap": spec.logit_softcap if has_softcap else None,
                "vocab_size": spec.vocab_size,
                "hidden_size": spec.hidden_size,
                "tp_sharded_vocab": tenancy.tp_dense > 1,
                "apply_to_draft": True,
            },
            "mesh": {
                "world_size": self.cluster_plan.mesh.world_size,
                "axes": [
                    {
                        "name": ax.name,
                        "size": ax.size,
                        "domain": ax.domain,
                        "bw_gBps": ax.bw_gBps,
                        "latency_us": ax.latency_us,
                    }
                    for ax in self.cluster_plan.mesh.axes
                ],
                "vram_bytes_per_rank": self.cluster_plan.mesh.vram_bytes_per_rank,
            },
            "parallelism": {
                "tp_dense": tenancy.tp_dense,
                "ep_size": tenancy.ep_size,
                "ep_backend": tenancy.ep_backend,
                "cp_size": tenancy.cp_size,
                "dp_size": tenancy.dp_size,
                "enable_expert_parallel": tenancy.ep_size > 1,
                "tp_axes": list(self.cluster_plan.assignment.tp_axes),
                "ep_axes": list(self.cluster_plan.assignment.ep_axes),
                "cp_axes": list(self.cluster_plan.assignment.cp_axes),
                "dp_axes": list(self.cluster_plan.assignment.dp_axes),
            },
            "codecs": {
                "sliding_kv_codec": tenancy.sliding_kv_codec,
                "global_kv_codec": tenancy.global_kv_codec,
                "lm_head_codec": tenancy.lm_head_codec,
                "lm_head_target_bpe": CODEC_DEFINITIONS[
                    tenancy.lm_head_codec
                ].avg_bpe_payload,
                "wire_codec": self.cluster_plan.wire_codec,
                "vllm_kv_cache_dtype": vllm_kv_dtype,
                "vllm_lm_head_block_split_mode": lm_mode,
            },
            "quality": {
                "total_weighted_kl": self.cluster_plan.quality_report.total_weighted_kl,
                "max_total_kl": self.cluster_plan.quality_report.max_total_kl,
                "min_snr_margin_db": self.cluster_plan.quality_report.min_snr_margin_db,
                "passes": self.cluster_plan.quality_report.passes,
            },
            "strata": [
                {
                    "name": s.name,
                    "layer_count": s.layer_count,
                    "applied_bisim_rules": list(s.rewrite.applied_rules),
                    "workspace_bytes": s.workspace_bytes,
                    "workspace_slots": list(s.workspace_slots),
                    "tile_algebra": s.tile_algebra_summary,
                    "entry_refs": [
                        {
                            "node": r.node_name,
                            "entrypoint": r.entrypoint.value,
                            "op_kind": r.op_kind,
                            "plan_digest": r.plan_digest,
                            "workspace_bytes": r.workspace_bytes,
                        }
                        for r in s.entry_refs
                    ],
                    "collectives": [
                        {
                            "src": u,
                            "dst": v,
                            "morphisms": [
                                {
                                    "kind": m.kind.value,
                                    "axes": list(m.axes),
                                    "wire_codec": m.wire_codec,
                                }
                                for m in ms
                            ],
                        }
                        for (u, v), ms in s.rewrite.edge_morphisms.items()
                        if ms
                    ],
                }
                for s in self.strata
            ],
            "regimes": [
                {
                    "name": rm.regime_name,
                    "step_ms": round(rm.step_ms, 3),
                    "tok_s_stream": round(rm.tok_s_stream, 1),
                    "tok_s_gpu": round(rm.tok_s_gpu, 1),
                    "collectives_per_step": rm.collectives_per_step,
                    "max_kv_tokens_per_replica": rm.vram.max_kv_tokens_per_replica,
                    "fits": rm.vram.fits,
                }
                for rm in self.cluster_plan.regime_metrics
            ],
            "total_workspace_bytes": self.total_workspace_bytes,
        }

        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        payload["bundle_digest"] = hashlib.sha256(raw).hexdigest()[:16]
        return payload

    def save_bundle(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_bundle_dict(), indent=2, sort_keys=True))
        return p


def resolve_vllm_kv_cache_dtype(global_kv_codec: str, sliding_kv_codec: str) -> str:
    """Map canonical (global, sliding) KV codec IDs to vLLM ``--kv-cache-dtype``."""
    if global_kv_codec == "keqv_kalomaze_v1":
        return "keqv_kalomaze"
    if global_kv_codec == "keqv_bs46_v1":
        if sliding_kv_codec == "sw_had6_v1":
            return "keqv_bs46_sw6"
        if sliding_kv_codec == "sw_had4_v1":
            return "keqv_bs46_sw4"
        return "keqv_bs46"
    if global_kv_codec == "keqv_had6_v1":
        return "keqv_had6"
    if global_kv_codec == "bf16" and sliding_kv_codec == "bf16":
        return "auto"
    return "fp8_e4m3"


def _build_lm_head_stratum_graph(
    plan: ClusterPlan,
    model: ModelWeightSpec | None = None,
) -> TypedLayerGraph:
    """Build the coarse typed graph for the LM head + optional SoftCap + sampling."""
    hidden_size = model.hidden_size if model is not None else 2816
    vocab_size = model.vocab_size if model is not None else 262144
    softcap = model.logit_softcap if model is not None else 30.0
    has_softcap = softcap is not None and softcap > 0.0

    assign = plan.assignment
    dp_place = (
        PlacementSpec.shard(0, *assign.dp_axes)
        if assign.dp_axes
        else PlacementSpec.replicated()
    )
    tp_axes = assign.tp_axes
    x_t = TensorType(shape=("B", hidden_size), placement=dp_place)
    vocab_shard_place = (
        PlacementSpec(
            tuple(
                x
                for x in (
                    (0, assign.dp_axes) if assign.dp_axes else None,
                    (1, tp_axes),
                )
                if x is not None
            )
        )
        if tp_axes
        else dp_place
    )
    logits_shard_t = TensorType(
        shape=("B", vocab_size),
        placement=vocab_shard_place,
        reduction=ReductionState.concrete(),
    )
    logits_rep_t = TensorType(
        shape=("B", vocab_size),
        placement=dp_place,
        reduction=ReductionState.concrete(),
    )
    nodes: list[TypedIRNode] = [
        TypedIRNode(
            name="lm_head_proj",
            op_kind=OpAlgebraicKind.CONTRACTION,
            inputs=("hidden",),
            output="logits_raw",
            in_types=(x_t,),
            out_type=logits_shard_t,
            attrs={"weight_codec": plan.tenancy.lm_head_codec},
        ),
    ]
    sample_in = "logits_raw"
    if softcap is not None and softcap > 0.0:
        nodes.append(
            TypedIRNode(
                name="lm_softcap",
                op_kind=OpAlgebraicKind.ROW_LOCAL_NONLINEAR,
                inputs=("logits_raw",),
                output="logits_cap",
                in_types=(logits_rep_t,),
                out_type=logits_rep_t,
                attrs={"elementwise_op": "softcap", "cap": float(softcap)},
            )
        )
        sample_in = "logits_cap"
    nodes.append(
        TypedIRNode(
            name="vocab_sample",
            op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
            inputs=(sample_in,),
            output="next_token",
            in_types=(logits_rep_t,),
            out_type=logits_rep_t,
        )
    )
    return TypedLayerGraph(
        name=f"{assign.label}_lm_head",
        input_types={"hidden": x_t},
        nodes=tuple(nodes),
    )


def _serialize_workspace_slots(
    node_name: str, ws_plan: ScopedWorkspacePlan
) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "node": node_name,
            "scope_id": ws_plan.scope_id,
            "stream_key": ws_plan.stream_key,
            "slot_id": slot.slot_id,
            "name": (
                slot.value_names[0] if slot.value_names else f"slot_{slot.slot_id}"
            ),
            "value_names": list(slot.value_names),
            "byte_offset": slot.byte_offset,
            "nbytes": slot.nbytes,
            "align": slot.align,
            "mem_scope": slot.mem_scope.value,
        }
        for slot in ws_plan.slots
    )


def _infer_ep_ipc_max_tokens(
    tenancy: Any,
    wire_codec: str,
    *,
    hidden_size: int = 2816,
) -> int:
    """Infer the bounded IPC staging tile window (``tile_rows``) from workspace bytes.

    This is strictly a physical staging tile window for single-shot IPC /
    CUDA-graph capture, NOT a logical ``max_model_len`` or prefill token
    ceiling; eager steps exceeding this window transparently strip-mine.
    """
    ws = tenancy.ipc_workspace
    if ws is None:
        return 8192
    combine_slot = next((s for s in ws.slots if "combine" in s.value_names), None)
    if combine_slot is None or wire_codec not in CODEC_DEFINITIONS:
        return 8192
    codec = CODEC_DEFINITIONS[wire_codec]
    row_bytes = (
        (hidden_size + codec.block_elems - 1) // codec.block_elems * codec.block_bytes
    )
    denom = max(1, tenancy.ep_size - 1) * max(1, row_bytes)
    return max(1, combine_slot.nbytes // denom)


def _annotate_typed_graph_tile_geometry(
    graph: TypedLayerGraph,
    algebra: Any,
) -> tuple[TypedLayerGraph, dict[str, Any]]:
    """Annotate matmul-flavored nodes in ``TypedLayerGraph`` via ``tile_monoid_ir``."""
    from .tile_monoid_ir import factorize_matmul_dims

    kind_to_family = {
        OpAlgebraicKind.CONTRACTION: "linear",
        OpAlgebraicKind.MOE_BLOCK: "moe_routed",
        OpAlgebraicKind.PAGED_ATTENTION: "attention",
        OpAlgebraicKind.KV_STORE_SEAL: "kv_store",
    }
    new_nodes: list[TypedIRNode] = []
    node_factors: dict[str, dict[str, Any]] = {}
    padded_count = 0

    for node in graph.nodes:
        fam = kind_to_family.get(node.op_kind)
        if fam is None:
            new_nodes.append(node)
            continue
        in_shape = node.in_types[0].shape if node.in_types else ("B", "H")
        out_shape = node.out_type.shape
        m_dim: int | str = in_shape[0] if in_shape else "B"
        k_dim: int | str = in_shape[-1] if in_shape else "H"
        n_dim: int | str = out_shape[-1] if out_shape else "H"
        codec_hint = (
            node.attrs.get("weight_codec")
            or node.attrs.get("kv_codec")
            or node.attrs.get("wire_codec")
            or node.attrs.get("codec")
        )
        factor = factorize_matmul_dims(
            algebra,
            m=m_dim,
            n=n_dim,
            k=k_dim,
            op_family=fam,
            dtype_or_codec=codec_hint,
        )
        fdict = factor.to_dict()
        node_factors[node.name] = fdict
        if not factor.is_exact_multiple:
            padded_count += 1
        updated_attrs = dict(node.attrs)
        updated_attrs["tile_factorization"] = fdict
        new_nodes.append(replace(node, attrs=updated_attrs))

    updated_graph = replace(graph, nodes=tuple(new_nodes))
    summary = {
        "target": algebra.target,
        "quantum": algebra.fwht_quantum,
        "factorized_nodes": len(node_factors),
        "padded_nodes": padded_count,
        "nodes": node_factors,
    }
    return updated_graph, summary


def lift_cluster_plan(
    model: ModelWeightSpec,
    plan: ClusterPlan,
) -> LiftedModelGraph:
    """Lift a certified ``ClusterPlan`` into an Entry-A + Entry-B model graph."""
    plan.verify(model=model)
    mesh = plan.mesh
    tenancy = plan.tenancy

    keqv_plan: CompiledOpPlan | None = None
    if model.num_global_layers > 0 and model.global_k_eq_v:
        gl_codec_for_plan = (
            "keqv_had6_v1"
            if tenancy.global_kv_codec == "keqv_had6_v1"
            else "keqv_bs46_v1"
        )
        keqv_plan = build_keqv_had6_compiled_plan(
            num_heads=max(1, model.num_heads // tenancy.tp_dense),
            num_kv_heads=max(1, model.global_kv_heads // tenancy.tp_dense),
            head_dim=model.global_head_dim,
            max_batch=128,
            max_splits=8,
            codec_id=gl_codec_for_plan,
            scope_id=f"lifted_{gl_codec_for_plan}",
        )
        keqv_plan.verify()

    has_moe = model.expert_moe_bytes > 0 and model.moe_topk > 0
    ep_plan: CompiledOpPlan | None = None
    if has_moe and plan.ep_backend == "mesh_ipc_p2p" and tenancy.ep_size == 2:
        from .sm120_ep_ipc import build_ep_ipc_compiled_plan

        ep_plan = build_ep_ipc_compiled_plan(
            max_tokens=_infer_ep_ipc_max_tokens(
                tenancy, plan.wire_codec, hidden_size=model.hidden_size
            ),
            hidden_dim=model.hidden_size,
            topk=model.moe_topk,
            ep_size=tenancy.ep_size,
            wire_codec=plan.wire_codec,
        )
        ep_plan.verify()
    elif has_moe and plan.ep_backend == "metal_rdma_ep" and tenancy.ep_size in (2, 4):
        from .metal_ep_rdma import build_metal_ep_rdma_compiled_plan

        metal_wire = {
            "had_int8_wire_v1": "had_int8",
            "had_int6_wire_v1": "had_int6_pk",
        }.get(plan.wire_codec, plan.wire_codec)
        ep_plan = build_metal_ep_rdma_compiled_plan(
            hidden_dim=model.hidden_size,
            topk=model.moe_topk,
            ep_size=tenancy.ep_size,
            wire_codec=metal_wire,
        )
        ep_plan.verify()

    strata: list[LiftedStratum] = []
    all_witnesses: list[EquivalenceWitness] = list(plan.witnesses)

    peer_bytes = (
        ep_plan.workspace_plan.total_bytes
        if ep_plan is not None
        else (tenancy.ipc_workspace.total_bytes if tenancy.ipc_workspace else 0)
    )
    layer_specs: list[tuple[str, int, bool]] = []
    if model.num_sliding_layers > 0:
        layer_specs.append(("sliding_layers", model.num_sliding_layers, False))
    if model.num_global_layers > 0:
        gl_name = "global_keqv_layers" if model.global_k_eq_v else "global_layers"
        layer_specs.append((gl_name, model.num_global_layers, True))

    from .tile_monoid_ir import AS5_METAL4_TILE_ALGEBRA, SM120_TILE_ALGEBRA

    is_metal_mesh = plan.ep_backend == "metal_rdma_ep" or any(
        "tb5" in ax.domain.lower() or "metal" in ax.domain.lower() for ax in mesh.axes
    )
    tile_alg = AS5_METAL4_TILE_ALGEBRA if is_metal_mesh else SM120_TILE_ALGEBRA

    for s_name, layer_cnt, is_gl in layer_specs:
        raw_g = build_typed_layer_graph(
            plan.assignment,
            tenancy,
            plan.wire_codec,
            is_global_layer=is_gl,
            model=model,
        )
        rw = run_weak_bisim_rewrites(raw_g, mesh)
        ta_graph, ta_summary = _annotate_typed_graph_tile_geometry(rw.graph, tile_alg)
        rw = replace(rw, graph=ta_graph)
        refs: list[EntrypointRef] = []
        stratum_slots: list[dict[str, Any]] = []
        ws_bytes = 0
        for node in rw.graph.nodes:
            if node.op_kind == OpAlgebraicKind.PAGED_ATTENTION:
                use_keqv = is_gl and keqv_plan is not None
                if use_keqv:
                    assert keqv_plan is not None
                    p_dig = keqv_plan.plan_digest()
                    w_b = keqv_plan.workspace_plan.total_bytes
                elif is_gl:
                    p_dig = f"global:{tenancy.global_kv_codec}"
                    w_b = 8 * 1024 * 1024
                else:
                    p_dig = f"sw:{tenancy.sliding_kv_codec}"
                    w_b = 8 * 1024 * 1024
                kv_cid = tenancy.global_kv_codec if is_gl else tenancy.sliding_kv_codec
                refs.append(
                    EntrypointRef(
                        node.name,
                        EntrypointKind.COMPILED_OP_PLAN,
                        f"attn_{kv_cid}",
                        p_dig,
                        w_b,
                    )
                )
                if use_keqv:
                    assert keqv_plan is not None
                    stratum_slots.extend(
                        _serialize_workspace_slots(node.name, keqv_plan.workspace_plan)
                    )
                ws_bytes = max(ws_bytes, w_b)
            elif node.op_kind == OpAlgebraicKind.MOE_BLOCK:
                if ep_plan is not None:
                    refs.append(
                        EntrypointRef(
                            node.name,
                            EntrypointKind.COMPILED_OP_PLAN,
                            ep_plan.op_kind,
                            ep_plan.plan_digest(),
                            ep_plan.workspace_plan.total_bytes,
                        )
                    )
                    stratum_slots.extend(
                        _serialize_workspace_slots(node.name, ep_plan.workspace_plan)
                    )
                else:
                    w_b = 16 * 1024 * 1024
                    refs.append(
                        EntrypointRef(
                            node.name,
                            EntrypointKind.COMPILED_OP_PLAN,
                            f"moe_ep{tenancy.ep_size}",
                            (
                                f"moe:ep{tenancy.ep_size}:{plan.ep_backend}:"
                                f"w={plan.wire_codec}"
                            ),
                            w_b + peer_bytes,
                        )
                    )
                    ws_bytes = max(ws_bytes, w_b)
            else:
                refs.append(
                    EntrypointRef(
                        node.name,
                        EntrypointKind.FX_SUBGRAPH,
                        node.op_kind.value,
                        f"fx:{node.name}",
                        0,
                    )
                )
        # Peer handles stay bound while attention reuses the transient arena.
        strata.append(
            LiftedStratum(
                s_name,
                layer_cnt,
                rw,
                tuple(refs),
                ws_bytes + peer_bytes,
                tuple(stratum_slots),
                ta_summary,
            )
        )

    # LM Head stratum (Entry B <8 bpe TC head + optional Tier-1 commuted SoftCap)
    lm_raw = _build_lm_head_stratum_graph(plan, model=model)
    lm_rw = run_weak_bisim_rewrites(lm_raw, mesh)
    lm_ta_graph, lm_ta_summary = _annotate_typed_graph_tile_geometry(lm_rw.graph, tile_alg)
    lm_rw = replace(lm_rw, graph=lm_ta_graph)
    all_witnesses.extend(lm_rw.witnesses)
    has_softcap = model.logit_softcap is not None and model.logit_softcap > 0.0
    lm_ref_list: list[EntrypointRef] = [
        EntrypointRef(
            "lm_head_proj",
            EntrypointKind.COMPILED_OP_PLAN,
            f"lm_head:{tenancy.lm_head_codec}",
            f"t8:{tenancy.lm_head_codec}:tp{tenancy.tp_dense}",
            0,
        ),
    ]
    if has_softcap:
        lm_ref_list.append(
            EntrypointRef(
                "lm_softcap", EntrypointKind.FX_SUBGRAPH, "softcap", "fx:softcap", 0
            )
        )
    lm_ref_list.append(
        EntrypointRef(
            "vocab_sample", EntrypointKind.FX_SUBGRAPH, "vocab_sample", "fx:sample", 0
        )
    )
    strata.append(
        LiftedStratum("lm_head", 1, lm_rw, tuple(lm_ref_list), 0, (), lm_ta_summary)
    )

    # Scoped workspaces are shared across sequential layers -> max over strata!
    total_ws = max((s.workspace_bytes for s in strata), default=0)
    return LiftedModelGraph(
        model_id=model.model_id,
        cluster_plan=plan,
        strata=tuple(strata),
        total_workspace_bytes=total_ws,
        total_witnesses=tuple(all_witnesses),
        model_spec=model,
    )


def _lift_fx_operands(fx_node: Any) -> tuple[tuple[str, ...], Any, Any]:
    from torch.fx.node import map_arg

    names: list[str] = []

    def ref(node: Any) -> str:
        name = str(node.name)
        names.append(name)
        return name

    args, kwargs = map_arg((fx_node.args, fx_node.kwargs), ref)
    return tuple(names), args, kwargs


def _resolve_fx_op_name(target: Any) -> tuple[str, str, str]:
    schema = getattr(target, "_schema", None)
    if schema is not None:
        full = str(schema.name)
        if "::" in full:
            ns, op = full.split("::", 1)
            return ns.lower(), op.lower(), full.lower()
        return "", full.lower(), full.lower()
    qname = getattr(target, "_qualified_op_name", None)
    if isinstance(qname, str) and "::" in qname:
        ns, op = qname.split("::", 1)
        return ns.lower(), op.lower(), qname.lower()
    raw = str(getattr(target, "__name__", str(target))).lower()
    if "::" in raw:
        ns, op = raw.split("::", 1)
        return ns, op, raw
    return "", raw, raw


def lift_fx_graph_module(
    gm: Any,
    mesh: DeviceMesh,
    *,
    name: str = "fx_lifted",
    dp_axes: tuple[str, ...] = (),
    tp_axes: tuple[str, ...] = (),
) -> TypedLayerGraph:
    """Lift a live PyTorch ``fx.GraphModule`` into a coarse ``TypedLayerGraph``.

    Recognizes FX nodes for linear/mm, rms_norm, add (residual), softcap,
    ``unified_attention_with_output`` (Entry B), ``fused_moe`` (Entry B), and
    canonical ``mesh::*`` custom ops (``wcodec_linear``, ``block_split_linear``,
    ``moe_routed_wcodec``, ``paged_mixed_attention``,
    ``router_subspace_allreduce``, ``parallel_fork``, ``parallel_join``).
    """
    dp_place = (
        PlacementSpec.shard(0, *dp_axes) if dp_axes else PlacementSpec.replicated()
    )
    input_types: dict[str, TensorType] = {}
    values: dict[str, TensorType] = {}
    nodes: list[TypedIRNode] = []
    outputs: tuple[str, ...] = ()

    for fx_node in gm.graph.nodes:
        meta = fx_node.meta
        val = meta.get("val")
        layout = meta.get("tensor_type")
        if layout is None:
            shape = getattr(
                val, "shape", getattr(meta.get("tensor_meta"), "shape", None)
            )
            dims = (
                tuple(d if isinstance(d, int) else str(d) for d in shape)
                if shape is not None
                else ("B", "H")
            )
            layout = (
                TensorType(dims)
                if fx_node.op == "get_attr"
                else TensorType(dims, placement=dp_place)
            )
        if fx_node.op in ("placeholder", "get_attr"):
            input_types[fx_node.name] = layout
            values[fx_node.name] = layout
        elif fx_node.op == "output":
            outputs = tuple(arg.name for arg in fx_node.all_input_nodes)
        elif fx_node.op in ("call_function", "call_module", "call_method"):
            target = fx_node.target
            if fx_node.op == "call_module":
                target = type(gm.get_submodule(target))
            op_ns, op, canonical_op = _resolve_fx_op_name(target)
            in_names, args, kwargs = _lift_fx_operands(fx_node)
            if op == "paged_mixed_attention" or "attention" in op or "sdpa" in op:
                op_k = OpAlgebraicKind.PAGED_ATTENTION
            elif op == "kv_compressed_store":
                op_k = OpAlgebraicKind.KV_STORE_SEAL
            elif op == "moe_routed_wcodec" or "moe" in op:
                op_k = OpAlgebraicKind.MOE_BLOCK
            elif (
                op in ("router_subspace_allreduce", "all_reduce_sum", "all_reduce")
                or "norm" in op
                or "softmax" in op
            ):
                op_k = OpAlgebraicKind.ROW_REDUCE_NONLINEAR
            elif (
                op in ("wcodec_linear", "block_split_linear")
                or op.endswith("linear")
                or op in {"mm", "bmm", "matmul", "addmm"}
            ):
                op_k = OpAlgebraicKind.CONTRACTION
            elif op in {"add", "__add__", "iadd", "parallel_join"}:
                op_k = OpAlgebraicKind.RESIDUAL_ADD
            elif op == "parallel_fork":
                op_k = OpAlgebraicKind.ROW_LOCAL_NONLINEAR
            else:
                op_k = OpAlgebraicKind.ROW_LOCAL_NONLINEAR

            # A row-parallel annotation describes the contracted K dimension.
            # Unannotated matrix multiplication alone implies no TP reduction.
            if op_k == OpAlgebraicKind.CONTRACTION and "tensor_type" not in meta:
                style = meta.get("parallel_style")
                is_row = (
                    style == "row"
                    if style is not None
                    else "rowparallellinear" in op
                    or "o_proj" in op
                    or "o_proj" in str(fx_node.target).split(".")
                )
                if is_row:
                    layout = replace(
                        layout, reduction=ReductionState.partial_sum(*tp_axes)
                    )
            node_attrs: dict[str, Any] = {
                "target": op,
                "args": args,
                "kwargs": kwargs,
            }
            if op_ns:
                node_attrs["namespace"] = op_ns
            if "::" in canonical_op:
                node_attrs["canonical_op"] = canonical_op
            if op == "parallel_fork":
                node_attrs["is_parallel_fork"] = True
            elif op == "parallel_join":
                node_attrs["is_parallel_join"] = True
            elif op in ("router_subspace_allreduce", "all_reduce_sum", "all_reduce"):
                node_attrs["is_collective"] = True

            top_k_val = 8
            if op == "moe_routed_wcodec":
                raw_k = (
                    fx_node.kwargs.get("top_k")
                    if "top_k" in fx_node.kwargs
                    else (fx_node.args[7] if len(fx_node.args) > 7 else 8)
                )
                if isinstance(raw_k, int) and not isinstance(raw_k, bool):
                    top_k_val = raw_k

            nodes.append(
                TypedIRNode(
                    name=fx_node.name,
                    op_kind=op_k,
                    inputs=tuple(in_names),
                    output=fx_node.name,
                    in_types=tuple(
                        replace(values[n], reduction=ReductionState.concrete())
                        for n in in_names
                    ),
                    out_type=layout,
                    top_k=top_k_val,
                    attrs=node_attrs,
                )
            )
            values[fx_node.name] = layout
    graph = TypedLayerGraph(name, input_types, tuple(nodes), outputs)
    type_check_graph(graph, mesh)
    return graph


def compile_and_lift_model(
    model: ModelWeightSpec,
    mesh: DeviceMesh,
    regimes: tuple[WorkloadRegime, ...],
    *,
    quality_contract: QualityBudgetContract | None = None,
    capabilities: RuntimeCapabilityMatrix | None = None,
    cluster: Any = None,
    max_avg_bpe: float | None = 5.5,
    solve_codec_plan: bool = True,
) -> LiftedModelGraph:
    """End-to-end AOT pipeline: P3 solve -> multi-domain CodecExpr plan -> P5 lift -> P4 weak_bisim."""
    plans = solve_cluster_plans(
        model,
        mesh,
        regimes,
        quality_contract=quality_contract,
        capabilities=capabilities,
    )
    lifted = lift_cluster_plan(model, plans[0])
    if not solve_codec_plan:
        return lifted

    from .codec_optimizer import LayerCodecSpec, optimize_network_codecs
    from .codec_registry import DataDomain

    eff_cluster = cluster if cluster is not None else mesh.to_cluster_graph()
    primary_node = eff_cluster.node_arch(eff_cluster.node_ids[0])
    reg = regimes[0] if regimes else WorkloadRegime(name="decode", ctx_len=4096, batch_seqs=1)
    m_bs = max(1, int(getattr(reg, "batch_seqs", 1)) * int(getattr(reg, "query_tokens_per_seq", 1)))
    seq_len = max(128, int(getattr(reg, "ctx_len", 4096)))
    specs: list[LayerCodecSpec] = [
        LayerCodecSpec(
            name="weights.bulk",
            layer_idx=0,
            m=m_bs,
            n=max(64, int(model.hidden_size)),
            k=max(64, int(model.hidden_size)),
            fisher_sensitivity=1.0,
            domain=DataDomain.WEIGHT,
        ),
        LayerCodecSpec(
            name="weights.lm_head",
            layer_idx=1,
            m=m_bs,
            n=max(64, int(model.vocab_size)),
            k=max(64, int(model.hidden_size)),
            fisher_sensitivity=1.8,
            domain=DataDomain.WEIGHT,
        ),
    ]
    if int(model.num_sliding_layers) > 0:
        specs.append(
            LayerCodecSpec(
                name="kv.sliding",
                layer_idx=0,
                m=m_bs,
                n=max(1, int(model.sliding_kv_heads)),
                k=max(64, int(model.sliding_head_dim)),
                fisher_sensitivity=1.0,
                domain=DataDomain.KV_COLD,
                seq_len=seq_len,
                window_len=max(1, int(model.sliding_window)),
                kv_mode="sliding",
                kv_storage_factor=1.0,
            )
        )
    if int(model.num_global_layers) > 0:
        is_keqv = bool(getattr(model, "global_k_eq_v", False))
        specs.append(
            LayerCodecSpec(
                name="kv.global",
                layer_idx=1,
                m=m_bs,
                n=max(1, int(model.global_kv_heads)),
                k=max(64, int(model.global_head_dim)),
                fisher_sensitivity=1.4,
                domain=DataDomain.KV_COLD,
                seq_len=seq_len,
                kv_mode="tied_kv" if is_keqv else "standard",
                key_value_tied=is_keqv,
                kv_storage_factor=0.5 if is_keqv else 1.0,
            )
        )
    if eff_cluster.world_size > 1 and eff_cluster.is_connected():
        ids = eff_cluster.node_ids
        mid = max(1, len(ids) // 2)
        specs.append(
            LayerCodecSpec(
                name="wire.collective",
                layer_idx=0,
                m=m_bs,
                n=max(64, int(model.hidden_size)),
                k=max(64, int(model.hidden_size)),
                fisher_sensitivity=0.8,
                domain=DataDomain.WIRE_COMM,
                comm_cut_left=ids[:mid],
                comm_cut_right=ids[mid:],
            )
        )
    c_plan = optimize_network_codecs(
        specs,
        target=primary_node,
        cluster=eff_cluster if eff_cluster.is_connected() else None,
        max_avg_bpe=max_avg_bpe,
        temperature=0.7,
    )
    return replace(lifted, codec_plan=c_plan)


# ============================================================================
# Unified Entry-A + Entry-B Whole-Model Lift -> SolvedTileGraph (#11)
# ============================================================================


@dataclass(frozen=True)
class WholeModelSolvedBundle:
    """Unified Entry-A / Entry-B compiled whole-model bundle."""

    entrypoint: EntrypointKind
    node_sku: str
    ir_graph: MeshIRGraph
    solved_graph: SolvedTileGraph
    packed_weights: PackedWeightBundle | None = None
    page_table_plan: NodePageTablePlan | None = None
    source_plan: CompiledOpPlan | None = None
    weight_key_map: tuple[tuple[str, str], ...] = ()

    @property
    def total_arena_bytes(self) -> int:
        return int(self.solved_graph.total_arena_bytes)

    @property
    def packed_weight_bytes(self) -> int:
        return (
            int(self.packed_weights.packed_bytes)
            if self.packed_weights is not None
            else 0
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the solved graph, weights, and page table."""
        return {
            "entrypoint": self.entrypoint.value,
            "node_sku": self.node_sku,
            "solved_graph": self.solved_graph.to_summary_dict(),
            "packed_weights": (
                self.packed_weights.to_summary_dict()
                if self.packed_weights is not None
                else None
            ),
            "page_table_plan": (
                self.page_table_plan.to_summary_dict()
                if self.page_table_plan is not None
                else None
            ),
            "source_plan_digest": (
                self.source_plan.plan_digest() if self.source_plan is not None else None
            ),
            "weight_key_map": dict(self.weight_key_map),
        }


def _normalize_example_inputs(example_inputs: Any) -> tuple[Any, ...]:
    import torch

    if isinstance(example_inputs, torch.Tensor):
        return (example_inputs,)
    if isinstance(example_inputs, tuple):
        return example_inputs
    if isinstance(example_inputs, Sequence) and not isinstance(
        example_inputs, (str, bytes)
    ):
        return tuple(example_inputs)
    return (example_inputs,)


def _filter_graph_output_markers(
    raw_ir: MeshIRGraph,
) -> tuple[MeshIRGraph, tuple[str, ...]]:
    """Strip synthetic ``is_graph_output`` marker nodes and return inferred output names."""
    from .numerics_ir import MeshIRGraph

    kept_nodes = []
    inferred_outputs: list[str] = []
    seen_out: set[str] = set()
    for nd in raw_ir.nodes:
        attrs = getattr(nd, "attrs", None)
        is_marker = isinstance(attrs, Mapping) and bool(attrs.get("is_graph_output"))
        if is_marker and not nd.outputs:
            for inp in nd.inputs:
                if inp is not None and inp not in seen_out:
                    inferred_outputs.append(inp)
                    seen_out.add(inp)
            continue
        kept_nodes.append(nd)
    filtered = MeshIRGraph(
        nodes=kept_nodes,
        values=dict(raw_ir.values),
        metadata=dict(raw_ir.metadata),
    )
    return filtered, tuple(inferred_outputs)


def _lift_entry_a_to_mesh_ir(
    model_or_fx: Any,
    *,
    example_inputs: Any = None,
    state_dict: Mapping[str, Any] | None = None,
    fuse_gated_ffn: bool = False,
) -> tuple[MeshIRGraph, tuple[str, ...], dict[str, str], Mapping[str, Any] | None]:
    """Lift Entry-A ``nn.Module`` / ``fx.GraphModule`` / ``ExportedProgram`` to ``MeshIRGraph``."""
    import torch
    import torch.fx as fx

    from .eager_guard import allow_compiler_frontend
    from .fx_lower import lift_fx_to_mesh_ir

    weight_key_map: dict[str, str] = {}
    eff_state_dict: Mapping[str, Any] | None = state_dict
    fx_source: Any = model_or_fx

    if hasattr(model_or_fx, "graph_module") and hasattr(model_or_fx, "graph_signature"):
        # Already a torch.export.ExportedProgram
        sig = model_or_fx.graph_signature
        for spec in getattr(sig, "input_specs", ()):
            if getattr(spec, "target", None) is not None:
                weight_key_map[str(spec.arg.name)] = str(spec.target)
        if eff_state_dict is None:
            merged: dict[str, Any] = dict(getattr(model_or_fx, "state_dict", {}))
            merged.update(getattr(model_or_fx, "constants", {}))
            eff_state_dict = merged
    elif isinstance(model_or_fx, fx.GraphModule):
        has_call_module = any(
            n.op == "call_module" for n in model_or_fx.graph.nodes
        )
        lacks_shape_meta = any(
            n.op == "placeholder" and "val" not in n.meta and "tensor_meta" not in n.meta
            for n in model_or_fx.graph.nodes
        )
        if has_call_module and example_inputs is not None:
            args_t = _normalize_example_inputs(example_inputs)
            with allow_compiler_frontend("compile_whole_model_to_solved_tile_graph"):
                ep = torch.export.export(model_or_fx, args_t)
            fx_source = ep
            for spec in ep.graph_signature.input_specs:
                if spec.target is not None:
                    weight_key_map[str(spec.arg.name)] = str(spec.target)
            if eff_state_dict is None:
                merged = dict(model_or_fx.state_dict())
                merged.update(getattr(ep, "constants", {}))
                eff_state_dict = merged
        else:
            if lacks_shape_meta and example_inputs is not None:
                from torch.fx.passes.shape_prop import ShapeProp

                args_t = _normalize_example_inputs(example_inputs)
                with allow_compiler_frontend("compile_whole_model_to_solved_tile_graph"):
                    ShapeProp(model_or_fx).propagate(*args_t)
            for n in model_or_fx.graph.nodes:
                if n.op == "get_attr":
                    weight_key_map[str(n.name)] = str(n.target)
            if eff_state_dict is None:
                eff_state_dict = dict(model_or_fx.state_dict())
    elif isinstance(model_or_fx, torch.nn.Module):
        if example_inputs is None:
            raise ValueError(
                "example_inputs is required to lift a torch.nn.Module via torch.export.export"
            )
        args_t = _normalize_example_inputs(example_inputs)
        with allow_compiler_frontend("compile_whole_model_to_solved_tile_graph"):
            ep = torch.export.export(model_or_fx, args_t)
        fx_source = ep
        for spec in ep.graph_signature.input_specs:
            if spec.target is not None:
                weight_key_map[str(spec.arg.name)] = str(spec.target)
        if eff_state_dict is None:
            merged = dict(model_or_fx.state_dict())
            merged.update(getattr(ep, "constants", {}))
            eff_state_dict = merged
    elif isinstance(model_or_fx, fx.Graph):
        for n in model_or_fx.nodes:
            if n.op == "get_attr":
                weight_key_map[str(n.name)] = str(n.target)
    else:
        raise TypeError(
            "compile_whole_model_to_solved_tile_graph expected nn.Module, "
            "fx.GraphModule, fx.Graph, ExportedProgram, MeshIRGraph, CodedIR, "
            f"or CompiledOpPlan; got {type(model_or_fx).__name__}"
        )

    raw_ir, _ = lift_fx_to_mesh_ir(fx_source, fuse_gated_ffn=fuse_gated_ffn)
    filtered_ir, inferred_outputs = _filter_graph_output_markers(raw_ir)
    return filtered_ir, inferred_outputs, weight_key_map, eff_state_dict


def compile_whole_model_to_solved_tile_graph(
    model_or_ir: Any,
    target: str | NodeArch | None = None,
    *,
    example_inputs: Any = None,
    state_dict: Mapping[str, Any] | None = None,
    pack_weights: bool = True,
    absorb_fwht64: bool = True,
    codec_exprs: Mapping[str, CodecExpr] | None = None,
    candidate_states: Sequence[EdgeReprState] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    memory_budget_bytes: int | None = None,
    enforce_weight_basis: bool = True,
    run_egraph: bool = True,
    state_pairs: Sequence[tuple[str, str]] = (),
    persistent_ports: Sequence[PersistentStatePort] = (),
    pinned_edge_states: Mapping[str, EdgeReprState] | None = None,
    fuse_gated_ffn: bool = False,
    program_id: str = "whole_model",
    kv_cache_bytes: int = 0,
    page_bytes: int = 4096,
) -> WholeModelSolvedBundle:
    """Unified Entry-A + Entry-B compiler frontend producing a ``WholeModelSolvedBundle``.

    Accepts EITHER:
      - Entry-A: PyTorch ``nn.Module`` / ``fx.GraphModule`` / ``fx.Graph`` /
        ``ExportedProgram`` (lifted via ``fx_lower.lift_fx_to_mesh_ir`` with
        ``is_graph_output`` marker nodes stripped), OR
      - Entry-B: ``MeshIRGraph`` / ``CompiledOpPlan`` / sealed ``CodedIR``.

    Compiles to a canonical ``SolvedTileGraph`` via
    ``graph_lowering_dp.compile_to_solved_tile_graph``, optionally packs weights
    deterministically via ``codec_optimizer.pack_weights_for_solved_graph``, and
    attaches a ``NodePageTablePlan`` from ``wave_arena_ir.pack_node_page_table``
    whenever lifetimes or persistent state ports are present.
    """
    from .codec_algebra import resolve_target_node
    from .codec_optimizer import PackedWeightBundle, pack_weights_for_solved_graph
    from .graph_lowering_dp import compile_to_solved_tile_graph
    from .magnitude_ir import CodedIR, coded_ir_to_mesh_ir_graph
    from .numerics_ir import MeshIRGraph
    from .wave_arena_ir import NodePageTablePlan, pack_node_page_table

    source_plan: CompiledOpPlan | None = None
    weight_key_map: dict[str, str] = {}
    eff_state_dict: Mapping[str, Any] | None = state_dict
    eff_output_names: Sequence[str] | None = output_names
    solve_input: MeshIRGraph | CodedIR

    if isinstance(model_or_ir, CompiledOpPlan):
        entrypoint = EntrypointKind.COMPILED_OP_PLAN
        source_plan = model_or_ir
        ir_graph, inferred_out = _filter_graph_output_markers(model_or_ir.ir_graph)
        if eff_output_names is None and inferred_out:
            eff_output_names = inferred_out
        solve_input = ir_graph
        eff_target: str | NodeArch = (
            model_or_ir.target if target is None else target
        )
    elif isinstance(model_or_ir, MeshIRGraph):
        entrypoint = EntrypointKind.COMPILED_OP_PLAN
        ir_graph, inferred_out = _filter_graph_output_markers(model_or_ir)
        if eff_output_names is None and inferred_out:
            eff_output_names = inferred_out
        solve_input = ir_graph
        eff_target = "m5_ultra" if target is None else target
    elif isinstance(model_or_ir, CodedIR):
        entrypoint = EntrypointKind.COMPILED_OP_PLAN
        ir_graph = coded_ir_to_mesh_ir_graph(model_or_ir)
        solve_input = model_or_ir
        eff_target = (
            model_or_ir.target_name if target is None else target
        )
    else:
        entrypoint = EntrypointKind.FX_SUBGRAPH
        ir_graph, inferred_out, weight_key_map, eff_state_dict = (
            _lift_entry_a_to_mesh_ir(
                model_or_ir,
                example_inputs=example_inputs,
                state_dict=state_dict,
                fuse_gated_ffn=fuse_gated_ffn,
            )
        )
        if eff_output_names is None and inferred_out:
            eff_output_names = inferred_out
        solve_input = ir_graph
        eff_target = "m5_ultra" if target is None else target

    node_arch = resolve_target_node(eff_target)
    solved = compile_to_solved_tile_graph(
        solve_input,
        node_arch,
        candidate_states=candidate_states,
        input_names=input_names,
        output_names=eff_output_names,
        memory_budget_bytes=memory_budget_bytes,
        enforce_weight_basis=enforce_weight_basis,
        run_egraph=run_egraph,
        state_pairs=state_pairs,
        persistent_ports=persistent_ports,
        pinned_edge_states=pinned_edge_states,
    )

    packed_weights: PackedWeightBundle | None = None
    if pack_weights and eff_state_dict is not None and solved.weight_edges:
        packed_weights = pack_weights_for_solved_graph(
            solved,
            eff_state_dict,
            absorb_fwht64=absorb_fwht64,
            weight_key_map=weight_key_map or None,
            codec_exprs=codec_exprs,
        )

    page_table_plan: NodePageTablePlan | None = None
    if solved.buffer_lifetimes or solved.persistent_state_ports:
        eff_weight_bytes = (
            packed_weights.aligned_packed_bytes
            if packed_weights is not None
            else sum(
                int(solved.edges[w].nbytes)
                for w in solved.weight_edges
                if w in solved.edges
            )
        )
        page_table_plan = pack_node_page_table(
            (solved.to_page_table_entry(program_id, phase_start=0),),
            memory_budget_bytes=memory_budget_bytes,
            weight_bytes=eff_weight_bytes,
            kv_cache_bytes=kv_cache_bytes,
            align=EDGE_BUFFER_ALIGN_BYTES,
            page_bytes=page_bytes,
        )

    return WholeModelSolvedBundle(
        entrypoint=entrypoint,
        node_sku=node_arch.sku_id,
        ir_graph=ir_graph,
        solved_graph=solved,
        packed_weights=packed_weights,
        page_table_plan=page_table_plan,
        source_plan=source_plan,
        weight_key_map=tuple(sorted(weight_key_map.items())),
    )


__all__ = [
    "EntrypointRef",
    "LiftedModelGraph",
    "LiftedStratum",
    "WholeModelSolvedBundle",
    "compile_and_lift_model",
    "compile_whole_model_to_solved_tile_graph",
    "lift_cluster_plan",
    "lift_fx_graph_module",
    "resolve_vllm_kv_cache_dtype",
]
