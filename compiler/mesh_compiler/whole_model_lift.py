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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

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
        from .tile_algebra import AS5_METAL4_TILE_ALGEBRA, SM120_TILE_ALGEBRA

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
    if has_softcap:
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

    from .tile_algebra import (
        AS5_METAL4_TILE_ALGEBRA,
        SM120_TILE_ALGEBRA,
        tile_algebraify_typed_graph,
    )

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
        ta_graph, ta_summary = tile_algebraify_typed_graph(rw.graph, tile_alg)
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
    lm_ta_graph, lm_ta_summary = tile_algebraify_typed_graph(lm_rw.graph, tile_alg)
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


def _lift_fx_operands(fx_node: Any) -> tuple[tuple[str, ...], tuple, dict]:
    from torch.fx.node import map_arg

    names: list[str] = []

    def ref(node):
        names.append(node.name)
        return node.name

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
