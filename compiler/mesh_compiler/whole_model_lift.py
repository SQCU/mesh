# SPDX-License-Identifier: Apache-2.0
"""Unified Entry-A (FXSubgraph) + Entry-B (CompiledOpPlan) Whole-Model Lifter & Driver."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .abi_schema import EDGE_BUFFER_ALIGN_BYTES
from .bisim_rewrites import RewriteResult, run_weak_bisim_rewrites
from .cluster_solver import ClusterPlan, QualityBudgetContract, RuntimeCapabilityMatrix, build_typed_layer_graph, solve_cluster_plans
from .codec_algebra import (
    ATOM_INT6,
    RAD_FWHT64_BASIS,
    BlockSplitSum,
    CodecExpr,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    KVViewMode,
    KVViewSpec,
    LoweringCertificate,
    MemScope,
    NumericsContract,
    OrthoWrap,
    WorkloadContract,
    codec_expr_to_wire_codec_name,
    effective_bpe,
    evaluate_operator_moments,
    infer_wire_codec_expr,
    lower_expr_to_descriptor,
    make_fractional_rope_kv_codec,
    make_lm_head_block_split_codec,
    resolve_target_node,
)
from .compiled_plan import CompiledOpPlan, EntrypointKind, ScopedWorkspacePlan, WorkspaceSlotSpec
from .placement_ir import DEFAULT_STORAGE_CODEC_ID, DeviceMesh, OpAlgebraicKind, PlacementSpec, ReductionState, TensorType, TypedIRNode, TypedLayerGraph, type_check_graph
from .wave_arena_ir import ModelWeightSpec, WorkloadRegime

if TYPE_CHECKING:
    from .codec_optimizer import PackedWeightBundle
    from .graph_lowering_dp import EdgeReprState, SolvedTileGraph
    from .hardware_model import NodeArch
    from .metal_ep_rdma import MetalEpRdmaPlan
    from .numerics_ir import MeshIRGraph
    from .wave_arena_ir import NodePageTablePlan, PersistentStatePort


def _resolve_lift_codec(codec: str | CodecExpr, *, head_dim: int = 512, hidden_size: int = 2816) -> CodecExpr:
    if isinstance(codec, CodecExpr):
        return codec
    low = str(codec).strip().lower()
    if "blocksplit" in low and "rope" in low:
        return make_fractional_rope_kv_codec(head_dim)
    if "blocksplit" in low or "lm_head" in low:
        return make_lm_head_block_split_codec(hidden_size)
    return infer_wire_codec_expr(codec, -1.0, "fwht64" if ("had" in low or "lut" in low) else "id")


@dataclass(frozen=True)
class EntrypointRef:
    node_name: str
    entrypoint: EntrypointKind
    op_kind: str
    plan_digest: str
    workspace_bytes: int


@dataclass(frozen=True)
class LiftedStratum:
    name: str
    layer_count: int
    rewrite: RewriteResult
    entry_refs: tuple[EntrypointRef, ...]
    workspace_bytes: int
    workspace_slots: tuple[dict[str, Any], ...] = ()
    tile_algebra_summary: dict[str, Any] | None = None


def resolve_vllm_kv_cache_dtype(global_kv_codec: str | CodecExpr, sliding_kv_codec: str | CodecExpr) -> str:
    gl = _resolve_lift_codec(global_kv_codec)
    sw = _resolve_lift_codec(sliding_kv_codec)
    if isinstance(gl, BlockSplitSum):
        return f"keqv_block_split_{codec_expr_to_wire_codec_name(sw)}"
    g_tag, s_tag = codec_expr_to_wire_codec_name(gl), codec_expr_to_wire_codec_name(sw)
    if g_tag == "bf16" and s_tag == "bf16":
        return "auto"
    return "fp8_e4m3" if g_tag == "fp8" else f"keqv_{g_tag}"


@dataclass(frozen=True)
class LiftedModelGraph:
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
        from .tile_monoid_ir import AS5_METAL4_TILE_ALGEBRA, SM120_TILE_ALGEBRA

        ten, spec = self.cluster_plan.tenancy, self.model_spec or self.cluster_plan.model_spec or ModelWeightSpec.gemma4_26b_a4b_nvfp4()
        ta = AS5_METAL4_TILE_ALGEBRA if (ten.ep_backend == "metal_rdma_ep" or any("tb5" in a.domain.lower() or "metal" in a.domain.lower() for a in self.cluster_plan.mesh.axes)) else SM120_TILE_ALGEBRA
        cap = spec.logit_softcap if (spec.logit_softcap is not None and spec.logit_softcap > 0.0) else None
        payload: dict[str, Any] = {
            "bundle_version": "mesh_cluster_plan_bundle_v1", "plan_digest": self.cluster_plan.digest, "model_id": self.model_id, "label": self.cluster_plan.label,
            "tile_algebra": {"target": ta.target, "quantum": ta.fwht_quantum, "mma_m": ta.mma_m, "mma_n": ta.mma_n, "mma_k_bf16": ta.mma_k_bf16, "mma_k_fp8": ta.mma_k_fp8, "mma_k_nvfp4": ta.mma_k_nvfp4},
            "model_architecture": {"model_id": self.model_id, "hidden_size": spec.hidden_size, "vocab_size": spec.vocab_size, "num_heads": spec.num_heads, "moe_topk": spec.moe_topk, "moe_activation": spec.moe_activation, "logit_softcap": cap, "global_k_eq_v": spec.global_k_eq_v, "num_sliding_layers": spec.num_sliding_layers, "num_global_layers": spec.num_global_layers},
            "vocab_head": {"lm_head_codec": ten.lm_head_codec, "softcap_mode": "fp32_fused_mufu" if cap else "none", "logit_softcap": cap, "vocab_size": spec.vocab_size, "hidden_size": spec.hidden_size, "tp_sharded_vocab": ten.tp_dense > 1, "apply_to_draft": True},
            "mesh": {"world_size": self.cluster_plan.mesh.world_size, "axes": [{"name": a.name, "size": a.size, "domain": a.domain, "bw_gBps": a.bw_gBps, "latency_us": a.latency_us} for a in self.cluster_plan.mesh.axes], "vram_bytes_per_rank": self.cluster_plan.mesh.vram_bytes_per_rank},
            "parallelism": {"tp_dense": ten.tp_dense, "ep_size": ten.ep_size, "ep_backend": ten.ep_backend, "cp_size": ten.cp_size, "dp_size": ten.dp_size, "enable_expert_parallel": ten.ep_size > 1, "tp_axes": list(self.cluster_plan.assignment.tp_axes), "ep_axes": list(self.cluster_plan.assignment.ep_axes), "cp_axes": list(self.cluster_plan.assignment.cp_axes), "dp_axes": list(self.cluster_plan.assignment.dp_axes)},
            "codecs": {"sliding_kv_codec": ten.sliding_kv_codec, "global_kv_codec": ten.global_kv_codec, "lm_head_codec": ten.lm_head_codec, "lm_head_target_bpe": round(effective_bpe(_resolve_lift_codec(ten.lm_head_codec, hidden_size=spec.hidden_size)), 3), "wire_codec": self.cluster_plan.wire_codec, "vllm_kv_cache_dtype": resolve_vllm_kv_cache_dtype(ten.global_kv_codec, ten.sliding_kv_codec), "vllm_lm_head_block_split_mode": "block_split" if isinstance(_resolve_lift_codec(ten.lm_head_codec, hidden_size=spec.hidden_size), BlockSplitSum) else "off"},
            "quality": {"total_weighted_kl": self.cluster_plan.quality_report.total_weighted_kl, "max_total_kl": self.cluster_plan.quality_report.max_total_kl, "min_snr_margin_db": self.cluster_plan.quality_report.min_snr_margin_db, "passes": self.cluster_plan.quality_report.passes},
            "strata": [{"name": s.name, "layer_count": s.layer_count, "applied_bisim_rules": list(s.rewrite.applied_rules), "workspace_bytes": s.workspace_bytes, "workspace_slots": list(s.workspace_slots), "tile_algebra": s.tile_algebra_summary, "entry_refs": [{"node": r.node_name, "entrypoint": r.entrypoint.value, "op_kind": r.op_kind, "plan_digest": r.plan_digest, "workspace_bytes": r.workspace_bytes} for r in s.entry_refs], "collectives": [{"src": u, "dst": v, "morphisms": [{"kind": m.kind.value, "axes": list(m.axes), "wire_codec": m.wire_codec} for m in ms]} for (u, v), ms in s.rewrite.edge_morphisms.items() if ms]} for s in self.strata],
            "regimes": [{"name": rm.regime_name, "step_ms": round(rm.step_ms, 3), "tok_s_stream": round(rm.tok_s_stream, 1), "tok_s_gpu": round(rm.tok_s_gpu, 1), "collectives_per_step": rm.collectives_per_step, "max_kv_tokens_per_replica": rm.vram.max_kv_tokens_per_replica, "fits": rm.vram.fits} for rm in self.cluster_plan.regime_metrics],
            "total_workspace_bytes": self.total_workspace_bytes,
        }
        if self.codec_plan is not None:
            cp = self.codec_plan
            payload["network_codec_plan"] = {
                "node_sku": str(cp.node_sku),
                "avg_bpe": round(float(cp.avg_bpe), 4),
                "total_weight_bytes": float(cp.total_weight_bytes),
                "total_weighted_kl": round(float(cp.total_weighted_kl), 6),
                "total_time_us": round(float(cp.total_time_us), 4),
                "all_lyapunov_stable": bool(cp.all_lyapunov_stable),
                "feasible": bool(cp.feasible),
                "violations": list(cp.violations),
                "domain_bytes": {str(k): float(v) for k, v in cp.domain_bytes},
                "domain_time_us": {str(k): round(float(v), 4) for k, v in cp.domain_time_us},
                "assignments": [
                    {
                        "name": str(a.name),
                        "layer_idx": int(a.layer_idx),
                        "depth_idx": int(a.depth_idx),
                        "codec": a.expr.label(),
                        "carry_codec": a.carry_codec.label() if a.carry_codec is not None else None,
                        "bpe": round(float(a.bpe), 4),
                        "total_bytes": float(a.total_bytes),
                        "snr_db": round(float(a.snr_db), 3),
                        "weighted_kl": round(float(a.weighted_kl), 6),
                        "time_us": round(float(a.time_us), 4),
                        "domain": a.domain.value if hasattr(a.domain, "value") else str(a.domain),
                        "realized_rounding": str(a.realized_rounding),
                    }
                    for a in cp.assignments
                ],
            }
        payload["bundle_digest"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
        return payload

    def save_bundle(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_bundle_dict(), indent=2, sort_keys=True))
        return p


def _serialize_ws_slots(node_name: str, ws: ScopedWorkspacePlan) -> tuple[dict[str, Any], ...]:
    return tuple({"node": node_name, "scope_id": ws.scope_id, "stream_key": ws.stream_key, "slot_id": s.slot_id, "name": s.value_names[0] if s.value_names else f"slot_{s.slot_id}", "value_names": list(s.value_names), "byte_offset": s.byte_offset, "nbytes": s.nbytes, "align": s.align, "mem_scope": s.mem_scope.value} for s in ws.slots)


def _annotate_tile_geom(graph: TypedLayerGraph, alg: Any) -> tuple[TypedLayerGraph, dict[str, Any]]:
    from .tile_monoid_ir import factorize_matmul_dims

    fmap = {OpAlgebraicKind.CONTRACTION: "linear", OpAlgebraicKind.MOE_BLOCK: "moe_routed", OpAlgebraicKind.PAGED_ATTENTION: "attention", OpAlgebraicKind.KV_STORE_SEAL: "kv_store"}
    new_nodes, nfacs, padded = [], {}, 0
    for nd in graph.nodes:
        if (fam := fmap.get(nd.op_kind)) is None:
            new_nodes.append(nd)
            continue
        ish, osh = (nd.in_types[0].shape if nd.in_types else ("B", "H")), nd.out_type.shape
        fac = factorize_matmul_dims(alg, m=ish[0] if ish else "B", n=osh[-1] if osh else "H", k=ish[-1] if ish else "H", op_family=fam, dtype_or_codec=nd.attrs.get("weight_codec") or nd.attrs.get("kv_codec") or nd.attrs.get("wire_codec") or nd.attrs.get("codec"))
        nfacs[nd.name], padded = fac.to_dict(), padded + int(not fac.is_exact_multiple)
        new_nodes.append(replace(nd, attrs={**nd.attrs, "tile_factorization": nfacs[nd.name]}))
    return replace(graph, nodes=tuple(new_nodes)), {"target": alg.target, "quantum": alg.fwht_quantum, "factorized_nodes": len(nfacs), "padded_nodes": padded, "nodes": nfacs}


def _build_keqv_compiled_plan(
    *, num_heads: int, num_kv_heads: int, head_dim: int, max_batch: int, max_splits: int, kv_codec: str | CodecExpr, scope_id: str,
) -> CompiledOpPlan:
    from .numerics_ir import IRNode, IRValue, MG_BUF_TRANSIENT, MG_DTYPE_BF16, MG_DTYPE_F32, MG_OP_ATTN_SPLIT_MERGE, MG_OP_PAGED_MIXED_ATTENTION, MeshIRGraph

    kv_expr: CodecExpr = (
        kv_codec
        if isinstance(kv_codec, CodecExpr)
        else (OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6) if "had6" in str(kv_codec).lower() else make_fractional_rope_kv_codec(head_dim))
    )
    kv_desc = lower_expr_to_descriptor(kv_expr)
    kv_u32 = kv_desc.pack_u32() if kv_desc is not None else 0
    kv_mom = evaluate_operator_moments(kv_expr)
    al = lambda n: ((int(n) + EDGE_BUFFER_ALIGN_BYTES - 1) // EDGE_BUFFER_ALIGN_BYTES) * EDGE_BUFFER_ALIGN_BYTES
    seg_m_b = max_batch * num_heads * max_splits * 4
    seg_o_b = seg_m_b * head_dim
    off_m, off_l = al(seg_o_b), al(al(seg_o_b) + seg_m_b)
    ws = ScopedWorkspacePlan(
        scope_id=scope_id, stream_key="default", capture_safe=True, total_bytes=al(off_l + seg_m_b),
        slots=(
            WorkspaceSlotSpec(0, 0, seg_o_b, EDGE_BUFFER_ALIGN_BYTES, ("seg_o",), MemScope.TRANSIENT_ARENA),
            WorkspaceSlotSpec(1, off_m, seg_m_b, EDGE_BUFFER_ALIGN_BYTES, ("seg_m",), MemScope.TRANSIENT_ARENA),
            WorkspaceSlotSpec(2, off_l, seg_m_b, EDGE_BUFFER_ALIGN_BYTES, ("seg_l",), MemScope.TRANSIENT_ARENA),
        ),
        escaped_values=("q", "kv_cache", "k_norm_w", "rope_cos_sin", "out"),
    )
    q_b, slot_b = max_batch * num_heads * head_dim * 2, max(64, int(round(head_dim * effective_bpe(kv_expr) / 8.0)))
    vals = {
        "q": IRValue("q", (max_batch, num_heads, head_dim), MG_DTYPE_BF16, q_b, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
        "kv_cache": IRValue("kv_cache", (1, num_kv_heads, 1, slot_b), MG_DTYPE_BF16, num_kv_heads * slot_b, is_persistent=True, domain=DataDomain.KV_HOT, basis=RAD_FWHT64_BASIS, mem_scope=MemScope.KV_POOL, codec_expr=kv_expr),
        "k_norm_w": IRValue("k_norm_w", (head_dim,), MG_DTYPE_BF16, head_dim * 2, is_persistent=True, domain=DataDomain.WEIGHT, mem_scope=MemScope.LOCAL_HBM),
        "rope_cos_sin": IRValue("rope_cos_sin", (1, max(head_dim // 4, 1)), MG_DTYPE_BF16, max(head_dim // 4, 1) * 2, is_persistent=True, domain=DataDomain.WEIGHT, mem_scope=MemScope.LOCAL_HBM),
        "seg_o": IRValue("seg_o", (max_batch, num_heads, max_splits, head_dim), MG_DTYPE_F32, seg_o_b, buf_kind=MG_BUF_TRANSIENT, mem_scope=MemScope.TRANSIENT_ARENA),
        "seg_m": IRValue("seg_m", (max_batch, num_heads, max_splits), MG_DTYPE_F32, seg_m_b, buf_kind=MG_BUF_TRANSIENT, mem_scope=MemScope.TRANSIENT_ARENA),
        "seg_l": IRValue("seg_l", (max_batch, num_heads, max_splits), MG_DTYPE_F32, seg_m_b, buf_kind=MG_BUF_TRANSIENT, mem_scope=MemScope.TRANSIENT_ARENA),
        "out": IRValue("out", (max_batch, num_heads, head_dim), MG_DTYPE_BF16, q_b, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
    }
    w_a = EquivalenceWitness("approx_variant", f"keqv:{kv_expr.label()}", kv_mom.snr_db, kv_mom.analytical_kl(depth_L=1))
    w_m = EquivalenceWitness("bounded_rounding", "alg_c1_lifted_online_softmax_merge", 52.0, 0.0)
    n0 = IRNode(
        kind=MG_OP_PAGED_MIXED_ATTENTION, mg_dtype=MG_DTYPE_BF16, inputs=["q", "kv_cache", "k_norm_w", "rope_cos_sin"], outputs=["seg_o", "seg_m", "seg_l"],
        u=[max_batch, num_heads, num_kv_heads, head_dim, max_splits, kv_u32, 0, 0],
        effects=EffectSpec(reads=("q", "kv_cache", "k_norm_w", "rope_cos_sin"), writes=("seg_o", "seg_m", "seg_l")),
        numerics=NumericsContract.APPROX_VARIANT,
        attrs={"codec_expr": kv_expr, "kv_view_mode": KVViewMode.SHARED_PAYLOAD_DUAL_VIEW.value},
        cert=LoweringCertificate(node_idx=0, witnesses=(w_a,), uniform_barrier_ok=True, alignment_ok=True, workspace_scope_id=scope_id),
    )
    n1 = IRNode(
        kind=MG_OP_ATTN_SPLIT_MERGE, mg_dtype=MG_DTYPE_BF16, inputs=["seg_o", "seg_m", "seg_l"], outputs=["out"],
        u=[max_batch, num_heads, max_splits, head_dim],
        effects=EffectSpec(reads=("seg_o", "seg_m", "seg_l"), writes=("out",)),
        numerics=NumericsContract.BOUNDED_ROUNDING,
        cert=LoweringCertificate(node_idx=1, witnesses=(w_m,), uniform_barrier_ok=True, alignment_ok=True, workspace_scope_id=scope_id),
    )
    g = MeshIRGraph([n0, n1], vals)
    g.build_partial_order()
    return CompiledOpPlan(
        op_kind="keqv_paged_attention", target="sm120_rtx5090",
        contract=WorkloadContract(numerics=NumericsContract.APPROX_VARIANT, mandatory_features=("softcap", "cudagraph")),
        profile_id="sm120_keqv_dual_view", ir_graph=g, workspace_plan=ws, witnesses=(w_a, w_m), digest=f"keqv:{kv_expr.label()}:{head_dim}",
    )


def lift_cluster_plan(model: ModelWeightSpec, plan: ClusterPlan) -> LiftedModelGraph:
    from .tile_monoid_ir import AS5_METAL4_TILE_ALGEBRA, SM120_TILE_ALGEBRA

    plan.verify(model=model)
    mesh, ten = plan.mesh, plan.tenancy
    gl_kv_expr = _resolve_lift_codec(ten.global_kv_codec, head_dim=model.global_head_dim)
    keqv_plan = _build_keqv_compiled_plan(num_heads=max(1, model.num_heads // ten.tp_dense), num_kv_heads=max(1, model.global_kv_heads // ten.tp_dense), head_dim=model.global_head_dim, max_batch=128, max_splits=8, kv_codec=gl_kv_expr, scope_id=f"lifted_keqv_{codec_expr_to_wire_codec_name(gl_kv_expr)}") if (model.num_global_layers > 0 and model.global_k_eq_v) else None
    if keqv_plan:
        keqv_plan.verify()
    has_moe = model.expert_moe_bytes > 0 and model.moe_topk > 0
    ep_plan: CompiledOpPlan | MetalEpRdmaPlan | None = None
    w_expr = _resolve_lift_codec(plan.wire_codec, hidden_size=model.hidden_size)
    w_tag = codec_expr_to_wire_codec_name(w_expr)
    if has_moe and plan.ep_backend == "mesh_ipc_p2p" and ten.ep_size == 2:
        from .sm120_ep_ipc import build_ep_ipc_compiled_plan

        cs = next((s for s in ten.ipc_workspace.slots if "combine" in s.value_names), None) if ten.ipc_workspace else None
        row_b = max(1, int(round(model.hidden_size * effective_bpe(w_expr) / 8.0)))
        max_tok = max(1, cs.nbytes // (max(1, ten.ep_size - 1) * row_b)) if cs else 8192
        ep_plan = build_ep_ipc_compiled_plan(max_tokens=max_tok, hidden_dim=model.hidden_size, topk=model.moe_topk, ep_size=ten.ep_size, wire_codec=plan.wire_codec)
        ep_plan.verify()
    elif has_moe and plan.ep_backend == "metal_rdma_ep" and ten.ep_size in (2, 4):
        from .metal_ep_rdma import build_metal_ep_rdma_compiled_plan

        ep_plan = build_metal_ep_rdma_compiled_plan(hidden_dim=model.hidden_size, topk=model.moe_topk, ep_size=ten.ep_size, wire_codec=w_tag)
        ep_plan.verify()

    peer_b = ep_plan.workspace_plan.total_bytes if ep_plan else (ten.ipc_workspace.total_bytes if ten.ipc_workspace else 0)
    ta = AS5_METAL4_TILE_ALGEBRA if (plan.ep_backend == "metal_rdma_ep" or any("tb5" in a.domain.lower() or "metal" in a.domain.lower() for a in mesh.axes)) else SM120_TILE_ALGEBRA
    strata, wits = [], list(plan.witnesses)
    for sn, lcnt, is_gl in ([("sliding_layers", model.num_sliding_layers, False)] if model.num_sliding_layers > 0 else []) + ([("global_keqv_layers" if model.global_k_eq_v else "global_layers", model.num_global_layers, True)] if model.num_global_layers > 0 else []):
        rw = run_weak_bisim_rewrites(build_typed_layer_graph(plan.assignment, ten, plan.wire_codec, is_global_layer=is_gl, model=model), mesh)
        tg, ts = _annotate_tile_geom(rw.graph, ta)
        rw = replace(rw, graph=tg)
        wits.extend(rw.witnesses)
        refs: list[EntrypointRef] = []
        slots: list[dict[str, Any]] = []
        wsb = 0
        for nd in rw.graph.nodes:
            if nd.op_kind == OpAlgebraicKind.PAGED_ATTENTION:
                kvc = ten.global_kv_codec if is_gl else ten.sliding_kv_codec
                pd, wb = (keqv_plan.plan_digest(), keqv_plan.workspace_plan.total_bytes) if (is_gl and keqv_plan) else (f"{'global' if is_gl else 'sw'}:{kvc}", 8 * 1024 * 1024)
                if is_gl and keqv_plan:
                    slots.extend(_serialize_ws_slots(nd.name, keqv_plan.workspace_plan))
                refs.append(EntrypointRef(nd.name, EntrypointKind.COMPILED_OP_PLAN, f"attn_{kvc}", pd, wb))
                wsb = max(wsb, wb)
            elif nd.op_kind == OpAlgebraicKind.MOE_BLOCK:
                if ep_plan is not None:
                    if isinstance(ep_plan, CompiledOpPlan):
                        refs.append(EntrypointRef(nd.name, EntrypointKind.COMPILED_OP_PLAN, ep_plan.op_kind, ep_plan.plan_digest(), ep_plan.workspace_plan.total_bytes))
                        slots.extend(_serialize_ws_slots(nd.name, ep_plan.workspace_plan))
                    else:
                        ep_ws = ep_plan.workspace_plan
                        ep_lay = ep_ws.layout
                        ep_digest = f"{ep_plan.op_kind}:ep{ep_plan.ep_size}:{ep_plan.wire_codec.name}:{ep_ws.total_bytes}"
                        refs.append(EntrypointRef(nd.name, EntrypointKind.COMPILED_OP_PLAN, ep_plan.op_kind, ep_digest, ep_ws.total_bytes))
                        slots.extend(
                            {"node": nd.name, "scope_id": ep_ws.scope_id, "stream_key": ep_ws.stream_key, "slot_id": sid, "name": sname, "value_names": [sname], "byte_offset": soff, "nbytes": ssz, "align": EDGE_BUFFER_ALIGN_BYTES, "mem_scope": MemScope.P2P_VISIBLE.value}
                            for sid, (sname, soff, ssz) in enumerate((("dispatch", ep_lay.dispatch_offset, ep_lay.dispatch_bytes), ("combine", ep_lay.combine_offset, ep_lay.combine_bytes), ("doorbell", ep_lay.doorbell_offset, ep_lay.doorbell_bytes)))
                        )
                else:
                    refs.append(EntrypointRef(nd.name, EntrypointKind.COMPILED_OP_PLAN, f"moe_ep{ten.ep_size}", f"moe:ep{ten.ep_size}:{plan.ep_backend}:w={plan.wire_codec}", 16 * 1024 * 1024 + peer_b))
                    wsb = max(wsb, 16 * 1024 * 1024)
            else:
                refs.append(EntrypointRef(nd.name, EntrypointKind.FX_SUBGRAPH, nd.op_kind.value, f"fx:{nd.name}", 0))
        strata.append(LiftedStratum(sn, lcnt, rw, tuple(refs), wsb + peer_b, tuple(slots), ts))

    dp, tp = (PlacementSpec.shard(0, *plan.assignment.dp_axes) if plan.assignment.dp_axes else PlacementSpec.replicated()), plan.assignment.tp_axes
    x_t, lrep = TensorType(("B", model.hidden_size), dp), TensorType(("B", model.vocab_size), dp, ReductionState.concrete())
    lsh = TensorType(("B", model.vocab_size), PlacementSpec(tuple(x for x in ((0, plan.assignment.dp_axes) if plan.assignment.dp_axes else None, (1, tp)) if x)) if tp else dp, ReductionState.concrete())
    has_cap = model.logit_softcap is not None and model.logit_softcap > 0.0
    lm_nodes = [TypedIRNode("lm_head_proj", OpAlgebraicKind.CONTRACTION, ("hidden",), "logits_raw", (x_t,), lsh, attrs={"weight_codec": ten.lm_head_codec})] + ([TypedIRNode("lm_softcap", OpAlgebraicKind.ROW_LOCAL_NONLINEAR, ("logits_raw",), "logits_cap", (lrep,), lrep, attrs={"elementwise_op": "softcap", "cap": float(model.logit_softcap or 0.0)})] if has_cap else []) + [TypedIRNode("vocab_sample", OpAlgebraicKind.ROW_REDUCE_NONLINEAR, ("logits_cap" if has_cap else "logits_raw",), "next_token", (lrep,), lrep)]
    lm_rw = run_weak_bisim_rewrites(TypedLayerGraph(f"{plan.assignment.label}_lm_head", {"hidden": x_t}, tuple(lm_nodes)), mesh)
    ltg, lts = _annotate_tile_geom(lm_rw.graph, ta)
    wits.extend(lm_rw.witnesses)
    lrefs = (EntrypointRef("lm_head_proj", EntrypointKind.COMPILED_OP_PLAN, f"lm_head:{ten.lm_head_codec}", f"t8:{ten.lm_head_codec}:tp{ten.tp_dense}", 0), *((EntrypointRef("lm_softcap", EntrypointKind.FX_SUBGRAPH, "softcap", "fx:softcap", 0),) if has_cap else ()), EntrypointRef("vocab_sample", EntrypointKind.FX_SUBGRAPH, "vocab_sample", "fx:sample", 0))
    strata.append(LiftedStratum("lm_head", 1, replace(lm_rw, graph=ltg), lrefs, 0, (), lts))
    return LiftedModelGraph(model.model_id, plan, tuple(strata), max((s.workspace_bytes for s in strata), default=0), tuple(wits), model)


def lift_fx_graph_module(gm: Any, mesh: DeviceMesh, *, name: str = "fx_lifted", dp_axes: tuple[str, ...] = (), tp_axes: tuple[str, ...] = ()) -> TypedLayerGraph:
    from torch.fx.node import map_arg

    dp, in_types, vals, nodes, outs = (PlacementSpec.shard(0, *dp_axes) if dp_axes else PlacementSpec.replicated()), {}, {}, [], ()
    for fn in gm.graph.nodes:
        meta = fn.meta
        if (lay := meta.get("tensor_type")) is None:
            sh = getattr(meta.get("val"), "shape", getattr(meta.get("tensor_meta"), "shape", None))
            dims = tuple(d if isinstance(d, int) else str(d) for d in sh) if sh is not None else ("B", "H")
            lay = TensorType(dims) if fn.op == "get_attr" else TensorType(dims, dp)
        if fn.op in ("placeholder", "get_attr"):
            in_types[fn.name] = vals[fn.name] = lay
        elif fn.op == "output":
            outs = tuple(a.name for a in fn.all_input_nodes)
        elif fn.op in ("call_function", "call_module", "call_method"):
            tgt = type(gm.get_submodule(fn.target)) if fn.op == "call_module" else fn.target
            raw = str(getattr(getattr(tgt, "_schema", None), "name", getattr(tgt, "_qualified_op_name", getattr(tgt, "__name__", tgt)))).lower()
            ns, op = raw.split("::", 1) if "::" in raw else ("", raw)
            in_nms: list[str] = []

            def _rec_in(n: Any) -> str:
                nm = str(n.name)
                in_nms.append(nm)
                return nm

            args, kwargs = map_arg((fn.args, fn.kwargs), _rec_in)
            op_k = OpAlgebraicKind.PAGED_ATTENTION if (op == "paged_mixed_attention" or "attention" in op or "sdpa" in op) else (OpAlgebraicKind.KV_STORE_SEAL if op == "kv_compressed_store" else (OpAlgebraicKind.MOE_BLOCK if (op == "moe_routed_wcodec" or "moe" in op) else (OpAlgebraicKind.ROW_REDUCE_NONLINEAR if (op in ("router_subspace_allreduce", "all_reduce_sum", "all_reduce") or "norm" in op or "softmax" in op) else (OpAlgebraicKind.CONTRACTION if (op in ("wcodec_linear", "block_split_linear", "mm", "bmm", "matmul", "addmm") or op.endswith("linear")) else (OpAlgebraicKind.RESIDUAL_ADD if op in ("add", "__add__", "iadd", "parallel_join") else OpAlgebraicKind.ROW_LOCAL_NONLINEAR)))))
            if op_k == OpAlgebraicKind.CONTRACTION and "tensor_type" not in meta and ((meta["parallel_style"] == "row") if "parallel_style" in meta else ("rowparallellinear" in op or "o_proj" in op or "o_proj" in str(fn.target).split("."))):
                lay = replace(lay, reduction=ReductionState.partial_sum(*tp_axes))
            attrs: dict[str, Any] = {"target": op, "args": args, "kwargs": kwargs, **({"namespace": ns} if ns else {}), **({"canonical_op": raw} if "::" in raw else {}), **({f"is_{op}": True} if op in ("parallel_fork", "parallel_join") else {}), **({"is_collective": True} if op in ("router_subspace_allreduce", "all_reduce_sum", "all_reduce") else {})}
            for codec_key in ("weight_codec", "kv_codec", "wire_codec_expr"):
                if (cv := meta.get(codec_key)) is not None:
                    attrs[codec_key] = cv
            raw_wc = meta.get("wire_codec")
            if raw_wc is None and (wce := meta.get("wire_codec_expr")) is not None:
                raw_wc = codec_expr_to_wire_codec_name(wce) if isinstance(wce, CodecExpr) else str(wce)
            if isinstance(raw_wc, CodecExpr):
                attrs.setdefault("wire_codec_expr", raw_wc)
                node_wire_codec = codec_expr_to_wire_codec_name(raw_wc)
            elif isinstance(raw_wc, str) and raw_wc.strip():
                node_wire_codec = raw_wc.strip()
            else:
                node_wire_codec = DEFAULT_STORAGE_CODEC_ID
            rk = fn.kwargs.get("top_k", fn.args[7] if len(fn.args) > 7 else 8) if op == "moe_routed_wcodec" else 8
            nodes.append(TypedIRNode(fn.name, op_k, tuple(in_nms), fn.name, tuple(replace(vals[n], reduction=ReductionState.concrete()) for n in in_nms), lay, wire_codec=node_wire_codec, top_k=rk if (isinstance(rk, int) and not isinstance(rk, bool)) else 8, attrs=attrs))
            vals[fn.name] = lay
    g = TypedLayerGraph(name, in_types, tuple(nodes), outs)
    type_check_graph(g, mesh)
    return g


def compile_and_lift_model(
    model: ModelWeightSpec, mesh: DeviceMesh, regimes: tuple[WorkloadRegime, ...], *,
    quality_contract: QualityBudgetContract | None = None, capabilities: RuntimeCapabilityMatrix | None = None,
    cluster: Any = None, max_avg_bpe: float | None = 5.5, solve_codec_plan: bool = True,
) -> LiftedModelGraph:
    lifted = lift_cluster_plan(model, solve_cluster_plans(model, mesh, regimes, quality_contract=quality_contract, capabilities=capabilities)[0])
    if not solve_codec_plan:
        return lifted
    from .codec_optimizer import LayerCodecSpec, optimize_network_codecs
    from .codec_algebra import DataDomain

    ec, reg = (cluster if cluster is not None else mesh.to_cluster_graph()), (regimes[0] if regimes else WorkloadRegime("decode", 4096, 1))
    m_bs, sl = max(1, int(reg.batch_seqs) * int(reg.query_tokens_per_seq)), max(128, int(reg.ctx_len))
    specs = [
        LayerCodecSpec("weights.bulk", 0, m_bs, max(64, int(model.hidden_size)), max(64, int(model.hidden_size)), 1.0, domain=DataDomain.WEIGHT),
        LayerCodecSpec("weights.lm_head", 1, m_bs, max(64, int(model.vocab_size)), max(64, int(model.hidden_size)), 1.8, domain=DataDomain.WEIGHT),
        *([LayerCodecSpec("kv.sliding", 0, m_bs, max(1, model.sliding_kv_heads), max(64, model.sliding_head_dim), 1.0, domain=DataDomain.KV_COLD, seq_len=sl, window_len=max(1, model.sliding_window), kv_mode="sliding", kv_storage_factor=1.0)] if model.num_sliding_layers > 0 else []),
        *([LayerCodecSpec("kv.global", 1, m_bs, max(1, model.global_kv_heads), max(64, model.global_head_dim), 1.4, domain=DataDomain.KV_COLD, seq_len=sl, kv_mode="tied_kv" if model.global_k_eq_v else "standard", key_value_tied=bool(model.global_k_eq_v), kv_storage_factor=0.5 if model.global_k_eq_v else 1.0)] if model.num_global_layers > 0 else []),
    ]
    if ec.world_size > 1 and ec.is_connected():
        ids = ec.node_ids
        specs.append(LayerCodecSpec("wire.collective", 0, m_bs, max(64, model.hidden_size), max(64, model.hidden_size), 0.8, domain=DataDomain.WIRE_COMM, comm_cut_left=ids[: max(1, len(ids) // 2)], comm_cut_right=ids[max(1, len(ids) // 2) :]))
    return replace(lifted, codec_plan=optimize_network_codecs(specs, target=ec.node_arch(ec.node_ids[0]), cluster=ec if ec.is_connected() else None, max_avg_bpe=max_avg_bpe, temperature=0.7))


@dataclass(frozen=True)
class WholeModelSolvedBundle:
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
        return int(self.packed_weights.packed_bytes) if self.packed_weights else 0

    def to_summary_dict(self) -> dict[str, Any]:
        return {"entrypoint": self.entrypoint.value, "node_sku": self.node_sku, "solved_graph": self.solved_graph.to_summary_dict(), "packed_weights": self.packed_weights.to_summary_dict() if self.packed_weights else None, "page_table_plan": self.page_table_plan.to_summary_dict() if self.page_table_plan else None, "source_plan_digest": self.source_plan.plan_digest() if self.source_plan else None, "weight_key_map": dict(self.weight_key_map)}


def _strip_output_markers(raw_ir: MeshIRGraph) -> tuple[MeshIRGraph, tuple[str, ...]]:
    from .numerics_ir import IRNode, MeshIRGraph

    kept: list[IRNode] = []
    outs: list[str] = []
    for nd in raw_ir.nodes:
        if isinstance(nd.attrs, Mapping) and bool(nd.attrs.get("is_graph_output")) and not nd.outputs:
            outs.extend(i for i in nd.inputs if i is not None and i not in outs)
        else:
            kept.append(nd)
    return raw_ir.derive(nodes=kept, values=dict(raw_ir.values), metadata=dict(raw_ir.metadata), pass_name="_strip_output_markers"), tuple(outs)


def compile_whole_model_to_solved_tile_graph(
    model_or_ir: Any, target: str | NodeArch | None = None, *, example_inputs: Any = None,
    state_dict: Mapping[str, Any] | None = None, pack_weights: bool = True, absorb_fwht64: bool = True,
    codec_exprs: Mapping[str, CodecExpr] | None = None, candidate_states: Sequence[EdgeReprState] | None = None,
    input_names: Sequence[str] | None = None, output_names: Sequence[str] | None = None,
    memory_budget_bytes: int | None = None, enforce_weight_basis: bool = True, run_egraph: bool = True,
    state_pairs: Sequence[tuple[str, str]] = (), persistent_ports: Sequence[PersistentStatePort] = (),
    pinned_edge_states: Mapping[str, EdgeReprState] | None = None, fuse_gated_ffn: bool = False,
    program_id: str = "whole_model", kv_cache_bytes: int = 0, page_bytes: int = 4096,
    synthesize_missing_codecs: bool = False,
) -> WholeModelSolvedBundle:
    """Unified Entry-A / Entry-B driver -> ``SolvedTileGraph`` + packed weights + node page table."""
    from .codec_optimizer import pack_weights_for_solved_graph
    from .graph_lowering_dp import compile_to_solved_tile_graph
    from .magnitude_ir import CodedIR, coded_ir_to_mesh_ir_graph
    from .numerics_ir import MeshIRGraph
    from .wave_arena_ir import pack_node_page_table

    src_plan, wk_map, eff_sd = None, {}, state_dict
    if isinstance(model_or_ir, CompiledOpPlan):
        ep_k, src_plan, (ir_g, inf_o), eff_t = EntrypointKind.COMPILED_OP_PLAN, model_or_ir, _strip_output_markers(model_or_ir.ir_graph), model_or_ir.target if target is None else target
        solve_in: Any = ir_g
    elif isinstance(model_or_ir, MeshIRGraph):
        ep_k, (ir_g, inf_o), eff_t = EntrypointKind.COMPILED_OP_PLAN, _strip_output_markers(model_or_ir), "m5_ultra" if target is None else target
        solve_in = ir_g
    elif isinstance(model_or_ir, CodedIR):
        ep_k, ir_g, inf_o, solve_in, eff_t = EntrypointKind.COMPILED_OP_PLAN, coded_ir_to_mesh_ir_graph(model_or_ir), (), model_or_ir, model_or_ir.target_name if target is None else target
    else:
        import torch, torch.fx as fx
        from .eager_guard import allow_compiler_frontend
        from .fx_lower import lift_fx_to_mesh_ir

        ep_k, fx_src = EntrypointKind.FX_SUBGRAPH, model_or_ir
        norm_in = lambda x: (x,) if isinstance(x, torch.Tensor) else (tuple(x) if isinstance(x, Sequence) and not isinstance(x, (str, bytes)) else (x,))
        if hasattr(model_or_ir, "graph_module") and hasattr(model_or_ir, "graph_signature"):
            wk_map = {str(s.arg.name): str(s.target) for s in getattr(model_or_ir.graph_signature, "input_specs", ()) if getattr(s, "target", None) is not None}
            eff_sd = eff_sd if eff_sd is not None else {**getattr(model_or_ir, "state_dict", {}), **getattr(model_or_ir, "constants", {})}
        elif isinstance(model_or_ir, (fx.GraphModule, torch.nn.Module)):
            need_export = not isinstance(model_or_ir, fx.GraphModule) or (any(n.op == "call_module" for n in model_or_ir.graph.nodes) and example_inputs is not None)
            if need_export:
                if example_inputs is None:
                    raise ValueError("example_inputs required to lift torch.nn.Module")
                with allow_compiler_frontend("compile_whole_model_to_solved_tile_graph"):
                    fx_src = torch.export.export(model_or_ir, norm_in(example_inputs))
                wk_map = {str(s.arg.name): str(s.target) for s in fx_src.graph_signature.input_specs if s.target is not None}
                eff_sd = eff_sd if eff_sd is not None else {**model_or_ir.state_dict(), **getattr(fx_src, "constants", {})}
            else:
                assert isinstance(model_or_ir, fx.GraphModule)
                if example_inputs is not None and any(n.op == "placeholder" and "val" not in n.meta and "tensor_meta" not in n.meta for n in model_or_ir.graph.nodes):
                    from torch.fx.passes.shape_prop import ShapeProp

                    with allow_compiler_frontend("compile_whole_model_to_solved_tile_graph"):
                        ShapeProp(model_or_ir).propagate(*norm_in(example_inputs))
                wk_map = {str(n.name): str(n.target) for n in model_or_ir.graph.nodes if n.op == "get_attr"}
                eff_sd = eff_sd if eff_sd is not None else dict(model_or_ir.state_dict())
        elif isinstance(model_or_ir, fx.Graph):
            wk_map = {str(n.name): str(n.target) for n in model_or_ir.nodes if n.op == "get_attr"}
        else:
            raise TypeError(f"Unsupported model_or_ir type: {type(model_or_ir).__name__}")
        ir_g, inf_o = _strip_output_markers(lift_fx_to_mesh_ir(fx_src, fuse_gated_ffn=fuse_gated_ffn)[0])
        solve_in, eff_t = ir_g, "m5_ultra" if target is None else target

    arch = resolve_target_node(eff_t)
    is_coded_ir = isinstance(model_or_ir, CodedIR)
    eff_codec_exprs: Mapping[str, CodecExpr] | None = codec_exprs
    if eff_codec_exprs is None:
        upstream_ce: dict[str, CodecExpr] = {}
        if is_coded_ir:
            for vid, val in ir_g.values.items():
                if val.domain == DataDomain.WEIGHT and isinstance(val.codec_expr, CodecExpr):
                    upstream_ce[vid] = val.codec_expr
        else:
            for vid, val in ir_g.values.items():
                if val.domain == DataDomain.WEIGHT and isinstance(val.codec_expr, CodecExpr):
                    upstream_ce[vid] = val.codec_expr
            for nd in ir_g.nodes:
                if isinstance(nd.attrs, Mapping):
                    wc_attr = nd.attrs.get("weight_codec", nd.attrs.get("codec_expr"))
                    if isinstance(wc_attr, CodecExpr):
                        for inp in nd.inputs[1:]:
                            if inp is not None and inp not in upstream_ce:
                                iv = ir_g.values.get(inp)
                                if iv is not None and iv.domain == DataDomain.WEIGHT:
                                    upstream_ce[inp] = wc_attr
        if upstream_ce:
            eff_codec_exprs = upstream_ce
        elif synthesize_missing_codecs and pack_weights and eff_sd is not None:
            import torch
            from .codec_optimizer import LayerCodecSpec, measure_tensor_moments, optimize_network_codecs

            rev_wk: dict[str, list[str]] = {}
            for edge_nm, sd_target in wk_map.items():
                rev_wk.setdefault(str(sd_target), []).append(str(edge_nm))
            layer_specs: list[LayerCodecSpec] = []
            for li, (sd_k, w) in enumerate(eff_sd.items()):
                if isinstance(w, torch.Tensor) and w.ndim == 2:
                    n_out, k_in = int(w.shape[0]), int(w.shape[1])
                    if k_in >= 64 and (k_in % 64) == 0:
                        layer_specs.append(
                            LayerCodecSpec(
                                str(sd_k), li, 8, n_out, k_in, 1.0,
                                domain=DataDomain.WEIGHT,
                                tensor_moments=measure_tensor_moments(w),
                            )
                        )
            if layer_specs:
                net_plan = optimize_network_codecs(layer_specs, target=arch, max_avg_bpe=4.5, temperature=0.7)
                synth: dict[str, CodecExpr] = {}
                for asgn in net_plan.assignments:
                    synth[asgn.name] = asgn.expr
                    for edge_nm in rev_wk.get(asgn.name, ()):
                        synth[edge_nm] = asgn.expr
                if synth:
                    eff_codec_exprs = synth
    elif wk_map:
        mapped_ce: dict[str, CodecExpr] = dict(eff_codec_exprs)
        for edge_nm, sd_target in wk_map.items():
            if edge_nm not in mapped_ce and sd_target in mapped_ce:
                mapped_ce[edge_nm] = mapped_ce[sd_target]
        eff_codec_exprs = mapped_ce
    solve_wc = codec_exprs if is_coded_ir else eff_codec_exprs
    solved = compile_to_solved_tile_graph(solve_in, arch, candidate_states=candidate_states, input_names=input_names, output_names=output_names if output_names is not None else (inf_o or None), memory_budget_bytes=memory_budget_bytes, enforce_weight_basis=enforce_weight_basis, run_egraph=run_egraph, state_pairs=state_pairs, persistent_ports=persistent_ports, pinned_edge_states=pinned_edge_states, weight_codecs=solve_wc)
    pw = pack_weights_for_solved_graph(solved, eff_sd, absorb_fwht64=absorb_fwht64, weight_key_map=wk_map or None, codec_exprs=eff_codec_exprs) if (pack_weights and eff_sd is not None and solved.weight_edges) else None
    pt = pack_node_page_table((solved.to_page_table_entry(program_id, phase_start=0),), memory_budget_bytes=memory_budget_bytes, weight_bytes=pw.aligned_packed_bytes if pw else sum(int(solved.edges[w].nbytes) for w in solved.weight_edges if w in solved.edges), kv_cache_bytes=kv_cache_bytes, align=EDGE_BUFFER_ALIGN_BYTES, page_bytes=page_bytes) if (solved.buffer_lifetimes or solved.persistent_state_ports) else None
    return WholeModelSolvedBundle(ep_k, arch.sku_id, ir_g, solved, pw, pt, src_plan, tuple(sorted(wk_map.items())))


__all__ = [
    "EntrypointRef", "LiftedModelGraph", "LiftedStratum", "WholeModelSolvedBundle",
    "compile_and_lift_model", "compile_whole_model_to_solved_tile_graph",
    "lift_cluster_plan", "lift_fx_graph_module", "resolve_vllm_kv_cache_dtype",
]
