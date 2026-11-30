# SPDX-License-Identifier: Apache-2.0
"""Unit tests for P5: Unified Entry-A (FX) + Entry-B (CompiledOpPlan) Lifter."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
from mesh_compiler.cluster_solver import RuntimeCapabilityMatrix, solve_cluster_plans
from mesh_compiler.compiled_plan import EntrypointKind
from mesh_compiler.placement_ir import (
    CollectiveKind,
    DeviceMesh,
    OpAlgebraicKind,
    type_check_graph,
)
from mesh_compiler.vram_capacity import (
    ModelWeightSpec,
    WorkloadRegime,
    ipc_peer_workspace,
)
from mesh_compiler.whole_model_lift import (
    compile_and_lift_model,
    lift_cluster_plan,
    lift_fx_graph_module,
)
from torch import fx


def test_p5_compile_and_lift_gemma4_emits_verified_bundle(tmp_path: Path) -> None:
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.rtx5090_cluster(
        nodes=2, gpus_per_node=2, gpu_memory_utilization=0.88
    )
    regimes = (WorkloadRegime("decode_bs96_node", ctx_len=2813, batch_seqs=192),)

    lifted = compile_and_lift_model(model, mesh, regimes)
    assert lifted.model_id == "Gemma-4-26B-A4B-NVFP4"
    assert len(lifted.strata) == 3  # sliding_layers, global_keqv_layers, lm_head

    # Sliding stratum must have Tier-1 ortho_cancelled applied on sw_had*!
    sw_s = lifted.strata[0]
    assert sw_s.name == "sliding_layers" and sw_s.layer_count == 25
    assert any("cancel_orthogonal_kv" in r for r in sw_s.rewrite.applied_rules)
    # Global stratum must carry a verified Entry-B keqv CompiledOpPlan digest!
    gl_s = lifted.strata[1]
    assert gl_s.name == "global_keqv_layers" and gl_s.layer_count == 5
    attn_ref = next(r for r in gl_s.entry_refs if r.node_name == "paged_attn")
    assert attn_ref.entrypoint == EntrypointKind.COMPILED_OP_PLAN
    assert attn_ref.workspace_bytes > 0

    # Roundtrip JSON bundle serialization for P6 vLLM realization
    out_file = lifted.save_bundle(tmp_path / "cluster_plan.json")
    data = json.loads(out_file.read_text())
    assert data["bundle_version"] == "mesh_cluster_plan_bundle_v1"
    assert data["parallelism"]["tp_dense"] == 2
    assert data["parallelism"]["ep_backend"] == "ag_rs_bf16"
    assert data["codecs"]["lm_head_target_bpe"] == 5.89
    assert data["parallelism"]["ep_size"] == 2
    assert data["parallelism"]["enable_expert_parallel"] is True
    assert data["codecs"]["vllm_kv_cache_dtype"] in ("keqv_bs46_sw4", "keqv_bs46_sw6")
    assert data["codecs"]["vllm_lm_head_block_split_mode"] == "block_split_lt8"
    assert data["quality"]["passes"] is True


@fx.wrap
def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x


@fx.wrap
def _unified_attention_with_output(x: torch.Tensor) -> torch.Tensor:
    return x


@fx.wrap
def _o_proj_linear(x: torch.Tensor) -> torch.Tensor:
    return x


@fx.wrap
def _fused_moe(x: torch.Tensor) -> torch.Tensor:
    return x


def test_p5_lift_fx_graph_module_with_opaque_attention_and_moe() -> None:
    class _MiniLayer(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = _rms_norm(x)
            a = _unified_attention_with_output(h)
            o_proj = _o_proj_linear(a)
            r1 = x + o_proj
            m = _fused_moe(_rms_norm(r1))
            return r1 + m

    gm = fx.symbolic_trace(_MiniLayer())
    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
    lifted_g = lift_fx_graph_module(gm, mesh, name="mini_tp2", tp_axes=("gpu",))
    node_names = [n.name for n in lifted_g.nodes]
    assert any("unified_attention" in n for n in node_names)
    assert any("fused_moe" in n for n in node_names)
    edges = type_check_graph(lifted_g, mesh)
    # o_proj emits Partial(C0, sum, gpu) -> add discharges AllReduce!
    assert any(m.kind == CollectiveKind.ALL_REDUCE for ms in edges.values() for m in ms)


def _p6_digest(bundle):
    payload = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def test_p5_digest_covers_emitted_fields_and_nested_collectives():
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.rtx5090_cluster(nodes=1)
    lifted = compile_and_lift_model(model, mesh, (WorkloadRegime("decode", 149, 1),))
    data = lifted.to_bundle_dict()
    digest = data["bundle_digest"]
    assert digest == _p6_digest(data) == lifted.bundle_digest

    def scalar_paths(item, path=()):
        if isinstance(item, dict):
            for k, v in item.items():
                if k != "bundle_digest":
                    yield from scalar_paths(v, (*path, k))
        elif isinstance(item, list) and item:
            for i, v in enumerate(item):
                yield from scalar_paths(v, (*path, i))
        else:
            yield path

    for path in scalar_paths(data):
        edited = copy.deepcopy(data)
        parent = edited
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = None
        assert _p6_digest(edited) != digest, path

    # Change only a morphism in the lifted graph, holding the plan digest fixed.
    sw, *rest = lifted.strata
    edges = dict(sw.rewrite.edge_morphisms)
    edge = next(k for k, ms in edges.items() if ms)
    morph, *others = edges[edge]
    edges[edge] = (replace(morph, wire_codec="other"), *others)
    edited_sw = replace(sw, rewrite=replace(sw.rewrite, edge_morphisms=edges))
    changed = replace(lifted, strata=(edited_sw, *rest)).to_bundle_dict()
    assert changed["plan_digest"] == data["plan_digest"]
    assert digest != changed["bundle_digest"] == _p6_digest(changed)


def test_p5_single_rank_bundle_and_bf16_head():
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=1)
    plan = solve_cluster_plans(
        model, mesh, (WorkloadRegime("decode", 149, 1),), lm_head_candidates=("bf16",)
    )[0]
    data = lift_cluster_plan(model, plan).to_bundle_dict()
    assert data["parallelism"]["ep_backend"] == "none"
    assert data["codecs"]["lm_head_target_bpe"] == 16.0
    assert data["bundle_digest"] == _p6_digest(data)


def test_p5_fx_operator_schema_kwargs_shapes_and_row_parallel_metadata():
    g = fx.Graph()
    x, weight, bias = (g.placeholder(k) for k in ("x", "weight", "bias"))
    mm = g.call_function(torch.ops.aten.mm.default, (x, weight))
    addmm = g.call_function(
        torch.addmm, (bias,), {"mat1": x, "mat2": weight, "alpha": 2}
    )
    linear = g.call_function(torch.nn.functional.linear, (x,), {"weight": weight})
    add = g.call_function(torch.add, (mm, addmm))
    g.output((linear, add))
    for node, shape in (
        (x, (2, 3)),
        (weight, (3, 3)),
        (bias, (3,)),
        (mm, (2, 3)),
        (addmm, (2, 3)),
        (linear, (2, 3)),
        (add, (2, 3)),
    ):
        node.meta["val"] = torch.empty(shape, device="meta")
    mm.meta["parallel_style"] = "row"
    mesh = DeviceMesh.rtx5090_cluster(nodes=1)
    graph = lift_fx_graph_module(
        fx.GraphModule(torch.nn.Module(), g), mesh, tp_axes=("gpu",)
    )
    nodes = {n.name: n for n in graph.nodes}
    assert all(
        nodes[n.name].op_kind == OpAlgebraicKind.CONTRACTION
        for n in (mm, addmm, linear)
    )
    assert nodes[add.name].op_kind == OpAlgebraicKind.RESIDUAL_ADD
    assert nodes[addmm.name].attrs["kwargs"] == {
        "alpha": 2,
        "mat1": x.name,
        "mat2": weight.name,
    }
    assert nodes[addmm.name].inputs == (bias.name, x.name, weight.name)
    assert [t.shape for t in nodes[addmm.name].in_types] == [(3,), (2, 3), (3, 3)]
    assert nodes[mm.name].out_type.shape == (2, 3)
    assert nodes[mm.name].out_type.reduction.pending_axes == ("gpu",)
    assert not nodes[addmm.name].out_type.reduction.is_partial
    assert graph.outputs == (linear.name, add.name)


def test_ipc_bundle_binds_peak_peer_workspace_across_regimes():
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.rtx5090_cluster(nodes=1)
    regimes = (WorkloadRegime("small", 149, 1), WorkloadRegime("large", 2813, 96))
    g = compile_and_lift_model(
        model,
        mesh,
        regimes,
        capabilities=RuntimeCapabilityMatrix(allow_mesh_ipc_p2p=True),
    )
    data = g.to_bundle_dict()
    assert data["parallelism"]["ep_backend"] == "mesh_ipc_p2p"
    assert data["bundle_digest"] == _p6_digest(data)
    peer = g.cluster_plan.tenancy.ipc_workspace
    assert peer == ipc_peer_workspace(48, 2, "bf16")
    for stratum in data["strata"][:2]:
        refs = {r["node"]: r["workspace_bytes"] for r in stratum["entry_refs"]}
        assert refs["moe_experts"] == 16 * 1024**2 + peer.total_bytes
        assert (
            stratum["workspace_bytes"]
            == max(16 * 1024**2, refs["paged_attn"]) + peer.total_bytes
        )
    assert data["total_workspace_bytes"] == max(
        s["workspace_bytes"] for s in data["strata"]
    )
