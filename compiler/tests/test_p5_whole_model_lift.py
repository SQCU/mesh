# SPDX-License-Identifier: Apache-2.0
"""Unit tests for P5: Unified Entry-A (FX) + Entry-B (CompiledOpPlan) Lifter."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mesh_compiler.bisim_rewrites import run_weak_bisim_rewrites
from mesh_compiler.cluster_solver import (
    ClusterPlan,
    QualityBudgetContract,
    RuntimeCapabilityMatrix,
    build_typed_layer_graph,
    evaluate_quality_budget,
    solve_cluster_plans,
)
from mesh_compiler.compiled_plan import EntrypointKind
from mesh_compiler.fx_cuda_sass import (
    SasserCompileConfig,
    lower_disjoint_parallel_branches,
    lower_fx_graph_to_sm120_sass,
)
from mesh_compiler.metal_ep_rdma import (
    build_metal_ep_rdma_compiled_plan,
    verify_metal_bundle_attestation,
)
from mesh_compiler.placement_ir import (
    CollectiveKind,
    DeviceMesh,
    OpAlgebraicKind,
    type_check_graph,
)
from mesh_compiler.sm120_ep_ipc import build_ep_ipc_compiled_plan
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
    assert data["model_architecture"] == {
        "model_id": "Gemma-4-26B-A4B-NVFP4",
        "hidden_size": 2816,
        "vocab_size": 262144,
        "num_heads": 16,
        "moe_topk": 8,
        "moe_activation": "gelu_tanh",
        "logit_softcap": 30.0,
        "global_k_eq_v": True,
        "num_sliding_layers": 25,
        "num_global_layers": 5,
    }
    assert data["vocab_head"] == {
        "lm_head_codec": "lm_head_bs_lt8_v1",
        "softcap_mode": "fp32_fused_mufu",
        "logit_softcap": 30.0,
        "vocab_size": 262144,
        "hidden_size": 2816,
        "tp_sharded_vocab": True,
        "apply_to_draft": True,
    }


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
    small = WorkloadRegime("small", 149, 1)
    large = WorkloadRegime("large", 2813, 96)
    g_small = compile_and_lift_model(
        model,
        mesh,
        (small,),
        capabilities=RuntimeCapabilityMatrix(allow_mesh_ipc_p2p=True),
    )
    g = compile_and_lift_model(
        model,
        mesh,
        (small, large),
        capabilities=RuntimeCapabilityMatrix(allow_mesh_ipc_p2p=True),
    )
    data = g.to_bundle_dict()
    assert data["parallelism"]["ep_backend"] == "mesh_ipc_p2p"
    assert data["bundle_digest"] == _p6_digest(data)
    peer = g.cluster_plan.tenancy.ipc_workspace
    assert peer == ipc_peer_workspace(48, 2, "bf16")
    expected_ep_plan = build_ep_ipc_compiled_plan(
        max_tokens=48,
        hidden_dim=2816,
        topk=8,
        ep_size=2,
        wire_codec="bf16",
    )
    expected_digest = expected_ep_plan.plan_digest()
    assert len(expected_digest) == 64

    small_moe_ws = next(
        r["workspace_bytes"]
        for r in g_small.to_bundle_dict()["strata"][0]["entry_refs"]
        if r["node"] == "moe_experts"
    )
    for stratum in data["strata"][:2]:
        refs = {r["node"]: r for r in stratum["entry_refs"]}
        moe_ref = refs["moe_experts"]
        assert moe_ref["plan_digest"] == expected_digest
        assert not moe_ref["plan_digest"].startswith("moe:")
        assert moe_ref["workspace_bytes"] == expected_ep_plan.workspace_plan.total_bytes
        assert moe_ref["workspace_bytes"] > small_moe_ws
        assert (
            stratum["workspace_bytes"]
            == refs["paged_attn"]["workspace_bytes"]
            + expected_ep_plan.workspace_plan.total_bytes
        )
        moe_slots = [
            s for s in stratum["workspace_slots"] if s["node"] == "moe_experts"
        ]
        assert [s["name"] for s in moe_slots] == [
            "dispatch_buf",
            "combine_buf",
            "flags_buf",
        ]
        for got_s, exp_s in zip(moe_slots, expected_ep_plan.workspace_plan.slots):
            assert got_s["byte_offset"] == exp_s.byte_offset
            assert got_s["nbytes"] == exp_s.nbytes
            assert got_s["mem_scope"] == exp_s.mem_scope.value
    assert data["total_workspace_bytes"] == max(
        s["workspace_bytes"] for s in data["strata"]
    )


@pytest.mark.parametrize("ep_size", (2, 4))
@pytest.mark.parametrize("wire_codec", ("bf16", "had_int8"))
def test_p5_metal_rdma_ep_real_compiled_plan_and_workspace_slots(
    ep_size: int, wire_codec: str
) -> None:
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.m5_ultra_cluster(nodes=ep_size)
    regimes = (WorkloadRegime("decode", 2813, 32),)
    base_plans = solve_cluster_plans(
        model,
        mesh,
        regimes,
        wire_codec_candidates=("bf16",),
        capabilities=RuntimeCapabilityMatrix(allow_metal_rdma_ep=False),
    )
    base = next(
        p
        for p in base_plans
        if p.tenancy.tp_dense == 1 and p.tenancy.ep_size == ep_size
    )
    metal_tenancy = copy.copy(base.tenancy)
    object.__setattr__(metal_tenancy, "ep_backend", "metal_rdma_ep")
    sw_rw = run_weak_bisim_rewrites(
        build_typed_layer_graph(
            base.assignment, metal_tenancy, wire_codec, is_global_layer=False
        ),
        mesh,
    )
    gl_rw = run_weak_bisim_rewrites(
        build_typed_layer_graph(
            base.assignment, metal_tenancy, wire_codec, is_global_layer=True
        ),
        mesh,
    )
    q_rep = evaluate_quality_budget(
        metal_tenancy,
        wire_codec,
        QualityBudgetContract(),
        has_wire_collectives=True,
    )
    metal_plan = ClusterPlan(
        plan_version=base.plan_version,
        model_id=base.model_id,
        label=f"{base.assignment.label}|w={wire_codec}|ep=metal_rdma_ep",
        assignment=base.assignment,
        tenancy=metal_tenancy,
        wire_codec=wire_codec,
        mesh=mesh,
        sliding_edges=tuple(
            (u, v, ms) for (u, v), ms in sw_rw.edge_morphisms.items() if ms
        ),
        global_edges=tuple(
            (u, v, ms) for (u, v), ms in gl_rw.edge_morphisms.items() if ms
        ),
        regime_metrics=base.regime_metrics,
        quality_report=q_rep,
        weighted_objective_ms=base.weighted_objective_ms,
        witnesses=base.witnesses,
        capabilities=RuntimeCapabilityMatrix(allow_metal_rdma_ep=True),
    )
    lifted = lift_cluster_plan(model, metal_plan)
    data = lifted.to_bundle_dict()
    assert data["parallelism"]["ep_backend"] == "metal_rdma_ep"
    assert data["parallelism"]["ep_size"] == ep_size

    expected_plan = build_metal_ep_rdma_compiled_plan(
        hidden_dim=2816,
        topk=8,
        ep_size=ep_size,
        wire_codec=wire_codec,
    )
    expected_digest = expected_plan.plan_digest()
    assert len(expected_digest) == 64

    for stratum in data["strata"][:2]:
        refs = {r["node"]: r for r in stratum["entry_refs"]}
        moe_ref = refs["moe_experts"]
        assert moe_ref["op_kind"] == "metal_rdma_ep_all2all"
        assert moe_ref["plan_digest"] == expected_digest
        assert not moe_ref["plan_digest"].startswith("moe:")
        assert moe_ref["workspace_bytes"] == expected_plan.workspace_plan.total_bytes
        assert moe_ref["workspace_bytes"] % 16384 == 0
        moe_slots = [
            s for s in stratum["workspace_slots"] if s["node"] == "moe_experts"
        ]
        assert [s["name"] for s in moe_slots] == [
            "dispatch_buf",
            "combine_buf",
            "doorbell_buf",
        ]
        for got_s, exp_s in zip(moe_slots, expected_plan.workspace_plan.slots):
            assert got_s["byte_offset"] == exp_s.byte_offset
            assert got_s["nbytes"] == exp_s.nbytes
            assert got_s["align"] == 16384

    attest = verify_metal_bundle_attestation(
        data,
        transport="/mesh0",
        world_size=ep_size,
        wire_mode=wire_codec,
    )
    assert attest["quality_passes"] is True


def test_p5_lift_fx_graph_module_canonical_mesh_ops() -> None:
    import mesh_compiler.fx_metal  # noqa: F401
    from mesh_compiler.fx_cuda_sass import _ensure_parallel_branch_ops

    _ensure_parallel_branch_ops()

    g = fx.Graph()
    q = g.placeholder("q")
    kv_pool = g.placeholder("kv_pool")
    page_codecs = g.placeholder("page_codecs")
    page_offsets = g.placeholder("page_offsets")
    block_table = g.placeholder("block_table")
    seq_lens = g.placeholder("seq_lens")
    w_o = g.placeholder("w_o")
    q_router = g.placeholder("q_router")
    perm = g.placeholder("perm")
    w_bulk = g.placeholder("w_bulk")
    s_bulk = g.placeholder("s_bulk")
    router_w = g.placeholder("router_w")
    w_gu = g.placeholder("w_gu")
    w_down = g.placeholder("w_down")

    attn = g.call_function(
        torch.ops.mesh.paged_mixed_attention.default,
        args=(
            q,
            None,
            kv_pool,
            page_codecs,
            page_offsets,
            block_table,
            seq_lens,
            None,
            None,
            None,
            None,
            16,
            2,
            256,
            0,
            0,
            1024,
            1.0,
            1,
            False,
        ),
    )
    o_proj = g.call_function(
        torch.ops.mesh.wcodec_linear.default,
        args=(attn, w_o, None, None, 0, 0, 2816, 2816, None, 0.0),
    )
    o_proj.meta["parallel_style"] = "row"
    router_ar = g.call_function(
        torch.ops.mesh.router_subspace_allreduce.default,
        args=(o_proj, q_router, 0),
    )
    forked = g.call_function(torch.ops.mesh.parallel_fork.default, args=(router_ar,))
    dense_bs = g.call_function(
        torch.ops.mesh.block_split_linear.default,
        args=(forked, perm, w_bulk, s_bulk, None, None, None, 2816, 0, 0, 0, 0, 0.0),
    )
    moe_out = g.call_function(
        torch.ops.mesh.moe_routed_wcodec.default,
        args=(router_ar, router_w, None, w_gu, None, w_down, None, 8, 1.0, 0, 0.0, 0.0),
    )
    joined = g.call_function(
        torch.ops.mesh.parallel_join.default, args=(dense_bs, moe_out)
    )
    final = g.call_function(torch.ops.aten.add.Tensor, args=(joined, router_ar))
    g.output(final)

    for ph, sh in (
        (q, (2, 16, 256)),
        (kv_pool, (1024,)),
        (page_codecs, (16,)),
        (page_offsets, (16,)),
        (block_table, (2, 4)),
        (seq_lens, (2,)),
        (w_o, (2816, 2816)),
        (q_router, (2816, 32)),
        (perm, (2816,)),
        (w_bulk, (2816, 1408)),
        (s_bulk, (2816, 176)),
        (router_w, (128, 2816)),
        (w_gu, (128, 1536, 2816)),
        (w_down, (128, 2816, 768)),
    ):
        ph.meta["val"] = torch.empty(sh, device="meta")
    for op_n in (attn, o_proj, router_ar, forked, dense_bs, moe_out, joined, final):
        op_n.meta["val"] = torch.empty((2, 2816), device="meta")

    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
    lifted = lift_fx_graph_module(
        fx.GraphModule(torch.nn.Module(), g),
        mesh,
        name="canonical_mesh_ops",
        tp_axes=("gpu",),
    )
    nodes = {n.name: n for n in lifted.nodes}
    assert nodes[attn.name].op_kind == OpAlgebraicKind.PAGED_ATTENTION
    assert nodes[o_proj.name].op_kind == OpAlgebraicKind.CONTRACTION
    assert nodes[o_proj.name].attrs["canonical_op"] == "mesh::wcodec_linear"
    assert nodes[router_ar.name].op_kind == OpAlgebraicKind.ROW_REDUCE_NONLINEAR
    assert nodes[router_ar.name].attrs["is_collective"] is True
    assert nodes[forked.name].op_kind == OpAlgebraicKind.ROW_LOCAL_NONLINEAR
    assert nodes[forked.name].attrs["is_parallel_fork"] is True
    assert nodes[dense_bs.name].op_kind == OpAlgebraicKind.CONTRACTION
    assert nodes[dense_bs.name].attrs["canonical_op"] == "mesh::block_split_linear"
    assert nodes[moe_out.name].op_kind == OpAlgebraicKind.MOE_BLOCK
    assert nodes[moe_out.name].attrs["canonical_op"] == "mesh::moe_routed_wcodec"
    assert nodes[joined.name].op_kind == OpAlgebraicKind.RESIDUAL_ADD
    assert nodes[joined.name].attrs["is_parallel_join"] is True

    edges = type_check_graph(lifted, mesh)
    assert any(m.kind == CollectiveKind.ALL_REDUCE for ms in edges.values() for m in ms)


@fx.wrap
def _test_moe_router(x: torch.Tensor) -> torch.Tensor:
    return x


@fx.wrap
def _test_moe_experts(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    return x


def test_lower_disjoint_parallel_branches_diamond_and_collective_rejection() -> None:
    from mesh_compiler.fx_cuda_sass import _ensure_parallel_branch_ops

    _ensure_parallel_branch_ops()
    if not hasattr(torch.ops, "mesh") or not hasattr(torch.ops.mesh, "rms_norm"):

        @torch.library.custom_op("mesh::rms_norm", mutates_args=())
        def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
            xf = x.float()
            return (
                xf
                * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
                * w.float()
            ).to(x.dtype)

        @_rms.register_fake
        def _(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
            return torch.empty_like(x)

    if not hasattr(torch.ops, "vllm") or not hasattr(torch.ops.vllm, "all_reduce"):

        @torch.library.custom_op("vllm::all_reduce", mutates_args=())
        def _vllm_ar(x: torch.Tensor, group_name: str) -> torch.Tensor:
            return x.clone()

        @_vllm_ar.register_fake
        def _(x: torch.Tensor, group_name: str) -> torch.Tensor:
            return torch.empty_like(x)

    m, h = 2, 128
    dt = torch.bfloat16

    def _build_diamond(
        *,
        with_branch_a_ar: bool = False,
        with_branch_b_ar: bool = False,
        with_cross_dep: bool = False,
        with_post_chain: bool = True,
    ) -> fx.Graph:
        g = fx.Graph()
        x = g.placeholder("x")
        attn = g.placeholder("attn")
        w1 = g.placeholder("w1")
        w_mlp = g.placeholder("w_mlp")
        wp1 = g.placeholder("wp1")
        w2 = g.placeholder("w2")
        wp2 = g.placeholder("wp2")
        w_post = g.placeholder("w_post")
        for p, sh in (
            (x, (m, h)),
            (attn, (m, h)),
            (w1, (h,)),
            (w_mlp, (h, h)),
            (wp1, (h,)),
            (w2, (h,)),
            (wp2, (h,)),
            (w_post, (h,)),
        ):
            p.meta["val"] = torch.empty(sh, dtype=dt)

        res = g.call_function(torch.ops.aten.add.Tensor, args=(attn, x))
        res.meta["val"] = torch.empty((m, h), dtype=dt)

        pre1 = g.call_function(torch.ops.mesh.rms_norm.default, args=(res, w1, 1e-6))
        pre1.meta["val"] = torch.empty((m, h), dtype=dt)
        mlp = g.call_function(torch.nn.functional.linear, args=(pre1, w_mlp))
        mlp.meta["val"] = torch.empty((m, h), dtype=dt)
        if with_branch_a_ar:
            mlp = g.call_function(torch.ops.vllm.all_reduce.default, args=(mlp, "tp:0"))
            mlp.meta["val"] = torch.empty((m, h), dtype=dt)
        p1 = g.call_function(torch.ops.mesh.rms_norm.default, args=(mlp, wp1, 1e-6))
        p1.meta["val"] = torch.empty((m, h), dtype=dt)

        pre2 = g.call_function(torch.ops.mesh.rms_norm.default, args=(res, w2, 1e-6))
        pre2.meta["val"] = torch.empty((m, h), dtype=dt)
        r_log = g.call_function(_test_moe_router, args=(res,))
        r_log.meta["val"] = torch.empty((m, h), dtype=dt)
        if with_cross_dep:
            # Introduce data dependency from Branch B into Branch A
            p1 = g.call_function(torch.ops.aten.add.Tensor, args=(p1, r_log))
            p1.meta["val"] = torch.empty((m, h), dtype=dt)
        moe = g.call_function(_test_moe_experts, args=(pre2, r_log))
        moe.meta["val"] = torch.empty((m, h), dtype=dt)
        if with_branch_b_ar:
            moe = g.call_function(torch.ops.vllm.all_reduce.default, args=(moe, "tp:0"))
            moe.meta["val"] = torch.empty((m, h), dtype=dt)
        p2 = g.call_function(torch.ops.mesh.rms_norm.default, args=(moe, wp2, 1e-6))
        p2.meta["val"] = torch.empty((m, h), dtype=dt)

        joined = g.call_function(torch.ops.aten.add.Tensor, args=(p1, p2))
        joined.meta["val"] = torch.empty((m, h), dtype=dt)
        if with_post_chain:
            post_n = g.call_function(
                torch.ops.mesh.rms_norm.default, args=(joined, w_post, 1e-6)
            )
            post_n.meta["val"] = torch.empty((m, h), dtype=dt)
            out = g.call_function(torch.ops.aten.add.Tensor, args=(post_n, res))
            out.meta["val"] = torch.empty((m, h), dtype=dt)
            g.output(out)
        else:
            g.output(joined)
        g.lint()
        return g

    # 1. Pure-math diamond is rewritten to parallel_fork + parallel_join
    g_pure = _build_diamond(with_post_chain=False)
    assert lower_disjoint_parallel_branches(g_pure) == 1
    targets = [n.target for n in g_pure.nodes if n.op == "call_function"]
    assert torch.ops.mesh.parallel_fork.default in targets
    assert torch.ops.mesh.parallel_join.default in targets
    # Idempotent if parallel_fork is already present
    assert lower_disjoint_parallel_branches(g_pure) == 0

    # 2. Integrated pipeline lowers overlap + post_ffn_fused_chain_bf16 + arena
    g_pipe = _build_diamond(with_post_chain=True)
    rep_off = lower_fx_graph_to_sm120_sass(
        copy.deepcopy(fx.GraphModule(torch.nn.Module(), g_pipe)).graph,
        SasserCompileConfig(
            enable_parallel_branch_overlap=False, require_sm120_device=False
        ),
    )
    assert rep_off.matched_parallel_branch_overlap == 0

    rep_on = lower_fx_graph_to_sm120_sass(
        g_pipe,
        SasserCompileConfig(
            enable_parallel_branch_overlap=True, require_sm120_device=False
        ),
    )
    assert rep_on.matched_parallel_branch_overlap == 1
    assert rep_on.matched_post_ffn_chain == 1
    assert torch.ops.vllm_sasser.post_ffn_fused_chain_bf16.default in [
        n.target for n in g_pipe.nodes if n.op == "call_function"
    ]

    # 3. Refuse when branches share a collective or Branch A has a collective
    g_shared_coll = _build_diamond(
        with_branch_a_ar=True, with_branch_b_ar=True, with_post_chain=False
    )
    assert lower_disjoint_parallel_branches(g_shared_coll) == 0
    coll_targets = [n.target for n in g_shared_coll.nodes if n.op == "call_function"]
    assert torch.ops.mesh.parallel_fork.default not in coll_targets
    assert torch.ops.mesh.parallel_join.default not in coll_targets

    g_branch_a_coll = _build_diamond(
        with_branch_a_ar=True, with_branch_b_ar=False, with_post_chain=False
    )
    assert lower_disjoint_parallel_branches(g_branch_a_coll) == 0

    # 4. Refuse when Branch A has a data dependency on Branch B
    g_dep = _build_diamond(with_cross_dep=True, with_post_chain=False)
    assert lower_disjoint_parallel_branches(g_dep) == 0


def test_p5_model_agnostic_end_to_end_qwen_moe_and_draft_bundles() -> None:
    def _assert_no_gemma4_constants(lifted_graph, bundle_data) -> None:
        raw_json = json.dumps(bundle_data, sort_keys=True)
        for forbidden in ("2816", "262144", "30.0", "keqv_had6", "lm_softcap"):
            assert forbidden not in raw_json, f"Found {forbidden!r} in bundle JSON"
        for stratum in lifted_graph.strata:
            for t in stratum.rewrite.graph.input_types.values():
                assert 2816 not in t.shape and 262144 not in t.shape
            for node in stratum.rewrite.graph.nodes:
                assert node.name != "lm_softcap"
                assert 2816 not in node.out_type.shape
                assert 262144 not in node.out_type.shape
                assert node.attrs.get("cap") != 30.0

    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
    regimes = (WorkloadRegime("decode", ctx_len=1024, batch_seqs=16),)

    # 1. Qwen3.5 / Llama-style MoE model (uncapped, non-k_eq_v, silu)
    qwen_moe = ModelWeightSpec.from_model_config(
        {
            "hidden_size": 4096,
            "vocab_size": 151936,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_hidden_layers": 24,
            "num_experts": 64,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 1408,
            "shared_expert_intermediate_size": 2048,
            "hidden_act": "silu",
            "final_logit_softcapping": None,
        },
        model_id="Qwen3.5-MoE-Test",
    )
    qwen_plans = solve_cluster_plans(
        qwen_moe,
        mesh,
        regimes,
        capabilities=RuntimeCapabilityMatrix(allow_mesh_ipc_p2p=True),
    )
    qwen_ipc = next(p for p in qwen_plans if p.ep_backend == "mesh_ipc_p2p")
    qwen_lifted = lift_cluster_plan(qwen_moe, qwen_ipc)
    qwen_bundle = qwen_lifted.to_bundle_dict()
    assert qwen_bundle["bundle_digest"] == _p6_digest(qwen_bundle)
    assert [s.name for s in qwen_lifted.strata] == ["global_layers", "lm_head"]
    assert qwen_bundle["model_architecture"] == {
        "model_id": "Qwen3.5-MoE-Test",
        "hidden_size": 4096,
        "vocab_size": 151936,
        "num_heads": 32,
        "moe_topk": 4,
        "moe_activation": "silu",
        "logit_softcap": None,
        "global_k_eq_v": False,
        "num_sliding_layers": 0,
        "num_global_layers": 24,
    }
    assert qwen_bundle["vocab_head"] == {
        "lm_head_codec": qwen_ipc.tenancy.lm_head_codec,
        "softcap_mode": "none",
        "logit_softcap": None,
        "vocab_size": 151936,
        "hidden_size": 4096,
        "tp_sharded_vocab": qwen_ipc.tenancy.tp_dense > 1,
        "apply_to_draft": True,
    }
    _assert_no_gemma4_constants(qwen_lifted, qwen_bundle)

    # 2. Small dense draft model
    draft_model = ModelWeightSpec.from_model_config(
        {
            "hidden_size": 1024,
            "vocab_size": 151936,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "num_hidden_layers": 4,
            "intermediate_size": 2560,
            "hidden_act": "silu",
        },
        model_id="Draft-4L-Test",
    )
    draft_lifted = compile_and_lift_model(draft_model, mesh, regimes)
    draft_bundle = draft_lifted.to_bundle_dict()
    assert draft_bundle["bundle_digest"] == _p6_digest(draft_bundle)
    assert [s.name for s in draft_lifted.strata] == ["global_layers", "lm_head"]
    assert draft_bundle["parallelism"]["enable_expert_parallel"] is False
    assert draft_bundle["vocab_head"]["softcap_mode"] == "none"
    assert draft_bundle["vocab_head"]["apply_to_draft"] is True
    assert draft_bundle["model_architecture"]["hidden_size"] == 1024
    assert draft_bundle["model_architecture"]["moe_topk"] == 0
    _assert_no_gemma4_constants(draft_lifted, draft_bundle)

    # 3. FX lifter fallback shape is symbolic ("B", "H"), not hardcoded ("B", 2816)
    g = fx.Graph()
    x = g.placeholder("x")
    y = g.call_function(_rms_norm, (x,))
    g.output(y)
    lifted_fx = lift_fx_graph_module(fx.GraphModule(torch.nn.Module(), g), mesh)
    assert lifted_fx.input_types["x"].shape == ("B", "H")
