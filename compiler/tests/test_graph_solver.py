# SPDX-License-Identifier: Apache-2.0
"""Graph solver decisions follow operand shapes, costs, effects and budgets."""

from dataclasses import replace

import pytest
from mesh_compiler import graph_solver
from mesh_compiler.cluster_solver import QualityBudgetContract, RuntimeCapabilityMatrix
from mesh_compiler.codec_registry import (
    CODEC_DEFINITIONS,
    EffectSpec,
    KVViewMode,
    KVViewSpec,
    NoFeasiblePlanError,
)
from mesh_compiler.graph_solver import solve_ir_graph
from mesh_compiler.placement_ir import (
    CollectiveKind as CK,
)
from mesh_compiler.placement_ir import (
    DeviceMesh,
    PlacementSpec,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
    type_check_graph,
)
from mesh_compiler.placement_ir import (
    OpAlgebraicKind as Op,
)
from mesh_compiler.vram_capacity import WorkloadRegime

MESH = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
DECODE = WorkloadRegime("decode", 128, 192)
VERIFY = WorkloadRegime("continued-prefill", 2048, 64, 32, 0.98)
LOSSLESS = QualityBudgetContract(max_total_kl=0)
H = TensorType(("B", 2048))


def op(name, kind, inputs, out=H, operands=None, **attrs):
    return TypedIRNode(
        name, kind, inputs, name, operands or (out,) * len(inputs), out, attrs=attrs
    )


def solve(
    graph,
    regime=DECODE,
    *,
    ipc=False,
    budget=MESH.vram_bytes_per_rank,
    quality=LOSSLESS,
    **kwargs,
):
    return solve_ir_graph(
        graph, MESH, regime, RuntimeCapabilityMatrix(ipc, **kwargs), quality, budget
    )


def indexed(result):
    return {n.name: n for n in result.lowered_graph.nodes}


def kinds(result):
    return [m.kind for path in result.edge_morphisms.values() for m in path]


def parallel_layer():
    heads = TensorType(("B", 16, 128))
    nodes = (
        op(
            "qkv",
            Op.CONTRACTION,
            ("x",),
            heads,
            (H,),
            weight_bytes=32 << 20,
            flops_per_token=40e6,
            output_feature_dim=1,
        ),
        op(
            "attention",
            Op.PAGED_ATTENTION,
            ("qkv",),
            heads,
            independent_kv=True,
            kv_bytes_per_token=4096,
        ),
        op(
            "o",
            Op.CONTRACTION,
            ("attention",),
            H,
            (heads,),
            input_contract_dim=1,
            weight_bytes=16 << 20,
            flops_per_token=40e6,
        ),
        op("norm", Op.ROW_REDUCE_NONLINEAR, ("o",)),
        op(
            "mlp_down",
            Op.CONTRACTION,
            ("norm",),
            weight_bytes=64 << 20,
            flops_per_token=160e6,
        ),
        op(
            "moe",
            Op.MOE_BLOCK,
            ("norm",),
            num_experts=64,
            top_k=4,
            weight_bytes=256 << 20,
            flops_per_token=160e6,
        ),
        op("sum", Op.RESIDUAL_ADD, ("mlp_down", "moe")),
        op("out", Op.ROW_REDUCE_NONLINEAR, ("sum",)),
        op("score", Op.CONTRACTION, ("out",), TensorType(("B", 1)), (H,)),
    )
    return TypedLayerGraph(
        "parallel", {"x": H}, tuple(replace(n, in_types=()) for n in nodes), ("score",)
    )


def test_parallel_layer_regime_and_transport_crossovers():
    g = parallel_layer()
    decode = solve(g)
    verify = solve(g, VERIFY)
    sparse = solve(g, ipc=True)
    d, v, s = map(indexed, (decode, verify, sparse))
    for name in ("qkv", "attention", "o", "mlp_down"):
        assert d[name].attrs["tp_axes"] == ("gpu",)
        assert not v[name].attrs["tp_axes"]
        assert not s[name].attrs["tp_axes"]
    assert d["moe"].attrs["ep_backend"] == "ag_rs_bf16"
    assert v["moe"].attrs["ep_backend"] == "none"
    assert s["moe"].attrs["ep_backend"] == "mesh_ipc_p2p"
    assert ("mlp_down", "moe") in sparse.concurrent_groups
    assert {CK.ALL_TO_ALL_DISPATCH, CK.ALL_TO_ALL_COMBINE} <= set(kinds(sparse))
    assert sparse.critical_path_ms < decode.critical_path_ms
    a, b = (s[k].attrs for k in ("mlp_down", "moe"))
    assert max(a["start_ms"], b["start_ms"]) < min(a["end_ms"], b["end_ms"])
    serialized = replace(
        g,
        nodes=tuple(
            replace(n, attrs={**n.attrs, "effects": EffectSpec(fence_scope="GLOBAL")})
            if n.name == "moe"
            else n
            for n in g.nodes
        ),
    )
    assert sparse.critical_path_ms < solve(serialized, ipc=True).critical_path_ms
    assert sparse.edge_morphisms == type_check_graph(sparse.lowered_graph, MESH)


def test_mixed_per_node_placement():
    nodes = (
        op("large", Op.CONTRACTION, ("x",), weight_bytes=512 << 20),
        op("middle", Op.ROW_REDUCE_NONLINEAR, ("large",)),
        op("tiny", Op.CONTRACTION, ("middle",), weight_bytes=1024),
        op(
            "bank",
            Op.MOE_BLOCK,
            ("middle",),
            num_experts=64,
            top_k=2,
            weight_bytes=1 << 30,
        ),
        op("join", Op.RESIDUAL_ADD, ("tiny", "bank")),
        op("output", Op.ROW_REDUCE_NONLINEAR, ("join",)),
        op("score", Op.CONTRACTION, ("output",), TensorType(("B", 1)), (H,)),
    )
    result = solve(
        TypedLayerGraph("hybrid", {"x": H}, nodes),
        replace(DECODE, batch_seqs=512),
        ipc=True,
    )
    n = indexed(result)
    assert n["large"].attrs["tp_axes"] == ("gpu",)
    assert not n["tiny"].attrs["tp_axes"]
    assert n["bank"].attrs["ep_axes"] == ("gpu",)
    assert 0 < result.pruned_states < result.search_states_explored


def test_partial_sum_crosses_linear_join_until_norm():
    odd = TensorType(("B", 255))
    g = TypedLayerGraph(
        "diamond",
        {"x": H},
        (
            op("a", Op.CONTRACTION, ("x",), odd, (H,), weight_bytes=64 << 20),
            op("b", Op.CONTRACTION, ("x",), odd, (H,), weight_bytes=64 << 20),
            op("add", Op.RESIDUAL_ADD, ("a", "b"), odd),
            op("norm", Op.ROW_REDUCE_NONLINEAR, ("add",), odd),
        ),
    )
    r = solve(g, WorkloadRegime("single", 1, 1))
    assert indexed(r)["add"].out_type.reduction.pending_axes == ("gpu",)
    assert not indexed(r)["norm"].in_types[0].reduction.is_partial
    assert kinds(r).count(CK.ALL_REDUCE) == 1
    assert "coalesce_linear_allreduce:add" in r.applied_bisim_rules
    assert any(w.rule.startswith("coalesce_linear_allreduce:add:") for w in r.witnesses)


def test_capacity_and_additive_quality_are_joint_constraints():
    x = TensorType(("B", 4, 64))
    g = TypedLayerGraph(
        "sparse-bank",
        {"ids": x},
        (
            op(
                "cache",
                Op.PAGED_ATTENTION,
                ("ids",),
                x,
                independent_kv=True,
                kv_bytes_per_token=1024,
            ),
            op(
                "codebook",
                Op.MOE_BLOCK,
                ("cache",),
                x,
                weight_bytes=100_000,
                workspace_bytes=47,
                num_experts=4,
                top_k=1,
            ),
        ),
    )
    regime = WorkloadRegime("one", 16, 1)
    r = solve(g, regime, budget=58_751)
    n = indexed(r)
    assert n["codebook"].attrs["ep_axes"] == ("gpu",)
    assert n["cache"].attrs["kv_codec"] == "bf16"
    assert r.total_kl == 0
    assert r.peak_vram_bytes == 50_000 + 47 + 17 * 512
    with pytest.raises(NoFeasiblePlanError):
        solve(g, regime, budget=r.peak_vram_bytes - 1)
    relaxed = solve(g, regime, quality=QualityBudgetContract(), budget=57_000)
    assert indexed(relaxed)["cache"].attrs["kv_codec"] != "bf16"
    assert 0 < relaxed.total_kl <= QualityBudgetContract().max_total_kl


@pytest.mark.parametrize("effects", [False, True])
def test_effect_precedence_changes_max_to_sum(effects):
    attrs = {"comm_group": "link"} if effects else {}
    g = TypedLayerGraph(
        "schedule",
        {"x": H},
        (
            op("left", Op.ROW_LOCAL_NONLINEAR, ("x",), launch_us=3000, **attrs),
            op("right", Op.ROW_LOCAL_NONLINEAR, ("x",), launch_us=5000, **attrs),
            op("join", Op.RESIDUAL_ADD, ("left", "right")),
        ),
    )
    r = solve(g)
    n = indexed(r)
    left, right, join = [n[k].attrs for k in ("left", "right", "join")]
    assert join["start_ms"] == max(left["end_ms"], right["end_ms"])
    assert right["start_ms"] == (left["end_ms"] if effects else 0)
    assert (("left", "right") in r.concurrent_groups) != effects
    assert r.critical_path_ms == pytest.approx(8 if effects else 5, abs=0.01)


def test_joint_strata_budget_and_forward_rewrite_witnesses():
    regime = WorkloadRegime("batch", 1024, 8)
    q = QualityBudgetContract(max_total_kl=0.001)
    x = TensorType(("B", 4, 64))
    layer = TypedLayerGraph(
        "cache-reader",
        {"x": x},
        (
            op(
                "attention",
                Op.PAGED_ATTENTION,
                ("x",),
                x,
                independent_kv=True,
                kv_bytes_per_token=1024,
            ),
        ),
    )
    r = solve((("reader", 2, layer),), regime, quality=q)
    attn = [n for n in r.lowered_graph.nodes if n.op_kind == Op.PAGED_ATTENTION]
    assert sorted(n.attrs["kv_codec"] for n in attn) == ["bf16", "sw_had6_v1"]
    assert r.total_kl == pytest.approx(0.001)
    assert any(
        rule.startswith("cancel_orthogonal_kv:") for rule in r.applied_bisim_rules
    )
    assert attn[1].attrs["start_ms"] >= attn[0].attrs["end_ms"]
    assert not r.concurrent_groups


def test_softcap_commutes_before_gather_and_shape_errors_fail_closed():
    local = replace(H, placement=PlacementSpec.shard(1, "gpu"))
    g = TypedLayerGraph(
        "softcap",
        {"x": local},
        (
            op("cap", Op.ROW_LOCAL_NONLINEAR, ("x",), elementwise_op="softcap"),
            op("norm", Op.ROW_REDUCE_NONLINEAR, ("cap",)),
        ),
    )
    r = solve(g)
    assert "commute_softcap_before_gather:cap" in r.applied_bisim_rules
    assert not r.edge_morphisms["x", "cap:in0"]
    assert r.edge_morphisms["cap", "norm:in0"][0].kind == CK.ALL_GATHER
    cap, norm = g.nodes
    bad = replace(norm, in_types=(TensorType(("B", 7)),))
    with pytest.raises(NoFeasiblePlanError):
        solve(replace(g, nodes=(cap, bad)))


@pytest.mark.parametrize("budget", [70_000, 200_000])
def test_pareto_labels_match_exhaustive_assignment_search(monkeypatch, budget):
    # Retain a fork with a live value, a shared mutable buffer, and a third
    # branch on the same communicator while the critical branch changes.
    x = TensorType(("B", 32))
    g = TypedLayerGraph(
        "frontier",
        {"x": x},
        (
            op(
                "a",
                Op.CONTRACTION,
                ("x",),
                x,
                weight_bytes=80_000,
                effects=EffectSpec(writes=("scratch",)),
            ),
            op("b", Op.CONTRACTION, ("x",), x, weight_bytes=40_000, comm_group="g"),
            op(
                "c",
                Op.ROW_LOCAL_NONLINEAR,
                ("a",),
                x,
                launch_us=7,
                effects=EffectSpec(reads=("scratch",)),
                comm_group="g",
            ),
            op("out", Op.RESIDUAL_ADD, ("b", "c"), x),
        ),
    )
    exact = solve(g, budget=budget)
    monkeypatch.setattr(graph_solver, "_dominates", lambda a, b: False)
    exhaustive = solve(g, budget=budget)
    assert (exact.critical_path_ms, exact.peak_vram_bytes, exact.total_kl) == (
        exhaustive.critical_path_ms,
        exhaustive.peak_vram_bytes,
        exhaustive.total_kl,
    )
    assert exact.search_states_explored < exhaustive.search_states_explored


def test_wire_kl_counts_dispatch_and_combine_separately():
    x = TensorType(("B", 8192), PlacementSpec.shard(0, "gpu"))
    g = TypedLayerGraph(
        "routing",
        {"x": x},
        (
            op(
                "bank",
                Op.MOE_BLOCK,
                ("x",),
                x,
                num_experts=32,
                top_k=2,
                weight_bytes=1 << 30,
            ),
        ),
    )
    kwargs = {"ipc": True, "budget": 900 << 20, "allow_experimental_wire_codecs": True}
    q = QualityBudgetContract()
    r = solve(g, quality=q, **kwargs)
    paths = [
        m for p in r.edge_morphisms.values() for m in p if m.kind != CK.LOCAL_SLICE
    ]
    assert [m.kind for m in paths] == [CK.ALL_TO_ALL_DISPATCH, CK.ALL_TO_ALL_COMBINE]
    wire = indexed(r)["bank"].wire_codec
    assert wire != "bf16" and all(m.wire_codec == wire for m in paths)
    assert r.total_kl == pytest.approx(
        2 * q.w_wire_comm * CODEC_DEFINITIONS[wire].kl_ref
    )
    exact = solve(g, **kwargs)
    assert exact.total_kl == 0
    assert all(m.wire_codec == "bf16" for p in exact.edge_morphisms.values() for m in p)


@pytest.mark.parametrize("dual_view", [False, True])
def test_kv_view_controls_codec_admission_and_basis_cancellation(dual_view):
    view = KVViewSpec(
        mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW if dual_view else KVViewMode.IDENTICAL,
        has_k_rope=dual_view,
    )
    x = TensorType(("B", 4, 64))
    g = TypedLayerGraph(
        "cache",
        {"q": x},
        (
            op(
                "read",
                Op.PAGED_ATTENTION,
                ("q",),
                x,
                kv_view=view,
                kv_bytes_per_token=512,
            ),
        ),
    )
    r = solve(
        g,
        WorkloadRegime("single", 1024, 1),
        budget=130_000,
        quality=QualityBudgetContract(min_global_kv_snr_db=31),
    )
    attrs = indexed(r)["read"].attrs
    assert attrs["kv_codec"] == "keqv_had6_v1"
    assert attrs.get("ortho_cancelled", False) != dual_view
