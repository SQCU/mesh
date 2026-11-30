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


def test_exclusive_engines_price_the_critical_path():
    def parallel(engine):
        return TypedLayerGraph(
            "overlap",
            {"x": H},
            (
                op(
                    "compute",
                    Op.ROW_LOCAL_NONLINEAR,
                    ("x",),
                    activation_bytes_per_token=0,
                    launch_us=300,
                    effects=EffectSpec(engine="gpu_nax"),
                ),
                op(
                    "transfer",
                    Op.ROW_LOCAL_NONLINEAR,
                    ("x",),
                    activation_bytes_per_token=0,
                    launch_us=500,
                    effects=EffectSpec(engine=engine),
                ),
            ),
        )

    overlap = solve(parallel("tb5_rdma"))
    serial = solve(parallel("gpu_nax"))
    assert overlap.concurrent_groups == (("compute", "transfer"),)
    assert overlap.critical_path_ms == pytest.approx(0.5)
    assert not serial.concurrent_groups
    assert serial.critical_path_ms == pytest.approx(0.8)


@pytest.mark.parametrize(
    "nodes,link_gbs,wire",
    [(2, 29.5, "had_int8"), (2, 16.0, "had_int6_pk"), (5, None, None)],
)
def test_metal_bucketed_attention_transport_and_push_adapter(nodes, link_gbs, wire):
    from mesh_compiler.push_mode_solver import (
        LayerAttnSpec,
        attention_layer_graph,
        solve_bucket_push_plan,
        solve_bucket_push_plan_via_graph_solver,
    )
    from mesh_compiler.topology import TopologyGraph

    mesh = (
        DeviceMesh.from_topology(TopologyGraph.cluster_5node(), shares=(3, 3, 2, 2, 1))
        if nodes == 5
        else DeviceMesh.m5_ultra_cluster(nodes, link_gbs=link_gbs)
    )
    spec = LayerAttnSpec(0, 1280, 10, 5, 128, weight_bytes_per_param=0.5625)
    g = attention_layer_graph(spec)
    t = g.input_types["hidden"]
    sh = replace(t, placement=PlacementSpec.shard(0, "node"))
    g = replace(
        g,
        nodes=(
            *g.nodes,
            op(
                "dense_mlp",
                Op.CONTRACTION,
                ("projected",),
                sh,
                (t,),
                flops_per_token=80e6,
            ),
            op(
                "moe_rdma",
                Op.MOE_BLOCK,
                ("projected",),
                sh,
                (t,),
                weight_bytes=1 << 30,
                num_experts=100,
                top_k=4,
                flops_per_token=180e6,
            ),
            op("join", Op.RESIDUAL_ADD, ("dense_mlp", "moe_rdma"), sh),
        ),
        outputs=("join",),
    )
    decode = WorkloadRegime("decode", 128, 1)
    prefill = WorkloadRegime("prefill", 8192, 1, 1024)
    caps = RuntimeCapabilityMatrix(allow_metal_rdma_ep=True)
    solution = graph_solver.solve_bucketed_ir_graph(
        g, mesh, (decode, prefill), capabilities=caps, vram_budget_bytes=900 << 20
    )
    assert solution.resident_ep_axes == ("node",)
    for regime, one_push in [(decode, True), (prefill, False)]:
        result = solution.buckets[regime.name]
        assert (not indexed(result)["attention.0"].attrs["tp_axes"]) == one_push
        assert type_check_graph(result.lowered_graph, mesh) == result.edge_morphisms
        args = {
            "world_size": mesh.world_size,
            "M": regime.query_tokens_per_seq,
            "seq_len": regime.ctx_len,
            "tp_splits": mesh.rank_shares,
        }
        adapter = solve_bucket_push_plan_via_graph_solver(
            [spec], topology=mesh.topology, **args
        )
        legacy = solve_bucket_push_plan(regime.name, [spec], **args)
        assert adapter.layer_1push == legacy.layer_1push == (one_push,)
        assert adapter.total_piecewise_us == min(
            adapter.total_1push_us, adapter.total_2push_us
        )
    large = solution.buckets["prefill"]
    moe = indexed(large)["moe_rdma"]
    if wire is None:
        # The sparse backend implements EP2 and EP4. Five-way expert ownership
        # uses the generic BF16 collective over the five-node link map.
        assert moe.attrs["ep_backend"] == "ag_rs_bf16"
        return
    assert moe.attrs["ep_backend"] == "metal_rdma_ep"
    # At 29.5 GB/s HAD8's faster encoder wins. On the slower TB5 link the
    # 6-bit payload saves enough wire time to cover the slower encoder.
    assert moe.wire_codec == wire
    assert moe.attrs["effects"].engine == "tb5_rdma"
    assert indexed(large)["dense_mlp"].attrs["effects"].engine == "gpu_nax"
    assert ("dense_mlp", "moe_rdma") in large.concurrent_groups
    routed = [
        m.wire_codec
        for p in large.edge_morphisms.values()
        for m in p
        if m.kind in (CK.ALL_TO_ALL_DISPATCH, CK.ALL_TO_ALL_COMBINE)
    ]
    assert routed == [moe.wire_codec] * 2
    assert large.total_kl == pytest.approx(
        2
        * QualityBudgetContract().w_wire_comm
        * CODEC_DEFINITIONS[moe.wire_codec].kl_ref
    )
    for capability in (
        RuntimeCapabilityMatrix(),
        replace(caps, metal_wire_codecs=("bf16",)),
    ):
        other = solve_ir_graph(
            g,
            mesh,
            prefill,
            capability,
            QualityBudgetContract(),
            900 << 20,
            resident_ep_axes=("node",),
        )
        bank = indexed(other)["moe_rdma"]
        assert bank.wire_codec == "bf16"
        if not capability.allow_metal_rdma_ep:
            assert bank.attrs["ep_backend"] != "metal_rdma_ep"
        assert large.critical_path_ms < other.critical_path_ms


def test_sm120_buckets_use_slices_of_one_dense_replica_and_resident_experts():
    from mesh_compiler.vram_capacity import ModelWeightSpec

    w = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    h = TensorType(("B", 2816))
    up = w.dense_attn_mlp_bytes // 2
    g = TypedLayerGraph(
        "dense-experts",
        {"x": h},
        (
            op(
                "up",
                Op.CONTRACTION,
                ("x",),
                h,
                weight_bytes=up,
                flops_per_token=2.2e9,
                peak_tflops=200,
            ),
            op(
                "down",
                Op.CONTRACTION,
                ("up",),
                h,
                weight_bytes=w.dense_attn_mlp_bytes - up,
                flops_per_token=2.2e9,
                peak_tflops=200,
            ),
            op("norm", Op.ROW_REDUCE_NONLINEAR, ("down",), h),
            op(
                "bank",
                Op.MOE_BLOCK,
                ("norm",),
                h,
                weight_bytes=w.expert_moe_bytes,
                num_experts=128,
                top_k=8,
                flops_per_token=4e9,
                peak_tflops=200,
            ),
            op(
                "score",
                Op.CONTRACTION,
                ("bank",),
                TensorType(("B", 1)),
                (h,),
                flops_per_token=5e7,
            ),
        ),
    )
    regimes = (WorkloadRegime("single", 128, 1), WorkloadRegime("batch", 128, 64))
    caps = RuntimeCapabilityMatrix(allow_mesh_ipc_p2p=True, allow_metal_rdma_ep=True)
    sol = graph_solver.solve_bucketed_ir_graph(
        g, MESH, regimes, capabilities=caps, vram_budget_bytes=10 << 30
    )
    assert sol.resident_ep_axes == ("gpu",)
    expected = w.dense_attn_mlp_bytes + (w.expert_moe_bytes + 1) // 2
    assert sol.resident_weight_bytes == expected
    for name, r in sol.buckets.items():
        nodes = indexed(r)
        assert nodes["bank"].attrs["ep_axes"] == ("gpu",)
        assert (
            sum(nodes[n].attrs["resident_weight_bytes"] for n in ("up", "down", "bank"))
            == expected
        )
        for dense in ("up", "down"):
            assert nodes[dense].attrs["tp_axes" if name == "single" else "dp_axes"] == (
                "gpu",
            )
        if name == "single":
            assert nodes["bank"].attrs["ep_backend"] == "ag_rs_bf16"
            assert r.peak_vram_bytes == expected
        else:
            assert nodes["bank"].attrs["ep_backend"] == "mesh_ipc_p2p"
            assert {CK.ALL_TO_ALL_DISPATCH, CK.ALL_TO_ALL_COMBINE} <= set(kinds(r))
            assert expected < r.peak_vram_bytes == sol.peak_vram_bytes
    with pytest.raises(NoFeasiblePlanError):
        graph_solver.solve_bucketed_ir_graph(
            g, MESH, regimes, capabilities=caps, vram_budget_bytes=expected - 1
        )


@pytest.mark.parametrize(
    "kind,attrs,us",
    [
        (Op.CONTRACTION, {"flops_per_token": 90e6}, 1),
        (Op.CONTRACTION, {"flops_per_token": 22e6, "weight_codec": "nvfp4"}, 1),
        (Op.PAGED_ATTENTION, {"flops_per_token": 14e6}, 1),
        (Op.CONTRACTION, {"weight_bytes": 494_000}, 1),
    ],
)
def test_m5_roofline_prices_compute_sdpa_and_weight_reads(kind, attrs, us):
    mesh = DeviceMesh.m5_ultra_cluster(1)
    g = TypedLayerGraph(
        "kernel",
        {"x": H},
        (op("kernel", kind, ("x",), activation_bytes_per_token=0, **attrs),),
    )
    sol = solve_ir_graph(
        g,
        mesh,
        WorkloadRegime("one", 1, 1),
        RuntimeCapabilityMatrix(),
        LOSSLESS,
        1 << 30,
    )
    assert sol.critical_path_ms * 1000 == pytest.approx(us)


def test_heterogeneous_straggler_controls_tp_work_and_resident_allocation():
    from mesh_compiler.topology import TopologyGraph

    topo = TopologyGraph.cluster_5node()
    shards = TensorType(("B", 1000), PlacementSpec.shard(1, "node"))
    g = TypedLayerGraph(
        "linear",
        {"x": H},
        (
            op(
                "linear",
                Op.CONTRACTION,
                ("x",),
                shards,
                (H,),
                weight_bytes=99_000,
                flops_per_token=90e9,
                activation_bytes_per_token=0,
            ),
        ),
    )
    for shares, expected in [(None, 1 / 5), ((4, 3, 2, 1, 1), 4 / 11)]:
        mesh = DeviceMesh.from_topology(topo, shares=shares)
        result = solve_ir_graph(
            g,
            mesh,
            WorkloadRegime("single", 1, 1),
            RuntimeCapabilityMatrix(),
            LOSSLESS,
            1 << 30,
        )
        assert result.critical_path_ms == pytest.approx(expected)
        assert result.peak_vram_bytes == round(99_000 * expected)


def test_bucket_peak_capacity_must_include_the_largest_kv_history():
    mesh = DeviceMesh.m5_ultra_cluster(1)
    g = TypedLayerGraph(
        "cache",
        {"x": H},
        (
            op(
                "attention",
                Op.PAGED_ATTENTION,
                ("x",),
                kv_bytes_per_token=256,
                weight_bytes=512,
            ),
        ),
    )
    short = WorkloadRegime("short", 16, 1)
    long = WorkloadRegime("long", 1024, 1)
    solve = graph_solver.solve_bucketed_ir_graph
    sol = solve(
        g, mesh, (short, long), quality_contract=LOSSLESS, vram_budget_bytes=1 << 20
    )
    assert sol.resident_weight_bytes == 512
    budget = sol.peak_vram_bytes - 1
    assert sol.buckets["short"].peak_vram_bytes < budget
    assert sol.buckets["long"].peak_vram_bytes == 512 + 1025 * 256
    with pytest.raises(NoFeasiblePlanError):
        solve(
            g, mesh, (short, long), quality_contract=LOSSLESS, vram_budget_bytes=budget
        )


def test_symmetric_dispatch_combine_codecs_and_nvfp4_commutation():
    x = TensorType(("B", 2816), PlacementSpec.shard(0, "gpu"))
    # 1. NVFP4 MoE with regime_accepts_nvfp4=True commutes dispatch to nvfp4_wire_v1
    #    (0.5625 B/elem, 3.556x, 0 extra KL) even under LOSSLESS quality budget!
    g_nvfp4 = TypedLayerGraph(
        "moe_nvfp4",
        {"x": x},
        (
            op(
                "moe",
                Op.MOE_BLOCK,
                ("x",),
                x,
                num_experts=128,
                top_k=8,
                weight_bytes=1 << 30,
                input_quant_dtype="nvfp4",
                regime_accepts_nvfp4=True,
            ),
        ),
    )
    g_bf16 = TypedLayerGraph(
        "moe_bf16",
        {"x": x},
        (
            op(
                "moe",
                Op.MOE_BLOCK,
                ("x",),
                x,
                num_experts=128,
                top_k=8,
                weight_bytes=1 << 30,
                input_quant_dtype="nvfp4",
                regime_accepts_nvfp4=False,
            ),
        ),
    )
    big = WorkloadRegime("large", 128, 256)
    r_nv = solve(g_nvfp4, big, ipc=True, budget=900 << 20, quality=LOSSLESS)
    r_bf = solve(g_bf16, big, ipc=True, budget=900 << 20, quality=LOSSLESS)

    disp_nv = [
        m
        for p in r_nv.edge_morphisms.values()
        for m in p
        if m.kind == CK.ALL_TO_ALL_DISPATCH
    ]
    comb_nv = [
        m
        for p in r_nv.edge_morphisms.values()
        for m in p
        if m.kind == CK.ALL_TO_ALL_COMBINE
    ]
    assert len(disp_nv) == 1 and disp_nv[0].wire_codec == "nvfp4_wire_v1"
    assert len(comb_nv) == 1 and comb_nv[0].wire_codec == "bf16"
    assert r_nv.total_kl == 0.0
    assert "commute_quant_before_dispatch:moe" in r_nv.applied_bisim_rules
    assert r_nv.critical_path_ms < r_bf.critical_path_ms
    assert indexed(r_nv)["moe"].attrs["quant_commuted_before_dispatch"] is True
    assert indexed(r_nv)["moe"].attrs["dispatch_bytes_per_elem"] == pytest.approx(
        0.5625
    )

    # Fail-closed W4A16 BF16 refuses nvfp4_wire_v1 on dispatch
    disp_bf = [
        m
        for p in r_bf.edge_morphisms.values()
        for m in p
        if m.kind == CK.ALL_TO_ALL_DISPATCH
    ]
    assert len(disp_bf) == 1 and disp_bf[0].wire_codec == "bf16"
    assert not indexed(r_bf)["moe"].attrs.get("quant_commuted_before_dispatch", False)

    # 2. With experimental wire codecs + quality budget, dispatch uses nvfp4_wire_v1
    #    while combine selects compressed wire codec (e.g. had_int6 / router_subspace)
    r_nv_comp = solve(
        g_nvfp4,
        big,
        ipc=True,
        budget=900 << 20,
        quality=QualityBudgetContract(),
        allow_experimental_wire_codecs=True,
    )
    disp_c = [
        m
        for p in r_nv_comp.edge_morphisms.values()
        for m in p
        if m.kind == CK.ALL_TO_ALL_DISPATCH
    ]
    comb_c = [
        m
        for p in r_nv_comp.edge_morphisms.values()
        for m in p
        if m.kind == CK.ALL_TO_ALL_COMBINE
    ]
    assert disp_c[0].wire_codec == "nvfp4_wire_v1"
    assert comb_c[0].wire_codec != "bf16"
    assert r_nv_comp.critical_path_ms < r_nv.critical_path_ms

    # 3. Bucketed crossover via nvfp4_dispatch_min_m_post=96:
    #    small bucket (BS=32 <= 96) stays BF16; large bucket (BS=256 > 96) commutes!
    g_bucket = TypedLayerGraph(
        "moe_bucket",
        {"x": x},
        (
            op(
                "moe",
                Op.MOE_BLOCK,
                ("x",),
                x,
                num_experts=128,
                top_k=8,
                weight_bytes=1 << 30,
                input_quant_dtype="nvfp4",
                nvfp4_dispatch_min_m_post=96,
            ),
        ),
    )
    sol = graph_solver.solve_bucketed_ir_graph(
        g_bucket,
        MESH,
        (WorkloadRegime("small", 128, 32), WorkloadRegime("large", 128, 256)),
        capabilities=RuntimeCapabilityMatrix(allow_mesh_ipc_p2p=True),
        quality_contract=LOSSLESS,
        vram_budget_bytes=900 << 20,
    )
    small_disp = [
        m
        for p in sol.buckets["small"].edge_morphisms.values()
        for m in p
        if m.kind == CK.ALL_TO_ALL_DISPATCH
    ]
    large_disp = [
        m
        for p in sol.buckets["large"].edge_morphisms.values()
        for m in p
        if m.kind == CK.ALL_TO_ALL_DISPATCH
    ]
    assert small_disp[0].wire_codec == "bf16"
    assert large_disp[0].wire_codec == "nvfp4_wire_v1"

    # 4. Verify codec byte-per-elem ratios across nvfp4_wire_v1, had_int6_wire_v1,
    #    had_int8_wire_v1, and bf16.
    assert CODEC_DEFINITIONS["nvfp4_wire_v1"].avg_bpe_payload / 8.0 == pytest.approx(
        0.5625
    )
    assert CODEC_DEFINITIONS["had_int6_wire_v1"].avg_bpe_payload / 8.0 == pytest.approx(
        0.8125
    )
    assert CODEC_DEFINITIONS["had_int8_wire_v1"].avg_bpe_payload / 8.0 == pytest.approx(
        1.0625
    )
    assert CODEC_DEFINITIONS["bf16"].avg_bpe_payload / 8.0 == pytest.approx(2.0)
