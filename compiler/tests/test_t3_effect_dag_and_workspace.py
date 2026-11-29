# SPDX-License-Identifier: Apache-2.0
"""T3 unit tests: Effect DAG, partial-order arena coloring, and CompiledOpPlan."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from mesh_compiler import algebra as mesh_algebra
from mesh_compiler.codec_registry import (
    ALG_C0_COMM,
    ALG_C1_LIFTED,
    ALG_C2_INTERVAL,
    CollectiveEffect,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    MemScope,
    NoFeasiblePlanError,
    NumericalProvenance,
    NumericsContract,
    ShardSpec,
    StorageCodec,
    WorkloadContract,
)
from mesh_compiler.compiled_plan import (
    ScopedWorkspaceOwner,
    ScopedWorkspacePlan,
    WorkspaceSlotSpec,
    build_compiled_op_plan,
)
from mesh_compiler.fx_cuda_sass import (
    PassPlanTransientArena,
    SasserCompileConfig,
    lift_fx_to_mesh_ir,
    lower_fx_graph_to_sm120_sass,
    run_sm120_ir_pipeline,
)
from mesh_compiler.numerics_ir import (
    MG_BUF_TRANSIENT,
    MG_DTYPE_BF16,
    MG_OP_ALLREDUCE,
    MG_OP_ATTN_SPLIT_MERGE,
    MG_OP_ELEMENTWISE,
    MG_OP_LINEAR,
    MG_OP_MOE_ROUTE_BUCKET,
    MG_OP_PARALLEL_FORK,
    MG_OP_PARALLEL_JOIN,
    MG_OP_WCODEC_LINEAR,
    IRNode,
    IRValue,
    MeshIRGraph,
)


def _tval(
    name: str,
    nbytes: int = 1024,
    *,
    scope: MemScope = MemScope.LOCAL_HBM,
) -> IRValue:
    return IRValue(
        name,
        (2, 256),
        MG_DTYPE_BF16,
        nbytes,
        buf_kind=MG_BUF_TRANSIENT,
        mem_scope=scope,
    )


def test_algebra_constants_and_alias_hazard_partial_order() -> None:
    assert ALG_C0_COMM == mesh_algebra.ALG_C0_COMM
    assert ALG_C1_LIFTED == mesh_algebra.ALG_C1_LIFTED
    assert ALG_C2_INTERVAL == mesh_algebra.ALG_C2_INTERVAL

    # Root-alias closure: w1 is an alias_of root_buf, r2 is an alias_of w1.
    # Node 0 writes w1, Node 1 reads r2 (RAW hazard through root_buf),
    # Node 2 is an unrelated read-only op -> independent of 0 and 1.
    vals = {
        "in_x": IRValue("in_x", (4, 64), MG_DTYPE_BF16, 512, is_persistent=True),
        "ind_in": IRValue("ind_in", (4, 64), MG_DTYPE_BF16, 512, is_persistent=True),
        "root_buf": _tval("root_buf", 512),
        "w1": IRValue("w1", (4, 64), MG_DTYPE_BF16, 512, alias_of="root_buf"),
        "r2": IRValue("r2", (4, 64), MG_DTYPE_BF16, 512, alias_of="w1"),
        "out_a": IRValue("out_a", (4, 64), MG_DTYPE_BF16, 512, is_persistent=True),
        "out_ind": IRValue("out_ind", (4, 64), MG_DTYPE_BF16, 512, is_persistent=True),
    }
    nodes = [
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["in_x"], ["w1"]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["r2"], ["out_a"]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["ind_in"], ["out_ind"]),
    ]
    g = MeshIRGraph(nodes=nodes, values=vals)
    preds = g.build_partial_order()
    assert 0 in preds[1]
    assert g.are_independent(0, 1) is False
    assert g.are_independent(0, 2) is True
    assert g.are_independent(1, 2) is True

    # Ordered collectives on the same group vs disjoint groups
    c_tp0 = CollectiveEffect(
        kind="allreduce",
        alg_class=ALG_C0_COMM,
        red_op=mesh_algebra.RED_SUM_BF16,
        group_ranks=(0, 1),
        group_name="tp",
    )
    c_tp1 = CollectiveEffect(
        kind="allreduce",
        alg_class=ALG_C0_COMM,
        red_op=mesh_algebra.RED_SUM_BF16,
        group_ranks=(0, 1),
        group_name="tp",
    )
    c_ep = CollectiveEffect(
        kind="allreduce",
        alg_class=ALG_C0_COMM,
        red_op=mesh_algebra.RED_SUM_BF16,
        group_ranks=(2, 3),
        group_name="ep",
    )
    g_coll = MeshIRGraph(
        nodes=[
            IRNode(
                MG_OP_ALLREDUCE,
                MG_DTYPE_BF16,
                ["in_x"],
                ["out_a"],
                effects=EffectSpec(collective=c_tp0),
            ),
            IRNode(
                MG_OP_ALLREDUCE,
                MG_DTYPE_BF16,
                ["ind_in"],
                ["out_ind"],
                effects=EffectSpec(collective=c_ep),
            ),
            IRNode(
                MG_OP_ALLREDUCE,
                MG_DTYPE_BF16,
                ["ind_in"],
                ["root_buf"],
                effects=EffectSpec(collective=c_tp1),
            ),
        ],
        values=vals,
    )
    g_coll.build_partial_order()
    assert g_coll.are_independent(0, 1) is True
    assert g_coll.are_independent(0, 2) is False


def test_parallel_fork_join_mlp_moe_arena_and_sequential_reuse() -> None:
    """Concurrent mlp || moe transients NEVER share slots; sequential DO."""
    m_rows, k_dim, n_dim = 2, 128, 128
    nb = m_rows * k_dim * 2
    wnb = n_dim * k_dim * 2
    vals = {
        "x_in": IRValue("x_in", (m_rows, k_dim), MG_DTYPE_BF16, nb, is_persistent=True),
        "w_pre": IRValue(
            "w_pre", (n_dim, k_dim), MG_DTYPE_BF16, wnb, is_persistent=True
        ),
        "w_mlp": IRValue(
            "w_mlp", (n_dim, k_dim), MG_DTYPE_BF16, wnb, is_persistent=True
        ),
        "w_moe": IRValue(
            "w_moe", (n_dim, k_dim), MG_DTYPE_BF16, wnb, is_persistent=True
        ),
        "t_pre": _tval("t_pre", nb),
        "h_fork_in": _tval("h_fork_in", nb),
        "t_mlp": _tval("t_mlp", nb),
        "y_mlp": _tval("y_mlp", nb),
        "t_moe": _tval("t_moe", nb),
        "y_moe": _tval("y_moe", nb),
        "t_post": _tval("t_post", nb),
        "y_out": IRValue(
            "y_out", (m_rows, k_dim), MG_DTYPE_BF16, nb, is_persistent=True
        ),
    }
    nodes = [
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x_in", "w_pre"], ["t_pre"]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["t_pre"], ["h_fork_in"]),
        IRNode(MG_OP_PARALLEL_FORK, MG_DTYPE_BF16, ["h_fork_in"], [], region_id=1),
        IRNode(
            MG_OP_LINEAR,
            MG_DTYPE_BF16,
            ["h_fork_in", "w_mlp"],
            ["t_mlp"],
            region_id=1,
            branch_id=1,
        ),
        IRNode(
            MG_OP_ELEMENTWISE,
            MG_DTYPE_BF16,
            ["t_mlp"],
            ["y_mlp"],
            region_id=1,
            branch_id=1,
        ),
        IRNode(
            MG_OP_MOE_ROUTE_BUCKET,
            MG_DTYPE_BF16,
            ["h_fork_in", "w_moe"],
            ["t_moe"],
            region_id=1,
            branch_id=2,
        ),
        IRNode(
            MG_OP_ELEMENTWISE,
            MG_DTYPE_BF16,
            ["t_moe"],
            ["y_moe"],
            region_id=1,
            branch_id=2,
        ),
        IRNode(
            MG_OP_PARALLEL_JOIN,
            MG_DTYPE_BF16,
            ["y_mlp", "y_moe"],
            ["t_post"],
            region_id=1,
        ),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["t_post"], ["y_out"]),
        IRNode(1004, MG_DTYPE_BF16, ["y_out"], [], attrs={"is_graph_output": True}),
    ]
    g = MeshIRGraph(nodes=nodes, values=vals)
    g.build_partial_order()

    assert g.are_independent(3, 5) is True
    assert g.are_independent(4, 5) is True
    assert g.are_independent(3, 6) is True
    assert g.are_independent(4, 6) is True
    assert g.are_independent(2, 3) is False
    assert g.are_independent(3, 7) is False
    assert g.are_independent(1, 3) is False

    assert g.is_co_reachable("t_mlp", "t_moe") is True
    assert g.is_co_reachable("t_pre", "t_mlp") is False
    assert g.is_co_reachable("t_mlp", "t_post") is False

    plan = PassPlanTransientArena().run(
        g, scope_id="test_fork_join", stream_key="stream0"
    )
    assert plan.value_to_slot["t_mlp"] != plan.value_to_slot["t_moe"]
    assert plan.value_to_slot["y_mlp"] != plan.value_to_slot["y_moe"]
    assert plan.value_to_slot["t_pre"] in (
        plan.value_to_slot["t_mlp"],
        plan.value_to_slot["t_moe"],
    )
    assert "x_in" in plan.escaped_values
    assert "y_out" in plan.escaped_values
    assert "y_out" not in plan.value_to_slot
    assert "x_in" not in plan.value_to_slot
    assert plan.workspace_plan is not None
    assert plan.workspace_plan.scope_id == "test_fork_join"
    plan.workspace_plan.validate(g)
    assert all(
        n.cert is not None and n.cert.workspace_scope_id == "test_fork_join"
        for n in g.nodes
    )


def test_p2p_visible_transient_death_extends_to_join_and_retire_fence() -> None:
    """P2P_VISIBLE death extends to Retire/JOIN, blocking premature reuse."""
    nb = 1024
    vals = {
        "x": IRValue("x", (2, 256), MG_DTYPE_BF16, nb, is_persistent=True),
        "p2p_buf": _tval("p2p_buf", nb, scope=MemScope.P2P_VISIBLE),
        "ar_res": _tval("ar_res", nb),
        "t_premature": _tval("t_premature", nb),
        "t_after": _tval("t_after", nb),
        "y_out": IRValue("y_out", (2, 256), MG_DTYPE_BF16, nb, is_persistent=True),
    }
    nodes = [
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x"], ["p2p_buf"]),
        IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, ["p2p_buf"], ["ar_res"]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["ar_res"], ["t_premature"]),
        IRNode(
            MG_OP_ELEMENTWISE,
            MG_DTYPE_BF16,
            ["t_premature"],
            ["t_premature"],
            effects=EffectSpec(
                reads=("t_premature",),
                writes=("t_premature",),
                fence_scope="P2P_RETIRE",
            ),
        ),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["t_premature"], ["t_after"]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["t_after"], ["y_out"]),
    ]
    g = MeshIRGraph(nodes=nodes, values=vals)
    g.build_partial_order()

    assert g.is_co_reachable("p2p_buf", "t_premature") is True
    assert g.is_co_reachable("p2p_buf", "t_after") is False

    plan = PassPlanTransientArena().run(g, scope_id="p2p_retire_scope")
    assert plan.value_to_slot["p2p_buf"] != plan.value_to_slot["t_premature"]
    assert plan.value_to_slot["p2p_buf"] == plan.value_to_slot["t_after"]

    vals_b = {
        "x": IRValue("x", (2, 256), MG_DTYPE_BF16, nb, is_persistent=True),
        "p2p_in_fork": _tval("p2p_in_fork", nb, scope=MemScope.P2P_VISIBLE),
        "local_mid": _tval("local_mid", nb),
        "before_join": _tval("before_join", nb),
        "joined": _tval("joined", nb),
        "post_join": _tval("post_join", nb),
        "y_out": IRValue("y_out", (2, 256), MG_DTYPE_BF16, nb, is_persistent=True),
    }
    nodes_b = [
        IRNode(MG_OP_PARALLEL_FORK, MG_DTYPE_BF16, ["x"], [], region_id=1),
        IRNode(
            MG_OP_LINEAR,
            MG_DTYPE_BF16,
            ["x"],
            ["p2p_in_fork"],
            region_id=1,
            branch_id=1,
        ),
        IRNode(
            MG_OP_ELEMENTWISE,
            MG_DTYPE_BF16,
            ["p2p_in_fork"],
            ["local_mid"],
            region_id=1,
            branch_id=1,
        ),
        IRNode(
            MG_OP_ELEMENTWISE,
            MG_DTYPE_BF16,
            ["local_mid"],
            ["before_join"],
            region_id=1,
            branch_id=1,
        ),
        IRNode(
            MG_OP_PARALLEL_JOIN,
            MG_DTYPE_BF16,
            ["before_join"],
            ["joined"],
            region_id=1,
        ),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["joined"], ["post_join"]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["post_join"], ["y_out"]),
    ]
    g_b = MeshIRGraph(nodes=nodes_b, values=vals_b)
    g_b.build_partial_order()
    assert g_b.is_co_reachable("p2p_in_fork", "before_join") is True
    assert g_b.is_co_reachable("p2p_in_fork", "post_join") is False


def test_compiled_op_plan_verify_fail_closed_and_digest_and_workspace_owner() -> None:
    vals = {
        "q": IRValue("q", (4, 128), MG_DTYPE_BF16, 1024, is_persistent=True),
        "seg_o": _tval("seg_o", 1024),
        "seg_m": _tval("seg_m", 1024),
        "out": IRValue("out", (4, 128), MG_DTYPE_BF16, 1024, is_persistent=True),
    }
    g = MeshIRGraph(
        nodes=[
            IRNode(
                MG_OP_ATTN_SPLIT_MERGE,
                MG_DTYPE_BF16,
                ["q"],
                ["seg_o"],
                numerics=NumericsContract.BOUNDED_ROUNDING,
            ),
            IRNode(
                MG_OP_ELEMENTWISE,
                MG_DTYPE_BF16,
                ["seg_o"],
                ["seg_m"],
                numerics=NumericsContract.BOUNDED_ROUNDING,
            ),
            IRNode(
                MG_OP_ELEMENTWISE,
                MG_DTYPE_BF16,
                ["seg_m"],
                ["out"],
                numerics=NumericsContract.BOUNDED_ROUNDING,
            ),
        ],
        values=vals,
    )
    ws_plan = ScopedWorkspacePlan(
        scope_id="attn_split_ws",
        stream_key="stream_main",
        capture_safe=True,
        total_bytes=2048,
        slots=(
            WorkspaceSlotSpec(0, 0, 1024, 256, ("seg_o",), MemScope.TRANSIENT_ARENA),
            WorkspaceSlotSpec(1, 1024, 1024, 256, ("seg_m",), MemScope.TRANSIENT_ARENA),
        ),
        escaped_values=("q", "out"),
    )
    witness = (
        EquivalenceWitness(
            kind="bounded_rounding",
            rule="online_softmax_splitk_fp32_accum",
            achieved_snr_db=32.4,
            eps_kl=0.0015,
            cast_points=("merge_epilogue_bf16",),
        ),
    )
    contract = WorkloadContract(
        numerics=NumericsContract.BOUNDED_ROUNDING,
        mandatory_features=("softcap", "cudagraph"),
    )
    plan = build_compiled_op_plan(
        "attn_keqv_had6",
        "sm120_rtx5090",
        contract,
        "sm120_tc_keqv_had6_wmma_q8_v1",
        g,
        ws_plan,
        witness,
        "sha256:plan_v1",
    )
    d1 = plan.plan_digest()
    assert len(d1) == 64
    assert d1 == plan.plan_digest()

    plan_diff_digest = replace(plan, digest="sha256:plan_v2")
    assert plan_diff_digest.plan_digest() != d1

    with pytest.raises(NoFeasiblePlanError, match="fp32_native"):
        replace(
            plan,
            contract=WorkloadContract(
                numerics=NumericsContract.BOUNDED_ROUNDING,
                mandatory_features=("fp32_native",),
            ),
        ).verify()

    with pytest.raises(NoFeasiblePlanError):
        replace(plan, target="m5_ultra").verify()
    with pytest.raises(NoFeasiblePlanError):
        replace(plan, profile_id="nonexistent_profile").verify()

    bad_overlap_ws = ScopedWorkspacePlan(
        scope_id="attn_split_ws",
        stream_key="stream_main",
        capture_safe=True,
        total_bytes=2048,
        slots=(
            WorkspaceSlotSpec(0, 0, 1024, 256, ("seg_o",), MemScope.TRANSIENT_ARENA),
            WorkspaceSlotSpec(1, 512, 1024, 256, ("seg_m",), MemScope.TRANSIENT_ARENA),
        ),
        escaped_values=("q", "out"),
    )
    with pytest.raises(NoFeasiblePlanError, match="Overlapping"):
        replace(plan, workspace_plan=bad_overlap_ws).verify()

    bad_esc_ws = ScopedWorkspacePlan(
        scope_id="attn_split_ws",
        stream_key="stream_main",
        capture_safe=True,
        total_bytes=1024,
        slots=(WorkspaceSlotSpec(0, 0, 1024, 256, ("out",), MemScope.TRANSIENT_ARENA),),
        escaped_values=("q", "out"),
    )
    with pytest.raises(NoFeasiblePlanError, match="Escaped"):
        replace(plan, workspace_plan=bad_esc_ws).verify()

    # Fail closed on invalid LoweringCertificate (barrier & missing retire)
    bad_cert = replace(plan.certificates[0], uniform_barrier_ok=False)
    with pytest.raises(NoFeasiblePlanError, match="uniform_barrier_ok"):
        replace(plan, certificates=(bad_cert, *plan.certificates[1:])).verify()

    bad_p2p_cert = replace(
        plan.certificates[0],
        p2p_sync_cert={"sync_mode": "device_monotonic_epoch", "retire_verified": False},
    )
    with pytest.raises(NoFeasiblePlanError, match="retire_verified"):
        replace(plan, certificates=(bad_p2p_cert, *plan.certificates[1:])).verify()

    # Fail closed on TRUTH_RELATIVE_REFINEMENT without true FP32 provenance
    w_ref_vals = {
        "w_downcast": IRValue(
            "w_downcast",
            (64, 64),
            MG_DTYPE_BF16,
            4096,
            is_persistent=True,
            domain=DataDomain.WEIGHT,
            provenance=NumericalProvenance("bf16", True, "dig1", "ev1"),
            shard=ShardSpec(
                tp_size=2, tp_rank=0, axis=-1, local_start=0, local_count=64
            ),
        ),
        "out": IRValue("out", (1, 64), MG_DTYPE_BF16, 128, is_persistent=True),
    }
    g_ref = MeshIRGraph(
        nodes=[
            IRNode(
                MG_OP_WCODEC_LINEAR,
                MG_DTYPE_BF16,
                ["w_downcast"],
                ["out"],
                u=[
                    1,
                    64,
                    64,
                    int(StorageCodec.NVFP4),
                    int(ExecCodomain.MPP_F16),
                    0,
                    0,
                    0,
                ],
                numerics=NumericsContract.TRUTH_RELATIVE_REFINEMENT,
            )
        ],
        values=w_ref_vals,
    )
    ws_empty = ScopedWorkspacePlan(
        "lm_head_ws", "main", True, 0, (), ("w_downcast", "out")
    )
    ref_witness = (
        EquivalenceWitness(
            kind="truth_relative_refinement",
            rule="fp32_subspace_refinement",
            achieved_snr_db=35.0,
            eps_kl=0.0001,
        ),
    )
    with pytest.raises(NoFeasiblePlanError, match="FP32 provenance"):
        build_compiled_op_plan(
            "lm_head_proj",
            "sm120_rtx5090",
            WorkloadContract(numerics=NumericsContract.TRUTH_RELATIVE_REFINEMENT),
            "sm120_tc_fwht64_nvfp4_f32_v1",
            g_ref,
            ws_empty,
            ref_witness,
        )

    w_ref_vals["w_downcast"] = replace(
        w_ref_vals["w_downcast"],
        provenance=NumericalProvenance("fp32", False, "dig_fp32", "ev_fp32"),
    )
    ok_ref_plan = build_compiled_op_plan(
        "lm_head_proj",
        "sm120_rtx5090",
        WorkloadContract(numerics=NumericsContract.TRUTH_RELATIVE_REFINEMENT),
        "sm120_tc_fwht64_nvfp4_f32_v1",
        g_ref,
        ws_empty,
        ref_witness,
    )
    assert len(ok_ref_plan.plan_digest()) == 64

    # ScopedWorkspaceOwner isolates per-(device, stream_key, scope_id) backing storage
    owner = ScopedWorkspaceOwner()
    b0 = owner.acquire_buffer(ws_plan, device="cpu", stream_key="stream_a")
    b1 = owner.acquire_buffer(ws_plan, device="cpu", stream_key="stream_b")
    assert b0.data_ptr() != b1.data_ptr()
    b0_again = owner.acquire_buffer(ws_plan, device="cpu", stream_key="stream_a")
    assert b0_again.data_ptr() == b0.data_ptr()
    views = owner.slot_views(ws_plan, device="cpu", stream_key="stream_a")
    assert set(views.keys()) == {0, 1}
    assert views[0].numel() == 1024 and views[1].numel() == 1024
    assert owner.release(stream_key="stream_a") == 1
    assert owner.release() == 1


def test_fx_lift_parallel_branch_and_sm120_pipeline() -> None:
    """FX graphs with parallel_fork / parallel_join lift cleanly into partial-order."""
    g = torch.fx.Graph()
    x = g.placeholder("x")
    w1 = g.placeholder("w1")
    w2 = g.placeholder("w2")
    x.meta["val"] = torch.empty((2, 128), dtype=torch.bfloat16)
    w1.meta["val"] = torch.empty((128, 128), dtype=torch.bfloat16)
    w2.meta["val"] = torch.empty((128, 128), dtype=torch.bfloat16)

    y1 = g.call_function(torch.nn.functional.linear, args=(x, w1))
    y1.meta["val"] = torch.empty((2, 128), dtype=torch.bfloat16)
    y2 = g.call_function(torch.nn.functional.linear, args=(y1, w2))
    y2.meta["val"] = torch.empty((2, 128), dtype=torch.bfloat16)
    g.output(y2)

    ir_graph, _ = lift_fx_to_mesh_ir(g)
    ir_graph, arena_plan = run_sm120_ir_pipeline(ir_graph, SasserCompileConfig())
    assert arena_plan.workspace_plan is not None
    assert y2.name in arena_plan.escaped_values
    assert all(n.cert is not None for n in ir_graph.nodes)

    rep = lower_fx_graph_to_sm120_sass(
        g, SasserCompileConfig(require_sm120_device=False)
    )
    assert rep.workspace_scope_id == "sm120_fx_arena"
    assert len(rep.certificates) == rep.ir_nodes
    g.lint()

    # Lift vllm::launch_parallel_branch / vllm::join_parallel_branch when available
    try:
        from vllm.model_executor.layers import parallel_branch as _pb  # noqa: F401
    except ImportError:
        return

    g_pb = torch.fx.Graph()
    px = g_pb.placeholder("x")
    pw = g_pb.placeholder("w")
    px.meta["val"] = torch.empty((2, 128), dtype=torch.bfloat16)
    pw.meta["val"] = torch.empty((128, 128), dtype=torch.bfloat16)
    h_aux = g_pb.call_function(
        torch.ops.vllm.launch_parallel_branch.default, args=(px, 0, 256)
    )
    h_aux.meta["val"] = torch.empty((2, 128), dtype=torch.bfloat16)
    h_main = g_pb.call_function(torch.nn.functional.linear, args=(px, pw))
    h_main.meta["val"] = torch.empty((2, 128), dtype=torch.bfloat16)
    joined = g_pb.call_function(
        torch.ops.vllm.join_parallel_branch.default, args=(h_main, h_aux, 256)
    )
    joined.meta["val"] = torch.empty((2, 128), dtype=torch.bfloat16)
    g_pb.output(joined)

    pb_ir, _ = lift_fx_to_mesh_ir(g_pb)
    pb_ir, pb_arena = run_sm120_ir_pipeline(pb_ir, SasserCompileConfig())
    kinds = [n.kind for n in pb_ir.nodes]
    assert MG_OP_PARALLEL_FORK in kinds
    assert MG_OP_PARALLEL_JOIN in kinds
    assert pb_arena.value_to_slot[h_aux.name] != pb_arena.value_to_slot[h_main.name]
