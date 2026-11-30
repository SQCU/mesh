# SPDX-License-Identifier: Apache-2.0
"""Unit tests for P4: Stratified Tier-1 weak_bisim Rewrite Engine."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mesh_compiler.algebra import RED_MAX_F32
from mesh_compiler.bisim_rewrites import run_weak_bisim_rewrites
from mesh_compiler.codec_registry import KVViewMode, KVViewSpec
from mesh_compiler.placement_ir import (
    CollectiveKind,
    DeviceMesh,
    OpAlgebraicKind,
    PlacementSpec,
    ReductionState,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
    type_check_graph,
)


def test_p4_coalesce_linear_allreduce_cuts_2_ars_to_1_and_respects_nonlinear() -> None:
    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
    p_sum = TensorType(("B", 2816), reduction=ReductionState.partial_sum("gpu"))
    concrete = TensorType(("B", 2816), reduction=ReductionState.concrete())

    # Before rewrite: both branches reduce before RESIDUAL_ADD -> 2 AllReduces!
    g = TypedLayerGraph(
        name="two_branch_tp2",
        input_types={"mlp_p": p_sum, "moe_p": p_sum},
        nodes=(
            TypedIRNode(
                name="res_add",
                op_kind=OpAlgebraicKind.RESIDUAL_ADD,
                inputs=("mlp_p", "moe_p"),
                output="summed",
                in_types=(concrete, concrete),
                out_type=concrete,
            ),
            TypedIRNode(
                name="post_rms",
                op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
                inputs=("summed",),
                output="out",
                in_types=(concrete,),
                out_type=concrete,
            ),
        ),
    )
    before_edges = type_check_graph(g, mesh)
    before_ars = sum(
        1
        for ms in before_edges.values()
        for m in ms
        if m.kind == CollectiveKind.ALL_REDUCE
    )
    assert before_ars == 2

    res = run_weak_bisim_rewrites(g, mesh)
    after_ars = sum(
        1
        for ms in res.edge_morphisms.values()
        for m in ms
        if m.kind == CollectiveKind.ALL_REDUCE
    )
    assert after_ars == 1, f"Expected 2->1 AR coalescing, got {after_ars}"
    assert any("coalesce_linear_allreduce:res_add" in r for r in res.applied_rules)
    assert all(w.kind == "weak_bisim" and w.eps_kl == 0.0 for w in res.witnesses)
    # The single AR must now sit strictly on ("summed", "post_rms:in0")!
    assert res.edge_morphisms[("mlp_p", "res_add:in0")] == ()
    assert res.edge_morphisms[("moe_p", "res_add:in1")] == ()
    assert (
        res.edge_morphisms[("summed", "post_rms:in0")][0].kind
        == CollectiveKind.ALL_REDUCE
    )


def test_p4_orthogonal_cancel_and_softcap_commute_and_c1_lifted_unification() -> None:
    mesh = DeviceMesh.rtx5090_cluster(nodes=2, gpus_per_node=2)
    rep = TensorType(("B", 2816))
    sharded_vocab = TensorType(("B", 262144), placement=PlacementSpec.shard(1, "gpu"))
    rep_vocab = TensorType(("B", 262144))

    # 1. Sliding sw_had6 (independent KV, FWHT64) MUST get ortho_cancelled=True!
    # 2. Global keqv_bs46 (SHARED_PAYLOAD_DUAL_VIEW, RoPE on K!=V) MUST NOT cancel K!=V!
    # 3. CP attention Partial(C1_LIFTED) MUST get unified_c1_lifted_tree=True!
    # 4. SoftCap after sharded lm_head MUST commute before AllGather!
    g = TypedLayerGraph(
        name="all_bisim_rules",
        input_types={"x": rep, "logits_shard": sharded_vocab},
        nodes=(
            TypedIRNode(
                name="sw_attn",
                op_kind=OpAlgebraicKind.PAGED_ATTENTION,
                inputs=("x",),
                output="sw_o",
                in_types=(rep,),
                out_type=TensorType(("B", 8, 256)),
                attrs={"kv_codec": "sw_had6_v1", "independent_kv": True},
            ),
            TypedIRNode(
                name="gl_attn_cp",
                op_kind=OpAlgebraicKind.PAGED_ATTENTION,
                inputs=("x",),
                output="gl_o",
                in_types=(rep,),
                out_type=TensorType(
                    ("B", 16, 512),
                    reduction=ReductionState.partial_online_softmax("gpu"),
                    kv_view=KVViewSpec(
                        mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW,
                        has_k_norm=True,
                        has_k_rope=True,
                    ),
                ),
                attrs={"kv_codec": "keqv_bs46_v1"},
            ),
            TypedIRNode(
                name="gl_o_proj",
                op_kind=OpAlgebraicKind.CONTRACTION,
                inputs=("gl_o",),
                output="gl_h",
                in_types=(
                    TensorType(
                        ("B", 16, 512),
                        reduction=ReductionState.concrete(),
                        kv_view=KVViewSpec(
                            mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW,
                            has_k_norm=True,
                            has_k_rope=True,
                        ),
                    ),
                ),
                out_type=rep,
            ),
            TypedIRNode(
                name="lm_softcap",
                op_kind=OpAlgebraicKind.ROW_LOCAL_NONLINEAR,
                inputs=("logits_shard",),
                output="capped",
                in_types=(rep_vocab,),
                out_type=rep_vocab,
                attrs={"elementwise_op": "softcap"},
            ),
            TypedIRNode(
                name="softmax_sample",
                op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
                inputs=("capped",),
                output="probs",
                in_types=(rep_vocab,),
                out_type=rep_vocab,
            ),
        ),
    )
    res = run_weak_bisim_rewrites(g, mesh)
    nodes_by_name = {n.name: n for n in res.graph.nodes}

    assert nodes_by_name["sw_attn"].attrs.get("ortho_cancelled") is True
    assert nodes_by_name["sw_attn"].attrs.get("per_token_inv_fwht") is False
    # Global dual-view K!=V MUST NOT have ortho_cancelled set
    assert not nodes_by_name["gl_attn_cp"].attrs.get("ortho_cancelled", False)
    # Global CP attention MUST have unified C1_LIFTED merge tree
    assert nodes_by_name["gl_attn_cp"].attrs.get("unified_c1_lifted_tree") is True
    assert nodes_by_name["gl_attn_cp"].attrs.get("merge_levels") == (
        "sm_split_k",
        "gpu",
    )
    # SoftCap MUST commute onto sharded vocab -> 0 AllGather BEFORE softcap, 1 AFTER!
    assert nodes_by_name["lm_softcap"].attrs.get("commuted_before_gather") is True
    assert res.edge_morphisms[("logits_shard", "lm_softcap:in0")] == ()
    assert (
        res.edge_morphisms[("capped", "softmax_sample:in0")][0].kind
        == CollectiveKind.ALL_GATHER
    )
    assert len(res.witnesses) == 3


@pytest.mark.parametrize("concrete_index", [None, 0, 1])
def test_residual_rank_zero_and_terminal_contract(concrete_index):
    mesh = DeviceMesh.rtx5090_cluster(nodes=1)
    t = TensorType((4,))
    partial = replace(t, reduction=ReductionState.partial_sum("gpu"))
    inputs = {"a": partial, "b": partial}
    if concrete_index is not None:
        inputs[("a", "b")[concrete_index]] = t
    add = TypedIRNode("add", OpAlgebraicKind.RESIDUAL_ADD, ("a", "b"), "s", (t, t), t)
    norm = TypedIRNode(
        "norm", OpAlgebraicKind.ROW_REDUCE_NONLINEAR, ("s",), "out", (t,), t
    )
    g = TypedLayerGraph("residual", inputs, (add, norm))
    rw = run_weak_bisim_rewrites(g, mesh)
    assert rw.edge_morphisms["s", "norm:in0"][0].kind == CollectiveKind.ALL_REDUCE
    injections = [
        n for n in rw.graph.nodes if n.op_kind == OpAlgebraicKind.RANK_ZERO_INJECT
    ]
    if concrete_index is None:
        assert not injections
    else:
        (inject,) = injections
        assert inject.inputs == (("a", "b")[concrete_index],)
        assert inject.attrs["axes"] == ("gpu",)
        assert rw.graph.nodes[-2].inputs[concrete_index] == inject.output
    for terminal in (replace(g, nodes=(add,)), replace(g, outputs=("s", "out"))):
        assert run_weak_bisim_rewrites(terminal, mesh).graph == terminal

    maximum = replace(t, reduction=replace(partial.reduction, red_op=RED_MAX_F32))
    max_graph = replace(g, input_types={"a": maximum, "b": maximum})
    result = run_weak_bisim_rewrites(max_graph, mesh)
    assert result.graph == max_graph
    assert not result.witnesses
    assert all(
        ms[0].red_op == RED_MAX_F32 for ms in result.edge_morphisms.values() if ms
    )


def test_no_implicit_kv_proof_or_terminal_softcap_commutation():
    mesh = DeviceMesh.rtx5090_cluster(nodes=1)
    t = TensorType((4,))
    attn = TypedIRNode(
        "attention",
        OpAlgebraicKind.PAGED_ATTENTION,
        ("x",),
        "o",
        (t,),
        t,
        attrs={"kv_codec": "sw_had6_v1"},
    )
    logits = replace(t, placement=PlacementSpec.shard(0, "gpu"))
    cap = TypedIRNode(
        "cap",
        OpAlgebraicKind.ROW_LOCAL_NONLINEAR,
        ("logits",),
        "y",
        (t,),
        t,
        attrs={"elementwise_op": "softcap"},
    )
    g = TypedLayerGraph("terminal", {"x": t, "logits": logits}, (attn, cap))
    result = run_weak_bisim_rewrites(g, mesh)
    assert result.graph == g and not result.witnesses
    assert (
        result.edge_morphisms["logits", "cap:in0"][0].kind == CollectiveKind.ALL_GATHER
    )


def test_p4_commute_quant_before_dispatch_positive_and_fail_closed() -> None:
    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
    dp_in = TensorType(("B", 2816), placement=PlacementSpec.shard(0, "gpu"))
    routed = TensorType(("B", 2816), placement=PlacementSpec.shard("expert", "gpu"))

    # 1. Positive NVFP4 commutation across EP dispatch (W4A4 MPP_FP4 regime)
    moe_ok = TypedIRNode(
        name="moe_w4a4",
        op_kind=OpAlgebraicKind.MOE_BLOCK,
        inputs=("x",),
        output="y",
        in_types=(routed,),
        out_type=routed,
        attrs={"input_quant_dtype": "nvfp4", "regime_accepts_nvfp4": True},
    )
    res = run_weak_bisim_rewrites(
        TypedLayerGraph("moe_commute", {"x": dp_in}, (moe_ok,)), mesh
    )
    rewritten = res.graph.nodes[0]
    assert rewritten.attrs["quant_commuted_before_dispatch"] is True
    assert rewritten.attrs["dispatch_wire_codec"] == "nvfp4_wire_v1"
    assert rewritten.attrs["dispatch_bytes_per_elem"] == pytest.approx(0.5625)
    assert rewritten.attrs["post_dispatch_quant_eliminated"] is True
    assert rewritten.wire_codec == "nvfp4_wire_v1"
    assert res.applied_rules == ("commute_quant_before_dispatch:moe_w4a4",)
    assert len(res.witnesses) == 1
    w = res.witnesses[0]
    assert w.kind == "weak_bisim"
    assert w.rule == "commute_quant_before_dispatch:moe_w4a4:nvfp4"
    assert w.achieved_snr_db == 60.0
    assert w.eps_kl == 0.0
    assert w.cast_points == ("moe_w4a4.pre_dispatch_nvfp4_quant",)
    disp_morphs = res.edge_morphisms[("x", "moe_w4a4:in0")]
    assert len(disp_morphs) == 1
    assert disp_morphs[0].kind == CollectiveKind.ALL_TO_ALL_DISPATCH
    assert disp_morphs[0].wire_codec == "nvfp4_wire_v1"
    assert disp_morphs[0].wire_ratio() == pytest.approx(0.5625 / 2.0)

    # Fixed-point idempotency: running a second time emits 0 new witnesses
    res2 = run_weak_bisim_rewrites(res.graph, mesh)
    assert res2.graph == res.graph
    assert res2.witnesses == ()

    # 2. Fail-closed: W4A16 BF16 regime (regime_accepts_nvfp4=False) NEVER commutes
    moe_bf16 = TypedIRNode(
        name="moe_w4a16",
        op_kind=OpAlgebraicKind.MOE_BLOCK,
        inputs=("x",),
        output="y",
        in_types=(routed,),
        out_type=routed,
        attrs={"input_quant_dtype": "nvfp4", "regime_accepts_nvfp4": False},
    )
    res_bf16 = run_weak_bisim_rewrites(
        TypedLayerGraph("moe_bf16", {"x": dp_in}, (moe_bf16,)), mesh
    )
    assert not res_bf16.graph.nodes[0].attrs.get("quant_commuted_before_dispatch")
    assert res_bf16.witnesses == ()
    assert res_bf16.edge_morphisms[("x", "moe_w4a16:in0")][0].wire_codec == "bf16"

    # 3. Fail-closed: cross_row_input_op=True NEVER commutes
    moe_xrow = TypedIRNode(
        name="moe_xrow",
        op_kind=OpAlgebraicKind.MOE_BLOCK,
        inputs=("x",),
        output="y",
        in_types=(routed,),
        out_type=routed,
        attrs={"input_quant_dtype": "nvfp4", "cross_row_input_op": True},
    )
    res_xrow = run_weak_bisim_rewrites(
        TypedLayerGraph("moe_xrow", {"x": dp_in}, (moe_xrow,)), mesh
    )
    assert not res_xrow.graph.nodes[0].attrs.get("quant_commuted_before_dispatch")
    assert res_xrow.witnesses == ()

    # 4. Fail-closed: hidden dim not divisible by 16 NEVER commutes
    odd_in = TensorType(("B", 2810), placement=PlacementSpec.shard(0, "gpu"))
    odd_routed = TensorType(("B", 2810), placement=PlacementSpec.shard("expert", "gpu"))
    moe_odd = TypedIRNode(
        name="moe_odd",
        op_kind=OpAlgebraicKind.MOE_BLOCK,
        inputs=("x",),
        output="y",
        in_types=(odd_routed,),
        out_type=odd_routed,
        attrs={"input_quant_dtype": "nvfp4"},
    )
    res_odd = run_weak_bisim_rewrites(
        TypedLayerGraph("moe_odd", {"x": odd_in}, (moe_odd,)), mesh
    )
    assert not res_odd.graph.nodes[0].attrs.get("quant_commuted_before_dispatch")
    assert res_odd.witnesses == ()

    # 5. Explicit ep_dispatch=True node commutes too
    ep_node = TypedIRNode(
        name="ep_disp",
        op_kind=OpAlgebraicKind.ROW_LOCAL_NONLINEAR,
        inputs=("x",),
        output="y",
        in_types=(routed,),
        out_type=routed,
        attrs={"ep_dispatch": True, "input_quant_dtype": "nvfp4"},
    )
    res_ep = run_weak_bisim_rewrites(
        TypedLayerGraph("ep_disp", {"x": dp_in}, (ep_node,)), mesh
    )
    assert res_ep.graph.nodes[0].attrs["quant_commuted_before_dispatch"] is True
    assert res_ep.graph.nodes[0].attrs["dispatch_wire_codec"] == "nvfp4_wire_v1"
