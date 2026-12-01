# SPDX-License-Identifier: Apache-2.0
"""Unit & Pareto Verification Tests for P3: Joint Cluster Solver & ClusterPlan."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest
from mesh_compiler.cluster_solver import (
    QualityBudgetContract,
    RuntimeCapabilityMatrix,
    enumerate_axis_assignments,
    pareto_frontier,
    solve_cluster_plans,
)
from mesh_compiler.codec_registry import NoFeasiblePlanError
from mesh_compiler.placement_ir import CollectiveKind, DeviceMesh
from mesh_compiler.vram_capacity import ModelWeightSpec, WorkloadRegime


def test_p3_solver_reproduces_silicon_crossovers_and_discovers_scaling_thesis() -> None:
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.rtx5090_cluster(
        nodes=2, gpus_per_node=2, gpu_memory_utilization=0.88
    )

    # 1. Interactive single-stream latency (ctx=149, BS=2 cluster = BS=1/node):
    # TP>=2 must beat TP=1 on tok/s/stream, and <8 bpe lm_head + sw_had6/sw_had4 must
    # beat BF16+FP8!
    t0 = time.perf_counter()
    r_lat = (
        WorkloadRegime("lat_bs1", ctx_len=149, batch_seqs=2, query_tokens_per_seq=1),
    )
    plans_lat = solve_cluster_plans(model, mesh, r_lat)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 250.0, f"AOT solver too slow: {elapsed_ms:.1f} ms"

    best_lat = plans_lat[0]
    best_lat.verify()
    assert best_lat.tenancy.tp_dense >= 2
    assert best_lat.tenancy.lm_head_codec == "lm_head_bs_lt8_v1"
    assert best_lat.tenancy.sliding_kv_codec in ("sw_had6_v1", "sw_had4_v1")

    # 2. Shared-KV continued-prefill verification (ctx=2813, BS=128 cluster = 32/GPU,
    # B_tree=64):
    # TP=1 Dense (zero TP AllReduces!) must strictly beat TP=2, EP=2 on ver_tok/s/GPU!
    r_verify = (
        WorkloadRegime(
            "shared_verify",
            ctx_len=2813,
            batch_seqs=128,
            query_tokens_per_seq=64,
            shared_prefix_frac=0.98,
        ),
    )
    plans_ver = solve_cluster_plans(model, mesh, r_verify)
    best_ver = plans_ver[0]
    best_ver.verify()
    assert (best_ver.tenancy.tp_dense, best_ver.tenancy.ep_size) == (1, 1), (
        f"Expected TP=1 dense winner, got {best_ver.label}"
    )

    # Verify best TP=1 plan strictly beats best TP=2, EP=2 plan on ver_tok/s/GPU
    best_tp2_ver = next(p for p in plans_ver if p.assignment.label == "DP2_x_TP2_EP2")
    assert (
        best_ver.metric("shared_verify").tok_s_gpu
        > best_tp2_ver.metric("shared_verify").tok_s_gpu
    )

    # 3. High-concurrency independent long-context decode (ctx=2813, BS=256 cluster =
    # 64/GPU):
    #    Pure DP=4 (TP=1, EP=1) MUST be rejected by the coupled VRAM constraint!
    # TP=1 Dense + Resident EP (zero TP ARs + sharded experts!) or TP=2 EP=2 sw4 MUST
    # fit & win!
    r_hi_bs = (
        WorkloadRegime(
            "high_bs_256", ctx_len=2813, batch_seqs=256, query_tokens_per_seq=1
        ),
    )
    plans_hi = solve_cluster_plans(model, mesh, r_hi_bs)
    assert all(p.assignment.label != "DP4_TP1_EP1" for p in plans_hi), (
        "DP=4 exceeds the KV budget at BS=64/GPU ctx=2813"
    )
    best_hi = plans_hi[0]
    best_hi.verify()
    assert best_hi.tenancy.ep_size >= 2

    # 4. Multi-regime joint optimization (high-BS independent decode + shared-KV
    # verify):
    # The solver should automatically discover TP=1 Dense + Resident EP (zero TP
    # AllReduces!)
    r_joint = (
        WorkloadRegime("decode_192", ctx_len=2813, batch_seqs=192, priority_weight=1.0),
        WorkloadRegime(
            "verify_128",
            ctx_len=2813,
            batch_seqs=128,
            query_tokens_per_seq=64,
            shared_prefix_frac=0.98,
            priority_weight=0.5,
        ),
    )
    plans_joint = solve_cluster_plans(
        model,
        mesh,
        r_joint,
        capabilities=RuntimeCapabilityMatrix(allow_mesh_ipc_p2p=True),
    )
    best_joint = plans_joint[0]
    best_joint.verify()
    assert best_joint.tenancy.tp_dense == 1 and best_joint.tenancy.ep_size >= 2
    # Confirm zero ALL_REDUCE collectives were emitted in best_joint (only EP AllToAll!)
    all_kinds = {
        m.kind
        for _, _, ms in (*best_joint.sliding_edges, *best_joint.global_edges)
        for m in ms
    }
    assert CollectiveKind.ALL_REDUCE not in all_kinds
    assert CollectiveKind.ALL_TO_ALL_DISPATCH in all_kinds
    assert CollectiveKind.ALL_TO_ALL_COMBINE in all_kinds

    # 5. Pareto frontier on (tok/s/GPU, tok/s/stream) is non-empty and sorted
    pf = pareto_frontier(plans_joint, "decode_192")
    assert len(pf) >= 1
    assert [p.metric("decode_192").tok_s_gpu for p in pf] == sorted(
        p.metric("decode_192").tok_s_gpu for p in pf
    )


def test_p3_solver_quality_contract_and_fail_closed_vram() -> None:
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.rtx5090_cluster(
        nodes=2, gpus_per_node=2, gpu_memory_utilization=0.88
    )

    # Tight quality contract (>= 30 dB sliding KV, >= 27 dB global KV) MUST reject
    # sw_had4 & kalomaze
    # and automatically select sw_had6 (32.0 dB > FP8's 28.4 dB!) + keqv_bs46/keqv_had6!
    tight_q = QualityBudgetContract(
        max_total_kl=0.005,
        min_sliding_kv_snr_db=30.0,
        min_global_kv_snr_db=27.0,
    )
    plans_tight = solve_cluster_plans(
        model,
        mesh,
        (WorkloadRegime("decode_96", ctx_len=2813, batch_seqs=96),),
        quality_contract=tight_q,
    )
    assert all(p.tenancy.sliding_kv_codec == "sw_had6_v1" for p in plans_tight)
    assert all(
        p.tenancy.global_kv_codec in ("keqv_bs46_v1", "keqv_had6_v1")
        for p in plans_tight
    )

    # Impossible VRAM regime MUST fail closed with NoFeasiblePlanError (never silent
    # fallback!)
    impossible = (WorkloadRegime("impossible_10M", ctx_len=131072, batch_seqs=512),)
    with pytest.raises(NoFeasiblePlanError):
        solve_cluster_plans(model, mesh, impossible)


@pytest.mark.parametrize("bs", [1, 64, 96])
def test_production_decode_and_opt_in_ipc_crossovers(bs):
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.rtx5090_cluster(nodes=1)
    regimes = (WorkloadRegime("decode", 149 if bs == 1 else 2813, bs),)
    production = solve_cluster_plans(model, mesh, regimes)
    assert all(p.tenancy.cp_size == 1 and p.wire_codec == "bf16" for p in production)
    assert all(
        p.ep_backend == ("none" if p.tenancy.ep_size == 1 else "ag_rs_bf16")
        for p in production
    )
    tp = production[0]
    assert (tp.tenancy.tp_dense, tp.tenancy.ep_size) == (2, 2)
    ag = next(
        p
        for p in production
        if p.assignment.label == "TP1_Dense_EP2"
        and p.tenancy.sliding_kv_codec == "sw_had4_v1"
        and p.tenancy.lm_head_codec == "lm_head_bs_lt8_v1"
        and p.tenancy.global_kv_codec == "keqv_bs46_v1"
    )
    assert ag.metric("decode").step_ms > tp.metric("decode").step_ms
    assert abs(ag.metric("decode").vram.max_kv_tokens_per_replica / 100_401 - 1) < 0.03
    kinds = {m.kind for _, _, ms in ag.sliding_edges for m in ms}
    assert kinds == {CollectiveKind.ALL_GATHER, CollectiveKind.REDUCE_SCATTER}
    ipc = solve_cluster_plans(
        model,
        mesh,
        regimes,
        capabilities=RuntimeCapabilityMatrix(allow_mesh_ipc_p2p=True),
    )[0]
    assert ipc.assignment.label == "TP1_Dense_EP2" and ipc.ep_backend == "mesh_ipc_p2p"
    assert ipc.metric("decode").step_ms < tp.metric("decode").step_ms
    assert {m.kind for _, _, ms in ipc.sliding_edges for m in ms} == {
        CollectiveKind.ALL_TO_ALL_DISPATCH,
        CollectiveKind.ALL_TO_ALL_COMBINE,
    }
    assert ipc.tenancy.ipc_workspace.total_bytes > 0
    assert (
        tp.digest
        != replace(tp, regime_metrics=(replace(tp.metric("decode"), step_ms=0),)).digest
    )
    assert (
        tp.digest != replace(tp, assignment=replace(tp.assignment, tp_axes=())).digest
    )
    assert (
        tp.digest != replace(tp, tenancy=replace(tp.tenancy, workspace_bytes=7)).digest
    )


def test_inadmissible_candidates_fail_closed():
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.rtx5090_cluster(nodes=1)
    regimes = (WorkloadRegime("decode", 149, 1),)
    assignments = enumerate_axis_assignments(mesh)
    with pytest.raises(NoFeasiblePlanError):
        solve_cluster_plans(
            model, mesh, regimes, assignments=tuple(a for a in assignments if a.cp_axes)
        )
    with pytest.raises(NoFeasiblePlanError):
        solve_cluster_plans(
            model, mesh, regimes, wire_codec_candidates=("sel_top2_had_int4_wire_v1",)
        )


def test_p3_solver_supports_non_gemma4_moe_and_dense_draft_models() -> None:
    from mesh_compiler.cluster_solver import build_typed_layer_graph
    from mesh_compiler.vram_capacity import ipc_peer_workspace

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
    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
    regimes = (WorkloadRegime("decode", ctx_len=1024, batch_seqs=16),)
    plans = solve_cluster_plans(
        qwen_moe,
        mesh,
        regimes,
        capabilities=RuntimeCapabilityMatrix(allow_mesh_ipc_p2p=True),
    )
    best = plans[0]
    best.verify()
    assert best.tenancy.global_kv_codec in ("kv_fp8_v1", "bf16")
    ipc_plan = next(p for p in plans if p.ep_backend == "mesh_ipc_p2p")
    ipc_plan.verify()
    assert ipc_plan.tenancy.ipc_workspace == ipc_peer_workspace(
        8, 2, ipc_plan.wire_codec, hidden=4096, top_k=4
    )
    gl_g = build_typed_layer_graph(
        ipc_plan.assignment,
        ipc_plan.tenancy,
        ipc_plan.wire_codec,
        is_global_layer=True,
        model=qwen_moe,
    )
    assert gl_g.input_types["x_in"].shape == ("B", 4096)
    attn_node = next(n for n in gl_g.nodes if n.name == "paged_attn")
    assert attn_node.out_type.shape == ("B", 32, 128)
    assert attn_node.out_type.kv_view is None
    moe_node = next(n for n in gl_g.nodes if n.name == "moe_experts")
    assert moe_node.top_k == 4

    draft = ModelWeightSpec.from_model_config(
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
        model_id="TinyDraft-4L",
    )
    draft_plans = solve_cluster_plans(draft, mesh, regimes)
    best_draft = draft_plans[0]
    best_draft.verify()
    assert best_draft.tenancy.ep_size == 1
    assert best_draft.ep_backend == "none"
    draft_g = build_typed_layer_graph(
        best_draft.assignment,
        best_draft.tenancy,
        best_draft.wire_codec,
        is_global_layer=True,
        model=draft,
    )
    assert all(n.name != "moe_experts" for n in draft_g.nodes)
    assert draft_g.input_types["x_in"].shape == ("B", 1024)
