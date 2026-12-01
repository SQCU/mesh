# SPDX-License-Identifier: Apache-2.0
"""P2 VRAM and KV capacity calibration on RTX 5090."""

from __future__ import annotations

from dataclasses import replace

from mesh_compiler.placement_ir import DeviceMesh
from mesh_compiler.vram_capacity import (
    ModelWeightSpec,
    TenancyConfig,
    WorkloadRegime,
    compute_vram_breakdown,
    ipc_peer_workspace,
)


def test_gemma4_26b_vram_model_matches_measured_rtx5090_kv_capacities_within_5pct() -> (
    None
):
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    r_dummy = WorkloadRegime("decode_bs1", ctx_len=2813, batch_seqs=1)

    # 1. TP=2, EP=2, gpu_util=0.88, keqv_bs46_sw6 -> measured 248,699..249,135 tokens
    mesh_88 = DeviceMesh.rtx5090_cluster(
        nodes=1, gpus_per_node=2, gpu_memory_utilization=0.88
    )
    vb_tp2_sw6 = compute_vram_breakdown(
        model,
        TenancyConfig(
            tp_dense=2,
            ep_size=2,
            sliding_kv_codec="sw_had6_v1",
            global_kv_codec="keqv_bs46_v1",
        ),
        mesh_88,
        r_dummy,
    )
    err_tp2_sw6 = abs(vb_tp2_sw6.max_kv_tokens_per_replica - 248_900) / 248_900
    assert err_tp2_sw6 < 0.05, (
        f"TP=2 sw6 pred={vb_tp2_sw6.max_kv_tokens_per_replica} err={err_tp2_sw6:.3f}"
    )

    # 2. TP=2, EP=2, gpu_util=0.88, keqv_bs46_sw4 -> measured 365,735 tokens
    vb_tp2_sw4 = compute_vram_breakdown(
        model,
        TenancyConfig(
            tp_dense=2,
            ep_size=2,
            sliding_kv_codec="sw_had4_v1",
            global_kv_codec="keqv_bs46_v1",
        ),
        mesh_88,
        r_dummy,
    )
    err_tp2_sw4 = abs(vb_tp2_sw4.max_kv_tokens_per_replica - 365_735) / 365_735
    assert err_tp2_sw4 < 0.05, (
        f"TP=2 sw4 pred={vb_tp2_sw4.max_kv_tokens_per_replica} err={err_tp2_sw4:.3f}"
    )

    # 3. TP=1, EP=1, gpu_util=0.90, keqv_bs46_sw6 -> measured 32,629 tokens
    mesh_90 = DeviceMesh.rtx5090_cluster(
        nodes=1, gpus_per_node=1, gpu_memory_utilization=0.90
    )
    vb_tp1_sw6 = compute_vram_breakdown(
        model,
        TenancyConfig(
            tp_dense=1,
            ep_size=1,
            sliding_kv_codec="sw_had6_v1",
            global_kv_codec="keqv_bs46_v1",
        ),
        mesh_90,
        r_dummy,
    )
    err_tp1_sw6 = abs(vb_tp1_sw6.max_kv_tokens_per_replica - 32_629) / 32_629
    assert err_tp1_sw6 < 0.05, (
        f"TP=1 sw6 pred={vb_tp1_sw6.max_kv_tokens_per_replica} err={err_tp1_sw6:.3f}"
    )

    # 4. TP=1, EP=1, gpu_util=0.90, keqv_bs46_sw4 -> measured 47,985 tokens
    vb_tp1_sw4 = compute_vram_breakdown(
        model,
        TenancyConfig(
            tp_dense=1,
            ep_size=1,
            sliding_kv_codec="sw_had4_v1",
            global_kv_codec="keqv_bs46_v1",
        ),
        mesh_90,
        r_dummy,
    )
    err_tp1_sw4 = abs(vb_tp1_sw4.max_kv_tokens_per_replica - 47_985) / 47_985
    assert err_tp1_sw4 < 0.05, (
        f"TP=1 sw4 pred={vb_tp1_sw4.max_kv_tokens_per_replica} err={err_tp1_sw4:.3f}"
    )


def test_tp1_kv_wall_vs_shared_prefix_and_resident_ep4_relief() -> None:
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh_4gpu = DeviceMesh.rtx5090_cluster(
        nodes=2, gpus_per_node=2, gpu_memory_utilization=0.90
    )

    # DP=4 (TP=1, EP=1) FITS BS=64 cluster-wide (16/GPU) AND FITS shared-KV BS=128
    # (32/GPU)
    r_indep_64 = WorkloadRegime(
        "indep_64", ctx_len=2813, batch_seqs=64, shared_prefix_frac=0.0
    )
    r_indep_192 = WorkloadRegime(
        "indep_192", ctx_len=2813, batch_seqs=192, shared_prefix_frac=0.0
    )
    r_shared_128 = WorkloadRegime(
        "shared_verify",
        ctx_len=2813,
        batch_seqs=128,
        query_tokens_per_seq=64,
        shared_prefix_frac=0.98,
    )

    dp4_sw4 = TenancyConfig(
        tp_dense=1,
        ep_size=1,
        dp_size=4,
        sliding_kv_codec="sw_had4_v1",
        global_kv_codec="keqv_bs46_v1",
    )
    assert compute_vram_breakdown(model, dp4_sw4, mesh_4gpu, r_indep_64).fits is True
    assert (
        compute_vram_breakdown(model, dp4_sw4, mesh_4gpu, r_indep_192).fits is False
    )  # hits 48K KV wall!
    assert (
        compute_vram_breakdown(model, dp4_sw4, mesh_4gpu, r_shared_128).fits is True
    )  # shared prefix fits easily!

    # TP=1 Dense + Resident EP=4 relieves 11.55 GiB/GPU of expert weights -> FITS BS=192
    # (48/GPU)!
    tp1_ep4_sw4 = TenancyConfig(
        tp_dense=1,
        ep_size=4,
        dp_size=4,
        ep_backend="mesh_ipc_p2p",
        sliding_kv_codec="sw_had4_v1",
        global_kv_codec="keqv_bs46_v1",
    )
    vb_ep4 = compute_vram_breakdown(model, tp1_ep4_sw4, mesh_4gpu, r_indep_192)
    assert vb_ep4.fits is True
    assert vb_ep4.max_kv_tokens_per_replica > 200_000


def test_ep_workspace_and_sliding_window_accounting():
    mesh = DeviceMesh.rtx5090_cluster(nodes=1)
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    reg = WorkloadRegime("decode", 2813, 64)
    ag = TenancyConfig(ep_size=2, dp_size=2, sliding_kv_codec="sw_had4_v1")
    ws = ipc_peer_workspace(32, 2, "bf16")
    ipc = replace(ag, ep_backend="mesh_ipc_p2p", ipc_workspace=ws)
    a = compute_vram_breakdown(model, ag, mesh, reg)
    b = compute_vram_breakdown(model, ipc, mesh, reg)
    assert abs(a.max_kv_tokens_per_replica / 100_401 - 1) < 0.03
    assert b.non_weight_fixed_bytes - a.non_weight_fixed_bytes == ws.total_bytes - int(
        2.92 * 1024**3
    )
    assert ws.slots[-1].byte_offset + ws.slots[-1].nbytes == ws.total_bytes
    slot = 8 * 272
    assert a.kv_required_bytes == slot * 32 * (25 * (1024 + 1) + 5 * (2813 + 1))


def test_model_weight_spec_from_model_config_agnostic_and_ipc_sizing() -> None:
    from types import SimpleNamespace

    # 1. Nested multimodal text_config (attribute object)
    mm_cfg = SimpleNamespace(
        _name_or_path="org/hybrid-vlm",
        text_config=SimpleNamespace(
            hidden_size=3072,
            vocab_size=128256,
            num_attention_heads=24,
            num_key_value_heads=8,
            num_global_key_value_heads=4,
            head_dim=128,
            global_head_dim=256,
            layer_types=["sliding_attention"] * 12 + ["full_attention"] * 4,
            sliding_window=512,
            attention_k_eq_v=False,
            final_logit_softcapping=None,
            hidden_act="silu",
            intermediate_size=8192,
        ),
    )
    mm_spec = ModelWeightSpec.from_model_config(mm_cfg)
    assert mm_spec.model_id == "org/hybrid-vlm"
    assert mm_spec.hidden_size == 3072
    assert mm_spec.vocab_size == 128256
    assert mm_spec.num_heads == 24
    assert mm_spec.num_sliding_layers == 12
    assert mm_spec.num_global_layers == 4
    assert mm_spec.sliding_kv_heads == 8
    assert mm_spec.global_kv_heads == 4
    assert mm_spec.sliding_head_dim == 128
    assert mm_spec.global_head_dim == 256
    assert mm_spec.sliding_window == 512
    assert mm_spec.global_k_eq_v is False
    assert mm_spec.logit_softcap is None
    assert mm_spec.moe_topk == 0
    assert mm_spec.expert_moe_bytes == 0
    assert mm_spec.moe_activation == "silu"

    # 2. Dict config for Qwen3.5 / Llama-style MoE + IPC workspace uses model geometry
    moe_cfg = {
        "model_type": "qwen3_moe",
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
    }
    moe_spec = ModelWeightSpec.from_model_config(moe_cfg, model_id="Qwen3.5-MoE-Test")
    assert moe_spec.hidden_size == 4096
    assert moe_spec.vocab_size == 151936
    assert moe_spec.num_heads == 32
    assert moe_spec.num_sliding_layers == 0
    assert moe_spec.num_global_layers == 24
    assert moe_spec.moe_topk == 4
    assert moe_spec.expert_moe_bytes > 0
    assert moe_spec.logit_softcap is None
    assert moe_spec.global_k_eq_v is False

    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
    reg = WorkloadRegime("decode", ctx_len=1024, batch_seqs=16)
    expected_ws = ipc_peer_workspace(8, 2, "bf16", hidden=4096, top_k=4)
    default_ws = ipc_peer_workspace(8, 2, "bf16")
    assert expected_ws.total_bytes != default_ws.total_bytes
    ten_auto = TenancyConfig(
        tp_dense=1,
        ep_size=2,
        dp_size=2,
        ep_backend="mesh_ipc_p2p",
        sliding_kv_codec="bf16",
        global_kv_codec="kv_fp8_v1",
    )
    ten_explicit = replace(ten_auto, ipc_workspace=expected_ws)
    vb_auto = compute_vram_breakdown(moe_spec, ten_auto, mesh, reg)
    vb_explicit = compute_vram_breakdown(moe_spec, ten_explicit, mesh, reg)
    assert vb_auto.non_weight_fixed_bytes == vb_explicit.non_weight_fixed_bytes
