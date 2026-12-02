# SPDX-License-Identifier: Apache-2.0
"""Routing, numerical contract, and assembly tests for Entry B grouped MoE."""

import struct
from dataclasses import replace

import pytest
import torch
from mesh_compiler.codec_registry import (
    NoFeasiblePlanError,
    NumericsContract,
    ShardSpec,
    WorkloadContract,
)
from mesh_compiler.compiled_plan import EntrypointKind, ScopedWorkspaceOwner
from mesh_compiler.numerics_ir import MG_BUF_TRANSIENT, MG_OP_MOE_ROUTE_BUCKET
from mesh_compiler.sm120_moe_sass import (
    MOE_SASS_SUPPORTED_ACTIVATIONS,
    MoeExecCodomain,
    build_moe_nvfp4_compiled_plan,
    build_moe_nvfp4_fc1_cubin,
    build_moe_nvfp4_fc1_geglu_cubin,
    build_moe_nvfp4_grouped_cubin,
    build_moe_nvfp4_grouped_fc1_geglu_cubin,
    build_moe_nvfp4_grouped_fc2_cubin,
    build_moe_nvfp4_slot_combine_cubin,
    build_moe_route_bucket_cubin,
    moe_nvfp4_grouped_geglu_bf16,
    moe_route_bucket_reference,
    preload_moe_nvfp4_kernels,
    run_moe_nvfp4_compiled_plan,
    solve_moe_nvfp4_dispatch_thresholds,
)


def test_grouped_cubins_and_barrier_certificates() -> None:
    cubins = [
        build_moe_route_bucket_cubin(),
        build_moe_nvfp4_grouped_fc1_geglu_cubin(),
        build_moe_nvfp4_grouped_fc2_cubin(),
        build_moe_nvfp4_slot_combine_cubin(),
    ]
    assert len({c.cubin_sha256 for c in cubins}) == len(cubins)
    for cubin in cubins:
        assert cubin.cubin[:6] == b"\x7fELF\x02\x01"
        assert struct.unpack_from("<H", cubin.cubin, 18) == (190,)  # EM_CUDA
        assert cubin.exit_offsets
    assert [c.bar_count for c in cubins] == [1, 1, 1, 0]
    assert any("MUFU.TANH" in line for line in cubins[1].listing)
    assert any("FFMA" in line for line in cubins[3].listing)
    assert all(c.uniform_barrier_ok for c in _plan().certificates)


def _plan():
    return build_moe_nvfp4_compiled_plan(
        h=64,
        i=64,
        topk=3,
        shard=ShardSpec(ep_size=2, ep_rank=1, local_start=3, local_count=2),
        global_experts=5,
        expert_map=torch.tensor([-1, -1, -1, 0, 1]),
        simd_max_m=4,
        grouped_max_m=96,
    )


def test_verified_plan_regimes_ep_and_workspace_isolation() -> None:
    plan = _plan()
    plan.verify()
    assert plan.entrypoint is EntrypointKind.COMPILED_OP_PLAN
    assert plan.contract.numerics is NumericsContract.APPROX_VARIANT
    assert plan.select(1) is plan.select(4) is MoeExecCodomain.SIMD_GEMV
    assert plan.select(5) is plan.select(96) is MoeExecCodomain.GROUPED_SMALL_ME
    fallback = plan.select(97)
    assert fallback is plan.select(5, sass_supported=False) is MoeExecCodomain.MPP_FP4
    assert plan.prepare_input_dtypes == ("bf16",)
    assert plan.dispatch_carrier_for_m_post(1) == "bf16"
    assert plan.dispatch_carrier_for_m_post(4) == "bf16"
    assert plan.dispatch_carrier_for_m_post(96) == "bf16"
    assert plan.dispatch_carrier_for_m_post(97) == "nvfp4"
    assert plan.dispatch_carrier_for_m_post(8, sass_supported=False) == "nvfp4"
    assert fallback.accepted_input_dtypes == ("nvfp4",)
    assert plan.select(5).accepted_input_dtypes == ("bf16",)
    assert (fallback.numerics_variant, plan.select(5).numerics_variant) == (
        "W4A4",
        "W4A16",
    )
    assert plan.ir_graph.nodes[1].kind == MG_OP_MOE_ROUTE_BUCKET
    assert plan.ir_graph.values["tiles"].shape == (96 * 3, 10)
    assert all(
        plan.ir_graph.values[slot.value_names[0]].buf_kind == MG_BUF_TRANSIENT
        for slot in plan.workspace_plan.slots
    )

    with pytest.raises(NoFeasiblePlanError, match="expert map"):
        replace(plan, expert_map=(-1, -1, -1, 1, 0)).verify()
    with pytest.raises(NoFeasiblePlanError, match="APPROX_VARIANT"):
        replace(plan, contract=WorkloadContract(NumericsContract.BIT_EXACT)).verify()
    with pytest.raises(NoFeasiblePlanError, match="workspace"):
        replace(plan, m_post_max=95, grouped_max_m=95).verify()

    owner = ScopedWorkspaceOwner()
    first = owner.acquire_buffer(plan.workspace_plan, stream_key="capture-1")
    first.fill_(91)
    second = owner.acquire_buffer(plan.workspace_plan, stream_key="capture-2")
    third = ScopedWorkspaceOwner().acquire_buffer(
        plan.workspace_plan, stream_key="capture-1"
    )
    second.zero_()
    third.zero_()
    assert torch.all(first == 91)
    assert len({first.data_ptr(), second.data_ptr(), third.data_ptr()}) == 3
    assert (
        owner.acquire_buffer(plan.workspace_plan, stream_key="capture-1").data_ptr()
        == first.data_ptr()
    )


def test_all_hot_slots_chunk_and_keep_duplicate_expert_ids() -> None:
    ids = torch.full((12, 2), 3, dtype=torch.int32)
    tiles = moe_route_bucket_reference(ids, 3, 2)
    assert tiles == [(0, list(range(base, base + 8))) for base in range(0, 24, 8)]
    assert moe_route_bucket_reference(torch.full_like(ids, 2), 3, 2) == []


@pytest.mark.parametrize("m", range(1, 97))
def test_every_post_dispatch_size_matches_slot_reference(m: int) -> None:
    experts, h, topk = 2, 64, 3
    x = torch.zeros((m, h), dtype=torch.bfloat16)
    x[:, 0] = torch.arange(m) % 7 / 8
    # A single nonzero in each up/gate row and each down row gives an
    # independent scalar oracle. E2M1 code 2 is 1, code 4 is 2.
    w13 = torch.zeros((experts, h * 2, h // 2), dtype=torch.uint8)
    w2 = torch.zeros((experts, h, h // 2), dtype=torch.uint8)
    w13[0, :, 0], w13[1, :, 0] = 2, 4
    w2[:, :, 0] = 2
    w13_sf = torch.ones((experts, h * 2, h // 16), dtype=torch.float8_e4m3fn)
    w2_sf = torch.ones_like(w13_sf)
    weights = torch.tensor([0.25, 0.125, 0.5]).expand(m, topk)
    ids = (torch.arange(m * topk, dtype=torch.int32) % 4 + 2).reshape(m, topk)
    ids[::3, 1] = ids[::3, 0]

    tiles = moe_route_bucket_reference(ids, 3, experts)
    assigned = sorted((slot, expert + 3) for expert, slots in tiles for slot in slots)
    assert assigned == [
        (n, e) for n, e in enumerate(ids.flatten().tolist()) if 3 <= e < 5
    ]
    assert all(1 <= len(slots) <= 8 for _, slots in tiles)

    ones = torch.ones(experts)
    actual = moe_nvfp4_grouped_geglu_bf16(
        x,
        ids,
        weights,
        w13,
        w13_sf,
        ones,
        ones,
        w2,
        w2_sf,
        ones,
        ones,
        3,
        experts,
    )
    expected = torch.zeros(m, dtype=torch.float32)
    for k in range(topk):
        gate_and_up = x[:, 0].float() * (ids[:, k] - 2).clamp(1, 2)
        inter = torch.nn.functional.gelu(gate_and_up, approximate="tanh") * gate_and_up
        weighted = inter.bfloat16().float() * weights[:, k]
        expected += torch.where((ids[:, k] == 3) | (ids[:, k] == 4), weighted, 0.0)
    torch.testing.assert_close(
        actual,
        expected.bfloat16()[:, None].expand_as(actual),
        atol=0,
        rtol=0,
    )


def test_fake_op_preserves_output_shape_and_dtype() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty((24, 64), dtype=torch.bfloat16)
        ids = torch.empty((24, 1), dtype=torch.int32)
        other = torch.empty(0)
        out = moe_nvfp4_grouped_geglu_bf16(
            x,
            ids,
            other,
            other,
            other,
            other,
            other,
            other,
            other,
            other,
            other,
            0,
            1,
        )
        assert out.shape == x.shape and out.dtype == torch.bfloat16


def test_moe_activations_cubin_assembly_and_plan_verification() -> None:
    assert MOE_SASS_SUPPORTED_ACTIVATIONS == ("gelu_tanh", "silu", "relu2")

    fc1_cubins = {
        act: build_moe_nvfp4_fc1_cubin(act) for act in MOE_SASS_SUPPORTED_ACTIVATIONS
    }
    grouped_cubins = {
        act: build_moe_nvfp4_grouped_cubin(fc1=True, activation=act)
        for act in MOE_SASS_SUPPORTED_ACTIVATIONS
    }

    # Backwards-compatible default aliases match gelu_tanh bit-for-bit.
    assert fc1_cubins["gelu_tanh"].cubin_sha256 == (
        build_moe_nvfp4_fc1_geglu_cubin().cubin_sha256
    )
    assert grouped_cubins["gelu_tanh"].cubin_sha256 == (
        build_moe_nvfp4_grouped_fc1_geglu_cubin().cubin_sha256
    )

    # Distinct binaries across all three activations with valid ELF64 CUDA headers.
    assert len({c.cubin_sha256 for c in fc1_cubins.values()}) == 3
    assert len({c.cubin_sha256 for c in grouped_cubins.values()}) == 3
    for cubin in (*fc1_cubins.values(), *grouped_cubins.values()):
        assert cubin.cubin[:6] == b"\x7fELF\x02\x01"
        assert struct.unpack_from("<H", cubin.cubin, 18) == (190,)
        assert cubin.exit_offsets

    # Verify exact ISA primitives for each activation.
    assert any("MUFU.TANH" in line for line in fc1_cubins["gelu_tanh"].listing)
    assert any("MUFU.TANH" in line for line in fc1_cubins["silu"].listing)
    assert len(fc1_cubins["silu"].listing) < len(fc1_cubins["gelu_tanh"].listing)
    assert any("FMNMX" in line for line in fc1_cubins["relu2"].listing)
    assert not any("MUFU.TANH" in line for line in fc1_cubins["relu2"].listing)
    assert any("FMNMX" in line for line in grouped_cubins["relu2"].listing)
    assert not any("MUFU.TANH" in line for line in grouped_cubins["relu2"].listing)

    # Compiled plans record activation, verify cleanly, and have distinct digests.
    digests: dict[str, str] = {}
    for act in MOE_SASS_SUPPORTED_ACTIVATIONS:
        plan = build_moe_nvfp4_compiled_plan(
            h=64,
            i=64,
            topk=3,
            shard=ShardSpec(ep_size=2, ep_rank=1, local_start=3, local_count=2),
            global_experts=5,
            expert_map=torch.tensor([-1, -1, -1, 0, 1]),
            activation=act,
        )
        plan.verify()
        assert plan.activation == act
        assert all(node.attrs.get("activation") == act for node in plan.ir_graph.nodes)
        digests[act] = plan.plan_digest()
        other = "silu" if act != "silu" else "relu2"
        with pytest.raises(NoFeasiblePlanError, match="input contract"):
            replace(plan, activation=other).verify()
    assert len(set(digests.values())) == 3


@pytest.mark.parametrize("bad_act", ("gelu", "swish", "relu2_no_mul", ""))
def test_moe_unknown_activation_fails_closed(bad_act: str) -> None:
    with pytest.raises(ValueError, match="Unsupported SM120 SASS MoE activation"):
        build_moe_nvfp4_fc1_cubin(bad_act)
    with pytest.raises(ValueError, match="Unsupported SM120 SASS MoE activation"):
        build_moe_nvfp4_grouped_cubin(fc1=True, activation=bad_act)
    with pytest.raises(NoFeasiblePlanError, match="Unsupported MoE activation"):
        build_moe_nvfp4_compiled_plan(
            h=64,
            i=64,
            topk=2,
            shard=ShardSpec(ep_size=1, ep_rank=0, local_start=0, local_count=2),
            global_experts=2,
            expert_map=None,
            activation=bad_act,
        )
    with pytest.raises(ValueError, match="Unsupported SM120 SASS MoE activation"):
        preload_moe_nvfp4_kernels(torch.device("cpu"), activations=(bad_act,))


@pytest.mark.parametrize("activation", MOE_SASS_SUPPORTED_ACTIVATIONS)
def test_run_moe_compiled_plan_all_activations_cpu_reference(activation: str) -> None:
    m, experts, h, topk = 6, 2, 64, 2
    x = torch.zeros((m, h), dtype=torch.bfloat16)
    # Include both negative and positive inputs so relu2, silu, gelu_tanh diverge.
    x[:, 0] = torch.tensor([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0], dtype=torch.bfloat16)
    w13 = torch.zeros((experts, h * 2, h // 2), dtype=torch.uint8)
    w2 = torch.zeros((experts, h, h // 2), dtype=torch.uint8)
    w13[0, :, 0], w13[1, :, 0] = 2, 4
    w2[:, :, 0] = 2
    w13_sf = torch.ones((experts, h * 2, h // 16), dtype=torch.float8_e4m3fn)
    w2_sf = torch.ones_like(w13_sf)
    weights = torch.tensor([0.25, 0.75]).expand(m, topk)
    ids = torch.tensor([[0, 1]] * m, dtype=torch.int32)
    ones = torch.ones(experts)

    plan = build_moe_nvfp4_compiled_plan(
        h=h,
        i=h,
        topk=topk,
        shard=ShardSpec(ep_size=1, ep_rank=0, local_start=0, local_count=experts),
        global_experts=experts,
        expert_map=None,
        activation=activation,
    )
    actual = run_moe_nvfp4_compiled_plan(
        plan,
        x,
        ids,
        weights,
        w13,
        w13_sf,
        ones,
        ones,
        w2,
        w2_sf,
        ones,
        ones,
    )
    expected = torch.zeros(m, dtype=torch.float32)
    for k in range(topk):
        val = x[:, 0].float() * (k + 1)
        if activation == "gelu_tanh":
            inter = torch.nn.functional.gelu(val, approximate="tanh") * val
        elif activation == "silu":
            inter = torch.nn.functional.silu(val) * val
        else:
            inter = torch.nn.functional.relu(val).square() * val
        expected += inter.bfloat16().float() * weights[:, k]
    torch.testing.assert_close(
        actual,
        expected.bfloat16()[:, None].expand_as(actual),
        atol=0,
        rtol=0,
    )
    # Negative inputs must produce exact 0 under relu2.
    if activation == "relu2":
        assert torch.all(actual[:3] == 0)

    other = "silu" if activation != "silu" else "relu2"
    with pytest.raises(ValueError, match="Activation mismatch"):
        run_moe_nvfp4_compiled_plan(
            plan,
            x,
            ids,
            weights,
            w13,
            w13_sf,
            ones,
            ones,
            w2,
            w2_sf,
            ones,
            ones,
            activation=other,
        )


def test_roofline_dispatch_thresholds_multi_architecture_and_overrides() -> None:
    # Gemma-4 EP=2: high-E sparse MoE keeps SIMD_GEMV at low m and skips grouped SASS.
    g4_simd, g4_grp = solve_moe_nvfp4_dispatch_thresholds(
        h=2816,
        i=704,
        topk=8,
        local_experts=64,
        global_experts=128,
        activation="gelu_tanh",
    )
    assert g4_simd >= 4
    assert g4_grp == 0
    assert (g4_simd, g4_grp) == solve_moe_nvfp4_dispatch_thresholds(
        h=2816,
        i=704,
        topk=8,
        local_experts=64,
        global_experts=128,
        activation="gelu_tanh",
        hw="sm120_rtx5090",
    )

    # Qwen3-30B-A3B and Nemotron high-E sparse MoEs also transition SIMD -> MPP_FP4.
    q3_simd, q3_grp = solve_moe_nvfp4_dispatch_thresholds(
        h=2048,
        i=768,
        topk=8,
        local_experts=128,
        global_experts=128,
        activation="silu",
    )
    assert q3_simd >= 4 and q3_grp == 0

    nem_simd, nem_grp = solve_moe_nvfp4_dispatch_thresholds(
        h=2048,
        i=768,
        topk=6,
        local_experts=64,
        global_experts=64,
        activation="relu2",
    )
    assert nem_simd >= 4 and nem_grp == 0

    # Small-E dense-routing MoE (Mixtral E=8, k=2) naturally earns grouped SASS window.
    mix_simd, mix_grp = solve_moe_nvfp4_dispatch_thresholds(
        h=4096,
        i=1408,
        topk=2,
        local_experts=8,
        global_experts=8,
        activation="silu",
    )
    assert 1 <= mix_simd < mix_grp < 96

    mix_ep2_simd, mix_ep2_grp = solve_moe_nvfp4_dispatch_thresholds(
        h=4096,
        i=1408,
        topk=2,
        local_experts=4,
        global_experts=8,
        activation="silu",
    )
    assert 1 <= mix_ep2_simd < mix_ep2_grp < 96

    # Default build_moe_nvfp4_compiled_plan wires roofline thresholds automatically.
    g4_plan = build_moe_nvfp4_compiled_plan(
        h=2816,
        i=704,
        topk=8,
        shard=ShardSpec(ep_size=2, ep_rank=0, local_start=0, local_count=64),
        global_experts=128,
        expert_map=tuple(range(64)) + (-1,) * 64,
        activation="gelu_tanh",
    )
    assert (g4_plan.simd_max_m, g4_plan.grouped_max_m) == (g4_simd, g4_grp)
    assert g4_plan.select(1) is MoeExecCodomain.SIMD_GEMV
    assert g4_plan.select(g4_simd) is MoeExecCodomain.SIMD_GEMV
    assert g4_plan.select(g4_simd + 1) is MoeExecCodomain.MPP_FP4
    assert g4_plan.dispatch_carrier_for_m_post(g4_simd) == "bf16"
    assert g4_plan.dispatch_carrier_for_m_post(g4_simd + 1) == "nvfp4"

    mix_plan = build_moe_nvfp4_compiled_plan(
        h=4096,
        i=1408,
        topk=2,
        shard=ShardSpec(ep_size=1, ep_rank=0, local_start=0, local_count=8),
        global_experts=8,
        expert_map=None,
        activation="silu",
    )
    assert (mix_plan.simd_max_m, mix_plan.grouped_max_m) == (mix_simd, mix_grp)
    assert mix_plan.select(1) is MoeExecCodomain.SIMD_GEMV
    assert mix_plan.select(mix_simd + 1) is MoeExecCodomain.GROUPED_SMALL_ME
    assert mix_plan.select(mix_grp) is MoeExecCodomain.GROUPED_SMALL_ME
    assert mix_plan.select(mix_grp + 1) is MoeExecCodomain.MPP_FP4

    # Explicit overrides (partial or full) remain honored.
    override_plan = build_moe_nvfp4_compiled_plan(
        h=4096,
        i=1408,
        topk=2,
        shard=ShardSpec(ep_size=1, ep_rank=0, local_start=0, local_count=8),
        global_experts=8,
        expert_map=None,
        simd_max_m=3,
        grouped_max_m=None,
        activation="silu",
    )
    assert override_plan.simd_max_m == 3
    assert override_plan.grouped_max_m == mix_grp

    # Edge cases: m_post_max clamping, zero local experts, invalid inputs fail closed.
    assert solve_moe_nvfp4_dispatch_thresholds(
        h=2816,
        i=704,
        topk=8,
        local_experts=64,
        global_experts=128,
        m_post_max=4,
    ) == (4, 0)
    assert solve_moe_nvfp4_dispatch_thresholds(
        h=2048,
        i=768,
        topk=8,
        local_experts=0,
        global_experts=128,
        m_post_max=16,
    ) == (16, 0)
    with pytest.raises(ValueError, match="Invalid MoE roofline geometry"):
        solve_moe_nvfp4_dispatch_thresholds(
            h=0, i=768, topk=8, local_experts=64, global_experts=128
        )
    with pytest.raises(ValueError, match="Unsupported SM120 SASS MoE activation"):
        solve_moe_nvfp4_dispatch_thresholds(
            h=2048,
            i=768,
            topk=8,
            local_experts=64,
            global_experts=128,
            activation="gelu",
        )
