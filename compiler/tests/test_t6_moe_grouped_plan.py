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
    MoeExecCodomain,
    build_moe_nvfp4_compiled_plan,
    build_moe_nvfp4_grouped_fc1_geglu_cubin,
    build_moe_nvfp4_grouped_fc2_cubin,
    build_moe_nvfp4_slot_combine_cubin,
    build_moe_route_bucket_cubin,
    moe_nvfp4_grouped_geglu_bf16,
    moe_route_bucket_reference,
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
        replace(plan, m_post_max=95).verify()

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
