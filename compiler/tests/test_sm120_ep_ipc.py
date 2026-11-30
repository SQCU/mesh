# SPDX-License-Identifier: Apache-2.0
"""Tests for SM120 CUDA-IPC P2P EP=2 Entry-B plan, runtime manager, and P6 hooks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mesh_compiler import sm120_ep_ipc
from mesh_compiler.codec_registry import (
    EffectSpec,
    MemScope,
    NoFeasiblePlanError,
    NumericsContract,
)
from mesh_compiler.compiled_plan import EntrypointKind, ScopedWorkspaceOwner
from mesh_compiler.numerics_ir import (
    MG_DTYPE_BF16,
    MG_OP_LINEAR,
    IRNode,
    IRValue,
    MeshIRGraph,
)
from mesh_compiler.sm120_ep_ipc import (
    EpIpcPlanError,
    MeshIpcP2pEpAll2AllManager,
    build_all2all_manager,
    build_ep_ipc_compiled_plan,
    build_moe_prepare_finalize,
    load_sm120_ep_ipc_lib,
)


def _run_two_ranks(fn0, fn1):
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(fn0)
        f1 = pool.submit(fn1)
        return f0.result(), f1.result()


def test_build_ep_ipc_compiled_plan_verifies_and_disjoint_from_dense_mlp() -> None:
    plan = build_ep_ipc_compiled_plan()
    plan.verify()

    assert plan.entrypoint is EntrypointKind.COMPILED_OP_PLAN
    assert plan.op_kind == "ep_ipc_p2p_all2all"
    assert plan.profile_id == "sm120_act_wire_comm_v1"
    assert plan.contract.numerics is NumericsContract.BIT_EXACT
    assert plan.workspace_plan.capture_safe is True
    # Gemma-4 defaults (8192 tokens, H=2816, NVFP4 dispatch + BF16 combine) ~ 60 MB
    assert 55_000_000 <= plan.workspace_plan.total_bytes <= 65_000_000

    slot_names = [s.value_names[0] for s in plan.workspace_plan.slots]
    assert slot_names == ["dispatch_buf", "combine_buf", "flags_buf"]
    for slot in plan.workspace_plan.slots:
        assert slot.mem_scope is MemScope.P2P_VISIBLE
        assert slot.byte_offset % 256 == 0

    dispatch_node, combine_node = plan.ir_graph.nodes
    assert dispatch_node.effects.collective is not None
    assert combine_node.effects.collective is not None
    assert dispatch_node.effects.collective.group_name == "ep_ipc_p2p"
    assert combine_node.effects.collective.group_name == "ep_ipc_p2p"
    for cert in plan.certificates:
        assert cert.p2p_sync_cert is not None
        assert cert.p2p_sync_cert["retire_verified"] is True

    # Combine with an independent local dense_mlp node -> EffectSpec must be disjoint
    vals = dict(plan.ir_graph.values)
    vals["dense_in"] = IRValue(
        "dense_in", (8, 2816), MG_DTYPE_BF16, 8 * 2816 * 2, is_persistent=True
    )
    vals["dense_out"] = IRValue(
        "dense_out", (8, 2816), MG_DTYPE_BF16, 8 * 2816 * 2, is_persistent=True
    )
    dense_node = IRNode(
        kind=MG_OP_LINEAR,
        mg_dtype=MG_DTYPE_BF16,
        inputs=["dense_in"],
        outputs=["dense_out"],
        effects=EffectSpec(reads=("dense_in",), writes=("dense_out",)),
    )
    combined_g = MeshIRGraph(
        nodes=[dispatch_node, dense_node, combine_node],
        values=vals,
    )
    combined_g.build_partial_order()
    assert combined_g.are_independent(1, 0) is True
    assert combined_g.are_independent(1, 2) is True

    owner = ScopedWorkspaceOwner()
    b0 = owner.acquire_buffer(plan.workspace_plan, stream_key="moe_0")
    b1 = owner.acquire_buffer(plan.workspace_plan, stream_key="moe_1")
    assert b0.data_ptr() != b1.data_ptr()
    assert plan.plan_digest() == build_ep_ipc_compiled_plan().plan_digest()


@pytest.mark.parametrize("sizes", ([4, 4], [3, 5], [0, 6]))
@pytest.mark.parametrize("with_extra_scales", (False, True))
def test_cpu_sim_2rank_dispatch_and_combine_exactness(
    sizes: list[int],
    with_extra_scales: bool,
) -> None:
    m0, m1 = sizes
    total_m = m0 + m1
    hidden = 256
    topk = 4

    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=32,
        max_hidden_bytes=1024,
        dp_world_size=2,
        sizes_provider=lambda _n: list(sizes),
    )

    gen = torch.Generator().manual_seed(1234 + m0 * 7 + int(with_extra_scales))

    for step in range(3):
        if with_extra_scales:
            a0 = torch.randint(
                0, 256, (m0, hidden // 2), dtype=torch.uint8, generator=gen
            )
            a1 = torch.randint(
                0, 256, (m1, hidden // 2), dtype=torch.uint8, generator=gen
            )
            s0 = torch.randint(
                1, 120, (m0, hidden // 16), dtype=torch.uint8, generator=gen
            ).view(torch.float8_e4m3fn)
            s1 = torch.randint(
                1, 120, (m1, hidden // 16), dtype=torch.uint8, generator=gen
            ).view(torch.float8_e4m3fn)
            extras0 = [s0]
            extras1 = [s1]
        else:
            a0 = torch.randn((m0, hidden), dtype=torch.bfloat16, generator=gen)
            a1 = torch.randn((m1, hidden), dtype=torch.bfloat16, generator=gen)
            s0 = s1 = None
            extras0 = extras1 = None

        w0 = torch.rand((m0, topk), dtype=torch.float32, generator=gen)
        w1 = torch.rand((m1, topk), dtype=torch.float32, generator=gen)
        i0 = torch.randint(0, 8, (m0, topk), dtype=torch.int64, generator=gen)
        i1 = torch.randint(0, 8, (m1, topk), dtype=torch.int64, generator=gen)

        res0, res1 = _run_two_ranks(
            partial(mgr0.dispatch, a0, w0, i0, extra_tensors=extras0),
            partial(mgr1.dispatch, a1, w1, i1, extra_tensors=extras1),
        )

        exp_a = torch.cat([a0, a1], dim=0)
        exp_w = torch.cat([w0, w1], dim=0)
        exp_i = torch.cat([i0, i1], dim=0)

        for res in (res0, res1):
            if with_extra_scales:
                got_a, got_w, got_i, got_extras = res
                assert len(got_extras) == 1
                exp_s = torch.cat([s0.view(torch.uint8), s1.view(torch.uint8)], dim=0)
                assert torch.equal(got_extras[0].view(torch.uint8), exp_s)
            else:
                got_a, got_w, got_i = res
            assert torch.equal(got_a, exp_a)
            assert torch.equal(got_w, exp_w)
            assert torch.equal(got_i, exp_i)

        partial0 = torch.randn((total_m, hidden), dtype=torch.bfloat16, generator=gen)
        partial1 = torch.randn((total_m, hidden), dtype=torch.bfloat16, generator=gen)
        out0 = torch.empty((m0, hidden), dtype=torch.bfloat16)
        out1 = torch.empty((m1, hidden), dtype=torch.bfloat16)

        ret0, ret1 = _run_two_ranks(
            partial(mgr0.combine_into_output, partial0, out0),
            partial(mgr1.combine_into_output, partial1, out1),
        )
        assert ret0.data_ptr() == out0.data_ptr()
        assert ret1.data_ptr() == out1.data_ptr()

        expected_sum = partial0 + partial1
        assert torch.equal(out0, expected_sum[:m0])
        assert torch.equal(out1, expected_sum[m0:])
        assert int(mgr0.ctrl_local[0].item()) == step + 1
        assert int(mgr1.ctrl_local[2].item()) == step + 1


def test_cpu_sim_dispatch_router_logits_and_prepare_finalize() -> None:
    sizes = [2, 3]
    hidden = 128
    num_experts = 8
    topk = 2

    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=16,
        max_hidden_bytes=1024,
        dp_world_size=2,
        bundle_digest="deadbeef12345678",
        sizes_provider=lambda _n: list(sizes),
    )

    moe_cfg = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(ep_size=2, is_sequence_parallel=False)
    )
    pf0 = build_moe_prepare_finalize(
        moe_cfg,
        None,
        None,
        mgr0,
        False,
        ep_size=2,
        wire_codec="bf16",
        bundle_digest="deadbeef12345678",
    )
    pf1 = build_moe_prepare_finalize(
        moe_cfg,
        None,
        None,
        mgr1,
        False,
        ep_size=2,
        wire_codec="bf16",
        bundle_digest="deadbeef12345678",
    )

    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEQuantConfig,
        FusedMoEQuantDesc,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP,
    )

    unquant_desc = FusedMoEQuantDesc(dtype=None)
    qcfg = FusedMoEQuantConfig(
        _a1=unquant_desc, _a2=unquant_desc, _w1=unquant_desc, _w2=unquant_desc
    )
    gen = torch.Generator().manual_seed(99)
    x0 = torch.randn((sizes[0], hidden), dtype=torch.bfloat16, generator=gen)
    x1 = torch.randn((sizes[1], hidden), dtype=torch.bfloat16, generator=gen)
    tw0 = torch.rand((sizes[0], topk), dtype=torch.float32, generator=gen)
    tw1 = torch.rand((sizes[1], topk), dtype=torch.float32, generator=gen)
    ti0 = torch.randint(0, num_experts, (sizes[0], topk), dtype=torch.int64)
    ti1 = torch.randint(0, num_experts, (sizes[1], topk), dtype=torch.int64)

    p0, p1 = _run_two_ranks(
        lambda: pf0.prepare(x0, tw0, ti0, num_experts, None, False, qcfg, True),
        lambda: pf1.prepare(x1, tw1, ti1, num_experts, None, False, qcfg, True),
    )
    assert torch.equal(p0[0], torch.cat([x0, x1], dim=0))
    assert torch.equal(p1[0], torch.cat([x0, x1], dim=0))

    # Also test packed activation + scale dispatch through build_moe_prepare_finalize
    packed_prog = SimpleNamespace(
        pack=lambda a: (
            a.view(torch.uint8)[:, : hidden // 2],
            [a.view(torch.uint8)[:, : hidden // 16]],
        ),
        prepare_scales=lambda scales: scales[0].view(torch.float8_e4m3fn),
    )
    qcfg_packed = FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(dtype="nvfp4"),
        _a2=unquant_desc,
        _w1=unquant_desc,
        _w2=unquant_desc,
        activation_program=packed_prog,
    )
    pk0, pk1 = _run_two_ranks(
        lambda: pf0.prepare(
            x0, tw0, ti0, num_experts, None, False, qcfg_packed, False
        ),
        lambda: pf1.prepare(
            x1, tw1, ti1, num_experts, None, False, qcfg_packed, False
        ),
    )
    exp_pk_a = torch.cat(
        [
            x0.view(torch.uint8)[:, : hidden // 2],
            x1.view(torch.uint8)[:, : hidden // 2],
        ],
        dim=0,
    )
    exp_pk_s = torch.cat(
        [
            x0.view(torch.uint8)[:, : hidden // 16],
            x1.view(torch.uint8)[:, : hidden // 16],
        ],
        dim=0,
    )
    assert torch.equal(pk0[0], exp_pk_a)
    assert torch.equal(pk1[0], exp_pk_a)
    assert torch.equal(pk0[1].view(torch.uint8), exp_pk_s)
    assert torch.equal(pk1[1].view(torch.uint8), exp_pk_s)

    fused0 = torch.randn((sum(sizes), hidden), dtype=torch.bfloat16, generator=gen)
    fused1 = torch.randn((sum(sizes), hidden), dtype=torch.bfloat16, generator=gen)
    out0 = torch.empty_like(x0)
    out1 = torch.empty_like(x1)
    reducer = TopKWeightAndReduceNoOP()

    _run_two_ranks(
        lambda: pf0.finalize(out0, fused0, p0[4], p0[3], False, reducer),
        lambda: pf1.finalize(out1, fused1, p1[4], p1[3], False, reducer),
    )
    exp_full = fused0 + fused1
    assert torch.equal(out0, exp_full[: sizes[0]])
    assert torch.equal(out1, exp_full[sizes[0] :])

    # Also exercise monolithic dispatch_router_logits + combine
    pf_mono0 = build_moe_prepare_finalize(moe_cfg, None, None, mgr0, True)
    pf_mono1 = build_moe_prepare_finalize(moe_cfg, None, None, mgr1, True)
    rl0 = torch.randn((sizes[0], num_experts), dtype=torch.bfloat16, generator=gen)
    rl1 = torch.randn((sizes[1], num_experts), dtype=torch.bfloat16, generator=gen)
    mp0, mp1 = _run_two_ranks(
        lambda: pf_mono0.prepare(x0, rl0, qcfg, defer_input_quant=True),
        lambda: pf_mono1.prepare(x1, rl1, qcfg, defer_input_quant=True),
    )
    assert torch.equal(mp0[2], torch.cat([rl0, rl1], dim=0))
    assert torch.equal(mp1[2], torch.cat([rl0, rl1], dim=0))

    c0, c1 = _run_two_ranks(
        lambda: pf_mono0.finalize(exp_full),
        lambda: pf_mono1.finalize(exp_full),
    )
    assert torch.equal(c0, exp_full[: sizes[0]] + exp_full[: sizes[0]])
    assert torch.equal(c1, exp_full[sizes[0] :] + exp_full[sizes[0] :])


def test_fail_closed_invalid_ep_size_wire_codec_capacity_and_missing_lib(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for bad_ep in (1, 4):
        with pytest.raises((EpIpcPlanError, NoFeasiblePlanError, ValueError)):
            build_ep_ipc_compiled_plan(ep_size=bad_ep)
        with pytest.raises((EpIpcPlanError, NoFeasiblePlanError, ValueError)):
            MeshIpcP2pEpAll2AllManager.create_cpu_pair(ep_size=bad_ep)
        with pytest.raises((EpIpcPlanError, NoFeasiblePlanError, ValueError)):
            build_all2all_manager(None, None, None, None, ep_size=bad_ep)

    for bad_wire in ("had_int4_wire_v1", "sel_top2_had_int4_wire_v1", "bogus"):
        with pytest.raises((EpIpcPlanError, NoFeasiblePlanError, ValueError)):
            build_ep_ipc_compiled_plan(wire_codec=bad_wire)
        with pytest.raises((EpIpcPlanError, NoFeasiblePlanError, ValueError)):
            MeshIpcP2pEpAll2AllManager.create_cpu_pair(wire_codec=bad_wire)
        with pytest.raises((EpIpcPlanError, NoFeasiblePlanError, ValueError)):
            build_all2all_manager(None, None, None, None, wire_codec=bad_wire)

    mgr0, _ = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=4,
        max_hidden_bytes=128,
        dp_world_size=2,
        bundle_digest="aaaabbbbccccdddd",
        sizes_provider=lambda _n: [3, 3],
    )
    with pytest.raises(EpIpcPlanError):
        build_moe_prepare_finalize(None, None, None, object(), False)
    with pytest.raises(EpIpcPlanError):
        build_moe_prepare_finalize(
            None, None, None, mgr0, False, bundle_digest="1111222233334444"
        )
    with pytest.raises(EpIpcPlanError, match="max_tokens"):
        mgr0.dispatch(
            torch.zeros((3, 16), dtype=torch.bfloat16),
            torch.zeros((3, 2), dtype=torch.float32),
            torch.zeros((3, 2), dtype=torch.int64),
        )

    missing_so = tmp_path / "nonexistent_libsm120_ep_ipc.so"
    monkeypatch.setattr(
        sm120_ep_ipc,
        "_candidate_lib_paths",
        lambda _p=None: (missing_so,),
    )
    with pytest.raises(RuntimeError, match="libsm120_ep_ipc.so"):
        load_sm120_ep_ipc_lib()


def test_cuda_source_contract_contains_system_scope_ptx() -> None:
    cu_path = Path(sm120_ep_ipc.__file__).resolve().parent / "csrc" / "sm120_ep_ipc.cu"
    src = cu_path.read_text()
    for token in (
        "__threadfence_system",
        "st.release.sys.global.u32",
        "ld.acquire.sys.global.u32",
        "nanosleep.u32",
        "__hadd2",
        "sm120_ep_ipc_push_u8",
        "sm120_ep_ipc_dispatch_push_4",
        "sm120_ep_ipc_wait_and_bump",
        "sm120_ep_ipc_combine_push_bf16",
        "sm120_ep_ipc_combine_add_bf16",
    ):
        assert token in src
