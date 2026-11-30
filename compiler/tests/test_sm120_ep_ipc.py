# SPDX-License-Identifier: Apache-2.0
"""Tests for SM120 CUDA-IPC P2P EP=2 Entry-B plan, runtime manager, and P6 hooks."""

from __future__ import annotations

import inspect
import math
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from mesh_compiler import sm120_ep_ipc
from mesh_compiler.codec_registry import (
    EffectSpec,
    ExecCodomain,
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
    DEFAULT_MIN_COMPRESS_BYTES,
    EpIpcPlanError,
    MeshIpcP2pEpAll2AllManager,
    _bind_lib_symbols,
    build_all2all_manager,
    build_ep_ipc_compiled_plan,
    build_moe_prepare_finalize,
    compact_peer_mask_cpu,
    decode_combine_fwht64,
    encode_combine_fwht64,
    fwht64_orthonormal,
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
    # Exceeding staging window max_tokens fails closed during CUDA graph capture
    # (eager execution transparently strip-mines across tile_rows).
    mgr0._backend = "cuda"  # type: ignore[assignment]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(EpIpcPlanError, match="max_tokens"):
        mgr0.dispatch(
            torch.zeros((3, 16), dtype=torch.bfloat16),
            torch.zeros((3, 2), dtype=torch.float32),
            torch.zeros((3, 2), dtype=torch.int64),
        )
    mgr0._backend = "cpu_sim"  # type: ignore[assignment]

    for bad_flag in ("auto", 1, 0):
        with pytest.raises((EpIpcPlanError, NoFeasiblePlanError, ValueError)):
            MeshIpcP2pEpAll2AllManager.create_cpu_pair(
                enable_peer_compaction=bad_flag  # type: ignore[arg-type]
            )
        with pytest.raises((EpIpcPlanError, NoFeasiblePlanError, ValueError)):
            build_all2all_manager(
                None,
                None,
                None,
                None,
                enable_peer_compaction=bad_flag,  # type: ignore[arg-type]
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
    cu_path = (
        Path(sm120_ep_ipc.__file__).resolve().parent / "csrc" / "sm120_ep_ipc.cu"
    )
    src = cu_path.read_text()
    for token in (
        "__threadfence_system",
        "st.release.sys.global.u32",
        "ld.acquire.sys.global.u32",
        "nanosleep.u32",
        "__hadd2",
        "__shfl_xor_sync",
        "__ballot_sync",
        "__shfl_up_sync",
        "fwht64_warp_pair",
        "alignas(16)",
        "smem_tile",
        "uint4",
        "copy_smem_to_global_burst",
        "copy_global_to_smem_burst",
        "sm120_ep_ipc_copy_u8",
        "sm120_ep_ipc_push_u8",
        "sm120_ep_ipc_dispatch_push_4",
        "sm120_ep_ipc_dispatch_gather_push_4",
        "sm120_ep_ipc_wait_and_bump",
        "sm120_ep_ipc_combine_push_bf16",
        "sm120_ep_ipc_combine_add_bf16",
        "sm120_ep_ipc_combine_push_had8",
        "sm120_ep_ipc_combine_wait_add_had8",
        "sm120_ep_ipc_combine_wait_scatter_add_had8",
        "sm120_ep_ipc_combine_push_had6_pk",
        "sm120_ep_ipc_combine_wait_add_had6_pk",
        "sm120_ep_ipc_combine_wait_scatter_add_had6_pk",
        "sm120_ep_ipc_compact_peer_mask",
        "sm120_ep_ipc_scatter_add_bf16",
    ):
        assert token in src


def _compute_snr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    rf = ref.float()
    af = approx.float()
    sig = float(rf.pow(2).sum().item())
    err = float((rf - af).pow(2).sum().item())
    if err == 0.0:
        return math.inf
    return 10.0 * math.log10(max(sig, 1e-30) / err)


def _sim_ep2_local_moe(
    rank: int,
    x_all: torch.Tensor,
    w_all: torch.Tensor,
    ids_all: torch.Tensor,
    expert_map: torch.Tensor,
    expert_weights: torch.Tensor,
) -> torch.Tensor:
    m_tot, hidden = x_all.shape
    acc = torch.zeros((m_tot, hidden), dtype=torch.float32)
    ids_i64 = ids_all.to(torch.int64)
    w_f32 = w_all.to(torch.float32)
    for eid in range(int(expert_map.numel())):
        if int(expert_map[eid].item()) < 0:
            continue
        mask = ids_i64 == eid
        if not bool(mask.any().item()):
            continue
        tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
        y_e = (x_all[tok_idx].float() @ expert_weights[eid].t()).to(
            torch.bfloat16
        ).float()
        acc.index_add_(0, tok_idx, y_e * w_f32[tok_idx, slot_idx].unsqueeze(-1))
    return acc.to(torch.bfloat16)


@pytest.mark.parametrize(
    ("wire_codec", "expected_cid", "expected_ratio"),
    (
        ("had_int8", "had_int8_wire_v1", 16.0 / 8.5),
        ("had_int6_pk", "had_int6_wire_v1", 16.0 / 6.5),
    ),
)
def test_build_ep_ipc_compiled_plan_compressed_codecs(
    wire_codec: str, expected_cid: str, expected_ratio: float
) -> None:
    plan = build_ep_ipc_compiled_plan(
        max_tokens=512,
        hidden_dim=2816,
        topk=8,
        wire_codec=wire_codec,
    )
    plan.verify()
    assert plan.contract.numerics is NumericsContract.APPROX_VARIANT
    dispatch_node, combine_node = plan.ir_graph.nodes
    assert dispatch_node.numerics is NumericsContract.BIT_EXACT
    assert combine_node.numerics is NumericsContract.APPROX_VARIANT
    assert combine_node.attrs["codec_id"] == expected_cid
    assert combine_node.attrs["exec_codomain"] == int(ExecCodomain.MPP_I8)
    assert combine_node.attrs["min_compress_bytes"] == DEFAULT_MIN_COMPRESS_BYTES
    assert combine_node.attrs["wire_compression_ratio"] == pytest.approx(
        expected_ratio
    )


def test_fwht64_orthonormal_roundtrip_and_packet_sizes() -> None:
    gen = torch.Generator().manual_seed(77)
    x = torch.randn((4, 256), dtype=torch.bfloat16, generator=gen)
    rot = fwht64_orthonormal(x)
    rec = fwht64_orthonormal(rot)
    assert torch.allclose(rec, x.float(), atol=1e-5, rtol=1e-5)

    pkt8 = encode_combine_fwht64(x, "had_int8")
    assert pkt8.numel() == 4 * (256 // 64) * 68
    dec8 = decode_combine_fwht64(pkt8, "had_int8", 4, 256)
    assert _compute_snr_db(x, dec8) > 38.0

    pkt6 = encode_combine_fwht64(x, "had_int6_pk")
    assert pkt6.numel() == 4 * (256 // 64) * 52
    dec6 = decode_combine_fwht64(pkt6, "had_int6_pk", 4, 256)
    assert _compute_snr_db(x, dec6) > 28.0


@pytest.mark.parametrize(
    ("wire_codec", "min_snr_db", "expected_ratio"),
    (
        ("had_int8", 38.0, 128.0 / 68.0),
        ("had_int6_pk", 28.0, 128.0 / 52.0),
    ),
)
def test_cpu_sim_compressed_fwht64_combine_and_decode_threshold(
    wire_codec: str, min_snr_db: float, expected_ratio: float
) -> None:
    hidden = 2048  # 128 * 2048 * 2 = 524,288 B == 512 KiB
    m_prefill = 128
    m_decode = 32  # 32 * 2048 * 2 = 131,072 B < 512 KiB -> direct BF16

    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=2 * m_prefill,
        max_hidden_bytes=hidden * 2,
        dp_world_size=2,
        wire_codec=wire_codec,
        min_compress_bytes=512 * 1024,
        sizes_provider=lambda m: [m, m],
    )
    gen = torch.Generator().manual_seed(2026 + len(wire_codec))

    # 1. Decode below min_compress_bytes -> bit-exact BF16 path
    p0_dec = torch.randn((2 * m_decode, hidden), dtype=torch.bfloat16, generator=gen)
    p1_dec = torch.randn((2 * m_decode, hidden), dtype=torch.bfloat16, generator=gen)
    o0_dec = torch.empty((m_decode, hidden), dtype=torch.bfloat16)
    o1_dec = torch.empty((m_decode, hidden), dtype=torch.bfloat16)
    _run_two_ranks(
        partial(mgr0.combine_into_output, p0_dec, o0_dec),
        partial(mgr1.combine_into_output, p1_dec, o1_dec),
    )
    assert mgr0.last_combine_codec_used == "bf16"
    assert mgr1.last_combine_codec_used == "bf16"
    assert mgr0.last_combine_wire_bytes == m_decode * hidden * 2
    assert torch.equal(o0_dec, p0_dec[:m_decode] + p1_dec[:m_decode])
    assert torch.equal(o1_dec, p0_dec[m_decode:] + p1_dec[m_decode:])

    # 2. Prefill >= min_compress_bytes -> compressed FWHT-64 combine
    p0_pre = torch.randn((2 * m_prefill, hidden), dtype=torch.bfloat16, generator=gen)
    p1_pre = torch.randn((2 * m_prefill, hidden), dtype=torch.bfloat16, generator=gen)
    o0_pre = torch.empty((m_prefill, hidden), dtype=torch.bfloat16)
    o1_pre = torch.empty((m_prefill, hidden), dtype=torch.bfloat16)
    _run_two_ranks(
        partial(mgr0.combine_into_output, p0_pre, o0_pre),
        partial(mgr1.combine_into_output, p1_pre, o1_pre),
    )
    assert mgr0.last_combine_codec_used == wire_codec
    assert mgr1.last_combine_codec_used == wire_codec
    ratio0 = (
        mgr0.last_combine_bf16_baseline_bytes / mgr0.last_combine_wire_bytes
    )
    assert ratio0 == pytest.approx(expected_ratio, rel=1e-4)

    ref0 = (p0_pre[:m_prefill].float() + p1_pre[:m_prefill].float()).to(
        torch.bfloat16
    )
    ref1 = (p0_pre[m_prefill:].float() + p1_pre[m_prefill:].float()).to(
        torch.bfloat16
    )
    assert _compute_snr_db(ref0, o0_pre) > min_snr_db
    assert _compute_snr_db(ref1, o1_pre) > min_snr_db


def test_cpu_sim_token_routed_peer_compaction_local_and_mixed() -> None:
    hidden = 256
    topk = 2
    num_experts = 8
    emap0 = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32)
    emap1 = torch.tensor([-1, -1, -1, -1, 0, 1, 2, 3], dtype=torch.int32)

    gen = torch.Generator().manual_seed(314)
    expert_weights = torch.randn(
        (num_experts, hidden, hidden), dtype=torch.float32, generator=gen
    ) / math.sqrt(hidden)

    # Case A: 100% local-only tokens on both ranks -> 0 peer bytes sent!
    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=32,
        max_hidden_bytes=hidden * 2,
        dp_world_size=2,
        sizes_provider=lambda _m: [6, 6],
    )
    x0 = torch.randn((6, hidden), dtype=torch.bfloat16, generator=gen)
    x1 = torch.randn((6, hidden), dtype=torch.bfloat16, generator=gen)
    w0 = torch.rand((6, topk), dtype=torch.float32, generator=gen)
    w1 = torch.rand((6, topk), dtype=torch.float32, generator=gen)
    ids0_local = torch.randint(0, 4, (6, topk), dtype=torch.int64, generator=gen)
    ids1_local = torch.randint(4, 8, (6, topk), dtype=torch.int64, generator=gen)

    d0, d1 = _run_two_ranks(
        partial(mgr0.dispatch, x0, w0, ids0_local, expert_map=emap0),
        partial(mgr1.dispatch, x1, w1, ids1_local, expert_map=emap1),
    )
    assert mgr0.last_dispatch_wire_bytes == 0
    assert mgr1.last_dispatch_wire_bytes == 0
    assert mgr0.last_peer_tokens_sent == 0
    assert mgr1.last_peer_tokens_sent == 0
    assert d0[0].shape[0] == 6
    assert d1[0].shape[0] == 6

    part0 = _sim_ep2_local_moe(0, d0[0], d0[1], d0[2], emap0, expert_weights)
    part1 = _sim_ep2_local_moe(1, d1[0], d1[1], d1[2], emap1, expert_weights)
    out0 = torch.empty_like(x0)
    out1 = torch.empty_like(x1)
    _run_two_ranks(
        partial(mgr0.combine_into_output, part0, out0),
        partial(mgr1.combine_into_output, part1, out1),
    )
    assert mgr0.last_combine_wire_bytes == 0
    assert mgr1.last_combine_wire_bytes == 0
    assert torch.equal(out0, part0)
    assert torch.equal(out1, part1)

    # Case B: Mixed local + peer + hybrid tokens -> bit-exact match vs uncompacted!
    mgr_ref0, mgr_ref1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=32,
        max_hidden_bytes=hidden * 2,
        dp_world_size=2,
        sizes_provider=lambda _m: [8, 6],
    )
    mgr_cmp0, mgr_cmp1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=32,
        max_hidden_bytes=hidden * 2,
        dp_world_size=2,
        sizes_provider=lambda _m: [8, 6],
    )
    xm0 = torch.randn((8, hidden), dtype=torch.bfloat16, generator=gen)
    xm1 = torch.randn((6, hidden), dtype=torch.bfloat16, generator=gen)
    wm0 = torch.rand((8, topk), dtype=torch.float32, generator=gen)
    wm1 = torch.rand((6, topk), dtype=torch.float32, generator=gen)
    # Rank 0: rows 0,2,5,7 local-only; rows 1,4 peer-only; rows 3,6 mixed
    ids_m0 = torch.tensor(
        [
            [0, 1],
            [4, 5],
            [2, 3],
            [0, 6],
            [7, 4],
            [1, 1],
            [5, 2],
            [3, 0],
        ],
        dtype=torch.int64,
    )
    # Rank 1: rows 0,3,5 local-only; rows 1,2,4 peer/mixed
    ids_m1 = torch.tensor(
        [
            [4, 5],
            [0, 4],
            [1, 2],
            [6, 7],
            [7, 3],
            [5, 6],
        ],
        dtype=torch.int64,
    )
    assert torch.equal(
        compact_peer_mask_cpu(ids_m0, emap0),
        torch.tensor([1, 3, 4, 6], dtype=torch.int32),
    )
    assert torch.equal(
        compact_peer_mask_cpu(ids_m1, emap1),
        torch.tensor([1, 2, 4], dtype=torch.int32),
    )

    # Uncompacted reference
    rd0, rd1 = _run_two_ranks(
        partial(mgr_ref0.dispatch, xm0, wm0, ids_m0),
        partial(mgr_ref1.dispatch, xm1, wm1, ids_m1),
    )
    rp0 = _sim_ep2_local_moe(0, rd0[0], rd0[1], rd0[2], emap0, expert_weights)
    rp1 = _sim_ep2_local_moe(1, rd1[0], rd1[1], rd1[2], emap1, expert_weights)
    ref_out0 = torch.empty_like(xm0)
    ref_out1 = torch.empty_like(xm1)
    _run_two_ranks(
        partial(mgr_ref0.combine_into_output, rp0, ref_out0),
        partial(mgr_ref1.combine_into_output, rp1, ref_out1),
    )

    # Compacted execution
    cd0, cd1 = _run_two_ranks(
        partial(mgr_cmp0.dispatch, xm0, wm0, ids_m0, expert_map=emap0),
        partial(mgr_cmp1.dispatch, xm1, wm1, ids_m1, expert_map=emap1),
    )
    assert mgr_cmp0.last_peer_tokens_sent == 4
    assert mgr_cmp1.last_peer_tokens_sent == 3
    assert mgr_cmp0.last_dispatch_wire_bytes < mgr_ref0.last_dispatch_wire_bytes
    assert mgr_cmp1.last_dispatch_wire_bytes < mgr_ref1.last_dispatch_wire_bytes
    assert cd0[0].shape[0] == 8 + 3
    assert cd1[0].shape[0] == 6 + 4

    cp0 = _sim_ep2_local_moe(0, cd0[0], cd0[1], cd0[2], emap0, expert_weights)
    cp1 = _sim_ep2_local_moe(1, cd1[0], cd1[1], cd1[2], emap1, expert_weights)
    cmp_out0 = torch.empty_like(xm0)
    cmp_out1 = torch.empty_like(xm1)
    _run_two_ranks(
        partial(mgr_cmp0.combine_into_output, cp0, cmp_out0),
        partial(mgr_cmp1.combine_into_output, cp1, cmp_out1),
    )
    assert mgr_cmp0.last_combine_wire_bytes == 3 * hidden * 2
    assert mgr_cmp1.last_combine_wire_bytes == 4 * hidden * 2
    assert torch.equal(cmp_out0, ref_out0)
    assert torch.equal(cmp_out1, ref_out1)


def test_cpu_sim_compaction_with_compressed_had6_pk_combine() -> None:
    hidden = 2048
    m_local = 192
    topk = 2
    emap0 = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    emap1 = torch.tensor([-1, -1, 0, 1], dtype=torch.int32)
    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=2 * m_local,
        max_hidden_bytes=hidden * 2,
        dp_world_size=2,
        wire_codec="had_int6_pk",
        min_compress_bytes=512 * 1024,
        sizes_provider=lambda _m: [m_local, m_local],
    )
    gen = torch.Generator().manual_seed(909)
    x0 = torch.randn((m_local, hidden), dtype=torch.bfloat16, generator=gen)
    x1 = torch.randn((m_local, hidden), dtype=torch.bfloat16, generator=gen)
    w0 = torch.rand((m_local, topk), dtype=torch.float32, generator=gen)
    w1 = torch.rand((m_local, topk), dtype=torch.float32, generator=gen)
    # 160 peer-routed tokens -> 160 * 2048 * 2 = 640 KiB >= 512 KiB
    ids0 = torch.zeros((m_local, topk), dtype=torch.int64)
    ids0[:160, 0] = 2
    ids1 = torch.full((m_local, topk), 2, dtype=torch.int64)
    ids1[:160, 0] = 0

    d0, _d1 = _run_two_ranks(
        partial(mgr0.dispatch, x0, w0, ids0, expert_map=emap0),
        partial(mgr1.dispatch, x1, w1, ids1, expert_map=emap1),
    )
    assert mgr0.last_peer_tokens_sent == 160
    assert mgr1.last_peer_tokens_sent == 160
    assert d0[0].shape[0] == m_local + 160

    part0 = torch.randn((m_local + 160, hidden), dtype=torch.bfloat16, generator=gen)
    part1 = torch.randn((m_local + 160, hidden), dtype=torch.bfloat16, generator=gen)
    out0 = torch.empty_like(x0)
    out1 = torch.empty_like(x1)
    _run_two_ranks(
        partial(mgr0.combine_into_output, part0, out0),
        partial(mgr1.combine_into_output, part1, out1),
    )
    assert mgr0.last_combine_codec_used == "had_int6_pk"
    assert mgr1.last_combine_codec_used == "had_int6_pk"
    ratio = mgr0.last_combine_bf16_baseline_bytes / mgr0.last_combine_wire_bytes
    assert ratio == pytest.approx(128.0 / 52.0, rel=1e-4)

    ref0 = part0[:m_local].clone()
    ref0[:160] = (ref0[:160].float() + part1[m_local:].float()).to(torch.bfloat16)
    ref1 = part1[:m_local].clone()
    ref1[:160] = (ref1[:160].float() + part0[m_local:].float()).to(torch.bfloat16)
    assert _compute_snr_db(ref0, out0) > 28.0
    assert _compute_snr_db(ref1, out1) > 28.0


def test_bind_lib_symbols_and_capture_skips_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = SimpleNamespace(
        sm120_ep_ipc_copy_u8=SimpleNamespace(),
        sm120_ep_ipc_push_u8=SimpleNamespace(),
        sm120_ep_ipc_dispatch_push_4=SimpleNamespace(),
        sm120_ep_ipc_dispatch_gather_push_4=SimpleNamespace(),
        sm120_ep_ipc_wait_and_bump=SimpleNamespace(),
        sm120_ep_ipc_combine_push_bf16=SimpleNamespace(),
        sm120_ep_ipc_combine_add_bf16=SimpleNamespace(),
        sm120_ep_ipc_combine_push_had8=SimpleNamespace(),
        sm120_ep_ipc_combine_wait_add_had8=SimpleNamespace(),
        sm120_ep_ipc_combine_wait_scatter_add_had8=SimpleNamespace(),
        sm120_ep_ipc_combine_push_had6_pk=SimpleNamespace(),
        sm120_ep_ipc_combine_wait_add_had6_pk=SimpleNamespace(),
        sm120_ep_ipc_combine_wait_scatter_add_had6_pk=SimpleNamespace(),
        sm120_ep_ipc_compact_peer_mask=SimpleNamespace(),
        sm120_ep_ipc_scatter_add_bf16=SimpleNamespace(),
        sm120_ep_ipc_dispatch_push_had6_pk=SimpleNamespace(),
        sm120_ep_ipc_dispatch_wait_decode_had6_pk=SimpleNamespace(),
    )
    _bind_lib_symbols(dummy)  # type: ignore[arg-type]
    assert len(dummy.sm120_ep_ipc_dispatch_gather_push_4.argtypes) == 24
    assert len(dummy.sm120_ep_ipc_combine_push_had8.argtypes) == 8
    assert len(dummy.sm120_ep_ipc_combine_wait_add_had8.argtypes) == 8
    assert len(dummy.sm120_ep_ipc_combine_wait_scatter_add_had8.argtypes) == 8
    assert len(dummy.sm120_ep_ipc_combine_push_had6_pk.argtypes) == 8
    assert len(dummy.sm120_ep_ipc_combine_wait_add_had6_pk.argtypes) == 8
    assert len(dummy.sm120_ep_ipc_combine_wait_scatter_add_had6_pk.argtypes) == 8
    assert len(dummy.sm120_ep_ipc_compact_peer_mask.argtypes) == 9
    assert len(dummy.sm120_ep_ipc_scatter_add_bf16.argtypes) == 6
    assert len(dummy.sm120_ep_ipc_dispatch_push_had6_pk.argtypes) == 16
    assert len(dummy.sm120_ep_ipc_dispatch_wait_decode_had6_pk.argtypes) == 7

    # Simulate CUDA stream capture check bypassing compaction cleanly
    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=16, max_hidden_bytes=256, sizes_provider=lambda _m: [4, 4]
    )
    mgr0._backend = "cuda"  # type: ignore[assignment]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    called: list[str] = []
    monkeypatch.setattr(
        mgr0,
        "_gather_segments",
        lambda tensors, *, is_sequence_parallel: (
            called.append("fixed") or list(tensors)
        ),
    )
    monkeypatch.setattr(
        mgr0,
        "_gather_segments_compacted",
        lambda *_a, **_kw: called.append("compacted") or [],
    )
    emap = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    mgr0.dispatch(
        torch.zeros((4, 128), dtype=torch.bfloat16),
        torch.zeros((4, 2), dtype=torch.float32),
        torch.full((4, 2), 2, dtype=torch.int64),
        expert_map=emap,
    )
    assert called == ["fixed"]
    mgr0.destroy()
    mgr1.destroy()


def test_prepare_finalize_modular_passes_expert_map_compaction() -> None:
    hidden = 128
    num_experts = 8
    topk = 2
    emap0 = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32)
    emap1 = torch.tensor([-1, -1, -1, -1, 0, 1, 2, 3], dtype=torch.int32)

    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=16,
        max_hidden_bytes=1024,
        dp_world_size=2,
        sizes_provider=lambda _n: [4, 4],
    )
    moe_cfg = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(ep_size=2, is_sequence_parallel=False)
    )
    pf0 = build_moe_prepare_finalize(moe_cfg, None, None, mgr0, False)
    pf1 = build_moe_prepare_finalize(moe_cfg, None, None, mgr1, False)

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
    gen = torch.Generator().manual_seed(515)
    x0 = torch.randn((4, hidden), dtype=torch.bfloat16, generator=gen)
    x1 = torch.randn((4, hidden), dtype=torch.bfloat16, generator=gen)
    tw0 = torch.rand((4, topk), dtype=torch.float32, generator=gen)
    tw1 = torch.rand((4, topk), dtype=torch.float32, generator=gen)
    # 1 peer token on rank 0 (row 2), 0 peer tokens on rank 1
    ti0 = torch.tensor([[0, 1], [2, 3], [4, 0], [1, 2]], dtype=torch.int64)
    ti1 = torch.tensor([[4, 5], [6, 7], [5, 6], [7, 4]], dtype=torch.int64)

    p0, p1 = _run_two_ranks(
        lambda: pf0.prepare(x0, tw0, ti0, num_experts, emap0, False, qcfg, True),
        lambda: pf1.prepare(x1, tw1, ti1, num_experts, emap1, False, qcfg, True),
    )
    assert mgr0.last_peer_tokens_sent == 1
    assert mgr1.last_peer_tokens_sent == 0
    assert p0[0].shape[0] == 4
    assert p1[0].shape[0] == 5

    fused0 = torch.randn((4, hidden), dtype=torch.bfloat16, generator=gen)
    fused1 = torch.randn((5, hidden), dtype=torch.bfloat16, generator=gen)
    out0 = torch.empty_like(x0)
    out1 = torch.empty_like(x1)
    reducer = TopKWeightAndReduceNoOP()
    _run_two_ranks(
        lambda: pf0.finalize(out0, fused0, p0[4], p0[3], False, reducer),
        lambda: pf1.finalize(out1, fused1, p1[4], p1[3], False, reducer),
    )
    exp0 = fused0.clone()
    exp0[2] = exp0[2] + fused1[4]
    assert torch.equal(out0, exp0)
    assert torch.equal(out1, fused1[:4])


@pytest.mark.parametrize("wire_codec", ("had_int8", "had_int6_pk"))
def test_cuda_compaction_and_compressed_combine_zero_scratch_zero_alloc(
    monkeypatch: pytest.MonkeyPatch,
    wire_codec: str,
) -> None:
    mgr_src = inspect.getsource(MeshIpcP2pEpAll2AllManager)
    assert "index_select" not in mgr_src
    assert "peer_scratch" not in mgr_src
    assert "_compact_self_i64" not in mgr_src
    assert "_compact_cnt_dev[0].item" not in mgr_src
    comp_src = inspect.getsource(
        MeshIpcP2pEpAll2AllManager._gather_segments_compacted
    )
    assert "torch.cat" not in comp_src

    m0, m1 = 160, 144
    p_self_sim, p_peer_sim = 140, 132
    hidden = 2048
    topk = 2
    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=512,
        max_hidden_bytes=hidden * 2,
        wire_codec=wire_codec,
        min_compress_bytes=512 * 1024,
        sizes_provider=lambda _m: [m0, m1],
    )
    mgr0._backend = "cuda"  # type: ignore[assignment]
    mgr0._compact_idx_buf = torch.empty((mgr0.max_tokens,), dtype=torch.int32)
    local_base = int(mgr0.symm_arena.data_ptr())
    peer_base = int(mgr0.peer_arena.data_ptr())
    ctrl_base = int(mgr0.ctrl_local.data_ptr())
    pc_off = mgr0._layout.peer_count_offset
    mgr0._local_dispatch_ptr = local_base + mgr0._layout.dispatch_offset
    mgr0._peer_dispatch_ptr = peer_base + mgr0._layout.dispatch_offset
    mgr0._local_combine_ptr = local_base + mgr0._layout.combine_offset
    mgr0._peer_combine_ptr = peer_base + mgr0._layout.combine_offset
    mgr0._local_dispatch_flag_ptr = local_base + mgr0._layout.dispatch_flag_offset
    mgr0._peer_dispatch_flag_ptr = peer_base + mgr0._layout.dispatch_flag_offset
    mgr0._local_combine_flag_ptr = local_base + mgr0._layout.combine_flag_offset
    mgr0._peer_combine_flag_ptr = peer_base + mgr0._layout.combine_flag_offset
    mgr0._local_peer_count_ptr = local_base + pc_off
    mgr0._peer_peer_count_ptr = peer_base + pc_off
    mgr0._dev_dispatch_seq_ptr = ctrl_base
    mgr0._dev_dispatch_done_ptr = ctrl_base + 4
    mgr0._dev_combine_seq_ptr = ctrl_base + 8
    mgr0._dev_combine_done_ptr = ctrl_base + 12
    monkeypatch.setattr(mgr0, "_cuda_stream_ptr", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    calls: list[str] = []
    gather_args: list[tuple[int | None, ...]] = []

    def _compact_mask(*_args) -> int:
        calls.append("compact_peer_mask")
        mgr0._compact_idx_buf[:p_self_sim].copy_(
            torch.arange(p_self_sim, dtype=torch.int32)
        )
        mgr0._compact_cnt_dev[0] = p_self_sim
        return 0

    def _gather_push(*args) -> int:
        calls.append("dispatch_gather_push_4")
        gather_args.append(tuple(getattr(a, "value", a) for a in args))
        mgr0._local_peer_count_view[0] = p_peer_sim
        return 0

    def _wait_bump(*_args) -> int:
        calls.append("wait_and_bump")
        return 0

    def _push_had(name: str):
        def _fn(*_args) -> int:
            calls.append(name)
            return 0

        return _fn

    def _wait_scatter(name: str):
        def _fn(*_args) -> int:
            calls.append(name)
            return 0

        return _fn

    mgr0._lib = SimpleNamespace(  # type: ignore[assignment]
        sm120_ep_ipc_compact_peer_mask=_compact_mask,
        sm120_ep_ipc_dispatch_gather_push_4=_gather_push,
        sm120_ep_ipc_wait_and_bump=_wait_bump,
        sm120_ep_ipc_combine_push_had8=_push_had("combine_push_had_int8"),
        sm120_ep_ipc_combine_push_had6_pk=_push_had("combine_push_had_int6_pk"),
        sm120_ep_ipc_combine_wait_scatter_add_had8=_wait_scatter(
            "combine_wait_scatter_add_had_int8"
        ),
        sm120_ep_ipc_combine_wait_scatter_add_had6_pk=_wait_scatter(
            "combine_wait_scatter_add_had_int6_pk"
        ),
        sm120_ep_ipc_combine_wait_add_had8=_wait_scatter("unexpected_wait_add_had8"),
        sm120_ep_ipc_combine_wait_add_had6_pk=_wait_scatter(
            "unexpected_wait_add_had6_pk"
        ),
        sm120_ep_ipc_scatter_add_bf16=_wait_scatter("unexpected_scatter_bf16"),
    )

    x0 = torch.randn((m0, hidden), dtype=torch.bfloat16)
    tw0 = torch.rand((m0, topk), dtype=torch.float32)
    ti0 = torch.zeros((m0, topk), dtype=torch.int64)
    emap0 = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    partial = torch.randn((m0 + p_peer_sim, hidden), dtype=torch.bfloat16)
    out = torch.empty((m0, hidden), dtype=torch.bfloat16)

    empty_calls: list[tuple[Any, ...]] = []
    cat_calls: list[tuple[Any, ...]] = []
    orig_empty = torch.empty
    orig_cat = torch.cat

    def _spy_empty(*args, **kwargs):
        empty_calls.append(args)
        return orig_empty(*args, **kwargs)

    def _spy_cat(*args, **kwargs):
        cat_calls.append(args)
        return orig_cat(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _spy_empty)
    monkeypatch.setattr(torch, "cat", _spy_cat)

    d_res = mgr0.dispatch(x0, tw0, ti0, expert_map=emap0)
    assert len(d_res) == 3
    d_a, d_w, d_i = d_res
    assert empty_calls == []
    assert cat_calls == []
    assert calls == [
        "compact_peer_mask",
        "dispatch_gather_push_4",
        "wait_and_bump",
    ]
    assert mgr0.last_peer_tokens_sent == p_self_sim
    assert mgr0.last_peer_tokens_received == p_peer_sim

    g_vals = gather_args[0]
    row_bytes0 = hidden * 2
    # Segment 0: local_dst at seg_off=0, peer_dst at seg_off + m1 * row_bytes0
    assert g_vals[1] == mgr0._local_dispatch_ptr
    assert g_vals[2] == mgr0._peer_dispatch_ptr + m1 * row_bytes0
    assert g_vals[3] == row_bytes0
    # Device-resident peer count & peer symmetric header count dst
    assert g_vals[17] == int(mgr0._compact_cnt_dev.data_ptr())
    assert g_vals[18] == mgr0._peer_peer_count_ptr
    assert g_vals[19] == m0

    disp_lo = mgr0._local_dispatch_ptr
    disp_hi = disp_lo + mgr0.dispatch_capacity_bytes
    for t_view in (d_a, d_w, d_i):
        assert t_view.shape[0] == m0 + p_peer_sim
        assert disp_lo <= int(t_view.data_ptr()) < disp_hi

    calls.clear()
    mgr0.combine_into_output(partial, out)
    assert empty_calls == []
    assert calls == [
        f"combine_push_{wire_codec}",
        f"combine_wait_scatter_add_{wire_codec}",
    ]
    mgr0.destroy()
    mgr1.destroy()


def test_enable_peer_compaction_auto_gating_and_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden = 2048
    num_experts = 16
    emap0 = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1],
        dtype=torch.int32,
    )
    emap1 = torch.tensor(
        [-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7],
        dtype=torch.int32,
    )
    gen = torch.Generator().manual_seed(4242)
    m_local = 16
    x0 = torch.randn((m_local, hidden), dtype=torch.bfloat16, generator=gen)
    x1 = torch.randn((m_local, hidden), dtype=torch.bfloat16, generator=gen)

    # 1. Auto-gating (None): topk=2 compacts (0.25 >= 0.15), topk=8 skips (0.0039)
    mgr_auto0, mgr_auto1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=64,
        max_hidden_bytes=hidden * 2,
        enable_peer_compaction=None,
        sizes_provider=lambda _m: [m_local, m_local],
    )
    tw0_k2 = torch.rand((m_local, 2), dtype=torch.float32, generator=gen)
    tw1_k2 = torch.rand((m_local, 2), dtype=torch.float32, generator=gen)
    ti0_k2 = torch.zeros((m_local, 2), dtype=torch.int64)
    ti0_k2[:4, 0] = 8
    ti1_k2 = torch.full((m_local, 2), 8, dtype=torch.int64)
    ti1_k2[:3, 0] = 0

    d0_k2, d1_k2 = _run_two_ranks(
        partial(mgr_auto0.dispatch, x0, tw0_k2, ti0_k2, expert_map=emap0),
        partial(mgr_auto1.dispatch, x1, tw1_k2, ti1_k2, expert_map=emap1),
    )
    assert mgr_auto0.last_peer_tokens_sent == 4
    assert mgr_auto1.last_peer_tokens_sent == 3
    assert d0_k2[0].shape[0] == m_local + 3
    assert d1_k2[0].shape[0] == m_local + 4
    # Complete combine so next dispatch starts cleanly
    _run_two_ranks(
        partial(
            mgr_auto0.combine_into_output,
            torch.randn((m_local + 3, hidden), dtype=torch.bfloat16, generator=gen),
            torch.empty_like(x0),
        ),
        partial(
            mgr_auto1.combine_into_output,
            torch.randn((m_local + 4, hidden), dtype=torch.bfloat16, generator=gen),
            torch.empty_like(x1),
        ),
    )

    tw0_k8 = torch.rand((m_local, 8), dtype=torch.float32, generator=gen)
    tw1_k8 = torch.rand((m_local, 8), dtype=torch.float32, generator=gen)
    ti0_k8 = torch.zeros((m_local, 8), dtype=torch.int64)
    ti0_k8[:6, 0] = 8
    ti1_k8 = torch.full((m_local, 8), 8, dtype=torch.int64)
    ti1_k8[:5, 0] = 0

    d0_k8, d1_k8 = _run_two_ranks(
        partial(mgr_auto0.dispatch, x0, tw0_k8, ti0_k8, expert_map=emap0),
        partial(mgr_auto1.dispatch, x1, tw1_k8, ti1_k8, expert_map=emap1),
    )
    assert mgr_auto0._active_compaction is None
    assert mgr_auto1._active_compaction is None
    assert mgr_auto0.last_peer_tokens_sent == m_local
    assert mgr_auto1.last_peer_tokens_sent == m_local
    assert d0_k8[0].shape[0] == 2 * m_local
    assert d1_k8[0].shape[0] == 2 * m_local

    # Also verify CUDA dispatch routing at topk=8 under auto-gating (0 host syncs)
    mgr_auto0._backend = "cuda"  # type: ignore[assignment]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    routed: list[str] = []

    def _rec_fixed(tensors: list[torch.Tensor], *, is_sequence_parallel: bool):
        del is_sequence_parallel
        routed.append("fixed")
        return list(tensors)

    def _rec_compacted(*_a: Any, **_kw: Any) -> list[torch.Tensor]:
        routed.append("compacted")
        return []

    monkeypatch.setattr(mgr_auto0, "_gather_segments", _rec_fixed)
    monkeypatch.setattr(mgr_auto0, "_gather_segments_compacted", _rec_compacted)
    mgr_auto0.dispatch(x0, tw0_k8, ti0_k8, expert_map=emap0)
    assert routed == ["fixed"]
    mgr_auto0.destroy()
    mgr_auto1.destroy()

    # 2. Explicit enable_peer_compaction=True compacts even at topk=8
    #    (both bit-exact BF16 and SNR-verified had_int8 combine!)
    ew = torch.randn(
        (num_experts, hidden, hidden), dtype=torch.float32, generator=gen
    ) / math.sqrt(hidden)
    m_on = 160
    mgr_ref0, mgr_ref1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=2 * m_on,
        max_hidden_bytes=hidden * 2,
        enable_peer_compaction=False,
        sizes_provider=lambda _m: [m_on, m_on],
    )
    mgr_bf0, mgr_bf1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=2 * m_on,
        max_hidden_bytes=hidden * 2,
        wire_codec="bf16",
        enable_peer_compaction=True,
        sizes_provider=lambda _m: [m_on, m_on],
    )
    mgr_on0, mgr_on1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=2 * m_on,
        max_hidden_bytes=hidden * 2,
        wire_codec="had_int8",
        min_compress_bytes=512 * 1024,
        enable_peer_compaction=True,
        sizes_provider=lambda _m: [m_on, m_on],
    )
    xr0 = torch.randn((m_on, hidden), dtype=torch.bfloat16, generator=gen)
    xr1 = torch.randn((m_on, hidden), dtype=torch.bfloat16, generator=gen)
    twr0 = torch.rand((m_on, 8), dtype=torch.float32, generator=gen)
    twr1 = torch.rand((m_on, 8), dtype=torch.float32, generator=gen)
    tir0 = torch.zeros((m_on, 8), dtype=torch.int64)
    tir0[:140, 0] = 8
    tir1 = torch.full((m_on, 8), 8, dtype=torch.int64)
    tir1[:136, 0] = 0

    rd0, rd1 = _run_two_ranks(
        partial(mgr_ref0.dispatch, xr0, twr0, tir0, expert_map=emap0),
        partial(mgr_ref1.dispatch, xr1, twr1, tir1, expert_map=emap1),
    )
    assert mgr_ref0.last_peer_tokens_sent == m_on
    assert mgr_ref1.last_peer_tokens_sent == m_on
    rp0 = _sim_ep2_local_moe(0, rd0[0], rd0[1], rd0[2], emap0, ew)
    rp1 = _sim_ep2_local_moe(1, rd1[0], rd1[1], rd1[2], emap1, ew)
    ref_o0 = torch.empty_like(xr0)
    ref_o1 = torch.empty_like(xr1)
    _run_two_ranks(
        partial(mgr_ref0.combine_into_output, rp0, ref_o0),
        partial(mgr_ref1.combine_into_output, rp1, ref_o1),
    )

    bd0, bd1 = _run_two_ranks(
        partial(mgr_bf0.dispatch, xr0, twr0, tir0, expert_map=emap0),
        partial(mgr_bf1.dispatch, xr1, twr1, tir1, expert_map=emap1),
    )
    assert mgr_bf0.last_peer_tokens_sent == 140
    assert mgr_bf1.last_peer_tokens_sent == 136
    bp0 = _sim_ep2_local_moe(0, bd0[0], bd0[1], bd0[2], emap0, ew)
    bp1 = _sim_ep2_local_moe(1, bd1[0], bd1[1], bd1[2], emap1, ew)
    bf_o0 = torch.empty_like(xr0)
    bf_o1 = torch.empty_like(xr1)
    _run_two_ranks(
        partial(mgr_bf0.combine_into_output, bp0, bf_o0),
        partial(mgr_bf1.combine_into_output, bp1, bf_o1),
    )
    assert torch.equal(bf_o0, ref_o0)
    assert torch.equal(bf_o1, ref_o1)
    mgr_bf0.destroy()
    mgr_bf1.destroy()

    od0, od1 = _run_two_ranks(
        partial(mgr_on0.dispatch, xr0, twr0, tir0, expert_map=emap0),
        partial(mgr_on1.dispatch, xr1, twr1, tir1, expert_map=emap1),
    )
    assert mgr_on0.last_peer_tokens_sent == 140
    assert mgr_on1.last_peer_tokens_sent == 136
    assert od0[0].shape[0] == m_on + 136
    assert od1[0].shape[0] == m_on + 140
    op0 = _sim_ep2_local_moe(0, od0[0], od0[1], od0[2], emap0, ew)
    op1 = _sim_ep2_local_moe(1, od1[0], od1[1], od1[2], emap1, ew)
    on_o0 = torch.empty_like(xr0)
    on_o1 = torch.empty_like(xr1)
    _run_two_ranks(
        partial(mgr_on0.combine_into_output, op0, on_o0),
        partial(mgr_on1.combine_into_output, op1, on_o1),
    )
    assert mgr_on0.last_combine_codec_used == "had_int8"
    assert mgr_on1.last_combine_codec_used == "had_int8"
    assert _compute_snr_db(ref_o0, on_o0) > 38.0
    assert _compute_snr_db(ref_o1, on_o1) > 38.0

    # 3. Explicit enable_peer_compaction=False disables compaction even at topk=2
    mgr_off0, mgr_off1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=64,
        max_hidden_bytes=hidden * 2,
        enable_peer_compaction=False,
        sizes_provider=lambda _m: [m_local, m_local],
    )
    off0, off1 = _run_two_ranks(
        partial(mgr_off0.dispatch, x0, tw0_k2, ti0_k2, expert_map=emap0),
        partial(mgr_off1.dispatch, x1, tw1_k2, ti1_k2, expert_map=emap1),
    )
    assert mgr_off0._active_compaction is None
    assert mgr_off1._active_compaction is None
    assert off0[0].shape[0] == 2 * m_local
    assert off1[0].shape[0] == 2 * m_local
    mgr_ref0.destroy()
    mgr_ref1.destroy()
    mgr_on0.destroy()
    mgr_on1.destroy()
    mgr_off0.destroy()
    mgr_off1.destroy()


@pytest.mark.parametrize("use_monolithic", (False, True))
def test_prepare_commutes_nvfp4_quant_before_dispatch_and_rank_symmetric_gating(
    use_monolithic: bool,
) -> None:
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEQuantConfig,
        FusedMoEQuantDesc,
    )

    hidden = 256
    num_experts = 16
    topk = 4
    # Skewed ranks: m0=20 <= 96 and m1=80 <= 96, but sum(sizes)=100 > 96!
    # Both ranks MUST agree to commute NVFP4 quant before dispatch.
    skewed_large = [20, 80]
    skewed_small = [20, 40]  # sum=60 <= 96 -> both stay BF16!
    active_sizes = list(skewed_large)

    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=256,
        max_hidden_bytes=hidden * 2,
        dp_world_size=2,
        nvfp4_dispatch_min_m_post=96,
        sizes_provider=lambda _n: list(active_sizes),
    )
    moe_cfg = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(ep_size=2, is_sequence_parallel=False)
    )
    pf0 = build_moe_prepare_finalize(moe_cfg, None, None, mgr0, use_monolithic)
    pf1 = build_moe_prepare_finalize(moe_cfg, None, None, mgr1, use_monolithic)

    packed_prog = SimpleNamespace(
        pack=lambda a: (
            a.view(torch.uint8)[:, : hidden // 2].contiguous(),
            [a.view(torch.uint8)[:, : hidden // 16].contiguous()],
        ),
        prepare_scales=lambda scales: scales[0].view(torch.float8_e4m3fn),
    )
    nvfp4_desc = FusedMoEQuantDesc(dtype="nvfp4")
    qcfg_nvfp4 = FusedMoEQuantConfig(
        _a1=nvfp4_desc,
        _a2=nvfp4_desc,
        _w1=nvfp4_desc,
        _w2=nvfp4_desc,
        activation_program=packed_prog,
    )
    assert qcfg_nvfp4.use_nvfp4_w4a4 is True

    gen = torch.Generator().manual_seed(2027 + int(use_monolithic))
    m0, m1 = skewed_large
    x0 = torch.randn((m0, hidden), dtype=torch.bfloat16, generator=gen)
    x1 = torch.randn((m1, hidden), dtype=torch.bfloat16, generator=gen)

    if use_monolithic:
        rl0 = torch.randn((m0, num_experts), dtype=torch.float32, generator=gen)
        rl1 = torch.randn((m1, num_experts), dtype=torch.float32, generator=gen)
        r0, r1 = _run_two_ranks(
            lambda: pf0.prepare(x0, rl0, qcfg_nvfp4, defer_input_quant=True),
            lambda: pf1.prepare(x1, rl1, qcfg_nvfp4, defer_input_quant=True),
        )
        a0_out, s0_out, _ = r0
        a1_out, s1_out, _ = r1
    else:
        tw0 = torch.rand((m0, topk), dtype=torch.float32, generator=gen)
        tw1 = torch.rand((m1, topk), dtype=torch.float32, generator=gen)
        ti0 = torch.randint(0, num_experts, (m0, topk), dtype=torch.int64)
        ti1 = torch.randint(0, num_experts, (m1, topk), dtype=torch.int64)
        r0, r1 = _run_two_ranks(
            lambda: pf0.prepare(
                x0, tw0, ti0, num_experts, None, False, qcfg_nvfp4, True
            ),
            lambda: pf1.prepare(
                x1, tw1, ti1, num_experts, None, False, qcfg_nvfp4, True
            ),
        )
        a0_out, s0_out = r0[0], r0[1]
        a1_out, s1_out = r1[0], r1[1]

    exp_a = torch.cat(
        [
            x0.view(torch.uint8)[:, : hidden // 2],
            x1.view(torch.uint8)[:, : hidden // 2],
        ],
        dim=0,
    )
    exp_s = torch.cat(
        [
            x0.view(torch.uint8)[:, : hidden // 16],
            x1.view(torch.uint8)[:, : hidden // 16],
        ],
        dim=0,
    )
    for mgr, a_out, s_out in ((mgr0, a0_out, s0_out), (mgr1, a1_out, s1_out)):
        assert mgr.last_dispatch_quant_commuted is True
        assert mgr.last_dispatch_codec_used == "nvfp4_wire_v1"
        assert a_out.dtype == torch.uint8
        assert torch.equal(a_out, exp_a)
        assert s_out is not None
        assert torch.equal(s_out.view(torch.uint8), exp_s)
        assert mgr.last_dispatch_wire_bytes < mgr.last_dispatch_bf16_baseline_bytes

    # Below threshold (sum(sizes)=60 <= 96): both ranks stay BF16!
    active_sizes[:] = skewed_small
    sm0, sm1 = skewed_small
    sx0 = torch.randn((sm0, hidden), dtype=torch.bfloat16, generator=gen)
    sx1 = torch.randn((sm1, hidden), dtype=torch.bfloat16, generator=gen)
    if use_monolithic:
        srl0 = torch.randn((sm0, num_experts), dtype=torch.float32, generator=gen)
        srl1 = torch.randn((sm1, num_experts), dtype=torch.float32, generator=gen)
        sr0, sr1 = _run_two_ranks(
            lambda: pf0.prepare(sx0, srl0, qcfg_nvfp4, defer_input_quant=True),
            lambda: pf1.prepare(sx1, srl1, qcfg_nvfp4, defer_input_quant=True),
        )
        sa0, ss0 = sr0[0], sr0[1]
        sa1, ss1 = sr1[0], sr1[1]
    else:
        stw0 = torch.rand((sm0, topk), dtype=torch.float32, generator=gen)
        stw1 = torch.rand((sm1, topk), dtype=torch.float32, generator=gen)
        sti0 = torch.randint(0, num_experts, (sm0, topk), dtype=torch.int64)
        sti1 = torch.randint(0, num_experts, (sm1, topk), dtype=torch.int64)
        sr0, sr1 = _run_two_ranks(
            lambda: pf0.prepare(
                sx0, stw0, sti0, num_experts, None, False, qcfg_nvfp4, True
            ),
            lambda: pf1.prepare(
                sx1, stw1, sti1, num_experts, None, False, qcfg_nvfp4, True
            ),
        )
        sa0, ss0 = sr0[0], sr0[1]
        sa1, ss1 = sr1[0], sr1[1]

    exp_bf = torch.cat([sx0, sx1], dim=0)
    for mgr, a_out, s_out in ((mgr0, sa0, ss0), (mgr1, sa1, ss1)):
        assert mgr.last_dispatch_quant_commuted is False
        assert mgr.last_dispatch_codec_used == "bf16"
        assert a_out.dtype == torch.bfloat16
        assert s_out is None
        assert torch.equal(a_out, exp_bf)

    mgr0.destroy()
    mgr1.destroy()


def test_had6_pk_bf16_dispatch_threshold_snr_and_cuda_zero_alloc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden = 512
    topk = 8
    active_sizes = [8, 8]
    mgr0, mgr1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        max_tokens=128,
        max_hidden_bytes=hidden * 2,
        dp_world_size=2,
        wire_codec="had_int6_pk",
        dispatch_had6_min_m=16,
        sizes_provider=lambda _n: list(active_sizes),
    )
    gen = torch.Generator().manual_seed(3031)

    # 1. Below dispatch_had6_min_m (min(sizes)=8 < 16): bit-exact BF16 dispatch
    x0_s = torch.randn((8, hidden), dtype=torch.bfloat16, generator=gen)
    x1_s = torch.randn((8, hidden), dtype=torch.bfloat16, generator=gen)
    w0_s = torch.rand((8, topk), dtype=torch.float32, generator=gen)
    w1_s = torch.rand((8, topk), dtype=torch.float32, generator=gen)
    i0_s = torch.randint(0, 16, (8, topk), dtype=torch.int64, generator=gen)
    i1_s = torch.randint(0, 16, (8, topk), dtype=torch.int64, generator=gen)
    d0_s, d1_s = _run_two_ranks(
        partial(mgr0.dispatch, x0_s, w0_s, i0_s),
        partial(mgr1.dispatch, x1_s, w1_s, i1_s),
    )
    assert mgr0.last_dispatch_codec_used == "bf16"
    assert mgr1.last_dispatch_codec_used == "bf16"
    assert torch.equal(d0_s[0], torch.cat([x0_s, x1_s], dim=0))
    assert torch.equal(d1_s[0], torch.cat([x0_s, x1_s], dim=0))

    # 2. Above dispatch_had6_min_m (skewed [32, 24], min=24 >= 16): had_int6_pk!
    active_sizes[:] = [32, 24]
    x0_m = torch.randn((32, hidden), dtype=torch.bfloat16, generator=gen)
    x1_m = torch.randn((24, hidden), dtype=torch.bfloat16, generator=gen)
    w0_m = torch.rand((32, topk), dtype=torch.float32, generator=gen)
    w1_m = torch.rand((24, topk), dtype=torch.float32, generator=gen)
    i0_m = torch.randint(0, 16, (32, topk), dtype=torch.int64, generator=gen)
    i1_m = torch.randint(0, 16, (24, topk), dtype=torch.int64, generator=gen)
    d0_m, d1_m = _run_two_ranks(
        partial(mgr0.dispatch, x0_m, w0_m, i0_m),
        partial(mgr1.dispatch, x1_m, w1_m, i1_m),
    )
    assert mgr0.last_dispatch_codec_used == "had_int6_pk"
    assert mgr1.last_dispatch_codec_used == "had_int6_pk"
    # Local rows are exact BF16; peer rows are FWHT-64 6-bit decoded (>28 dB SNR)
    assert torch.equal(d0_m[0][:32], x0_m)
    assert _compute_snr_db(x1_m, d0_m[0][32:]) > 28.0
    assert torch.equal(d1_m[0][32:], x1_m)
    assert _compute_snr_db(x0_m, d1_m[0][:32]) > 28.0
    # Metadata (topk_weights & topk_ids) remain bit-exact
    assert torch.equal(d0_m[1], torch.cat([w0_m, w1_m], dim=0))
    assert torch.equal(d0_m[2], torch.cat([i0_m, i1_m], dim=0))
    assert torch.equal(d1_m[1], torch.cat([w0_m, w1_m], dim=0))
    assert torch.equal(d1_m[2], torch.cat([i0_m, i1_m], dim=0))
    # Verify wire compression (~2.46x on hidden states)
    meta_bytes_r0 = 32 * (topk * 4 + topk * 8)
    hs_wire_r0 = mgr0.last_dispatch_wire_bytes - meta_bytes_r0
    hs_bf16_r0 = 32 * hidden * 2
    assert (hs_bf16_r0 / hs_wire_r0) == pytest.approx(128.0 / 52.0, rel=1e-4)

    # 3. Verify CUDA had6_pk dispatch path makes ZERO dynamic allocations
    mgr0._backend = "cuda"  # type: ignore[assignment]
    local_base = int(mgr0.symm_arena.data_ptr())
    peer_base = int(mgr0.peer_arena.data_ptr())
    ctrl_base = int(mgr0.ctrl_local.data_ptr())
    mgr0._local_dispatch_ptr = local_base + mgr0._layout.dispatch_offset
    mgr0._peer_dispatch_ptr = peer_base + mgr0._layout.dispatch_offset
    mgr0._local_dispatch_flag_ptr = local_base + mgr0._layout.dispatch_flag_offset
    mgr0._peer_dispatch_flag_ptr = peer_base + mgr0._layout.dispatch_flag_offset
    mgr0._dev_dispatch_seq_ptr = ctrl_base
    monkeypatch.setattr(mgr0, "_cuda_stream_ptr", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    calls: list[str] = []
    push_args: list[tuple[int | None, ...]] = []
    wait_args: list[tuple[int | None, ...]] = []

    def _push_had6(*args) -> int:
        calls.append("dispatch_push_had6_pk")
        push_args.append(tuple(getattr(a, "value", a) for a in args))
        return 0

    def _wait_had6(*args) -> int:
        calls.append("dispatch_wait_decode_had6_pk")
        wait_args.append(tuple(getattr(a, "value", a) for a in args))
        return 0

    mgr0._lib = SimpleNamespace(  # type: ignore[assignment]
        sm120_ep_ipc_dispatch_push_had6_pk=_push_had6,
        sm120_ep_ipc_dispatch_wait_decode_had6_pk=_wait_had6,
    )

    empty_calls: list[Any] = []
    cat_calls: list[Any] = []
    orig_empty = torch.empty
    orig_cat = torch.cat
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *a, **kw: (empty_calls.append(a), orig_empty(*a, **kw))[1],
    )
    monkeypatch.setattr(
        torch,
        "cat",
        lambda *a, **kw: (cat_calls.append(a), orig_cat(*a, **kw))[1],
    )

    c_hs, c_w, c_i = mgr0.dispatch(x0_m, w0_m, i0_m)
    assert empty_calls == []
    assert cat_calls == []
    assert calls == ["dispatch_push_had6_pk", "dispatch_wait_decode_had6_pk"]
    assert c_hs.shape == (56, hidden)
    assert c_w.shape == (56, topk)
    assert c_i.shape == (56, topk)
    disp_lo = mgr0._local_dispatch_ptr
    disp_hi = disp_lo + mgr0.dispatch_capacity_bytes
    for tv in (c_hs, c_w, c_i):
        assert disp_lo <= int(tv.data_ptr()) < disp_hi
    # Peer wire dst & src offsets are 256B-aligned
    assert (push_args[0][2] - mgr0._peer_dispatch_ptr) % 256 == 0
    assert (wait_args[0][1] - mgr0._local_dispatch_ptr) % 256 == 0
    mgr0.destroy()
    mgr1.destroy()


@pytest.mark.parametrize("wire_codec", ["bf16", "had_int6_pk", "had_int8"])
def test_ep_ipc_strip_mines_beyond_tile_window(wire_codec: str) -> None:
    """Eager dispatch+combine strip-mines total_m > tile_rows bit-identically."""
    torch.manual_seed(20261130)
    sizes = [13, 11]
    total_m = sum(sizes)
    tile_rows = 8
    hidden = 128
    topk = 4
    # Threshold between 1 chunk (4 rows) and full rank tensor (11 rows) to verify
    # codec selection uses logical tensor bytes, not per-chunk bytes.
    min_compress = 6 * hidden * 2

    x0 = torch.randn((sizes[0], hidden), dtype=torch.bfloat16)
    x1 = torch.randn((sizes[1], hidden), dtype=torch.bfloat16)
    w0 = torch.rand((sizes[0], topk), dtype=torch.float32)
    w1 = torch.rand((sizes[1], topk), dtype=torch.float32)
    i0 = torch.randint(0, 8, (sizes[0], topk), dtype=torch.int64)
    i1 = torch.randint(0, 8, (sizes[1], topk), dtype=torch.int64)
    emap0 = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32)
    emap1 = torch.tensor([-1, -1, -1, -1, 0, 1, 2, 3], dtype=torch.int32)

    # Single-shot reference (tile_rows >= total_m)
    ref0, ref1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        ep_size=2,
        wire_codec=wire_codec,
        min_compress_bytes=min_compress,
        max_tokens=total_m + 8,
        max_hidden_bytes=hidden * 2,
        dp_world_size=2,
        enable_peer_compaction=False,
        dispatch_had6_min_m=1,
        sizes_provider=lambda _n: list(sizes),
    )
    # Strip-mined manager (tile_rows = 8 -> total_m = 24 = 3x tile_rows)
    sm0, sm1 = MeshIpcP2pEpAll2AllManager.create_cpu_pair(
        ep_size=2,
        wire_codec=wire_codec,
        min_compress_bytes=min_compress,
        max_tokens=tile_rows,
        max_hidden_bytes=hidden * 2,
        dp_world_size=2,
        enable_peer_compaction=True,  # Must be disabled on strip-mined chunks
        dispatch_had6_min_m=1,
        sizes_provider=lambda _n: list(sizes),
    )
    assert sm0.tile_rows == tile_rows

    (r_hs0, r_w0, r_i0), (r_hs1, r_w1, r_i1) = _run_two_ranks(
        lambda: ref0.dispatch(x0, w0, i0),
        lambda: ref1.dispatch(x1, w1, i1),
    )
    (s_hs0, s_w0, s_i0), (s_hs1, s_w1, s_i1) = _run_two_ranks(
        lambda: sm0.dispatch(x0, w0, i0, expert_map=emap0),
        lambda: sm1.dispatch(x1, w1, i1, expert_map=emap1),
    )
    assert sm0._active_compaction is None
    assert sm1._active_compaction is None
    assert torch.equal(s_hs0, r_hs0)
    assert torch.equal(s_hs1, r_hs1)
    assert torch.equal(s_w0, r_w0)
    assert torch.equal(s_w1, r_w1)
    assert torch.equal(s_i0, r_i0)
    assert torch.equal(s_i1, r_i1)
    assert sm0.last_dispatch_codec_used == ref0.last_dispatch_codec_used
    assert sm1.last_dispatch_codec_used == ref1.last_dispatch_codec_used

    # Combine parity across asymmetric (13, 11) partials
    moe_out0 = torch.randn((total_m, hidden), dtype=torch.bfloat16)
    moe_out1 = torch.randn((total_m, hidden), dtype=torch.bfloat16)
    rc0, rc1 = _run_two_ranks(
        lambda: ref0.combine(moe_out0),
        lambda: ref1.combine(moe_out1),
    )
    sc0, sc1 = _run_two_ranks(
        lambda: sm0.combine(moe_out0),
        lambda: sm1.combine(moe_out1),
    )
    assert torch.equal(sc0, rc0)
    assert torch.equal(sc1, rc1)
    assert sm0.last_combine_codec_used == ref0.last_combine_codec_used
    assert sm1.last_combine_codec_used == ref1.last_combine_codec_used
    assert sm0.last_combine_wire_bytes == ref0.last_combine_wire_bytes
    assert sm1.last_combine_wire_bytes == ref1.last_combine_wire_bytes

    for m in (ref0, ref1, sm0, sm1):
        m.destroy()


def test_build_all2all_manager_hidden_size_and_default_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_all2all_manager defaults to 16384B and scales with hidden_size."""
    captured: list[dict[str, Any]] = []

    def _fake_init(self, *args, **kwargs):
        captured.append(kwargs)

    monkeypatch.setattr(MeshIpcP2pEpAll2AllManager, "__init__", _fake_init)
    build_all2all_manager(None, None, None, None)
    assert captured[-1]["max_hidden_bytes"] == 16384

    build_all2all_manager(None, None, None, None, hidden_size=8192)
    assert captured[-1]["max_hidden_bytes"] == 16384

    build_all2all_manager(None, None, None, None, hidden_size=12288)
    assert captured[-1]["max_hidden_bytes"] == 24576


def test_sm120_kv_codec_lib_grid_y_bounded() -> None:
    """Static contract: no unbounded seq_len/num_tiles in CUDA grid.y."""
    cu_path = Path("/Users/mdot/sm120-chudlets/fabric/src/sm120_kv_codec_lib.cu")
    if not cu_path.exists():
        pytest.skip("sm120-chudlets checkout not present")
    src = cu_path.read_text()
    assert "dim3 grid(num_reqs * n_kv_heads, max_seq_len);" not in src
    assert "dim3 grid(B_draft * G4_H_KV, num_tiles);" not in src
    assert "(max_q_len + TILE_Q - 1) / TILE_Q);" not in src
    assert "for (int pos = blockIdx.y; pos < slen; pos += gridDim.y)" in src
    assert "for (int tile = blockIdx.y; tile < num_tiles; tile += gridDim.y)" in src
    assert (
        "for (int q0 = blockIdx.y * TILE_Q; q0 < q_len; q0 += gridDim.y * TILE_Q)"
        in src
    )


def test_inkling2_mtp_hybrid_ring_and_dynamic_kv_growth() -> None:
    """Local layers stay O(sliding_window); global layers grow without 2048 wall."""
    from mesh_compiler.inkling2_draft import (
        Inkling2MTPConfig,
        Inkling2MTPDrafter,
        _resolve_mtp_kv_capacities,
    )

    cfg = Inkling2MTPConfig.from_dicts(
        {
            "hidden_size": 128,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "intermediate_size": 256,
            "local_layer_ids": [0, 2],
            "sliding_window_size": 1024,
            "block_size": 8,
            "target_layer_ids": [1, 2],
        },
        {"vocab_size": 1000, "max_position_embeddings": 131072},
    )
    assert cfg.model_max_length == 131072
    local_cap, global_cap = _resolve_mtp_kv_capacities(cfg, eff_block_size=8)
    assert local_cap == 1024 + 8
    assert global_cap == 8192 + 8

    # Synthetic drafter verifying on-demand dynamic growth past initial max_seq
    class _FakeGraph:
        def __init__(self, max_seq: int) -> None:
            self.closed = False
            self._state_meta = {
                "k_caches": (0, (1, 1, 2, max_seq, 32)),
                "v_caches": (0, (1, 1, 2, max_seq, 32)),
                "k_local_caches": (0, (2, 1, 2, local_cap, 32)),
                "v_local_caches": (0, (2, 1, 2, local_cap, 32)),
            }
            self._bufs = {
                k: torch.zeros(shape, dtype=torch.bfloat16)
                for k, (_, shape) in self._state_meta.items()
            }

        def state_view(self, name: str) -> torch.Tensor:
            return self._bufs[name]

        def close(self) -> None:
            self.closed = True

    grows: list[int] = []

    def _grow(new_max: int, old: Inkling2MTPDrafter):
        grows.append(new_max)
        ng = _FakeGraph(new_max)
        ng.state_view("k_caches")[:, :, :, : old.max_seq, :].copy_(
            old.ctx_step.state_view("k_caches")
        )
        return ng, None, _FakeGraph(new_max), None, None

    g0_ctx = _FakeGraph(64)
    g0_blk = _FakeGraph(64)
    g0_ctx.state_view("k_caches")[0, 0, 0, 10, 0] = 3.5
    drafter = Inkling2MTPDrafter(
        cfg,
        ctx_step=g0_ctx,  # type: ignore[arg-type]
        ctx_chunk_step=None,
        block_step=g0_blk,  # type: ignore[arg-type]
        markov_head=None,
        max_seq=64,
        eff_block_size=8,
        ctx_chunk=1,
        weight_codec=None,  # type: ignore[arg-type]
        local_ring_cap=local_cap,
        grow_kv_fn=_grow,
    )
    assert drafter.n_local_layers == 2
    assert drafter.n_global_layers == 1
    drafter.ensure_kv_capacity(3000)
    assert drafter.max_seq >= 3008
    assert grows == [3008]
    assert g0_ctx.closed and g0_blk.closed
    assert float(drafter.ctx_step.state_view("k_caches")[0, 0, 0, 10, 0]) == 3.5

    # Local-only config needs zero growth at arbitrary sequence lengths
    cfg_local_only = Inkling2MTPConfig(
        num_hidden_layers=2,
        local_layer_ids=(0, 1),
        sliding_window_size=64,
    )
    g_loc = _FakeGraph(1)
    d_loc = Inkling2MTPDrafter(
        cfg_local_only,
        ctx_step=g_loc,  # type: ignore[arg-type]
        ctx_chunk_step=None,
        block_step=g_loc,  # type: ignore[arg-type]
        markov_head=None,
        max_seq=1,
        eff_block_size=8,
        ctx_chunk=1,
        weight_codec=None,  # type: ignore[arg-type]
        local_ring_cap=72,
        grow_kv_fn=None,
    )
    d_loc.ensure_kv_capacity(1_000_000)
    assert d_loc.max_seq == 1
