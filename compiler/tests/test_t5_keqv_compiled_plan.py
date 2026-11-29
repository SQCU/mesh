# SPDX-License-Identifier: Apache-2.0
"""T5 tests: literal-SASS empty-partition-safe online-softmax merge & keqv_had6 plan."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import replace

import pytest
import torch
from mesh_compiler.algebra import ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32
from mesh_compiler.codec_registry import (
    RAD_FWHT64_BASIS,
    KVViewMode,
    KVViewSpec,
    NoFeasiblePlanError,
    NumericsContract,
    StorageCodec,
    WorkloadContract,
)
from mesh_compiler.compiled_plan import EntrypointKind, ScopedWorkspaceOwner
from mesh_compiler.numerics_ir import (
    MG_OP_ATTN_SPLIT_MERGE,
    MG_OP_PAGED_MIXED_ATTENTION,
)
from mesh_compiler.sm120_keqv_attn_sass import (
    KEQV_MERGE_THREADS_PER_CTA,
    acquire_keqv_split_workspace,
    build_keqv_had6_compiled_plan,
    build_keqv_online_softmax_merge_bf16_cubin,
    keqv_online_softmax_merge_bf16,
    launch_keqv_online_softmax_merge_bf16,
    select_keqv_num_splits,
)
from mesh_compiler.sm120_runtime import is_sm120_cuda_device
from torch._subclasses.fake_tensor import FakeTensorMode


def _naive_fp64_online_softmax_ref(
    seg_o: torch.Tensor,
    seg_m: torch.Tensor,
    seg_l: torch.Tensor,
) -> torch.Tensor:
    """Independent FP64 reference per (m, h_q) verifying empty-partition masking."""
    m_dim, h_q, s_dim, head_dim = seg_o.shape
    out = torch.zeros((m_dim, h_q, head_dim), dtype=torch.bfloat16)
    for m_idx in range(m_dim):
        for h_idx in range(h_q):
            active = [
                s
                for s in range(s_dim)
                if math.isfinite(float(seg_l[m_idx, h_idx, s]))
                and float(seg_l[m_idx, h_idx, s]) > 0.0
                and math.isfinite(float(seg_m[m_idx, h_idx, s]))
            ]
            if not active:
                continue
            m_max = max(float(seg_m[m_idx, h_idx, s]) for s in active)
            tot_l = 0.0
            acc = torch.zeros((head_dim,), dtype=torch.float64)
            for s in active:
                w = math.exp(float(seg_m[m_idx, h_idx, s]) - m_max)
                tot_l += float(seg_l[m_idx, h_idx, s]) * w
                acc += seg_o[m_idx, h_idx, s].to(torch.float64) * w
            if math.isfinite(tot_l) and tot_l > 0.0:
                out[m_idx, h_idx] = (acc / tot_l).to(torch.bfloat16)
    return out


def _snr_db(test: torch.Tensor, ref: torch.Tensor) -> float:
    t = test.float()
    r = ref.float()
    noise = float(torch.sum((t - r) ** 2).item())
    sig = float(torch.sum(r**2).item())
    if noise == 0.0:
        return float("inf")
    return 10.0 * math.log10(max(sig, 1e-30) / noise)


def test_keqv_online_softmax_merge_cubin_elf64_and_sass_invariants() -> None:
    """Verify assembled cubin ELF64 structure and required SM120 SASS primitives."""
    cubin = build_keqv_online_softmax_merge_bf16_cubin()
    assert cubin.name == "sass_keqv_online_softmax_merge_bf16"
    assert cubin.required_block_dim == (KEQV_MERGE_THREADS_PER_CTA, 1, 1)
    assert cubin.smem_bytes == 0
    assert cubin.cubin_sha256 == hashlib.sha256(cubin.cubin).hexdigest()
    assert build_keqv_online_softmax_merge_bf16_cubin() is cubin

    # ELF64 + NVIDIA CUDA machine header checks (e_ident[0..4], e_type, e_machine)
    elf = cubin.cubin
    assert len(elf) > 64
    assert elf[:4] == b"\x7fELF"
    assert elf[4] == 2  # ELFCLASS64
    assert elf[5] == 1  # ELFDATA2LSB
    e_type, e_machine = struct.unpack_from("<HH", elf, 16)
    assert e_type == 2  # ET_EXEC
    assert e_machine == 190  # EM_CUDA

    listing_text = "\n".join(cubin.listing)
    for required_insn in (
        "MUFU.EX2",
        "MUFU.RCP",
        "F2FP.BF16.F32.PACK_AB",
        "FMNMX",
        "SHFL.BFLY",
        "BSSY",
        "BSYNC",
        "LDG.E.64",
        "STG.E",
    ):
        assert required_insn in listing_text
    assert "BAR.SYNC" not in listing_text


def test_keqv_online_softmax_merge_cpu_ref_empty_partitions_and_fake() -> None:
    """Verify normal, empty, all-empty splits, D=256/512/1024, & FakeTensor."""
    torch.manual_seed(0)

    # Normal multi-split merge (S=64 > 32 warp stride and Gemma-4 D=256/512/1024)
    for m_dim, h_q, s_dim, d_dim in (
        (1, 4, 2, 256),
        (3, 16, 8, 512),
        (2, 4, 64, 512),
        (1, 2, 4, 1024),
    ):
        seg_m = torch.randn((m_dim, h_q, s_dim), dtype=torch.float32) * 2.5
        seg_l = torch.rand((m_dim, h_q, s_dim), dtype=torch.float32) * 4.0 + 0.1
        seg_o = (
            torch.randn((m_dim, h_q, s_dim, d_dim), dtype=torch.float32)
            * seg_l.unsqueeze(-1)
        )
        out = keqv_online_softmax_merge_bf16(seg_o, seg_m, seg_l)
        ref = _naive_fp64_online_softmax_ref(seg_o, seg_m, seg_l)
        assert out.shape == (m_dim, h_q, d_dim)
        assert out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()
        assert _snr_db(out, ref) >= 48.0

    # Single active split + poisoned dead splits (seg_l<=0, +-inf, NaN)
    seg_m = torch.full((2, 8, 8), -float("inf"), dtype=torch.float32)
    seg_l = torch.zeros((2, 8, 8), dtype=torch.float32)
    seg_o = torch.full((2, 8, 8, 512), float("nan"), dtype=torch.float32)

    seg_m[:, :, 1] = -float("inf")
    seg_l[:, :, 1] = -0.0
    seg_m[:, :, 2] = float("nan")
    seg_l[:, :, 2] = -3.0
    seg_m[:, :, 4] = float("inf")
    seg_l[:, :, 4] = 1.0  # non-finite m_s must also be masked cleanly
    seg_m[:, :, 5] = 1.25
    seg_l[:, :, 5] = float("inf")  # non-finite l_s must also be masked cleanly

    active_m = torch.randn((2, 8), dtype=torch.float32) * 3.0
    active_l = torch.rand((2, 8), dtype=torch.float32) * 5.0 + 0.25
    active_o = torch.randn((2, 8, 512), dtype=torch.float32)
    seg_m[:, :, 3] = active_m
    seg_l[:, :, 3] = active_l
    seg_o[:, :, 3, :] = active_o

    out_single = keqv_online_softmax_merge_bf16(seg_o, seg_m, seg_l)
    expected_single = (active_o / active_l.unsqueeze(-1)).to(torch.bfloat16)
    assert torch.isfinite(out_single).all()
    assert torch.equal(out_single, expected_single)

    # All-empty splits (and S=0): exact 0.0 BF16, zero NaNs
    seg_m_dead = torch.tensor(
        [[[-float("inf"), float("nan"), float("inf"), 1.0]]], dtype=torch.float32
    ).expand(2, 4, 4).clone()
    seg_l_dead = torch.tensor(
        [[[0.0, 2.0, 1.0, -1.0]]], dtype=torch.float32
    ).expand(2, 4, 4).clone()
    seg_o_dead = torch.full((2, 4, 4, 256), float("nan"), dtype=torch.float32)
    out_dead = keqv_online_softmax_merge_bf16(seg_o_dead, seg_m_dead, seg_l_dead)
    assert out_dead.dtype == torch.bfloat16
    assert torch.isfinite(out_dead).all()
    assert torch.equal(out_dead, torch.zeros_like(out_dead))

    out_s0 = keqv_online_softmax_merge_bf16(
        torch.empty((1, 4, 0, 256), dtype=torch.float32),
        torch.empty((1, 4, 0), dtype=torch.float32),
        torch.empty((1, 4, 0), dtype=torch.float32),
    )
    assert out_s0.shape == (1, 4, 256)
    assert torch.equal(out_s0, torch.zeros_like(out_s0))

    # Pre-allocated out= write & fail-closed require_sm120 on CPU
    pre_out = torch.empty((2, 8, 512), dtype=torch.bfloat16)
    ret = launch_keqv_online_softmax_merge_bf16(seg_o, seg_m, seg_l, out=pre_out)
    assert ret is pre_out
    assert torch.equal(pre_out, expected_single)

    with pytest.raises(NoFeasiblePlanError, match="contract violated"):
        launch_keqv_online_softmax_merge_bf16(
            seg_o, seg_m, seg_l, out=pre_out, require_sm120=True
        )

    # FakeTensor shape/dtype propagation
    with FakeTensorMode():
        f_so = torch.empty((3, 16, 8, 512), dtype=torch.float32)
        f_sm = torch.empty((3, 16, 8), dtype=torch.float32)
        f_sl = torch.empty((3, 16, 8), dtype=torch.float32)
        f_out = torch.ops.vllm_sasser.keqv_online_softmax_merge_bf16(
            f_so, f_sm, f_sl
        )
        assert tuple(f_out.shape) == (3, 16, 512)
        assert f_out.dtype == torch.bfloat16


def test_build_keqv_had6_compiled_plan_verify_fail_closed_and_workspace() -> None:
    """Verify Entry-B CompiledOpPlan dual-view check, digest, & stream scope."""
    plan = build_keqv_had6_compiled_plan(
        num_heads=16,
        num_kv_heads=2,
        head_dim=512,
        max_batch=128,
        max_splits=8,
        softcap=30.0,
        scope_id="layer_0_keqv",
    )
    plan.verify()
    assert plan.entrypoint == EntrypointKind.COMPILED_OP_PLAN
    assert plan.op_kind == "attn_keqv_had6"
    d1 = plan.plan_digest()
    assert len(d1) == 64

    plan_copy = build_keqv_had6_compiled_plan(
        num_heads=16,
        num_kv_heads=2,
        head_dim=512,
        max_batch=128,
        max_splits=8,
        softcap=30.0,
        scope_id="layer_0_keqv",
    )
    assert plan_copy.plan_digest() == d1

    plan_256 = build_keqv_had6_compiled_plan(
        num_heads=16,
        num_kv_heads=8,
        head_dim=256,
        max_batch=64,
        max_splits=8,
        scope_id="layer_256_keqv",
    )
    plan_256.verify()
    assert plan_256.plan_digest() != d1

    # IR nodes & EquivalenceWitness checks
    attn_node, merge_node = plan.ir_graph.nodes
    assert attn_node.kind == MG_OP_PAGED_MIXED_ATTENTION
    assert attn_node.attrs["kv_view_mode"] == KVViewMode.SHARED_PAYLOAD_DUAL_VIEW.value
    assert attn_node.attrs["ortho_basis"] == RAD_FWHT64_BASIS
    assert attn_node.attrs["codec_id"] == "keqv_had6_v1"
    assert attn_node.u[5] == int(StorageCodec.HAD_INT6)
    assert attn_node.attrs["tile_q_schedule"] == (4, 8)
    assert merge_node.kind == MG_OP_ATTN_SPLIT_MERGE
    assert merge_node.attrs["alg_class"] == ALG_C1_LIFTED
    assert merge_node.attrs["red_op"] == RED_ONLINE_SOFTMAX_F32
    assert merge_node.attrs["empty_partition_safe"] is True
    assert (
        merge_node.attrs["cubin_sha256"]
        == build_keqv_online_softmax_merge_bf16_cubin().cubin_sha256
    )

    ws_plan = plan.workspace_plan
    assert ws_plan.capture_safe is True
    assert len(ws_plan.slots) == 3
    for slot in ws_plan.slots:
        assert (slot.byte_offset % 256) == 0

    # Fail-closed checks: KVViewMode.IDENTICAL & missing norm/rope must be rejected
    with pytest.raises(NoFeasiblePlanError, match="SHARED_PAYLOAD_DUAL_VIEW"):
        build_keqv_had6_compiled_plan(
            16,
            2,
            kv_view_spec=KVViewSpec(
                mode=KVViewMode.IDENTICAL,
                has_k_norm=True,
                has_k_rope=True,
            ),
        )
    with pytest.raises(NoFeasiblePlanError, match="SHARED_PAYLOAD_DUAL_VIEW"):
        build_keqv_had6_compiled_plan(
            16,
            2,
            kv_view_spec=KVViewSpec(
                mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW,
                has_k_norm=False,
                has_k_rope=True,
            ),
        )
    with pytest.raises(NoFeasiblePlanError, match="head_dim % 64"):
        build_keqv_had6_compiled_plan(16, 2, head_dim=500)

    for bad_contract in (
        WorkloadContract(numerics=NumericsContract.BIT_EXACT),
        WorkloadContract(numerics=NumericsContract.TRUTH_RELATIVE_REFINEMENT),
        WorkloadContract(
            numerics=NumericsContract.APPROX_VARIANT,
            mandatory_features=("fp32_native",),
        ),
    ):
        with pytest.raises(NoFeasiblePlanError):
            replace(plan, contract=bad_contract).verify()

    with pytest.raises(NoFeasiblePlanError):
        replace(plan, target="m5_ultra").verify()

    # ScopedWorkspaceOwner stream isolation + slice capacity enforcement
    owner = ScopedWorkspaceOwner()
    so_a, sm_a, sl_a = acquire_keqv_split_workspace(
        owner, plan, num_reqs=4, num_splits=16, stream_key="stream_a"
    )
    so_b, sm_b, sl_b = acquire_keqv_split_workspace(
        owner, plan, num_reqs=4, num_splits=16, stream_key="stream_b"
    )
    assert so_a.shape == (4, 16, 16, 512)
    assert sm_a.shape == (4, 16, 16)
    assert sl_a.shape == (4, 16, 16)
    assert so_a.data_ptr() != so_b.data_ptr()
    assert sm_a.data_ptr() != sm_b.data_ptr()
    assert sl_a.data_ptr() != sl_b.data_ptr()

    # Same stream reuses exact underlying storage without reallocation
    so_a2, _, _ = acquire_keqv_split_workspace(
        owner, plan, num_reqs=2, num_splits=32, stream_key="stream_a"
    )
    assert so_a2.data_ptr() == so_a.data_ptr()

    with pytest.raises(NoFeasiblePlanError, match="exceeds scoped plan capacity"):
        acquire_keqv_split_workspace(
            owner, plan, num_reqs=129, num_splits=8, stream_key="stream_a"
        )

    # Split heuristic checks
    assert select_keqv_num_splits(1, 16, 512, num_kv_heads=2) == 1
    assert select_keqv_num_splits(1, 16, 2048, num_kv_heads=2) == 64
    assert select_keqv_num_splits(4, 16, 2048, num_kv_heads=2) == 32
    assert select_keqv_num_splits(32, 16, 2048, num_kv_heads=2) == 16
    assert select_keqv_num_splits(64, 16, 2048, num_kv_heads=2) == 8
    assert select_keqv_num_splits(128, 16, 2048, num_kv_heads=2) == 4
    assert select_keqv_num_splits(130, 16, 2048, num_kv_heads=2) == 1
    assert select_keqv_num_splits(1, 16, 600, max_splits=64, num_kv_heads=2) == 32


@pytest.mark.skipif(not is_sm120_cuda_device(), reason="SM120 CUDA GPU required")
def test_keqv_online_softmax_merge_sm120_silicon_and_capture() -> None:
    """SM120 silicon test: accuracy >= 45 dB, empty splits, D=256/512, & capture."""
    torch.manual_seed(7)
    dev = torch.device("cuda", torch.accelerator.current_device_index())

    for d_dim in (256, 512):
        seg_m = torch.randn((3, 16, 32), device=dev, dtype=torch.float32) * 3.0
        seg_l = torch.rand((3, 16, 32), device=dev, dtype=torch.float32) * 4.0 + 0.1
        seg_o = torch.randn(
            (3, 16, 32, d_dim), device=dev, dtype=torch.float32
        ) * seg_l.unsqueeze(-1)
        # Poison a subset of splits including all-empty row m=2, h=5
        seg_l[1, :, ::3] = 0.0
        seg_m[1, :, ::3] = -float("inf")
        seg_o[1, :, ::3, :] = float("nan")
        seg_l[2, 5, :] = 0.0
        seg_m[2, 5, :] = -float("inf")
        seg_o[2, 5, :, :] = float("nan")

        out = launch_keqv_online_softmax_merge_bf16(
            seg_o, seg_m, seg_l, require_sm120=True
        )
        torch.accelerator.synchronize()
        ref = _naive_fp64_online_softmax_ref(seg_o.cpu(), seg_m.cpu(), seg_l.cpu())
        assert torch.isfinite(out).all()
        assert torch.equal(out[2, 5].cpu(), torch.zeros((d_dim,), dtype=torch.bfloat16))
        assert _snr_db(out.cpu(), ref) >= 45.0

    # Zero-alloc CUDA graph capture + replay check
    so = torch.randn((2, 16, 16, 512), device=dev, dtype=torch.float32)
    sm = torch.randn((2, 16, 16), device=dev, dtype=torch.float32)
    sl = torch.rand((2, 16, 16), device=dev, dtype=torch.float32) + 0.5
    out_buf = torch.empty((2, 16, 512), device=dev, dtype=torch.bfloat16)

    # Warmup cubin load before graph capture
    launch_keqv_online_softmax_merge_bf16(so, sm, sl, out=out_buf, require_sm120=True)
    torch.accelerator.synchronize()

    empty_calls = 0
    orig_empty = torch.empty

    def _spy_empty(*args, **kwargs):
        nonlocal empty_calls
        empty_calls += 1
        return orig_empty(*args, **kwargs)

    graph = torch.cuda.CUDAGraph()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch, "empty", _spy_empty)
        with torch.cuda.graph(graph):
            ret = launch_keqv_online_softmax_merge_bf16(
                so, sm, sl, out=out_buf, require_sm120=True
            )
    assert ret is out_buf
    assert empty_calls == 0

    so.mul_(0.5)
    graph.replay()
    torch.accelerator.synchronize()
    ref2 = _naive_fp64_online_softmax_ref(so.cpu(), sm.cpu(), sl.cpu())
    assert _snr_db(out_buf.cpu(), ref2) >= 45.0
