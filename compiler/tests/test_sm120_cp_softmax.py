# SPDX-License-Identifier: Apache-2.0
"""Tests for SM120 Hierarchical Context Parallelism (CP > 1 / HIER_SOFTMAX_REDUCE)."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from mesh_compiler.algebra import ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32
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
from mesh_compiler.sm120_cp_softmax import (
    CpSoftmaxCompiledPlan,
    CpSoftmaxPlanError,
    MeshIpcCpSoftmaxReducer,
    _bind_cp_lib_symbols,
    build_cp_softmax_compiled_plan,
    build_cp_softmax_reducer,
    compute_cp_chunk_partials,
    cp_attention_reference_and_reduce,
    hier_softmax_reduce_tree,
    merge_lifted_softmax_pair,
    merge_lse_pair,
)


def _make_causal_chunk_masks(
    s_q: int,
    chunk_lens: list[int],
    *,
    q_offset: int = 0,
) -> list[torch.Tensor]:
    """Build causal boolean masks [S_q, S_k_r] where True = unmasked/allowed."""
    q_pos = torch.arange(q_offset, q_offset + s_q).unsqueeze(-1)
    masks: list[torch.Tensor] = []
    k_start = 0
    for clen in chunk_lens:
        k_pos = torch.arange(k_start, k_start + clen).unsqueeze(0)
        masks.append(k_pos <= q_pos)
        k_start += clen
    return masks


@pytest.mark.parametrize("cp_size", (2, 4))
@pytest.mark.parametrize(
    ("dtype", "max_err_tol"),
    (
        (torch.float32, 1e-5),
        (torch.bfloat16, 5e-3),
    ),
)
def test_cp_attention_matches_full_causal_sdpa(
    cp_size: int,
    dtype: torch.dtype,
    max_err_tol: float,
) -> None:
    seed = 100 + cp_size * 17 + (1 if dtype == torch.bfloat16 else 0)
    gen = torch.Generator().manual_seed(seed)
    batch, num_heads, head_dim = 2, 4, 64
    seq_len = 32
    chunk_len = seq_len // cp_size

    q = torch.randn((batch, num_heads, seq_len, head_dim), dtype=dtype, generator=gen)
    k = torch.randn((batch, num_heads, seq_len, head_dim), dtype=dtype, generator=gen)
    v = torch.randn((batch, num_heads, seq_len, head_dim), dtype=dtype, generator=gen)

    k_chunks = list(k.split(chunk_len, dim=-2))
    v_chunks = list(v.split(chunk_len, dim=-2))
    causal_masks = _make_causal_chunk_masks(seq_len, [chunk_len] * cp_size)

    cp_out, ref_out = cp_attention_reference_and_reduce(
        q, k_chunks, v_chunks, causal_masks
    )
    assert cp_out.shape == q.shape
    assert cp_out.dtype == dtype
    assert torch.isfinite(cp_out).all()
    max_abs_err = float((cp_out.float() - ref_out.float()).abs().max().item())
    assert max_abs_err < max_err_tol

    if dtype == torch.bfloat16:
        # Also verify against native BF16 SDPA on unit-bounded outputs
        v_unit = (v.float() * 0.25).to(torch.bfloat16)
        cp_u, _ = cp_attention_reference_and_reduce(
            q,
            k_chunks,
            list(v_unit.split(chunk_len, dim=-2)),
            causal_masks,
        )
        full_mask = torch.cat(causal_masks, dim=-1)
        native_bf16 = torch.nn.functional.scaled_dot_product_attention(
            q, k, v_unit, attn_mask=full_mask
        )
        assert float((cp_u.float() - native_bf16.float()).abs().max().item()) < 5e-3


def test_cp_attention_gqa_and_hierarchical_split_k_tree() -> None:
    gen = torch.Generator().manual_seed(777)
    batch, num_q_heads, num_kv_heads, head_dim = 2, 8, 2, 64
    s_q = 16
    cp_chunks = [8, 12, 4, 8]  # asymmetric CP=4 partitions totaling 32 KV tokens
    total_kv = sum(cp_chunks)

    q = torch.randn(
        (batch, num_q_heads, s_q, head_dim), dtype=torch.float32, generator=gen
    )
    k = torch.randn(
        (batch, num_kv_heads, total_kv, head_dim), dtype=torch.float32, generator=gen
    )
    v = torch.randn(
        (batch, num_kv_heads, total_kv, head_dim), dtype=torch.float32, generator=gen
    )

    k_chunks = list(k.split(cp_chunks, dim=-2))
    v_chunks = list(v.split(cp_chunks, dim=-2))
    masks = _make_causal_chunk_masks(s_q, cp_chunks, q_offset=total_kv - s_q)

    cp_out, ref_out = cp_attention_reference_and_reduce(q, k_chunks, v_chunks, masks)
    assert torch.isfinite(cp_out).all()
    assert float((cp_out - ref_out).abs().max().item()) < 1e-5

    # Also split each CP rank into intra-GPU Split-K=2 sub-partitions (8 total leaves)
    split_k_chunks: list[torch.Tensor] = []
    split_v_chunks: list[torch.Tensor] = []
    split_masks: list[torch.Tensor] = []
    for k_c, v_c, m_c in zip(k_chunks, v_chunks, masks):
        half = int(k_c.shape[-2]) // 2
        split_k_chunks.extend([k_c[..., :half, :], k_c[..., half:, :]])
        split_v_chunks.extend([v_c[..., :half, :], v_c[..., half:, :]])
        split_masks.extend([m_c[..., :half], m_c[..., half:]])

    leaves = compute_cp_chunk_partials(q, split_k_chunks, split_v_chunks, split_masks)
    assert len(leaves) == 8
    _, _, hier_out = hier_softmax_reduce_tree(leaves)
    assert float((hier_out - ref_out).abs().max().item()) < 1e-5


@pytest.mark.parametrize("empty_indices", ([0], [1, 3], [0, 1, 2, 3]))
def test_empty_partition_safety_no_nan_or_inf(empty_indices: list[int]) -> None:
    gen = torch.Generator().manual_seed(42)
    b, h, s, d = 2, 4, 6, 32

    partials: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for rank in range(4):
        if rank in empty_indices:
            # Mix canonical empty (-inf, 0, 0) and poisoned dead splits
            if rank % 2 == 0:
                m_i = torch.full((b, h, s), -math.inf, dtype=torch.float32)
                l_i = torch.zeros((b, h, s), dtype=torch.float32)
                o_i = torch.zeros((b, h, s, d), dtype=torch.float32)
            else:
                m_i = torch.full((b, h, s), -math.inf, dtype=torch.float32)
                l_i = torch.zeros((b, h, s), dtype=torch.float32)
                o_i = torch.full((b, h, s, d), float("nan"), dtype=torch.float32)
        else:
            m_i = torch.randn((b, h, s), dtype=torch.float32, generator=gen)
            l_i = torch.rand((b, h, s), dtype=torch.float32, generator=gen) + 0.1
            o_i = torch.randn((b, h, s, d), dtype=torch.float32, generator=gen)
        partials.append((m_i, l_i, o_i))

    m_out, l_out, o_out = hier_softmax_reduce_tree(partials)
    assert not torch.isnan(m_out).any()
    assert not torch.isnan(l_out).any()
    assert not torch.isnan(o_out).any()
    assert not torch.isinf(o_out).any()

    non_empty = [partials[i] for i in range(4) if i not in empty_indices]
    if not non_empty:
        assert torch.all(m_out == -math.inf)
        assert torch.all(l_out == 0.0)
        assert torch.all(o_out == 0.0)
    else:
        _, _, expected_o = hier_softmax_reduce_tree(non_empty)
        assert float((o_out - expected_o).abs().max().item()) < 1e-6

    # Verify pairwise helper with explicit (-inf, 0, 0) and (b, h, s, 1) broadcast
    m_e = torch.full((b, h, s, 1), -math.inf, dtype=torch.float32)
    l_e = torch.zeros((b, h, s, 1), dtype=torch.float32)
    o_e = torch.zeros((b, h, s, d), dtype=torch.float32)
    m_ee, l_ee, o_ee = merge_lifted_softmax_pair(m_e, l_e, o_e, m_e, l_e, o_e)
    assert torch.all(m_ee == -math.inf)
    assert torch.all(l_ee == 0.0)
    assert torch.all(o_ee == 0.0)
    assert not torch.isnan(o_ee).any()


def test_cp_attention_with_all_masked_rows_and_empty_kv_chunks() -> None:
    gen = torch.Generator().manual_seed(19)
    q = torch.randn((1, 2, 4, 32), dtype=torch.float32, generator=gen)
    k0 = torch.randn((1, 2, 4, 32), dtype=torch.float32, generator=gen)
    v0 = torch.randn((1, 2, 4, 32), dtype=torch.float32, generator=gen)
    k1 = torch.empty((1, 2, 0, 32), dtype=torch.float32)
    v1 = torch.empty((1, 2, 0, 32), dtype=torch.float32)
    # Row 0 and Row 2 completely masked across all CP partitions!
    mask0 = torch.tensor(
        [
            [False, False, False, False],
            [True, True, False, False],
            [False, False, False, False],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )
    mask1 = torch.zeros((4, 0), dtype=torch.bool)

    cp_out, ref_out = cp_attention_reference_and_reduce(
        q, [k0, k1], [v0, v1], [mask0, mask1]
    )
    assert torch.isfinite(cp_out).all()
    assert torch.all(cp_out[:, :, 0, :] == 0.0)
    assert torch.all(cp_out[:, :, 2, :] == 0.0)
    assert float((cp_out - ref_out).abs().max().item()) < 1e-5


@pytest.mark.parametrize("cp_size", (2, 4))
def test_build_cp_softmax_compiled_plan_verifies_and_disjoint(cp_size: int) -> None:
    plan = build_cp_softmax_compiled_plan(
        cp_size=cp_size,
        num_heads=16,
        head_dim=256,
        max_batch=64,
        split_k=2,
    )
    plan.verify()

    assert plan.entrypoint is EntrypointKind.COMPILED_OP_PLAN
    assert plan.op_kind == "cp_hier_softmax_reduce"
    assert plan.contract.numerics is NumericsContract.BIT_EXACT
    assert plan.workspace_plan.scope_id == "cp_hier_softmax"
    assert plan.workspace_plan.capture_safe is True

    slot_names = [s.value_names[0] for s in plan.workspace_plan.slots]
    assert slot_names == ["m_stage", "l_stage", "o_stage"]
    for slot in plan.workspace_plan.slots:
        assert slot.mem_scope is MemScope.P2P_VISIBLE
        assert slot.byte_offset % 256 == 0

    (merge_node,) = plan.ir_graph.nodes
    assert merge_node.effects.collective is not None
    assert merge_node.effects.collective.kind == "hier_softmax_reduce"
    assert merge_node.effects.collective.alg_class == ALG_C1_LIFTED
    assert merge_node.effects.collective.red_op == RED_ONLINE_SOFTMAX_F32
    assert merge_node.effects.collective.group_name == f"cp_softmax_{cp_size}"
    assert merge_node.effects.collective.group_ranks == tuple(range(cp_size))
    assert merge_node.attrs["empty_partition_safe"] is True

    assert len(plan.witnesses) == 1
    w = plan.witnesses[0]
    assert w.kind == "weak_bisim"
    assert w.rule == "unify_c1_lifted_softmax_tree"
    assert w.eps_kl == 0.0

    # Verify independent local linear op has disjoint EffectSpec
    vals = dict(plan.ir_graph.values)
    vals["dense_in"] = IRValue(
        "dense_in", (8, 256), MG_DTYPE_BF16, 8 * 256 * 2, is_persistent=True
    )
    vals["dense_out"] = IRValue(
        "dense_out", (8, 256), MG_DTYPE_BF16, 8 * 256 * 2, is_persistent=True
    )
    dense_node = IRNode(
        kind=MG_OP_LINEAR,
        mg_dtype=MG_DTYPE_BF16,
        inputs=["dense_in"],
        outputs=["dense_out"],
        effects=EffectSpec(reads=("dense_in",), writes=("dense_out",)),
    )
    g = MeshIRGraph(nodes=[merge_node, dense_node], values=vals)
    g.build_partial_order()
    assert g.are_independent(0, 1) is True

    owner = ScopedWorkspaceOwner()
    b0 = owner.acquire_buffer(plan.workspace_plan, stream_key="cp_s0")
    b1 = owner.acquire_buffer(plan.workspace_plan, stream_key="cp_s1")
    assert b0.data_ptr() != b1.data_ptr()
    assert (
        plan.plan_digest()
        == build_cp_softmax_compiled_plan(cp_size, 16, 256, 64, split_k=2).plan_digest()
    )


def test_cp_softmax_fail_closed_invalid_args() -> None:
    for bad_cp in (0, 1, -2):
        with pytest.raises((CpSoftmaxPlanError, NoFeasiblePlanError, ValueError)):
            build_cp_softmax_compiled_plan(bad_cp, 8, 64, 16)
    with pytest.raises((CpSoftmaxPlanError, NoFeasiblePlanError, ValueError)):
        build_cp_softmax_compiled_plan(2, 0, 64, 16)
    with pytest.raises((CpSoftmaxPlanError, NoFeasiblePlanError, ValueError)):
        hier_softmax_reduce_tree([])


def _run_two_cp_ranks(fn0, fn1):
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(fn0)
        f1 = pool.submit(fn1)
        return f0.result(), f1.result()


def _reference_vllm_cp_lse(
    o0: torch.Tensor,
    lse0: torch.Tensor,
    o1: torch.Tensor,
    lse1: torch.Tensor,
    *,
    reduce_scatter_heads: bool,
    is_lse_base_on_e: bool,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Reference matching vLLM ``cp_lse_ag_out_ar`` / ``cp_lse_ag_out_rs``."""
    out_dtype = o0.dtype
    ln2 = math.log(2.0)
    log2_e = 1.0 / ln2
    a_l = lse0.float()
    b_l = lse1.float()
    va = torch.isfinite(a_l)
    vb = torch.isfinite(b_l)
    la = torch.where(va, a_l if is_lse_base_on_e else a_l * ln2, -math.inf)
    lb = torch.where(vb, b_l if is_lse_base_on_e else b_l * ln2, -math.inf)
    m = torch.maximum(la, lb)
    wa = torch.where(va, torch.exp(torch.where(va, la - m, 0.0)), 0.0)
    wb = torch.where(vb, torch.exp(torch.where(vb, lb - m, 0.0)), 0.0)
    denom = wa + wb
    oa = torch.where(va.unsqueeze(-1), o0.float(), 0.0)
    ob = torch.where(vb.unsqueeze(-1), o1.float(), 0.0)
    out = torch.where(
        (denom > 0.0).unsqueeze(-1),
        (wa.unsqueeze(-1) * oa + wb.unsqueeze(-1) * ob)
        / denom.clamp_min(1e-30).unsqueeze(-1),
        0.0,
    ).to(out_dtype)
    lse_e = torch.where(denom > 0.0, m + torch.log(denom.clamp_min(1e-30)), -math.inf)
    lse = (
        lse_e
        if is_lse_base_on_e
        else torch.where(denom > 0.0, lse_e * log2_e, -math.inf)
    )

    if reduce_scatter_heads:
        h2 = o0.shape[1] // 2
        return (out[:, :h2, :], lse[:, :h2]), (out[:, h2:, :], lse[:, h2:])
    return (out, lse), (out, lse)


def _snr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    r = ref.float()
    e = r - approx.float()
    sig = float(r.pow(2).sum().item())
    err = float(e.pow(2).sum().item())
    if err == 0.0:
        return 100.0
    return 10.0 * math.log10(sig / err)


@pytest.mark.parametrize("reduce_scatter_heads", (False, True))
@pytest.mark.parametrize("return_lse", (False, True))
@pytest.mark.parametrize("is_lse_base_on_e", (True, False))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_mesh_ipc_cp_softmax_reducer_parity_with_vllm_cp_lse(
    reduce_scatter_heads: bool,
    return_lse: bool,
    is_lse_base_on_e: bool,
    dtype: torch.dtype,
) -> None:
    b, h, d = 6, 8, 128
    r0, r1 = MeshIpcCpSoftmaxReducer.create_cpu_pair(
        num_heads=h, head_dim=d, max_batch=32, wire_codec="bf16"
    )
    assert isinstance(r0.compiled_plan, CpSoftmaxCompiledPlan)
    gen = torch.Generator().manual_seed(
        500 + int(reduce_scatter_heads) * 3 + int(is_lse_base_on_e) * 7
    )

    for step in range(3):
        o0 = torch.randn((b, h, d), dtype=dtype, generator=gen)
        o1 = torch.randn((b, h, d), dtype=dtype, generator=gen)
        lse0 = torch.randn((b, h), dtype=torch.float32, generator=gen) * 3.0
        lse1 = torch.randn((b, h), dtype=torch.float32, generator=gen) * 3.0

        res0, res1 = _run_two_cp_ranks(
            partial(
                r0.combine,
                o0,
                lse0,
                reduce_scatter_heads=reduce_scatter_heads,
                return_lse=return_lse,
                is_lse_base_on_e=is_lse_base_on_e,
            ),
            partial(
                r1.combine,
                o1,
                lse1,
                reduce_scatter_heads=reduce_scatter_heads,
                return_lse=return_lse,
                is_lse_base_on_e=is_lse_base_on_e,
            ),
        )
        (exp_o0, exp_l0), (exp_o1, exp_l1) = _reference_vllm_cp_lse(
            o0,
            lse0,
            o1,
            lse1,
            reduce_scatter_heads=reduce_scatter_heads,
            is_lse_base_on_e=is_lse_base_on_e,
        )
        tol = 1e-5 if dtype == torch.float32 else 2e-2
        for res, exp_o, exp_l in ((res0, exp_o0, exp_l0), (res1, exp_o1, exp_l1)):
            if return_lse:
                got_o, got_l = res
                assert got_l.shape == exp_l.shape
                assert got_l.dtype == torch.float32
                torch.testing.assert_close(got_l, exp_l, atol=1e-5, rtol=1e-5)
            else:
                got_o = res
            assert got_o.shape == exp_o.shape
            assert got_o.dtype == dtype
            torch.testing.assert_close(
                got_o.float(), exp_o.float(), atol=tol, rtol=tol
            )
        assert int(r0.ctrl_local[0].item()) == step + 1
        assert int(r1.ctrl_local[0].item()) == step + 1
    r0.destroy()
    r1.destroy()


@pytest.mark.parametrize("is_lse_base_on_e", (True, False))
def test_mesh_ipc_cp_softmax_reducer_empty_and_poisoned_partitions(
    is_lse_base_on_e: bool,
) -> None:
    b, h, d = 4, 4, 64
    r0, r1 = MeshIpcCpSoftmaxReducer.create_cpu_pair(
        num_heads=h, head_dim=d, max_batch=16, wire_codec="bf16"
    )
    gen = torch.Generator().manual_seed(919)
    o0 = torch.randn((b, h, d), dtype=torch.bfloat16, generator=gen)
    o1 = torch.randn((b, h, d), dtype=torch.bfloat16, generator=gen)
    lse0 = torch.randn((b, h), dtype=torch.float32, generator=gen)
    lse1 = torch.randn((b, h), dtype=torch.float32, generator=gen)

    # Row 0: rank 0 empty (-inf + NaN output), rank 1 valid
    lse0[0, :] = -math.inf
    o0[0, :, :] = float("nan")
    # Row 1: rank 0 valid, rank 1 empty (-inf + +inf output)
    lse1[1, :] = -math.inf
    o1[1, :, :] = float("inf")
    # Row 2: BOTH empty (-inf + NaN)
    lse0[2, :] = -math.inf
    lse1[2, :] = -math.inf
    o0[2, :, :] = float("nan")
    o1[2, :, :] = float("nan")

    (out0, mlse0), (out1, mlse1) = _run_two_cp_ranks(
        partial(
            r0.combine,
            o0,
            lse0,
            reduce_scatter_heads=False,
            return_lse=True,
            is_lse_base_on_e=is_lse_base_on_e,
        ),
        partial(
            r1.combine,
            o1,
            lse1,
            reduce_scatter_heads=False,
            return_lse=True,
            is_lse_base_on_e=is_lse_base_on_e,
        ),
    )
    for out, mlse in ((out0, mlse0), (out1, mlse1)):
        assert torch.isfinite(out).all()
        assert not torch.isnan(mlse).any()
        assert torch.equal(out[0], o1[0])
        assert torch.equal(mlse[0], lse1[0])
        assert torch.equal(out[1], o0[1])
        assert torch.equal(mlse[1], lse0[1])
        assert torch.all(out[2] == 0.0)
        assert torch.all(mlse[2] == -math.inf)

    # Also verify merge_lse_pair handles +inf / NaN LSE gracefully
    o_nan, l_nan = merge_lse_pair(
        o0[3:4],
        torch.full((1, h), float("nan")),
        o1[3:4],
        lse1[3:4],
        is_lse_base_on_e=is_lse_base_on_e,
    )
    assert torch.equal(o_nan, o1[3:4])
    assert torch.equal(l_nan, lse1[3:4])
    r0.destroy()
    r1.destroy()


@pytest.mark.parametrize("reduce_scatter_heads", (False, True))
def test_mesh_ipc_cp_softmax_reducer_had6_pk_wire_and_cuda_bindings(
    monkeypatch: pytest.MonkeyPatch,
    reduce_scatter_heads: bool,
) -> None:
    b, h, d = 8, 8, 256
    r0, r1 = MeshIpcCpSoftmaxReducer.create_cpu_pair(
        num_heads=h,
        head_dim=d,
        max_batch=32,
        wire_codec="had_int6_pk",
        min_compress_bytes=0,
    )
    gen = torch.Generator().manual_seed(707 + int(reduce_scatter_heads))
    o0 = torch.randn((b, h, d), dtype=torch.bfloat16, generator=gen)
    o1 = torch.randn((b, h, d), dtype=torch.bfloat16, generator=gen)
    lse0 = torch.randn((b, h), dtype=torch.float32, generator=gen)
    lse1 = torch.randn((b, h), dtype=torch.float32, generator=gen)

    (got0, gl0), (got1, gl1) = _run_two_cp_ranks(
        partial(
            r0.combine,
            o0,
            lse0,
            reduce_scatter_heads=reduce_scatter_heads,
            return_lse=True,
        ),
        partial(
            r1.combine,
            o1,
            lse1,
            reduce_scatter_heads=reduce_scatter_heads,
            return_lse=True,
        ),
    )
    (exp_o0, exp_l0), (exp_o1, exp_l1) = _reference_vllm_cp_lse(
        o0,
        lse0,
        o1,
        lse1,
        reduce_scatter_heads=reduce_scatter_heads,
        is_lse_base_on_e=True,
    )
    assert r0.last_wire_codec_used == "had_int6_pk"
    assert r1.last_wire_codec_used == "had_int6_pk"
    assert r0.last_wire_bytes < r0.last_bf16_baseline_bytes * 0.45
    assert _snr_db(exp_o0, got0) > 28.0
    assert _snr_db(exp_o1, got1) > 28.0
    torch.testing.assert_close(gl0, exp_l0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gl1, exp_l1, atol=1e-5, rtol=1e-5)

    # Verify _bind_cp_lib_symbols + CUDA call dispatch for both bf16 & had6_pk
    dummy = SimpleNamespace(
        sm120_cp_softmax_p2p_push_bf16=SimpleNamespace(),
        sm120_cp_softmax_p2p_wait_merge_bf16=SimpleNamespace(),
        sm120_cp_softmax_p2p_push_had6_pk=SimpleNamespace(),
        sm120_cp_softmax_p2p_wait_merge_had6_pk=SimpleNamespace(),
    )
    _bind_cp_lib_symbols(dummy)  # type: ignore[arg-type]
    assert len(dummy.sm120_cp_softmax_p2p_push_bf16.argtypes) == 10
    assert len(dummy.sm120_cp_softmax_p2p_wait_merge_bf16.argtypes) == 12
    assert len(dummy.sm120_cp_softmax_p2p_push_had6_pk.argtypes) == 10
    assert len(dummy.sm120_cp_softmax_p2p_wait_merge_had6_pk.argtypes) == 12

    r0._backend = "cuda"
    r0._local_base_ptr = int(r0.symm_arena.data_ptr())
    r0._peer_base_ptr = int(r0.peer_arena.data_ptr())
    r0._local_flag_ptr = r0._local_base_ptr + r0._layout.flags_offset
    r0._peer_flag_ptr = r0._peer_base_ptr + r0._layout.flags_offset
    r0._dev_seq_ptr = int(r0.ctrl_local.data_ptr())
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _dev=None: SimpleNamespace(cuda_stream=0),
    )
    calls: list[str] = []
    r0._lib = SimpleNamespace(  # type: ignore[assignment]
        sm120_cp_softmax_p2p_push_bf16=lambda *_: calls.append("push_bf16") or 0,
        sm120_cp_softmax_p2p_wait_merge_bf16=lambda *_: calls.append("wait_bf16") or 0,
        sm120_cp_softmax_p2p_push_had6_pk=lambda *_: calls.append("push_had6") or 0,
        sm120_cp_softmax_p2p_wait_merge_had6_pk=lambda *_: (
            calls.append("wait_had6") or 0
        ),
    )
    c_out = r0.combine(o0, lse0, reduce_scatter_heads=reduce_scatter_heads)
    assert calls == ["push_had6", "wait_had6"]
    assert c_out.shape == (b, h // 2 if reduce_scatter_heads else h, d)
    calls.clear()
    r0.wire_codec = "bf16"
    c_out2, c_lse2 = r0.combine(
        o0, lse0, reduce_scatter_heads=reduce_scatter_heads, return_lse=True
    )
    assert calls == ["push_bf16", "wait_bf16"]
    assert c_out2.shape == (b, h // 2 if reduce_scatter_heads else h, d)
    assert c_lse2.shape == (b, h // 2 if reduce_scatter_heads else h)

    # Verify fail-closed validation on build_cp_softmax_reducer
    with pytest.raises((CpSoftmaxPlanError, NoFeasiblePlanError, ValueError)):
        build_cp_softmax_reducer(cp_size=4)
    with pytest.raises((CpSoftmaxPlanError, NoFeasiblePlanError, ValueError)):
        build_cp_softmax_reducer(cp_size=2, wire_codec="bad_codec")
    with pytest.raises((CpSoftmaxPlanError, NoFeasiblePlanError, ValueError)):
        build_cp_softmax_reducer(cp_size=2, head_dim=96, wire_codec="had_int6_pk")
    with pytest.raises((CpSoftmaxPlanError, NoFeasiblePlanError, ValueError)):
        build_cp_softmax_reducer(device_group=None, cp_size=2)

    r0.destroy()
    r1.destroy()


@pytest.mark.parametrize("wire_codec", ["bf16", "had_int6_pk"])
@pytest.mark.parametrize("reduce_scatter_heads", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_cp_softmax_strip_mines_beyond_tile_window(
    wire_codec: str,
    reduce_scatter_heads: bool,
    return_lse: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B > tile_batch strip-mines bit-identically across AR/RS, return_lse, -inf."""
    torch.manual_seed(20261130)
    tile_batch = 4
    batch = 11
    num_heads = 8
    head_dim = 128
    h_out = num_heads // 2 if reduce_scatter_heads else num_heads
    # Threshold between 1 tile (4 * h_out rows) and full batch (11 * h_out rows)
    # so had_int6_pk must be decided on logical batch size, not per-tile size.
    min_compress = 6 * h_out * head_dim * 2

    o0 = torch.randn((batch, num_heads, head_dim), dtype=torch.bfloat16)
    o1 = torch.randn((batch, num_heads, head_dim), dtype=torch.bfloat16)
    lse0 = torch.randn((batch, num_heads), dtype=torch.float32) * 2.0 + 1.0
    lse1 = torch.randn((batch, num_heads), dtype=torch.float32) * 2.0 + 1.0

    # Inject empty -inf partitions across chunk boundaries + poisoned outputs
    lse0[0, :] = -math.inf
    o0[0, :, :] = float("nan")
    lse0[5, :] = -math.inf
    lse1[3, :] = -math.inf
    o1[3, :, :] = float("nan")
    lse1[9, :] = -math.inf
    lse0[10, :] = -math.inf
    lse1[10, :] = -math.inf

    ref0, ref1 = MeshIpcCpSoftmaxReducer.create_cpu_pair(
        num_heads=num_heads,
        head_dim=head_dim,
        max_batch=batch + 4,
        wire_codec=wire_codec,
        min_compress_bytes=min_compress,
    )
    sm0, sm1 = MeshIpcCpSoftmaxReducer.create_cpu_pair(
        num_heads=num_heads,
        head_dim=head_dim,
        max_batch=tile_batch,
        wire_codec=wire_codec,
        min_compress_bytes=min_compress,
    )
    assert sm0.tile_batch == tile_batch

    ref_res0, ref_res1 = _run_two_cp_ranks(
        lambda: ref0.combine(
            o0,
            lse0,
            reduce_scatter_heads=reduce_scatter_heads,
            return_lse=return_lse,
        ),
        lambda: ref1.combine(
            o1,
            lse1,
            reduce_scatter_heads=reduce_scatter_heads,
            return_lse=return_lse,
        ),
    )
    sm_res0, sm_res1 = _run_two_cp_ranks(
        lambda: sm0.combine(
            o0,
            lse0,
            reduce_scatter_heads=reduce_scatter_heads,
            return_lse=return_lse,
        ),
        lambda: sm1.combine(
            o1,
            lse1,
            reduce_scatter_heads=reduce_scatter_heads,
            return_lse=return_lse,
        ),
    )

    if return_lse:
        assert isinstance(ref_res0, tuple) and isinstance(sm_res0, tuple)
        assert isinstance(ref_res1, tuple) and isinstance(sm_res1, tuple)
        assert torch.equal(sm_res0[0], ref_res0[0])
        assert torch.equal(sm_res1[0], ref_res1[0])
        assert torch.equal(sm_res0[1], ref_res0[1])
        assert torch.equal(sm_res1[1], ref_res1[1])
        assert not torch.isnan(sm_res0[0]).any()
        assert not torch.isnan(sm_res1[0]).any()
        assert torch.isneginf(sm_res0[1][10]).all()
        assert torch.isneginf(sm_res1[1][10]).all()
    else:
        assert isinstance(ref_res0, torch.Tensor) and isinstance(sm_res0, torch.Tensor)
        assert isinstance(ref_res1, torch.Tensor) and isinstance(sm_res1, torch.Tensor)
        assert torch.equal(sm_res0, ref_res0)
        assert torch.equal(sm_res1, ref_res1)
        assert not torch.isnan(sm_res0).any()
        assert not torch.isnan(sm_res1).any()
        assert (sm_res0[10] == 0).all()
        assert (sm_res1[10] == 0).all()

    assert sm0.last_wire_codec_used == ref0.last_wire_codec_used == wire_codec
    assert sm1.last_wire_codec_used == ref1.last_wire_codec_used == wire_codec
    assert sm0.last_wire_bytes == ref0.last_wire_bytes
    assert sm1.last_wire_bytes == ref1.last_wire_bytes

    # CUDA graph capture still fails closed when B > tile_batch
    sm0._backend = "cuda"
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(CpSoftmaxPlanError, match="CUDA graph capture"):
        sm0.combine(o0, lse0, reduce_scatter_heads=reduce_scatter_heads)

    for r in (ref0, ref1, sm0, sm1):
        r.destroy()
