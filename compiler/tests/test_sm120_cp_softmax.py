# SPDX-License-Identifier: Apache-2.0
"""Tests for SM120 Hierarchical Context Parallelism (CP > 1 / HIER_SOFTMAX_REDUCE)."""

from __future__ import annotations

import math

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
    CpSoftmaxPlanError,
    build_cp_softmax_compiled_plan,
    compute_cp_chunk_partials,
    cp_attention_reference_and_reduce,
    hier_softmax_reduce_tree,
    merge_lifted_softmax_pair,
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
