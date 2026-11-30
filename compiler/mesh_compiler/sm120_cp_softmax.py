# SPDX-License-Identifier: Apache-2.0
"""Hierarchical Context Parallelism (CP > 1 / HIER_SOFTMAX_REDUCE) for SM120.

Implements the ``ALG_C1_LIFTED`` (``RED_ONLINE_SOFTMAX_F32``) empty-partition-safe
online-softmax merge operator unifying intra-GPU Split-K and inter-GPU CP ranks
into a single associative binary reduction tree, plus Entry-B ``CompiledOpPlan``
emission and full-SDPA equivalence verification.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from .algebra import ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32
from .codec_registry import (
    CollectiveEffect,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    LoweringCertificate,
    MemScope,
    NoFeasiblePlanError,
    NumericsContract,
    WorkloadContract,
)
from .compiled_plan import (
    CompiledOpPlan,
    ScopedWorkspacePlan,
    WorkspaceSlotSpec,
    build_compiled_op_plan,
)
from .numerics_ir import (
    MG_BUF_TRANSIENT,
    MG_DTYPE_BF16,
    MG_DTYPE_F32,
    MG_OP_ATTN_SPLIT_MERGE,
    IRNode,
    IRValue,
    MeshIRGraph,
)

CP_DEFAULT_TARGET = "sm120_rtx5090"
CP_DEFAULT_PROFILE_ID = "sm120_act_wire_comm_v1"
_ALIGN_BYTES = 256


class CpSoftmaxPlanError(NoFeasiblePlanError, ValueError):
    """Fail-closed exception compatible with NoFeasiblePlanError and ValueError."""


def _align_up(value: int, align: int = _ALIGN_BYTES) -> int:
    if value <= 0:
        return 0
    return ((value + align - 1) // align) * align


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CpSoftmaxPlanError(f"{name} must be a positive int, got {value!r}")
    return int(value)


def merge_lifted_softmax_pair(
    m_a: torch.Tensor,
    l_a: torch.Tensor,
    o_a: torch.Tensor,
    m_b: torch.Tensor,
    l_b: torch.Tensor,
    o_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge two online-softmax partials ``(m, l, o)`` safely across empty splits.

    Inputs follow ``ALG_C1_LIFTED`` normalized partial semantics:
      - ``m``: running row-wise max score (``-inf`` when partition is empty)
      - ``l``: running sum of ``exp(s - m)`` (``0.0`` when partition is empty)
      - ``o``: normalized partial attention output ``sum(exp(s - m) * v) / l``
        (``0.0`` when partition is empty)

    Empty or poisoned partitions (``l <= 0`` or non-finite ``m`` / ``l``) are
    masked before exponentiation so ``(-inf) - (-inf)`` and ``0 / 0`` never
    produce ``NaN``.
    """
    if m_a.shape != m_b.shape or l_a.shape != l_b.shape:
        raise CpSoftmaxPlanError(
            f"Mismatched scalar partial shapes: m=({tuple(m_a.shape)}, "
            f"{tuple(m_b.shape)}), l=({tuple(l_a.shape)}, {tuple(l_b.shape)})"
        )
    if m_a.shape != l_a.shape:
        raise CpSoftmaxPlanError(
            f"m and l shapes must match, got {tuple(m_a.shape)} vs {tuple(l_a.shape)}"
        )
    if o_a.shape != o_b.shape or o_a.ndim < 1:
        raise CpSoftmaxPlanError(
            f"o_a and o_b must share shape with ndim >= 1, got "
            f"{tuple(o_a.shape)} vs {tuple(o_b.shape)}"
        )

    if m_a.shape == o_a.shape[:-1]:
        squeeze_scalar = True
        ma = m_a.unsqueeze(-1).float()
        la = l_a.unsqueeze(-1).float()
        mb = m_b.unsqueeze(-1).float()
        lb = l_b.unsqueeze(-1).float()
    elif m_a.shape == o_a.shape[:-1] + (1,):
        squeeze_scalar = False
        ma = m_a.float()
        la = l_a.float()
        mb = m_b.float()
        lb = l_b.float()
    else:
        raise CpSoftmaxPlanError(
            f"m/l shape {tuple(m_a.shape)} is incompatible with o shape "
            f"{tuple(o_a.shape)}"
        )

    out_dtype = o_a.dtype
    oa = o_a.float()
    ob = o_b.float()

    valid_a = torch.isfinite(la) & (la > 0.0) & torch.isfinite(ma)
    valid_b = torch.isfinite(lb) & (lb > 0.0) & torch.isfinite(mb)

    neg_inf = torch.full_like(ma, -math.inf)
    zero_s = torch.zeros_like(la)
    zero_o = torch.zeros_like(oa)

    ma_safe = torch.where(valid_a, ma, neg_inf)
    mb_safe = torch.where(valid_b, mb, neg_inf)
    la_safe = torch.where(valid_a, la, zero_s)
    lb_safe = torch.where(valid_b, lb, zero_s)
    oa_safe = torch.where(valid_a, oa, zero_o)
    ob_safe = torch.where(valid_b, ob, zero_o)

    m_max = torch.maximum(ma_safe, mb_safe)
    # Guard diff before exp() so (-inf) - (-inf) never enters exp().
    diff_a = torch.where(valid_a, ma_safe - m_max, zero_s)
    diff_b = torch.where(valid_b, mb_safe - m_max, zero_s)
    alpha = torch.where(valid_a, torch.exp(diff_a), zero_s)
    beta = torch.where(valid_b, torch.exp(diff_b), zero_s)

    wa = la_safe * alpha
    wb = lb_safe * beta
    l_out = wa + wb
    o_num = oa_safe * wa + ob_safe * wb
    o_out = torch.where(
        l_out > 0.0,
        o_num / l_out.clamp_min(1e-30),
        zero_o,
    )

    if squeeze_scalar:
        m_out = m_max.squeeze(-1)
        l_out_ret = l_out.squeeze(-1)
    else:
        m_out = m_max
        l_out_ret = l_out
    return m_out, l_out_ret, o_out.to(out_dtype)


def hier_softmax_reduce_tree(
    partials: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce ``(m, l, o)`` partials via an empty-partition-safe binary tree.

    Unifies intra-GPU Split-K partitions and inter-GPU CP ranks under the
    ``ALG_C1_LIFTED`` associative monoid, accumulating intermediates in FP32 and
    casting the root output back to ``partials[0][2].dtype``.
    """
    if not partials:
        raise CpSoftmaxPlanError(
            "hier_softmax_reduce_tree requires at least 1 partial tuple"
        )
    out_dtype = partials[0][2].dtype
    ref_m_shape = partials[0][0].shape
    ref_l_shape = partials[0][1].shape
    ref_o_shape = partials[0][2].shape

    cur: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for idx, item in enumerate(partials):
        if len(item) != 3:
            raise CpSoftmaxPlanError(
                f"Partial {idx} must be a 3-tuple (m, l, o), got len={len(item)}"
            )
        m_i, l_i, o_i = item
        if (
            m_i.shape != ref_m_shape
            or l_i.shape != ref_l_shape
            or o_i.shape != ref_o_shape
        ):
            raise CpSoftmaxPlanError(
                f"Partial {idx} shape mismatch against partial 0: "
                f"({tuple(m_i.shape)}, {tuple(l_i.shape)}, {tuple(o_i.shape)}) vs "
                f"({tuple(ref_m_shape)}, {tuple(ref_l_shape)}, {tuple(ref_o_shape)})"
            )
        cur.append((m_i.float(), l_i.float(), o_i.float()))

    if len(cur) == 1:
        m0, l0, o0 = cur[0]
        m_root, l_root, o_root = merge_lifted_softmax_pair(
            m0,
            l0,
            o0,
            torch.full_like(m0, -math.inf),
            torch.zeros_like(l0),
            torch.zeros_like(o0),
        )
        return m_root, l_root, o_root.to(out_dtype)

    while len(cur) > 1:
        nxt: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for idx in range(0, len(cur), 2):
            if idx + 1 < len(cur):
                nxt.append(merge_lifted_softmax_pair(*cur[idx], *cur[idx + 1]))
            else:
                nxt.append(cur[idx])
        cur = nxt

    m_root, l_root, o_root = cur[0]
    return m_root, l_root, o_root.to(out_dtype)


def build_cp_softmax_compiled_plan(
    cp_size: int,
    num_heads: int,
    head_dim: int,
    max_batch: int,
    *,
    scope_id: str = "cp_hier_softmax",
    split_k: int = 1,
    stream_key: str = "cp_softmax",
    target: str = CP_DEFAULT_TARGET,
    profile_id: str = CP_DEFAULT_PROFILE_ID,
    digest: str = "",
) -> CompiledOpPlan:
    """Build and verify an Entry-B ``CompiledOpPlan`` for ``HIER_SOFTMAX_REDUCE``.

    Args:
        cp_size: Context-parallel world size (must be > 1).
        num_heads: Number of query attention heads.
        head_dim: Head dimension.
        max_batch: Maximum token/batch row capacity in the staging arena.
        scope_id: Scoped workspace identifier.
        split_k: Number of intra-GPU Split-K partitions per CP rank.
        stream_key: Stream ownership key for workspace isolation.
        target: Target hardware profile identifier.
        profile_id: Certified ``ImplementationProfile`` key.
        digest: Optional external digest label.

    Returns:
        Verified Entry-B ``CompiledOpPlan`` with 256B-aligned ``m_l_o`` staging
        slots, ``CollectiveEffect(group_name=f"cp_softmax_{cp_size}")``, and
        ``EquivalenceWitness(kind="weak_bisim", rule="unify_c1_lifted_softmax_tree")``.
    """
    if isinstance(cp_size, bool) or not isinstance(cp_size, int) or cp_size < 2:
        raise CpSoftmaxPlanError(
            f"Hierarchical CP softmax requires cp_size > 1, got {cp_size!r}"
        )
    _validate_positive_int(num_heads, "num_heads")
    _validate_positive_int(head_dim, "head_dim")
    _validate_positive_int(max_batch, "max_batch")
    _validate_positive_int(split_k, "split_k")
    if not scope_id:
        raise CpSoftmaxPlanError("scope_id must be non-empty")

    num_partials = int(cp_size) * int(split_k)
    m_bytes = int(max_batch) * int(num_heads) * num_partials * 4
    l_bytes = m_bytes
    o_bytes = int(max_batch) * int(num_heads) * num_partials * int(head_dim) * 4

    off_m = 0
    off_l = _align_up(off_m + m_bytes, _ALIGN_BYTES)
    off_o = _align_up(off_l + l_bytes, _ALIGN_BYTES)
    total_bytes = _align_up(off_o + o_bytes, _ALIGN_BYTES)

    workspace_plan = ScopedWorkspacePlan(
        scope_id=scope_id,
        stream_key=stream_key,
        capture_safe=True,
        total_bytes=total_bytes,
        slots=(
            WorkspaceSlotSpec(
                slot_id=0,
                byte_offset=off_m,
                nbytes=m_bytes,
                align=_ALIGN_BYTES,
                value_names=("m_stage",),
                mem_scope=MemScope.P2P_VISIBLE,
            ),
            WorkspaceSlotSpec(
                slot_id=1,
                byte_offset=off_l,
                nbytes=l_bytes,
                align=_ALIGN_BYTES,
                value_names=("l_stage",),
                mem_scope=MemScope.P2P_VISIBLE,
            ),
            WorkspaceSlotSpec(
                slot_id=2,
                byte_offset=off_o,
                nbytes=o_bytes,
                align=_ALIGN_BYTES,
                value_names=("o_stage",),
                mem_scope=MemScope.P2P_VISIBLE,
            ),
        ),
        escaped_values=(
            "m_local",
            "l_local",
            "o_local",
            "m_out",
            "l_out",
            "o_out",
        ),
    )

    values = {
        "m_local": IRValue(
            "m_local",
            (max_batch, num_heads, split_k),
            MG_DTYPE_F32,
            max_batch * num_heads * split_k * 4,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "l_local": IRValue(
            "l_local",
            (max_batch, num_heads, split_k),
            MG_DTYPE_F32,
            max_batch * num_heads * split_k * 4,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "o_local": IRValue(
            "o_local",
            (max_batch, num_heads, split_k, head_dim),
            MG_DTYPE_F32,
            max_batch * num_heads * split_k * head_dim * 4,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "m_stage": IRValue(
            "m_stage",
            (max_batch, num_heads, num_partials),
            MG_DTYPE_F32,
            m_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        "l_stage": IRValue(
            "l_stage",
            (max_batch, num_heads, num_partials),
            MG_DTYPE_F32,
            l_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        "o_stage": IRValue(
            "o_stage",
            (max_batch, num_heads, num_partials, head_dim),
            MG_DTYPE_F32,
            o_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        "m_out": IRValue(
            "m_out",
            (max_batch, num_heads),
            MG_DTYPE_F32,
            max_batch * num_heads * 4,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "l_out": IRValue(
            "l_out",
            (max_batch, num_heads),
            MG_DTYPE_F32,
            max_batch * num_heads * 4,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "o_out": IRValue(
            "o_out",
            (max_batch, num_heads, head_dim),
            MG_DTYPE_BF16,
            max_batch * num_heads * head_dim * 2,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
    }

    witness = EquivalenceWitness(
        kind="weak_bisim",
        rule="unify_c1_lifted_softmax_tree",
        achieved_snr_db=60.0,
        eps_kl=0.0,
    )
    group_name = f"cp_softmax_{cp_size}"
    sync_cert = {
        "uniform_barrier_ok": True,
        "rank_pairing_ok": True,
        "sync_mode": "device_monotonic_epoch",
        "retire_verified": True,
        "comm_group": group_name,
    }

    merge_node = IRNode(
        kind=MG_OP_ATTN_SPLIT_MERGE,
        mg_dtype=MG_DTYPE_F32,
        inputs=["m_local", "l_local", "o_local"],
        outputs=["m_out", "l_out", "o_out"],
        u=[
            max_batch,
            num_heads,
            head_dim,
            cp_size,
            split_k,
            ALG_C1_LIFTED,
            RED_ONLINE_SOFTMAX_F32,
            0,
        ],
        effects=EffectSpec(
            reads=("m_local", "l_local", "o_local"),
            writes=("m_out", "l_out", "o_out"),
            mutates=("m_stage", "l_stage", "o_stage"),
            collective=CollectiveEffect(
                kind="hier_softmax_reduce",
                alg_class=ALG_C1_LIFTED,
                red_op=RED_ONLINE_SOFTMAX_F32,
                group_ranks=tuple(range(cp_size)),
                group_name=group_name,
                payload_count=3,
                sync_mode="device_monotonic_epoch",
            ),
        ),
        numerics=NumericsContract.BIT_EXACT,
        attrs={
            "alg_class": ALG_C1_LIFTED,
            "red_op": RED_ONLINE_SOFTMAX_F32,
            "collective_kind": "hier_softmax_reduce",
            "cp_size": int(cp_size),
            "split_k": int(split_k),
            "empty_partition_safe": True,
            "merge_levels": ("sm_split_k", f"cp_{cp_size}"),
            "staging_buffers": ("m_stage", "l_stage", "o_stage"),
            "codec_id": "bf16",
            "exec_codomain": int(ExecCodomain.MPP_F16),
        },
        cert=LoweringCertificate(
            node_idx=0,
            witnesses=(witness,),
            uniform_barrier_ok=True,
            p2p_sync_cert=sync_cert,
            alignment_ok=True,
            workspace_scope_id=scope_id,
        ),
    )

    ir_graph = MeshIRGraph(nodes=[merge_node], values=values)
    contract = WorkloadContract(
        numerics=NumericsContract.BIT_EXACT,
        mandatory_features=("cudagraph", "fp32_native"),
    )
    eff_digest = (
        digest
        or f"cp{cp_size}_sk{split_k}_h{num_heads}_d{head_dim}_b{max_batch}"
    )
    return build_compiled_op_plan(
        op_kind="cp_hier_softmax_reduce",
        target=target,
        contract=contract,
        profile_id=profile_id,
        ir_graph=ir_graph,
        workspace_plan=workspace_plan,
        witnesses=(witness,),
        digest=eff_digest,
    )


def _expand_gqa_kv(
    k: torch.Tensor, v: torch.Tensor, num_q_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    num_kv_heads = int(k.shape[-3])
    if num_kv_heads == num_q_heads:
        return k, v
    if num_q_heads % num_kv_heads != 0:
        raise CpSoftmaxPlanError(
            f"num_q_heads={num_q_heads} must be divisible by "
            f"num_kv_heads={num_kv_heads}"
        )
    rep = num_q_heads // num_kv_heads
    return k.repeat_interleave(rep, dim=-3), v.repeat_interleave(rep, dim=-3)


def _normalize_mask_chunk(
    mask: torch.Tensor | None,
    *,
    batch: int,
    num_heads: int,
    s_q: int,
    s_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(allowed_bool, additive_bias_f32)`` of shape ``[B, H, S_q, S_k]``."""
    target_shape = (batch, num_heads, s_q, s_k)
    if mask is None:
        return (
            torch.ones(target_shape, dtype=torch.bool, device=device),
            torch.zeros(target_shape, dtype=torch.float32, device=device),
        )
    m = mask.to(device=device)
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    elif m.ndim != 4:
        raise CpSoftmaxPlanError(
            f"causal_mask must have 2, 3, or 4 dims, got {tuple(mask.shape)}"
        )
    m = m.expand(target_shape)
    if m.dtype == torch.bool:
        bias = torch.where(
            m,
            torch.zeros(target_shape, dtype=torch.float32, device=device),
            torch.full(target_shape, -math.inf, dtype=torch.float32, device=device),
        )
        return m, bias
    bias = m.float()
    allowed = torch.isfinite(bias) & (bias > -1e30)
    return allowed, bias


def compute_cp_chunk_partials(
    q: torch.Tensor,
    k_chunks: Sequence[torch.Tensor],
    v_chunks: Sequence[torch.Tensor],
    causal_masks: Sequence[torch.Tensor | None] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute empty-partition-safe ``(m, l, o)`` partials per CP KV chunk."""
    if q.ndim != 4:
        raise CpSoftmaxPlanError(
            f"q must be 4D [B, H_q, S_q, D], got {tuple(q.shape)}"
        )
    if not k_chunks or len(k_chunks) != len(v_chunks):
        raise CpSoftmaxPlanError(
            f"k_chunks ({len(k_chunks)}) and v_chunks ({len(v_chunks)}) must be "
            "non-empty and equal length"
        )
    if causal_masks is not None and len(causal_masks) != len(k_chunks):
        raise CpSoftmaxPlanError(
            f"causal_masks length ({len(causal_masks)}) != k_chunks ({len(k_chunks)})"
        )

    batch, num_heads, s_q, head_dim = (int(d) for d in q.shape)
    scale = 1.0 / math.sqrt(float(head_dim))
    q_f = q.float()
    partials: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for idx, (k_c, v_c) in enumerate(zip(k_chunks, v_chunks)):
        if k_c.shape != v_c.shape or k_c.ndim != 4:
            raise CpSoftmaxPlanError(
                f"Chunk {idx} K/V shape mismatch: {tuple(k_c.shape)} vs "
                f"{tuple(v_c.shape)}"
            )
        if int(k_c.shape[0]) != batch or int(k_c.shape[-1]) != head_dim:
            raise CpSoftmaxPlanError(
                f"Chunk {idx} shape {tuple(k_c.shape)} incompatible with q "
                f"{tuple(q.shape)}"
            )
        s_k = int(k_c.shape[-2])
        if s_k == 0:
            partials.append(
                (
                    torch.full(
                        (batch, num_heads, s_q),
                        -math.inf,
                        dtype=torch.float32,
                        device=q.device,
                    ),
                    torch.zeros(
                        (batch, num_heads, s_q),
                        dtype=torch.float32,
                        device=q.device,
                    ),
                    torch.zeros(
                        (batch, num_heads, s_q, head_dim),
                        dtype=torch.float32,
                        device=q.device,
                    ),
                )
            )
            continue

        k_exp, v_exp = _expand_gqa_kv(k_c.float(), v_c.float(), num_heads)
        mask_item = None if causal_masks is None else causal_masks[idx]
        allowed, bias = _normalize_mask_chunk(
            mask_item,
            batch=batch,
            num_heads=num_heads,
            s_q=s_q,
            s_k=s_k,
            device=q.device,
        )

        scores = torch.matmul(q_f, k_exp.transpose(-2, -1)) * scale + bias
        scores = torch.where(allowed, scores, torch.full_like(scores, -math.inf))

        m_r = scores.amax(dim=-1)
        has_any = torch.isfinite(m_r)
        m_safe = torch.where(has_any, m_r, torch.zeros_like(m_r))
        exp_scores = torch.where(
            allowed & has_any.unsqueeze(-1),
            torch.exp(scores - m_safe.unsqueeze(-1)),
            torch.zeros_like(scores),
        )
        l_r = exp_scores.sum(dim=-1)
        has_mass = has_any & (l_r > 0.0)
        o_r = torch.where(
            has_mass.unsqueeze(-1),
            torch.matmul(exp_scores, v_exp) / l_r.clamp_min(1e-30).unsqueeze(-1),
            torch.zeros(
                (batch, num_heads, s_q, head_dim),
                dtype=torch.float32,
                device=q.device,
            ),
        )
        m_final = torch.where(
            has_mass, m_r, torch.full_like(m_r, -math.inf)
        )
        l_final = torch.where(has_mass, l_r, torch.zeros_like(l_r))
        partials.append((m_final, l_final, o_r))

    return partials


def cp_attention_reference_and_reduce(
    q: torch.Tensor,
    k_chunks: Sequence[torch.Tensor],
    v_chunks: Sequence[torch.Tensor],
    causal_masks: Sequence[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run partitioned CP attention + ``hier_softmax_reduce_tree`` vs full SDPA.

    Returns ``(cp_output, reference_sdpa_output)`` in ``q.dtype``. Query rows
    with zero unmasked keys across all partitions cleanly yield ``0.0`` in both
    outputs without ``NaN`` or ``Inf``.
    """
    partials = compute_cp_chunk_partials(q, k_chunks, v_chunks, causal_masks)
    _, _, cp_out_f32 = hier_softmax_reduce_tree(partials)
    cp_out = cp_out_f32.to(q.dtype)

    batch, num_heads, s_q, _head_dim = (int(d) for d in q.shape)
    non_empty_k = [k for k in k_chunks if int(k.shape[-2]) > 0]
    non_empty_v = [v for v in v_chunks if int(v.shape[-2]) > 0]
    if not non_empty_k:
        return cp_out, torch.zeros_like(cp_out)

    k_full = torch.cat(non_empty_k, dim=-2)
    v_full = torch.cat(non_empty_v, dim=-2)
    num_kv_heads = int(k_full.shape[-3])
    use_gqa = num_kv_heads != num_heads

    if causal_masks is not None:
        norm_masks = [
            _normalize_mask_chunk(
                causal_masks[i],
                batch=batch,
                num_heads=num_heads,
                s_q=s_q,
                s_k=int(k_chunks[i].shape[-2]),
                device=q.device,
            )
            for i in range(len(k_chunks))
            if int(k_chunks[i].shape[-2]) > 0
        ]
        allowed_full = torch.cat([a for a, _ in norm_masks], dim=-1)
        bias_full = torch.cat([b for _, b in norm_masks], dim=-1)
        any_valid = allowed_full.any(dim=-1, keepdim=True)
        is_all_bool = all(
            causal_masks[i] is None or causal_masks[i].dtype == torch.bool  # type: ignore[union-attr]
            for i in range(len(k_chunks))
            if int(k_chunks[i].shape[-2]) > 0
        )
        # Guard fully-masked rows before SDPA so PyTorch never returns NaN.
        if is_all_bool:
            safe_mask = allowed_full.clone()
            safe_mask[..., :1] = safe_mask[..., :1] | (~any_valid)
            attn_mask: torch.Tensor | None = safe_mask
        else:
            safe_bias = bias_full.clone()
            safe_bias[..., :1] = torch.where(
                any_valid, safe_bias[..., :1], torch.zeros_like(safe_bias[..., :1])
            )
            attn_mask = safe_bias
    else:
        any_valid = torch.ones(
            (batch, num_heads, s_q, 1), dtype=torch.bool, device=q.device
        )
        attn_mask = None

    ref_out = F.scaled_dot_product_attention(
        q.float(),
        k_full.float(),
        v_full.float(),
        attn_mask=attn_mask,
        is_causal=False,
        enable_gqa=use_gqa,
    ).to(q.dtype)
    ref_out = torch.where(any_valid, ref_out, torch.zeros_like(ref_out))
    return cp_out, ref_out


__all__ = [
    "CP_DEFAULT_PROFILE_ID",
    "CP_DEFAULT_TARGET",
    "CpSoftmaxPlanError",
    "build_cp_softmax_compiled_plan",
    "compute_cp_chunk_partials",
    "cp_attention_reference_and_reduce",
    "hier_softmax_reduce_tree",
    "merge_lifted_softmax_pair",
]
