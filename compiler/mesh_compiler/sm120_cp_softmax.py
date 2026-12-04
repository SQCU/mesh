# SPDX-License-Identifier: Apache-2.0
"""Hierarchical Context Parallelism (CP > 1 / HIER_SOFTMAX_REDUCE) for SM120.

Implements the ``ALG_C1_LIFTED`` (``RED_ONLINE_SOFTMAX_F32``) empty-partition-safe
online-softmax merge operator unifying intra-GPU Split-K and inter-GPU CP ranks
into a single associative binary reduction tree, plus Entry-B ``CompiledOpPlan``
emission and full-SDPA equivalence verification.
"""

from __future__ import annotations

import ctypes
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
DEFAULT_CP_MIN_COMPRESS_BYTES = 64 * 1024
_ALIGN_BYTES = 256
_CP_IPC_SUPPORTED_SIZE = 2
_CP_WIRE_ALIASES = {
    "had_int6_wire_v1": "had_int6_pk",
    "had_int8_wire_v1": "had_int8",
}
_CP_HADAMARD_WIRE_CODECS = frozenset({"had_int6_pk", "had_int8"})
_CP_SUPPORTED_WIRE_CODECS = frozenset(
    {"bf16", *_CP_HADAMARD_WIRE_CODECS, *_CP_WIRE_ALIASES}
)
_CP_SIM_WAIT_TIMEOUT_S = 5.0
_CP_NUM_SLOTS = 2
_CP_FLAG_BYTES = 256

CpSoftmaxCompiledPlan = CompiledOpPlan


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


def _normalize_cp_wire_codec(wire_codec: str) -> str:
    return _CP_WIRE_ALIASES.get(wire_codec, wire_codec)


def _validate_cp_reducer_options(
    *,
    cp_size: int,
    num_heads: int,
    head_dim: int,
    max_batch: int,
    wire_codec: str,
    min_compress_bytes: int,
) -> str:
    if isinstance(cp_size, bool) or int(cp_size) != _CP_IPC_SUPPORTED_SIZE:
        raise CpSoftmaxPlanError(
            f"MeshIpcCpSoftmaxReducer requires cp_size={_CP_IPC_SUPPORTED_SIZE}, "
            f"got {cp_size!r}"
        )
    _validate_positive_int(num_heads, "num_heads")
    _validate_positive_int(head_dim, "head_dim")
    _validate_positive_int(max_batch, "max_batch")
    if wire_codec not in _CP_SUPPORTED_WIRE_CODECS:
        raise CpSoftmaxPlanError(
            f"Unsupported wire_codec={wire_codec!r} for MeshIpcCpSoftmaxReducer; "
            f"expected one of {sorted(_CP_SUPPORTED_WIRE_CODECS)}"
        )
    norm_codec = _normalize_cp_wire_codec(wire_codec)
    if norm_codec in _CP_HADAMARD_WIRE_CODECS and (int(head_dim) % 64) != 0:
        raise CpSoftmaxPlanError(
            f"CP softmax {norm_codec} requires head_dim % 64 == 0, got {head_dim}"
        )
    if (
        isinstance(min_compress_bytes, bool)
        or not isinstance(min_compress_bytes, int)
        or min_compress_bytes < 0
    ):
        raise CpSoftmaxPlanError(
            "min_compress_bytes must be a non-negative int, got "
            f"{min_compress_bytes!r}"
        )
    return norm_codec


def _bind_cp_lib_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind exclusively the unified ``sm120_tile_publish`` / ``sm120_tile_await_fold`` symbols."""
    c_vp = ctypes.c_void_p
    c_rc = ctypes.c_int
    lib.sm120_tile_publish.argtypes = [c_vp, c_vp]
    lib.sm120_tile_publish.restype = c_rc
    lib.sm120_tile_await_fold.argtypes = [c_vp, c_vp]
    lib.sm120_tile_await_fold.restype = c_rc
    return lib


def build_cp_softmax_tile_descriptors(
    *,
    num_rows: int,
    head_dim: int,
    wire_codec: str,
    push_o_ptr: int = 0,
    push_lse_ptr: int = 0,
    local_o_ptr: int = 0,
    local_lse_ptr: int = 0,
    out_o_ptr: int = 0,
    out_lse_ptr: int = 0,
    peer_o_dst_ptr: int = 0,
    peer_lse_dst_ptr: int = 0,
    local_o_src_ptr: int = 0,
    local_lse_src_ptr: int = 0,
    dev_seq_ptr: int = 0,
    peer_flag_ptr: int = 0,
    local_flag_ptr: int = 0,
    vc_id: int = 0,
    is_lse_base_on_e: bool = True,
    skip_encode_fwht: bool = False,
    skip_decode_fwht: bool = False,
) -> tuple[Any, Any]:
    """Build unified ``(Sm120TilePublishDesc, Sm120TileAwaitFoldDesc)`` for CP online-softmax.

    Uses ``SM120_TILE_MONOID_C1_ONLINE_SOFTMAX``, ``SM120_TILE_CODEC_{HAD6_PK,HAD8,BF16}``,
    ``SM120_TILE_FLAG_LSE_BASE_E``, and homomorphic ``SM120_TILE_FLAG_SKIP_FWHT``.
    """
    from .sm120_ep_ipc import (
        SM120_TILE_CODEC_BF16,
        SM120_TILE_CODEC_HAD6_PK,
        SM120_TILE_CODEC_HAD8,
        SM120_TILE_FLAG_LSE_BASE_E,
        SM120_TILE_FLAG_SKIP_FWHT,
        SM120_TILE_IDX_CONTIG,
        SM120_TILE_MONOID_C1_ONLINE_SOFTMAX,
        Sm120TileAwaitFoldDesc,
        Sm120TilePublishDesc,
    )

    norm_codec = _normalize_cp_wire_codec(wire_codec)
    if norm_codec not in ("bf16", "had_int6_pk", "had_int8"):
        raise CpSoftmaxPlanError(
            f"Unsupported CP softmax wire_codec={wire_codec!r}; "
            f"expected one of {sorted(_CP_SUPPORTED_WIRE_CODECS)}"
        )
    if norm_codec == "had_int6_pk":
        codec_id = SM120_TILE_CODEC_HAD6_PK
    elif norm_codec == "had_int8":
        codec_id = SM120_TILE_CODEC_HAD8
    else:
        codec_id = SM120_TILE_CODEC_BF16

    is_had = norm_codec in _CP_HADAMARD_WIRE_CODECS
    pub_flags = SM120_TILE_FLAG_SKIP_FWHT if (skip_encode_fwht and is_had) else 0
    fold_flags = (SM120_TILE_FLAG_LSE_BASE_E if is_lse_base_on_e else 0) | (
        SM120_TILE_FLAG_SKIP_FWHT if (skip_decode_fwht and is_had) else 0
    )

    pub = Sm120TilePublishDesc()
    pub.src = ctypes.c_void_p(push_o_ptr if num_rows > 0 else 0)
    pub.peer_dst = ctypes.c_void_p(peer_o_dst_ptr)
    pub.num_rows = int(num_rows)
    pub.row_elems = int(head_dim)
    pub.wire_codec = codec_id
    pub.index_mode = SM120_TILE_IDX_CONTIG
    pub.num_aux = 1
    pub.aux_src[0] = ctypes.c_void_p(push_lse_ptr if num_rows > 0 else 0)
    pub.aux_peer_dst[0] = ctypes.c_void_p(peer_lse_dst_ptr)
    pub.aux_row_bytes[0] = int(num_rows) * 4
    pub.vc_id = int(vc_id)
    pub.flags = int(pub_flags)
    pub.dev_seq = ctypes.c_void_p(dev_seq_ptr)
    pub.peer_flag = ctypes.c_void_p(peer_flag_ptr)

    fold = Sm120TileAwaitFoldDesc()
    fold.out = ctypes.c_void_p(out_o_ptr if num_rows > 0 else 0)
    fold.local_src = ctypes.c_void_p(local_o_ptr if num_rows > 0 else 0)
    fold.peer_src = ctypes.c_void_p(local_o_src_ptr)
    fold.local_aux = ctypes.c_void_p(local_lse_ptr if num_rows > 0 else 0)
    fold.peer_aux = ctypes.c_void_p(local_lse_src_ptr)
    fold.out_aux = ctypes.c_void_p(out_lse_ptr)
    fold.num_rows = int(num_rows)
    fold.row_elems = int(head_dim)
    fold.wire_codec = codec_id
    fold.index_mode = SM120_TILE_IDX_CONTIG
    fold.monoid_op = SM120_TILE_MONOID_C1_ONLINE_SOFTMAX
    fold.flags = int(fold_flags)
    fold.vc_id = int(vc_id)
    fold.local_flag = ctypes.c_void_p(local_flag_ptr)
    fold.dev_seq = ctypes.c_void_p(dev_seq_ptr)
    return pub, fold


def merge_lse_pair(
    local_o: torch.Tensor,
    local_lse: torch.Tensor,
    peer_o: torch.Tensor,
    peer_lse: torch.Tensor,
    *,
    is_lse_base_on_e: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Empty-partition-safe FP32 LSE-weighted merge of two CP=2 rank partials.

    Matches ``cp_softmax_compute_weights`` in ``csrc/sm120_ep_ipc.cu`` and
    vLLM's ``cp_lse_ag_out_rs`` / ``cp_lse_ag_out_ar`` exact semantics,
    preventing ``(-inf) - (-inf)`` and dead-partition ``0 * NaN`` propagation.
    """
    if local_o.shape != peer_o.shape or local_lse.shape != peer_lse.shape:
        raise CpSoftmaxPlanError(
            f"Mismatched CP partial shapes: o=({tuple(local_o.shape)}, "
            f"{tuple(peer_o.shape)}), lse=({tuple(local_lse.shape)}, "
            f"{tuple(peer_lse.shape)})"
        )
    if local_lse.shape != local_o.shape[:-1]:
        raise CpSoftmaxPlanError(
            f"lse shape {tuple(local_lse.shape)} incompatible with o shape "
            f"{tuple(local_o.shape)}"
        )

    out_dtype = local_o.dtype
    raw_a = local_lse.float()
    raw_b = peer_lse.float()
    valid_a = torch.isfinite(raw_a)
    valid_b = torch.isfinite(raw_b)
    both_valid = valid_a & valid_b
    only_a = valid_a & (~valid_b)
    only_b = (~valid_a) & valid_b

    ln2 = math.log(2.0)
    log2_e = 1.0 / ln2
    la = raw_a if is_lse_base_on_e else (raw_a * ln2)
    lb = raw_b if is_lse_base_on_e else (raw_b * ln2)

    neg_inf = torch.full_like(la, -math.inf)
    zeros_s = torch.zeros_like(la)
    la_safe = torch.where(both_valid, la, zeros_s)
    lb_safe = torch.where(both_valid, lb, zeros_s)
    m_max = torch.maximum(la_safe, lb_safe)
    wa_both = torch.exp(la_safe - m_max)
    wb_both = torch.exp(lb_safe - m_max)
    denom = wa_both + wb_both
    inv_d = torch.where(denom > 0.0, 1.0 / denom.clamp_min(1e-30), zeros_s)
    lse_both_e = m_max + torch.log(denom.clamp_min(1e-30))
    lse_both = lse_both_e if is_lse_base_on_e else (lse_both_e * log2_e)

    wa_norm = torch.where(
        both_valid,
        wa_both * inv_d,
        torch.where(only_a, torch.ones_like(la), zeros_s),
    )
    wb_norm = torch.where(
        both_valid,
        wb_both * inv_d,
        torch.where(only_b, torch.ones_like(lb), zeros_s),
    )
    merged_lse = torch.where(
        both_valid,
        lse_both,
        torch.where(only_a, raw_a, torch.where(only_b, raw_b, neg_inf)),
    )

    oa_f = local_o.float()
    ob_f = peer_o.float()
    oa = torch.where(valid_a.unsqueeze(-1), oa_f, torch.zeros_like(oa_f))
    ob = torch.where(valid_b.unsqueeze(-1), ob_f, torch.zeros_like(ob_f))
    out_f32 = wa_norm.unsqueeze(-1) * oa + wb_norm.unsqueeze(-1) * ob
    return out_f32.to(out_dtype), merged_lse


@dataclass(frozen=True)
class _CpArenaLayout:
    slot_stride_bytes: int
    o_slot_bytes: int
    lse_slot_offset_in_slot: int
    lse_slot_bytes: int
    flags_offset: int
    total_bytes: int


def _compute_cp_arena_layout(
    *, max_rows: int, head_dim: int, wire_codec: str
) -> _CpArenaLayout:
    from .sm120_ep_ipc import _wire_row_bytes

    bf16_row_bytes = int(head_dim) * 4  # headroom for FP32 CPU sim & BF16 CUDA
    wire_row_bytes = _wire_row_bytes(head_dim, wire_codec)
    o_slot_bytes = _align_up(max_rows * max(bf16_row_bytes, wire_row_bytes))
    lse_slot_bytes = _align_up(max_rows * 4)
    slot_stride = o_slot_bytes + lse_slot_bytes
    flags_offset = _CP_NUM_SLOTS * slot_stride
    total_bytes = flags_offset + _CP_FLAG_BYTES
    return _CpArenaLayout(
        slot_stride_bytes=slot_stride,
        o_slot_bytes=o_slot_bytes,
        lse_slot_offset_in_slot=o_slot_bytes,
        lse_slot_bytes=lse_slot_bytes,
        flags_offset=flags_offset,
        total_bytes=total_bytes,
    )


class MeshIpcCpSoftmaxReducer:
    """Zero-sync SM120 CUDA-IPC P2P ``HIER_SOFTMAX_REDUCE`` (CP=2) reducer.

    Uses ping-pong symmetric memory slots with system-scope PTX release/acquire
    sequence flags so consecutive CP attention layers execute without host
    synchronization and remain 100% CUDA-graph capturable.
    """

    def __init__(
        self,
        device_group: Any = None,
        *,
        cp_size: int = 2,
        num_heads: int = 16,
        head_dim: int = 256,
        max_batch: int = 8192,
        wire_codec: str = "bf16",
        min_compress_bytes: int = DEFAULT_CP_MIN_COMPRESS_BYTES,
        bundle_digest: str = "",
        device: torch.device | str | None = None,
        lib_path: str | Path | None = None,
        compiled_plan: CpSoftmaxCompiledPlan | None = None,
        vc_id: int = 0,
        skip_fwht: bool = False,
        skip_encode_fwht: bool | None = None,
        skip_decode_fwht: bool | None = None,
        _cpu_sim_state: dict[str, Any] | None = None,
    ) -> None:
        norm_codec = _validate_cp_reducer_options(
            cp_size=cp_size,
            num_heads=num_heads,
            head_dim=head_dim,
            max_batch=max_batch,
            wire_codec=wire_codec,
            min_compress_bytes=min_compress_bytes,
        )
        self.cp_size = int(cp_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.max_batch = int(max_batch)
        self.tile_batch = self.max_batch
        self.max_rows = self.max_batch * self.num_heads
        self.wire_codec = norm_codec
        self.min_compress_bytes = int(min_compress_bytes)
        self.bundle_digest = str(bundle_digest)
        self.vc_id = int(vc_id)
        self.skip_encode_fwht = bool(skip_fwht if skip_encode_fwht is None else skip_encode_fwht)
        self.skip_decode_fwht = bool(skip_fwht if skip_decode_fwht is None else skip_decode_fwht)
        self.compiled_plan = (
            compiled_plan
            if compiled_plan is not None
            else build_cp_softmax_compiled_plan(
                cp_size=self.cp_size,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                max_batch=self.max_batch,
            )
        )
        self._layout = _compute_cp_arena_layout(
            max_rows=self.max_rows,
            head_dim=self.head_dim,
            wire_codec=self.wire_codec,
        )
        self.total_arena_bytes = self._layout.total_bytes
        self._destroyed = False
        self._slot_parity = 0
        self.last_wire_codec_used: str = "bf16"
        self.last_wire_bytes: int = 0
        self.last_bf16_baseline_bytes: int = 0

        if _cpu_sim_state is not None:
            self._init_cpu_sim(_cpu_sim_state)
            return

        if device_group is None:
            raise CpSoftmaxPlanError(
                "MeshIpcCpSoftmaxReducer requires a valid CUDA device_group "
                "when not initialized via create_cpu_pair()"
            )
        self.device_group = device_group
        dev = (
            torch.device(device)
            if device is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        if dev.type != "cuda":
            raise CpSoftmaxPlanError(
                f"MeshIpcCpSoftmaxReducer requires a CUDA device, got {dev}"
            )
        self.device = dev
        self._backend = "cuda"
        self._init_cuda_backend(lib_path=lib_path)

    def _init_cpu_sim(self, sim: dict[str, Any]) -> None:
        self.device_group = None
        self.rank = int(sim["rank"])
        self.world_size = _CP_IPC_SUPPORTED_SIZE
        self.peer_rank = 1 - self.rank
        self.device = torch.device("cpu")
        self._backend = "cpu_sim"
        self._lib = None
        self.symm_arena: torch.Tensor | None = sim["local_arena"]
        self.peer_arena: torch.Tensor | None = sim["peer_arena"]
        self.handle = None
        self.ctrl_local: torch.Tensor | None = torch.zeros(
            (4,), dtype=torch.uint32, device="cpu"
        )
        self._sim_cond: threading.Condition = sim["cond"]

    def _init_cuda_backend(self, *, lib_path: str | Path | None) -> None:
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        from .sm120_ep_ipc import _enable_p2p_peer, load_sm120_ep_ipc_lib

        self.rank = int(dist.get_rank(self.device_group))
        self.world_size = int(dist.get_world_size(self.device_group))
        if self.world_size != _CP_IPC_SUPPORTED_SIZE:
            raise CpSoftmaxPlanError(
                f"MeshIpcCpSoftmaxReducer requires group world_size=2, "
                f"got {self.world_size}"
            )
        self.peer_rank = 1 - self.rank

        self._lib = _bind_cp_lib_symbols(load_sm120_ep_ipc_lib(lib_path))

        local_idx = (
            torch.cuda.current_device()
            if self.device.index is None
            else int(self.device.index)
        )
        peer_idx_t = torch.tensor([local_idx], dtype=torch.int32, device=self.device)
        gathered_idx = [torch.empty_like(peer_idx_t) for _ in range(2)]
        dist.all_gather(gathered_idx, peer_idx_t, group=self.device_group)
        _enable_p2p_peer(local_idx, int(gathered_idx[self.peer_rank].item()))

        self.symm_arena = symm_mem.empty(
            (self.total_arena_bytes,), dtype=torch.uint8, device=self.device
        )
        self.handle = symm_mem.rendezvous(
            self.symm_arena, self.device_group.group_name
        )
        self.peer_arena = self.handle.get_buffer(
            self.peer_rank, self.symm_arena.shape, torch.uint8
        )
        self.symm_arena[self._layout.flags_offset :].zero_()
        self.ctrl_local = torch.zeros((4,), dtype=torch.uint32, device=self.device)
        self.handle.barrier()

        local_base = int(self.symm_arena.data_ptr())
        peer_base = int(self.peer_arena.data_ptr())
        self._local_base_ptr = local_base
        self._peer_base_ptr = peer_base
        self._local_flag_ptr = local_base + self._layout.flags_offset
        self._peer_flag_ptr = peer_base + self._layout.flags_offset
        self._dev_seq_ptr = int(self.ctrl_local.data_ptr())

    @classmethod
    def create_cpu_pair(
        cls,
        *,
        num_heads: int = 16,
        head_dim: int = 256,
        max_batch: int = 1024,
        wire_codec: str = "bf16",
        min_compress_bytes: int = DEFAULT_CP_MIN_COMPRESS_BYTES,
        bundle_digest: str = "",
        vc_id: int = 0,
        skip_fwht: bool = False,
        skip_encode_fwht: bool | None = None,
        skip_decode_fwht: bool | None = None,
    ) -> tuple[MeshIpcCpSoftmaxReducer, MeshIpcCpSoftmaxReducer]:
        """Construct a paired two-rank CPU-simulated CP=2 softmax reducer."""
        norm_codec = _validate_cp_reducer_options(
            cp_size=2,
            num_heads=num_heads,
            head_dim=head_dim,
            max_batch=max_batch,
            wire_codec=wire_codec,
            min_compress_bytes=min_compress_bytes,
        )
        plan = build_cp_softmax_compiled_plan(
            cp_size=2,
            num_heads=num_heads,
            head_dim=head_dim,
            max_batch=max_batch,
        )
        layout = _compute_cp_arena_layout(
            max_rows=max_batch * num_heads,
            head_dim=head_dim,
            wire_codec=norm_codec,
        )
        arena0 = torch.zeros((layout.total_bytes,), dtype=torch.uint8, device="cpu")
        arena1 = torch.zeros((layout.total_bytes,), dtype=torch.uint8, device="cpu")
        cond = threading.Condition()

        r0 = cls(
            cp_size=2,
            num_heads=num_heads,
            head_dim=head_dim,
            max_batch=max_batch,
            wire_codec=norm_codec,
            min_compress_bytes=min_compress_bytes,
            bundle_digest=bundle_digest,
            compiled_plan=plan,
            vc_id=vc_id,
            skip_fwht=skip_fwht,
            skip_encode_fwht=skip_encode_fwht,
            skip_decode_fwht=skip_decode_fwht,
            _cpu_sim_state={
                "rank": 0,
                "local_arena": arena0,
                "peer_arena": arena1,
                "cond": cond,
            },
        )
        r1 = cls(
            cp_size=2,
            num_heads=num_heads,
            head_dim=head_dim,
            max_batch=max_batch,
            wire_codec=norm_codec,
            min_compress_bytes=min_compress_bytes,
            bundle_digest=bundle_digest,
            compiled_plan=plan,
            vc_id=vc_id,
            skip_fwht=skip_fwht,
            skip_encode_fwht=skip_encode_fwht,
            skip_decode_fwht=skip_decode_fwht,
            _cpu_sim_state={
                "rank": 1,
                "local_arena": arena1,
                "peer_arena": arena0,
                "cond": cond,
            },
        )
        return r0, r1

    def _ensure_alive(self) -> None:
        if self._destroyed:
            raise RuntimeError("MeshIpcCpSoftmaxReducer has been destroyed")

    def _select_codec(
        self, num_rows: int, head_dim: int, dtype: torch.dtype
    ) -> str:
        bf16_bytes = num_rows * head_dim * 2
        if (
            self.wire_codec in _CP_HADAMARD_WIRE_CODECS
            and dtype == torch.bfloat16
            and num_rows > 0
            and head_dim > 0
            and (head_dim % 64) == 0
            and bf16_bytes >= self.min_compress_bytes
        ):
            return self.wire_codec
        return "bf16"

    def build_tile_descriptors(
        self,
        *,
        num_rows: int,
        head_dim: int,
        codec: str | None = None,
        slot_parity: int = 0,
        push_o_ptr: int = 0,
        push_lse_ptr: int = 0,
        local_o_ptr: int = 0,
        local_lse_ptr: int = 0,
        out_o_ptr: int = 0,
        out_lse_ptr: int = 0,
        is_lse_base_on_e: bool = True,
        skip_encode_fwht: bool | None = None,
        skip_decode_fwht: bool | None = None,
    ) -> tuple[Any, Any]:
        """Construct unified ``(Sm120TilePublishDesc, Sm120TileAwaitFoldDesc)`` for this reducer."""
        slot_off = (int(slot_parity) & 1) * self._layout.slot_stride_bytes
        o_off = slot_off
        lse_off = slot_off + self._layout.lse_slot_offset_in_slot
        local_base = int(getattr(self, "_local_base_ptr", 0))
        peer_base = int(getattr(self, "_peer_base_ptr", 0))
        eff_codec = self.wire_codec if codec is None else codec
        eff_skip_enc = self.skip_encode_fwht if skip_encode_fwht is None else bool(skip_encode_fwht)
        eff_skip_dec = self.skip_decode_fwht if skip_decode_fwht is None else bool(skip_decode_fwht)
        return build_cp_softmax_tile_descriptors(
            num_rows=num_rows,
            head_dim=head_dim,
            wire_codec=eff_codec,
            push_o_ptr=push_o_ptr,
            push_lse_ptr=push_lse_ptr,
            local_o_ptr=local_o_ptr,
            local_lse_ptr=local_lse_ptr,
            out_o_ptr=out_o_ptr,
            out_lse_ptr=out_lse_ptr,
            peer_o_dst_ptr=peer_base + o_off,
            peer_lse_dst_ptr=peer_base + lse_off,
            local_o_src_ptr=local_base + o_off,
            local_lse_src_ptr=local_base + lse_off,
            dev_seq_ptr=int(getattr(self, "_dev_seq_ptr", 0)),
            peer_flag_ptr=int(getattr(self, "_peer_flag_ptr", 0)),
            local_flag_ptr=int(getattr(self, "_local_flag_ptr", 0)),
            vc_id=self.vc_id,
            is_lse_base_on_e=is_lse_base_on_e,
            skip_encode_fwht=eff_skip_enc,
            skip_decode_fwht=eff_skip_dec,
        )

    def _sim_barrier_exchange(self) -> None:
        assert self.ctrl_local is not None
        assert self.symm_arena is not None and self.peer_arena is not None
        flag_off = self._layout.flags_offset
        target = int(self.ctrl_local[0].item()) + 1
        peer_flag = self.peer_arena[flag_off : flag_off + 4].view(torch.uint32)
        local_flag = self.symm_arena[flag_off : flag_off + 4].view(torch.uint32)
        with self._sim_cond:
            peer_flag[0] = target
            self._sim_cond.notify_all()
            ok = self._sim_cond.wait_for(
                lambda: int(local_flag[0].item()) >= target,
                timeout=_CP_SIM_WAIT_TIMEOUT_S,
            )
            if not ok:
                raise TimeoutError(
                    f"CP rank {self.rank} timed out waiting on cp_flag={target}"
                )
        self.ctrl_local[0] = target

    def _prepare_rank_slices(
        self,
        cp_attn_out: torch.Tensor,
        cp_attn_lse: torch.Tensor,
        *,
        reduce_scatter_heads: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        num_heads = int(cp_attn_out.shape[1])
        if reduce_scatter_heads:
            h_out = num_heads // self.cp_size
            my_h0 = self.rank * h_out
            peer_h0 = self.peer_rank * h_out
            local_o = cp_attn_out[:, my_h0 : my_h0 + h_out, :].contiguous()
            local_lse = (
                cp_attn_lse[:, my_h0 : my_h0 + h_out].float().contiguous()
            )
            push_o = cp_attn_out[:, peer_h0 : peer_h0 + h_out, :].contiguous()
            push_lse = (
                cp_attn_lse[:, peer_h0 : peer_h0 + h_out].float().contiguous()
            )
        else:
            h_out = num_heads
            local_o = cp_attn_out.contiguous()
            local_lse = cp_attn_lse.float().contiguous()
            push_o = local_o
            push_lse = local_lse
        return local_o, local_lse, push_o, push_lse, h_out

    def _combine_single_tile(
        self,
        *,
        local_o: torch.Tensor,
        local_lse: torch.Tensor,
        push_o: torch.Tensor,
        push_lse: torch.Tensor,
        batch: int,
        h_out: int,
        head_dim: int,
        codec: str,
        return_lse: bool,
        is_lse_base_on_e: bool,
        skip_encode_fwht: bool = False,
        skip_decode_fwht: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        from .sm120_ep_ipc import (
            _wire_row_bytes,
            decode_combine_fwht64,
            encode_combine_fwht64,
            fwht64_orthonormal,
        )

        num_rows = batch * h_out
        o_elem_bytes = local_o.element_size()
        o_raw_bytes = num_rows * head_dim * o_elem_bytes
        is_had = codec in _CP_HADAMARD_WIRE_CODECS
        o_wire_bytes = (
            num_rows * _wire_row_bytes(head_dim, codec)
            if is_had
            else o_raw_bytes
        )
        lse_bytes = num_rows * 4

        cur_parity = self._slot_parity
        slot_off = cur_parity * self._layout.slot_stride_bytes
        self._slot_parity ^= 1
        o_off = slot_off
        lse_off = slot_off + self._layout.lse_slot_offset_in_slot

        self.last_wire_codec_used = codec
        self.last_wire_bytes = o_wire_bytes + lse_bytes
        self.last_bf16_baseline_bytes = num_rows * head_dim * 2 + lse_bytes

        if self._backend == "cpu_sim":
            assert self.symm_arena is not None and self.peer_arena is not None
            if num_rows > 0 and head_dim > 0:
                if is_had:
                    enc_in = push_o.reshape(num_rows, head_dim)
                    if skip_encode_fwht:
                        # Input is already in FWHT-64 basis; pre-applying H cancels
                        # encode_combine_fwht64's internal FWHT (H^2 = I) before quant.
                        enc_in = fwht64_orthonormal(enc_in).to(push_o.dtype)
                    pkt = encode_combine_fwht64(enc_in, codec)
                    self.peer_arena[o_off : o_off + int(pkt.numel())].copy_(pkt)
                else:
                    self.peer_arena[o_off : o_off + o_raw_bytes].copy_(
                        push_o.view(torch.uint8).reshape(-1)
                    )
                self.peer_arena[lse_off : lse_off + lse_bytes].copy_(
                    push_lse.view(torch.uint8).reshape(-1)
                )
            self._sim_barrier_exchange()

            if num_rows == 0 or head_dim == 0:
                out_o = torch.empty(
                    (batch, h_out, head_dim), dtype=local_o.dtype, device=self.device
                )
                out_lse = torch.empty(
                    (batch, h_out), dtype=torch.float32, device=self.device
                )
                return (out_o, out_lse) if return_lse else out_o

            peer_lse = (
                self.symm_arena[lse_off : lse_off + lse_bytes]
                .view(torch.float32)
                .reshape((batch, h_out))
            )
            if is_had:
                peer_o_2d = decode_combine_fwht64(
                    self.symm_arena[o_off : o_off + o_wire_bytes],
                    codec,
                    num_rows,
                    head_dim,
                    out_dtype=local_o.dtype,
                )
                if skip_decode_fwht:
                    # Keep peer payload in Hadamard domain for homomorphic C1 fold.
                    peer_o_2d = fwht64_orthonormal(peer_o_2d).to(local_o.dtype)
                peer_o = peer_o_2d.reshape((batch, h_out, head_dim))
            else:
                peer_o = (
                    self.symm_arena[o_off : o_off + o_raw_bytes]
                    .view(local_o.dtype)
                    .reshape((batch, h_out, head_dim))
                )
            out_o, out_lse = merge_lse_pair(
                local_o,
                local_lse,
                peer_o,
                peer_lse,
                is_lse_base_on_e=is_lse_base_on_e,
            )
            return (out_o, out_lse) if return_lse else out_o

        if local_o.dtype != torch.bfloat16:
            raise CpSoftmaxPlanError(
                f"CUDA MeshIpcCpSoftmaxReducer requires bfloat16 attention output, "
                f"got {local_o.dtype}"
            )
        assert self._lib is not None
        from .sm120_ep_ipc import _check_cuda_rc

        stream = ctypes.c_void_p(
            int(torch.cuda.current_stream(self.device).cuda_stream)
        )
        out_o = torch.empty(
            (batch, h_out, head_dim), dtype=torch.bfloat16, device=self.device
        )
        out_lse = (
            torch.empty((batch, h_out), dtype=torch.float32, device=self.device)
            if return_lse
            else None
        )
        out_lse_ptr = int(out_lse.data_ptr()) if out_lse is not None else 0

        pub, fold = self.build_tile_descriptors(
            num_rows=num_rows,
            head_dim=head_dim,
            codec=codec,
            slot_parity=cur_parity,
            push_o_ptr=int(push_o.data_ptr()) if num_rows > 0 else 0,
            push_lse_ptr=int(push_lse.data_ptr()) if num_rows > 0 else 0,
            local_o_ptr=int(local_o.data_ptr()) if num_rows > 0 else 0,
            local_lse_ptr=int(local_lse.data_ptr()) if num_rows > 0 else 0,
            out_o_ptr=int(out_o.data_ptr()) if num_rows > 0 else 0,
            out_lse_ptr=out_lse_ptr,
            is_lse_base_on_e=is_lse_base_on_e,
            skip_encode_fwht=skip_encode_fwht,
            skip_decode_fwht=skip_decode_fwht,
        )
        rc = self._lib.sm120_tile_publish(ctypes.byref(pub), stream)
        _check_cuda_rc(rc, f"sm120_tile_publish(cp_softmax,{codec},vc={self.vc_id})")

        rc = self._lib.sm120_tile_await_fold(ctypes.byref(fold), stream)
        _check_cuda_rc(rc, f"sm120_tile_await_fold(cp_softmax,{codec},vc={self.vc_id})")

        if return_lse:
            assert out_lse is not None
            return out_o, out_lse
        return out_o

    def combine(
        self,
        cp_attn_out: torch.Tensor,
        cp_attn_lse: torch.Tensor,
        *,
        reduce_scatter_heads: bool = False,
        return_lse: bool = False,
        is_lse_base_on_e: bool = True,
        skip_encode_fwht: bool | None = None,
        skip_decode_fwht: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Exchange and merge CP=2 attention outputs ``[B, H, D]`` and LSE ``[B, H]``.

        Matches vLLM's ``cp_lse_ag_out_ar`` (``reduce_scatter_heads=False``) and
        ``cp_lse_ag_out_rs`` (``reduce_scatter_heads=True``). ``self.max_batch``
        (``tile_batch``) is the bounded 2-slot ping-pong staging window; eager
        batches with ``B > tile_batch`` transparently strip-mine along dim 0.
        """
        self._ensure_alive()
        eff_skip_enc = self.skip_encode_fwht if skip_encode_fwht is None else bool(skip_encode_fwht)
        eff_skip_dec = self.skip_decode_fwht if skip_decode_fwht is None else bool(skip_decode_fwht)
        if cp_attn_out.ndim != 3:
            raise CpSoftmaxPlanError(
                f"cp_attn_out must be 3D [B, H, D], got {tuple(cp_attn_out.shape)}"
            )
        if cp_attn_lse.ndim != 2 or cp_attn_lse.shape != cp_attn_out.shape[:2]:
            raise CpSoftmaxPlanError(
                "cp_attn_lse must be 2D [B, H] matching "
                f"{tuple(cp_attn_out.shape[:2])}, got {tuple(cp_attn_lse.shape)}"
            )
        if cp_attn_out.device != self.device or cp_attn_lse.device != self.device:
            raise CpSoftmaxPlanError(
                f"CP softmax tensors must live on {self.device}, got "
                f"{cp_attn_out.device} and {cp_attn_lse.device}"
            )

        batch, num_heads, head_dim = (int(d) for d in cp_attn_out.shape)
        if reduce_scatter_heads:
            if (num_heads % self.cp_size) != 0:
                raise CpSoftmaxPlanError(
                    f"reduce_scatter_heads=True requires num_heads ({num_heads}) "
                    f"divisible by cp_size ({self.cp_size})"
                )
            h_out = num_heads // self.cp_size
        else:
            h_out = num_heads

        if head_dim > self.head_dim:
            raise CpSoftmaxPlanError(
                f"CP softmax head_dim {head_dim} exceeds arena head_dim={self.head_dim}"
            )

        num_rows = batch * h_out
        codec = self._select_codec(num_rows, head_dim, cp_attn_out.dtype)

        if batch <= self.max_batch and num_rows <= self.max_rows:
            local_o, local_lse, push_o, push_lse, h_out = self._prepare_rank_slices(
                cp_attn_out,
                cp_attn_lse,
                reduce_scatter_heads=reduce_scatter_heads,
            )
            return self._combine_single_tile(
                local_o=local_o,
                local_lse=local_lse,
                push_o=push_o,
                push_lse=push_lse,
                batch=batch,
                h_out=h_out,
                head_dim=head_dim,
                codec=codec,
                return_lse=return_lse,
                is_lse_base_on_e=is_lse_base_on_e,
                skip_encode_fwht=eff_skip_enc,
                skip_decode_fwht=eff_skip_dec,
            )

        if self._backend == "cuda" and torch.cuda.is_current_stream_capturing():
            raise CpSoftmaxPlanError(
                f"CP softmax batch={batch} (rows={num_rows}) exceeds staging "
                f"tile_batch={self.max_batch} (max_rows={self.max_rows}) "
                "during CUDA graph capture"
            )
        if self._backend == "cuda" and cp_attn_out.dtype != torch.bfloat16:
            raise CpSoftmaxPlanError(
                f"CUDA MeshIpcCpSoftmaxReducer requires bfloat16 attention output, "
                f"got {cp_attn_out.dtype}"
            )
        if h_out > self.max_rows:
            raise CpSoftmaxPlanError(
                f"CP softmax heads_out={h_out} exceeds arena max_rows={self.max_rows}"
            )

        tile_batch = max(1, min(self.max_batch, self.max_rows // max(1, h_out)))
        out_o = torch.empty(
            (batch, h_out, head_dim), dtype=cp_attn_out.dtype, device=self.device
        )
        out_lse = (
            torch.empty((batch, h_out), dtype=torch.float32, device=self.device)
            if return_lse
            else None
        )
        total_wire_bytes = 0
        total_bf16_bytes = 0
        for s in range(0, batch, tile_batch):
            e = min(s + tile_batch, batch)
            local_o, local_lse, push_o, push_lse, _ = self._prepare_rank_slices(
                cp_attn_out[s:e],
                cp_attn_lse[s:e],
                reduce_scatter_heads=reduce_scatter_heads,
            )
            tile_res = self._combine_single_tile(
                local_o=local_o,
                local_lse=local_lse,
                push_o=push_o,
                push_lse=push_lse,
                batch=e - s,
                h_out=h_out,
                head_dim=head_dim,
                codec=codec,
                return_lse=return_lse,
                is_lse_base_on_e=is_lse_base_on_e,
                skip_encode_fwht=eff_skip_enc,
                skip_decode_fwht=eff_skip_dec,
            )
            total_wire_bytes += self.last_wire_bytes
            total_bf16_bytes += self.last_bf16_baseline_bytes
            if return_lse:
                assert isinstance(tile_res, tuple) and out_lse is not None
                out_o[s:e].copy_(tile_res[0])
                out_lse[s:e].copy_(tile_res[1])
            else:
                assert isinstance(tile_res, torch.Tensor)
                out_o[s:e].copy_(tile_res)

        self.last_wire_codec_used = codec
        self.last_wire_bytes = total_wire_bytes
        self.last_bf16_baseline_bytes = total_bf16_bytes
        if return_lse:
            assert out_lse is not None
            return out_o, out_lse
        return out_o

    def destroy(self) -> None:
        self._destroyed = True
        self.symm_arena = None
        self.peer_arena = None
        self.handle = None
        self.ctrl_local = None


def build_cp_softmax_reducer(
    device_group: Any = None,
    *,
    cp_size: int = 2,
    num_heads: int = 16,
    head_dim: int = 256,
    max_batch: int = 8192,
    wire_codec: str = "bf16",
    min_compress_bytes: int = DEFAULT_CP_MIN_COMPRESS_BYTES,
    bundle_digest: str = "",
    device: torch.device | str | None = None,
    lib_path: str | Path | None = None,
    vc_id: int = 0,
    skip_fwht: bool = False,
    skip_encode_fwht: bool | None = None,
    skip_decode_fwht: bool | None = None,
) -> MeshIpcCpSoftmaxReducer:
    """Compiler entrypoint constructing a plan-attested ``MeshIpcCpSoftmaxReducer``.

    Mirrors ``sm120_ep_ipc.build_all2all_manager`` with fail-closed validation
    and Entry-B ``CpSoftmaxCompiledPlan`` attestation.
    """
    norm_codec = _validate_cp_reducer_options(
        cp_size=cp_size,
        num_heads=num_heads,
        head_dim=head_dim,
        max_batch=max_batch,
        wire_codec=wire_codec,
        min_compress_bytes=min_compress_bytes,
    )
    plan = build_cp_softmax_compiled_plan(
        cp_size=cp_size,
        num_heads=num_heads,
        head_dim=head_dim,
        max_batch=max_batch,
    )
    return MeshIpcCpSoftmaxReducer(
        device_group=device_group,
        cp_size=cp_size,
        num_heads=num_heads,
        head_dim=head_dim,
        max_batch=max_batch,
        wire_codec=norm_codec,
        min_compress_bytes=min_compress_bytes,
        bundle_digest=bundle_digest,
        device=device,
        lib_path=lib_path,
        compiled_plan=plan,
        vc_id=vc_id,
        skip_fwht=skip_fwht,
        skip_encode_fwht=skip_encode_fwht,
        skip_decode_fwht=skip_decode_fwht,
    )


__all__ = [
    "CP_DEFAULT_PROFILE_ID",
    "CP_DEFAULT_TARGET",
    "DEFAULT_CP_MIN_COMPRESS_BYTES",
    "CpSoftmaxCompiledPlan",
    "CpSoftmaxPlanError",
    "MeshIpcCpSoftmaxReducer",
    "build_cp_softmax_compiled_plan",
    "build_cp_softmax_reducer",
    "build_cp_softmax_tile_descriptors",
    "compute_cp_chunk_partials",
    "cp_attention_reference_and_reduce",
    "hier_softmax_reduce_tree",
    "merge_lifted_softmax_pair",
    "merge_lse_pair",
]
