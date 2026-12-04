# SPDX-License-Identifier: Apache-2.0
"""Hierarchical Context Parallelism (CP > 1 / HIER_SOFTMAX_REDUCE) for SM120.

Implements ``ALG_C1_LIFTED`` (``RED_ONLINE_SOFTMAX_F32``) empty-partition-safe
online-softmax reduction, Entry-B ``CompiledOpPlan`` emission, and CP=2 IPC
reduction over canonical ``abi_schema`` / ``sm120_ep_ipc`` tile primitives.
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

from .abi_schema import (
    SM120_TILE_IDX_CONTIG,
    SM120_TILE_MONOID_C1_ONLINE_SOFTMAX,
    Sm120TileAwaitFoldDesc,
    Sm120TilePublishDesc,
    TileWireCodec,
    pack_sm120_tile_flags,
    resolve_tile_wire_codec,
)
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
_CP_SIM_WAIT_TIMEOUT_S = 5.0
_CP_NUM_SLOTS = 2
_CP_FLAG_BYTES = 256

_CODEC_ENUM_TO_NAME = {
    TileWireCodec.BF16: "bf16",
    TileWireCodec.HAD8: "had_int8",
    TileWireCodec.HAD6_PK: "had_int6_pk",
}
_CP_HADAMARD_WIRE_CODECS = frozenset({"had_int6_pk", "had_int8"})
_CP_SUPPORTED_WIRE_CODECS = frozenset(
    {"bf16", "had_int6_pk", "had_int8", "had_int6_wire_v1", "had_int8_wire_v1"}
)

CpSoftmaxCompiledPlan = CompiledOpPlan


class CpSoftmaxPlanError(NoFeasiblePlanError, ValueError):
    """Fail-closed exception compatible with NoFeasiblePlanError and ValueError."""


def _align_up(value: int, align: int = _ALIGN_BYTES) -> int:
    return 0 if value <= 0 else ((value + align - 1) // align) * align


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CpSoftmaxPlanError(f"{name} must be a positive int, got {value!r}")
    return int(value)


def _resolve_cp_wire_codec(wire_codec: str) -> tuple[str, TileWireCodec]:
    if not isinstance(wire_codec, str) or wire_codec not in _CP_SUPPORTED_WIRE_CODECS:
        raise CpSoftmaxPlanError(
            f"Unsupported wire_codec={wire_codec!r}; expected one of {sorted(_CP_SUPPORTED_WIRE_CODECS)}"
        )
    enum_val = resolve_tile_wire_codec(wire_codec, allow_raw_u8=False, strict=True)
    return _CODEC_ENUM_TO_NAME[enum_val], enum_val


def merge_lifted_softmax_pair(
    m_a: torch.Tensor,
    l_a: torch.Tensor,
    o_a: torch.Tensor,
    m_b: torch.Tensor,
    l_b: torch.Tensor,
    o_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge two online-softmax partials ``(m, l, o)`` safely across empty splits."""
    if m_a.shape != m_b.shape or l_a.shape != l_b.shape or m_a.shape != l_a.shape:
        raise CpSoftmaxPlanError(
            f"Incompatible scalar partial shapes: m=({tuple(m_a.shape)}, {tuple(m_b.shape)}), "
            f"l=({tuple(l_a.shape)}, {tuple(l_b.shape)})"
        )
    if o_a.shape != o_b.shape or o_a.ndim < 1:
        raise CpSoftmaxPlanError(f"o_a and o_b must share shape with ndim >= 1, got {tuple(o_a.shape)} vs {tuple(o_b.shape)}")
    if m_a.shape == o_a.shape[:-1]:
        squeeze = True
        ma, la, mb, lb = (t.unsqueeze(-1).float() for t in (m_a, l_a, m_b, l_b))
    elif m_a.shape == o_a.shape[:-1] + (1,):
        squeeze = False
        ma, la, mb, lb = (t.float() for t in (m_a, l_a, m_b, l_b))
    else:
        raise CpSoftmaxPlanError(f"m/l shape {tuple(m_a.shape)} incompatible with o shape {tuple(o_a.shape)}")

    out_dtype = o_a.dtype
    oa, ob = o_a.float(), o_b.float()
    va = torch.isfinite(la) & (la > 0.0) & torch.isfinite(ma)
    vb = torch.isfinite(lb) & (lb > 0.0) & torch.isfinite(mb)
    neg_inf, zero_s, zero_o = torch.full_like(ma, -math.inf), torch.zeros_like(la), torch.zeros_like(oa)
    ma_s, mb_s = torch.where(va, ma, neg_inf), torch.where(vb, mb, neg_inf)
    la_s, lb_s = torch.where(va, la, zero_s), torch.where(vb, lb, zero_s)
    oa_s, ob_s = torch.where(va, oa, zero_o), torch.where(vb, ob, zero_o)
    m_max = torch.maximum(ma_s, mb_s)
    wa = la_s * torch.where(va, torch.exp(torch.where(va, ma_s - m_max, zero_s)), zero_s)
    wb = lb_s * torch.where(vb, torch.exp(torch.where(vb, mb_s - m_max, zero_s)), zero_s)
    l_out = wa + wb
    o_out = torch.where(l_out > 0.0, (oa_s * wa + ob_s * wb) / l_out.clamp_min(1e-30), zero_o)
    return (m_max.squeeze(-1), l_out.squeeze(-1), o_out.to(out_dtype)) if squeeze else (m_max, l_out, o_out.to(out_dtype))


def hier_softmax_reduce_tree(
    partials: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce ``(m, l, o)`` partials via an empty-partition-safe binary tree."""
    if not partials:
        raise CpSoftmaxPlanError("hier_softmax_reduce_tree requires at least 1 partial tuple")
    out_dtype = partials[0][2].dtype
    ref_shapes = tuple(t.shape for t in partials[0])
    cur: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for idx, item in enumerate(partials):
        if len(item) != 3 or tuple(t.shape for t in item) != ref_shapes:
            raise CpSoftmaxPlanError(f"Partial {idx} invalid or shape mismatch against partial 0")
        cur.append((item[0].float(), item[1].float(), item[2].float()))
    if len(cur) == 1:
        m0, l0, o0 = cur[0]
        m_r, l_r, o_r = merge_lifted_softmax_pair(
            m0, l0, o0, torch.full_like(m0, -math.inf), torch.zeros_like(l0), torch.zeros_like(o0)
        )
        return m_r, l_r, o_r.to(out_dtype)
    while len(cur) > 1:
        cur = [
            merge_lifted_softmax_pair(*cur[i], *cur[i + 1]) if i + 1 < len(cur) else cur[i]
            for i in range(0, len(cur), 2)
        ]
    return cur[0][0], cur[0][1], cur[0][2].to(out_dtype)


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
    """Build and verify an Entry-B ``CompiledOpPlan`` for ``HIER_SOFTMAX_REDUCE``."""
    if isinstance(cp_size, bool) or not isinstance(cp_size, int) or cp_size < 2:
        raise CpSoftmaxPlanError(f"Hierarchical CP softmax requires cp_size > 1, got {cp_size!r}")
    for val, name in ((num_heads, "num_heads"), (head_dim, "head_dim"), (max_batch, "max_batch"), (split_k, "split_k")):
        _validate_positive_int(val, name)
    if not scope_id:
        raise CpSoftmaxPlanError("scope_id must be non-empty")

    num_partials = int(cp_size) * int(split_k)
    m_bytes = int(max_batch) * int(num_heads) * num_partials * 4
    o_bytes = m_bytes * int(head_dim)
    off_l, off_o = _align_up(m_bytes), _align_up(_align_up(m_bytes) + m_bytes)
    slots = tuple(
        WorkspaceSlotSpec(slot_id=i, byte_offset=o, nbytes=nb, align=_ALIGN_BYTES, value_names=(vn,), mem_scope=MemScope.P2P_VISIBLE)
        for i, (vn, o, nb) in enumerate((("m_stage", 0, m_bytes), ("l_stage", off_l, m_bytes), ("o_stage", off_o, o_bytes)))
    )
    workspace_plan = ScopedWorkspacePlan(
        scope_id=scope_id, stream_key=stream_key, capture_safe=True,
        total_bytes=_align_up(off_o + o_bytes), slots=slots,
        escaped_values=("m_local", "l_local", "o_local", "m_out", "l_out", "o_out"),
    )

    bh = max_batch * num_heads
    values = {
        "m_local": IRValue("m_local", (max_batch, num_heads, split_k), MG_DTYPE_F32, bh * split_k * 4, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
        "l_local": IRValue("l_local", (max_batch, num_heads, split_k), MG_DTYPE_F32, bh * split_k * 4, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
        "o_local": IRValue("o_local", (max_batch, num_heads, split_k, head_dim), MG_DTYPE_F32, bh * split_k * head_dim * 4, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
        "m_stage": IRValue("m_stage", (max_batch, num_heads, num_partials), MG_DTYPE_F32, m_bytes, buf_kind=MG_BUF_TRANSIENT, domain=DataDomain.WIRE_COMM, mem_scope=MemScope.P2P_VISIBLE),
        "l_stage": IRValue("l_stage", (max_batch, num_heads, num_partials), MG_DTYPE_F32, m_bytes, buf_kind=MG_BUF_TRANSIENT, domain=DataDomain.WIRE_COMM, mem_scope=MemScope.P2P_VISIBLE),
        "o_stage": IRValue("o_stage", (max_batch, num_heads, num_partials, head_dim), MG_DTYPE_F32, o_bytes, buf_kind=MG_BUF_TRANSIENT, domain=DataDomain.WIRE_COMM, mem_scope=MemScope.P2P_VISIBLE),
        "m_out": IRValue("m_out", (max_batch, num_heads), MG_DTYPE_F32, bh * 4, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
        "l_out": IRValue("l_out", (max_batch, num_heads), MG_DTYPE_F32, bh * 4, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
        "o_out": IRValue("o_out", (max_batch, num_heads, head_dim), MG_DTYPE_BF16, bh * head_dim * 2, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
    }

    witness = EquivalenceWitness("weak_bisim", "unify_c1_lifted_softmax_tree", achieved_snr_db=60.0, eps_kl=0.0)
    group_name = f"cp_softmax_{cp_size}"
    sync_cert = {
        "uniform_barrier_ok": True, "rank_pairing_ok": True,
        "sync_mode": "device_monotonic_epoch", "retire_verified": True, "comm_group": group_name,
    }
    merge_node = IRNode(
        kind=MG_OP_ATTN_SPLIT_MERGE, mg_dtype=MG_DTYPE_F32,
        inputs=["m_local", "l_local", "o_local"], outputs=["m_out", "l_out", "o_out"],
        u=[max_batch, num_heads, head_dim, cp_size, split_k, ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32, 0],
        effects=EffectSpec(
            reads=("m_local", "l_local", "o_local"), writes=("m_out", "l_out", "o_out"),
            mutates=("m_stage", "l_stage", "o_stage"),
            collective=CollectiveEffect(
                kind="hier_softmax_reduce", alg_class=ALG_C1_LIFTED, red_op=RED_ONLINE_SOFTMAX_F32,
                group_ranks=tuple(range(cp_size)), group_name=group_name, payload_count=3, sync_mode="device_monotonic_epoch",
            ),
        ),
        numerics=NumericsContract.BIT_EXACT,
        attrs={
            "alg_class": ALG_C1_LIFTED, "red_op": RED_ONLINE_SOFTMAX_F32, "collective_kind": "hier_softmax_reduce",
            "cp_size": int(cp_size), "split_k": int(split_k), "empty_partition_safe": True,
            "merge_levels": ("sm_split_k", f"cp_{cp_size}"), "staging_buffers": ("m_stage", "l_stage", "o_stage"),
            "codec_id": "bf16", "exec_codomain": int(ExecCodomain.MPP_F16),
        },
        cert=LoweringCertificate(
            node_idx=0, witnesses=(witness,), uniform_barrier_ok=True,
            p2p_sync_cert=sync_cert, alignment_ok=True, workspace_scope_id=scope_id,
        ),
    )
    return build_compiled_op_plan(
        op_kind="cp_hier_softmax_reduce", target=target,
        contract=WorkloadContract(numerics=NumericsContract.BIT_EXACT, mandatory_features=("cudagraph", "fp32_native")),
        profile_id=profile_id, ir_graph=MeshIRGraph(nodes=[merge_node], values=values),
        workspace_plan=workspace_plan, witnesses=(witness,),
        digest=digest or f"cp{cp_size}_sk{split_k}_h{num_heads}_d{head_dim}_b{max_batch}",
    )


def _expand_gqa_kv(k: torch.Tensor, v: torch.Tensor, num_q_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    n_kv = int(k.shape[-3])
    if n_kv == num_q_heads:
        return k, v
    if num_q_heads % n_kv != 0:
        raise CpSoftmaxPlanError(f"num_q_heads={num_q_heads} must be divisible by num_kv_heads={n_kv}")
    rep = num_q_heads // n_kv
    return k.repeat_interleave(rep, dim=-3), v.repeat_interleave(rep, dim=-3)


def _normalize_mask_chunk(
    mask: torch.Tensor | None, *, batch: int, num_heads: int, s_q: int, s_k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (batch, num_heads, s_q, s_k)
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=device), torch.zeros(shape, dtype=torch.float32, device=device)
    m = mask.to(device=device)
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    elif m.ndim != 4:
        raise CpSoftmaxPlanError(f"causal_mask must have 2, 3, or 4 dims, got {tuple(mask.shape)}")
    m = m.expand(shape)
    if m.dtype == torch.bool:
        return m, torch.where(m, 0.0, -math.inf).to(torch.float32)
    bias = m.float()
    return torch.isfinite(bias) & (bias > -1e30), bias


def compute_cp_chunk_partials(
    q: torch.Tensor,
    k_chunks: Sequence[torch.Tensor],
    v_chunks: Sequence[torch.Tensor],
    causal_masks: Sequence[torch.Tensor | None] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute empty-partition-safe ``(m, l, o)`` partials per CP KV chunk."""
    if q.ndim != 4:
        raise CpSoftmaxPlanError(f"q must be 4D [B, H_q, S_q, D], got {tuple(q.shape)}")
    if not k_chunks or len(k_chunks) != len(v_chunks):
        raise CpSoftmaxPlanError(f"k_chunks ({len(k_chunks)}) and v_chunks ({len(v_chunks)}) must be non-empty and equal length")
    if causal_masks is not None and len(causal_masks) != len(k_chunks):
        raise CpSoftmaxPlanError(f"causal_masks length ({len(causal_masks)}) != k_chunks ({len(k_chunks)})")

    batch, num_heads, s_q, head_dim = (int(d) for d in q.shape)
    scale, q_f = 1.0 / math.sqrt(float(head_dim)), q.float()
    partials: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for idx, (k_c, v_c) in enumerate(zip(k_chunks, v_chunks)):
        if k_c.shape != v_c.shape or k_c.ndim != 4 or int(k_c.shape[0]) != batch or int(k_c.shape[-1]) != head_dim:
            raise CpSoftmaxPlanError(f"Chunk {idx} K/V shape {tuple(k_c.shape)} incompatible with q {tuple(q.shape)}")
        s_k = int(k_c.shape[-2])
        if s_k == 0:
            partials.append((
                torch.full((batch, num_heads, s_q), -math.inf, dtype=torch.float32, device=q.device),
                torch.zeros((batch, num_heads, s_q), dtype=torch.float32, device=q.device),
                torch.zeros((batch, num_heads, s_q, head_dim), dtype=torch.float32, device=q.device),
            ))
            continue
        k_exp, v_exp = _expand_gqa_kv(k_c.float(), v_c.float(), num_heads)
        allowed, bias = _normalize_mask_chunk(
            None if causal_masks is None else causal_masks[idx],
            batch=batch, num_heads=num_heads, s_q=s_q, s_k=s_k, device=q.device,
        )
        scores = torch.where(allowed, torch.matmul(q_f, k_exp.transpose(-2, -1)) * scale + bias, -math.inf)
        m_r = scores.amax(dim=-1)
        has_any = torch.isfinite(m_r)
        exp_s = torch.where(allowed & has_any.unsqueeze(-1), torch.exp(scores - torch.where(has_any, m_r, 0.0).unsqueeze(-1)), 0.0)
        l_r = exp_s.sum(dim=-1)
        has_mass = has_any & (l_r > 0.0)
        o_r = torch.where(has_mass.unsqueeze(-1), torch.matmul(exp_s, v_exp) / l_r.clamp_min(1e-30).unsqueeze(-1), 0.0)
        partials.append((torch.where(has_mass, m_r, -math.inf), torch.where(has_mass, l_r, 0.0), o_r))
    return partials


def cp_attention_reference_and_reduce(
    q: torch.Tensor,
    k_chunks: Sequence[torch.Tensor],
    v_chunks: Sequence[torch.Tensor],
    causal_masks: Sequence[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run partitioned CP attention + ``hier_softmax_reduce_tree`` vs full SDPA."""
    cp_out = hier_softmax_reduce_tree(compute_cp_chunk_partials(q, k_chunks, v_chunks, causal_masks))[2].to(q.dtype)
    batch, num_heads, s_q, _ = (int(d) for d in q.shape)
    non_empty = [i for i, k in enumerate(k_chunks) if int(k.shape[-2]) > 0]
    if not non_empty:
        return cp_out, torch.zeros_like(cp_out)

    k_full, v_full = torch.cat([k_chunks[i] for i in non_empty], dim=-2), torch.cat([v_chunks[i] for i in non_empty], dim=-2)
    if causal_masks is not None:
        norm = [
            _normalize_mask_chunk(causal_masks[i], batch=batch, num_heads=num_heads, s_q=s_q, s_k=int(k_chunks[i].shape[-2]), device=q.device)
            for i in non_empty
        ]
        allowed_full, bias_full = torch.cat([a for a, _ in norm], dim=-1), torch.cat([b for _, b in norm], dim=-1)
        any_valid = allowed_full.any(dim=-1, keepdim=True)
        if all(causal_masks[i] is None or causal_masks[i].dtype == torch.bool for i in non_empty):  # type: ignore[union-attr]
            attn_mask: torch.Tensor | None = allowed_full.clone()
            attn_mask[..., :1] = attn_mask[..., :1] | (~any_valid)
        else:
            attn_mask = bias_full.clone()
            attn_mask[..., :1] = torch.where(any_valid, attn_mask[..., :1], 0.0)
    else:
        any_valid, attn_mask = torch.ones((batch, num_heads, s_q, 1), dtype=torch.bool, device=q.device), None

    ref = F.scaled_dot_product_attention(
        q.float(), k_full.float(), v_full.float(),
        attn_mask=attn_mask, is_causal=False, enable_gqa=(int(k_full.shape[-3]) != num_heads),
    ).to(q.dtype)
    return cp_out, torch.where(any_valid, ref, torch.zeros_like(ref))


def _validate_cp_reducer_options(
    *, cp_size: int, num_heads: int, head_dim: int, max_batch: int, wire_codec: str, min_compress_bytes: int
) -> str:
    if isinstance(cp_size, bool) or int(cp_size) != _CP_IPC_SUPPORTED_SIZE:
        raise CpSoftmaxPlanError(f"MeshIpcCpSoftmaxReducer requires cp_size={_CP_IPC_SUPPORTED_SIZE}, got {cp_size!r}")
    for val, name in ((num_heads, "num_heads"), (head_dim, "head_dim"), (max_batch, "max_batch")):
        _validate_positive_int(val, name)
    norm_codec, _ = _resolve_cp_wire_codec(wire_codec)
    if norm_codec in _CP_HADAMARD_WIRE_CODECS and (int(head_dim) % 64) != 0:
        raise CpSoftmaxPlanError(f"CP softmax {norm_codec} requires head_dim % 64 == 0, got {head_dim}")
    if isinstance(min_compress_bytes, bool) or not isinstance(min_compress_bytes, int) or min_compress_bytes < 0:
        raise CpSoftmaxPlanError(f"min_compress_bytes must be a non-negative int, got {min_compress_bytes!r}")
    return norm_codec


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
) -> tuple[Sm120TilePublishDesc, Sm120TileAwaitFoldDesc]:
    """Build canonical ``(Sm120TilePublishDesc, Sm120TileAwaitFoldDesc)`` via ``abi_schema``."""
    norm_codec, codec_enum = _resolve_cp_wire_codec(wire_codec)
    codec_id, is_had, nz = int(codec_enum), norm_codec in _CP_HADAMARD_WIRE_CODECS, num_rows > 0
    pub = Sm120TilePublishDesc(
        src=ctypes.c_void_p(push_o_ptr if nz else 0), peer_dst=ctypes.c_void_p(peer_o_dst_ptr),
        num_rows=int(num_rows), row_elems=int(head_dim), wire_codec=codec_id, index_mode=SM120_TILE_IDX_CONTIG,
        num_aux=1, vc_id=int(vc_id),
        flags=pack_sm120_tile_flags(skip_fwht=bool(skip_encode_fwht and is_had)),
        dev_seq=ctypes.c_void_p(dev_seq_ptr), peer_flag=ctypes.c_void_p(peer_flag_ptr),
    )
    pub.aux_src[0] = ctypes.c_void_p(push_lse_ptr if nz else 0)
    pub.aux_peer_dst[0] = ctypes.c_void_p(peer_lse_dst_ptr)
    pub.aux_row_bytes[0] = int(num_rows) * 4

    fold = Sm120TileAwaitFoldDesc(
        out=ctypes.c_void_p(out_o_ptr if nz else 0), local_src=ctypes.c_void_p(local_o_ptr if nz else 0),
        peer_src=ctypes.c_void_p(local_o_src_ptr), local_aux=ctypes.c_void_p(local_lse_ptr if nz else 0),
        peer_aux=ctypes.c_void_p(local_lse_src_ptr), out_aux=ctypes.c_void_p(out_lse_ptr),
        num_rows=int(num_rows), row_elems=int(head_dim), wire_codec=codec_id,
        index_mode=SM120_TILE_IDX_CONTIG, monoid_op=SM120_TILE_MONOID_C1_ONLINE_SOFTMAX,
        flags=pack_sm120_tile_flags(
            lse_base_e=bool(is_lse_base_on_e), skip_fwht=bool(skip_decode_fwht and is_had),
            monoid_op=SM120_TILE_MONOID_C1_ONLINE_SOFTMAX,
        ),
        vc_id=int(vc_id), local_flag=ctypes.c_void_p(local_flag_ptr), dev_seq=ctypes.c_void_p(dev_seq_ptr),
    )
    return pub, fold


def merge_lse_pair(
    local_o: torch.Tensor,
    local_lse: torch.Tensor,
    peer_o: torch.Tensor,
    peer_lse: torch.Tensor,
    *,
    is_lse_base_on_e: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Empty-partition-safe FP32 LSE-weighted merge of two CP=2 rank partials."""
    if local_o.shape != peer_o.shape or local_lse.shape != peer_lse.shape or local_lse.shape != local_o.shape[:-1]:
        raise CpSoftmaxPlanError(
            f"Incompatible CP partial shapes: o=({tuple(local_o.shape)}, {tuple(peer_o.shape)}), "
            f"lse=({tuple(local_lse.shape)}, {tuple(peer_lse.shape)})"
        )
    out_dtype = local_o.dtype
    raw_a, raw_b = local_lse.float(), peer_lse.float()
    va, vb = torch.isfinite(raw_a), torch.isfinite(raw_b)
    both, only_a, only_b = va & vb, va & (~vb), (~va) & vb
    ln2 = math.log(2.0)
    la, lb = (raw_a, raw_b) if is_lse_base_on_e else (raw_a * ln2, raw_b * ln2)
    z = torch.zeros_like(la)
    la_s, lb_s = torch.where(both, la, z), torch.where(both, lb, z)
    m_max = torch.maximum(la_s, lb_s)
    wa_b, wb_b = torch.exp(la_s - m_max), torch.exp(lb_s - m_max)
    denom = wa_b + wb_b
    inv_d = torch.where(denom > 0.0, 1.0 / denom.clamp_min(1e-30), z)
    lse_e = m_max + torch.log(denom.clamp_min(1e-30))
    lse_both = lse_e if is_lse_base_on_e else lse_e / ln2
    wa_n = torch.where(both, wa_b * inv_d, torch.where(only_a, 1.0, 0.0))
    wb_n = torch.where(both, wb_b * inv_d, torch.where(only_b, 1.0, 0.0))
    merged_lse = torch.where(both, lse_both, torch.where(only_a, raw_a, torch.where(only_b, raw_b, -math.inf)))
    oa = torch.where(va.unsqueeze(-1), local_o.float(), 0.0)
    ob = torch.where(vb.unsqueeze(-1), peer_o.float(), 0.0)
    return (wa_n.unsqueeze(-1) * oa + wb_n.unsqueeze(-1) * ob).to(out_dtype), merged_lse


@dataclass(frozen=True)
class _CpArenaLayout:
    slot_stride_bytes: int
    o_slot_bytes: int
    lse_slot_offset_in_slot: int
    lse_slot_bytes: int
    flags_offset: int
    total_bytes: int


def _compute_cp_arena_layout(*, max_rows: int, head_dim: int, wire_codec: str) -> _CpArenaLayout:
    from .sm120_ep_ipc import _wire_row_bytes

    o_slot = _align_up(max_rows * max(int(head_dim) * 4, _wire_row_bytes(head_dim, wire_codec)))
    lse_slot = _align_up(max_rows * 4)
    stride = o_slot + lse_slot
    flags_off = _CP_NUM_SLOTS * stride
    return _CpArenaLayout(stride, o_slot, o_slot, lse_slot, flags_off, flags_off + _CP_FLAG_BYTES)


class MeshIpcCpSoftmaxReducer:
    """Zero-sync SM120 CUDA-IPC P2P ``HIER_SOFTMAX_REDUCE`` (CP=2) reducer."""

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
            cp_size=cp_size, num_heads=num_heads, head_dim=head_dim, max_batch=max_batch,
            wire_codec=wire_codec, min_compress_bytes=min_compress_bytes,
        )
        self.cp_size, self.num_heads, self.head_dim = int(cp_size), int(num_heads), int(head_dim)
        self.max_batch = self.tile_batch = int(max_batch)
        self.max_rows = self.max_batch * self.num_heads
        self.wire_codec, self.min_compress_bytes = norm_codec, int(min_compress_bytes)
        self.bundle_digest, self.vc_id = str(bundle_digest), int(vc_id)
        self.skip_encode_fwht = bool(skip_fwht if skip_encode_fwht is None else skip_encode_fwht)
        self.skip_decode_fwht = bool(skip_fwht if skip_decode_fwht is None else skip_decode_fwht)
        self.compiled_plan = compiled_plan or build_cp_softmax_compiled_plan(
            cp_size=self.cp_size, num_heads=self.num_heads, head_dim=self.head_dim, max_batch=self.max_batch
        )
        self._layout = _compute_cp_arena_layout(
            max_rows=self.max_rows, head_dim=self.head_dim, wire_codec=self.wire_codec
        )
        self.total_arena_bytes = self._layout.total_bytes
        self._destroyed = False
        self._slot_parity = 0
        self.last_wire_codec_used, self.last_wire_bytes, self.last_bf16_baseline_bytes = "bf16", 0, 0

        if _cpu_sim_state is not None:
            self._init_cpu_sim(_cpu_sim_state)
            return
        if device_group is None:
            raise CpSoftmaxPlanError("MeshIpcCpSoftmaxReducer requires a valid CUDA device_group")
        self.device_group = device_group
        dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        if dev.type != "cuda":
            raise CpSoftmaxPlanError(f"MeshIpcCpSoftmaxReducer requires a CUDA device, got {dev}")
        self.device, self._backend = dev, "cuda"
        self._init_cuda_backend(lib_path=lib_path)

    def _init_cpu_sim(self, sim: dict[str, Any]) -> None:
        self.device_group, self.rank, self.world_size = None, int(sim["rank"]), _CP_IPC_SUPPORTED_SIZE
        self.peer_rank = 1 - self.rank
        self.device, self._backend, self._lib, self.handle = torch.device("cpu"), "cpu_sim", None, None
        self.symm_arena: torch.Tensor | None = sim["local_arena"]
        self.peer_arena: torch.Tensor | None = sim["peer_arena"]
        self.ctrl_local: torch.Tensor | None = torch.zeros((4,), dtype=torch.uint32, device="cpu")
        self._sim_cond: threading.Condition = sim["cond"]

    def _init_cuda_backend(self, *, lib_path: str | Path | None) -> None:
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        from .sm120_ep_ipc import _enable_p2p_peer, load_sm120_ep_ipc_lib

        self.rank, self.world_size = int(dist.get_rank(self.device_group)), int(dist.get_world_size(self.device_group))
        if self.world_size != _CP_IPC_SUPPORTED_SIZE:
            raise CpSoftmaxPlanError(f"MeshIpcCpSoftmaxReducer requires group world_size=2, got {self.world_size}")
        self.peer_rank = 1 - self.rank
        self._lib = load_sm120_ep_ipc_lib(lib_path)

        local_idx = torch.cuda.current_device() if self.device.index is None else int(self.device.index)
        peer_idx_t = torch.tensor([local_idx], dtype=torch.int32, device=self.device)
        gathered = [torch.empty_like(peer_idx_t) for _ in range(2)]
        dist.all_gather(gathered, peer_idx_t, group=self.device_group)
        _enable_p2p_peer(local_idx, int(gathered[self.peer_rank].item()))

        self.symm_arena = symm_mem.empty((self.total_arena_bytes,), dtype=torch.uint8, device=self.device)
        self.handle = symm_mem.rendezvous(self.symm_arena, self.device_group.group_name)
        self.peer_arena = self.handle.get_buffer(self.peer_rank, self.symm_arena.shape, torch.uint8)
        self.symm_arena[self._layout.flags_offset :].zero_()
        self.ctrl_local = torch.zeros((4,), dtype=torch.uint32, device=self.device)
        self.handle.barrier()

        self._local_base_ptr, self._peer_base_ptr = int(self.symm_arena.data_ptr()), int(self.peer_arena.data_ptr())
        self._local_flag_ptr = self._local_base_ptr + self._layout.flags_offset
        self._peer_flag_ptr = self._peer_base_ptr + self._layout.flags_offset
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
            cp_size=2, num_heads=num_heads, head_dim=head_dim, max_batch=max_batch,
            wire_codec=wire_codec, min_compress_bytes=min_compress_bytes,
        )
        plan = build_cp_softmax_compiled_plan(cp_size=2, num_heads=num_heads, head_dim=head_dim, max_batch=max_batch)
        layout = _compute_cp_arena_layout(max_rows=max_batch * num_heads, head_dim=head_dim, wire_codec=norm_codec)
        arenas = tuple(torch.zeros((layout.total_bytes,), dtype=torch.uint8, device="cpu") for _ in range(2))
        cond = threading.Condition()
        r0, r1 = (
            cls(
                cp_size=2, num_heads=num_heads, head_dim=head_dim, max_batch=max_batch,
                wire_codec=norm_codec, min_compress_bytes=min_compress_bytes, bundle_digest=bundle_digest,
                compiled_plan=plan, vc_id=vc_id, skip_fwht=skip_fwht, skip_encode_fwht=skip_encode_fwht,
                skip_decode_fwht=skip_decode_fwht,
                _cpu_sim_state={"rank": rk, "local_arena": arenas[rk], "peer_arena": arenas[1 - rk], "cond": cond},
            )
            for rk in (0, 1)
        )
        return r0, r1

    def _select_codec(self, num_rows: int, head_dim: int, dtype: torch.dtype) -> str:
        if (
            self.wire_codec in _CP_HADAMARD_WIRE_CODECS and dtype == torch.bfloat16
            and num_rows > 0 and head_dim > 0 and (head_dim % 64) == 0
            and num_rows * head_dim * 2 >= self.min_compress_bytes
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
    ) -> tuple[Sm120TilePublishDesc, Sm120TileAwaitFoldDesc]:
        """Construct canonical ``(Sm120TilePublishDesc, Sm120TileAwaitFoldDesc)``."""
        o_off = (int(slot_parity) & 1) * self._layout.slot_stride_bytes
        lse_off = o_off + self._layout.lse_slot_offset_in_slot
        local_base, peer_base = int(getattr(self, "_local_base_ptr", 0)), int(getattr(self, "_peer_base_ptr", 0))
        return build_cp_softmax_tile_descriptors(
            num_rows=num_rows, head_dim=head_dim, wire_codec=self.wire_codec if codec is None else codec,
            push_o_ptr=push_o_ptr, push_lse_ptr=push_lse_ptr, local_o_ptr=local_o_ptr, local_lse_ptr=local_lse_ptr,
            out_o_ptr=out_o_ptr, out_lse_ptr=out_lse_ptr, peer_o_dst_ptr=peer_base + o_off,
            peer_lse_dst_ptr=peer_base + lse_off, local_o_src_ptr=local_base + o_off, local_lse_src_ptr=local_base + lse_off,
            dev_seq_ptr=int(getattr(self, "_dev_seq_ptr", 0)), peer_flag_ptr=int(getattr(self, "_peer_flag_ptr", 0)),
            local_flag_ptr=int(getattr(self, "_local_flag_ptr", 0)), vc_id=self.vc_id, is_lse_base_on_e=is_lse_base_on_e,
            skip_encode_fwht=self.skip_encode_fwht if skip_encode_fwht is None else bool(skip_encode_fwht),
            skip_decode_fwht=self.skip_decode_fwht if skip_decode_fwht is None else bool(skip_decode_fwht),
        )

    def _sim_barrier_exchange(self) -> None:
        assert self.ctrl_local is not None and self.symm_arena is not None and self.peer_arena is not None
        off = self._layout.flags_offset
        target = int(self.ctrl_local[0].item()) + 1
        peer_flag = self.peer_arena[off : off + 4].view(torch.uint32)
        local_flag = self.symm_arena[off : off + 4].view(torch.uint32)
        with self._sim_cond:
            peer_flag[0] = target
            self._sim_cond.notify_all()
            if not self._sim_cond.wait_for(lambda: int(local_flag[0].item()) >= target, timeout=_CP_SIM_WAIT_TIMEOUT_S):
                raise TimeoutError(f"CP rank {self.rank} timed out waiting on cp_flag={target}")
        self.ctrl_local[0] = target

    def _combine_slice(
        self,
        sub_o: torch.Tensor,
        sub_lse: torch.Tensor,
        *,
        reduce_scatter_heads: bool,
        codec: str,
        return_lse: bool,
        is_lse_base_on_e: bool,
        skip_encode_fwht: bool,
        skip_decode_fwht: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        from .sm120_ep_ipc import (
            _check_cuda_rc,
            _wire_row_bytes,
            decode_combine_fwht64,
            encode_combine_fwht64,
            fwht64_orthonormal,
        )

        batch, num_heads, head_dim = (int(d) for d in sub_o.shape)
        if reduce_scatter_heads:
            h_out = num_heads // self.cp_size
            m0, p0 = self.rank * h_out, self.peer_rank * h_out
            local_o, local_lse = sub_o[:, m0 : m0 + h_out, :].contiguous(), sub_lse[:, m0 : m0 + h_out].float().contiguous()
            push_o, push_lse = sub_o[:, p0 : p0 + h_out, :].contiguous(), sub_lse[:, p0 : p0 + h_out].float().contiguous()
        else:
            h_out = num_heads
            local_o = push_o = sub_o.contiguous()
            local_lse = push_lse = sub_lse.float().contiguous()

        num_rows = batch * h_out
        o_raw = num_rows * head_dim * local_o.element_size()
        is_had = codec in _CP_HADAMARD_WIRE_CODECS
        o_wire = num_rows * _wire_row_bytes(head_dim, codec) if is_had else o_raw
        lse_bytes = num_rows * 4

        cur_parity = self._slot_parity
        self._slot_parity ^= 1
        o_off = cur_parity * self._layout.slot_stride_bytes
        lse_off = o_off + self._layout.lse_slot_offset_in_slot
        self.last_wire_codec_used, self.last_wire_bytes = codec, o_wire + lse_bytes
        self.last_bf16_baseline_bytes = num_rows * head_dim * 2 + lse_bytes

        if self._backend == "cpu_sim":
            assert self.symm_arena is not None and self.peer_arena is not None
            if num_rows > 0 and head_dim > 0:
                if is_had:
                    enc_in = push_o.reshape(num_rows, head_dim)
                    if skip_encode_fwht:
                        enc_in = fwht64_orthonormal(enc_in).to(push_o.dtype)
                    pkt = encode_combine_fwht64(enc_in, codec)
                    self.peer_arena[o_off : o_off + int(pkt.numel())].copy_(pkt)
                else:
                    self.peer_arena[o_off : o_off + o_raw].copy_(push_o.view(torch.uint8).reshape(-1))
                self.peer_arena[lse_off : lse_off + lse_bytes].copy_(push_lse.view(torch.uint8).reshape(-1))
            self._sim_barrier_exchange()
            if num_rows == 0 or head_dim == 0:
                eo = torch.empty((batch, h_out, head_dim), dtype=local_o.dtype, device=self.device)
                el = torch.empty((batch, h_out), dtype=torch.float32, device=self.device)
                return (eo, el) if return_lse else eo
            peer_lse = self.symm_arena[lse_off : lse_off + lse_bytes].view(torch.float32).reshape((batch, h_out))
            if is_had:
                p2d = decode_combine_fwht64(self.symm_arena[o_off : o_off + o_wire], codec, num_rows, head_dim, out_dtype=local_o.dtype)
                if skip_decode_fwht:
                    p2d = fwht64_orthonormal(p2d).to(local_o.dtype)
                peer_o = p2d.reshape((batch, h_out, head_dim))
            else:
                peer_o = self.symm_arena[o_off : o_off + o_raw].view(local_o.dtype).reshape((batch, h_out, head_dim))
            out_o, out_lse = merge_lse_pair(local_o, local_lse, peer_o, peer_lse, is_lse_base_on_e=is_lse_base_on_e)
            return (out_o, out_lse) if return_lse else out_o

        if local_o.dtype != torch.bfloat16:
            raise CpSoftmaxPlanError(f"CUDA MeshIpcCpSoftmaxReducer requires bfloat16 attention output, got {local_o.dtype}")
        assert self._lib is not None
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(self.device).cuda_stream))
        out_o = torch.empty((batch, h_out, head_dim), dtype=torch.bfloat16, device=self.device)
        out_lse = torch.empty((batch, h_out), dtype=torch.float32, device=self.device) if return_lse else None
        nz = num_rows > 0
        pub, fold = self.build_tile_descriptors(
            num_rows=num_rows, head_dim=head_dim, codec=codec, slot_parity=cur_parity,
            push_o_ptr=int(push_o.data_ptr()) if nz else 0, push_lse_ptr=int(push_lse.data_ptr()) if nz else 0,
            local_o_ptr=int(local_o.data_ptr()) if nz else 0, local_lse_ptr=int(local_lse.data_ptr()) if nz else 0,
            out_o_ptr=int(out_o.data_ptr()) if nz else 0, out_lse_ptr=int(out_lse.data_ptr()) if out_lse is not None else 0,
            is_lse_base_on_e=is_lse_base_on_e, skip_encode_fwht=skip_encode_fwht, skip_decode_fwht=skip_decode_fwht,
        )
        _check_cuda_rc(self._lib.sm120_tile_publish(ctypes.byref(pub), stream), f"sm120_tile_publish(cp_softmax,{codec},vc={self.vc_id})")
        _check_cuda_rc(self._lib.sm120_tile_await_fold(ctypes.byref(fold), stream), f"sm120_tile_await_fold(cp_softmax,{codec},vc={self.vc_id})")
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
        """Exchange and merge CP=2 attention outputs ``[B, H, D]`` and LSE ``[B, H]``."""
        if self._destroyed:
            raise RuntimeError("MeshIpcCpSoftmaxReducer has been destroyed")
        eff_enc = self.skip_encode_fwht if skip_encode_fwht is None else bool(skip_encode_fwht)
        eff_dec = self.skip_decode_fwht if skip_decode_fwht is None else bool(skip_decode_fwht)
        if cp_attn_out.ndim != 3 or cp_attn_lse.ndim != 2 or cp_attn_lse.shape != cp_attn_out.shape[:2]:
            raise CpSoftmaxPlanError(
                f"Expected cp_attn_out [B,H,D] and cp_attn_lse [B,H], got {tuple(cp_attn_out.shape)} and {tuple(cp_attn_lse.shape)}"
            )
        if cp_attn_out.device != self.device or cp_attn_lse.device != self.device:
            raise CpSoftmaxPlanError(f"CP softmax tensors must live on {self.device}")

        batch, num_heads, head_dim = (int(d) for d in cp_attn_out.shape)
        if reduce_scatter_heads and (num_heads % self.cp_size) != 0:
            raise CpSoftmaxPlanError(f"reduce_scatter_heads=True requires num_heads ({num_heads}) divisible by cp_size ({self.cp_size})")
        h_out = num_heads // self.cp_size if reduce_scatter_heads else num_heads
        if head_dim > self.head_dim:
            raise CpSoftmaxPlanError(f"CP softmax head_dim {head_dim} exceeds arena head_dim={self.head_dim}")

        num_rows = batch * h_out
        codec = self._select_codec(num_rows, head_dim, cp_attn_out.dtype)
        if batch <= self.max_batch and num_rows <= self.max_rows:
            return self._combine_slice(
                cp_attn_out, cp_attn_lse, reduce_scatter_heads=reduce_scatter_heads, codec=codec,
                return_lse=return_lse, is_lse_base_on_e=is_lse_base_on_e, skip_encode_fwht=eff_enc, skip_decode_fwht=eff_dec,
            )

        if self._backend == "cuda" and torch.cuda.is_current_stream_capturing():
            raise CpSoftmaxPlanError(f"CP softmax batch={batch} exceeds staging tile_batch={self.max_batch} during CUDA graph capture")
        if self._backend == "cuda" and cp_attn_out.dtype != torch.bfloat16:
            raise CpSoftmaxPlanError(f"CUDA MeshIpcCpSoftmaxReducer requires bfloat16 attention output, got {cp_attn_out.dtype}")
        if h_out > self.max_rows:
            raise CpSoftmaxPlanError(f"CP softmax heads_out={h_out} exceeds arena max_rows={self.max_rows}")

        tile_batch = max(1, min(self.max_batch, self.max_rows // max(1, h_out)))
        out_o = torch.empty((batch, h_out, head_dim), dtype=cp_attn_out.dtype, device=self.device)
        out_lse = torch.empty((batch, h_out), dtype=torch.float32, device=self.device) if return_lse else None
        tot_wire = tot_bf16 = 0
        for s in range(0, batch, tile_batch):
            e = min(s + tile_batch, batch)
            res = self._combine_slice(
                cp_attn_out[s:e], cp_attn_lse[s:e], reduce_scatter_heads=reduce_scatter_heads, codec=codec,
                return_lse=return_lse, is_lse_base_on_e=is_lse_base_on_e, skip_encode_fwht=eff_enc, skip_decode_fwht=eff_dec,
            )
            tot_wire += self.last_wire_bytes
            tot_bf16 += self.last_bf16_baseline_bytes
            if return_lse:
                assert isinstance(res, tuple) and out_lse is not None
                out_o[s:e].copy_(res[0])
                out_lse[s:e].copy_(res[1])
            else:
                assert isinstance(res, torch.Tensor)
                out_o[s:e].copy_(res)

        self.last_wire_codec_used, self.last_wire_bytes, self.last_bf16_baseline_bytes = codec, tot_wire, tot_bf16
        if return_lse:
            assert out_lse is not None
            return out_o, out_lse
        return out_o

    def destroy(self) -> None:
        self._destroyed = True
        self.symm_arena = self.peer_arena = self.handle = self.ctrl_local = None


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
    """Compiler entrypoint constructing a plan-attested ``MeshIpcCpSoftmaxReducer``."""
    return MeshIpcCpSoftmaxReducer(
        device_group=device_group, cp_size=cp_size, num_heads=num_heads, head_dim=head_dim,
        max_batch=max_batch, wire_codec=wire_codec, min_compress_bytes=min_compress_bytes,
        bundle_digest=bundle_digest, device=device, lib_path=lib_path, vc_id=vc_id,
        skip_fwht=skip_fwht, skip_encode_fwht=skip_encode_fwht, skip_decode_fwht=skip_decode_fwht,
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
