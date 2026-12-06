# Complete torch.export FX Graph -> Single Pre-Encoded Native Metal Command Buffer Compiler
# Lowering through libmesh-graph.dylib over zero-copy /mesh0 flat-DMA + Steiner multicast + GF(2)^6 had_int8.
# Honors both functional compilation (explicit GraphIR, liveness arena coloring, static crossing plan)
# and access by view (zero-copy MG_BUF_VIEW reshapes, zero-copy torch.frombuffer state views, zero-copy /mesh0 W[]/P[]).
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import ctypes as C
from dataclasses import dataclass, field, replace
import json
import math
import os
import pathlib
from typing import Any, Optional

import torch
import torch.fx as fx
from torch.export.graph_signature import InputKind

from . import graph_solver
from .fx_lower import (
    dtype_itemsize as _dtype_itemsize,
    is_cast_op as _is_cast_op,
    is_gelu_op as _is_gelu_op,
    is_linear_op as _is_linear_op,
    is_op as _is_op,
    is_silu_op as _is_silu_op,
    is_view_op as _is_view_op,
    lift_fx_to_mesh_ir,
    linear_args as _linear_args,
    linear_bias as _linear_bias,
    match_decomposed_softmax as _match_decomposed_softmax,
    node_nbytes as _node_nbytes,
    node_shape_dtype as _node_shape_dtype,
    pack_stream_lut_tile_plan_u6 as _pack_stream_lut_tile_plan_u6,
    resolve_ir_edge_codec as _resolve_ir_edge_codec,
    resolve_node_arch_safe as _resolve_node_arch_safe,
    resolve_rms_norm_weight as _resolve_rms_norm_weight,
    single_user_chain as _single_user_chain,
    target_name as _target_name,
    torch_nbytes as _torch_nbytes,
    torch_to_mg_dtype as _torch_to_mg_dtype_canonical,
    unwrap_cast as _unwrap_cast,
)
from .page_table_solver import (
    RingWeightTransfer,
    UnifiedPageTablePlan,
    solve_unified_page_table,
)
from .cluster_solver import RuntimeCapabilityMatrix
from .codec_registry import STORAGE_CODEC_STRUCTURES
from .hardware_model import (
    ClusterGraph,
    CrossingLinkSummary,
    CrossingSpec,
    DmaDriverCaps,
    HwOperand,
    M5_ULTRA_NODE,
    NodeArch,
    TilePlan,
    derive_gemv_mma_crossover_m,
    extract_link_summary_from_cluster,
    get_node_arch,
    solve_graph_transport_plan,
    solve_tile_plan,
)
from .topology import DirectedLink, TopologyGraph
from .metal_ep_rdma import (
    METAL_EP_BACKEND,
    METAL_EP_TRANSPORT,
    MG_OP_HIER_SOFTMAX_REDUCE,
    MG_WIRE_NVFP4_PK,
    MeshGraphOpStruct,
    MetalEpRdmaError,
    MetalEpRdmaPlanError,
    MetalHierSoftmaxDescriptor,
    MetalRdmaEpLoweringSpec,
    MetalSharedEventEdge,
    build_metal_ep_rdma_compiled_plan,
    emit_metal_ep_rdma_ops,
    emit_metal_hier_softmax_descriptor,
    load_metal_graph_lib,
    verify_metal_bundle_attestation,
)
from .numerics_ir import (
    AS5_HARDWARE_REGISTRIES,
    AS5_M5_ULTRA_REGISTRY,
    AS5BlockSplitPlan,
    DataDomain,
    ExecCodomain,
    HADAMARD_CODECS,
    IRNode,
    IRValue,
    MG_BUF_ARENA,
    MG_BUF_PAGETABLE,
    MG_BUF_STATE,
    MG_BUF_TRANSIENT,
    MG_BUF_VIEW,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_DTYPE_F16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_DTYPE_U32,
    build_node_kernel_specs,
    MG_EW_ADD,
    MG_EW_ADD_SCALE,
    MG_EW_COPY,
    MG_EW_GELU,
    MG_EW_MUL,
    MG_EW_MUL_SLICE,
    MG_EW_RELU,
    MG_EW_RES_SCALE,
    MG_EW_SCALE,
    MG_EW_SILU,
    MG_EW_SOFTCAP,
    MG_EW_TANH,
    MG_EW_SIGMOID,
    MG_EW_SUB,
    MG_EW_ADD_CONST,
    MG_EW_RSUB_CONST,
    MG_OP_ACT_WIRE_CODEC,
    MG_OP_ALLREDUCE,
    MG_OP_ATTN_RES_MIX,
    MG_OP_BLOCK_SPLIT_PACK,
    MG_OP_CONCAT,
    MG_OP_CROSSING_SUM_NORM,
    MG_OP_CROSSING_SUM_SCONV,
    MG_OP_ELEMENTWISE,
    MG_OP_EMBEDDING,
    MG_OP_EP_RDMA_COMBINE,
    MG_OP_EP_RDMA_DISPATCH,
    MG_OP_GATHER_ROWS,
    MG_OP_MARKOV_CHAIN,
    MG_OP_SCONV_COMMIT,
    MG_OP_TRANSPOSE,
    MG_OP_WEIGHT_RING_FETCH,
    MG_OP_RECURRENT_CARRY_STEP,
    MG_OP_LINEAR_DX,
    MG_OP_LINEAR_DW,
    MG_OP_ZERO_F32,
    MG_OP_RMS_NORM_BWD,
    MG_OP_ATTN_RES_MIX_BWD,
    MG_OP_LOOP_GATE_NORM_BWD,
    MG_OP_SCONV_BWD,
    MG_OP_INKLING2_QKVR_PREP_BWD,
    MG_OP_INKLING2_DENSE_ATTN_FWD,
    MG_OP_INKLING2_DENSE_ATTN_BWD_Q,
    MG_OP_INKLING2_DENSE_ATTN_BWD_KV,
    MG_OP_MOE_GROUPED_WCODEC_BWD,
    MG_OP_LM_HEAD_CE_BWD,
    MG_OP_VOCAB_GRAD_TOP1,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_DRAFT_GATHER_GQA_BWD,
    MG_OP_LM_HEAD_TOPK_CE_BWD,
    MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
    MG_OP_OPT_ADAMW,
    MG_OP_INKLING2_SPLIT_ATTN_FWD,
    MG_OP_INKLING2_SPLIT_ATTN_BWD_Q,
    MG_OP_INKLING2_SPLIT_ATTN_BWD_KV,
    MG_OP_VOCAB_BOLTZMANN_SAMPLE,
    MG_OP_LOGITS_STATS_SAMPLE,
    MG_OP_PAGED_TOPP_AGCACHE,
    MG_OP_GRAPH_SINKHORN_COMPARE,
    MG_OP_UNIFORM_PORT_STATS,
    MG_OP_GATE_UP_ACT,
    MG_OP_HEAD_NORM_ROPE,
    MG_OP_INKLING2_QKVR_PREP,
    MG_OP_KV_COMPRESSED_STORE,
    MG_OP_KV_SDPA_DECODE,
    MG_OP_LINEAR,
    MG_OP_LINEAR_PUBLISH,
    MG_OP_LOOP_GATE_NORM,
    MG_OP_MOE_GROUPED_WCODEC,
    MG_OP_MOE_GROUPED_WCODEC_PUBLISH,
    MG_OP_MP_NORM,
    MG_OP_MP_NORM_PAIR_CAT,
    MG_OP_PAGED_MIXED_ATTENTION,
    MG_OP_PLE_GATE,
    MG_OP_RMS_NORM,
    MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
    MG_OP_SCONV_UPDATE,
    MG_OP_SPEC_VERIFY_COMMIT,
    MG_OP_STOCHASTIC_SAMPLE_VERIFY,
    MG_OP_VOCAB_ARGMAX,
    MG_OP_WCODEC_LINEAR,
    MG_OP_WCODEC_LINEAR_PUBLISH,
    MG_OP_WIRE_TO_WCODEC_ACT,
    MG_OP_WRITE_TOK_SLOT,
    MG_WIRE_AUTO,
    MG_WIRE_BF16,
    MG_WIRE_F32,
    MG_WIRE_GATHER,
    MG_WIRE_HAD6_PK,
    MG_WIRE_HAD8,
    MG_WIRE_HAD8_GATHER,
    MeshIRGraph,
    MixedKVPolicy,
    PassAutoBlockSplitLinear,
    PassCancelOrthogonalTransforms,
    PassFuseSoftcapAndActivations,
    PassHoistTransientBuffers,
    PassSelectExecCodomain,
    StorageCodec,
    resolve_exec_codomain,
    run_numerics_ir_pipeline,
)
from .tile_algebra import AS5_METAL4_TILE_ALGEBRA, factorize_matmul_dims

WIRE_MODE_MAP = {
    "bf16": MG_WIRE_BF16,
    "f32": MG_WIRE_F32,
    "gather": MG_WIRE_GATHER,
    "had8": MG_WIRE_HAD8,
    "had8g": MG_WIRE_HAD8_GATHER,
    "had_int8": MG_WIRE_HAD8_GATHER,
    "had_int6_pk": MG_WIRE_HAD6_PK,
    "had6_pk": MG_WIRE_HAD6_PK,
    "nvfp4_wire_v1": MG_WIRE_NVFP4_PK,
    "nvfp4_pk": MG_WIRE_NVFP4_PK,
    "nvfp4": MG_WIRE_NVFP4_PK,
    "auto": MG_WIRE_AUTO,
}


def _resolve_effective_wire_mode(
    raw_wm: int,
    n_elems: int,
    esize: int,
    is_argmax: int = 0,
    *,
    default_wm_str: str = "auto",
    page_bytes: int = 4096,
) -> int:
    """Resolve ``MG_WIRE_AUTO`` (5) or negative sentinels to the concrete wire mode matching ``rdma/mesh-graph.mm``."""
    if is_argmax:
        return MG_WIRE_GATHER
    wm = int(raw_wm)
    if wm < 0:
        wm = int(WIRE_MODE_MAP.get(default_wm_str, MG_WIRE_AUTO))
    if wm == MG_WIRE_AUTO:
        pb = max(1, int(page_bytes))
        wm = (
            MG_WIRE_HAD8_GATHER
            if (int(esize) == 2 and (int(n_elems) % 64) == 0 and int(n_elems) * int(esize) > 2 * pb)
            else MG_WIRE_GATHER
        )
    if wm in (MG_WIRE_HAD8, MG_WIRE_HAD8_GATHER) and (int(esize) != 2 or (int(n_elems) % 64) != 0):
        wm = MG_WIRE_GATHER
    return wm


def _wire_mode_ratio_and_packed(eff_wm: int) -> tuple[float, bool]:
    """Return ``(wire_bytes_per_elem, is_packed_wire)`` for a concrete resolved wire mode."""
    wm = int(eff_wm)
    if wm == MG_WIRE_NVFP4_PK:
        return 0.5625, True
    if wm == MG_WIRE_HAD6_PK:
        return 0.8125, True
    if wm in (MG_WIRE_HAD8, MG_WIRE_HAD8_GATHER):
        return 1.0625, True
    if wm == MG_WIRE_F32:
        return 4.0, False
    return 2.0, False


# ---- Custom PyTorch Ops (exportable via torch.export.export AND executable eagerly in PyTorch!) ----
@torch.library.custom_op("mesh::all_reduce_sum", mutates_args=())
def _mesh_all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@_mesh_all_reduce_sum.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("mesh::rms_norm", mutates_args=())
def _mesh_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


@_mesh_rms_norm.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("mesh::head_norm_rope_kv", mutates_args=("k_cache", "v_cache"))
def _mesh_head_norm_rope_kv(
    qkv: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    pos: torch.Tensor,
    freqs: torch.Tensor,
    h_q: int,
    h_kv: int,
    head_dim: int,
    rope_mode: int,
    rope_base: float,
    max_seq: int,
    window: int,
    eps: float,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_len: int = 1,
) -> torch.Tensor:
    B_tot = qkv.shape[0]
    ql = max(1, int(q_len))
    rm = int(rope_mode) & 0x7F
    no_v_norm = (int(rope_mode) & 0x80) != 0
    p0 = int(pos.item())
    half = head_dim // 2
    if rm == 1:
        inv_f = torch.pow(rope_base, -torch.arange(half, device=qkv.device, dtype=torch.float32) / half)
    else:
        inv_f = 1.0 / freqs.float()

    def apply_rope_pos(t, p_val):
        if rm == 0:
            return t
        theta = float(p_val) * inv_f
        c, s = torch.cos(theta), torch.sin(theta)
        tf = t.float()
        a, b = tf[..., :half], tf[..., half:]
        return torch.cat([a * c - b * s, a * s + b * c], dim=-1).to(t.dtype)

    if h_q > 0:
        q_raw = qkv[:, : h_q * head_dim].reshape(B_tot, h_q, head_dim)
        qf = q_raw.float()
        q_norm = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps)).to(qkv.dtype) * w_q
        if ql == 1:
            q_out = apply_rope_pos(q_norm, p0)
        else:
            q_list = [apply_rope_pos(q_norm[bi : bi + 1], p0 + (bi % ql)) for bi in range(B_tot)]
            q_out = torch.cat(q_list, dim=0)
    else:
        q_out = torch.empty((B_tot, 1, head_dim), dtype=qkv.dtype, device=qkv.device)
    if h_kv > 0:
        k_raw = qkv[:, h_q * head_dim : (h_q + h_kv) * head_dim].reshape(B_tot, h_kv, head_dim)
        v_raw = qkv[:, (h_q + h_kv) * head_dim :].reshape(B_tot, h_kv, head_dim)
        kf = k_raw.float()
        k_norm = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)).to(qkv.dtype) * w_k
        if no_v_norm:
            v_norm = v_raw
        else:
            vf = v_raw.float()
            v_norm = (vf * torch.rsqrt(vf.pow(2).mean(-1, keepdim=True) + eps)).to(qkv.dtype)
        for bi in range(B_tot):
            stream = bi // ql
            p_val = p0 + (bi % ql)
            slot = (p_val % max_seq) if window > 0 else min(p_val, max_seq - 1)
            k_cache[stream, :, slot, :] = apply_rope_pos(k_norm[bi], p_val)
            v_cache[stream, :, slot, :] = v_norm[bi]
    return q_out


@_mesh_head_norm_rope_kv.register_fake
def _(qkv, w_q, w_k, pos, freqs, h_q, h_kv, head_dim, rope_mode, rope_base, max_seq, window, eps, k_cache, v_cache, q_len=1):
    return torch.empty((qkv.shape[0], max(1, int(h_q)), head_dim), dtype=qkv.dtype, device=qkv.device)


@torch.library.custom_op("mesh::kv_sdpa_decode", mutates_args=())
def _mesh_kv_sdpa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos: torch.Tensor,
    h_q: int,
    h_kv: int,
    head_dim: int,
    max_seq: int,
    window: int,
    scale: float,
    q_len: int = 1,
    shared_kv_b0: bool = False,
) -> torch.Tensor:
    B_tot = q.shape[0]
    ql = max(1, int(q_len))
    p0 = int(pos.item())
    outs = []
    for bi in range(B_tot):
        stream = 0 if shared_kv_b0 else (bi // ql)
        q_idx = 0 if shared_kv_b0 else (bi % ql)
        length = p0 + q_idx + 1
        start = max(0, length - window) if window > 0 else 0
        idx = [((t % max_seq) if window > 0 else t) for t in range(start, length)]
        k = k_cache[stream : stream + 1, :, idx, :].float()
        v = v_cache[stream : stream + 1, :, idx, :].float()
        if h_q != h_kv:
            rep = h_q // h_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = torch.einsum("bhd,bhtd->bht", q[bi : bi + 1].float(), k) * scale
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.einsum("bht,bhtd->bhd", probs, v).to(q.dtype))
    return torch.cat(outs, dim=0).reshape(B_tot, h_q * head_dim)


@_mesh_kv_sdpa_decode.register_fake
def _(q, k_cache, v_cache, pos, h_q, h_kv, head_dim, max_seq, window, scale, q_len=1, shared_kv_b0=False):
    return torch.empty((q.shape[0], h_q * head_dim), dtype=q.dtype, device=q.device)


@torch.library.custom_op("mesh::spec_verify_commit", mutates_args=("draft_tok", "pos_buf", "anchor_pos_buf", "stats_buf"))
def _mesh_spec_verify_commit(
    targ_tok: torch.Tensor,
    draft_tok: torch.Tensor,
    targ_xn: torch.Tensor,
    pos_buf: torch.Tensor,
    anchor_pos_buf: torch.Tensor,
    stats_buf: torch.Tensor,
    K: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_acc = 0
    while n_acc < K and int(targ_tok[n_acc].item()) == int(draft_tok[n_acc + 1].item()):
        n_acc += 1
    t_star = int(targ_tok[n_acc].item())
    p0 = int(pos_buf[0].item())
    stats_buf[0, 0] = n_acc
    stats_buf[0, 1] = t_star
    for k in range(K):
        stats_buf[0, 2 + k] = int(draft_tok[k + 1].item())
    anchor_pos_buf[0] = p0 + n_acc
    pos_buf[0] = p0 + n_acc + 1
    draft_tok[0] = t_star
    out_tok = torch.tensor([t_star], dtype=torch.int32, device=targ_tok.device)
    out_hid = targ_xn[n_acc : n_acc + 1].clone()
    return out_tok, out_hid


@_mesh_spec_verify_commit.register_fake
def _(targ_tok, draft_tok, targ_xn, pos_buf, anchor_pos_buf, stats_buf, K):
    return (
        torch.empty((1,), dtype=torch.int32, device=targ_tok.device),
        torch.empty((1, targ_xn.shape[-1]), dtype=targ_xn.dtype, device=targ_xn.device),
    )


@torch.library.custom_op("mesh::write_tok_slot", mutates_args=("dst_buf",))
def _mesh_write_tok_slot(src_tok: torch.Tensor, dst_buf: torch.Tensor, slot_idx: int) -> torch.Tensor:
    dst_buf[slot_idx] = src_tok[0]
    return src_tok.clone()


@_mesh_write_tok_slot.register_fake
def _(src_tok, dst_buf, slot_idx):
    return torch.empty_like(src_tok)


@torch.library.custom_op("mesh::ple_gate", mutates_args=())
def _mesh_ple_gate(x: torch.Tensor, w_gate: torch.Tensor, pli: torch.Tensor, layer_idx: int) -> torch.Tensor:
    g = torch.nn.functional.linear(x, w_gate)
    g = torch.nn.functional.gelu(g.float(), approximate="tanh").to(x.dtype)
    return (g.float() * pli[:, layer_idx, :].float()).to(x.dtype)


@_mesh_ple_gate.register_fake
def _(x, w_gate, pli, layer_idx):
    return torch.empty((x.shape[0], w_gate.shape[0]), dtype=x.dtype, device=x.device)


@torch.library.custom_op("mesh::vocab_argmax", mutates_args=("tok_buf", "pos_buf"))
def _mesh_vocab_argmax(
    logits: torch.Tensor,
    tok_buf: torch.Tensor,
    pos_buf: torch.Tensor,
    vocab_offset: int,
    update_inplace: bool,
) -> torch.Tensor:
    idx = logits.float().argmax(dim=-1).to(torch.int32) + vocab_offset
    if update_inplace:
        tok_buf.copy_(idx)
        pos_buf.add_(1)
    return idx


@_mesh_vocab_argmax.register_fake
def _(logits, tok_buf, pos_buf, vocab_offset, update_inplace):
    return torch.empty((logits.shape[0],), dtype=torch.int32, device=logits.device)


# ---- Numerics & SRAM-Amortized Codec Eager Reference Helpers ----
_FP4_E2M1_LUT_VALS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _fwht_block(x: torch.Tensor, max_block: int = 64) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform (H_B = H_B^T, H_B^2 = I) along last dim."""
    k = x.shape[-1]
    blk = max_block
    while blk > 1 and (k % blk) != 0:
        blk //= 2
    if blk <= 1:
        return x
    y = x.float().reshape(*x.shape[:-1], k // blk, blk)
    h = 1
    while h < blk:
        y = y.reshape(*x.shape[:-1], k // blk, blk // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], k // blk, blk)
        h *= 2
    return (y * (1.0 / math.sqrt(float(blk)))).reshape_as(x)


def _apply_scale_broadcast(w_f: torch.Tensor, w_scale: Optional[torch.Tensor]) -> torch.Tensor:
    if w_scale is None or w_scale.numel() == 0:
        return w_f
    sf = w_scale.float()
    if sf.ndim == 0 or sf.numel() == 1:
        return w_f * sf.reshape(1, 1)
    n_out, k_in = w_f.shape
    if sf.ndim == 1:
        if sf.shape[0] == n_out:
            return w_f * sf.unsqueeze(-1)
        if sf.numel() == n_out * k_in:
            return w_f * sf.reshape(n_out, k_in)
    if sf.shape[0] == n_out:
        g = sf.shape[-1]
        if g == 1:
            return w_f * sf
        if k_in % g == 0:
            return (w_f.reshape(n_out, g, k_in // g) * sf.unsqueeze(-1)).reshape(n_out, k_in)
    return w_f * sf.reshape(n_out, -1)


_MG_RAD_SIGN64_MASK = 0x965A3C69A5C3695A


def _inv_rad_fwht_block(x: torch.Tensor, max_block: int = 64) -> torch.Tensor:
    """Exact inverse of Metal 4 `mg_rad_fwht64_simd(pre_sign=true)`: `diag(s) @ H_64 @ x`."""
    y = _fwht_block(x, max_block=max_block)
    k = x.shape[-1]
    if k >= 64 and (k % 64) == 0 and max_block == 64:
        s = torch.tensor(
            [1.0 if ((_MG_RAD_SIGN64_MASK >> i) & 1) else -1.0 for i in range(64)],
            dtype=torch.float32,
            device=y.device,
        )
        y = (y.float().reshape(*y.shape[:-1], k // 64, 64) * s).reshape_as(y)
    return y


def _unpack_int4_signed(u8: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    flat = u8.reshape(-1)
    lo = (flat & 0x0F).to(torch.int32)
    hi = ((flat >> 4) & 0x0F).to(torch.int32)
    vals = torch.stack((lo, hi), dim=-1).reshape(-1)[: n_out * k_in]
    # Metal 4 wcodec uses offset-binary (nibble - 8) in [-8, 7]
    return (vals - 8).float().reshape(n_out, k_in)


def _unpack_int6_signed(u8: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
    flat = u8.reshape(-1).to(torch.int32)
    n_groups = flat.numel() // 3
    g = flat[: n_groups * 3].reshape(n_groups, 3)
    v0 = g[:, 0] & 0x3F
    v1 = ((g[:, 0] >> 6) & 0x03) | ((g[:, 1] & 0x0F) << 2)
    v2 = ((g[:, 1] >> 4) & 0x0F) | ((g[:, 2] & 0x03) << 4)
    v3 = (g[:, 2] >> 2) & 0x3F
    vals = torch.stack((v0, v1, v2, v3), dim=-1).reshape(-1)[: n_out * k_in]
    # Metal 4 wcodec uses offset-binary (v6 - 31) in [-31, 31]
    return (vals - 31).float().reshape(n_out, k_in)


def _apply_sel2_meta(w_f: torch.Tensor, w_meta: Optional[torch.Tensor]) -> torch.Tensor:
    if w_meta is None or w_meta.numel() == 0:
        return w_f
    n_out, k_in = w_f.shape
    nb = k_in // 64
    if w_meta.dtype == torch.uint8 and w_meta.numel() >= n_out * nb * 6:
        mp = w_meta.reshape(n_out, nb, 6)
        idx0 = mp[..., 0].long().clamp(0, 63)
        idx1 = mp[..., 1].long().clamp(0, 63)
        v0 = mp[..., 2:4].contiguous().view(torch.bfloat16).float().squeeze(-1)
        v1 = mp[..., 4:6].contiguous().view(torch.bfloat16).float().squeeze(-1)
        wb = w_f.reshape(n_out, nb, 64).clone()
        wb.scatter_add_(2, idx0.unsqueeze(-1), v0.unsqueeze(-1))
        wb.scatter_add_(2, idx1.unsqueeze(-1), v1.unsqueeze(-1))
        return wb.reshape(n_out, k_in)
    return w_f


def quantize_nvfp4_2d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] (K % 16 == 0) float/bf16 weight -> (w_data[N, K//2] u8, w_scale[N, K//16] u8 E4M3FN, w_meta[1] f32)."""
    wf = w.detach().float().contiguous()
    n_out, k_in = wf.shape
    assert k_in % 16 == 0, f"NVFP4 requires K % 16 == 0, got {k_in}"
    amax = float(wf.abs().amax().item())
    rsc = max(amax / (6.0 * 448.0), 1e-12)
    blocks = wf.reshape(n_out, k_in // 16, 16)
    sb_amax = blocks.abs().amax(dim=-1)
    sf_f = (sb_amax * (1.0 / 6.0) / rsc).clamp(0.0, 448.0)
    sf_e4m3 = sf_f.to(torch.float8_e4m3fn)
    sf_u8 = sf_e4m3.view(torch.uint8).contiguous()
    sf_val = sf_e4m3.float() * rsc
    inv_q = torch.where(sf_val > 0.0, 1.0 / sf_val, torch.zeros_like(sf_val)).unsqueeze(-1)
    q_in = blocks * inv_q
    av = q_in.abs()
    sign = (q_in < 0).to(torch.uint8) << 3
    mag = (
        (av > 0.25).to(torch.uint8)
        + (av >= 0.75).to(torch.uint8)
        + (av > 1.25).to(torch.uint8)
        + (av >= 1.75).to(torch.uint8)
        + (av > 2.5).to(torch.uint8)
        + (av >= 3.5).to(torch.uint8)
        + (av > 5.0).to(torch.uint8)
    )
    nib = (sign | mag).reshape(n_out, k_in // 2, 2)
    w_data = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    w_meta = torch.tensor([rsc], dtype=torch.float32, device=w.device)
    return w_data, sf_u8, w_meta


def _dequant_wcodec_2d(
    w_payload: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    w_meta: Optional[torch.Tensor],
    codec_id: int,
    n_out: int,
    k_in: int,
    depth_idx: int = 0,
) -> torch.Tensor:
    """Exact eager reference weight dequantizer for all StorageCodec & CodecDescriptor ids -> float32 [n_out, k_in]."""
    from .codec_algebra import CODEC_DESC_MAGIC, CodecDescriptor

    if int(codec_id) & CODEC_DESC_MAGIC:
        from .codec_optimizer import dequant_codec_descriptor

        desc = CodecDescriptor.unpack_u32(int(codec_id))
        ws = w_scale if w_scale is not None else torch.ones((1,), dtype=torch.float16, device=w_payload.device)
        wm = w_meta if w_meta is not None else torch.zeros((64,), dtype=torch.uint8, device=w_payload.device)
        return dequant_codec_descriptor(w_payload, ws, wm, desc, int(n_out), int(k_in))
    codec = StorageCodec(int(codec_id))

    def _inv_fwht(wf: torch.Tensor) -> torch.Tensor:
        d = int(depth_idx) & 63
        if d > 0:
            from .codec_optimizer import fwht64_antithetic_torch
            return fwht64_antithetic_torch(wf, depth_idx=d, inverse=True)
        return _inv_rad_fwht_block(wf)
    if codec == StorageCodec.BF16:
        return _apply_scale_broadcast(w_payload.float().reshape(n_out, k_in), w_scale)

    if codec == StorageCodec.NVFP4:
        lut = torch.tensor(_FP4_E2M1_LUT_VALS, device=w_payload.device, dtype=torch.float32)
        if w_payload.dtype == torch.uint8 and w_payload.numel() * 2 >= n_out * k_in:
            flat = w_payload.reshape(-1)
            lo = lut[(flat & 0x0F).long()]
            hi = lut[((flat >> 4) & 0x0F).long()]
            w_f = torch.stack((lo, hi), dim=-1).reshape(-1)[: n_out * k_in].reshape(n_out, k_in)
        else:
            w_f = w_payload.float().reshape(n_out, k_in)
        if w_scale is not None and w_scale.dtype == torch.uint8:
            sc_f = w_scale.view(torch.float8_e4m3fn).float()
            sc_f = torch.where(torch.isnan(sc_f), torch.zeros_like(sc_f), sc_f)
            w_f = _apply_scale_broadcast(w_f, sc_f)
        else:
            w_f = _apply_scale_broadcast(w_f, w_scale)
        if w_meta is not None and w_meta.numel() >= 2:
            if w_meta.numel() == n_out:
                w_f = w_f * w_meta.float().reshape(n_out, 1)
            else:
                w_f = w_f * (w_meta.float().reshape(-1)[0] / w_meta.float().reshape(-1)[1].clamp_min(1e-12))
        elif w_meta is not None and w_meta.numel() == 1:
            w_f = w_f * w_meta.float().reshape(1, 1)
        return w_f

    if codec == StorageCodec.MXFP8:
        if w_payload.dtype == torch.uint8:
            w_f = w_payload.view(torch.float8_e4m3fn).float().reshape(n_out, k_in)
            w_f = torch.where(torch.isnan(w_f), torch.zeros_like(w_f), w_f)
        else:
            w_f = w_payload.float().reshape(n_out, k_in)
        if w_scale is not None and w_scale.numel() > 0:
            if w_scale.dtype == torch.uint8:
                s_e8m0 = torch.pow(2.0, (w_scale.to(torch.int32) - 127).float())
                return _apply_scale_broadcast(w_f, s_e8m0)
            return _apply_scale_broadcast(w_f, w_scale)
        return w_f

    if codec == StorageCodec.LUT4_16:
        if w_meta is not None and w_meta.numel() >= 16:
            lut = w_meta.float().reshape(-1)[:16]
        else:
            lut = torch.linspace(-1.0, 1.0, 16, device=w_payload.device, dtype=torch.float32)
        if w_payload.dtype == torch.uint8 and w_payload.numel() * 2 >= n_out * k_in:
            flat = w_payload.reshape(-1)
            idx = torch.stack((flat & 0x0F, (flat >> 4) & 0x0F), dim=-1).reshape(-1)[: n_out * k_in].long()
            w_f = lut[idx].reshape(n_out, k_in)
        else:
            w_f = lut[w_payload.long().clamp(0, 15).reshape(n_out, k_in)]
        w_f = _apply_scale_broadcast(w_f, w_scale)
        return _inv_fwht(w_f) if (k_in % 64) == 0 else w_f

    if codec in (
        StorageCodec.HAD_INT4,
        StorageCodec.SEL2_HAD_INT4,
        StorageCodec.TURBOQUANT_4B,
        StorageCodec.INT4_RHT_ZP,
        StorageCodec.BS46,
    ):
        if w_payload.dtype == torch.uint8 and w_payload.numel() * 2 >= n_out * k_in:
            w_f = _unpack_int4_signed(w_payload, n_out, k_in)
        else:
            w_f = w_payload.float().reshape(n_out, k_in)
        w_f = _apply_scale_broadcast(w_f, w_scale)
        if codec == StorageCodec.SEL2_HAD_INT4:
            w_f = _apply_sel2_meta(w_f, w_meta)
        return _inv_fwht(w_f) if codec in HADAMARD_CODECS else w_f

    if codec in (StorageCodec.HAD_INT6, StorageCodec.SEL2_HAD_INT6):
        if w_payload.dtype == torch.uint8 and w_payload.numel() * 4 >= n_out * k_in * 3 and w_payload.numel() < n_out * k_in:
            w_f = _unpack_int6_signed(w_payload, n_out, k_in)
        else:
            w_f = w_payload.float().reshape(n_out, k_in)
        w_f = _apply_scale_broadcast(w_f, w_scale)
        if codec == StorageCodec.SEL2_HAD_INT6:
            w_f = _apply_sel2_meta(w_f, w_meta)
        return _inv_fwht(w_f)

    if codec == StorageCodec.HAD_INT8:
        w_raw = w_payload.view(torch.int8) if w_payload.dtype == torch.uint8 else w_payload
        w_f = _apply_scale_broadcast(w_raw.float().reshape(n_out, k_in), w_scale)
        return _inv_fwht(w_f)

    if codec == StorageCodec.RVQ_27B:
        if w_meta is not None and w_meta.ndim == 3 and w_payload.dtype in (torch.uint8, torch.int32, torch.int64):
            # w_meta: [n_stages, codebook_size, subdim], w_payload: [n_out, n_sub, n_stages]
            idx = w_payload.long()
            acc = torch.zeros((n_out, k_in), device=w_payload.device, dtype=torch.float32)
            for s_i in range(w_meta.shape[0]):
                cb = w_meta[s_i].float()
                acc = acc + cb[idx[..., s_i]].reshape(n_out, k_in)
            return _apply_scale_broadcast(acc, w_scale)
        return _apply_scale_broadcast(w_payload.float().reshape(n_out, k_in), w_scale)

    return _apply_scale_broadcast(w_payload.float().reshape(n_out, k_in), w_scale)


def _apply_softcap(y: torch.Tensor, cap: float) -> torch.Tensor:
    if cap > 0.0:
        return torch.tanh(y / cap) * cap
    return y


def _kv_vec_nbytes(h_kv: int, head_dim: int, codec: StorageCodec) -> int:
    if codec == StorageCodec.BF16:
        return h_kv * head_dim * 2
    if codec in (StorageCodec.HAD_INT8, StorageCodec.MXFP8):
        return h_kv * head_dim + h_kv * 4
    if codec in (StorageCodec.HAD_INT6, StorageCodec.SEL2_HAD_INT6):
        return h_kv * ((head_dim * 3 + 3) // 4) + h_kv * 4
    # 4-bit family (HAD_INT4, SEL2_HAD_INT4, NVFP4, LUT4_16, RVQ_27B, TURBOQUANT_4B, INT4_RHT_ZP, BS46)
    return h_kv * ((head_dim + 1) // 2) + h_kv * 4


def _pack_kv_vec_u8(vec: torch.Tensor, codec: StorageCodec) -> torch.Tensor:
    """Pack [H_kv, head_dim] float/bf16 vector into compact 1D uint8 bytes for kv_pool."""
    h_kv, d = vec.shape
    if codec == StorageCodec.BF16:
        return vec.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(-1)
    xf = _fwht_block(vec.float()) if codec in HADAMARD_CODECS else vec.float()
    if codec in (StorageCodec.HAD_INT8, StorageCodec.MXFP8):
        scales = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        q = torch.round(xf / scales).clamp(-127, 127).to(torch.int8).contiguous().view(torch.uint8).reshape(-1)
        sb = scales.squeeze(-1).to(torch.float32).contiguous().view(torch.uint8).reshape(-1)
        return torch.cat((q, sb), dim=0)
    if codec in (StorageCodec.HAD_INT6, StorageCodec.SEL2_HAD_INT6):
        scales = (xf.abs().amax(dim=-1, keepdim=True) / 31.0).clamp_min(1e-8)
        q = (torch.round(xf / scales).clamp(-32, 31).to(torch.int32) & 0x3F).reshape(h_kv, -1)
        pad = (-q.shape[-1]) % 4
        if pad:
            q = torch.nn.functional.pad(q, (0, pad))
        g = q.reshape(h_kv, -1, 4)
        b0 = (g[..., 0] | ((g[..., 1] & 0x03) << 6)).to(torch.uint8)
        b1 = (((g[..., 1] >> 2) & 0x0F) | ((g[..., 2] & 0x0F) << 4)).to(torch.uint8)
        b2 = (((g[..., 2] >> 4) & 0x03) | (g[..., 3] << 2)).to(torch.uint8)
        pk = torch.stack((b0, b1, b2), dim=-1).reshape(-1)
        sb = scales.squeeze(-1).to(torch.float32).contiguous().view(torch.uint8).reshape(-1)
        return torch.cat((pk, sb), dim=0)
    # 4-bit family
    scales = (xf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8)
    q = (torch.round(xf / scales).clamp(-8, 7).to(torch.int32) & 0x0F).reshape(h_kv, -1)
    if q.shape[-1] % 2:
        q = torch.nn.functional.pad(q, (0, 1))
    pk = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8).reshape(-1)
    sb = scales.squeeze(-1).to(torch.float32).contiguous().view(torch.uint8).reshape(-1)
    return torch.cat((pk, sb), dim=0)


def _unpack_kv_vec_u8(raw: torch.Tensor, codec: StorageCodec, h_kv: int, head_dim: int) -> torch.Tensor:
    """Unpack compact 1D uint8 bytes from kv_pool -> float32 [H_kv, head_dim]."""
    if codec == StorageCodec.BF16:
        return raw[: h_kv * head_dim * 2].contiguous().view(torch.bfloat16).reshape(h_kv, head_dim).float()
    if codec in (StorageCodec.HAD_INT8, StorageCodec.MXFP8):
        q_bytes = h_kv * head_dim
        q = raw[:q_bytes].contiguous().view(torch.int8).reshape(h_kv, head_dim).float()
        scales = raw[q_bytes : q_bytes + h_kv * 4].contiguous().view(torch.float32).reshape(h_kv, 1)
        xf = q * scales
        return _fwht_block(xf) if codec in HADAMARD_CODECS else xf
    if codec in (StorageCodec.HAD_INT6, StorageCodec.SEL2_HAD_INT6):
        q_bytes = h_kv * ((head_dim * 3 + 3) // 4)
        q = _unpack_int6_signed(raw[:q_bytes], h_kv, head_dim)
        scales = raw[q_bytes : q_bytes + h_kv * 4].contiguous().view(torch.float32).reshape(h_kv, 1)
        return _fwht_block(q * scales)
    q_bytes = h_kv * ((head_dim + 1) // 2)
    q = _unpack_int4_signed(raw[:q_bytes], h_kv, head_dim)
    scales = raw[q_bytes : q_bytes + h_kv * 4].contiguous().view(torch.float32).reshape(h_kv, 1)
    xf = q * scales
    return _fwht_block(xf) if codec in HADAMARD_CODECS else xf


def _infer_kv_page_size(page_offsets: torch.Tensor, page_codecs: torch.Tensor, h_kv: int, head_dim: int, k_eq_v: bool) -> int:
    if page_offsets.numel() >= 2:
        delta = int(page_offsets[1].item()) - int(page_offsets[0].item())
        c0 = StorageCodec(int(page_codecs[0].item()))
        slot_b = _kv_vec_nbytes(h_kv, head_dim, c0) * (1 if k_eq_v else 2)
        if delta > 0 and slot_b > 0 and (delta % slot_b) == 0:
            return max(1, delta // slot_b)
    return 16


# ---- 9 Exportable Numerics & Codec Custom PyTorch Ops (Eager + torch.export.export) ----
@torch.library.custom_op("mesh::wcodec_linear", mutates_args=())
def _mesh_wcodec_linear(
    x: torch.Tensor,
    w_payload: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    w_meta: Optional[torch.Tensor],
    codec_id: int,
    exec_codomain: int,
    n_out: int,
    k_in: int,
    accum_buf: Optional[torch.Tensor],
    softcap: float,
    depth_idx: int = 0,
) -> torch.Tensor:
    w_f = _dequant_wcodec_2d(w_payload, w_scale, w_meta, codec_id, n_out, k_in, depth_idx=int(depth_idx))
    y = torch.nn.functional.linear(x.float(), w_f)
    if accum_buf is not None:
        y = y + accum_buf.float()
    y = _apply_softcap(y, float(softcap))
    return y.to(x.dtype)


@_mesh_wcodec_linear.register_fake
def _(x, w_payload, w_scale, w_meta, codec_id, exec_codomain, n_out, k_in, accum_buf, softcap, depth_idx=0):
    return torch.empty((*x.shape[:-1], int(n_out)), dtype=x.dtype, device=x.device)


@torch.library.custom_op("mesh::block_split_linear", mutates_args=())
def _mesh_block_split_linear(
    x: torch.Tensor,
    perm: Optional[torch.Tensor],
    w_bulk: Optional[torch.Tensor],
    s_bulk: Optional[torch.Tensor],
    w_mid: Optional[torch.Tensor],
    s_mid: Optional[torch.Tensor],
    w_hp: Optional[torch.Tensor],
    k_bulk: int,
    k_mid: int,
    k_hp: int,
    bulk_codec: int,
    mid_codec: int,
    softcap: float,
    w_bulk_meta: Optional[torch.Tensor] = None,
    w_mid_meta: Optional[torch.Tensor] = None,
    depth_idx: int = 0,
) -> torch.Tensor:
    x_p = x.index_select(-1, perm.long()) if (perm is not None and perm.numel() > 0) else x
    # Derive N_out from the first non-empty weight tier
    n_out = 0
    for wt in (w_hp, w_mid, w_bulk):
        if wt is not None and wt.numel() > 0:
            n_out = int(wt.shape[0])
            break
    acc = torch.zeros((*x.shape[:-1], n_out), dtype=torch.float32, device=x.device)
    off = 0
    if k_bulk > 0 and w_bulk is not None and w_bulk.numel() > 0:
        eff_meta = w_bulk_meta
        if eff_meta is None and int(bulk_codec) == int(StorageCodec.NVFP4):
            eff_meta = torch.tensor([1.0 / 64.0], dtype=torch.float32, device=x.device)
        wb = _dequant_wcodec_2d(w_bulk, s_bulk, eff_meta, bulk_codec, n_out, k_bulk, depth_idx=int(depth_idx))
        acc = acc + torch.nn.functional.linear(x_p[..., off : off + k_bulk].float(), wb)
        off += k_bulk
    if k_mid > 0 and w_mid is not None and w_mid.numel() > 0:
        wm = _dequant_wcodec_2d(w_mid, s_mid, w_mid_meta, mid_codec, n_out, k_mid, depth_idx=int(depth_idx))
        acc = acc + torch.nn.functional.linear(x_p[..., off : off + k_mid].float(), wm)
        off += k_mid
    if k_hp > 0 and w_hp is not None and w_hp.numel() > 0:
        acc = acc + torch.nn.functional.linear(x_p[..., off : off + k_hp].float(), w_hp.float().reshape(n_out, k_hp))
    return _apply_softcap(acc, float(softcap)).to(x.dtype)


@_mesh_block_split_linear.register_fake
def _(x, perm, w_bulk, s_bulk, w_mid, s_mid, w_hp, k_bulk, k_mid, k_hp, bulk_codec, mid_codec, softcap, w_bulk_meta=None, w_mid_meta=None, depth_idx=0):
    n_out = 0
    for wt in (w_hp, w_mid, w_bulk):
        if wt is not None and wt.ndim >= 1 and wt.shape[0] > 0:
            n_out = int(wt.shape[0])
            break
    return torch.empty((*x.shape[:-1], n_out), dtype=x.dtype, device=x.device)


@torch.library.custom_op("mesh::recurrent_carry_step", mutates_args=())
def _mesh_recurrent_carry_step(
    h_base: torch.Tensor,
    h_carry_q: Optional[torch.Tensor],
    h_carry_scale: Optional[torch.Tensor],
    u_in: torch.Tensor,
    decay: Optional[torch.Tensor] = None,
    one_minus_decay: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uniform decay-aware ΣΔ error-feedback carry step (Theorem 3).

    Computes `s = a * (h_base + h_carry) + u_in`, where `a = 1 - decay` if `one_minus_decay`
    else `decay` (or `1.0` when `decay is None`), quantizes `h_base_out = bf16(s)`,
    and packs the remainder `s - h_base_out` into block-64 signed `int8` carry + `fp16` scale.
    Works identically for ResNets (`decay=None`), minGRU (`decay=z, one_minus_decay=True`), and SSMs.
    """
    orig_shape = h_base.shape
    D = int(orig_shape[-1])
    M = int(h_base.numel() // max(1, D))
    n_blk = (D + 63) // 64
    hb = h_base.reshape(M, D).float()
    u = u_in.reshape(M, D).float()
    if h_carry_q is not None and h_carry_scale is not None:
        sc_exp = h_carry_scale.reshape(M, n_blk).float().repeat_interleave(64, dim=-1)[:, :D]
        hc = h_carry_q.reshape(M, D).float() * sc_exp
    else:
        hc = torch.zeros_like(hb)
    if decay is not None:
        a = (1.0 - decay.reshape(M, D).float()) if one_minus_decay else decay.reshape(M, D).float()
        s = a * (hb + hc) + u
    else:
        s = (hb + hc) + u
    qb = s.to(torch.bfloat16)
    rem = s - qb.float()
    pad = n_blk * 64 - D
    rem_pad = torch.nn.functional.pad(rem, (0, pad)) if pad > 0 else rem
    rem_blk = rem_pad.reshape(M, n_blk, 64)
    sc_out = (rem_blk.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
    q_carry = torch.round(rem_blk / sc_out.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(M, n_blk * 64)[:, :D]
    return (
        qb.reshape(orig_shape).contiguous(),
        q_carry.reshape(orig_shape).contiguous(),
        sc_out.to(torch.float16).reshape(*orig_shape[:-1], n_blk).contiguous(),  # mesh-dtype-allow: BLK64 scale trailer
    )


@_mesh_recurrent_carry_step.register_fake
def _(h_base, h_carry_q, h_carry_scale, u_in, decay=None, one_minus_decay=False):
    D = int(h_base.shape[-1])
    n_blk = (D + 63) // 64
    return (
        torch.empty_like(h_base, dtype=torch.bfloat16),
        torch.empty(h_base.shape, dtype=torch.int8, device=h_base.device),
        torch.empty((*h_base.shape[:-1], n_blk), dtype=torch.float16, device=h_base.device),  # mesh-dtype-allow: BLK64 scale trailer
    )


@torch.library.custom_op("mesh::residual_codec_linear", mutates_args=())
def _mesh_residual_codec_linear(
    x: torch.Tensor,
    w_payload: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    w_meta: Optional[torch.Tensor],
    u_res: torch.Tensor,
    v_res: torch.Tensor,
    codec_id: int,
    n_out: int,
    k_in: int,
    softcap: float = 0.0,
    depth_idx: int = 0,
) -> torch.Tensor:
    """Static multi-stage ResidualCode(Base ⊕ LowRank(r)) linear with MMSE projection gauge."""
    w_base = _dequant_wcodec_2d(w_payload, w_scale, w_meta, int(codec_id), int(n_out), int(k_in), depth_idx=int(depth_idx))
    xf = x.float()
    y = torch.nn.functional.linear(xf, w_base)
    z_r = torch.nn.functional.linear(xf, v_res.float())
    y = y + torch.nn.functional.linear(z_r, u_res.float())
    return _apply_softcap(y, float(softcap)).to(x.dtype)


@_mesh_residual_codec_linear.register_fake
def _(x, w_payload, w_scale, w_meta, u_res, v_res, codec_id, n_out, k_in, softcap=0.0, depth_idx=0):
    return torch.empty((*x.shape[:-1], int(n_out)), dtype=x.dtype, device=x.device)


def _alloc_wcodec_params(
    in_features: int,
    out_features: int,
    codec: StorageCodec | Any,
) -> tuple[torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter]:
    from .codec_algebra import AtomId, CodecDescriptor, LutKind, ScaleFmt

    desc = codec if isinstance(codec, CodecDescriptor) else CodecDescriptor.from_legacy(codec)
    if desc.atom in (AtomId.BF16, AtomId.FP16, AtomId.FP32) and desc.sparse_k == 0 and not desc.is_rotated:
        dt = torch.float32 if desc.atom == AtomId.FP32 else torch.bfloat16
        return (
            torch.nn.Parameter(torch.zeros(out_features, in_features, dtype=dt), requires_grad=False),
            torch.nn.Parameter(torch.ones(1, dtype=torch.float16), requires_grad=False),  # mesh-dtype-allow: dummy scale trailer ABI
            torch.nn.Parameter(torch.zeros(64, dtype=torch.uint8), requires_grad=False),
        )
    if desc.atom == AtomId.FP4_E2M1 and desc.sparse_k == 0 and not desc.is_rotated:
        return (
            torch.nn.Parameter(torch.zeros(out_features, in_features // 2, dtype=torch.uint8), requires_grad=False),
            torch.nn.Parameter(torch.zeros(out_features, in_features // 16, dtype=torch.uint8), requires_grad=False),
            torch.nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False),
        )
    nb = in_features // 64
    b64 = desc.block64_data_bytes()
    wd = torch.nn.Parameter(
        torch.zeros(out_features, in_features, dtype=torch.bfloat16)
        if desc.atom == AtomId.BF16
        else torch.zeros(out_features, nb * b64, dtype=torch.uint8),
        requires_grad=False,
    )
    if desc.scale_fmt == ScaleFmt.BLK16_FP8_E4M3:
        ws = torch.nn.Parameter(torch.zeros(out_features, in_features // 16, dtype=torch.uint8), requires_grad=False)
    elif desc.scale_fmt == ScaleFmt.BLK32_E8M0:
        ws = torch.nn.Parameter(torch.zeros(out_features, in_features // 32, dtype=torch.uint8), requires_grad=False)
    elif desc.scale_fmt == ScaleFmt.BLK64_FP16_ZP:
        ws = torch.nn.Parameter(torch.zeros(out_features, nb, 2, dtype=torch.float16), requires_grad=False)
    elif desc.scale_fmt == ScaleFmt.PER_ROW_FP32:
        ws = torch.nn.Parameter(torch.zeros(out_features, dtype=torch.float32), requires_grad=False)
    else:
        ws = torch.nn.Parameter(torch.zeros(out_features, max(1, nb), dtype=torch.float16), requires_grad=False)  # mesh-dtype-allow: BLK64 scale trailer

    if desc.sparse_k > 0:
        total_m = desc.meta_header_bytes() + out_features * nb * desc.block64_sparse_bytes()
        wm = torch.nn.Parameter(torch.zeros(total_m, dtype=torch.uint8), requires_grad=False)
    elif desc.lut_kind == LutKind.LUT16_F32:
        wm = torch.nn.Parameter(torch.ones(16, dtype=torch.float32), requires_grad=False)
    elif desc.lut_kind == LutKind.NVFP4_GSCALE:
        wm = torch.nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
    else:
        wm = torch.nn.Parameter(torch.ones(16, dtype=torch.float32), requires_grad=False)
    return wd, ws, wm


class WCodecCompiledLinear(torch.nn.Module):
    """Factorized single-term compressed linear accepting any ``CodecDescriptor``, ``CodecExpr``,
    or legacy ``StorageCodec`` (covering ALL ``Atom x ScaleFmt x Basis(walsh) x SparseK`` compositions)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        codec: StorageCodec | Any = None,
        depth_idx: int = 0,
        use_ldlq: bool = True,
        bias: bool = False,
        softcap: float = 0.0,
        exec_codomain: ExecCodomain = ExecCodomain.AUTO,
    ) -> None:
        super().__init__()
        from .codec_algebra import (
            DEFAULT_MINIMAL_WEIGHT_CODEC,
            CodecDescriptor,
            lower_expr_to_descriptor,
        )

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        eff_codec = DEFAULT_MINIMAL_WEIGHT_CODEC if codec is None else codec
        if isinstance(eff_codec, CodecDescriptor):
            desc = eff_codec
        elif hasattr(eff_codec, "label") and not isinstance(eff_codec, (StorageCodec, int)):
            desc = lower_expr_to_descriptor(eff_codec)
            if desc is None:
                raise ValueError(f"WCodecCompiledLinear requires single-term CodecExpr; use CompiledCodecLinear for {eff_codec}")
        else:
            desc = CodecDescriptor.from_legacy(eff_codec, depth_idx=int(depth_idx) & 63)
        self.codec_desc = desc
        legacy_sc = desc.to_legacy_storage_codec()
        self.codec = legacy_sc if legacy_sc is not None else StorageCodec.STREAM_LUT_I8
        # Use packed 32-bit CodecDescriptor whenever composed (e.g. SEL2+LUT4_16, SEL4+*, SEL2+NVFP4)
        # or explicitly passed as CodecDescriptor; keep legacy ID for plain NVFP4/MXFP8/BF16 fast paths.
        from .codec_algebra import AtomId
        self._op_codec_id = (
            int(StorageCodec.BF16)
            if (desc.atom in (AtomId.BF16, AtomId.FP16, AtomId.FP32) and desc.sparse_k == 0 and not desc.is_rotated)
            else (
                int(legacy_sc)
                if (legacy_sc in (StorageCodec.NVFP4, StorageCodec.MXFP8, StorageCodec.BF16) and desc.sparse_k == 0 and not desc.is_rotated)
                else desc.pack_u32()
            )
        )
        self.depth_idx = int(desc.walsh_row) & 63
        self.use_ldlq = bool(use_ldlq)
        self.softcap = float(softcap)
        self.exec_codomain = ExecCodomain(exec_codomain)
        self.w_data, self.w_scale, self.w_meta = _alloc_wcodec_params(self.in_features, self.out_features, self.codec_desc)
        self.bias = (
            torch.nn.Parameter(torch.zeros(self.out_features, dtype=torch.bfloat16), requires_grad=False)
            if bias
            else None
        )

    @torch.no_grad()
    def load_weights(
        self,
        w: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        hessian_64: torch.Tensor | None = None,
    ) -> None:
        from .codec_optimizer import pack_codec_descriptor

        wd, ws, wm = pack_codec_descriptor(
            w,
            self.codec_desc,
            hessian_64=hessian_64,
            use_ldlq=self.use_ldlq,
        )
        self.w_data.data.copy_(wd.reshape_as(self.w_data.data))
        self.w_scale.data.copy_(ws.reshape_as(self.w_scale.data))
        self.w_meta.data.copy_(wm.reshape_as(self.w_meta.data))
        if bias is not None and self.bias is not None:
            self.bias.data.copy_(bias.to(torch.bfloat16))

    @torch.no_grad()
    def load_bf16(self, w: torch.Tensor, *, hessian_64: torch.Tensor | None = None) -> None:
        self.load_weights(w, hessian_64=hessian_64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.ops.mesh.wcodec_linear(
            x,
            self.w_data,
            self.w_scale,
            self.w_meta,
            self._op_codec_id,
            int(self.exec_codomain),
            self.out_features,
            self.in_features,
            None,
            self.softcap,
            self.depth_idx,
        )
        if self.bias is not None:
            y = y + self.bias
        return y


class CompiledCodecLinear(torch.nn.Module):
    """Universal recursive PyTorch linear module for ANY arbitrary composed ``CodecExpr``.

    Lowers losslessly without flat-enum fallback:
      - Any single-term ``(DiagonalGauge? ∘ SparseOutlierSplit(k)? ∘ OrthoWrap(basis)? ∘ CodecAtom)``
        -> single fused ``WCodecCompiledLinear(CodecDescriptor)`` (Metal 4 ``[[function_constant]]`` / SM120 PTX)
      - ``ResidualCode(base, residual, rank_r)`` -> recursive ``CompiledCodecLinear(base) + rank-r or full-rank residual``
      - ``BlockSplitSum(strata)`` -> column permutation + arbitrary S-stratum sum of ``CompiledCodecLinear``
      - ``SubspaceSplitSum(Q_r, complement)`` -> exact low-rank subspace + ``CompiledCodecLinear(complement)``
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        expr: Any = None,
        *,
        use_ldlq: bool = True,
        bias: bool = False,
        softcap: float = 0.0,
        exec_codomain: ExecCodomain = ExecCodomain.AUTO,
    ) -> None:
        super().__init__()
        from .codec_algebra import (
            DEFAULT_MINIMAL_WEIGHT_CODEC,
            BlockSplitSum,
            ResidualCode,
            SubspaceSplitSum,
            lower_expr_to_descriptor,
        )

        if expr is None:
            expr = DEFAULT_MINIMAL_WEIGHT_CODEC
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.expr = expr
        self.use_ldlq = bool(use_ldlq)
        self.softcap = float(softcap)
        self.bias = (
            torch.nn.Parameter(torch.zeros(self.out_features, dtype=torch.bfloat16), requires_grad=False)
            if bias
            else None
        )

        desc = lower_expr_to_descriptor(expr)
        if desc is not None:
            self.kind = "descriptor"
            self.leaf = WCodecCompiledLinear(
                in_features,
                out_features,
                codec=desc,
                use_ldlq=use_ldlq,
                bias=False,
                softcap=softcap,
                exec_codomain=exec_codomain,
            )
            return

        cur = expr.unwrap_transforms().core

        if isinstance(cur, ResidualCode):
            self.kind = "residual_lr" if int(cur.rank_r) > 0 else "residual_full"
            self.mmse_gauge = bool(cur.mmse_gauge)
            self.base_mod = CompiledCodecLinear(in_features, out_features, cur.base, use_ldlq=use_ldlq)
            if int(cur.rank_r) > 0:
                r = max(1, min(int(cur.rank_r), in_features, out_features))
                self.rank_r = r
                self.u_res = torch.nn.Parameter(torch.zeros(out_features, r, dtype=torch.bfloat16), requires_grad=False)
                self.v_res = torch.nn.Parameter(torch.zeros(r, in_features, dtype=torch.bfloat16), requires_grad=False)
            else:
                self.rank_r = 0
                self.res_mod = CompiledCodecLinear(in_features, out_features, cur.residual, use_ldlq=use_ldlq)
            return

        if isinstance(cur, SubspaceSplitSum):
            self.kind = "subspace"
            r = max(1, min(int(cur.rank_r), in_features, out_features))
            self.rank_r = r
            self.base_mod = CompiledCodecLinear(in_features, out_features, cur.complement, use_ldlq=use_ldlq)
            self.u_res = torch.nn.Parameter(torch.zeros(out_features, r, dtype=torch.bfloat16), requires_grad=False)
            self.v_res = torch.nn.Parameter(torch.zeros(r, in_features, dtype=torch.bfloat16), requires_grad=False)
            return

        if isinstance(cur, BlockSplitSum):
            self.kind = "block_split"
            perm_full = (
                torch.tensor(list(cur.perm_indices), dtype=torch.int32)
                if cur.perm_indices and len(cur.perm_indices) == in_features
                else torch.arange(in_features, dtype=torch.int32)
            )
            self.register_buffer("perm", perm_full)
            widths: list[int] = []
            mods: list[torch.nn.Module] = []
            cursor = 0
            for s_idx, st in enumerate(cur.strata):
                if st.width <= 0:
                    continue
                w_i = int(st.width)
                widths.append(w_i)
                self.register_buffer(f"perm_{s_idx}", perm_full[cursor : cursor + w_i].contiguous())
                cursor += w_i
                mods.append(CompiledCodecLinear(w_i, out_features, st.codec, use_ldlq=use_ldlq))
            self.stratum_widths = tuple(widths)
            self.strata_mods = torch.nn.ModuleList(mods)
            return

        raise ValueError(f"CompiledCodecLinear: unsupported CodecExpr {type(expr).__name__}")

    @torch.no_grad()
    def load_weights(
        self,
        w: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        hessian_64: torch.Tensor | None = None,
    ) -> None:
        from .codec_optimizer import dequant_codec_tree, pack_codec_expr, pack_residual_svd_mmse

        w_f = w.detach().to(torch.float32).contiguous()
        if self.kind == "descriptor":
            self.leaf.load_weights(w_f, hessian_64=hessian_64)
        elif self.kind == "residual_lr":
            self.base_mod.load_weights(w_f, hessian_64=hessian_64)
            base_tree = pack_codec_expr(w_f, self.base_mod.expr, hessian_64=hessian_64, use_ldlq=self.use_ldlq)
            w_base = dequant_codec_tree(base_tree)
            res = pack_residual_svd_mmse(w_f, w_base, rank_r=self.rank_r, mmse_gauge=self.mmse_gauge)
            gain = float(res["mmse_gain"])
            u_h = (res["u_int"].float() * res["u_scale"].unsqueeze(0) * gain).to(torch.bfloat16)
            v_h = (res["v_int"].float() * res["v_scale"].unsqueeze(1)).to(torch.bfloat16)
            self.u_res.data.copy_(u_h)
            self.v_res.data.copy_(v_h)
        elif self.kind == "residual_full":
            self.base_mod.load_weights(w_f, hessian_64=hessian_64)
            base_tree = pack_codec_expr(w_f, self.base_mod.expr, hessian_64=hessian_64, use_ldlq=self.use_ldlq)
            w_base = dequant_codec_tree(base_tree)
            self.res_mod.load_weights(w_f - w_base, hessian_64=hessian_64)
        elif self.kind == "subspace":
            u_s, s_s, vh_s = torch.linalg.svd(w_f, full_matrices=False)
            u_r = (u_s[:, : self.rank_r] * s_s[: self.rank_r].unsqueeze(0)).to(torch.bfloat16)
            v_r = vh_s[: self.rank_r, :].to(torch.bfloat16)
            self.u_res.data.copy_(u_r)
            self.v_res.data.copy_(v_r)
            self.base_mod.load_weights(w_f - (u_r.float() @ v_r.float()), hessian_64=hessian_64)
        elif self.kind == "block_split":
            perm_l = self.perm.to(device=w_f.device, dtype=torch.long)
            w_p = w_f[:, perm_l].contiguous()
            h_diag_p: torch.Tensor | None = None
            if hessian_64 is not None and hessian_64.ndim == 3 and (self.in_features % 64) == 0:
                h_d = hessian_64.detach().to(device=w_f.device, dtype=torch.float32).diagonal(dim1=-2, dim2=-1).reshape(-1)
                if h_d.numel() == self.in_features:
                    h_diag_p = h_d[perm_l]
            cursor = 0
            for width, smod in zip(self.stratum_widths, self.strata_mods):
                h_seg = None
                if h_diag_p is not None and (width % 64) == 0:
                    hd_blk = h_diag_p[cursor : cursor + width].reshape(width // 64, 64)
                    h_seg = torch.diag_embed(hd_blk)
                smod.load_weights(w_p[:, cursor : cursor + width].contiguous(), hessian_64=h_seg)
                cursor += width
        if bias is not None and self.bias is not None:
            self.bias.data.copy_(bias.to(torch.bfloat16))

    @torch.no_grad()
    def load_bf16(self, w: torch.Tensor, *, hessian_64: torch.Tensor | None = None) -> None:
        self.load_weights(w, hessian_64=hessian_64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "descriptor":
            y = self.leaf(x)
        elif self.kind in ("residual_lr", "subspace"):
            y = self.base_mod(x) + torch.nn.functional.linear(torch.nn.functional.linear(x, self.v_res), self.u_res)
        elif self.kind == "residual_full":
            y = self.base_mod(x) + self.res_mod(x)
        else:
            y = None
            for s_idx, smod in enumerate(self.strata_mods):
                p_buf = getattr(self, f"perm_{s_idx}")
                seg = torch.index_select(x, -1, p_buf)
                part = smod(seg)
                y = part if y is None else (y + part)
            assert y is not None
        if self.softcap > 0.0 and self.kind != "descriptor":
            y = self.softcap * torch.tanh(y / self.softcap)
        if self.bias is not None:
            y = y + self.bias
        return y


class CompiledResidualLinear(torch.nn.Module):
    """Application-agnostic `ResidualCode(Base ⊕ LowRank(r))` linear module.

    Compresses any `nn.Linear` weight matrix into a low-bit bulk codec (`NVFP4`, `LUT4_16`,
    `HAD_INT4`, `HAD_INT6`) plus a tiny rank-`r` spectral residual `U_r @ V_r^T` of `R = W - Q_base(W)`
    with exact Hilbert-projection MMSE gauge scaling (`<W - W_hat, W_hat> == 0`), killing
    Fisher-aligned outlier bias & Lyapunov shift in ~0.1–0.3 bpe without dense FP32/BF16.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        base_codec: StorageCodec = StorageCodec.NVFP4,
        rank_r: int = 16,
        mmse_gauge: bool = True,
        softcap: float = 0.0,
        depth_idx: int = 0,
        use_ldlq: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.base_codec = StorageCodec(base_codec)
        self.rank_r = int(min(rank_r, in_features, out_features))
        self.mmse_gauge = bool(mmse_gauge)
        self.softcap = float(softcap)
        self.depth_idx = int(depth_idx) & 63
        self.use_ldlq = bool(use_ldlq)
        self.w_data, self.w_scale, self.w_meta = _alloc_wcodec_params(self.in_features, self.out_features, self.base_codec)
        self.u_res = torch.nn.Parameter(torch.zeros(self.out_features, self.rank_r, dtype=torch.bfloat16), requires_grad=False)
        self.v_res = torch.nn.Parameter(torch.zeros(self.rank_r, self.in_features, dtype=torch.bfloat16), requires_grad=False)
        self.bias = (
            torch.nn.Parameter(torch.zeros(self.out_features, dtype=torch.bfloat16), requires_grad=False)
            if bias
            else None
        )

    @torch.no_grad()
    def load_weights(
        self,
        w: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        hessian_64: torch.Tensor | None = None,
    ) -> None:
        from .codec_optimizer import pack_residual_svd_mmse, pack_wcodec_2d

        wf = w.float().contiguous()
        wd, ws, wm = pack_wcodec_2d(
            wf,
            self.base_codec,
            depth_idx=self.depth_idx,
            hessian_64=hessian_64,
            use_ldlq=self.use_ldlq,
        )
        self.w_data.data.copy_(wd)
        self.w_scale.data.copy_(ws)
        self.w_meta.data.copy_(wm)
        w_base = _dequant_wcodec_2d(
            wd, ws, wm, int(self.base_codec), self.out_features, self.in_features, depth_idx=self.depth_idx
        )
        if self.rank_r > 0:
            packed = pack_residual_svd_mmse(wf, w_base, self.rank_r, residual_bits=8, mmse_gauge=False)
            u_f = packed["u_int"].float() * packed["u_scale"].unsqueeze(0)
            v_f = packed["v_int"].float() * packed["v_scale"].unsqueeze(1)
            if self.mmse_gauge:
                rem = wf - w_base
                approx = u_f @ v_f
                denom = float((approx * approx).sum().item())
                if denom > 1e-12:
                    u_f = u_f * (float((rem * approx).sum().item()) / denom)
            self.u_res.data.copy_(u_f.to(torch.bfloat16))
            self.v_res.data.copy_(v_f.to(torch.bfloat16))
        if bias is not None and self.bias is not None:
            self.bias.data.copy_(bias.to(torch.bfloat16))

    @torch.no_grad()
    def load_bf16(self, w: torch.Tensor, *, hessian_64: torch.Tensor | None = None) -> None:
        self.load_weights(w, hessian_64=hessian_64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.ops.mesh.residual_codec_linear(
            x,
            self.w_data,
            self.w_scale,
            self.w_meta,
            self.u_res,
            self.v_res,
            int(self.base_codec),
            self.out_features,
            self.in_features,
            self.softcap,
            self.depth_idx,
        )
        if self.bias is not None:
            y = y + self.bias
        return y


@torch.library.custom_op("mesh::moe_routed_wcodec", mutates_args=())
def _mesh_moe_routed_wcodec(
    x: torch.Tensor,
    router_w: torch.Tensor,
    router_bias: Optional[torch.Tensor],
    w_gate_up: torch.Tensor,
    s_gate_up: Optional[torch.Tensor],
    w_down: torch.Tensor,
    s_down: Optional[torch.Tensor],
    top_k: int,
    route_scale: float,
    codec_id: int,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    orig_shape = x.shape
    d_model = int(orig_shape[-1])
    x2 = x.reshape(-1, d_model)
    m = int(x2.shape[0])
    rb = router_bias.float() if (router_bias is not None and router_bias.numel() > 0) else None
    logits = torch.nn.functional.linear(x2.float(), router_w.float(), rb)
    topk_vals, topk_idx = torch.topk(logits, int(top_k), dim=-1)
    weights = torch.softmax(topk_vals, dim=-1) * float(route_scale)

    n_gu = int(w_gate_up.shape[1])
    inter = n_gu // 2
    out = torch.zeros((m, d_model), dtype=torch.float32, device=x.device)
    for ti in range(m):
        xt = x2[ti : ti + 1].float()
        for ki in range(int(top_k)):
            e = int(topk_idx[ti, ki].item())
            sg = s_gate_up[e] if (s_gate_up is not None and s_gate_up.numel() > 0) else None
            sd_e = s_down[e] if (s_down is not None and s_down.numel() > 0) else None
            wgu_f = _dequant_wcodec_2d(w_gate_up[e], sg, None, codec_id, n_gu, d_model)
            wd_f = _dequant_wcodec_2d(w_down[e], sd_e, None, codec_id, d_model, inter)
            gu = torch.nn.functional.linear(xt, wgu_f)
            gate = _apply_softcap(gu[:, :inter], float(gate_softcap))
            up = _apply_softcap(gu[:, inter:], float(up_softcap))
            act = torch.nn.functional.silu(gate) * up
            y_e = torch.nn.functional.linear(act, wd_f)
            out[ti] += weights[ti, ki] * y_e.squeeze(0)
    return out.reshape(orig_shape).to(x.dtype)


@_mesh_moe_routed_wcodec.register_fake
def _(x, router_w, router_bias, w_gate_up, s_gate_up, w_down, s_down, top_k, route_scale, codec_id, gate_softcap, up_softcap):
    return torch.empty_like(x)


@torch.library.custom_op("mesh::kv_compressed_store", mutates_args=("kv_pool",))
def _mesh_kv_compressed_store(
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pool: torch.Tensor,
    page_codecs: torch.Tensor,
    page_offsets: torch.Tensor,
    slot_mapping: torch.Tensor,
    bos_mask: Optional[torch.Tensor],
    head_dim: int,
    k_eq_v: bool,
) -> None:
    n_tok = int(k.shape[0])
    h_kv = int(k.shape[1])
    page_size = _infer_kv_page_size(page_offsets, page_codecs, h_kv, int(head_dim), bool(k_eq_v))
    pool_u8 = kv_pool.view(torch.uint8).reshape(-1)
    for i in range(n_tok):
        slot = int(slot_mapping[i].item())
        if slot < 0:
            continue
        pid = slot // page_size
        off_in_page = slot % page_size
        is_bos = bool(bos_mask is not None and bos_mask.numel() > i and int(bos_mask[i].item()) != 0)
        codec = StorageCodec.BF16 if is_bos else StorageCodec(int(page_codecs[pid].item()))
        vec_b = _kv_vec_nbytes(h_kv, int(head_dim), codec)
        slot_b = vec_b * (1 if k_eq_v else 2)
        base = int(page_offsets[pid].item()) + off_in_page * slot_b
        k_pk = _pack_kv_vec_u8(k[i], codec)
        pool_u8[base : base + vec_b] = k_pk
        if not k_eq_v:
            v_pk = _pack_kv_vec_u8(v[i], codec)
            pool_u8[base + vec_b : base + 2 * vec_b] = v_pk


@_mesh_kv_compressed_store.register_fake
def _(k, v, kv_pool, page_codecs, page_offsets, slot_mapping, bos_mask, head_dim, k_eq_v):
    return None


@torch.library.custom_op("mesh::paged_mixed_attention", mutates_args=())
def _mesh_paged_mixed_attention(
    q: torch.Tensor,
    rel_q: Optional[torch.Tensor],
    kv_pool: torch.Tensor,
    page_codecs: torch.Tensor,
    page_offsets: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    rel_table: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    gate_attn: Optional[torch.Tensor],
    sparse_idx: Optional[torch.Tensor],
    h_q: int,
    h_kv: int,
    head_dim: int,
    d_rel: int,
    rel_extent: int,
    window: int,
    scale: float,
    q_len: int,
    k_eq_v: bool,
    q_positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    b_tot = int(q.shape[0])
    ql = max(1, int(q_len))
    q_3d = q.reshape(b_tot, int(h_q), int(head_dim)).float()
    page_size = _infer_kv_page_size(page_offsets, page_codecs, int(h_kv), int(head_dim), bool(k_eq_v))
    pool_u8 = kv_pool.view(torch.uint8).reshape(-1)
    rep = max(1, int(h_q) // max(1, int(h_kv)))
    outs: list[torch.Tensor] = []

    for bi in range(b_tot):
        stream = bi // ql
        q_pos_off = bi % ql
        seq_len = int(seq_lens[stream].item())
        eff_len = max(1, min(seq_len, seq_len - (ql - 1 - q_pos_off))) if ql > 1 else max(1, seq_len)
        start_t = max(0, eff_len - int(window)) if int(window) > 0 else 0
        if sparse_idx is not None and sparse_idx.numel() > 0:
            raw_idxs = [int(t.item()) for t in sparse_idx[bi] if 0 <= int(t.item()) < eff_len]
            tok_positions = raw_idxs if raw_idxs else list(range(start_t, eff_len))
        else:
            tok_positions = list(range(start_t, eff_len))

        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        for t in tok_positions:
            log_page = t // page_size
            slot_in_page = t % page_size
            phys_page = int(block_table[stream, log_page].item())
            codec = StorageCodec(int(page_codecs[phys_page].item()))
            vec_b = _kv_vec_nbytes(int(h_kv), int(head_dim), codec)
            slot_b = vec_b * (1 if k_eq_v else 2)
            base = int(page_offsets[phys_page].item()) + slot_in_page * slot_b
            kt = _unpack_kv_vec_u8(pool_u8[base : base + vec_b], codec, int(h_kv), int(head_dim))
            vt = kt if k_eq_v else _unpack_kv_vec_u8(pool_u8[base + vec_b : base + 2 * vec_b], codec, int(h_kv), int(head_dim))
            k_list.append(kt)
            v_list.append(vt)

        k_mat = torch.stack(k_list, dim=1)  # [h_kv, T, head_dim]
        v_mat = torch.stack(v_list, dim=1)
        if rep > 1:
            k_mat = k_mat.repeat_interleave(rep, dim=0)
            v_mat = v_mat.repeat_interleave(rep, dim=0)

        scores = torch.einsum("hd,htd->ht", q_3d[bi], k_mat) * float(scale)
        if (
            int(d_rel) > 0
            and int(rel_extent) > 0
            and rel_q is not None
            and rel_table is not None
            and rel_q.numel() > 0
            and rel_table.numel() > 0
        ):
            rq = rel_q[bi].reshape(int(h_q), int(d_rel)).float()
            dists = torch.tensor(
                [min(int(rel_extent) - 1, max(0, (eff_len - 1) - t)) for t in tok_positions],
                device=q.device,
                dtype=torch.long,
            )
            if rel_table.ndim == 3:
                rb = rel_table[:, dists, :].float()  # [h_q, T, d_rel]
                scores = scores + torch.einsum("hr,htr->ht", rq, rb)
            else:
                rb = rel_table[dists, :].float()  # [T, d_rel]
                scores = scores + torch.einsum("hr,tr->ht", rq, rb)

        if attn_sink is not None and attn_sink.numel() >= int(h_q):
            sink_col = attn_sink.float().reshape(int(h_q), 1)
            probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[:, :-1]
        else:
            probs = torch.softmax(scores, dim=-1)

        out_i = torch.einsum("ht,htd->hd", probs, v_mat).reshape(1, int(h_q) * int(head_dim))
        if gate_attn is not None and gate_attn.numel() > 0:
            g = torch.sigmoid(gate_attn[bi].reshape(1, int(h_q) * int(head_dim)).float())
            out_i = out_i * g
        outs.append(out_i.to(q.dtype))
    return torch.cat(outs, dim=0)


@_mesh_paged_mixed_attention.register_fake
def _(
    q, rel_q, kv_pool, page_codecs, page_offsets, block_table, seq_lens,
    rel_table, attn_sink, gate_attn, sparse_idx,
    h_q, h_kv, head_dim, d_rel, rel_extent, window, scale, q_len, k_eq_v,
    q_positions=None,
):
    return torch.empty((q.shape[0], int(h_q) * int(head_dim)), dtype=q.dtype, device=q.device)


def _apply_half_rotated_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply NeoX / Gemma-4 half-split RoPE to ``x`` of shape ``[H, T, D]``."""
    d_rot = int(cos.shape[-1]) * 2
    x_rot = x[..., :d_rot]
    x_pass = x[..., d_rot:]
    half = d_rot // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    c = cos.unsqueeze(0).to(dtype=x.dtype, device=x.device)
    s = sin.unsqueeze(0).to(dtype=x.dtype, device=x.device)
    out_rot = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    return torch.cat((out_rot, x_pass), dim=-1) if d_rot < x.shape[-1] else out_rot


def paged_mixed_attention_dual_view_ref(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    page_codecs: torch.Tensor,
    page_offsets: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    h_q: int,
    h_kv: int,
    head_dim: int,
    scale: float,
    kv_view_spec: Any = None,
    k_norm_weight: Optional[torch.Tensor] = None,
    rope_cos: Optional[torch.Tensor] = None,
    rope_sin: Optional[torch.Tensor] = None,
    window: int = 0,
    q_len: int = 1,
) -> torch.Tensor:
    """Reference paged attention distinguishing identical K==V from Gemma-4 dual views.

    When ``kv_view_spec.mode == KVViewMode.SHARED_PAYLOAD_DUAL_VIEW``, each page slot
    stores a single pre-RoPE payload ``U = v_norm(K_raw)``: logical ``V = U``, whereas
    logical ``K = RoPE(RMSNorm(U, k_norm_weight))``. When ``KVViewMode.IDENTICAL``
    (or ``kv_view_spec is None``), ``K = V = U``.
    """
    from .codec_registry import KVViewMode, KVViewSpec

    spec = kv_view_spec if isinstance(kv_view_spec, KVViewSpec) else KVViewSpec()
    spec.validate()
    b_tot = int(q.shape[0])
    ql = max(1, int(q_len))
    q_3d = q.reshape(b_tot, int(h_q), int(head_dim)).float()
    page_size = _infer_kv_page_size(page_offsets, page_codecs, int(h_kv), int(head_dim), True)
    pool_u8 = kv_pool.view(torch.uint8).reshape(-1)
    rep = max(1, int(h_q) // max(1, int(h_kv)))
    outs: list[torch.Tensor] = []

    for bi in range(b_tot):
        stream = bi // ql
        q_pos_off = bi % ql
        seq_len = int(seq_lens[stream].item())
        eff_len = max(1, min(seq_len, seq_len - (ql - 1 - q_pos_off))) if ql > 1 else max(1, seq_len)
        start_t = max(0, eff_len - int(window)) if int(window) > 0 else 0
        tok_positions = list(range(start_t, eff_len))

        u_list: list[torch.Tensor] = []
        for t in tok_positions:
            log_page = t // page_size
            slot_in_page = t % page_size
            phys_page = int(block_table[stream, log_page].item())
            codec = StorageCodec(int(page_codecs[phys_page].item()))
            vec_b = _kv_vec_nbytes(int(h_kv), int(head_dim), codec)
            base = int(page_offsets[phys_page].item()) + slot_in_page * vec_b
            ut = _unpack_kv_vec_u8(pool_u8[base : base + vec_b], codec, int(h_kv), int(head_dim))
            u_list.append(ut)

        u_mat = torch.stack(u_list, dim=1)  # [h_kv, T, head_dim]
        v_mat = u_mat
        if spec.mode == KVViewMode.SHARED_PAYLOAD_DUAL_VIEW:
            k_mat = u_mat
            if spec.has_k_norm:
                inv_rms = torch.rsqrt(k_mat.pow(2).mean(dim=-1, keepdim=True) + float(spec.k_norm_eps))
                k_mat = k_mat * inv_rms
                if k_norm_weight is not None:
                    k_mat = k_mat * k_norm_weight.float().to(k_mat.device).view(1, 1, int(head_dim))
            if spec.has_k_rope:
                if rope_cos is None or rope_sin is None:
                    raise ValueError("SHARED_PAYLOAD_DUAL_VIEW with has_k_rope=True requires rope_cos/rope_sin")
                pos_idx = torch.tensor(tok_positions, dtype=torch.long, device=rope_cos.device)
                k_mat = _apply_half_rotated_rope(k_mat, rope_cos[pos_idx].float(), rope_sin[pos_idx].float())
        else:
            k_mat = u_mat

        if rep > 1:
            k_mat = k_mat.repeat_interleave(rep, dim=0)
            v_mat = v_mat.repeat_interleave(rep, dim=0)

        scores = torch.einsum("hd,htd->ht", q_3d[bi], k_mat) * float(scale)
        probs = torch.softmax(scores, dim=-1)
        out_i = torch.einsum("ht,htd->hd", probs, v_mat).reshape(1, int(h_q) * int(head_dim))
        outs.append(out_i.to(q.dtype))
    return torch.cat(outs, dim=0)


@torch.library.custom_op("mesh::sconv_update", mutates_args=("state",))
def _mesh_sconv_update(
    x: torch.Tensor,
    w_conv: torch.Tensor,
    state: torch.Tensor,
    kernel_size: int,
    is_dynamic: bool,
    tree_parent: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ks = max(1, int(kernel_size))
    squeezed = x.ndim == 2
    x3 = x.unsqueeze(1) if squeezed else x  # [B, T, D]
    bsz, t_len, d_dim = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
    hist_len = ks - 1
    if hist_len > 0:
        seq = torch.cat((state.float(), x3.float()), dim=1)  # [B, hist_len + T, D]
    else:
        seq = x3.float()

    ys: list[torch.Tensor] = []
    wf = w_conv.float()
    for t in range(t_len):
        win = seq[:, t : t + ks, :]  # [B, ks, D]
        if is_dynamic:
            wt = wf[:, t, :, :] if wf.ndim == 4 else wf  # [B, D, ks]
            yt = (win.transpose(1, 2) * wt).sum(dim=-1)  # [B, D]
        else:
            wt = wf.reshape(d_dim, ks).transpose(0, 1).unsqueeze(0)  # [1, ks, D]
            yt = (win * wt).sum(dim=1)  # [B, D]
        ys.append(yt)

    if hist_len > 0:
        state.copy_(seq[:, -hist_len:, :].to(state.dtype))
    out = torch.stack(ys, dim=1).to(x.dtype)
    return out.squeeze(1) if squeezed else out


@_mesh_sconv_update.register_fake
def _(x, w_conv, state, kernel_size, is_dynamic, tree_parent=None):
    return torch.empty_like(x)


@torch.library.custom_op("mesh::attn_res_mix", mutates_args=())
def _mesh_attn_res_mix(
    block_stack: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
    norm_w: Optional[torch.Tensor],
    eps: float,
    normalize_values: bool,
) -> torch.Tensor:
    if block_stack.numel() > 0:
        v = torch.cat((block_stack, partial.unsqueeze(0)), dim=0).float()
    else:
        v = partial.unsqueeze(0).float()
    inv = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    k = v * inv
    if norm_w is not None and norm_w.numel() > 0:
        k = k * norm_w.float()
    q_f = query.float()
    while q_f.ndim < k.ndim:
        q_f = q_f.unsqueeze(0)
    scores = (k * q_f).sum(dim=-1, keepdim=True)
    alpha = torch.softmax(scores, dim=0)
    vals = k if normalize_values else v
    return (alpha * vals).sum(dim=0).to(partial.dtype)


@_mesh_attn_res_mix.register_fake
def _(block_stack, partial, query, norm_w, eps, normalize_values):
    return torch.empty_like(partial)


@torch.library.custom_op("mesh::router_subspace_allreduce", mutates_args=())
def _mesh_router_subspace_allreduce(
    x: torch.Tensor,
    q_router: torch.Tensor,
    perp_codec_id: int,
) -> torch.Tensor:
    xf = x.float()
    qf = q_router.float()  # [D, r] orthonormal columns spanning router subspace
    x_par = (xf @ qf) @ qf.transpose(-1, -2)
    x_perp = xf - x_par
    codec = StorageCodec(int(perp_codec_id))
    if codec == StorageCodec.BF16:
        x_perp_hat = x_perp
    else:
        # Simulate orthogonal-complement quantization and re-orthogonalize so router logits have KL = 0!
        rot = _fwht_block(x_perp) if codec in HADAMARD_CODECS else x_perp
        qmax = 127.0 if codec in (StorageCodec.HAD_INT8, StorageCodec.MXFP8) else (
            31.0 if codec in (StorageCodec.HAD_INT6, StorageCodec.SEL2_HAD_INT6, StorageCodec.ROUTER_SUBSPACE_6B) else 7.0
        )
        scale = (rot.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
        q_rot = torch.round(rot / scale).clamp(-qmax, qmax) * scale
        x_perp_hat = _fwht_block(q_rot) if codec in HADAMARD_CODECS else q_rot
        x_perp_hat = x_perp_hat - ((x_perp_hat @ qf) @ qf.transpose(-1, -2))
    return (x_par + x_perp_hat).to(x.dtype)


@_mesh_router_subspace_allreduce.register_fake
def _(x, q_router, perp_codec_id):
    return torch.empty_like(x)


@torch.library.custom_op("mesh::mp_norm", mutates_args=())
def _mesh_mp_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(x.dtype)


@_mesh_mp_norm.register_fake
def _(x, eps):
    return torch.empty_like(x)


@torch.library.custom_op("mesh::inkling2_qkvr_prep", mutates_args=())
def _mesh_inkling2_qkvr_prep(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: Optional[torch.Tensor],
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    tau_n_floor: float = 0.0,
    tau_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t_len = int(q.shape[0])
    tau_eff: Optional[torch.Tensor] = tau
    if tau is not None and tau.numel() > 0 and float(tau_alpha) > 0.0 and float(tau_n_floor) > 0.0:
        ratio = torch.clamp((tau.float() + 1.0) / float(tau_n_floor), min=1.0)
        tau_eff = 1.0 + float(tau_alpha) * torch.log(ratio)
    qf = q.reshape(t_len, int(n_q_heads), int(head_dim)).float() * q_scale.float().unsqueeze(0)
    qn = qf.pow(2).sum(dim=-1, keepdim=True).sqrt()
    qo = qf * torch.clamp(float(qk_clip) / (qn + float(eps)), max=1.0)
    if tau_eff is not None and tau_eff.numel() > 0:
        qo = qo.to(q.dtype).float() * tau_eff.view(t_len, 1, 1).float()
    qo = qo.to(q.dtype)

    kf = k.reshape(t_len, int(n_kv_heads), int(head_dim)).float()
    kn = kf.pow(2).sum(dim=-1, keepdim=True).sqrt()
    ko = (kf * torch.clamp(float(qk_clip) / (kn + float(eps)), max=1.0)).to(k.dtype)

    vf = v.reshape(t_len, int(n_kv_heads), int(head_dim)).float()
    vo = (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(v.dtype)

    rf = r.reshape(t_len, int(n_q_heads), int(d_rel)).float() * r_scale.float().unsqueeze(0)
    rn = rf.pow(2).sum(dim=-1, keepdim=True).sqrt()
    ro = rf * torch.clamp(float(rel_clip) / (rn + float(eps)), max=1.0)
    if tau_eff is not None and tau_eff.numel() > 0:
        ro = ro.to(r.dtype).float() * tau_eff.view(t_len, 1, 1).float()
    ro = ro.to(r.dtype)
    return qo, ko, vo, ro


@_mesh_inkling2_qkvr_prep.register_fake
def _(q, k, v, r, q_scale, r_scale, tau, n_q_heads, n_kv_heads, head_dim, d_rel, qk_clip, rel_clip, eps, tau_n_floor=0.0, tau_alpha=0.0):
    t_len = q.shape[0]
    return (
        torch.empty((t_len, int(n_q_heads), int(head_dim)), dtype=q.dtype, device=q.device),
        torch.empty((t_len, int(n_kv_heads), int(head_dim)), dtype=k.dtype, device=k.device),
        torch.empty((t_len, int(n_kv_heads), int(head_dim)), dtype=v.dtype, device=v.device),
        torch.empty((t_len, int(n_q_heads), int(d_rel)), dtype=r.dtype, device=r.device),
    )


@torch.library.custom_op("mesh::sconv_commit", mutates_args=("state_io", "pre_state"))
def _mesh_sconv_commit(
    pre_state: torch.Tensor,
    x_hist: Optional[torch.Tensor],
    ctrl_buf: Optional[torch.Tensor],
    state_io: torch.Tensor,
    n_visits: int,
    c_dim: int,
    t_len: int,
    mode: int,
    accept_scalar: int = 0,
) -> torch.Tensor:
    if int(mode) == 0:
        pre_state.copy_(state_io)
    elif x_hist is not None:
        acc = int(ctrl_buf.view(-1)[0].item()) if (int(mode) == 1 and ctrl_buf is not None) else int(accept_scalar)
        if acc < int(t_len) - 1:
            x_seq = x_hist.view(int(n_visits), int(t_len), int(c_dim)).transpose(1, 2)
            hist = torch.cat([pre_state, x_seq], dim=2)
            state_io.copy_(hist[:, :, acc + 1 : acc + 4].contiguous())
    return state_io.clone()


@_mesh_sconv_commit.register_fake
def _(pre_state, x_hist, ctrl_buf, state_io, n_visits, c_dim, t_len, mode, accept_scalar=0):
    return torch.empty_like(state_io)


@torch.library.custom_op("mesh::loop_gate_norm", mutates_args=())
def _mesh_loop_gate_norm(
    dest: torch.Tensor,
    msg: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    mixed = (1.0 - torch.tanh(forget.float())) * dest.float() + torch.tanh(gain.float()) * msg.float()
    rstd = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (mixed * rstd * norm_w.float()).to(dest.dtype)


@_mesh_loop_gate_norm.register_fake
def _(dest, msg, gain, forget, norm_w, eps):
    return torch.empty_like(dest)


@torch.library.custom_op("mesh::inkling2_moe_wcodec", mutates_args=())
def _mesh_inkling2_moe_wcodec(
    x: torch.Tensor,
    router_w: torch.Tensor,
    router_bias: Optional[torch.Tensor],
    w_gate_up: torch.Tensor,
    s_gate_up: Optional[torch.Tensor],
    meta_gate_up: Optional[torch.Tensor],
    w_down: torch.Tensor,
    s_down: Optional[torch.Tensor],
    meta_down: Optional[torch.Tensor],
    top_k: int,
    route_scale: float,
    codec_id: int,
    router_mode: int,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    orig_shape = x.shape
    d_model = int(orig_shape[-1])
    x2 = x.reshape(-1, d_model)
    m = int(x2.shape[0])
    logits = torch.nn.functional.linear(x2.float(), router_w.float())
    if int(router_mode) == 1:
        scores = torch.sigmoid(logits)
    else:
        scores = torch.softmax(logits, dim=-1)
    sel = scores + router_bias.float().unsqueeze(0) if (router_bias is not None and router_bias.numel() > 0) else scores
    top_idx = torch.topk(sel, int(top_k), dim=-1).indices
    weights = torch.gather(scores, 1, top_idx)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12) * float(route_scale)

    n_gu = int(w_gate_up.shape[1])
    inter = n_gu // 2
    out = torch.zeros((m, d_model), dtype=torch.float32, device=x.device)
    for ti in range(m):
        xt = x2[ti : ti + 1].float()
        for ki in range(int(top_k)):
            e = int(top_idx[ti, ki].item())
            sg = s_gate_up[e] if (s_gate_up is not None and s_gate_up.numel() > 0) else None
            mg = meta_gate_up[e : e + 1] if (meta_gate_up is not None and meta_gate_up.numel() > 0) else None
            sd_e = s_down[e] if (s_down is not None and s_down.numel() > 0) else None
            md_e = meta_down[e : e + 1] if (meta_down is not None and meta_down.numel() > 0) else None
            wgu_f = _dequant_wcodec_2d(w_gate_up[e], sg, mg, codec_id, n_gu, d_model)
            wd_f = _dequant_wcodec_2d(w_down[e], sd_e, md_e, codec_id, d_model, inter)
            gu = torch.nn.functional.linear(xt, wgu_f)
            g_raw = gu[:, :inter]
            u_raw = gu[:, inter:]
            act = _apply_softcap(g_raw, float(gate_softcap)) * torch.sigmoid(g_raw) * _apply_softcap(u_raw, float(up_softcap))
            y_e = torch.nn.functional.linear(act, wd_f)
            out[ti] += weights[ti, ki] * y_e.squeeze(0)
    return out.reshape(orig_shape).to(x.dtype)


@_mesh_inkling2_moe_wcodec.register_fake
def _(x, router_w, router_bias, w_gate_up, s_gate_up, meta_gate_up, w_down, s_down, meta_down, top_k, route_scale, codec_id, router_mode, gate_softcap, up_softcap):
    return torch.empty_like(x)


# ---- Inkling-2 AOT Metal 4 Backward & Dense-Attention Custom Ops (AOT-only, zero eager PyTorch!) ----
@torch.library.custom_op("mesh::linear_dx", mutates_args=())
def _mesh_linear_dx(dy: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    raise RuntimeError("mesh::linear_dx is AOT-only; lower via compile_fx_to_metal!")


@_mesh_linear_dx.register_fake
def _(dy: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((*dy.shape[:-1], int(weight.shape[1])), dtype=dy.dtype, device=dy.device)


@torch.library.custom_op("mesh::rms_norm_bwd", mutates_args=())
def _mesh_rms_norm_bwd(
    dy: torch.Tensor, x: torch.Tensor, weight: Optional[torch.Tensor], eps: float
) -> torch.Tensor:
    raise RuntimeError("mesh::rms_norm_bwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_rms_norm_bwd.register_fake
def _(dy: torch.Tensor, x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("mesh::attn_res_mix_bwd", mutates_args=())
def _mesh_attn_res_mix_bwd(
    stack_in: Optional[torch.Tensor],
    last_in: torch.Tensor,
    add_in: Optional[torch.Tensor],
    query: torch.Tensor,
    norm_w: Optional[torch.Tensor],
    dy: torch.Tensor,
    eps: float,
    norm_vals: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::attn_res_mix_bwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_attn_res_mix_bwd.register_fake
def _(stack_in, last_in, add_in, query, norm_w, dy, eps, norm_vals):
    d_stk = torch.empty_like(stack_in) if stack_in is not None else torch.empty((1,), dtype=last_in.dtype, device=last_in.device)
    d_lst = torch.empty_like(last_in)
    d_add = torch.empty_like(add_in) if add_in is not None else torch.empty((1,), dtype=last_in.dtype, device=last_in.device)
    return (d_stk, d_lst, d_add)


@torch.library.custom_op("mesh::loop_gate_norm_bwd", mutates_args=())
def _mesh_loop_gate_norm_bwd(
    dy: torch.Tensor,
    dest: torch.Tensor,
    msg: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::loop_gate_norm_bwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_loop_gate_norm_bwd.register_fake
def _(dy, dest, msg, gain, forget, norm_w, eps):
    return (torch.empty_like(dest), torch.empty_like(msg), torch.empty_like(gain), torch.empty_like(forget))


@torch.library.custom_op("mesh::sconv_bwd", mutates_args=())
def _mesh_sconv_bwd(
    dy: torch.Tensor,
    static_w: torch.Tensor,
    dyn_w: Optional[torch.Tensor],
    x: Optional[torch.Tensor],
    h_dyn: int,
    is_dyn: bool,
    k_major: bool,
    no_res: bool,
    inv_norm: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::sconv_bwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_sconv_bwd.register_fake
def _(dy, static_w, dyn_w, x, h_dyn, is_dyn, k_major, no_res, inv_norm):
    d_dyn = torch.empty_like(dyn_w) if dyn_w is not None else torch.empty((1,), dtype=dy.dtype, device=dy.device)
    return (torch.empty_like(dy), d_dyn)


@torch.library.custom_op("mesh::inkling2_qkvr_prep_bwd", mutates_args=())
def _mesh_inkling2_qkvr_prep_bwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    r_in: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: Optional[torch.Tensor],
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    dv_out: torch.Tensor,
    dr_out: torch.Tensor,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    d_rel: int,
    qk_clip_thresh: float,
    rel_clip_thresh: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::inkling2_qkvr_prep_bwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_inkling2_qkvr_prep_bwd.register_fake
def _(q_in, k_in, v_in, r_in, q_scale, r_scale, tau, dq_out, dk_out, dv_out, dr_out, n_q_heads, n_kv_heads, head_dim, d_rel, qk_clip_thresh, rel_clip_thresh, eps):
    return (torch.empty_like(q_in), torch.empty_like(k_in), torch.empty_like(v_in), torch.empty_like(r_in))


@torch.library.custom_op("mesh::inkling2_dense_attn_fwd", mutates_args=())
def _mesh_inkling2_dense_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_table: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    sliding_window: int,
    is_local: bool,
    scale: float,
    write_ag_eff: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::inkling2_dense_attn_fwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_inkling2_dense_attn_fwd.register_fake
def _(q, k, v, rel_table, gate, sinks, sliding_window, is_local, scale, write_ag_eff):
    t_len, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    gated = torch.empty((t_len, h_q, d), dtype=q.dtype, device=q.device)
    lse = torch.empty((t_len, h_q), dtype=torch.float32, device=q.device)
    ag = torch.empty((h_q, t_len, t_len), dtype=q.dtype, device=q.device) if write_ag_eff else torch.empty((1,), dtype=q.dtype, device=q.device)
    return (gated, lse, ag)


@torch.library.custom_op("mesh::inkling2_dense_attn_bwd_q", mutates_args=())
def _mesh_inkling2_dense_attn_bwd_q(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_table: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    lse: torch.Tensor,
    d_gated: torch.Tensor,
    d_ag_eff: Optional[torch.Tensor],
    sliding_window: int,
    is_local: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::inkling2_dense_attn_bwd_q is AOT-only; lower via compile_fx_to_metal!")


@_mesh_inkling2_dense_attn_bwd_q.register_fake
def _(q, k, v, rel_table, gate, sinks, lse, d_gated, d_ag_eff, sliding_window, is_local, scale):
    return (torch.empty_like(q), torch.empty_like(rel_table), torch.empty_like(gate), torch.empty_like(sinks))


@torch.library.custom_op("mesh::inkling2_dense_attn_bwd_kv", mutates_args=())
def _mesh_inkling2_dense_attn_bwd_kv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_table: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    lse: torch.Tensor,
    d_gated: torch.Tensor,
    d_ag_eff: Optional[torch.Tensor],
    gated_fwd: torch.Tensor,
    sliding_window: int,
    is_local: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::inkling2_dense_attn_bwd_kv is AOT-only; lower via compile_fx_to_metal!")


@_mesh_inkling2_dense_attn_bwd_kv.register_fake
def _(q, k, v, rel_table, gate, sinks, lse, d_gated, d_ag_eff, gated_fwd, sliding_window, is_local, scale):
    return (torch.empty_like(k), torch.empty_like(v))


@torch.library.custom_op("mesh::inkling2_moe_wcodec_bwd", mutates_args=())
def _mesh_inkling2_moe_wcodec_bwd(
    x: torch.Tensor,
    dy: torch.Tensor,
    router_w: torch.Tensor,
    router_bias: Optional[torch.Tensor],
    w_gate_up: torch.Tensor,
    s_gate_up: torch.Tensor,
    meta_gate_up: Optional[torch.Tensor],
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    meta_down: Optional[torch.Tensor],
    top_k: int,
    route_scale: float,
    codec_id: int,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    raise RuntimeError("mesh::inkling2_moe_wcodec_bwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_inkling2_moe_wcodec_bwd.register_fake
def _(x, dy, router_w, router_bias, w_gate_up, s_gate_up, meta_gate_up, w_down, s_down, meta_down, top_k, route_scale, codec_id, gate_softcap, up_softcap):
    return torch.empty_like(x)


@torch.library.custom_op("mesh::lm_head_ce_bwd", mutates_args=())
def _mesh_lm_head_ce_bwd(
    final_h: torch.Tensor,
    unembed_w: torch.Tensor,
    target_ids: torch.Tensor,
    ce_weights: torch.Tensor,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::lm_head_ce_bwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_lm_head_ce_bwd.register_fake
def _(final_h, unembed_w, target_ids, ce_weights, softcap):
    t_len = int(final_h.shape[0])
    return (
        torch.empty_like(final_h),
        torch.empty((t_len,), dtype=torch.float32, device=final_h.device),
        torch.empty((t_len,), dtype=torch.float32, device=final_h.device),
    )


@torch.library.custom_op("mesh::vocab_grad_top1", mutates_args=())
def _mesh_vocab_grad_top1(
    grad_e: torch.Tensor,
    embed_w: torch.Tensor,
    cur_ids: torch.Tensor,
    edit_mask: torch.Tensor,
    allowed_vocab: torch.Tensor,
    final_h: Optional[torch.Tensor],
    unembed_w: Optional[torch.Tensor],
    lse_prev: Optional[torch.Tensor],
    use_flu_gate: bool,
    min_lp: float,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::vocab_grad_top1 is AOT-only; lower via compile_fx_to_metal!")


@_mesh_vocab_grad_top1.register_fake
def _(grad_e, embed_w, cur_ids, edit_mask, allowed_vocab, final_h, unembed_w, lse_prev, use_flu_gate, min_lp, softcap):
    t_len = int(grad_e.shape[0])
    return (
        torch.empty((t_len,), dtype=torch.int32, device=grad_e.device),
        torch.empty((t_len,), dtype=torch.float32, device=grad_e.device),
    )


@torch.library.custom_op("mesh::inkling2_split_attn_fwd", mutates_args=())
def _mesh_inkling2_split_attn_fwd(
    q_s: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_s: torch.Tensor,
    v_s: torch.Tensor,
    rel_table: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    sliding_window: int,
    is_local: bool,
    scale: float,
    write_ag_eff: bool,
    write_o_prem: bool,
    c_start: int = 0,
    c_end: int = 0,
    cur_pos: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::inkling2_split_attn_fwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_inkling2_split_attn_fwd.register_fake
def _(q_s, k_p, v_p, k_s, v_s, rel_table, gate, sinks, sliding_window, is_local, scale, write_ag_eff, write_o_prem, c_start=0, c_end=0, cur_pos=None):
    s_len, h_q, d = int(q_s.shape[0]), int(q_s.shape[1]), int(q_s.shape[2])
    p_len = int(k_p.shape[0])
    gated = torch.empty((s_len, h_q, d), dtype=q_s.dtype, device=q_s.device)
    lse = torch.empty((s_len, h_q), dtype=torch.float32, device=q_s.device)
    ag = torch.empty((h_q, s_len, p_len + s_len), dtype=q_s.dtype, device=q_s.device) if write_ag_eff else torch.empty((1,), dtype=q_s.dtype, device=q_s.device)
    op = torch.empty((s_len, h_q, d), dtype=q_s.dtype, device=q_s.device) if write_o_prem else torch.empty((1,), dtype=q_s.dtype, device=q_s.device)
    return (gated, lse, ag, op)


@torch.library.custom_op("mesh::inkling2_split_attn_bwd_q", mutates_args=())
def _mesh_inkling2_split_attn_bwd_q(
    q_s: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_s: torch.Tensor,
    v_s: torch.Tensor,
    rel_table: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    lse: torch.Tensor,
    d_gated: torch.Tensor,
    d_ag_eff: Optional[torch.Tensor],
    d_o_prem: Optional[torch.Tensor],
    sliding_window: int,
    is_local: bool,
    scale: float,
    c_start: int = 0,
    c_end: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::inkling2_split_attn_bwd_q is AOT-only; lower via compile_fx_to_metal!")


@_mesh_inkling2_split_attn_bwd_q.register_fake
def _(q_s, k_p, v_p, k_s, v_s, rel_table, gate, sinks, lse, d_gated, d_ag_eff, d_o_prem, sliding_window, is_local, scale, c_start=0, c_end=0):
    return (torch.empty_like(q_s), torch.empty_like(rel_table), torch.empty_like(gate), torch.empty_like(sinks))


@torch.library.custom_op("mesh::inkling2_split_attn_bwd_kv", mutates_args=("dk_p_buf", "dv_p_buf"))
def _mesh_inkling2_split_attn_bwd_kv(
    q_s: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_s: torch.Tensor,
    v_s: torch.Tensor,
    rel_table: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    lse: torch.Tensor,
    d_gated: torch.Tensor,
    d_ag_eff: Optional[torch.Tensor],
    d_o_prem: Optional[torch.Tensor],
    dk_p_buf: torch.Tensor,
    dv_p_buf: torch.Tensor,
    sliding_window: int,
    is_local: bool,
    scale: float,
    accum_kv_p: bool = True,
    c_start: int = 0,
    c_end: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::inkling2_split_attn_bwd_kv is AOT-only; lower via compile_fx_to_metal!")


@_mesh_inkling2_split_attn_bwd_kv.register_fake
def _(q_s, k_p, v_p, k_s, v_s, rel_table, gate, sinks, lse, d_gated, d_ag_eff, d_o_prem, dk_p_buf, dv_p_buf, sliding_window, is_local, scale, accum_kv_p=True, c_start=0, c_end=0):
    return (torch.empty_like(k_s), torch.empty_like(v_s))


@torch.library.custom_op("mesh::vocab_boltzmann_sample", mutates_args=())
def _mesh_vocab_boltzmann_sample(
    grad_e: Optional[torch.Tensor],
    embed_w: Optional[torch.Tensor],
    cur_ids: torch.Tensor,
    edit_mask: torch.Tensor,
    allowed_vocab: torch.Tensor,
    final_h: torch.Tensor,
    unembed_w: torch.Tensor,
    lse_prev: Optional[torch.Tensor],
    seed_buf: torch.Tensor,
    beta: float,
    inv_temp_prior: float,
    softcap: float,
    grad_clip: float = 12.0,
    prev_h_shift: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::vocab_boltzmann_sample is AOT-only; lower via compile_fx_to_metal!")


@_mesh_vocab_boltzmann_sample.register_fake
def _(grad_e, embed_w, cur_ids, edit_mask, allowed_vocab, final_h, unembed_w, lse_prev, seed_buf, beta, inv_temp_prior, softcap, grad_clip=12.0, prev_h_shift=True):
    t_len = int(final_h.shape[0])
    return (
        torch.empty((t_len,), dtype=torch.int32, device=final_h.device),
        torch.empty((t_len,), dtype=torch.float32, device=final_h.device),
        torch.empty((t_len,), dtype=torch.float32, device=final_h.device),
        torch.empty((t_len,), dtype=torch.float32, device=final_h.device),
    )


@torch.library.custom_op("mesh::logits_stats_sample", mutates_args=())
def _mesh_logits_stats_sample(
    logits: torch.Tensor,
    temps: torch.Tensor,
    target_ids: torch.Tensor,
    seeds: torch.Tensor,
    vocab_size: int,
    top_k: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::logits_stats_sample is AOT-only; lower via compile_fx_to_metal!")


@_mesh_logits_stats_sample.register_fake
def _(logits, temps, target_ids, seeds, vocab_size, top_k=0):
    b_len = int(logits.shape[0])
    k_eff = max(1, int(top_k))
    return (
        torch.empty((b_len,), dtype=torch.int32, device=logits.device),
        torch.empty((b_len, 4), dtype=torch.float32, device=logits.device),
        torch.empty((b_len, k_eff), dtype=torch.int32, device=logits.device),
        torch.empty((b_len, k_eff), dtype=torch.float32, device=logits.device),
    )


@torch.library.custom_op("mesh::paged_topp_agcache_pass1", mutates_args=())
def _mesh_paged_topp_agcache_pass1(
    q_in: torch.Tensor,
    r_in: torch.Tensor,
    s_in: torch.Tensor,
    kv_pool_v: torch.Tensor,
    page_codecs: torch.Tensor,
    page_offsets: torch.Tensor,
    block_table: torch.Tensor,
    rel_proj: torch.Tensor,
    q_positions: torch.Tensor,
    rt_cfg: Optional[torch.Tensor],
    n_kv_heads: int,
    page_size: int,
    k_start: int,
    n_vis: int,
    prefix_len: int,
    sliding_window: int,
    flags: int,
    scale: float,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::paged_topp_agcache_pass1 is AOT-only; lower via compile_fx_to_metal!")


@_mesh_paged_topp_agcache_pass1.register_fake
def _(
    q_in, r_in, s_in, kv_pool_v, page_codecs, page_offsets, block_table, rel_proj, q_positions,
    rt_cfg, n_kv_heads, page_size, k_start, n_vis, prefix_len, sliding_window, flags, scale, top_p,
):
    q_len, h_q = int(q_in.shape[0]), int(q_in.shape[1])
    return (
        torch.empty((q_len, h_q, 4), dtype=torch.float32, device=q_in.device),
        torch.empty((q_len, h_q), dtype=torch.float32, device=q_in.device),
        torch.empty((q_len, h_q), dtype=torch.int32, device=q_in.device),
        torch.empty((q_len, h_q, int(n_vis)), dtype=torch.float32, device=q_in.device),
    )


@torch.library.custom_op("mesh::paged_topp_agcache_pass2", mutates_args=())
def _mesh_paged_topp_agcache_pass2(
    ag_probs: torch.Tensor,
    ag_tau: torch.Tensor,
    ag_row_ptr: torch.Tensor,
    gate_in: torch.Tensor,
    kv_pool_v: torch.Tensor,
    page_codecs: torch.Tensor,
    page_offsets: torch.Tensor,
    block_table: torch.Tensor,
    rt_cfg: Optional[torch.Tensor],
    n_kv_heads: int,
    page_size: int,
    k_start: int,
    prefix_len: int,
    flags: int,
    e_cap: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::paged_topp_agcache_pass2 is AOT-only; lower via compile_fx_to_metal!")


@_mesh_paged_topp_agcache_pass2.register_fake
def _(
    ag_probs, ag_tau, ag_row_ptr, gate_in, kv_pool_v, page_codecs, page_offsets, block_table,
    rt_cfg, n_kv_heads, page_size, k_start, prefix_len, flags, e_cap,
):
    q_len, h_q, d_dim = int(gate_in.shape[0]), int(gate_in.shape[1]), int(gate_in.shape[2])
    ec = max(1, int(e_cap))
    return (
        torch.empty((ec,), dtype=torch.int32, device=gate_in.device),
        torch.empty((ec,), dtype=torch.float32, device=gate_in.device),
        torch.empty((q_len, h_q, 5, d_dim), dtype=torch.float16, device=gate_in.device),
        torch.empty((q_len, h_q, 4), dtype=torch.float32, device=gate_in.device),
    )


@torch.library.custom_op("mesh::graph_sinkhorn_compare", mutates_args=())
def _mesh_graph_sinkhorn_compare(
    feat_a: torch.Tensor,
    mass_a: torch.Tensor,
    feat_b: torch.Tensor,
    mass_b: torch.Tensor,
    n_iters: int = 200,
    eps_scale: float = 0.05,
    min_eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::graph_sinkhorn_compare is AOT-only; lower via compile_fx_to_metal!")


@_mesh_graph_sinkhorn_compare.register_fake
def _(feat_a, mass_a, feat_b, mass_b, n_iters=200, eps_scale=0.05, min_eps=1e-4):
    c_ch, n_a = int(feat_a.shape[0]), int(feat_a.shape[1])
    n_b = int(feat_b.shape[1])
    return (
        torch.empty((c_ch, 8), dtype=torch.float32, device=feat_a.device),
        torch.empty((c_ch, n_a), dtype=torch.float32, device=feat_a.device),
        torch.empty((c_ch, n_b), dtype=torch.float32, device=feat_a.device),
    )


@torch.library.custom_op("mesh::graph_wl_prop", mutates_args=())
def _mesh_graph_wl_prop(
    cur_q: torch.Tensor,
    cur_k: torch.Tensor,
    row_ptr: torch.Tensor,
    key_idx: torch.Tensor,
    edge_mass: torch.Tensor,
    k_lo: int,
    k_hi: int,
    alpha: float = 0.5,
) -> torch.Tensor:
    raise RuntimeError("mesh::graph_wl_prop is AOT-only; lower via compile_fx_to_metal!")


@_mesh_graph_wl_prop.register_fake
def _(cur_q, cur_k, row_ptr, key_idx, edge_mass, k_lo, k_hi, alpha=0.5):
    return torch.empty(cur_q.shape, dtype=torch.float32, device=cur_q.device)


@torch.library.custom_op("mesh::tensor_parity_check", mutates_args=())
def _mesh_tensor_parity_check(
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    raise RuntimeError("mesh::tensor_parity_check is AOT-only; lower via compile_fx_to_metal!")


@_mesh_tensor_parity_check.register_fake
def _(a, b):
    return torch.empty((4,), dtype=torch.float32, device=a.device)


# ---- Streamed Zero-Copy All-Port Statistics & Structure Induction Ops (Opcode 129) ----
@torch.library.custom_op("mesh::port_norm_and_diag", mutates_args=())
def _mesh_port_norm_and_diag(
    k_c: torch.Tensor,
    k_inter: torch.Tensor,
    diag_e: torch.Tensor,
    trace_kc: torch.Tensor,
    top_p: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::port_norm_and_diag is AOT-only; lower via compile_fx_to_metal!")


@_mesh_port_norm_and_diag.register_fake
def _(k_c, k_inter, diag_e, trace_kc, top_p=0.9):
    c = int(k_c.shape[0])
    n2 = math.prod(int(x) for x in k_c.shape[1:])
    return (
        torch.empty((c, n2), dtype=torch.float32, device=k_c.device),
        torch.empty((c, n2), dtype=torch.float32, device=k_c.device),
        torch.empty((c, 10), dtype=torch.float32, device=k_c.device),
    )


@torch.library.custom_op("mesh::port_tile_induce", mutates_args=())
def _mesh_port_tile_induce(
    k_hat_all: torch.Tensor,
    k_hat_inter: torch.Tensor,
    port_base: torch.Tensor,
    visits: torch.Tensor,
    k_nbr: int = 8,
    max_visit: int = 48,
    tile_m: int = 256,
    min_frob_sq: float = 1e-9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::port_tile_induce is AOT-only; lower via compile_fx_to_metal!")


@_mesh_port_tile_induce.register_fake
def _(k_hat_all, k_hat_inter, port_base, visits, k_nbr=8, max_visit=48, tile_m=256, min_frob_sq=1e-9):
    m = int(k_hat_all.shape[0])
    kn = int(k_nbr)
    return (
        torch.empty((m, 10), dtype=torch.float32, device=k_hat_all.device),
        torch.empty((m, 3, kn), dtype=torch.int32, device=k_hat_all.device),
        torch.empty((m, 3, kn), dtype=torch.float32, device=k_hat_all.device),
    )


@torch.library.custom_op("mesh::port_mutual_knn_cc", mutates_args=())
def _mesh_port_mutual_knn_cc(
    topk_idx: torch.Tensor,
    topk_val: torch.Tensor,
    port_base: torch.Tensor,
    knn_k: int = 4,
    min_mutual_cka: float = 0.65,
    min_frob_sq: float = 1e-9,
    n_iters: int = 24,
) -> torch.Tensor:
    raise RuntimeError("mesh::port_mutual_knn_cc is AOT-only; lower via compile_fx_to_metal!")


@_mesh_port_mutual_knn_cc.register_fake
def _(topk_idx, topk_val, port_base, knn_k=4, min_mutual_cka=0.65, min_frob_sq=1e-9, n_iters=24):
    return torch.empty((int(topk_idx.shape[0]),), dtype=torch.int32, device=topk_idx.device)


@torch.library.custom_op("mesh::port_cross_pool_tile", mutates_args=())
def _mesh_port_cross_pool_tile(
    k_hat_pools: torch.Tensor,
    eff_rank_pools: torch.Tensor,
    visits: torch.Tensor,
    k_out: int = 4,
    tile_m: int = 128,
    min_eff_rank: float = 2.0,
    min_range: float = 0.05,
    min_inv_cka: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::port_cross_pool_tile is AOT-only; lower via compile_fx_to_metal!")


@_mesh_port_cross_pool_tile.register_fake
def _(k_hat_pools, eff_rank_pools, visits, k_out=4, tile_m=128, min_eff_rank=2.0, min_range=0.05, min_inv_cka=0.50):
    p = int(k_hat_pools.shape[0])
    m = int(k_hat_pools.shape[1])
    ko = int(k_out)
    return (
        torch.empty((p, p), dtype=torch.float32, device=k_hat_pools.device),
        torch.empty((m, 3, ko), dtype=torch.int32, device=k_hat_pools.device),
        torch.empty((m, 3, ko), dtype=torch.float32, device=k_hat_pools.device),
    )


@torch.library.custom_op("mesh::depth_softmax_probs", mutates_args=())
def _mesh_depth_softmax_probs(rel_logits: torch.Tensor) -> torch.Tensor:
    raise RuntimeError("mesh::depth_softmax_probs is AOT-only; lower via compile_fx_to_metal!")


@_mesh_depth_softmax_probs.register_fake
def _(rel_logits):
    return torch.empty(rel_logits.shape, dtype=torch.float32, device=rel_logits.device)


@torch.library.custom_op("mesh::moe_topk_select", mutates_args=())
def _mesh_moe_topk_select(
    router_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    top_k: int = 8,
    route_scale: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::moe_topk_select is AOT-only; lower via compile_fx_to_metal!")


@_mesh_moe_topk_select.register_fake
def _(router_logits, gate_bias, top_k=8, route_scale=8.0):
    b, s, e = int(router_logits.shape[0]), int(router_logits.shape[1]), int(router_logits.shape[2])
    k = int(top_k)
    return (
        torch.empty((b, s, k), dtype=torch.int32, device=router_logits.device),
        torch.empty((b, s, k), dtype=torch.float32, device=router_logits.device),
        torch.empty((b, s, k), dtype=torch.float32, device=router_logits.device),
        torch.empty((e,), dtype=torch.int32, device=router_logits.device),
    )


@torch.library.custom_op("mesh::port_gather_edge_cka", mutates_args=())
def _mesh_port_gather_edge_cka(
    k_hat_pools: torch.Tensor,
    edge_pairs: torch.Tensor,
) -> torch.Tensor:
    raise RuntimeError("mesh::port_gather_edge_cka is AOT-only; lower via compile_fx_to_metal!")


@_mesh_port_gather_edge_cka.register_fake
def _(k_hat_pools, edge_pairs):
    p = int(k_hat_pools.shape[0])
    e_sel = int(edge_pairs.shape[0])
    return torch.empty((p, e_sel), dtype=torch.float32, device=k_hat_pools.device)


@torch.library.custom_op("mesh::kv_head_splice", mutates_args=())
def _mesh_kv_head_splice(
    kv_base: torch.Tensor,
    kv_donor: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    raise RuntimeError("mesh::kv_head_splice is AOT-only; lower via compile_fx_to_metal!")


@_mesh_kv_head_splice.register_fake
def _(kv_base, kv_donor, mask):
    return torch.empty(kv_base.shape, dtype=kv_base.dtype, device=kv_base.device)


@torch.library.custom_op("mesh::eval_obj_discrepancy", mutates_args=())
def _mesh_eval_obj_discrepancy(
    k_hat: torch.Tensor,
    edge_pairs: torch.Tensor,
    edge_targets: torch.Tensor,
    edge_weights: torch.Tensor,
    port_base: torch.Tensor,
    port_targets: torch.Tensor,
    lambda_rank: float = 0.25,
    lambda_inter: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::eval_obj_discrepancy is AOT-only; lower via compile_fx_to_metal!")


@_mesh_eval_obj_discrepancy.register_fake
def _(k_hat, edge_pairs, edge_targets, edge_weights, port_base, port_targets, lambda_rank=0.25, lambda_inter=0.25):
    e_obj = int(edge_pairs.shape[0])
    return (
        torch.empty((e_obj,), dtype=torch.float32, device=k_hat.device),
        torch.empty((6,), dtype=torch.float32, device=k_hat.device),
    )


@torch.library.custom_op("mesh::spd_prep_ridge", mutates_args=())
def _mesh_spd_prep_ridge(
    sigma_bg: torch.Tensor,
    ridge_frac: float = 0.25,
    min_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::spd_prep_ridge is AOT-only; lower via compile_fx_to_metal!")


@_mesh_spd_prep_ridge.register_fake
def _(sigma_bg, ridge_frac=0.25, min_eps=1e-6):
    return (
        torch.empty(sigma_bg.shape, dtype=torch.float32, device=sigma_bg.device),
        torch.empty(sigma_bg.shape, dtype=torch.float32, device=sigma_bg.device),
    )


@torch.library.custom_op("mesh::rel_cov_compare", mutates_args=())
def _mesh_rel_cov_compare(
    r_cand: torch.Tensor,
    r_targ: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::rel_cov_compare is AOT-only; lower via compile_fx_to_metal!")


@_mesh_rel_cov_compare.register_fake
def _(r_cand, r_targ, weights):
    c = int(r_cand.shape[0])
    return (
        torch.empty((c, 4), dtype=torch.float32, device=r_cand.device),
        torch.empty((6,), dtype=torch.float32, device=r_cand.device),
    )


# ---- Factorized Speculative Draft & Weight-Grad Custom Ops (AOT-only, zero eager PyTorch!) ----
@torch.library.custom_op("mesh::linear_dw", mutates_args=())
def _mesh_linear_dw(
    d_y: torch.Tensor,
    x: torch.Tensor,
    grad_w_f32: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    raise RuntimeError("mesh::linear_dw is AOT-only; lower via compile_fx_to_metal!")


@_mesh_linear_dw.register_fake
def _(
    d_y: torch.Tensor,
    x: torch.Tensor,
    grad_w_f32: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.empty((int(d_y.shape[-1]), int(x.shape[-1])), dtype=torch.float32, device=d_y.device)


@torch.library.custom_op("mesh::zero_f32", mutates_args=())
def _mesh_zero_f32(like: torch.Tensor) -> torch.Tensor:
    raise RuntimeError("mesh::zero_f32 is AOT-only; lower via compile_fx_to_metal!")


@_mesh_zero_f32.register_fake
def _(like: torch.Tensor) -> torch.Tensor:
    return torch.empty(tuple(int(s) for s in like.shape), dtype=torch.float32, device=like.device)


@torch.library.custom_op("mesh::draft_gather_gqa_fwd", mutates_args=())
def _mesh_draft_gather_gqa_fwd(
    q: torch.Tensor,
    ctx_k: torch.Tensor,
    ctx_v: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: Optional[torch.Tensor],
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::draft_gather_gqa_fwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_draft_gather_gqa_fwd.register_fake
def _(q, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size):
    n_q, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    return (
        torch.empty((n_q, h_q, d), dtype=q.dtype, device=q.device),
        torch.empty((n_q, h_q), dtype=torch.float32, device=q.device),
    )


@torch.library.custom_op("mesh::draft_gather_gqa_bwd", mutates_args=())
def _mesh_draft_gather_gqa_bwd(
    d_out: torch.Tensor,
    q: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    ctx_k: torch.Tensor,
    ctx_v: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: Optional[torch.Tensor],
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::draft_gather_gqa_bwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_draft_gather_gqa_bwd.register_fake
def _(d_out, q, out, lse, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size):
    d_fb = (
        torch.empty_like(far_bias)
        if far_bias is not None
        else torch.empty((1,), dtype=q.dtype, device=q.device)
    )
    return (torch.empty_like(q), torch.empty_like(k_draft), torch.empty_like(v_draft), d_fb)


@torch.library.custom_op("mesh::draft_gather_gqa_bwd_ctx", mutates_args=())
def _mesh_draft_gather_gqa_bwd_ctx(
    d_out: torch.Tensor,
    q: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    ctx_k: torch.Tensor,
    ctx_v: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: Optional[torch.Tensor],
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::draft_gather_gqa_bwd_ctx is AOT-only; lower via compile_fx_to_metal!")


@_mesh_draft_gather_gqa_bwd_ctx.register_fake
def _(d_out, q, out, lse, ctx_k, ctx_v, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size):
    return (torch.empty_like(ctx_k), torch.empty_like(ctx_v))


@torch.library.custom_op("mesh::lm_head_topk_ce_bwd", mutates_args=())
def _mesh_lm_head_topk_ce_bwd(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_probs: torch.Tensor,
    row_weights: torch.Tensor,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("mesh::lm_head_topk_ce_bwd is AOT-only; lower via compile_fx_to_metal!")


@_mesh_lm_head_topk_ce_bwd.register_fake
def _(hidden, weight, topk_ids, topk_probs, row_weights, softcap):
    n_rows = int(hidden.shape[0])
    return (
        torch.empty((n_rows,), dtype=torch.float32, device=hidden.device),
        torch.empty_like(hidden),
    )


@torch.library.custom_op("mesh::opt_adamw_step", mutates_args=("param", "m_f32", "v_f32"))
def _mesh_opt_adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    m_f32: torch.Tensor,
    v_f32: torch.Tensor,
    opt_scalars: torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> torch.Tensor:
    raise RuntimeError("mesh::opt_adamw_step is AOT-only; lower via compile_fx_to_metal!")


@_mesh_opt_adamw_step.register_fake
def _(
    param: torch.Tensor,
    grad: torch.Tensor,
    m_f32: torch.Tensor,
    v_f32: torch.Tensor,
    opt_scalars: torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> torch.Tensor:
    return torch.empty_like(param)


@torch.library.custom_op("mesh::sconv_dynamic_update", mutates_args=("state",))
def _mesh_sconv_dynamic_update(
    x: torch.Tensor,
    static_w: torch.Tensor,
    dyn_w: torch.Tensor,
    state: torch.Tensor,
    h_dyn: int,
    inv_norm: float,
    tree_parent: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    squeezed = x.ndim == 2
    x3 = x.unsqueeze(0) if squeezed else x  # [B, T, C]
    bsz, t_len, c_dim = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
    ks = int(static_w.shape[0])
    hd = c_dim // max(1, int(h_dyn))
    dw = dyn_w.reshape(bsz, t_len, int(h_dyn), ks).float()
    sw = static_w.float()
    st = state.reshape(bsz, c_dim, ks - 1).float().clone()
    ys: list[torch.Tensor] = []
    scale = float(inv_norm) if float(inv_norm) > 0.0 else ((2 * ks + 1) ** -0.5)
    for t in range(t_len):
        xt = x3[:, t, :].float()
        acc = xt.clone()
        taps = [xt, st[:, :, 2], st[:, :, 1], st[:, :, 0]]
        for lag in range(ks):
            dw_c = dw[:, t, :, lag].unsqueeze(-1).expand(bsz, int(h_dyn), hd).reshape(bsz, c_dim)
            acc = acc + (sw[lag].unsqueeze(0) + dw_c) * taps[lag]
        ys.append((acc * scale).to(x.dtype))
        st[:, :, 0] = st[:, :, 1]
        st[:, :, 1] = st[:, :, 2]
        st[:, :, 2] = xt
    state.copy_(st.reshape_as(state).to(state.dtype))
    out = torch.stack(ys, dim=1)
    return out.squeeze(0) if squeezed else out


@_mesh_sconv_dynamic_update.register_fake
def _(x, static_w, dyn_w, state, h_dyn, inv_norm, tree_parent=None):
    return torch.empty_like(x)


@torch.library.custom_op("mesh::dspark_markov_chain", mutates_args=())
def _mesh_dspark_markov_chain(
    base_logits: torch.Tensor,
    ctx_proj: torch.Tensor,
    anchor_tok: torch.Tensor,
    markov_w1: torch.Tensor,
    rnn_w_step: torch.Tensor,
    fold_weight: torch.Tensor,
    fold_bias: torch.Tensor,
    b_fan: int,
    n_spec: int,
    write_logits: bool,
    softcap: float,
    active_k: Optional[torch.Tensor] = None,
    temp_buf: Optional[torch.Tensor] = None,
    temperature: float = 0.0,
    seed: int = 0,
    tree_plan: Optional[torch.Tensor] = None,
    fold_scale: Optional[torch.Tensor] = None,
    return_top8_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bf = int(b_fan)
    ns = int(n_spec)
    k_run = ns
    if active_k is not None and active_k.numel() > 0:
        rk = int(active_k.view(-1)[0].item())
        if 1 <= rk < ns:
            k_run = rk
    eff_temp = float(temp_buf.view(-1)[0].item()) if (temp_buf is not None and temp_buf.numel() > 0) else float(temperature)
    v_sz = int(fold_weight.shape[0])
    rk = int(fold_weight.shape[1])
    blg = base_logits.view(1, ns, v_sz).expand(bf, ns, v_sz) if (tree_plan is not None and base_logits.numel() == ns * v_sz) else base_logits.view(bf, ns, v_sz)
    cpr = ctx_proj.view(1, ns, 3 * rk).expand(bf, ns, 3 * rk) if (tree_plan is not None and ctx_proj.numel() == ns * 3 * rk) else ctx_proj.view(bf, ns, 3 * rk)
    out_toks = torch.zeros((bf, ns), dtype=torch.int32, device=base_logits.device)
    out_top8 = torch.zeros((bf, ns, 8), dtype=torch.int32, device=base_logits.device)
    out_conf = (
        torch.zeros((bf, ns, 8), dtype=torch.float32, device=base_logits.device)
        if return_top8_probs
        else torch.zeros((bf, ns), dtype=torch.float32, device=base_logits.device)
    )
    out_lg = (
        torch.empty((bf, ns, v_sz), dtype=torch.bfloat16, device=base_logits.device)
        if write_logits
        else torch.empty((1,), dtype=torch.bfloat16, device=base_logits.device)
    )
    fw_f = (
        fold_weight.float() * fold_scale.float().unsqueeze(-1)
        if fold_scale is not None
        else fold_weight.float()
    )
    state = torch.zeros((bf, rk), dtype=torch.bfloat16, device=base_logits.device)
    prev = anchor_tok.view(1).expand(bf).to(torch.long) if (tree_plan is not None and anchor_tok.numel() == 1) else anchor_tok.view(bf).to(torch.long)
    prev_top8 = torch.zeros((bf, 8), dtype=torch.long, device=base_logits.device)
    for s in range(k_run):
        if tree_plan is not None and s > 0:
            tp = tree_plan[s]  # [bf, 2]
            pb = tp[:, 0].clamp(0, bf - 1).to(torch.long)
            tr = tp[:, 1].clamp(0, 7).to(torch.long)
            st_in = state[pb]
            prev = prev_top8[pb, tr]
        else:
            st_in = state
        w1 = torch.nn.functional.embedding(prev.clamp(min=0), markov_w1)
        inp = torch.cat([st_in, w1], dim=-1)
        raw = cpr[:, s, :].float() + torch.nn.functional.linear(inp.float(), rnn_w_step.float())
        r0 = raw[:, :rk].to(torch.bfloat16).float()
        r1 = raw[:, rk : 2 * rk].to(torch.bfloat16).float()
        r2 = raw[:, 2 * rk :].to(torch.bfloat16).float()
        gate = torch.sigmoid(r0).to(torch.bfloat16).float()
        cand = torch.tanh(r1).to(torch.bfloat16).float()
        keep = (gate * st_in.float()).to(torch.bfloat16).float()
        upd = ((1.0 - gate).to(torch.bfloat16).float() * cand).to(torch.bfloat16).float()
        state = (keep + upd).to(torch.bfloat16)
        lat = torch.tanh(r2).to(torch.bfloat16)
        bias = torch.nn.functional.linear(lat.float(), fw_f, fold_bias.float())
        sc = blg[:, s, :].float() + bias
        if write_logits:
            wv = (float(softcap) * torch.tanh(sc / float(softcap))) if float(softcap) > 0.0 else sc
            out_lg[:, s, :] = wv.to(torch.bfloat16)
        tv, ti = torch.topk(sc, k=min(8, v_sz), dim=-1)
        ti = ti.to(torch.int32)
        out_top8[:, s, : ti.shape[-1]] = ti
        prev_top8[:, : ti.shape[-1]] = ti.to(torch.long)
        inv_t = (1.0 / eff_temp) if eff_temp > 0.0 else 1.0
        probs = torch.softmax((tv - tv[:, :1]) * inv_t, dim=-1)
        if eff_temp > 0.0:
            pick = torch.multinomial(probs, 1).squeeze(-1)
            chosen = ti.gather(1, pick.unsqueeze(-1)).squeeze(-1)
            out_toks[:, s] = chosen
            if return_top8_probs:
                out_conf[:, s, : probs.shape[-1]] = probs
            else:
                out_conf[:, s] = probs.gather(1, pick.unsqueeze(-1)).squeeze(-1)
            prev = chosen.to(torch.long)
        else:
            out_toks[:, s] = ti[:, 0]
            if return_top8_probs:
                out_conf[:, s, : probs.shape[-1]] = probs
            else:
                out_conf[:, s] = probs[:, 0]
            prev = ti[:, 0].to(torch.long)
    return out_toks, out_top8, out_lg, out_conf


@_mesh_dspark_markov_chain.register_fake
def _(base_logits, ctx_proj, anchor_tok, markov_w1, rnn_w_step, fold_weight, fold_bias, b_fan, n_spec, write_logits, softcap, active_k=None, temp_buf=None, temperature=0.0, seed=0, tree_plan=None, fold_scale=None, return_top8_probs=False):
    bf = int(b_fan)
    ns = int(n_spec)
    v_sz = int(fold_weight.shape[0])
    out_toks = torch.empty((bf, ns), dtype=torch.int32, device=base_logits.device)
    out_top8 = torch.empty((bf, ns, 8), dtype=torch.int32, device=base_logits.device)
    out_lg = (
        torch.empty((bf, ns, v_sz), dtype=torch.bfloat16, device=base_logits.device)
        if write_logits
        else torch.empty((1,), dtype=torch.bfloat16, device=base_logits.device)
    )
    out_conf = (
        torch.empty((bf, ns, 8), dtype=torch.float32, device=base_logits.device)
        if return_top8_probs
        else torch.empty((bf, ns), dtype=torch.float32, device=base_logits.device)
    )
    return out_toks, out_top8, out_lg, out_conf


@torch.library.custom_op("mesh::attn_res_mix_q", mutates_args=())
def _mesh_attn_res_mix_q(
    block_stack: Optional[torch.Tensor],
    partial: torch.Tensor,
    addend: Optional[torch.Tensor],
    query: torch.Tensor,
    norm_w: Optional[torch.Tensor],
    eps: float,
    normalize_values: bool,
) -> torch.Tensor:
    last_f = partial.float() if (addend is None or addend.numel() == 0) else (partial.float() + addend.float())
    if block_stack is not None and block_stack.numel() > 0:
        src = torch.cat((block_stack.float(), last_f.unsqueeze(0)), dim=0)
    else:
        src = last_f.unsqueeze(0)
    inv = torch.rsqrt(src.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    src_n = src * inv
    logits = torch.einsum("qd,ntd->qnt", query.float(), src_n)
    probs = torch.softmax(logits, dim=1)
    vals_t = src_n if normalize_values else src
    mixed = torch.einsum("qnt,ntd->qtd", probs, vals_t)
    if norm_w is not None and norm_w.numel() > 0:
        rstd = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        mixed = mixed * rstd * norm_w.float().unsqueeze(1)
    return mixed.to(partial.dtype)


@_mesh_attn_res_mix_q.register_fake
def _(block_stack, partial, addend, query, norm_w, eps, normalize_values):
    q_s = int(query.shape[0])
    return torch.empty((q_s, partial.shape[0], partial.shape[1]), dtype=partial.dtype, device=partial.device)


@torch.library.custom_op(
    "mesh::stochastic_sample_verify",
    mutates_args=("draft_tokens", "pos_buf", "anchor_pos_buf", "stats_buf"),
)
def _mesh_stochastic_sample_verify(
    logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    hidden: torch.Tensor,
    pos_buf: torch.Tensor,
    anchor_pos_buf: torch.Tensor,
    stats_buf: torch.Tensor,
    seed: int,
    temperature: float,
    top_k: int,
    top_p: float,
    k_spec: int,
    tree_parent: Optional[torch.Tensor] = None,
    draft_probs: Optional[torch.Tensor] = None,
    temp_buf: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ks = int(k_spec)
    p0 = int(pos_buf[0].item())
    eff_temp = float(temp_buf.view(-1)[0].item()) if (temp_buf is not None and temp_buf.numel() > 0) else float(temperature)

    def _filtered_probs(row: torch.Tensor) -> torch.Tensor:
        r = row.float() / max(eff_temp, 1e-6)
        if int(top_k) > 0 and int(top_k) < r.shape[-1]:
            vals, idxs = torch.topk(r, int(top_k), dim=-1)
            mask = torch.full_like(r, float("-inf"))
            mask.scatter_(-1, idxs, vals)
            r = mask
        probs = torch.softmax(r, dim=-1)
        if 0.0 < float(top_p) < 1.0:
            s_probs, s_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(s_probs, dim=-1)
            keep = (cdf - s_probs) < float(top_p)
            keep[0] = True
            filtered = torch.zeros_like(probs)
            filtered.scatter_(-1, s_idx, torch.where(keep, s_probs, torch.zeros_like(s_probs)))
            probs = filtered / filtered.sum().clamp_min(1e-12)
        return probs

    acc_slots = [0]
    acc_toks: list[int] = []
    if eff_temp <= 0.0:
        targ_tok = logits.float().argmax(dim=-1).to(torch.int32)
        cur_slot = 0
        if tree_parent is not None:
            tp = [int(tree_parent[i].item()) for i in range(ks + 1)]
            while len(acc_toks) < ks:
                want = int(targ_tok[cur_slot].item())
                matched = -1
                for ch in range(cur_slot + 1, ks + 1):
                    if tp[ch] == cur_slot and int(draft_tokens[ch].item()) == want:
                        matched = ch
                        break
                if matched < 0:
                    break
                acc_toks.append(want)
                cur_slot = matched
                acc_slots.append(cur_slot)
        else:
            while len(acc_toks) < ks and int(targ_tok[cur_slot].item()) == int(draft_tokens[cur_slot + 1].item()):
                acc_toks.append(int(draft_tokens[cur_slot + 1].item()))
                cur_slot += 1
                acc_slots.append(cur_slot)
        n_acc = len(acc_toks)
        t_star = int(targ_tok[cur_slot].item())
    else:
        gen = torch.Generator(device="cpu")
        gen.manual_seed((int(seed) ^ ((p0 + 1) * 0x9E3779B9)) & 0x7FFFFFFFFFFFFFFF)
        cur_slot = 0
        t_star = 0
        rejected = False
        for i in range(ks):
            probs = _filtered_probs(logits[cur_slot])
            d_tok = int(draft_tokens[cur_slot + 1].item())
            q_val = float(draft_probs[i].item()) if draft_probs is not None else 1.0
            u_val = float(torch.rand((), generator=gen).item())
            if u_val * q_val <= float(probs[d_tok].item()):
                acc_toks.append(d_tok)
                cur_slot += 1
                acc_slots.append(cur_slot)
            else:
                t_star = int(torch.multinomial(probs.cpu(), num_samples=1, generator=gen).item())
                rejected = True
                break
        n_acc = len(acc_toks)
        if not rejected:
            bonus_probs = _filtered_probs(logits[cur_slot])
            t_star = int(torch.multinomial(bonus_probs.cpu(), num_samples=1, generator=gen).item())

    stats_buf[0, 0] = n_acc
    stats_buf[0, 1] = t_star
    for i in range(ks):
        if stats_buf.shape[-1] > 2 + i:
            stats_buf[0, 2 + i] = acc_toks[i] if i < n_acc else int(draft_tokens[i + 1].item())
    anchor_pos_buf[0] = p0 + n_acc
    pos_buf[0] = p0 + n_acc + 1
    draft_tokens[0] = t_star
    out_tok = torch.tensor([t_star], dtype=torch.int32, device=logits.device)
    out_hid = hidden[acc_slots[-1] : acc_slots[-1] + 1].clone()
    out_acc = torch.full((ks + 1,), -1, dtype=torch.int32, device=logits.device)
    for j, sv in enumerate(acc_slots):
        out_acc[j] = sv
    out_sc = torch.tensor(
        [
            acc_slots[n_acc - 2] if n_acc >= 2 else (n_acc - 2),
            acc_slots[n_acc - 1] if n_acc >= 1 else (n_acc - 1),
            acc_slots[n_acc],
        ],
        dtype=torch.int32,
        device=logits.device,
    )
    return out_tok, out_hid, out_acc, out_sc


@_mesh_stochastic_sample_verify.register_fake
def _(logits, draft_tokens, hidden, pos_buf, anchor_pos_buf, stats_buf, seed, temperature, top_k, top_p, k_spec, tree_parent=None, draft_probs=None, temp_buf=None):
    return (
        torch.empty((1,), dtype=torch.int32, device=logits.device),
        torch.empty((1, hidden.shape[-1]), dtype=hidden.dtype, device=hidden.device),
        torch.empty((int(k_spec) + 1,), dtype=torch.int32, device=logits.device),
        torch.empty((3,), dtype=torch.int32, device=logits.device),
    )


# ---- Native library loader ----
def _bind_optional_crossing_transport(lib: Any) -> bool:
    """Bind optional ``mesh_graph_set_crossing_transport`` ctypes prototype when exported."""
    if lib is None or not hasattr(lib, "mesh_graph_set_crossing_transport"):
        return False
    fn = lib.mesh_graph_set_crossing_transport
    if getattr(fn, "argtypes", None) is None:
        fn.argtypes = [C.c_void_p, C.c_int, C.c_uint32, C.c_uint32, C.c_uint32]
        fn.restype = C.c_int
    return True


def _cluster_graph_from_interconnect_fabric(
    eff_fab: Any,
    eff_parts: Sequence[Any],
    node_arch: NodeArch,
) -> ClusterGraph | None:
    """Convert an ``InterconnectFabric`` + participants into a declarative ``ClusterGraph``."""
    if eff_fab is None or not getattr(eff_fab, "links", None):
        return None
    part_ids = tuple(dict.fromkeys(int(p.node_id) for p in eff_parts)) if eff_parts else ()
    all_ids = tuple(
        sorted(
            set(part_ids)
            | {int(lk.src_node) for lk in eff_fab.links}
            | {int(lk.dst_node) for lk in eff_fab.links}
        )
    )
    if len(all_ids) <= 1:
        return None
    eff_caps = getattr(eff_fab, "dma_caps", None) or DmaDriverCaps.from_live_mesh0()
    agg: dict[tuple[int, int], tuple[int, float, float]] = {}
    for lk in eff_fab.links:
        u, v = int(lk.src_node), int(lk.dst_node)
        if u == v:
            continue
        eff_bw_fn = getattr(lk, "effective_bw_gbs", None)
        if callable(eff_bw_fn):
            bw = float(eff_bw_fn())
        else:
            bw = float(
                getattr(
                    lk,
                    "bandwidth_gbs",
                    getattr(lk, "bw_gbs", getattr(lk, "rate_gbs", 4.74)),
                )
            )
        lat = float(getattr(lk, "latency_us", eff_caps.hop_alpha_us))
        cables = max(1, int(getattr(lk, "cables", 1)))
        prev = agg.get((u, v))
        if prev is None:
            agg[(u, v)] = (cables, bw, lat)
        else:
            agg[(u, v)] = (prev[0] + cables, prev[1] + bw, min(prev[2], lat))
    dlinks = [
        DirectedLink(u, v, c, rate, lat)
        for (u, v), (c, rate, lat) in agg.items()
    ]
    topo = TopologyGraph(all_ids, dlinks)
    return ClusterGraph(tuple((nid, node_arch) for nid in all_ids), topo)


def _solve_and_set_crossing_transport(
    lib: Any,
    graph_handle: Any,
    cid: int,
    n_elems: int,
    esize: int,
    *,
    world_size: int,
    topology: Any = None,
    dma_caps: DmaDriverCaps | None = None,
    allow_strips: bool = False,
    grid_x: int = 1,
    compute_us: float = 0.0,
) -> Any:
    """Solve certified transport plan for a single crossing and pin it via ``mesh_graph_set_crossing_transport``."""
    eff_caps = dma_caps if dma_caps is not None else DmaDriverCaps.from_live_mesh0()
    n_bytes = max(1, int(n_elems)) * max(1, int(esize))
    ppf = max(1, int(math.ceil(float(n_bytes) / float(max(1, int(eff_caps.page_bytes))))))
    ws = max(2, int(world_size))
    ls: CrossingLinkSummary
    if isinstance(topology, TopologyGraph) and len(topology.nodes) > 1:
        cg = ClusterGraph(tuple((nid, M5_ULTRA_NODE) for nid in topology.nodes), topology)
        ls = extract_link_summary_from_cluster(cg, topology.nodes[0], topology.nodes)
    else:
        n_p = max(1, ws - 1)
        ls = CrossingLinkSummary(
            src_rank=0,
            peer_ranks=tuple(range(1, ws)),
            n_peers=n_p,
            min_hop=1,
            max_hop=1 if n_p <= 1 else 2,
            n_relayed_peers=0 if n_p <= 1 else max(1, n_p - 1),
            n_direct_ports=1,
            min_hop_bw_gbs=4.74,
            mp_bw_gbs=4.74,
            extra_mp_hops=0,
            db_gather_bw_gbs=4.74,
        )
    spec_c = CrossingSpec(
        crossing_id=int(cid),
        pages_per_frame=ppf,
        grid_x=max(1, int(grid_x)),
        compute_us=max(0.0, float(compute_us)),
        link_summary=ls,
        allow_direct_ring=True,
        allow_strips=bool(allow_strips),
    )
    plans = solve_graph_transport_plan((spec_c,), eff_caps)
    plan = plans[0]
    if _bind_optional_crossing_transport(lib):
        lib.mesh_graph_set_crossing_transport(
            graph_handle,
            int(cid),
            int(plan.transport_mode),
            int(plan.strip_count),
            int(plan.multipath),
        )
    return plan


def load_libmesh_graph(path: str | pathlib.Path | None = None) -> C.CDLL:
    lib = load_metal_graph_lib(path)
    _bind_optional_crossing_transport(lib)
    return lib


@dataclass(frozen=True)
class MetalGraphEpSpec(MetalRdmaEpLoweringSpec):
    """Native crossings use logical BF16 elements, including per-row FWHT padding."""

    max_tokens: int
    hidden_dim: int
    topk: int


def _native_ep_spec(spec, max_tokens, hidden_dim, topk):
    crossings = {}
    for name in ("dispatch_crossing", "combine_crossing"):
        crossing = getattr(spec, name)
        if spec.wire_codec == "had_int6_pk" and crossing.esize == 1:
            crossing = replace(
                crossing,
                n_elems=crossing.n_elems // 52 * 64,
                esize=2,
                wire_mode=MG_WIRE_HAD6_PK,
            )
        elif spec.wire_codec == "nvfp4_wire_v1" and crossing.esize == 1:
            width_pad64 = ((hidden_dim + 63) // 64) * 64
            crossing = replace(
                crossing,
                n_elems=max_tokens * width_pad64,
                esize=2,
                wire_mode=MG_WIRE_NVFP4_PK,
            )
        crossings[name] = crossing
    return MetalGraphEpSpec(
        **vars(replace(spec, **crossings)),
        max_tokens=max_tokens,
        hidden_dim=hidden_dim,
        topk=topk,
    )


def _metal_graph_ep_spec(plan, concurrent_groups, topology):
    spec = emit_metal_ep_rdma_ops(
        plan, concurrent_groups=concurrent_groups, topology=topology
    )
    attrs = plan.ir_graph.nodes[0].attrs
    return _native_ep_spec(
        spec, attrs["max_tokens"], attrs["hidden_dim"], attrs["topk"]
    )


@dataclass(frozen=True)
class NativeMetalEp:
    spec: MetalGraphEpSpec
    buffers: dict[str, int]
    ops: tuple[MeshGraphOpStruct, ...]


def lower_metal_ep_rdma_plan_to_graph(
    graph_handle,
    plan,
    *,
    concurrent_groups=(),
    topology=None,
    wire_codec=None,
    operand_shape=None,
    rank_tokens=None,
    buffers=None,
    emit_local_experts=None,
    lib=None,
) -> NativeMetalEp:
    """Append dispatch and combine to an uncompiled graph.

    Supply existing tensor buffer IDs by plan name, or use the returned shared
    buffers. The optional expert emitter receives these IDs between the two ops
    and writes partial_out. rank_tokens binds contiguous, possibly empty token
    shards. By default the bucket divides its capacity evenly, assigning the
    remainder to the lowest ranks. An upstream lowering spec
    without tensor shapes also needs operand_shape=(max_tokens, hidden_dim, topk).
    """
    if isinstance(plan, MetalRdmaEpLoweringSpec):
        if concurrent_groups or topology is not None:
            raise ValueError("The supplied spec already binds topology and events")
        if isinstance(plan, MetalGraphEpSpec):
            spec = plan
        elif operand_shape is not None:
            spec = _native_ep_spec(plan, *operand_shape)
        else:
            raise ValueError("The crossing descriptor needs operand_shape")
    else:
        spec = _metal_graph_ep_spec(plan, concurrent_groups, topology)
    if wire_codec is not None and wire_codec != spec.wire_codec:
        raise MetalEpRdmaError(
            f"Runtime wire_codec={wire_codec!r} mismatches plan {spec.wire_codec!r}"
        )
    if not graph_handle:
        raise ValueError("Expected a live mesh_graph handle")
    mode = {
        "bf16": MG_WIRE_GATHER,
        "had_int8": MG_WIRE_HAD8_GATHER,
        "had_int6_pk": MG_WIRE_HAD6_PK,
        "had6_pk": MG_WIRE_HAD6_PK,
        "nvfp4_wire_v1": MG_WIRE_NVFP4_PK,
    }.get(spec.wire_codec)
    if spec.transport != METAL_EP_TRANSPORT or mode is None:
        raise MetalEpRdmaError("Expected /mesh0 and an admitted EP wire codec")
    width = spec.hidden_dim
    if spec.wire_codec != "bf16":
        width = (width + 63) // 64 * 64
    for crossing in (spec.dispatch_crossing, spec.combine_crossing):
        if (
            min(spec.max_tokens, spec.hidden_dim, spec.topk) <= 0
            or crossing.wire_codec != spec.wire_codec
            or crossing.wire_mode != mode
            or crossing.n_elems != spec.max_tokens * width
            or crossing.n_elems > 0xFFFFFFFF
            or spec.topk > 0xFFFFFFFF // 12
        ):
            raise MetalEpRdmaError("EP operand shape does not fit the native crossing")
    lib = lib or load_libmesh_graph()
    ids = dict(buffers or {})

    def checked(result, operation):
        if result < 0:
            raise MetalEpRdmaError(f"{operation} failed with rc={result}")
        return result

    def allocate(name, args):
        if name not in ids:
            ids[name] = checked(
                lib.mesh_graph_add_buffer(graph_handle, *args), f"add_buffer({name})"
            )

    if rank_tokens is not None:
        counts = tuple(rank_tokens)
        if (
            len(counts) != spec.ep_size
            or any(type(n) is not int or n < 0 for n in counts)
            or sum(counts) > spec.max_tokens
        ):
            raise MetalEpRdmaError(
                "rank_tokens must fit the EP group and token capacity"
            )
        raw = (C.c_uint32 * len(counts))(*counts)
        if "rank_tokens" in ids:
            raise ValueError("Supply rank_tokens as counts or a buffer ID")
        allocate("rank_tokens", (C.sizeof(raw), MG_BUF_WEIGHT, raw, -1, 0))
    for slot in spec.buffers:
        allocate(slot.name, slot.as_mesh_graph_add_buffer_args())
    for name, width in (
        ("a1q", spec.hidden_dim * 2),
        ("dispatched_a1q", spec.hidden_dim * 2),
        ("topk_weights", spec.topk * 4),
        ("dispatched_topk_weights", spec.topk * 4),
        ("topk_ids", spec.topk * 8),
        ("dispatched_topk_ids", spec.topk * 8),
        ("partial_out", spec.hidden_dim * 2),
        ("combined_out", spec.hidden_dim * 2),
    ):
        allocate(name, (spec.max_tokens * width, MG_BUF_STATE, None, -1, 0))

    concurrent = any(e.kind == "concurrent_fork" for e in spec.shared_events)
    ep_caps = DmaDriverCaps.from_live_mesh0()
    ops = []
    for crossing in (spec.dispatch_crossing, spec.combine_crossing):
        dispatch = crossing.phase == "dispatch"
        if not dispatch and emit_local_experts is not None:
            emit_local_experts(graph_handle, ids)
        args = crossing.as_mesh_graph_add_crossing_args()
        cid = checked(lib.mesh_graph_add_crossing(graph_handle, *args), "add_crossing")
        _solve_and_set_crossing_transport(
            lib,
            graph_handle,
            cid,
            int(args[0]),
            int(args[1]),
            world_size=max(2, int(spec.ep_size)),
            topology=topology,
            dma_caps=ep_caps,
            allow_strips=False,
        )
        st = MeshGraphOpStruct()
        st.kind = MG_OP_EP_RDMA_DISPATCH if dispatch else MG_OP_EP_RDMA_COMBINE
        st.dtype = MG_DTYPE_BF16
        st.in_buf[:] = [-1] * len(st.in_buf)
        st.out_buf[:] = [-1] * len(st.out_buf)
        if dispatch:
            st.in_buf[:3] = [ids[k] for k in ("a1q", "topk_weights", "topk_ids")]
            st.out_buf[:3] = [
                ids["dispatched_a1q"],
                ids["dispatched_topk_weights"],
                ids["dispatched_topk_ids"],
            ]
        else:
            st.in_buf[0], st.out_buf[0] = ids["partial_out"], ids["combined_out"]
        st.in_buf[3:5] = [ids[f"{crossing.phase}_buf"], ids["doorbell_buf"]]
        st.in_buf[5] = ids.get("rank_tokens", -1)
        st.u[:7] = (
            cid,
            spec.max_tokens,
            spec.hidden_dim,
            spec.topk,
            crossing.wire_mode,
            concurrent,
            spec.ep_size,
        )
        checked(lib.mesh_graph_add_op(graph_handle, C.byref(st)), "add_op")
        ops.append(st)
    return NativeMetalEp(spec, ids, tuple(ops))


@dataclass(frozen=True)
class NativeMetalHierSoftmax:
    spec: MetalHierSoftmaxDescriptor
    buffers: dict[str, int]
    op: MeshGraphOpStruct


def lower_metal_hier_softmax_to_graph(
    graph_handle,
    plan_or_desc,
    *,
    concurrent_groups=(),
    topology=None,
    world_size: int = 1,
    buffers: Mapping[str, int] | None = None,
    lib=None,
) -> NativeMetalHierSoftmax:
    """Append ``MG_OP_HIER_SOFTMAX_REDUCE`` to an uncompiled ``mesh_graph_t``."""
    if isinstance(plan_or_desc, MetalHierSoftmaxDescriptor):
        if concurrent_groups or topology is not None:
            raise ValueError("Descriptor already binds topology and events")
        spec = plan_or_desc
    else:
        spec = emit_metal_hier_softmax_descriptor(
            plan_or_desc,
            concurrent_groups=concurrent_groups,
            topology=topology,
        )
    if spec.transport != METAL_EP_TRANSPORT:
        raise MetalEpRdmaPlanError(
            f"MG_OP_HIER_SOFTMAX_REDUCE requires {METAL_EP_TRANSPORT!r}, "
            f"got {spec.transport!r}"
        )
    if not graph_handle:
        raise ValueError("Expected a live mesh_graph handle")

    lib = lib or load_libmesh_graph()
    ids = dict(buffers or {})

    def checked(result: int, operation: str) -> int:
        if result < 0:
            raise MetalEpRdmaPlanError(f"{operation} failed with rc={result}")
        return result

    def allocate(name: str, args: tuple[Any, ...]) -> None:
        if name not in ids:
            ids[name] = checked(
                lib.mesh_graph_add_buffer(graph_handle, *args),
                f"add_buffer({name})",
            )

    for slot in spec.buffers:
        allocate(slot.name, slot.as_mesh_graph_add_buffer_args())

    o_bytes = spec.rows * spec.head_dim * 2
    lse_bytes = spec.rows * 4
    peer_o_bytes = spec.rows * spec.peer_row_bytes
    for name, nbytes in (
        ("local_o", o_bytes),
        ("local_lse", lse_bytes),
        ("peer_o", peer_o_bytes),
        ("peer_lse", lse_bytes),
        ("out_o", o_bytes),
        ("out_lse", lse_bytes),
    ):
        allocate(name, (nbytes, MG_BUF_STATE, None, -1, 0))

    cid = 0xFFFFFFFF
    if world_size > 1:
        if spec.wire_codec == "bf16":
            width = spec.head_dim
        else:
            hd_factor = factorize_matmul_dims(
                AS5_METAL4_TILE_ALGEBRA,
                m=spec.rows,
                n=spec.head_dim,
                k=spec.head_dim,
                op_family="attention",
                dtype_or_codec=spec.wire_codec,
            )
            width = int(hd_factor.k_aligned)
        cid = checked(
            lib.mesh_graph_add_crossing(
                graph_handle,
                spec.rows * width,
                2,
                spec.wire_mode,
                0,
            ),
            "add_crossing(hier_softmax)",
        )
        _solve_and_set_crossing_transport(
            lib,
            graph_handle,
            cid,
            int(spec.rows * width),
            2,
            world_size=int(world_size),
            topology=topology,
            dma_caps=DmaDriverCaps.from_live_mesh0(),
            allow_strips=False,
        )

    concurrent = 1 if spec.concurrent else 0
    ring_id = ids.get("cp_o_buf", -1)
    db_id = ids.get("doorbell_buf", -1)
    st = MeshGraphOpStruct()
    st.kind = MG_OP_HIER_SOFTMAX_REDUCE
    st.dtype = MG_DTYPE_BF16
    st.in_buf[:] = [-1] * len(st.in_buf)
    st.out_buf[:] = [-1] * len(st.out_buf)
    st.in_buf[:6] = [
        ids["local_o"],
        ids["local_lse"],
        ids["peer_o"],
        ids["peer_lse"],
        ring_id,
        db_id,
    ]
    st.out_buf[:2] = [ids["out_o"], ids["out_lse"]]
    st.u[:7] = (
        spec.rows,
        spec.head_dim,
        spec.wire_mode,
        1 if spec.is_lse_base_on_e else 0,
        concurrent,
        cid,
        spec.cp_size,
    )
    if hasattr(lib, "mesh_graph_add_hier_softmax_reduce"):
        checked(
            lib.mesh_graph_add_hier_softmax_reduce(
                graph_handle,
                spec.rows,
                spec.head_dim,
                spec.wire_mode,
                1 if spec.is_lse_base_on_e else 0,
                concurrent,
                cid,
                spec.cp_size,
                ids["local_o"],
                ids["local_lse"],
                ids["peer_o"],
                ids["peer_lse"],
                ring_id,
                db_id,
                ids["out_o"],
                ids["out_lse"],
            ),
            "add_hier_softmax_reduce",
        )
    else:
        checked(lib.mesh_graph_add_op(graph_handle, C.byref(st)), "add_op")
    return NativeMetalHierSoftmax(spec, ids, st)


@dataclass(frozen=True)
class MetalFXLoweringResult:
    """Compiler lowering payload consumed directly by ``MetalGraphProgram``.

    Collects lowered Metal 4 ``/mesh0`` RDMA EP specs (``EP_RDMA_DISPATCH`` +
    ``EP_RDMA_COMBINE``), hierarchical CP online-softmax merge descriptors
    (``HIER_SOFTMAX_REDUCE``), and ``MTLSharedEvent`` ``gpu_nax || tb5_rdma``
    overlap edges into one graph-level lowering unit.
    """

    ep_specs: tuple[MetalGraphEpSpec, ...] = ()
    hier_softmax_specs: tuple[MetalHierSoftmaxDescriptor, ...] = ()
    shared_events: tuple[MetalSharedEventEdge, ...] = ()
    world_size: int = 1
    rank: int = 0
    comm_id: str = ""
    transport: str = METAL_EP_TRANSPORT
    wire_codec: str = "bf16"
    plan_digest: str = ""
    bundle_or_path: Mapping[str, Any] | str | pathlib.Path | None = None
    expected_file_sha256: str | None = None
    require_attestation: bool = False


def build_metal_fx_lowering_result(
    *,
    ep_plans: Sequence[Any] = (),
    hier_softmax_plans: Sequence[Any] = (),
    concurrent_groups: tuple[tuple[str, ...], ...] = (),
    topology=None,
    world_size: int = 1,
    rank: int = 0,
    comm_id: str = "",
    transport: str = METAL_EP_TRANSPORT,
    wire_codec: str | None = None,
    bundle_or_path: Mapping[str, Any] | str | pathlib.Path | None = None,
    expected_file_sha256: str | None = None,
    require_attestation: bool = False,
) -> MetalFXLoweringResult:
    """Lower solved EP and CP ``CompiledOpPlan``s into a ``MetalFXLoweringResult``."""
    ep_specs: list[MetalGraphEpSpec] = []
    hs_specs: list[MetalHierSoftmaxDescriptor] = []
    events: list[MetalSharedEventEdge] = []
    digests: list[str] = []

    for ep_item in ep_plans:
        if isinstance(ep_item, MetalGraphEpSpec):
            spec = ep_item
        else:
            spec = _metal_graph_ep_spec(ep_item, concurrent_groups, topology)
        ep_specs.append(spec)
        events.extend(spec.shared_events)
        digests.append(spec.plan_digest)

    for hs_item in hier_softmax_plans:
        if isinstance(hs_item, MetalHierSoftmaxDescriptor):
            hs = hs_item
        else:
            hs = emit_metal_hier_softmax_descriptor(
                hs_item,
                concurrent_groups=concurrent_groups,
                topology=topology,
            )
        hs_specs.append(hs)
        events.extend(hs.shared_events)
        digests.append(hs.plan_digest)

    eff_wire = wire_codec
    if eff_wire is None:
        if ep_specs:
            eff_wire = ep_specs[0].wire_codec
        elif hs_specs:
            eff_wire = hs_specs[0].wire_codec
        else:
            eff_wire = "bf16"

    return MetalFXLoweringResult(
        ep_specs=tuple(ep_specs),
        hier_softmax_specs=tuple(hs_specs),
        shared_events=tuple(events),
        world_size=world_size,
        rank=rank,
        comm_id=comm_id,
        transport=transport,
        wire_codec=eff_wire,
        plan_digest="|".join(d for d in digests if d),
        bundle_or_path=bundle_or_path,
        expected_file_sha256=expected_file_sha256,
        require_attestation=require_attestation,
    )


class MetalGraphProgram:
    """Single compiler-lowered Metal 4 executable over ``libmesh-graph.dylib``.

    Consumes a ``MetalFXLoweringResult`` containing ``EP_RDMA_DISPATCH``,
    ``EP_RDMA_COMBINE``, ``HIER_SOFTMAX_REDUCE``, and ``MTLSharedEvent``
    ``gpu_nax || tb5_rdma`` overlap descriptors, verifies attestation
    fail-closed before opening any Metal graph, compiles all ops into ONE
    ``mesh_graph_t`` handle, and executes directly on Apple Silicon Metal 4.
    """

    def __init__(
        self,
        lowering: MetalFXLoweringResult,
        *,
        lib_path: str | pathlib.Path | None = None,
        bundle_or_path: Mapping[str, Any] | str | pathlib.Path | None = None,
        expected_file_sha256: str | None = None,
        require_attestation: bool | None = None,
        attestation_world_size: int | None = None,
        rank_tokens: Sequence[int] | None = None,
        emit_local_experts: Callable[[int, dict[str, int]], None] | None = None,
        lib: C.CDLL | None = None,
    ) -> None:
        if not isinstance(lowering, MetalFXLoweringResult):
            raise MetalEpRdmaPlanError(
                "MetalGraphProgram requires a MetalFXLoweringResult, "
                f"got {type(lowering).__name__}"
            )
        if lowering.transport != METAL_EP_TRANSPORT:
            raise MetalEpRdmaPlanError(
                f"MetalGraphProgram requires transport={METAL_EP_TRANSPORT!r}, "
                f"refusing {lowering.transport!r}"
            )
        if not lowering.ep_specs and not lowering.hier_softmax_specs:
            raise MetalEpRdmaPlanError(
                "MetalFXLoweringResult must contain at least one EP or "
                "HIER_SOFTMAX_REDUCE op"
            )

        eff_bundle = (
            bundle_or_path
            if bundle_or_path is not None
            else lowering.bundle_or_path
        )
        eff_sha = (
            expected_file_sha256
            if expected_file_sha256 is not None
            else lowering.expected_file_sha256
        )
        eff_req = (
            lowering.require_attestation
            if require_attestation is None
            else bool(require_attestation)
        )

        self.attestation: dict[str, Any] | None = None
        if eff_bundle is not None:
            req_backend = METAL_EP_BACKEND if lowering.ep_specs else None
            self.attestation = verify_metal_bundle_attestation(
                eff_bundle,
                expected_file_sha256=eff_sha,
                transport=lowering.transport,
                world_size=attestation_world_size,
                wire_mode=lowering.wire_codec,
                require_ep_backend=req_backend,
            )
        elif eff_req:
            raise MetalEpRdmaPlanError(
                "MetalGraphProgram require_attestation=True requires a signed "
                "mesh_cluster_plan_bundle_v1 bundle"
            )

        wm_int = WIRE_MODE_MAP.get(lowering.wire_codec)
        if wm_int is None:
            raise MetalEpRdmaPlanError(
                f"Unsupported wire_codec={lowering.wire_codec!r} for MetalGraphProgram"
            )

        self.lowering = lowering
        self._lib = lib if lib is not None else load_metal_graph_lib(lib_path)
        self._handle = self._lib.mesh_graph_create(
            int(lowering.world_size),
            int(lowering.rank),
            lowering.comm_id.encode("utf-8"),
            int(wm_int),
        )
        if not self._handle:
            raise MetalEpRdmaPlanError("mesh_graph_create failed")

        self.ep_bindings: list[NativeMetalEp] = []
        self.hier_softmax_bindings: list[NativeMetalHierSoftmax] = []
        self._buffer_meta: dict[str, tuple[int, tuple[int, ...], torch.dtype]] = {}
        self._output_names: list[str] = []

        try:
            for idx, ep_spec in enumerate(lowering.ep_specs):
                native_ep = lower_metal_ep_rdma_plan_to_graph(
                    self._handle,
                    ep_spec,
                    wire_codec=ep_spec.wire_codec,
                    rank_tokens=rank_tokens,
                    emit_local_experts=emit_local_experts,
                    lib=self._lib,
                )
                self.ep_bindings.append(native_ep)
                pfx = "" if len(lowering.ep_specs) == 1 else f"ep{idx}."
                m_tok = ep_spec.max_tokens
                hid = ep_spec.hidden_dim
                tk = ep_spec.topk
                for nm, sh, dt in (
                    ("a1q", (m_tok, hid), torch.bfloat16),
                    ("dispatched_a1q", (m_tok, hid), torch.bfloat16),
                    ("topk_weights", (m_tok, tk), torch.float32),
                    ("dispatched_topk_weights", (m_tok, tk), torch.float32),
                    ("topk_ids", (m_tok, tk), torch.int64),
                    ("dispatched_topk_ids", (m_tok, tk), torch.int64),
                    ("partial_out", (m_tok, hid), torch.bfloat16),
                    ("combined_out", (m_tok, hid), torch.bfloat16),
                ):
                    self._buffer_meta[f"{pfx}{nm}"] = (
                        native_ep.buffers[nm],
                        sh,
                        dt,
                    )
                self._output_names.extend(
                    [
                        f"{pfx}dispatched_a1q",
                        f"{pfx}dispatched_topk_weights",
                        f"{pfx}dispatched_topk_ids",
                        f"{pfx}combined_out",
                    ]
                )

            for idx, hs_spec in enumerate(lowering.hier_softmax_specs):
                native_hs = lower_metal_hier_softmax_to_graph(
                    self._handle,
                    hs_spec,
                    world_size=lowering.world_size,
                    lib=self._lib,
                )
                self.hier_softmax_bindings.append(native_hs)
                pfx = "" if len(lowering.hier_softmax_specs) == 1 else f"cp{idx}."
                r_cnt = hs_spec.rows
                hd = hs_spec.head_dim
                peer_dt = (
                    torch.bfloat16
                    if hs_spec.wire_codec == "bf16"
                    else torch.uint8
                )
                peer_sh = (
                    (r_cnt, hd)
                    if hs_spec.wire_codec == "bf16"
                    else (r_cnt * hs_spec.peer_row_bytes,)
                )
                for nm, sh, dt in (
                    ("local_o", (r_cnt, hd), torch.bfloat16),
                    ("local_lse", (r_cnt,), torch.float32),
                    ("peer_o", peer_sh, peer_dt),
                    ("peer_lse", (r_cnt,), torch.float32),
                    ("out_o", (r_cnt, hd), torch.bfloat16),
                    ("out_lse", (r_cnt,), torch.float32),
                ):
                    self._buffer_meta[f"{pfx}{nm}"] = (
                        native_hs.buffers[nm],
                        sh,
                        dt,
                    )
                self._output_names.extend([f"{pfx}out_o", f"{pfx}out_lse"])

            rc = self._lib.mesh_graph_compile(self._handle)
            if rc != 0:
                raise MetalEpRdmaPlanError(f"mesh_graph_compile failed with rc={rc}")
        except Exception:
            self.close()
            raise

    @property
    def handle(self) -> int:
        return int(self._handle)

    @property
    def buffer_names(self) -> tuple[str, ...]:
        return tuple(self._buffer_meta.keys())

    def tensor(self, name: str) -> torch.Tensor:
        """Zero-copy ``torch.Tensor`` view over a shared Metal 4 graph buffer."""
        if not self._handle:
            raise MetalEpRdmaPlanError("MetalGraphProgram has been closed")
        if name not in self._buffer_meta:
            raise KeyError(
                f"Unknown buffer {name!r}; available={sorted(self._buffer_meta)}"
            )
        buf_id, shape, dtype = self._buffer_meta[name]
        ptr = self._lib.mesh_graph_buffer_ptr(self._handle, buf_id)
        if not ptr:
            raise MetalEpRdmaPlanError(
                f"mesh_graph_buffer_ptr returned NULL for {name!r} (id={buf_id})"
            )
        nbytes = math.prod(shape) * dtype.itemsize
        raw = (C.c_byte * nbytes).from_address(ptr)
        return torch.frombuffer(raw, dtype=dtype, count=math.prod(shape)).reshape(shape)

    def run(self, n_steps: int = 1, warm_steps: int = 0) -> tuple[float, float]:
        """Run the compiled Metal 4 graph via ``mesh_graph_run``.

        Returns ``(steady_ms_per_step, total_wall_ms)``.
        """
        if not self._handle:
            raise MetalEpRdmaPlanError("MetalGraphProgram has been closed")
        wall = C.c_double(0.0)
        steady_ms = float(
            self._lib.mesh_graph_run(
                self._handle,
                int(n_steps),
                int(warm_steps),
                None,
                0,
                C.byref(wall),
            )
        )
        return steady_ms, float(wall.value)

    def submit_step(self, step_idx: int = 0) -> int:
        if not self._handle:
            raise MetalEpRdmaPlanError("MetalGraphProgram has been closed")
        cb = int(self._lib.mesh_graph_submit_step(self._handle, int(step_idx)))
        if not cb:
            raise MetalEpRdmaPlanError("mesh_graph_submit_step returned NULL")
        return cb

    def wait_step(self, cb_handle: int) -> None:
        self._lib.mesh_graph_wait_step(C.c_void_p(cb_handle))

    def execute(
        self,
        inputs: Mapping[str, torch.Tensor] | None = None,
        *,
        n_steps: int = 1,
        warm_steps: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Populate inputs, run the compiled Metal 4 graph, and return output views."""
        if inputs is not None:
            for name, src in inputs.items():
                dst = self.tensor(name)
                if src.dtype == dst.dtype and tuple(src.shape) == tuple(dst.shape):
                    dst.copy_(src)
                elif dst.dtype == torch.uint8:
                    raw = src.contiguous().view(torch.uint8).reshape(-1)
                    if int(raw.numel()) > int(dst.numel()):
                        raise MetalEpRdmaPlanError(
                            f"Input {name!r} byte length {int(raw.numel())} > "
                            f"buffer capacity {int(dst.numel())}"
                        )
                    dst[: int(raw.numel())].copy_(raw)
                else:
                    dst.copy_(src.to(dst.dtype).reshape(dst.shape))
        self.run(n_steps=n_steps, warm_steps=warm_steps)
        return {name: self.tensor(name) for name in self._output_names}

    def stats(self) -> dict[str, int]:
        if not self._handle:
            raise MetalEpRdmaPlanError("MetalGraphProgram has been closed")
        n_ops = C.c_uint32(0)
        n_waves = C.c_uint32(0)
        n_i8 = C.c_uint32(0)
        conc = int(
            self._lib.mesh_graph_stats(
                self._handle,
                C.byref(n_ops),
                C.byref(n_waves),
                C.byref(n_i8),
            )
        )
        return {
            "ops": int(n_ops.value),
            "waves": int(n_waves.value),
            "fused_i8": int(n_i8.value),
            "concurrent": conc,
        }

    def close(self) -> None:
        if getattr(self, "_handle", 0):
            self._lib.mesh_graph_destroy(self._handle)
            self._handle = 0

    def __enter__(self) -> MetalGraphProgram:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


@dataclass(frozen=True)
class BucketedMetalPlan(graph_solver.BucketedIRSolution):
    ep_lowerings: dict[str, dict[str, MetalGraphEpSpec]]


def compile_bucketed_metal_plan(
    graph,
    mesh,
    regimes,
    *,
    vram_budget_bytes=None,
    capabilities=None,
    quality_contract=None,
    resident_ep_axes=None,
) -> BucketedMetalPlan:
    """Realize each solver-selected Metal EP node at its bucket's token extent."""
    regimes = tuple(regimes)
    solution = graph_solver.solve_bucketed_ir_graph(
        graph,
        mesh,
        regimes,
        vram_budget_bytes=(
            mesh.vram_bytes_per_rank if vram_budget_bytes is None else vram_budget_bytes
        ),
        capabilities=capabilities or RuntimeCapabilityMatrix(allow_metal_rdma_ep=True),
        quality_contract=quality_contract,
        resident_ep_axes=resident_ep_axes,
    )
    specs = {}
    for regime in regimes:
        solved = solution.buckets[regime.name]
        specs[regime.name] = bucket = {}
        for node in solved.lowered_graph.nodes:
            if node.attrs.get("ep_backend") != METAL_EP_BACKEND:
                continue
            ep = node.attrs["ep_axes"]
            outer = tuple(a for a in node.attrs["dp_axes"] if a not in ep)
            rows = math.ceil(regime.batch_seqs * mesh.max_share_for_axes(outer))
            width = math.prod(
                graph_solver._extent(d, regime, node.attrs)
                for d in node.in_types[0].shape[1:]
            )
            plan = build_metal_ep_rdma_compiled_plan(
                max_tokens=rows * regime.query_tokens_per_seq,
                hidden_dim=width,
                topk=node.top_k,
                ep_size=mesh.group_size(ep),
                wire_codec=node.wire_codec,
            )
            groups = tuple(g for g in solved.concurrent_groups if node.name in g)
            bucket[node.name] = _metal_graph_ep_spec(plan, groups, mesh.topology)
    return BucketedMetalPlan(**vars(solution), ep_lowerings=specs)


def _torch_to_mg_dtype(dt: torch.dtype) -> int:
    return _torch_to_mg_dtype_canonical(dt, strict=True)


@dataclass
class _TensorVal:
    name: str
    shape: tuple[int, ...]
    mg_dtype: int
    nbytes: int
    buf_id: int = -1
    is_persistent: bool = False  # weight, state, input, output, or view of persistent
    alias_of: str | None = None
    alias_byte_off: int = 0


@dataclass
class _FusedOp:
    kind: int
    mg_dtype: int
    inputs: list[str | None]
    outputs: list[str | None]
    u: list[int] = field(default_factory=lambda: [0] * 8)
    f: list[float] = field(default_factory=lambda: [0.0] * 4)
    crossing_spec: tuple[int, int, int, int] | None = None  # (n_elems, esize, wire_mode, is_argmax)


@dataclass
class FXCompileStats:
    fx_nodes: int
    fused_ops: int
    crossings: int
    arena_bytes: int
    weight_bytes: int
    wire_mode: str
    transient_buffers: int = 0
    transient_raw_bytes: int = 0
    ir_passes: tuple[str, ...] = ()
    page_table_bytes: int = 0
    page_table_pages: int = 0
    page_table_reuse_ratio: float = 1.0
    ring_weight_count: int = 0
    crossing_alloc_pages: int = 0
    crossing_raw_pages: int = 0
    shared_page_table: bool = False
    page_table_base_bytes: int = 0
    secondary_scratch_bytes: int = 0
    recurrent_codec_certificate: dict[str, Any] | None = None
    lowering_backend: str = "msl"
    air_capability_key: str = ""
    air_kernels_compiled: int = 0
    air_ops_covered: int = 0
    air_compile_ms: float = 0.0
    est_exposed_comm_us: float = 0.0
    fabric_relay_edges: int = 0
    crossing_dma_entries: int = 0
    page_table_is_mesh0: bool = False
    graph_lowering_plan_summary: dict[str, Any] | None = None


def _resolve_metal_interconnect_fabric(
    world_size: int,
    fabric: Any = None,
    participants: Sequence[Any] | None = None,
) -> tuple[Any, tuple[Any, ...]]:
    """Resolve live ``InterconnectFabric`` (from ``mesh-stat --json``) + participant placements."""
    from .tile_monoid_ir import InterconnectFabric, Placement, build_tb5_fabric

    ws = max(1, int(world_size))
    if ws <= 1:
        return None, ()
    eff_fab = fabric
    if eff_fab is None:
        import shutil
        import subprocess

        repo_root = pathlib.Path(__file__).resolve().parents[2]
        stat_candidates = [
            shutil.which("mesh-stat"),
            str(repo_root / "rdma" / ".build" / "mesh-stat"),
            str(repo_root / "rdma" / "mesh-stat"),
            str(pathlib.Path.home() / "mesh" / "bin" / "mesh-stat"),
            "/usr/local/bin/mesh-stat",
        ]
        stat_bin = next((c for c in stat_candidates if c and pathlib.Path(c).exists()), None)
        if stat_bin is not None:
            try:
                proc = subprocess.run([stat_bin], capture_output=True, text=True, timeout=2.0)
                if proc.returncode == 0 and proc.stdout.strip():
                    stat_json = json.loads(proc.stdout)
                    if stat_json.get("up"):
                        eff_fab = InterconnectFabric.from_mesh_stat(stat_json)
            except Exception:
                eff_fab = None
    if eff_fab is None:
        from .hardware_model import DmaDriverCaps

        live_caps = DmaDriverCaps.from_live_mesh0()
        edges = [
            (a, b, 4.74, float(live_caps.hop_alpha_us))
            for a in range(ws)
            for b in range(ws)
            if a != b
        ]
        eff_fab = build_tb5_fabric(edges, fabric_id=f"mesh0_default_ws{ws}")

    if participants is not None:
        eff_parts = tuple(participants)
    else:
        nodes = sorted({lk.src_node for lk in eff_fab.links} | {lk.dst_node for lk in eff_fab.links})
        if len(nodes) > ws:
            deg = {n: sum(1 for lk in eff_fab.links if lk.src_node == n) for n in nodes}
            nodes = sorted(sorted(nodes, key=lambda n: (-deg[n], n))[:ws])
        eff_parts = tuple(Placement(int(n), 0, f"node_{n}") for n in nodes[:ws])
    return eff_fab, eff_parts


def _schedule_mesh_ir_fabric_collectives(
    ir_graph: MeshIRGraph,
    world_size: int,
    *,
    fabric: Any = None,
    participants: Sequence[Any] | None = None,
) -> tuple[list[dict[str, Any]], float, int]:
    """Run unified ``InterconnectFabric`` max-flow + cut-through scheduling across every multi-node collective in ``ir_graph``."""
    if int(world_size) <= 1:
        return [], 0.0, 0
    from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL
    from .metal_ep_rdma import schedule_metal_fabric_transfers
    from .tile_monoid_ir import (
        CoflowNodeSpec,
        pass_decompose_hierarchical_collective,
        solve_coflow_and_dependent_flows,
    )

    eff_fab, eff_parts = _resolve_metal_interconnect_fabric(world_size, fabric=fabric, participants=participants)
    if eff_fab is None or len(eff_parts) <= 1:
        return [], 0.0, 0
    eff_node_fab = _resolve_node_arch_safe(ir_graph.metadata.get("node_arch"), "m5_ultra")
    eff_caps_fab = getattr(eff_fab, "dma_caps", None) or DmaDriverCaps.from_live_mesh0()
    ir_graph.metadata["resolved_fabric"] = eff_fab
    ir_graph.metadata["fabric_participants"] = eff_parts
    _cg_fab = _cluster_graph_from_interconnect_fabric(eff_fab, eff_parts, eff_node_fab)
    if _cg_fab is not None:
        ir_graph.metadata["cluster_graph"] = _cg_fab
    part_node_ids = {p.node_id for p in eff_parts}
    schedules: list[dict[str, Any]] = []
    total_exposed_us = 0.0
    total_relay_edges = 0
    _COLL_KINDS = {
        MG_OP_ALLREDUCE,
        MG_OP_CROSSING_SUM_NORM,
        MG_OP_CROSSING_SUM_SCONV,
        MG_OP_HIER_SOFTMAX_REDUCE,
        MG_OP_VOCAB_ARGMAX,
        MG_OP_LINEAR_PUBLISH,
        MG_OP_WCODEC_LINEAR_PUBLISH,
        MG_OP_MOE_GROUPED_WCODEC_PUBLISH,
        MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
    }
    _FLOW_KINDS = _COLL_KINDS | {
        MG_OP_EP_RDMA_DISPATCH,
        MG_OP_EP_RDMA_COMBINE,
        MG_OP_WEIGHT_RING_FETCH,
    }
    _bf16_flops_s = max(
        1e12,
        float(eff_node_fab.mma_tflops(HwOperand.BF16) or eff_node_fab.alu_f32_tflops) * 1e12,
    )
    # Compute joint compute+comm wave graph & predecessor edges for global coflow vs. dependent-flow solving
    _vals = ir_graph.values
    def _root_of(nm: str) -> str:
        cur = nm
        seen: set[str] = set()
        while cur in _vals and _vals[cur].alias_of is not None and cur not in seen:
            seen.add(cur)
            cur = _vals[cur].alias_of
        return cur
    _val_prod_w: dict[str, int] = {}
    _val_prod_flow: dict[str, int] = {}
    _op_wave: list[int] = [0] * len(ir_graph.nodes)
    _op_flow_preds: dict[int, set[int]] = {}
    _op_comp_before: dict[int, float] = {}
    for oi, nd in enumerate(ir_graph.nodes):
        w = 0
        fpreds: set[int] = set()
        cb_us = 0.0
        for inp in nd.inputs:
            if inp is None:
                continue
            rt = _root_of(inp)
            if rt in _val_prod_w:
                w = max(w, _val_prod_w[rt] + 1)
            if rt in _val_prod_flow:
                fpreds.add(_val_prod_flow[rt])
        _op_wave[oi] = w
        _op_flow_preds[oi] = fpreds
        # Approximate preceding compute duration (GEMM FLOPs) for DAG critical-path slack
        if nd.kind in _FLOW_KINDS:
            cb_us = 0.0
            for inp in nd.inputs:
                if inp is None:
                    continue
                tv_i = _vals.get(inp)
                if tv_i is not None and len(tv_i.shape) >= 2:
                    m_i = max(1, math.prod(int(d) for d in tv_i.shape[:-1]))
                    n_i = max(1, int(tv_i.shape[-1]))
                    cb_us = max(cb_us, (2.0 * m_i * n_i * n_i) / _bf16_flops_s * 1e6)
            _op_comp_before[oi] = cb_us
        for out_nm in nd.outputs:
            if out_nm is None:
                continue
            rt = _root_of(out_nm)
            _val_prod_w[rt] = max(_val_prod_w.get(rt, -1), w)
            if nd.kind in _FLOW_KINDS:
                _val_prod_flow[rt] = oi
            elif fpreds:
                _val_prod_flow[rt] = max(fpreds)

    flow_specs: list[CoflowNodeSpec] = []
    for op_idx, op in enumerate(ir_graph.nodes):
        if op.kind in _FLOW_KINDS:
            if op.kind == MG_OP_WEIGHT_RING_FETCH:
                rt = op.attrs.get("ring_transfer")
                wb = int(rt.nbytes) if rt is not None else (
                    int(_vals[op.outputs[0]].nbytes) if (op.outputs and op.outputs[0] in _vals) else 65536
                )
                flow_specs.append(
                    CoflowNodeSpec(
                        op_idx=op_idx,
                        wave=_op_wave[op_idx],
                        kind="ring_weight",
                        rows=1,
                        cols=wb // 2,
                        wire_bytes=wb,
                        wire_ratio=1.0,
                        peer_mask=0,
                        compute_us_before=0.0,
                        compute_us_after=0.0,
                        dep_pred_ops=tuple(sorted(_op_flow_preds.get(op_idx, ()))),
                        is_prefetch=True,
                        can_stream_rows=False,
                        is_packed_wire=False,
                    )
                )
            elif op.kind in (MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE):
                rows_e = max(1, int(op.u[1]))
                cols_e = max(1, int(op.u[2]))
                wm_e = int(op.u[4])
                wr_e = 0.5625 if wm_e == MG_WIRE_NVFP4_PK else (0.8125 if wm_e == MG_WIRE_HAD6_PK else 2.0)
                flow_specs.append(
                    CoflowNodeSpec(
                        op_idx=op_idx,
                        wave=_op_wave[op_idx],
                        kind="ep",
                        rows=rows_e,
                        cols=cols_e,
                        wire_bytes=int(rows_e * cols_e * wr_e),
                        wire_ratio=wr_e,
                        peer_mask=int(op.attrs.get("crossing_peer_mask", 0)),
                        compute_us_before=_op_comp_before.get(op_idx, 0.0),
                        compute_us_after=0.0,
                        dep_pred_ops=tuple(sorted(_op_flow_preds.get(op_idx, ()))),
                        is_prefetch=False,
                        can_stream_rows=False,
                        is_packed_wire=wm_e in (MG_WIRE_HAD8, MG_WIRE_HAD8_GATHER, MG_WIRE_HAD6_PK, MG_WIRE_NVFP4_PK),
                    )
                )
            else:
                if op.kind == MG_OP_HIER_SOFTMAX_REDUCE:
                    rows_c = max(1, int(op.u[0]))
                    cols_c = max(1, int(op.u[1]))
                elif op.kind == MG_OP_VOCAB_ARGMAX:
                    rows_c = max(1, int(op.u[0]))
                    cols_c = 4
                elif op.kind in (MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC_PUBLISH):
                    rows_c = max(1, int(op.u[0]))
                    cols_c = max(1, int(op.u[1]))
                else:
                    rows_c = max(1, int(op.u[1]))
                    cols_c = max(1, int(op.u[2]))
                if op.crossing_spec is not None:
                    n_el_c, esz_c, raw_wm_c, is_arg_c = op.crossing_spec
                    wm_c = _resolve_effective_wire_mode(
                        int(raw_wm_c),
                        int(n_el_c),
                        int(esz_c),
                        int(is_arg_c),
                        page_bytes=int(eff_caps_fab.page_bytes),
                    )
                else:
                    wm_c = MG_WIRE_GATHER
                wr_c, is_pk_c = _wire_mode_ratio_and_packed(wm_c)
                flow_specs.append(
                    CoflowNodeSpec(
                        op_idx=op_idx,
                        wave=_op_wave[op_idx],
                        kind="cp_softmax" if op.kind == MG_OP_HIER_SOFTMAX_REDUCE else (
                            "argmax" if op.kind == MG_OP_VOCAB_ARGMAX else "allreduce"
                        ),
                        rows=rows_c,
                        cols=cols_c,
                        wire_bytes=int(rows_c * cols_c * wr_c),
                        wire_ratio=wr_c,
                        peer_mask=int(op.attrs.get("crossing_peer_mask", 0)),
                        compute_us_before=_op_comp_before.get(op_idx, 0.0),
                        compute_us_after=0.0,
                        dep_pred_ops=tuple(sorted(_op_flow_preds.get(op_idx, ()))),
                        is_prefetch=False,
                        can_stream_rows=(op.kind == MG_OP_ALLREDUCE),
                        is_packed_wire=is_pk_c,
                    )
                )

    cf_plan = solve_coflow_and_dependent_flows(
        flow_specs,
        eff_fab,
        eff_parts,
        world_size=int(world_size),
        dma_caps=eff_caps_fab,
        node=eff_node_fab,
    )
    ir_graph.metadata["coflow_schedule_plan"] = cf_plan
    _cf_by_id = {cf.coflow_id: cf for cf in cf_plan.coflows}
    for oi, cf_id in cf_plan.op_to_coflow:
        cf = _cf_by_id[cf_id]
        nd_cf = ir_graph.nodes[oi]
        nd_cf.attrs["coflow_id"] = int(cf.coflow_id)
        nd_cf.attrs["coflow_priority"] = int(cf.priority)
        nd_cf.attrs["coflow_pacing_bulk8"] = int(cf.pacing_bulk8_cap)
        if cf.recommended_chunks > 1:
            nd_cf.attrs["dependent_flow_chunks"] = int(cf.recommended_chunks)

    for op_idx, op in enumerate(ir_graph.nodes):
        if op.kind not in _COLL_KINDS:
            continue
        if op.kind == MG_OP_HIER_SOFTMAX_REDUCE:
            rows = max(1, int(op.u[0]))
            cols = max(1, int(op.u[1]))
            alg = ALG_C1_LIFTED
            monoid = "online_softmax"
            aux_bpr = 8
        elif op.kind == MG_OP_VOCAB_ARGMAX:
            rows = max(1, int(op.u[0]))
            cols = 4
            alg = ALG_C0_COMM
            monoid = "max"
            aux_bpr = 0
        elif op.kind in (MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC_PUBLISH):
            rows = max(1, int(op.u[0]))
            cols = max(1, int(op.u[1]))
            alg = int(op.attrs.get("alg_class", ALG_C0_COMM))
            monoid = "add"
            aux_bpr = 0
        else:
            rows = max(1, int(op.u[1]))
            cols = max(1, int(op.u[2]))
            alg = int(op.attrs.get("alg_class", ALG_C0_COMM))
            monoid = "online_softmax" if alg == ALG_C1_LIFTED else ("affine_scan" if alg == ALG_C2_INTERVAL else "add")
            aux_bpr = 8 if alg == ALG_C1_LIFTED else 0
        edges = pass_decompose_hierarchical_collective(
            f"metal_op{op_idx}",
            eff_parts,
            num_rows=rows,
            row_elems=cols,
            monoid_kind=monoid,
            alg_class=alg,
            fabric=eff_fab,
            aux_bytes_per_row=aux_bpr,
            broadcast_result=True,
            dma_caps=eff_caps_fab,
        )
        msched = schedule_metal_fabric_transfers(edges, eff_fab, world_size=int(world_size))
        relay_cnt = sum(1 for e in edges if e.src.node_id not in part_node_ids or e.dst.node_id not in part_node_ids)
        total_exposed_us += float(msched.est_exposed_comm_us)
        total_relay_edges += relay_cnt
        rec = {
            "op_idx": op_idx,
            "op_kind": int(op.kind),
            "rows": rows,
            "cols": cols,
            "alg_class": alg,
            "fabric_id": eff_fab.fabric_id,
            "relay_edges": relay_cnt,
            "stream_edges": sum(1 for e in edges if e.stream_depends_on),
            "metal_schedule": msched,
        }
        op.attrs["fabric_collective_schedule"] = msched
        schedules.append(rec)
    ir_graph.metadata["fabric_collective_schedules"] = schedules
    return schedules, round(total_exposed_us, 3), total_relay_edges


class CompiledFXMetal:
    """Handle to a torch.export FX graph lowered into ONE pre-encoded native Metal command buffer."""

    def __init__(
        self,
        lib: C.CDLL,
        handle: int,
        state_meta: dict[str, tuple[int, tuple[int, ...], torch.dtype]],
        output_meta: list[tuple[str, int, tuple[int, ...], torch.dtype]],
        kept_weights: list[torch.Tensor],
        stats: FXCompileStats,
        horiz_packed_meta: dict[tuple[str, ...], tuple[int, int, int]] | None = None,
        page_table_plan: UnifiedPageTablePlan | None = None,
        fabric_collective_schedules: tuple[dict[str, Any], ...] = (),
        coflow_schedule_plan: Any = None,
        graph_lowering_plan: Any = None,
        solved_tile_graph: Any = None,
    ):
        self._lib = lib
        self._handle = handle
        self._state_meta = state_meta
        self._output_meta = output_meta
        self._kept_weights = kept_weights  # keep zero-copy borrowed tensors alive
        self.stats = stats
        self._horiz_packed_meta = horiz_packed_meta or {}
        self.page_table_plan = page_table_plan
        self.fabric_collective_schedules = tuple(fabric_collective_schedules)
        self.coflow_schedule_plan = coflow_schedule_plan
        self.graph_lowering_plan = graph_lowering_plan
        self.solved_tile_graph = solved_tile_graph

    def state_view(self, name: str) -> torch.Tensor:
        """Access-by-view: zero-copy torch.Tensor view directly over the shared Metal state buffer."""
        buf_id, shape, dtype = self._state_meta[name]
        ptr = self._lib.mesh_graph_buffer_ptr(self._handle, buf_id)
        nbytes = math.prod(shape) * dtype.itemsize
        raw = (C.c_byte * nbytes).from_address(ptr)
        return torch.frombuffer(raw, dtype=dtype, count=math.prod(shape)).reshape(shape)

    def expose_output_as_state(self, out_idx: int, alias_name: str) -> None:
        """Expose persistent output buffer `out_idx` in `_state_meta` for zero-copy `shared_buffers` chaining."""
        _, bid, shape, dt = self._output_meta[out_idx]
        self._state_meta[alias_name] = (bid, shape, dt)

    def output_views(self) -> list[torch.Tensor]:
        out = []
        for _, buf_id, shape, dtype in self._output_meta:
            ptr = self._lib.mesh_graph_buffer_ptr(self._handle, buf_id)
            nbytes = math.prod(shape) * dtype.itemsize
            raw = (C.c_byte * nbytes).from_address(ptr)
            out.append(torch.frombuffer(raw, dtype=dtype, count=math.prod(shape)).reshape(shape))
        return out

    def run(self, n_steps: int = 1, warm_steps: int = 0, out_tok_stride: int = 0) -> tuple[float, float, list[int]]:
        """Execute `n_steps` full forward passes in pure C++/Metal (1 CB/step, 0 Python dispatch per op/token).
        Returns (steady_ms_per_step, total_wall_ms, generated_tokens)."""
        wall = C.c_double(0.0)
        tok_arr = None
        tok_ptr = None
        if out_tok_stride > 0:
            tok_arr = (C.c_int32 * (n_steps * out_tok_stride))()
            tok_ptr = tok_arr
        steady_ms = float(
            self._lib.mesh_graph_run(
                self._handle, int(n_steps), int(warm_steps), tok_ptr, int(out_tok_stride), C.byref(wall)
            )
        )
        toks = [int(tok_arr[i]) for i in range(n_steps * out_tok_stride)] if tok_arr is not None else []
        return steady_ms, float(wall.value), toks

    def submit_step(self, step_idx: int = 0) -> int:
        """Non-blocking single-CB commit (returns opaque CB handle for wait_step)."""
        return int(self._lib.mesh_graph_submit_step(self._handle, int(step_idx)))

    def wait_step(self, cb_handle: int):
        """Wait for a submitted CB handle to complete."""
        self._lib.mesh_graph_wait_step(C.c_void_p(cb_handle))

    def barrier(self):
        self._lib.mesh_graph_barrier(self._handle)

    def close(self):
        if self._handle:
            self._lib.mesh_graph_destroy(self._handle)
            self._handle = 0

    def __del__(self):
        self.close()


def _lower_fx_to_ir_internal(
    exported_program,
    *,
    world_size: int = 1,
    rank: int = 0,
    wm_int: int = MG_WIRE_AUTO,
    max_decode_steps: int = 128,
    shared_buffers: dict[str, tuple[CompiledFXMetal, str]] | None = None,
    weight_loader: Any | None = None,
    lib: C.CDLL | None = None,
    handle: int = 0,
    hardware: str = "m5_ultra",
    node_arch: Any = None,
    enable_ir_passes: bool = True,
    enable_auto_residual_carry: bool = False,
    kv_policy: MixedKVPolicy | None = None,
    min_snr_db: float = 28.0,
    allow_air_casts: bool = True,
    coded_ir: Any = None,
) -> tuple[
    MeshIRGraph,
    list[fx.Node],
    dict[str, str],
    dict[str, tuple[int, tuple[int, ...], torch.dtype]],
    list[torch.Tensor],
    int,
    int,
]:
    gm: fx.GraphModule = exported_program.graph_module
    sig = exported_program.graph_signature
    sd = exported_program.state_dict
    consts = exported_program.constants

    input_kind_by_node: dict[str, tuple[InputKind, str]] = {}
    for spec in sig.input_specs:
        input_kind_by_node[spec.arg.name] = (spec.kind, spec.target or spec.arg.name)

    vals: dict[str, IRValue] = {}
    weight_tensors: dict[str, torch.Tensor] = {}
    state_meta: dict[str, tuple[int, tuple[int, ...], torch.dtype]] = {}
    kept_weights: list[torch.Tensor] = []
    weight_bytes = 0

    # 0. General AOT Horizontal Linear Fusion pre-scan (M == 1 BF16 sibling linears sharing identical input x).
    #    Packs each consistent weight tuple into ONE contiguous MG_BUF_WEIGHT (1.0x RAM, works with streaming
    #    weight_loader) and exposes each original weight target as a zero-copy MG_BUF_VIEW for shared_buffers!
    #    When `shared_buffers` is provided, reuses any already-packed W_cat from parent CompiledFXMetal zero-copy!
    nodes = list(gm.graph.nodes)
    # Identify any placeholder mutated in-place by mesh::opt_adamw_step so it is NEVER
    # horizontally packed or borrowed read-only, and is always allocated as MG_BUF_STATE.
    adamw_mutated_placeholders: set[str] = set()
    for n in nodes:
        if _is_op(n, "mesh::opt_adamw_step"):
            for arg_idx in (0, 2, 3):
                if arg_idx < len(n.args) and isinstance(n.args[arg_idx], fx.Node):
                    cur = n.args[arg_idx]
                    while cur.op != "placeholder" and cur.args and isinstance(cur.args[0], fx.Node) and _is_op(
                        cur, "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::contiguous"
                    ):
                        cur = cur.args[0]
                    if cur.op == "placeholder":
                        adamw_mutated_placeholders.add(cur.name)

    horiz_first_node: dict[fx.Node, tuple[str, list[fx.Node], int]] = {}  # first_lin -> (w_cat_name, [lin_nodes], K)
    horiz_packed_group: dict[str, tuple[str, int]] = {}  # param_target -> (w_cat_name, byte_offset)
    horiz_wcat_members: dict[str, list[tuple[str, int, int]]] = {}  # w_cat_name -> [(target, n_rows, byte_off)]
    horiz_packed_meta: dict[tuple[str, ...], tuple[int, int, int]] = {}  # ctup -> (wcat_bid, tot_N, K)
    if True:
        ph_by_name = {n.name: n for n in nodes if n.op == "placeholder"}
        cands_by_x: dict[fx.Node, list[tuple[fx.Node, str, int, int]]] = {}
        for n in nodes:
            if not _is_linear_op(n) or _linear_bias(n) is not None:
                continue
            x_n, w_n = _linear_args(n)
            if not (isinstance(x_n, fx.Node) and isinstance(w_n, fx.Node) and w_n.op == "placeholder"):
                continue
            if w_n.name not in input_kind_by_node or w_n.name in adamw_mutated_placeholders:
                continue
            wk, wt = input_kind_by_node[w_n.name]
            if wk not in (InputKind.PARAMETER, InputKind.CONSTANT_TENSOR):
                continue
            # Exclude linears that fuse into crossings or GeGLU/SwiGLU
            u1 = _single_user_chain(n)
            if u1 is not None and (
                _is_op(u1, "mesh::all_reduce_sum", "c10d_functional::all_reduce")
                or _is_gelu_op(u1)
                or _is_silu_op(u1)
            ):
                continue
            y_sh, y_dt = _node_shape_dtype(n)
            w_sh, w_dt = _node_shape_dtype(w_n)
            if y_dt != MG_DTYPE_BF16 or w_dt != MG_DTYPE_BF16 or len(w_sh) != 2:
                continue
            M = math.prod(y_sh[:-1]) if len(y_sh) > 1 else 1
            if M != 1:
                continue
            cands_by_x.setdefault(x_n, []).append((n, wt, int(w_sh[0]), int(w_sh[1])))

        # Partition weights by exact co-occurrence equivalence class so looped layers
        # (where pass 0 shares x_q==x_k==x_v across 6 linears, while pass 1/2 shares x_q across 4 linears)
        # still fuse the invariant subset (e.g. wq_du, wr_du, gate_attn, attn_sink_proj) across ALL passes!
        wt_use_xs: dict[str, set[fx.Node]] = {}
        wt_K: dict[str, int] = {}
        for x_n, grp in cands_by_x.items():
            for _, wt, _, k_in in grp:
                wt_use_xs.setdefault(wt, set()).add(x_n)
                wt_K[wt] = k_in
        sig_to_wts: dict[tuple[frozenset[fx.Node], int], list[str]] = {}
        for wt, xs in wt_use_xs.items():
            sig_to_wts.setdefault((frozenset(xs), wt_K[wt]), []).append(wt)
        wt_to_class: dict[str, tuple[str, ...]] = {}
        for (_, _), wts in sig_to_wts.items():
            if len(wts) < 2:
                continue
            ctup = tuple(wts)
            for wt in ctup:
                wt_to_class[wt] = ctup

        wcat_name_by_tup: dict[tuple[str, ...], str] = {}
        wcat_import_src: dict[str, tuple[CompiledFXMetal, int]] = {}
        for x_n, grp in cands_by_x.items():
            by_cls: dict[tuple[str, ...], list[tuple[fx.Node, str, int, int]]] = {}
            for item in grp:
                ctup = wt_to_class.get(item[1])
                if ctup is not None:
                    by_cls.setdefault(ctup, []).append(item)
            for ctup, sub_grp in by_cls.items():
                if len(sub_grp) != len(ctup):
                    continue
                # Preserve canonical order of ctup so W_cat matches across all occurrences
                by_wt = {it[1]: it for it in sub_grp}
                ordered = [by_wt[wt] for wt in ctup]
                tot_N = sum(it[2] for it in ordered)
                if tot_N % 4 != 0:
                    # Drop tiny non-multiple-of-4 tails (e.g. 6-row attn_sink_proj at TP=4) so the
                    # remaining aligned projections (wq, wr, gate) still fuse cleanly!
                    ordered = [it for it in ordered if (it[2] % 4) == 0]
                    if len(ordered) < 2:
                        continue
                    ctup = tuple(it[1] for it in ordered)
                    tot_N = sum(it[2] for it in ordered)

                # If any member is in shared_buffers, ONLY fuse if parent already packed the exact ctup!
                imp_parent: tuple[CompiledFXMetal, int] | None = None
                if shared_buffers and any(wt in shared_buffers for wt in ctup):
                    if all(wt in shared_buffers for wt in ctup):
                        parents = {shared_buffers[wt][0] for wt in ctup}
                        src_tup = tuple(shared_buffers[wt][1] for wt in ctup)
                        if len(parents) == 1:
                            p_g = next(iter(parents))
                            pm = getattr(p_g, "_horiz_packed_meta", {}).get(src_tup)
                            if pm is not None and pm[0] >= 0 and pm[1] == tot_N and pm[2] == ordered[0][3]:
                                imp_parent = (p_g, pm[0])
                    if imp_parent is None:
                        continue

                wcat_nm = wcat_name_by_tup.get(ctup)
                if wcat_nm is None:
                    wcat_nm = f"__hlin_wcat_{len(wcat_name_by_tup)}"
                    wcat_name_by_tup[ctup] = wcat_nm
                    if imp_parent is not None:
                        wcat_import_src[wcat_nm] = imp_parent
                    K0 = ordered[0][3]
                    boff = 0
                    members: list[tuple[str, int, int]] = []
                    for _, wt, n_rows, _ in ordered:
                        horiz_packed_group[wt] = (wcat_nm, boff)
                        members.append((wt, n_rows, boff))
                        boff += n_rows * K0 * 2
                    horiz_wcat_members[wcat_nm] = members
                # Anchor on the EARLIEST node in FX graph order so inputs are already defined
                first_node = min((it[0] for it in ordered), key=lambda nd: nodes.index(nd))
                horiz_first_node[first_node] = (wcat_nm, [it[0] for it in ordered], ordered[0][3])

        # Allocate (or zero-copy import!) each packed W_cat Metal buffer ONCE (1.0x RAM)
        for ctup, wcat_nm in wcat_name_by_tup.items():
            members = horiz_wcat_members[wcat_nm]
            K0 = sd[members[0][0]].shape[1] if members[0][0] in sd else consts[members[0][0]].shape[1]
            tot_N = sum(m[1] for m in members)
            tot_bytes = tot_N * K0 * 2
            if lib is not None and handle:
                if wcat_nm in wcat_import_src:
                    src_g, src_bid = wcat_import_src[wcat_nm]
                    wcat_bid = lib.mesh_graph_import_buffer(handle, src_g._handle, src_bid)
                else:
                    wcat_bid = lib.mesh_graph_add_buffer(handle, tot_bytes, MG_BUF_WEIGHT, None, -1, 0)
                    base_ptr = lib.mesh_graph_buffer_ptr(handle, wcat_bid)
                    for wt, n_rows, boff in members:
                        t_meta = sd[wt] if wt in sd else consts[wt]
                        if weight_loader is not None and t_meta.device.type == "meta":
                            t_src = weight_loader(wt).detach().cpu().contiguous()
                        else:
                            t_src = t_meta.detach().cpu().contiguous()
                        nb = t_src.numel() * t_src.element_size()
                        if base_ptr and nb:
                            C.memmove(C.c_void_p(base_ptr + boff), C.c_void_p(t_src.data_ptr()), nb)
                        del t_src
            else:
                wcat_bid = -1
            if wcat_nm not in wcat_import_src:
                weight_bytes += tot_bytes
            horiz_packed_meta[ctup] = (wcat_bid, tot_N, K0)
            wcat_sc, wcat_expr = _resolve_ir_edge_codec(wcat_nm, DataDomain.WEIGHT, coded_ir)
            vals[wcat_nm] = IRValue(
                wcat_nm, (tot_N, K0), MG_DTYPE_BF16, tot_bytes, buf_id=wcat_bid,
                buf_kind=MG_BUF_WEIGHT, is_persistent=True, domain=DataDomain.WEIGHT,
                storage_codec=wcat_sc, codec_expr=wcat_expr,
            )

    # 1. Bind placeholders (weights, buffers, constants, user inputs) as explicit Metal buffers.
    for node in nodes:
        if node.op != "placeholder":
            continue
        if node.meta.get("val") is None and not node.users:
            continue
        shape, mg_dt = _node_shape_dtype(node)
        nbytes = _node_nbytes(node)
        kind, target = input_kind_by_node[node.name]
        if kind in (InputKind.PARAMETER, InputKind.CONSTANT_TENSOR):
            t_meta = sd[target] if target in sd else consts[target]
            if t_meta.device.type != "meta" and t_meta.ndim == 2 and t_meta.is_floating_point():
                weight_tensors[node.name] = t_meta.detach()
            t_dt = torch.int32 if t_meta.dtype == torch.int64 else t_meta.dtype
            t_bytes = t_meta.numel() * t_dt.itemsize
            is_adamw_state = node.name in adamw_mutated_placeholders
            alloc_kind = MG_BUF_STATE if is_adamw_state else MG_BUF_WEIGHT
            if target in horiz_packed_group:
                wcat_nm, boff = horiz_packed_group[target]
                wcat_bid = vals[wcat_nm].buf_id
                bid = (
                    lib.mesh_graph_add_buffer(handle, t_bytes, MG_BUF_VIEW, None, wcat_bid, boff)
                    if (lib is not None and handle and wcat_bid >= 0)
                    else -1
                )
                w_sc, w_expr = _resolve_ir_edge_codec(node.name, DataDomain.WEIGHT, coded_ir, target_name=target)
                vals[node.name] = IRValue(
                    node.name, shape, mg_dt, t_bytes, buf_id=bid, buf_kind=MG_BUF_VIEW,
                    is_persistent=True, domain=DataDomain.WEIGHT,
                    storage_codec=w_sc, codec_expr=w_expr,
                )
                state_meta[target] = (bid, shape, t_dt)
                continue
            if lib is not None and handle:
                if shared_buffers and target in shared_buffers:
                    src_g, src_name = shared_buffers[target]
                    src_bid = src_g._state_meta[src_name][0]
                    bid = lib.mesh_graph_import_buffer(handle, src_g._handle, src_bid)
                elif weight_loader is not None and t_meta.device.type == "meta":
                    t_loaded = weight_loader(target).detach().cpu().contiguous()
                    if t_loaded.dtype == torch.int64:
                        t_loaded = t_loaded.to(torch.int32)
                    t_bytes = t_loaded.numel() * t_loaded.element_size()
                    bid = lib.mesh_graph_add_buffer(handle, t_bytes, alloc_kind, None, -1, 0)
                    dst_ptr = lib.mesh_graph_buffer_ptr(handle, bid)
                    if dst_ptr and t_bytes:
                        C.memmove(dst_ptr, C.c_void_p(t_loaded.data_ptr()), t_bytes)
                    del t_loaded
                else:
                    t = t_meta.detach().cpu().contiguous()
                    if t.dtype == torch.int64:
                        t = t.to(torch.int32)
                    t_bytes = t.numel() * t.element_size()
                    bid = lib.mesh_graph_add_buffer(handle, t_bytes, alloc_kind, C.c_void_p(t.data_ptr()), -1, 0)
                    if (not is_adamw_state) and (t.data_ptr() & 16383) == 0 and (t_bytes & 16383) == 0:
                        kept_weights.append(t)
            else:
                bid = -1
            weight_bytes += t_bytes
            w_sc, w_expr = _resolve_ir_edge_codec(node.name, DataDomain.WEIGHT, coded_ir, target_name=target)
            vals[node.name] = IRValue(
                node.name, shape, mg_dt, t_bytes, buf_id=bid, buf_kind=alloc_kind,
                is_persistent=True, domain=DataDomain.WEIGHT,
                storage_codec=w_sc, codec_expr=w_expr,
            )
            state_meta[target] = (bid, shape, t_dt)
        elif kind == InputKind.BUFFER:
            t_meta = sd[target]
            keep_i64 = (
                target in ("slot_mapping", "page_offsets")
                or any(_is_op(u, "mesh::kv_compressed_store", "mesh::paged_mixed_attention") for u in node.users)
            )
            t_dt = torch.int32 if (t_meta.dtype == torch.int64 and not keep_i64) else t_meta.dtype
            t_bytes = t_meta.numel() * t_dt.itemsize
            if lib is not None and handle:
                if shared_buffers and target in shared_buffers:
                    src_g, src_name = shared_buffers[target]
                    src_bid = src_g._state_meta[src_name][0]
                    bid = lib.mesh_graph_import_buffer(handle, src_g._handle, src_bid)
                elif weight_loader is not None and t_meta.device.type == "meta":
                    t_loaded = weight_loader(target).detach().cpu().contiguous()
                    if t_loaded.dtype == torch.int64 and not keep_i64:
                        t_loaded = t_loaded.to(torch.int32)
                    t_bytes = t_loaded.numel() * t_loaded.element_size()
                    bid = lib.mesh_graph_add_buffer(handle, t_bytes, MG_BUF_STATE, None, -1, 0)
                    dst_ptr = lib.mesh_graph_buffer_ptr(handle, bid)
                    if dst_ptr and t_bytes:
                        C.memmove(dst_ptr, C.c_void_p(t_loaded.data_ptr()), t_bytes)
                    del t_loaded
                else:
                    t = t_meta.detach().cpu().contiguous()
                    if t.dtype == torch.int64 and not keep_i64:
                        t = t.to(torch.int32)
                    t_bytes = t.numel() * t.element_size()
                    bid = lib.mesh_graph_add_buffer(handle, t_bytes, MG_BUF_STATE, C.c_void_p(t.data_ptr()), -1, 0)
            else:
                bid = -1
            b_sc, b_expr = _resolve_ir_edge_codec(node.name, DataDomain.RESIDUAL_ACT, coded_ir, target_name=target)
            vals[node.name] = IRValue(
                node.name, shape, mg_dt, t_bytes, buf_id=bid, buf_kind=MG_BUF_STATE,
                is_persistent=True, domain=DataDomain.RESIDUAL_ACT,
                storage_codec=b_sc, codec_expr=b_expr,
            )
            state_meta[target] = (bid, shape, t_dt)
        else:
            val_t = node.meta["val"]
            keep_i64 = (
                node.name in ("slot_mapping", "page_offsets")
                or any(_is_op(u, "mesh::kv_compressed_store", "mesh::paged_mixed_attention") for u in node.users)
            )
            dt = torch.int32 if (val_t.dtype == torch.int64 and not keep_i64) else val_t.dtype
            t_bytes = math.prod(shape) * dt.itemsize
            if lib is not None and handle:
                if shared_buffers and node.name in shared_buffers:
                    src_g, src_name = shared_buffers[node.name]
                    src_bid = src_g._state_meta[src_name][0]
                    bid = lib.mesh_graph_import_buffer(handle, src_g._handle, src_bid)
                else:
                    bid = lib.mesh_graph_add_buffer(handle, t_bytes, MG_BUF_STATE, None, -1, 0)
            else:
                bid = -1
            in_sc, in_expr = _resolve_ir_edge_codec(node.name, DataDomain.RESIDUAL_ACT, coded_ir)
            vals[node.name] = IRValue(
                node.name, shape, mg_dt, t_bytes, buf_id=bid, buf_kind=MG_BUF_STATE,
                is_persistent=True, domain=DataDomain.RESIDUAL_ACT,
                storage_codec=in_sc, codec_expr=in_expr,
            )
            state_meta[node.name] = (bid, shape, dt)

    # 2. Functional FX walk + Algebraic Multi-Op Fusion Pass -> MeshIRGraph!
    consumed: set[fx.Node] = set()
    ops: list[IRNode] = []
    alias_map: dict[str, str] = {}

    def resolve(n: fx.Node) -> str:
        cur = n.name
        while cur in alias_map:
            cur = alias_map[cur]
        return cur

    def resolve_opt(n: Any) -> str | None:
        if isinstance(n, fx.Node):
            return resolve(n)
        return None

    def ensure_val(n: fx.Node) -> IRValue:
        if n.name not in vals:
            sh, dt = _node_shape_dtype(n)
            v_sc, v_expr = _resolve_ir_edge_codec(n.name, DataDomain.RESIDUAL_ACT, coded_ir)
            vals[n.name] = IRValue(
                n.name, sh, dt, _node_nbytes(n),
                storage_codec=v_sc, codec_expr=v_expr,
            )
        return vals[n.name]

    # Pre-scan: identify transpose(2D weight) nodes only used by unbatched aten.mm/matmul so they don't emit ops
    for node in nodes:
        if _is_op(node, "aten::t", "aten::transpose"):
            w_orig = node.args[0]
            w_val = w_orig.meta.get("val") if isinstance(w_orig, fx.Node) else None
            if w_val is not None and len(w_val.shape) > 2:
                continue
            users = list(node.users)
            if users and all(_is_op(u, "aten::mm", "aten::matmul") and u.args[1] is node for u in users):
                consumed.add(node)

    full_const_nodes: dict[str, float] = {}
    causal_mask_nodes: dict[str, int] = {}
    strided_views: dict[str, tuple[str, tuple[int, ...], tuple[int, ...]]] = {}

    # Track output node names so outputs become persistent state buffers
    output_nodes: list[fx.Node] = []
    for node in nodes:
        if node.op == "output":
            flat_out = node.args[0]
            if isinstance(flat_out, (tuple, list)):
                output_nodes = [x for x in flat_out if isinstance(x, fx.Node)]
            elif isinstance(flat_out, fx.Node):
                output_nodes = [flat_out]

    def _emit_crossing_tail(
        prod_name: str,
        yv: IRValue,
        M: int,
        N: int,
        u1: fx.Node,
        *,
        published: int = 1,
        crossing_spec: tuple[int, int, int, int] | None = None,
    ) -> None:
        u2 = _single_user_chain(u1)
        rn1 = _resolve_rms_norm_weight(u2) if u2 is not None else None
        u3 = _single_user_chain(u2) if rn1 is not None else None
        if rn1 is not None and u3 is not None and _is_op(u3, "aten::add"):
            _, w1_n, eps1 = rn1
            a0, a1 = u3.args[0], u3.args[1]
            res_n = a1 if a0 is u2 else a0
            consumed.add(u2)
            consumed.add(u3)
            ensure_val(u3)
            w2_node = None
            w2_n = None
            for uu in list(u3.users):
                rn2 = _resolve_rms_norm_weight(uu)
                if rn2 is not None and abs(rn2[2] - eps1) < 1e-9:
                    w2_node = uu
                    w2_n = rn2[1]
                    break
            if w2_node is not None:
                consumed.add(w2_node)
                ensure_val(w2_node)
                ops.append(IRNode(
                    MG_OP_CROSSING_SUM_NORM, yv.mg_dtype,
                    inputs=[prod_name, resolve(res_n), resolve(w1_n), resolve(w2_n)],
                    outputs=[u3.name, w2_node.name, None],
                    u=[0, M, N, int(published), 0, 0, 0, 0],
                    f=[eps1, 0.0, 0.0, 0.0],
                    attrs={"wire_mode": wm_int},
                    crossing_spec=crossing_spec,
                ))
            else:
                ops.append(IRNode(
                    MG_OP_CROSSING_SUM_NORM, yv.mg_dtype,
                    inputs=[prod_name, resolve(res_n), resolve(w1_n), None],
                    outputs=[u3.name, None, None],
                    u=[0, M, N, int(published), 0, 0, 0, 0],
                    f=[eps1, 0.0, 0.0, 0.0],
                    attrs={"wire_mode": wm_int},
                    crossing_spec=crossing_spec,
                ))
        elif (
            u2 is not None
            and _is_op(u2, "aten::add")
            and u1 not in output_nodes
            and len(u2.args) >= 2
            and isinstance(u2.args[0], fx.Node)
            and isinstance(u2.args[1], fx.Node)
        ):
            # Pre-Norm Transformer boundary: h = res + all_reduce(x), optionally followed by normed = rmsnorm(h, w2)
            a0, a1 = u2.args[0], u2.args[1]
            res_n = a1 if a0 is u1 else a0
            res_shape, res_dt = _node_shape_dtype(res_n)
            res_flat_m = math.prod(res_shape[:-1]) if len(res_shape) >= 2 else (res_shape[0] if res_shape else 0)
            res_flat_n = res_shape[-1] if res_shape else 0
            if res_flat_m == M and res_flat_n == N and res_dt == yv.mg_dtype:
                consumed.add(u2)
                ensure_val(u2)
                w2_node = None
                w2_n = None
                eps2 = 1e-6
                for uu in list(u2.users):
                    if uu in consumed:
                        continue
                    rn2 = _resolve_rms_norm_weight(uu)
                    if rn2 is not None and rn2[1] is not None:
                        w2_node = uu
                        w2_n = rn2[1]
                        eps2 = float(rn2[2])
                        break
                if w2_node is not None:
                    consumed.add(w2_node)
                    ensure_val(w2_node)
                    ops.append(IRNode(
                        MG_OP_CROSSING_SUM_NORM, yv.mg_dtype,
                        inputs=[prod_name, resolve(res_n), None, resolve(w2_n)],
                        outputs=[u2.name, w2_node.name, None],
                        u=[0, M, N, int(published) | 4, 0, 0, 0, 0],
                        f=[eps2, 0.0, 0.0, 0.0],
                        attrs={"wire_mode": wm_int},
                        crossing_spec=crossing_spec,
                    ))
                else:
                    ops.append(IRNode(
                        MG_OP_CROSSING_SUM_NORM, yv.mg_dtype,
                        inputs=[prod_name, resolve(res_n), None, None],
                        outputs=[u2.name, None, None],
                        u=[0, M, N, int(published) | 4, 0, 0, 0, 0],
                        f=[1e-6, 0.0, 0.0, 0.0],
                        attrs={"wire_mode": wm_int},
                        crossing_spec=crossing_spec,
                    ))
            else:
                ensure_val(u1)
                ops.append(IRNode(
                    MG_OP_ALLREDUCE, yv.mg_dtype,
                    inputs=[prod_name, None, None, None],
                    outputs=[u1.name, None],
                    u=[0, M, N, int(published), 0, 0, 0, 0],
                    attrs={"wire_mode": wm_int},
                    crossing_spec=crossing_spec,
                ))
        elif (
            rn1 is not None
            and rn1[1] is not None
            and u2 is not None
            and u1 not in output_nodes
        ):
            # Standalone AllReduce -> RMSNorm(w1) without residual add (works on ALL wire modes).
            _, w1_n, eps1 = rn1
            consumed.add(u2)
            ensure_val(u2)
            ops.append(IRNode(
                MG_OP_CROSSING_SUM_NORM, yv.mg_dtype,
                inputs=[prod_name, None, resolve(w1_n), None],
                outputs=[u2.name, None, None],
                u=[0, M, N, int(published), 0, 0, 0, 0],
                f=[float(eps1), 0.0, 0.0, 0.0],
                attrs={"wire_mode": wm_int},
                crossing_spec=crossing_spec,
            ))
        elif (
            u2 is not None
            and _is_op(u2, "mesh::sconv_update")
            and u1 not in output_nodes
            and len(u2.args) >= 5
            and int(u2.args[3]) == 4
            and not bool(u2.args[4])
        ):
            # Fuse /mesh0 all_reduce_sum -> static causal k=4 sconv_update!
            _, w_n, st_n = u2.args[0], u2.args[1], u2.args[2]
            consumed.add(u2)
            ensure_val(u2)
            ops.append(IRNode(
                MG_OP_CROSSING_SUM_SCONV, yv.mg_dtype,
                inputs=[prod_name, resolve(w_n), None, None],
                outputs=[u2.name, resolve(st_n)],
                u=[0, M, N, int(published), wm_int, 0, 0, 0],
                f=[0.0, 0.0, 0.0, 0.0],
                attrs={"wire_mode": wm_int},
                crossing_spec=crossing_spec,
            ))
        else:
            # Multi-consumer safety: if u1 has multiple consumers (or is a graph output) and one
            # consumer is RMSNorm(u1, w2), fuse the primary RMSNorm via pre_norm=1 while STILL
            # emitting the summed u1 buffer at outputs[0] whenever the wire kernel supports pre_norm!
            _eff_wm_tail = _resolve_effective_wire_mode(
                int(crossing_spec[2]) if crossing_spec is not None else int(wm_int),
                M * N,
                _dtype_itemsize(yv.mg_dtype),
                0,
            )
            _mc_rn_node = None
            _mc_rn_w = None
            _mc_rn_eps = 1e-6
            if _eff_wm_tail not in (MG_WIRE_HAD8, MG_WIRE_HAD8_GATHER):
                for _uu in list(u1.users):
                    if _uu in consumed:
                        continue
                    _rn_mc = _resolve_rms_norm_weight(_uu)
                    if _rn_mc is not None and _rn_mc[1] is not None:
                        _mc_rn_node = _uu
                        _mc_rn_w = _rn_mc[1]
                        _mc_rn_eps = float(_rn_mc[2])
                        break
            ensure_val(u1)
            if _mc_rn_node is not None and _mc_rn_w is not None:
                consumed.add(_mc_rn_node)
                ensure_val(_mc_rn_node)
                ops.append(IRNode(
                    MG_OP_CROSSING_SUM_NORM, yv.mg_dtype,
                    inputs=[prod_name, None, None, resolve(_mc_rn_w)],
                    outputs=[u1.name, _mc_rn_node.name, None],
                    u=[0, M, N, int(published) | 4, 0, 0, 0, 0],
                    f=[_mc_rn_eps, 0.0, 0.0, 0.0],
                    attrs={"wire_mode": wm_int},
                    crossing_spec=crossing_spec,
                ))
            else:
                ops.append(IRNode(
                    MG_OP_ALLREDUCE, yv.mg_dtype,
                    inputs=[prod_name, None, None, None],
                    outputs=[u1.name, None],
                    u=[0, M, N, int(published), 0, 0, 0, 0],
                    attrs={"wire_mode": wm_int},
                    crossing_spec=crossing_spec,
                ))

    for idx, node in enumerate(nodes):
        if node.op in ("placeholder", "output") or node in consumed:
            continue

        if _is_op(node, "aten::_assert_tensor_metadata", "aten::_assert_scalar"):
            continue

        # Zero-copy access-by-view for reshape/view/squeeze/unsqueeze/flatten/unflatten
        if _is_view_op(node):
            src = resolve(node.args[0])
            alias_map[node.name] = src
            sh, dt = _node_shape_dtype(node)
            vals[node.name] = IRValue(node.name, sh, dt, _node_nbytes(node), alias_of=src)
            continue

        # Zero-copy dim-0 select / slice -> MG_BUF_VIEW with exact byte offset!
        if _is_op(node, "aten::select"):
            src = resolve(node.args[0])
            sv = vals[src]
            src_sh, _ = _node_shape_dtype(node.args[0])
            dim = int(node.args[1])
            if dim < 0:
                dim += len(src_sh)
            idx_val = int(node.args[2])
            if idx_val < 0:
                idx_val += src_sh[dim]
            if dim == 0:
                sh, dt = _node_shape_dtype(node)
                nb = _node_nbytes(node)
                byte_off = idx_val * nb
                if byte_off == 0 and nb == sv.nbytes:
                    alias_map[node.name] = src
                vals[node.name] = IRValue(node.name, sh, dt, nb, alias_of=src, alias_byte_off=byte_off)
                continue

        if _is_op(node, "aten::slice"):
            src = resolve(node.args[0])
            sv = vals[src]
            src_sh, _ = _node_shape_dtype(node.args[0])
            dim = int(node.args[1]) if len(node.args) > 1 else 0
            if dim < 0:
                dim += len(src_sh)
            start_i = int(node.args[2]) if (len(node.args) > 2 and node.args[2] is not None) else 0
            step_i = int(node.args[4]) if (len(node.args) > 4 and node.args[4] is not None) else 1
            if start_i < 0:
                start_i = max(0, src_sh[dim] + start_i)
            outer_prod = math.prod(src_sh[:dim]) if dim > 0 else 1
            if step_i == 1 and outer_prod == 1:
                sh, dt = _node_shape_dtype(node)
                nb = _node_nbytes(node)
                inner_elems = math.prod(src_sh[dim + 1 :]) if (dim + 1) < len(src_sh) else 1
                byte_off = start_i * inner_elems * _dtype_itemsize(dt)
                if byte_off == 0 and nb == sv.nbytes:
                    alias_map[node.name] = src
                vals[node.name] = IRValue(node.name, sh, dt, nb, alias_of=src, alias_byte_off=byte_off)
                continue
            if step_i == 1 and start_i == 0 and dim == len(src_sh) - 1:
                ov = ensure_val(node)
                valid_ext = int(ov.shape[-1])
                src_ext = int(src_sh[-1])
                if valid_ext == src_ext:
                    alias_map[node.name] = src
                    vals[node.name] = sv
                    continue
                ops.append(
                    IRNode(
                        MG_OP_ELEMENTWISE,
                        ov.mg_dtype,
                        inputs=[src, None],
                        outputs=[node.name],
                        u=[math.prod(ov.shape), MG_EW_COPY, valid_ext, src_ext, 0, 0, 0, 0],
                        attrs={
                            "tile_slice_op": True,
                            "tile_slice_valid": valid_ext,
                            "tile_slice_source": src_ext,
                        },
                    )
                )
                continue

        if _is_op(node, "aten::pad", "aten::constant_pad_nd"):
            src = resolve(node.args[0])
            sv = vals[src]
            pad_seq = [int(p) for p in node.args[1]]
            if _is_op(node, "aten::pad"):
                mode = node.args[2] if len(node.args) > 2 else node.kwargs.get("mode", "constant")
                pad_val = node.args[3] if len(node.args) > 3 else node.kwargs.get("value", 0.0)
            else:
                mode = "constant"
                pad_val = node.args[2] if len(node.args) > 2 else node.kwargs.get("value", 0.0)
            if (
                mode == "constant"
                and (pad_val is None or float(pad_val) == 0.0)
                and len(pad_seq) >= 2
                and pad_seq[0] == 0
                and pad_seq[1] >= 0
                and all(p == 0 for p in pad_seq[2:])
            ):
                if pad_seq[1] == 0:
                    alias_map[node.name] = src
                    vals[node.name] = sv
                    continue
                ov = ensure_val(node)
                valid_ext = int(sv.shape[-1])
                aligned_ext = int(ov.shape[-1])
                ops.append(
                    IRNode(
                        MG_OP_ELEMENTWISE,
                        ov.mg_dtype,
                        inputs=[src, None],
                        outputs=[node.name],
                        u=[math.prod(ov.shape), MG_EW_COPY, valid_ext, aligned_ext, 0, 0, 0, 0],
                        attrs={
                            "tile_pad_op": True,
                            "tile_pad_valid": valid_ext,
                            "tile_pad_aligned": aligned_ext,
                        },
                    )
                )
                continue

        # Native GPU 2D/3D transpose [A, B, C] -> [B, A, C], or zero-copy strided view into einsum/matmul!
        if _is_op(node, "aten::transpose", "aten::permute", "aten::t", "aten::numpy_T"):
            from .contract_ir import row_major_strides

            src_n = node.args[0]
            src_sh, _ = _node_shape_dtype(src_n)
            ndim_s = len(src_sh)
            if _is_op(node, "aten::t", "aten::numpy_T"):
                perm = list(reversed(range(ndim_s)))
            elif _is_op(node, "aten::transpose"):
                d0 = int(node.args[1])
                d1 = int(node.args[2])
                if d0 < 0:
                    d0 += ndim_s
                if d1 < 0:
                    d1 += ndim_s
                perm = list(range(ndim_s))
                perm[d0], perm[d1] = perm[d1], perm[d0]
            else:
                perm = [int(p) for p in node.args[1]]

            t_users = list(node.users)
            if (
                node not in output_nodes
                and t_users
                and all(_is_op(u, "aten::einsum", "aten::bmm", "aten::matmul", "aten::mm") for u in t_users)
            ):
                if isinstance(src_n, fx.Node) and src_n.name in strided_views:
                    base_buf, base_sh, base_st = strided_views[src_n.name]
                else:
                    base_buf = resolve(src_n)
                    base_sh = tuple(int(x) for x in src_sh)
                    base_st = row_major_strides(base_sh)
                new_sh = tuple(base_sh[p] for p in perm)
                new_st = tuple(base_st[p] for p in perm)
                strided_views[node.name] = (base_buf, new_sh, new_st)
                continue

            src = resolve(src_n)
            ov = ensure_val(node)
            diffs = [i for i, p in enumerate(perm) if i != p]
            d0, d1 = (diffs[0], diffs[1]) if len(diffs) == 2 else (-1, -1)
            if d0 > d1:
                d0, d1 = d1, d0
            if d0 >= 0 and d1 == d0 + 1 and (d0 == 0 or math.prod(src_sh[:d0]) == 1):
                A = int(src_sh[d0])
                B = int(src_sh[d1])
                C_tail = math.prod(src_sh[d1 + 1 :]) if (d1 + 1) < len(src_sh) else 1
                eb = _dtype_itemsize(ov.mg_dtype)
                ops.append(IRNode(
                    MG_OP_TRANSPOSE, ov.mg_dtype,
                    inputs=[src],
                    outputs=[node.name],
                    u=[A, B, C_tail, eb, 0, 0, 0, 0],
                ))
                continue

        # Native GPU dim-0 row gather OR last-dim column gather (aten::index_select)
        if _is_op(node, "aten::index_select"):
            src_n, dim_a, idx_n = node.args[0], int(node.args[1]), node.args[2]
            src_sh, _ = _node_shape_dtype(src_n)
            if dim_a < 0:
                dim_a += len(src_sh)
            if dim_a == 0:
                ov = ensure_val(node)
                M = int(ov.shape[0])
                N = int(src_sh[0])
                D = math.prod(src_sh[1:]) if len(src_sh) > 1 else 1
                eb = _dtype_itemsize(ov.mg_dtype)
                ops.append(IRNode(
                    MG_OP_GATHER_ROWS, ov.mg_dtype,
                    inputs=[resolve(src_n), resolve(idx_n)],
                    outputs=[node.name],
                    u=[M, N, D, eb, 0, 0, 0, 0],
                ))
                continue
            if dim_a == len(src_sh) - 1:
                ov = ensure_val(node)
                M = math.prod(src_sh[:-1]) if len(src_sh) > 1 else 1
                K_src = int(src_sh[-1])
                K_dst = int(ov.shape[-1])
                if (K_dst % 64) == 0:
                    ops.append(IRNode(
                        MG_OP_BLOCK_SPLIT_PACK, ov.mg_dtype,
                        inputs=[resolve(src_n), resolve(idx_n)],
                        outputs=[node.name, None, None],
                        u=[M, K_src, K_dst, 0, 0, int(StorageCodec.BF16), 0, 0],
                    ))
                    continue

        # Lower genuine BF16 <-> FP32 float casts as explicit Metal 4 AIR kernels;
        # keep same-dtype casts and fused gelu/silu wrappers zero-copy aliased.
        if _is_cast_op(node):
            src = resolve(node.args[0])
            sv = vals[src]
            _, dst_dt = _node_shape_dtype(node)
            u = _single_user_chain(node)
            if sv.mg_dtype == dst_dt or (u is not None and (_is_gelu_op(u) or _is_silu_op(u))):
                alias_map[node.name] = src
                continue
            if allow_air_casts and {sv.mg_dtype, dst_dt} == {MG_DTYPE_BF16, MG_DTYPE_F32}:
                from .numerics_ir import MG_OP_AIR_KERNEL

                ov = ensure_val(node)
                ops.append(
                    IRNode(
                        MG_OP_AIR_KERNEL,
                        dst_dt,
                        inputs=[src],
                        outputs=[node.name],
                        attrs={
                            "cast_float": {
                                "src_f32": sv.mg_dtype == MG_DTYPE_F32,
                                "n_elems": math.prod(ov.shape),
                            }
                        },
                    )
                )
                continue
            alias_map[node.name] = src
            continue

        # ---- Pattern A: Embedding [+ optional scale mul] ----
        if _is_op(node, "aten::embedding"):
            w_n, tok_n = node.args[0], node.args[1]
            scale = 1.0
            out_node = node
            u = _single_user_chain(node)
            if u is not None and _is_op(u, "aten::mul") and isinstance(u.args[1], (int, float)):
                scale = float(u.args[1])
                consumed.add(u)
                out_node = u
            ov = ensure_val(out_node)
            B = math.prod(ov.shape[:-1])
            D = ov.shape[-1]
            ops.append(IRNode(
                MG_OP_EMBEDDING, ov.mg_dtype,
                inputs=[resolve(tok_n), resolve(w_n)],
                outputs=[out_node.name],
                u=[B, D, 0, 0, 0, 0, 0, 0],
                f=[scale, 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Pattern B: Fused Linear -> AllReduce [-> RMSNorm(w1) -> Add(res) [-> RMSNorm(w2)]] ----
        if _is_linear_op(node):
            x_n, w_n = _linear_args(node)
            u1 = _single_user_chain(node)

            # Check B1: Row-parallel Linear + mesh::all_reduce_sum!
            # Emit a standard MG_OP_LINEAR (so it goes through 100% of the typed IR -> AIR/SM120 pipeline
            # with zero exemptions!) followed by the crossing tail publishing via zero-copy /mesh0 or wire codec.
            if u1 is not None and _is_op(u1, "mesh::all_reduce_sum", "c10d_functional::all_reduce"):
                consumed.add(u1)
                yv = ensure_val(node)
                M = math.prod(yv.shape[:-1])
                N = yv.shape[-1]
                K = int(_node_shape_dtype(x_n)[0][-1])
                cid_spec = (M * N, _dtype_itemsize(yv.mg_dtype), wm_int, 0) if world_size > 1 else None
                bias_n_b1 = _linear_bias(node)
                inps_b1 = [resolve(x_n), resolve(w_n)] + ([resolve(bias_n_b1)] if bias_n_b1 is not None else [])
                ops.append(IRNode(
                    MG_OP_LINEAR, yv.mg_dtype,
                    inputs=inps_b1,
                    outputs=[node.name],
                    u=[M, N, K, 0, 0, 0, 0, 0],
                ))
                _emit_crossing_tail(node.name, yv, M, N, u1, published=0, crossing_spec=cid_spec)
                continue

            # Check B2: Fused Gate+Up GeGLU/SwiGLU: mul(act(linear(x, Wg)), linear(x, Wu))
            bias_n = _linear_bias(node)
            act_node = u1 if bias_n is None else None
            if act_node is not None and _is_cast_op(act_node):
                act_node = _single_user_chain(act_node)
            if act_node is not None and (_is_gelu_op(act_node) or _is_silu_op(act_node)):
                act_kind = 1 if _is_silu_op(act_node) else 0
                after_act = _single_user_chain(act_node)
                if after_act is not None and _is_cast_op(after_act):
                    after_act = _single_user_chain(after_act)
                if after_act is not None and _is_op(after_act, "aten::mul"):
                    other = after_act.args[1] if _unwrap_cast(after_act.args[0]) is act_node else after_act.args[0]
                    other_u = _unwrap_cast(other)
                    if isinstance(other_u, fx.Node) and _is_linear_op(other_u) and _linear_bias(other_u) is None:
                        ox_n, ow_n = _linear_args(other_u)
                        if resolve(ox_n) == resolve(x_n):
                            for cn in (u1, act_node, _single_user_chain(act_node), other, other_u, after_act):
                                if isinstance(cn, fx.Node) and cn is not node:
                                    consumed.add(cn)
                            ov = ensure_val(after_act)
                            B = math.prod(ov.shape[:-1])
                            N = ov.shape[-1]
                            K = int(_node_shape_dtype(x_n)[0][-1])
                            scr_name = f"{after_act.name}__up_scr"
                            vals[scr_name] = IRValue(scr_name, ov.shape, ov.mg_dtype, ov.nbytes)
                            ops.append(IRNode(
                                MG_OP_GATE_UP_ACT, ov.mg_dtype,
                                inputs=[resolve(x_n), resolve(w_n), resolve(ow_n)],
                                outputs=[after_act.name, scr_name],
                                u=[B, N, K, act_kind, 0, 0, 0, 0],
                            ))
                            continue

            # Check B3: Horizontally fused sibling BF16 linears sharing identical input x (M == 1)!
            if node in horiz_first_node:
                wcat_nm, grp_nodes, K = horiz_first_node[node]
                tot_N = vals[wcat_nm].shape[0]
                ycat_nm = f"{node.name}__hlin_out"
                vals[ycat_nm] = IRValue(ycat_nm, (1, tot_N), MG_DTYPE_BF16, tot_N * 2)
                ops.append(IRNode(
                    MG_OP_LINEAR, MG_DTYPE_BF16,
                    inputs=[resolve(x_n), wcat_nm],
                    outputs=[ycat_nm],
                    u=[1, tot_N, K, 0, 0, 0, 0, 0],
                ))
                byte_off = 0
                for gn in grp_nodes:
                    if gn is not node:
                        consumed.add(gn)
                    gsh, gdt = _node_shape_dtype(gn)
                    gnbytes = _node_nbytes(gn)
                    vals[gn.name] = IRValue(
                        gn.name, gsh, gdt, gnbytes,
                        alias_of=ycat_nm, alias_byte_off=byte_off,
                    )
                    byte_off += gnbytes
                continue

            yv = ensure_val(node)
            M = math.prod(yv.shape[:-1])
            N = yv.shape[-1]
            K = int(_node_shape_dtype(x_n)[0][-1])
            lin_inps = [resolve(x_n), resolve(w_n)] + ([resolve(bias_n)] if bias_n is not None else [])
            ops.append(IRNode(
                MG_OP_LINEAR, yv.mg_dtype,
                inputs=lin_inps,
                outputs=[node.name],
                u=[M, N, K, 0, 0, 0, 0, 0],
            ))
            continue

        # ---- Pattern B3: SRAM-Amortized Weight-Codec Linear (with AllReduce Publish & Gate+Up Act fusion!) ----
        if _is_op(node, "mesh::wcodec_linear"):
            (x_n, wp_n, ws_n, wm_n, codec_id, exec_cd, n_out, k_in, acc_n, softcap) = node.args[:10]
            depth_idx = int(node.args[10]) if len(node.args) > 10 else int(node.kwargs.get("depth_idx", 0))
            yv = ensure_val(node)
            M = math.prod(yv.shape[:-1])
            N = int(n_out)
            K = int(k_in)
            from .codec_algebra import CodecDescriptor

            _cd_b3 = CodecDescriptor.from_legacy(int(codec_id), depth_idx)
            _legacy_b3 = _cd_b3.to_legacy_storage_codec()
            _b3_attrs: dict[str, Any] = {
                "codec_desc": _cd_b3,
                "antithetic_depth_idx": _cd_b3.walsh_row if _cd_b3.walsh_row else (depth_idx & 63),
            }
            if _legacy_b3 is not None:
                _b3_attrs["codec"] = _legacy_b3
            _eff_node_b3 = _resolve_node_arch_safe(node_arch, hardware)
            _u6_b3, _tp_b3 = _pack_stream_lut_tile_plan_u6(
                0, int(codec_id), _eff_node_b3, M, N, K, depth_idx=depth_idx
            )
            if _tp_b3 is not None:
                _b3_attrs["tile_plan"] = _tp_b3
            u1 = _single_user_chain(node)
            if u1 is not None and _is_op(u1, "mesh::all_reduce_sum", "c10d_functional::all_reduce"):
                consumed.add(u1)
                cid_spec = (M * N, _dtype_itemsize(yv.mg_dtype), wm_int, 0)
                ops.append(IRNode(
                    MG_OP_WCODEC_LINEAR_PUBLISH, yv.mg_dtype,
                    inputs=[resolve(x_n), resolve(wp_n), resolve_opt(ws_n), resolve_opt(wm_n), resolve_opt(acc_n)],
                    outputs=[node.name],
                    u=[M, N, K, int(codec_id), int(exec_cd), 1 if acc_n is not None else 0, _u6_b3, 0],
                    f=[float(softcap), 0.0, 0.0, 0.0],
                    crossing_spec=cid_spec,
                    attrs=dict(_b3_attrs),
                ))
                _emit_crossing_tail(node.name, yv, M, N, u1)
                continue

            # Fused Compositional Gate+Up GeGLU/SwiGLU for small-M (M<=8) SIMD-GEMV regime:
            # supports ANY matching CodecDescriptor (blk64 FC) as well as legacy NVFP4/MXFP8.
            from .codec_algebra import AtomId
            _is_fc_gate_up_ok = (
                int(_cd_b3.atom) <= int(AtomId.INT4_ASYM_ZP)
                and (K % 64 == 0)
                and M <= 8
            ) or (
                int(codec_id) == int(StorageCodec.NVFP4)
                and (K % 16 == 0)
                and M <= 4
            )
            if (
                _is_fc_gate_up_ok
                and acc_n is None
                and float(softcap) == 0.0
                and yv.mg_dtype == MG_DTYPE_BF16
            ):
                act_node = u1
                if act_node is not None and _is_cast_op(act_node):
                    act_node = _single_user_chain(act_node)
                if act_node is not None and (_is_gelu_op(act_node) or _is_silu_op(act_node)):
                    act_mode = 2 if _is_silu_op(act_node) else 1
                    after_act = _single_user_chain(act_node)
                    if after_act is not None and _is_cast_op(after_act):
                        after_act = _single_user_chain(after_act)
                    if after_act is not None and _is_op(after_act, "aten::mul"):
                        other = after_act.args[1] if _unwrap_cast(after_act.args[0]) is act_node else after_act.args[0]
                        other_u = _unwrap_cast(other)
                        if isinstance(other_u, fx.Node) and _is_op(other_u, "mesh::wcodec_linear"):
                            (ox_n, owp_n, ows_n, owm_n, ocodec_id, _oec, on_out, ok_in, oacc_n, osc) = other_u.args[:10]
                            odepth_idx = int(other_u.args[10]) if len(other_u.args) > 10 else int(other_u.kwargs.get("depth_idx", 0))
                            _ocd = CodecDescriptor.from_legacy(int(ocodec_id), odepth_idx)
                            if (
                                resolve(ox_n) == resolve(x_n)
                                and _ocd == _cd_b3
                                and int(on_out) == N
                                and int(ok_in) == K
                                and oacc_n is None
                                and float(osc) == 0.0
                            ):
                                out_node = after_act
                                post_cast = _single_user_chain(after_act)
                                if post_cast is not None and _is_cast_op(post_cast) and ensure_val(post_cast).mg_dtype == MG_DTYPE_BF16:
                                    out_node = post_cast
                                for cn in (u1, act_node, _single_user_chain(act_node), other, other_u, after_act, out_node):
                                    if isinstance(cn, fx.Node) and cn is not node:
                                        consumed.add(cn)
                                ov = ensure_val(out_node)
                                ops.append(IRNode(
                                    MG_OP_WCODEC_LINEAR, ov.mg_dtype,
                                    inputs=[
                                        resolve(x_n),
                                        resolve(wp_n), resolve_opt(ws_n), resolve_opt(wm_n),
                                        resolve(owp_n), resolve_opt(ows_n), resolve_opt(owm_n),
                                    ],
                                    outputs=[out_node.name],
                                    u=[M, N, K, int(codec_id), int(exec_cd), 0, act_mode << 2, 0],
                                    f=[0.0, 0.0, 0.0, 0.0],
                                    attrs=dict(_b3_attrs),
                                ))
                                continue

            ops.append(IRNode(
                MG_OP_WCODEC_LINEAR, yv.mg_dtype,
                inputs=[resolve(x_n), resolve(wp_n), resolve_opt(ws_n), resolve_opt(wm_n), resolve_opt(acc_n)],
                outputs=[node.name],
                u=[M, N, K, int(codec_id), int(exec_cd), 1 if acc_n is not None else 0, _u6_b3, 0],
                f=[float(softcap), 0.0, 0.0, 0.0],
                attrs=dict(_b3_attrs),
            ))
            continue

        # ---- Pattern B4b: Static ResidualCode(Base ⊕ LowRank(r)) Linear ----
        if _is_op(node, "mesh::residual_codec_linear"):
            from .codec_algebra import CodecDescriptor

            x_n, wp_n, ws_n, wm_n, ur_n, vr_n, codec_id, n_out, k_in = node.args[:9]
            softcap = float(node.args[9]) if len(node.args) > 9 else float(node.kwargs.get("softcap", 0.0))
            depth_idx = int(node.args[10]) if len(node.args) > 10 else int(node.kwargs.get("depth_idx", 0))
            yv = ensure_val(node)
            M = math.prod(yv.shape[:-1])
            N = int(n_out)
            K = int(k_in)
            vr_v = vals[resolve(vr_n)]
            ur_v = vals[resolve(ur_n)]
            rank_r = int(vr_v.shape[0])
            _cd_b4 = CodecDescriptor.from_legacy(int(codec_id), depth_idx)
            _b4_attrs: dict[str, Any] = {
                "codec_desc": _cd_b4,
                "residual_rank": rank_r,
                "antithetic_depth_idx": _cd_b4.walsh_row if _cd_b4.walsh_row else (depth_idx & 63),
            }
            if _cd_b4.to_legacy_storage_codec() is not None:
                _b4_attrs["codec"] = _cd_b4.to_legacy_storage_codec()
            # 1. Bulk low-bit base projection -> y (ExecCodomain derived by PassSelectExecCodomain from NodeArch)
            ops.append(IRNode(
                MG_OP_WCODEC_LINEAR, yv.mg_dtype,
                inputs=[resolve(x_n), resolve(wp_n), resolve_opt(ws_n), resolve_opt(wm_n), None],
                outputs=[node.name],
                u=[M, N, K, int(codec_id), int(ExecCodomain.AUTO), 0, 0, 0],
                f=[0.0, 0.0, 0.0, 0.0],
                attrs=_b4_attrs,
            ))
            # 2. Tiny rank-r projection z_r = x @ V_r^T ([M, rank_r])
            zr_name = f"{node.name}__res_zr"
            vals[zr_name] = IRValue(
                name=zr_name,
                shape=(M, rank_r),
                mg_dtype=yv.mg_dtype,
                nbytes=M * rank_r * (4 if yv.mg_dtype == MG_DTYPE_F32 else 2),
                buf_kind=MG_BUF_TRANSIENT,
            )
            vr_f32 = 32 if vr_v.mg_dtype == MG_DTYPE_F32 else 0
            ur_f32 = 32 if ur_v.mg_dtype == MG_DTYPE_F32 else 0
            ops.append(IRNode(
                MG_OP_WCODEC_LINEAR, yv.mg_dtype,
                inputs=[resolve(x_n), resolve(vr_n), None, None, None],
                outputs=[zr_name],
                u=[M, rank_r, K, int(StorageCodec.BF16), int(ExecCodomain.SIMD_GEMV), 0, vr_f32, 0],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            # 3. Accumulate residual y += z_r @ U_r^T (accum_out=1, softcap epilogue, optional AllReduce publish!)
            u1_b4b = _single_user_chain(node)
            if world_size > 1 and u1_b4b is not None and _is_op(u1_b4b, "mesh::all_reduce_sum", "c10d_functional::all_reduce"):
                consumed.add(u1_b4b)
                cid_spec_b4b = (M * N, _dtype_itemsize(yv.mg_dtype), wm_int, 0)
                ops.append(IRNode(
                    MG_OP_WCODEC_LINEAR_PUBLISH, yv.mg_dtype,
                    inputs=[zr_name, resolve(ur_n), None, None, node.name],
                    outputs=[node.name],
                    u=[M, N, rank_r, int(StorageCodec.BF16), int(ExecCodomain.SIMD_GEMV), 1, ur_f32, 0],
                    f=[softcap, 0.0, 0.0, 0.0],
                    crossing_spec=cid_spec_b4b,
                ))
                _emit_crossing_tail(node.name, yv, M, N, u1_b4b)
                continue
            ops.append(IRNode(
                MG_OP_WCODEC_LINEAR, yv.mg_dtype,
                inputs=[zr_name, resolve(ur_n), None, None, node.name],
                outputs=[node.name],
                u=[M, N, rank_r, int(StorageCodec.BF16), int(ExecCodomain.SIMD_GEMV), 1, ur_f32, 0],
                f=[softcap, 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Pattern B4c: Uniform Decay-Aware ΣΔ Recurrent Carry Step ----
        if _is_op(node, "mesh::recurrent_carry_step"):
            hb_n, hcq_n, hcs_n, u_n = node.args[:4]
            dec_n = node.args[4] if len(node.args) > 4 else node.kwargs.get("decay", None)
            omd = bool(node.args[5]) if len(node.args) > 5 else bool(node.kwargs.get("one_minus_decay", False))
            hb_v = vals[resolve(hb_n)]
            D = int(hb_v.shape[-1])
            M = int(math.prod(hb_v.shape[:-1]))
            n_blk = (D + 63) // 64
            gi_b = gi_q = gi_s = None
            for usr in node.users:
                if usr.op == "call_function" and getattr(usr.target, "__name__", "") == "getitem":
                    idx_g = int(usr.args[1])
                    if idx_g == 0:
                        gi_b = usr
                    elif idx_g == 1:
                        gi_q = usr
                    elif idx_g == 2:
                        gi_s = usr
            ob_nm = gi_b.name if gi_b is not None else f"{node.name}__hb"
            oq_nm = gi_q.name if gi_q is not None else f"{node.name}__hcq"
            os_nm = gi_s.name if gi_s is not None else f"{node.name}__hcs"
            if gi_b is not None:
                consumed.add(gi_b)
                ensure_val(gi_b)
            else:
                vals[ob_nm] = IRValue(ob_nm, hb_v.shape, MG_DTYPE_BF16, M * D * 2)
            if gi_q is not None:
                consumed.add(gi_q)
                ensure_val(gi_q)
            else:
                vals[oq_nm] = IRValue(oq_nm, hb_v.shape, MG_DTYPE_U32, M * D)
            if gi_s is not None:
                consumed.add(gi_s)
                ensure_val(gi_s)
            else:
                vals[os_nm] = IRValue(os_nm, (*hb_v.shape[:-1], n_blk), MG_DTYPE_F16, M * n_blk * 2)
            ops.append(IRNode(
                MG_OP_RECURRENT_CARRY_STEP, MG_DTYPE_BF16,
                inputs=[resolve(hb_n), resolve_opt(hcq_n), resolve_opt(hcs_n), resolve(u_n), resolve_opt(dec_n)],
                outputs=[ob_nm, oq_nm, os_nm],
                u=[M, D, 4 if omd else 0, 0, 0, 0, 0, 0],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Pattern B4: Mixed-Tier BlockSplit Linear -> lowered by PassAutoBlockSplitLinear ----
        if _is_op(node, "mesh::block_split_linear"):
            (x_n, perm_n, wb_n, sb_n, wm_n, sm_n, wh_n, k_bulk, k_mid, k_hp, bulk_c, mid_c, softcap) = node.args[:13]
            wb_meta_n = node.args[13] if len(node.args) > 13 else node.kwargs.get("w_bulk_meta", None)
            wm_meta_n = node.args[14] if len(node.args) > 14 else node.kwargs.get("w_mid_meta", None)
            depth_idx = int(node.args[15]) if len(node.args) > 15 else int(node.kwargs.get("depth_idx", 0))
            yv = ensure_val(node)
            M = math.prod(yv.shape[:-1])
            N = yv.shape[-1]
            k_tot = int(k_bulk) + int(k_mid) + int(k_hp)
            plan = AS5BlockSplitPlan(
                k_total=k_tot,
                k_local=k_tot,
                k_bulk=int(k_bulk),
                k_mid=int(k_mid),
                k_hp=int(k_hp),
                bulk_codec=StorageCodec(int(bulk_c)),
                mid_codec=StorageCodec(int(mid_c)),
                hp_codec=StorageCodec.BF16,
                tp_size=max(1, int(world_size)),
                tp_rank=int(rank),
                perm_indices=tuple(range(k_tot)),
                predicted_us=0.0,
                predicted_snr_db=30.0,
            )
            u1_bs = _single_user_chain(node)
            fuse_bs_ar = u1_bs is not None and _is_op(u1_bs, "mesh::all_reduce_sum", "c10d_functional::all_reduce")
            ops.append(IRNode(
                MG_OP_WCODEC_LINEAR, yv.mg_dtype,
                inputs=[resolve(x_n), resolve_opt(wb_n), resolve_opt(sb_n)],
                outputs=[node.name],
                u=[M, N, k_tot, int(bulk_c), int(ExecCodomain.AUTO), 0, 0, 0],
                f=[float(softcap), 0.0, 0.0, 0.0],
                attrs={
                    "block_split": True,
                    "block_split_plan": plan,
                    "block_split_fuse_publish": bool(fuse_bs_ar and world_size > 1),
                    "antithetic_depth_idx": depth_idx & 63,
                    "perm_buf": resolve_opt(perm_n),
                    "w_bulk_buf": resolve_opt(wb_n),
                    "s_bulk_buf": resolve_opt(sb_n),
                    "w_bulk_meta_buf": resolve_opt(wb_meta_n),
                    "w_mid_buf": resolve_opt(wm_n),
                    "s_mid_buf": resolve_opt(sm_n),
                    "w_mid_meta_buf": resolve_opt(wm_meta_n),
                    "w_hp_buf": resolve_opt(wh_n),
                    "s_hp_buf": None,
                },
            ))
            if fuse_bs_ar:
                assert u1_bs is not None
                consumed.add(u1_bs)
                cid_spec_bs = (M * N, _dtype_itemsize(yv.mg_dtype), wm_int, 0) if world_size > 1 else None
                _emit_crossing_tail(node.name, yv, M, N, u1_bs, published=0, crossing_spec=cid_spec_bs)
            continue

        # ---- Pattern B5: Routed MoE Grouped Weight-Codec FFN ----
        if _is_op(node, "mesh::moe_routed_wcodec"):
            (x_n, rw_n, rb_n, wgu_n, sgu_n, wd_n, sd_n, top_k, route_scale, codec_id, g_cap, u_cap) = node.args[:12]
            yv = ensure_val(node)
            M = math.prod(yv.shape[:-1])
            D = yv.shape[-1]
            n_experts = vals[resolve(rw_n)].shape[0]
            inter_dim = vals[resolve(wgu_n)].shape[1] // 2
            u1_m = _single_user_chain(node)
            if world_size > 1 and u1_m is not None and _is_op(u1_m, "mesh::all_reduce_sum", "c10d_functional::all_reduce"):
                consumed.add(u1_m)
                cid_spec_m = (M * D, _dtype_itemsize(yv.mg_dtype), wm_int, 0)
                ops.append(IRNode(
                    MG_OP_MOE_GROUPED_WCODEC_PUBLISH, yv.mg_dtype,
                    inputs=[resolve(x_n), resolve(rw_n), resolve(wgu_n), resolve_opt(sgu_n), resolve(wd_n), resolve_opt(sd_n), resolve_opt(rb_n)],
                    outputs=[node.name],
                    u=[M, D, n_experts, int(top_k), int(codec_id), 0, 1 if rb_n is not None else 0, inter_dim],
                    f=[0.0, float(route_scale), float(g_cap), float(u_cap)],
                    crossing_spec=cid_spec_m,
                    attrs={"codec": StorageCodec(int(codec_id)), "router_bias_buf": resolve_opt(rb_n)},
                ))
                _emit_crossing_tail(node.name, yv, M, D, u1_m)
                continue
            ops.append(IRNode(
                MG_OP_MOE_GROUPED_WCODEC, yv.mg_dtype,
                inputs=[resolve(x_n), resolve(rw_n), resolve(wgu_n), resolve_opt(sgu_n), resolve(wd_n), resolve_opt(sd_n), resolve_opt(rb_n)],
                outputs=[node.name],
                u=[M, D, n_experts, int(top_k), int(codec_id), int(ExecCodomain.AUTO), 1 if rb_n is not None else 0, inter_dim],
                f=[0.0, float(route_scale), float(g_cap), float(u_cap)],
                attrs={"codec": StorageCodec(int(codec_id)), "router_bias_buf": resolve_opt(rb_n)},
            ))
            continue

        if _is_op(node, "mesh::inkling2_moe_wcodec"):
            (x_n, rw_n, rb_n, wgu_n, sgu_n, mgu_n, wd_n, sd_n, md_n, top_k, route_scale, codec_id, r_mode, g_cap, u_cap) = node.args[:15]
            yv = ensure_val(node)
            M = math.prod(yv.shape[:-1])
            D = yv.shape[-1]
            n_experts = vals[resolve(rw_n)].shape[0]
            inter_dim = vals[resolve(wgu_n)].shape[1] // 2
            r_flags = (1 if rb_n is not None else 0) | ((int(r_mode) & 1) << 1)
            u1 = _single_user_chain(node)
            if world_size > 1 and u1 is not None and _is_op(u1, "mesh::all_reduce_sum", "c10d_functional::all_reduce"):
                consumed.add(u1)
                cid_spec = (M * D, _dtype_itemsize(yv.mg_dtype), wm_int, 0)
                ops.append(IRNode(
                    MG_OP_MOE_GROUPED_WCODEC_PUBLISH, yv.mg_dtype,
                    inputs=[
                        resolve(x_n), resolve(rw_n), resolve(wgu_n), resolve_opt(sgu_n),
                        resolve(wd_n), resolve_opt(sd_n), resolve_opt(rb_n),
                        resolve_opt(mgu_n), resolve_opt(md_n),
                    ],
                    outputs=[node.name],
                    u=[M, D, n_experts, int(top_k), int(codec_id), 0, r_flags, inter_dim],
                    f=[0.0, float(route_scale), float(g_cap), float(u_cap)],
                    crossing_spec=cid_spec,
                    attrs={"codec": StorageCodec(int(codec_id)), "router_bias_buf": resolve_opt(rb_n)},
                ))
                _emit_crossing_tail(node.name, yv, M, D, u1)
                continue
            ops.append(IRNode(
                MG_OP_MOE_GROUPED_WCODEC, yv.mg_dtype,
                inputs=[
                    resolve(x_n), resolve(rw_n), resolve(wgu_n), resolve_opt(sgu_n),
                    resolve(wd_n), resolve_opt(sd_n), resolve_opt(rb_n),
                    resolve_opt(mgu_n), resolve_opt(md_n),
                ],
                outputs=[node.name],
                u=[M, D, n_experts, int(top_k), int(codec_id), int(ExecCodomain.AUTO), r_flags, inter_dim],
                f=[0.0, float(route_scale), float(g_cap), float(u_cap)],
                attrs={"codec": StorageCodec(int(codec_id)), "router_bias_buf": resolve_opt(rb_n)},
            ))
            continue

        if _is_op(node, "mesh::mp_norm"):
            x_n, eps = node.args[:2]
            ov = ensure_val(node)
            rows = math.prod(ov.shape[:-1])
            dim = ov.shape[-1]
            ops.append(IRNode(
                MG_OP_MP_NORM, ov.mg_dtype,
                inputs=[resolve(x_n)],
                outputs=[node.name],
                u=[rows, dim, rows, 0, 0, 0, 0, 0],
                f=[float(eps), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::loop_gate_norm"):
            dest_n, msg_n, gain_n, forg_n, nw_n, eps = node.args[:6]
            ov = ensure_val(node)
            rows = math.prod(ov.shape[:-1])
            dim = ov.shape[-1]
            ops.append(IRNode(
                MG_OP_LOOP_GATE_NORM, ov.mg_dtype,
                inputs=[resolve(dest_n), resolve(msg_n), resolve(gain_n), resolve(forg_n), resolve(nw_n)],
                outputs=[node.name],
                u=[rows, dim, 0, 0, 0, 0, 0, 0],
                f=[float(eps), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::inkling2_qkvr_prep"):
            (q_n, k_n, v_n, r_n, qs_n, rs_n, tau_n, h_q, h_kv, hd, d_rel, qk_clip, rel_clip, eps) = node.args[:14]
            tau_n_floor = float(node.args[14]) if len(node.args) > 14 else float(node.kwargs.get("tau_n_floor", 0.0))
            tau_alpha = float(node.args[15]) if len(node.args) > 15 else float(node.kwargs.get("tau_alpha", 0.0))
            t_len = vals[resolve(q_n)].shape[0]
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            out_names = []
            def_shapes = [(t_len, int(h_q), int(hd)), (t_len, int(h_kv), int(hd)), (t_len, int(h_kv), int(hd)), (t_len, int(h_q), int(d_rel))]
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh = def_shapes[gi]
                    vals[nm] = IRValue(nm, sh, MG_DTYPE_BF16, math.prod(sh) * 2)
                    out_names.append(nm)
            tau_mode = 2 if (tau_n is not None and tau_alpha > 0.0 and tau_n_floor > 0.0) else (1 if tau_n is not None else 0)
            ops.append(IRNode(
                MG_OP_INKLING2_QKVR_PREP, MG_DTYPE_BF16,
                inputs=[resolve(q_n), resolve(k_n), resolve(v_n), resolve_opt(r_n), resolve(qs_n), resolve_opt(rs_n), resolve_opt(tau_n)],
                outputs=out_names,
                u=[t_len, int(h_q), int(h_kv), int(hd), int(d_rel), tau_mode, int(tau_n_floor) if tau_mode == 2 else 0, 0],
                f=[float(qk_clip), float(rel_clip), float(eps), float(tau_alpha) if tau_mode == 2 else 0.0],
            ))
            continue

        # ---- Inkling-2 AOT Metal 4 Backward & Dense-Attention Lowerings ----
        if _is_op(node, "mesh::linear_dx"):
            dy_n, w_n = node.args[:2]
            ov = ensure_val(node)
            wv = vals[resolve(w_n)]
            M = math.prod(ov.shape[:-1])
            K_in = int(wv.shape[1])
            N_out = int(wv.shape[0])
            ops.append(IRNode(
                MG_OP_LINEAR_DX, ov.mg_dtype,
                inputs=[resolve(dy_n), resolve(w_n)],
                outputs=[node.name],
                u=[M, K_in, N_out, 0, 0, 0, 0, 0],
            ))
            continue

        if _is_op(node, "mesh::rms_norm_bwd"):
            dy_n, x_n, w_n, eps = node.args[:4]
            ov = ensure_val(node)
            M = math.prod(ov.shape[:-1])
            D = ov.shape[-1]
            ops.append(IRNode(
                MG_OP_RMS_NORM_BWD, ov.mg_dtype,
                inputs=[resolve(dy_n), resolve(x_n), resolve_opt(w_n)],
                outputs=[node.name],
                u=[M, D, 0, 0, 0, 0, 0, 0],
                f=[float(eps), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::attn_res_mix_bwd"):
            (stk_n, lst_n, add_n, q_n, nw_n, dy_n, eps, norm_vals) = node.args[:8]
            lst_sh = _node_shape_dtype(lst_n)[0]
            q_sh = _node_shape_dtype(q_n)[0]
            _, dy_mg_dt = _node_shape_dtype(dy_n)
            stk_sh = _node_shape_dtype(stk_n)[0] if stk_n is not None else None
            num_blocks = int(stk_sh[0]) if (stk_sh is not None and len(stk_sh) >= 3) else (1 if stk_sh is not None else 0)
            T = int(lst_sh[0])
            D = int(lst_sh[1])
            Q_streams = int(q_sh[0]) if len(q_sh) >= 2 else 1
            outs_g = [None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 3:
                        outs_g[gi] = uu
            out_names: list[Optional[str]] = []
            want = [stk_n is not None, True, add_n is not None]
            def_shapes = [
                tuple(stk_sh) if stk_sh is not None else (1,),
                (T, D),
                (T, D) if add_n is not None else (1,),
            ]
            for gi in range(3):
                if outs_g[gi] is not None and want[gi]:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                elif want[gi]:
                    nm = f"{node.name}__o{gi}"
                    sh = def_shapes[gi]
                    vals[nm] = IRValue(nm, sh, MG_DTYPE_BF16, math.prod(sh) * 2)
                    out_names.append(nm)
                else:
                    if outs_g[gi] is not None:
                        consumed.add(outs_g[gi])
                        ensure_val(outs_g[gi])
                    out_names.append(None)
            ops.append(IRNode(
                MG_OP_ATTN_RES_MIX_BWD, dy_mg_dt,
                inputs=[resolve_opt(stk_n), resolve(lst_n), resolve_opt(add_n), resolve(q_n), resolve_opt(nw_n), resolve(dy_n)],
                outputs=out_names,
                u=[num_blocks, T, D, 1 if bool(norm_vals) else 0, Q_streams, 0, 0, 0],
                f=[float(eps), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::loop_gate_norm_bwd"):
            (dy_n, dest_n, msg_n, gain_n, forg_n, nw_n, eps) = node.args[:7]
            d_sh = _node_shape_dtype(dest_n)[0]
            T = math.prod(d_sh[:-1])
            D = int(d_sh[-1])
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            out_names = []
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    vals[nm] = IRValue(nm, d_sh, MG_DTYPE_BF16, math.prod(d_sh) * 2)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_LOOP_GATE_NORM_BWD, MG_DTYPE_BF16,
                inputs=[resolve(dy_n), resolve(dest_n), resolve(msg_n), resolve(gain_n), resolve(forg_n), resolve(nw_n)],
                outputs=out_names,
                u=[T, D, 0, 0, 0, 0, 0, 0],
                f=[float(eps), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::sconv_bwd"):
            (dy_n, sw_n, dw_n, x_n, h_dyn, is_dyn, k_major, no_res, inv_norm) = node.args[:9]
            dy_sh = _node_shape_dtype(dy_n)[0]
            if len(dy_sh) == 3:
                sc_b, sc_t, sc_c = int(dy_sh[0]), int(dy_sh[1]), int(dy_sh[2])
            else:
                sc_b, sc_t, sc_c = 1, int(dy_sh[0]), int(dy_sh[1])
            flags = (1 if bool(is_dyn) else 0) | (2 if bool(k_major) else 0) | (4 if bool(no_res) else 0)
            outs_g = [None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            out_names = []
            if outs_g[0] is not None:
                consumed.add(outs_g[0])
                ensure_val(outs_g[0])
                out_names.append(outs_g[0].name)
            else:
                nm = f"{node.name}__o0"
                vals[nm] = IRValue(nm, dy_sh, MG_DTYPE_BF16, math.prod(dy_sh) * 2)
                out_names.append(nm)
            if bool(is_dyn) and dw_n is not None and outs_g[1] is not None:
                consumed.add(outs_g[1])
                ensure_val(outs_g[1])
                out_names.append(outs_g[1].name)
            else:
                if outs_g[1] is not None:
                    consumed.add(outs_g[1])
                    ensure_val(outs_g[1])
                out_names.append(None)
            ops.append(IRNode(
                MG_OP_SCONV_BWD, MG_DTYPE_BF16,
                inputs=[resolve(dy_n), resolve(sw_n), resolve_opt(dw_n), resolve_opt(x_n)],
                outputs=out_names,
                u=[sc_b, sc_t, sc_c, int(h_dyn), flags, 0, 0, 0],
                f=[float(inv_norm), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::inkling2_qkvr_prep_bwd"):
            (qi_n, ki_n, vi_n, ri_n, qsc_n, rsc_n, tau_n, dqo_n, dko_n, dvo_n, dro_n,
             h_q, h_kv, hd, d_rel, qk_clip, rel_clip, eps) = node.args[:18]
            t_len = int(_node_shape_dtype(qi_n)[0][0])
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            in_ns = [qi_n, ki_n, vi_n, ri_n]
            out_names = []
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh = _node_shape_dtype(in_ns[gi])[0]
                    vals[nm] = IRValue(nm, sh, MG_DTYPE_BF16, math.prod(sh) * 2)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_INKLING2_QKVR_PREP_BWD, MG_DTYPE_BF16,
                inputs=[
                    resolve(qi_n), resolve(ki_n), resolve(vi_n), resolve_opt(ri_n),
                    resolve(qsc_n), resolve_opt(rsc_n), resolve_opt(tau_n),
                    resolve(dqo_n), resolve(dko_n), resolve(dvo_n), resolve_opt(dro_n),
                ],
                outputs=out_names,
                u=[t_len, int(h_q), int(h_kv), int(hd), int(d_rel), 0, 0, 0],
                f=[float(qk_clip), float(rel_clip), float(eps), 0.0],
            ))
            continue

        if _is_op(node, "mesh::inkling2_dense_attn_fwd"):
            (q_n, k_n, v_n, rt_n, g_n, sk_n, sw, is_loc, scale, write_ag) = node.args[:10]
            q_sh = _node_shape_dtype(q_n)[0]
            k_sh = _node_shape_dtype(k_n)[0]
            rt_sh = _node_shape_dtype(rt_n)[0]
            T, H_q, D = int(q_sh[0]), int(q_sh[1]), int(q_sh[2])
            H_kv = int(k_sh[1])
            rel_ext = int(rt_sh[-1])
            outs_g = [None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 3:
                        outs_g[gi] = uu
            out_names = []
            def_specs = [((T, H_q, D), MG_DTYPE_BF16, 2), ((T, H_q), MG_DTYPE_F32, 4), ((H_q, T, T), MG_DTYPE_BF16, 2)]
            for gi in range(3):
                if gi == 2 and not bool(write_ag):
                    if outs_g[gi] is not None:
                        consumed.add(outs_g[gi])
                        ensure_val(outs_g[gi])
                    out_names.append(None)
                elif outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_INKLING2_DENSE_ATTN_FWD, MG_DTYPE_BF16,
                inputs=[resolve(q_n), resolve(k_n), resolve(v_n), resolve(rt_n), resolve(g_n), resolve(sk_n)],
                outputs=out_names,
                u=[T, H_q, H_kv, D, rel_ext, int(sw), 1 if bool(is_loc) else 0, 0],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::inkling2_dense_attn_bwd_q"):
            (q_n, k_n, v_n, rt_n, g_n, sk_n, lse_n, dg_n, dag_n, sw, is_loc, scale) = node.args[:12]
            q_sh = _node_shape_dtype(q_n)[0]
            k_sh = _node_shape_dtype(k_n)[0]
            rt_sh = _node_shape_dtype(rt_n)[0]
            T, H_q, D = int(q_sh[0]), int(q_sh[1]), int(q_sh[2])
            H_kv = int(k_sh[1])
            rel_ext = int(rt_sh[-1])
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            def_shapes = [q_sh, rt_sh, _node_shape_dtype(g_n)[0], _node_shape_dtype(sk_n)[0]]
            out_names = []
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh = def_shapes[gi]
                    vals[nm] = IRValue(nm, sh, MG_DTYPE_BF16, math.prod(sh) * 2)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_INKLING2_DENSE_ATTN_BWD_Q, MG_DTYPE_BF16,
                inputs=[
                    resolve(q_n), resolve(k_n), resolve(v_n), resolve(rt_n),
                    resolve(g_n), resolve(sk_n), resolve(lse_n), resolve(dg_n), resolve_opt(dag_n),
                ],
                outputs=out_names,
                u=[T, H_q, H_kv, D, rel_ext, int(sw), 1 if bool(is_loc) else 0, 0],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::inkling2_dense_attn_bwd_kv"):
            (q_n, k_n, v_n, rt_n, g_n, sk_n, lse_n, dg_n, dag_n, gf_n, sw, is_loc, scale) = node.args[:13]
            q_sh = _node_shape_dtype(q_n)[0]
            k_sh = _node_shape_dtype(k_n)[0]
            rt_sh = _node_shape_dtype(rt_n)[0]
            T, H_q, D = int(q_sh[0]), int(q_sh[1]), int(q_sh[2])
            H_kv = int(k_sh[1])
            rel_ext = int(rt_sh[-1])
            outs_g = [None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            out_names = []
            for gi in range(2):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    vals[nm] = IRValue(nm, k_sh, MG_DTYPE_BF16, math.prod(k_sh) * 2)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_INKLING2_DENSE_ATTN_BWD_KV, MG_DTYPE_BF16,
                inputs=[
                    resolve(q_n), resolve(k_n), resolve(v_n), resolve(rt_n),
                    resolve(g_n), resolve(sk_n), resolve(lse_n), resolve(dg_n),
                    resolve_opt(dag_n), resolve(gf_n),
                ],
                outputs=out_names,
                u=[T, H_q, H_kv, D, rel_ext, int(sw), 1 if bool(is_loc) else 0, 0],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::inkling2_moe_wcodec_bwd"):
            (x_n, dy_n, rw_n, rb_n, wgu_n, sgu_n, mgu_n, wd_n, sd_n, md_n,
             top_k, route_scale, codec_id, g_cap, u_cap) = node.args[:15]
            ov = ensure_val(node)
            M = math.prod(ov.shape[:-1])
            D = int(ov.shape[-1])
            n_experts = int(_node_shape_dtype(rw_n)[0][0])
            inter_dim = int(_node_shape_dtype(wgu_n)[0][1]) // 2
            ops.append(IRNode(
                MG_OP_MOE_GROUPED_WCODEC_BWD, ov.mg_dtype,
                inputs=[
                    resolve(x_n), resolve(dy_n), resolve(rw_n),
                    resolve(wgu_n), resolve(sgu_n), resolve(wd_n), resolve(sd_n),
                    resolve_opt(rb_n), resolve_opt(mgu_n), resolve_opt(md_n),
                ],
                outputs=[node.name],
                u=[M, D, n_experts, int(top_k), int(codec_id), 0, 0, inter_dim],
                f=[0.0, float(route_scale), float(g_cap), float(u_cap)],
            ))
            continue

        if _is_op(node, "mesh::lm_head_ce_bwd"):
            (fh_n, uw_n, tg_n, cw_n, softcap) = node.args[:5]
            fh_sh = _node_shape_dtype(fh_n)[0]
            uw_sh = _node_shape_dtype(uw_n)[0]
            T, D = int(fh_sh[0]), int(fh_sh[1])
            V = int(uw_sh[0])
            outs_g = [None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 3:
                        outs_g[gi] = uu
            def_specs = [((T, D), MG_DTYPE_BF16, 2), ((T,), MG_DTYPE_F32, 4), ((T,), MG_DTYPE_F32, 4)]
            out_names = []
            for gi in range(3):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_LM_HEAD_CE_BWD, MG_DTYPE_BF16,
                inputs=[resolve(fh_n), resolve(uw_n), resolve(tg_n), resolve(cw_n)],
                outputs=out_names,
                u=[T, D, V, 0, 0, 0, 0, 0],
                f=[float(softcap), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::vocab_grad_top1"):
            (ge_n, ew_n, ci_n, em_n, av_n, fh_n, uw_n, lp_n, use_flu, min_lp, softcap) = node.args[:11]
            ge_sh = _node_shape_dtype(ge_n)[0]
            ew_sh = _node_shape_dtype(ew_n)[0]
            T, D = int(ge_sh[0]), int(ge_sh[1])
            V = int(ew_sh[0])
            outs_g = [None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            def_specs = [((T,), MG_DTYPE_I32, 4), ((T,), MG_DTYPE_F32, 4)]
            out_names = []
            for gi in range(2):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_VOCAB_GRAD_TOP1, MG_DTYPE_BF16,
                inputs=[
                    resolve(ge_n), resolve(ew_n), resolve(ci_n), resolve(em_n), resolve(av_n),
                    resolve_opt(fh_n), resolve_opt(uw_n), resolve_opt(lp_n),
                ],
                outputs=out_names,
                u=[T, D, V, 1 if bool(use_flu) else 0, 0, 0, 0, 0],
                f=[float(min_lp), float(softcap), 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::inkling2_split_attn_fwd"):
            (qs_n, kp_n, vp_n, ks_n, vs_n, rt_n, g_n, sk_n, sw, is_loc, scale, write_ag, write_op) = node.args[:13]
            c_start = int(node.args[13]) if len(node.args) > 13 else int(node.kwargs.get("c_start", 0))
            c_end = int(node.args[14]) if len(node.args) > 14 else int(node.kwargs.get("c_end", 0))
            cp_n = node.args[15] if len(node.args) > 15 else node.kwargs.get("cur_pos", None)
            qs_sh = _node_shape_dtype(qs_n)[0]
            kp_sh = _node_shape_dtype(kp_n)[0]
            rt_sh = _node_shape_dtype(rt_n)[0]
            S_len, H_q, D = int(qs_sh[0]), int(qs_sh[1]), int(qs_sh[2])
            P_len, H_kv = int(kp_sh[0]), int(kp_sh[1])
            rel_ext = int(rt_sh[-1])
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            def_specs = [
                ((S_len, H_q, D), MG_DTYPE_BF16, 2),
                ((S_len, H_q), MG_DTYPE_F32, 4),
                ((H_q, S_len, P_len + S_len), MG_DTYPE_BF16, 2),
                ((S_len, H_q, D), MG_DTYPE_BF16, 2),
            ]
            out_names: list[str | None] = []
            for gi in range(4):
                if (gi == 2 and not bool(write_ag)) or (gi == 3 and not bool(write_op)):
                    if outs_g[gi] is not None:
                        consumed.add(outs_g[gi])
                    out_names.append(None)
                elif outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            u6 = (int(sw) & 0xFFFF) | ((1 if bool(is_loc) else 0) << 16)
            u7 = (c_start & 0xFFFF) | ((c_end & 0xFFFF) << 16)
            ops.append(IRNode(
                MG_OP_INKLING2_SPLIT_ATTN_FWD, MG_DTYPE_BF16,
                inputs=[resolve(qs_n), resolve(kp_n), resolve(vp_n), resolve(ks_n), resolve(vs_n),
                        resolve(rt_n), resolve(g_n), resolve(sk_n), resolve_opt(cp_n)],
                outputs=out_names,
                u=[P_len, S_len, H_q, H_kv, D, rel_ext, u6, u7],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::inkling2_split_attn_bwd_q"):
            (qs_n, kp_n, vp_n, ks_n, vs_n, rt_n, g_n, sk_n, lse_n, dg_n, dag_n, dop_n, sw, is_loc, scale) = node.args[:15]
            c_start = int(node.args[15]) if len(node.args) > 15 else int(node.kwargs.get("c_start", 0))
            c_end = int(node.args[16]) if len(node.args) > 16 else int(node.kwargs.get("c_end", 0))
            qs_sh = _node_shape_dtype(qs_n)[0]
            kp_sh = _node_shape_dtype(kp_n)[0]
            rt_sh = _node_shape_dtype(rt_n)[0]
            S_len, H_q, D = int(qs_sh[0]), int(qs_sh[1]), int(qs_sh[2])
            P_len, H_kv = int(kp_sh[0]), int(kp_sh[1])
            rel_ext = int(rt_sh[-1])
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            def_shapes = [qs_sh, rt_sh, _node_shape_dtype(g_n)[0], _node_shape_dtype(sk_n)[0]]
            out_names = []
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh = def_shapes[gi]
                    vals[nm] = IRValue(nm, sh, MG_DTYPE_BF16, math.prod(sh) * 2)
                    out_names.append(nm)
            u6 = (int(sw) & 0xFFFF) | ((1 if bool(is_loc) else 0) << 16)
            u7 = (c_start & 0xFFFF) | ((c_end & 0xFFFF) << 16)
            ops.append(IRNode(
                MG_OP_INKLING2_SPLIT_ATTN_BWD_Q, MG_DTYPE_BF16,
                inputs=[resolve(qs_n), resolve(kp_n), resolve(vp_n), resolve(ks_n), resolve(vs_n),
                        resolve(rt_n), resolve(g_n), resolve(sk_n), resolve(lse_n), resolve(dg_n),
                        resolve_opt(dag_n), resolve_opt(dop_n)],
                outputs=out_names,
                u=[P_len, S_len, H_q, H_kv, D, rel_ext, u6, u7],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::inkling2_split_attn_bwd_kv"):
            (qs_n, kp_n, vp_n, ks_n, vs_n, rt_n, g_n, sk_n, lse_n, dg_n, dag_n, dop_n,
             dkp_n, dvp_n, sw, is_loc, scale) = node.args[:17]
            accum_kv_p = bool(node.args[17]) if len(node.args) > 17 else bool(node.kwargs.get("accum_kv_p", True))
            c_start = int(node.args[18]) if len(node.args) > 18 else int(node.kwargs.get("c_start", 0))
            c_end = int(node.args[19]) if len(node.args) > 19 else int(node.kwargs.get("c_end", 0))
            qs_sh = _node_shape_dtype(qs_n)[0]
            kp_sh = _node_shape_dtype(kp_n)[0]
            ks_sh = _node_shape_dtype(ks_n)[0]
            rt_sh = _node_shape_dtype(rt_n)[0]
            S_len, H_q, D = int(qs_sh[0]), int(qs_sh[1]), int(qs_sh[2])
            P_len, H_kv = int(kp_sh[0]), int(kp_sh[1])
            rel_ext = int(rt_sh[-1])
            outs_g = [None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            suf_out_names = []
            for gi in range(2):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    suf_out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    vals[nm] = IRValue(nm, ks_sh, MG_DTYPE_BF16, math.prod(ks_sh) * 2)
                    suf_out_names.append(nm)
            u6 = (int(sw) & 0xFFFF) | ((1 if bool(is_loc) else 0) << 16) | ((4 if accum_kv_p else 0) << 24)
            u7 = (c_start & 0xFFFF) | ((c_end & 0xFFFF) << 16)
            ops.append(IRNode(
                MG_OP_INKLING2_SPLIT_ATTN_BWD_KV, MG_DTYPE_BF16,
                inputs=[resolve(qs_n), resolve(kp_n), resolve(vp_n), resolve(ks_n), resolve(vs_n),
                        resolve(rt_n), resolve(g_n), resolve(sk_n), resolve(lse_n), resolve(dg_n),
                        resolve_opt(dag_n), resolve_opt(dop_n)],
                outputs=[resolve(dkp_n), resolve(dvp_n), suf_out_names[0], suf_out_names[1]],
                u=[P_len, S_len, H_q, H_kv, D, rel_ext, u6, u7],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::vocab_boltzmann_sample"):
            (ge_n, ew_n, ci_n, em_n, av_n, fh_n, uw_n, lp_n, sd_n, beta, inv_tp, softcap) = node.args[:12]
            grad_clip = float(node.args[12]) if len(node.args) > 12 else float(node.kwargs.get("grad_clip", 12.0))
            prev_shift = bool(node.args[13]) if len(node.args) > 13 else bool(node.kwargs.get("prev_h_shift", True))
            fh_sh = _node_shape_dtype(fh_n)[0]
            uw_sh = _node_shape_dtype(uw_n)[0]
            T, D = int(fh_sh[0]), int(fh_sh[1])
            V = int(uw_sh[0])
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            def_specs = [
                ((T,), MG_DTYPE_I32, 4),
                ((T,), MG_DTYPE_F32, 4),
                ((T,), MG_DTYPE_F32, 4),
                ((T,), MG_DTYPE_F32, 4),
            ]
            out_names = []
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            has_grad = 1 if (ge_n is not None and ew_n is not None) else 0
            u3 = has_grad | (2 if prev_shift else 0)
            ops.append(IRNode(
                MG_OP_VOCAB_BOLTZMANN_SAMPLE, MG_DTYPE_BF16,
                inputs=[
                    resolve_opt(ge_n), resolve_opt(ew_n), resolve(ci_n), resolve(em_n), resolve(av_n),
                    resolve(fh_n), resolve(uw_n), resolve_opt(lp_n), resolve(sd_n),
                ],
                outputs=out_names,
                u=[T, D, V, u3, 0, 0, 0, 0],
                f=[float(beta), float(inv_tp), float(softcap), float(grad_clip)],
            ))
            continue

        if _is_op(node, "mesh::logits_stats_sample"):
            (lg_n, tp_n, tg_n, sd_n, v_sz) = node.args[:5]
            top_k_i = int(node.args[5]) if len(node.args) > 5 else int(node.kwargs.get("top_k", 0))
            lg_sh, lg_dt = _node_shape_dtype(lg_n)
            B_i, V_stride = int(lg_sh[0]), int(lg_sh[1])
            v_sz_i = int(v_sz)
            if v_sz_i <= 0 or v_sz_i > V_stride:
                raise ValueError(f"mesh::logits_stats_sample vocab_size ({v_sz_i}) must satisfy 0 < vocab_size <= V_stride ({V_stride})")
            if top_k_i < 0 or top_k_i > min(64, v_sz_i):
                raise ValueError(f"mesh::logits_stats_sample top_k ({top_k_i}) must be in [0, min(64, {v_sz_i})]")
            mg_dt = MG_DTYPE_F32 if lg_dt == MG_DTYPE_F32 else MG_DTYPE_BF16
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            k_eff = max(1, top_k_i)
            def_specs = [
                ((B_i,), MG_DTYPE_I32, 4),
                ((B_i, 4), MG_DTYPE_F32, 4),
                ((B_i, k_eff), MG_DTYPE_I32, 4),
                ((B_i, k_eff), MG_DTYPE_F32, 4),
            ]
            out_names = []
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_LOGITS_STATS_SAMPLE, mg_dt,
                inputs=[resolve(lg_n), resolve(tp_n), resolve(tg_n), resolve(sd_n)],
                outputs=out_names,
                u=[B_i, int(v_sz), V_stride, top_k_i, 0, 0, 0, 0],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::paged_topp_agcache_pass1"):
            (q_n, r_n, s_n, pool_n, pc_n, po_n, bt_n, rp_n, qp_n, rt_n,
             h_kv, p_sz, k_st, n_vis, pref_l, sw, flg, sc, tp) = node.args[:19]
            q_sh = _node_shape_dtype(q_n)[0]
            r_sh = _node_shape_dtype(r_n)[0]
            rp_sh = _node_shape_dtype(rp_n)[0]
            Q_i, H_q, D_i = int(q_sh[0]), int(q_sh[1]), int(q_sh[2])
            d_rel_i = int(r_sh[2])
            rel_ext_i = int(rp_sh[1])
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            def_specs = [
                ((Q_i, H_q, 4), MG_DTYPE_F32, 4),
                ((Q_i, H_q), MG_DTYPE_F32, 4),
                ((Q_i, H_q), MG_DTYPE_I32, 4),
                ((Q_i, H_q, int(n_vis)), MG_DTYPE_F32, 4),
            ]
            out_names = []
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            u0 = (Q_i & 0xFFFF) | ((H_q & 0xFFFF) << 16)
            u1 = (int(h_kv) & 0xFFFF) | ((d_rel_i & 0xFFFF) << 16)
            u2 = (rel_ext_i & 0xFFFF) | ((int(sw) & 0xFFFF) << 16)
            u7 = (int(flg) & 0xFF) | ((int(p_sz) & 0xFF) << 8)
            ops.append(IRNode(
                MG_OP_PAGED_TOPP_AGCACHE, MG_DTYPE_F32,
                inputs=[
                    resolve(q_n), resolve(r_n), resolve(s_n),
                    resolve(pool_n), resolve(pc_n), resolve(po_n),
                    resolve(bt_n), resolve(rp_n), resolve(qp_n),
                    resolve_opt(rt_n),
                ],
                outputs=out_names,
                u=[u0, u1, u2, D_i, int(k_st), int(n_vis), int(pref_l), u7],
                f=[float(sc), float(tp), 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::paged_topp_agcache_pass2"):
            (pr_n, tau_n, rpt_n, gat_n, pool_n, pc_n, po_n, bt_n, rt_n,
             h_kv, p_sz, k_st, pref_l, flg, e_cap) = node.args[:15]
            pr_sh = _node_shape_dtype(pr_n)[0]
            gat_sh = _node_shape_dtype(gat_n)[0]
            Q_i, H_q, D_i = int(gat_sh[0]), int(gat_sh[1]), int(gat_sh[2])
            n_vis_i = int(pr_sh[2])
            ec_i = max(1, int(e_cap))
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            def_specs = [
                ((ec_i,), MG_DTYPE_I32, 4),
                ((ec_i,), MG_DTYPE_F32, 4),
                ((Q_i, H_q, 5, D_i), MG_DTYPE_F16, 2),
                ((Q_i, H_q, 4), MG_DTYPE_F32, 4),
            ]
            out_names = []
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            u0 = (Q_i & 0xFFFF) | ((H_q & 0xFFFF) << 16)
            u1 = (int(h_kv) & 0xFFFF)
            u7 = (int(flg) & 0xFF) | ((int(p_sz) & 0xFF) << 8) | (1 << 24)
            ops.append(IRNode(
                MG_OP_PAGED_TOPP_AGCACHE, MG_DTYPE_F32,
                inputs=[
                    resolve(pr_n), resolve(tau_n), resolve(rpt_n), resolve(gat_n),
                    resolve(pool_n), resolve(pc_n), resolve(po_n), resolve(bt_n),
                    resolve_opt(rt_n),
                ],
                outputs=out_names,
                u=[u0, u1, 0, D_i, int(k_st), n_vis_i, int(pref_l), u7],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::graph_sinkhorn_compare"):
            (fa_n, ma_n, fb_n, mb_n) = node.args[:4]
            n_it = int(node.args[4]) if len(node.args) > 4 else int(node.kwargs.get("n_iters", 200))
            eps_sc = float(node.args[5]) if len(node.args) > 5 else float(node.kwargs.get("eps_scale", 0.05))
            min_ep = float(node.args[6]) if len(node.args) > 6 else float(node.kwargs.get("min_eps", 1e-4))
            fa_sh, fa_dt = _node_shape_dtype(fa_n)
            fb_sh, fb_dt = _node_shape_dtype(fb_n)
            C_i, Na_i, D_i = int(fa_sh[0]), int(fa_sh[1]), int(fa_sh[2])
            Nb_i = int(fb_sh[1])
            mg_dt = MG_DTYPE_F16 if fa_dt == MG_DTYPE_F16 else (MG_DTYPE_BF16 if fa_dt == MG_DTYPE_BF16 else MG_DTYPE_F32)
            fa_code = 1 if fa_dt == MG_DTYPE_F16 else (2 if fa_dt == MG_DTYPE_BF16 else 0)
            fb_code = 1 if fb_dt == MG_DTYPE_F16 else (2 if fb_dt == MG_DTYPE_BF16 else 0)
            dt_packed = fa_code | (fb_code << 2) | 0x10
            outs_g = [None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 3:
                        outs_g[gi] = uu
            def_specs = [
                ((C_i, 8), MG_DTYPE_F32, 4),
                ((C_i, Na_i), MG_DTYPE_F32, 4),
                ((C_i, Nb_i), MG_DTYPE_F32, 4),
            ]
            out_names = []
            for gi in range(3):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_GRAPH_SINKHORN_COMPARE, mg_dt,
                inputs=[resolve(fa_n), resolve(ma_n), resolve(fb_n), resolve(mb_n)],
                outputs=out_names,
                u=[C_i, Na_i, Nb_i, D_i, n_it, dt_packed, 0, 0],
                f=[eps_sc, min_ep, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::graph_wl_prop"):
            (cq_n, ck_n, rp_n, ki_n, ms_n, k_lo, k_hi) = node.args[:7]
            alpha_f = float(node.args[7]) if len(node.args) > 7 else float(node.kwargs.get("alpha", 0.5))
            cq_sh, cq_dt = _node_shape_dtype(cq_n)
            ck_sh, ck_dt = _node_shape_dtype(ck_n)
            C_i, Nq_i, D_i = int(cq_sh[0]), int(cq_sh[1]), int(cq_sh[2])
            Nk_i = int(ck_sh[1])
            mg_dt = MG_DTYPE_F16 if cq_dt == MG_DTYPE_F16 else (MG_DTYPE_BF16 if cq_dt == MG_DTYPE_BF16 else MG_DTYPE_F32)
            cq_code = 1 if cq_dt == MG_DTYPE_F16 else (2 if cq_dt == MG_DTYPE_BF16 else 0)
            ck_code = 1 if ck_dt == MG_DTYPE_F16 else (2 if ck_dt == MG_DTYPE_BF16 else 0)
            wl_dt_packed = cq_code | (ck_code << 2) | 0x10
            ensure_val(node)
            ops.append(IRNode(
                MG_OP_GRAPH_SINKHORN_COMPARE, mg_dt,
                inputs=[resolve(cq_n), resolve(ck_n), resolve(rp_n), resolve(ki_n), resolve(ms_n)],
                outputs=[node.name],
                u=[C_i, Nq_i, Nk_i, D_i, int(k_lo), int(k_hi), wl_dt_packed, 1],
                f=[alpha_f, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::tensor_parity_check"):
            a_n, b_n = node.args[0], node.args[1]
            a_sh, a_dt = _node_shape_dtype(a_n)
            _b_sh, b_dt = _node_shape_dtype(b_n)
            n_el = math.prod(int(x) for x in a_sh)
            a_code = 1 if a_dt == MG_DTYPE_F16 else (2 if a_dt == MG_DTYPE_BF16 else 0)
            b_code = 1 if b_dt == MG_DTYPE_F16 else (2 if b_dt == MG_DTYPE_BF16 else 0)
            ensure_val(node)
            ops.append(IRNode(
                MG_OP_GRAPH_SINKHORN_COMPARE, MG_DTYPE_F32,
                inputs=[resolve(a_n), resolve(b_n)],
                outputs=[node.name],
                u=[n_el, a_code, b_code, 0, 0, 0, 0, 2],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Streamed Zero-Copy All-Port Statistics & Structure Induction Lowerings (Opcode 129) ----
        if _is_op(node, "mesh::port_norm_and_diag"):
            kc_n, ki_n, de_n, tr_n = node.args[:4]
            top_p_f = float(node.args[4]) if len(node.args) > 4 else float(node.kwargs.get("top_p", 0.9))
            kc_sh, _ = _node_shape_dtype(kc_n)
            de_sh, _ = _node_shape_dtype(de_n)
            C_i = int(kc_sh[0])
            N_i = int(de_sh[1])
            N2_i = math.prod(int(x) for x in kc_sh[1:])
            outs_g = [None, None, None]
            for uu in node.users:
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 3:
                        outs_g[gi] = uu
            def_specs = [
                ((C_i, N2_i), MG_DTYPE_F32, 4),
                ((C_i, N2_i), MG_DTYPE_F32, 4),
                ((C_i, 10), MG_DTYPE_F32, 4),
            ]
            out_names = []
            for gi in range(3):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_F32,
                inputs=[resolve(kc_n), resolve(ki_n), resolve(de_n), resolve(tr_n)],
                outputs=out_names,
                u=[C_i, N_i, N2_i, 0, 0, 0, 0, 0],
                f=[top_p_f, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::port_tile_induce"):
            ha_n, hi_n, pb_n, vi_n = node.args[:4]
            kn_i = int(node.args[4]) if len(node.args) > 4 else int(node.kwargs.get("k_nbr", 8))
            mv_i = int(node.args[5]) if len(node.args) > 5 else int(node.kwargs.get("max_visit", 48))
            tm_i = int(node.args[6]) if len(node.args) > 6 else int(node.kwargs.get("tile_m", 256))
            mf_f = float(node.args[7]) if len(node.args) > 7 else float(node.kwargs.get("min_frob_sq", 1e-9))
            ha_sh, _ = _node_shape_dtype(ha_n)
            M_i, N2_i = int(ha_sh[0]), int(ha_sh[1])
            outs_g = [None, None, None]
            for uu in node.users:
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 3:
                        outs_g[gi] = uu
            def_specs = [
                ((M_i, 10), MG_DTYPE_F32, 4),
                ((M_i, 3, kn_i), MG_DTYPE_I32, 4),
                ((M_i, 3, kn_i), MG_DTYPE_F32, 4),
            ]
            out_names = []
            for gi in range(3):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_F32,
                inputs=[resolve(ha_n), resolve(hi_n), resolve(pb_n), resolve(vi_n)],
                outputs=out_names,
                u=[M_i, N2_i, kn_i, mv_i & 0xFFFFFFFF, tm_i, 0, 0, 1],
                f=[mf_f, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::port_mutual_knn_cc"):
            ti_n, tv_n, pb_n = node.args[:3]
            kk_i = int(node.args[3]) if len(node.args) > 3 else int(node.kwargs.get("knn_k", 4))
            mc_f = float(node.args[4]) if len(node.args) > 4 else float(node.kwargs.get("min_mutual_cka", 0.65))
            mf_f = float(node.args[5]) if len(node.args) > 5 else float(node.kwargs.get("min_frob_sq", 1e-9))
            ni_i = int(node.args[6]) if len(node.args) > 6 else int(node.kwargs.get("n_iters", 24))
            ti_sh, _ = _node_shape_dtype(ti_n)
            M_i, K_nbr_i = int(ti_sh[0]), int(ti_sh[2])
            ensure_val(node)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_I32,
                inputs=[resolve(ti_n), resolve(tv_n), resolve(pb_n)],
                outputs=[node.name],
                u=[M_i, K_nbr_i, kk_i, ni_i, 0, 0, 0, 2],
                f=[mc_f, mf_f, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::port_cross_pool_tile"):
            kh_n, er_n, vi_n = node.args[:3]
            ko_i = int(node.args[3]) if len(node.args) > 3 else int(node.kwargs.get("k_out", 4))
            tm_i = int(node.args[4]) if len(node.args) > 4 else int(node.kwargs.get("tile_m", 128))
            mer_f = float(node.args[5]) if len(node.args) > 5 else float(node.kwargs.get("min_eff_rank", 2.0))
            mrg_f = float(node.args[6]) if len(node.args) > 6 else float(node.kwargs.get("min_range", 0.05))
            miv_f = float(node.args[7]) if len(node.args) > 7 else float(node.kwargs.get("min_inv_cka", 0.50))
            kh_sh, _ = _node_shape_dtype(kh_n)
            P_i, M_i, N2_i = int(kh_sh[0]), int(kh_sh[1]), int(kh_sh[2])
            outs_g = [None, None, None]
            for uu in node.users:
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 3:
                        outs_g[gi] = uu
            def_specs = [
                ((P_i, P_i), MG_DTYPE_F32, 4),
                ((M_i, 3, ko_i), MG_DTYPE_I32, 4),
                ((M_i, 3, ko_i), MG_DTYPE_F32, 4),
            ]
            out_names = []
            for gi in range(3):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_F32,
                inputs=[resolve(kh_n), resolve(er_n), resolve(vi_n)],
                outputs=out_names,
                u=[P_i, M_i, N2_i, ko_i, tm_i, 0, 0, 3],
                f=[mer_f, mrg_f, miv_f, 0.0],
            ))
            continue

        if _is_op(node, "mesh::depth_softmax_probs"):
            rl_n = node.args[0]
            rl_sh, _ = _node_shape_dtype(rl_n)
            B_i, Q_i, Nb_i, S_i = int(rl_sh[0]), int(rl_sh[1]), int(rl_sh[2]), int(rl_sh[3])
            ensure_val(node)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_F32,
                inputs=[resolve(rl_n)],
                outputs=[node.name],
                u=[B_i, Q_i, Nb_i, S_i, 0, 0, 0, 4],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::moe_topk_select"):
            rl_n, gb_n = node.args[0], node.args[1]
            tk_i = int(node.args[2]) if len(node.args) > 2 else int(node.kwargs.get("top_k", 8))
            rs_f = float(node.args[3]) if len(node.args) > 3 else float(node.kwargs.get("route_scale", 8.0))
            rl_sh, _ = _node_shape_dtype(rl_n)
            _, gb_dt = _node_shape_dtype(gb_n)
            B_i, S_i, E_i = int(rl_sh[0]), int(rl_sh[1]), int(rl_sh[2])
            bias_bf16 = 1 if gb_dt == MG_DTYPE_BF16 else 0
            outs_g = [None, None, None, None]
            for uu in node.users:
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            def_specs = [
                ((B_i, S_i, tk_i), MG_DTYPE_I32, 4),
                ((B_i, S_i, tk_i), MG_DTYPE_F32, 4),
                ((B_i, S_i, tk_i), MG_DTYPE_F32, 4),
                ((E_i,), MG_DTYPE_I32, 4),
            ]
            out_names = []
            for gi in range(4):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_F32,
                inputs=[resolve(rl_n), resolve(gb_n)],
                outputs=out_names,
                u=[B_i * S_i, E_i, tk_i, bias_bf16, 0, 0, 0, 5],
                f=[rs_f, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::port_gather_edge_cka"):
            kh_n, ep_n = node.args[0], node.args[1]
            kh_sh, _ = _node_shape_dtype(kh_n)
            ep_sh, _ = _node_shape_dtype(ep_n)
            P_i, M_i, N2_i = int(kh_sh[0]), int(kh_sh[1]), int(kh_sh[2])
            Es_i = int(ep_sh[0])
            ensure_val(node)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_F32,
                inputs=[resolve(kh_n), resolve(ep_n)],
                outputs=[node.name],
                u=[P_i, M_i, N2_i, Es_i, 0, 0, 0, 6],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::kv_head_splice"):
            kb_n, kd_n, mk_n = node.args[:3]
            kb_sh, kb_dt = _node_shape_dtype(kb_n)
            V_i, P_i, Hk_i, Dh_i = int(kb_sh[0]), int(kb_sh[1]), int(kb_sh[2]), int(kb_sh[3])
            ensure_val(node)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, kb_dt,
                inputs=[resolve(kb_n), resolve(kd_n), resolve(mk_n)],
                outputs=[node.name],
                u=[V_i, P_i, Hk_i, Dh_i, 0, 0, 0, 7],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::eval_obj_discrepancy"):
            kh_n, ep_n, et_n, ew_n, pb_n, pt_n = node.args[:6]
            lr_f = float(node.args[6]) if len(node.args) > 6 else float(node.kwargs.get("lambda_rank", 0.25))
            li_f = float(node.args[7]) if len(node.args) > 7 else float(node.kwargs.get("lambda_inter", 0.25))
            kh_sh, _ = _node_shape_dtype(kh_n)
            ep_sh, _ = _node_shape_dtype(ep_n)
            M_i, N2_i, Eo_i = int(kh_sh[0]), int(kh_sh[1]), int(ep_sh[0])
            outs_g = [None, None]
            for uu in node.users:
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            def_specs = [((Eo_i,), MG_DTYPE_F32, 4), ((6,), MG_DTYPE_F32, 4)]
            out_names = []
            for gi in range(2):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_F32,
                inputs=[resolve(kh_n), resolve(ep_n), resolve(et_n), resolve(ew_n), resolve(pb_n), resolve(pt_n)],
                outputs=out_names,
                u=[M_i, N2_i, Eo_i, 0, 0, 0, 0, 8],
                f=[lr_f, li_f, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::spd_prep_ridge"):
            sb_n = node.args[0]
            rf_f = float(node.args[1]) if len(node.args) > 1 else float(node.kwargs.get("ridge_frac", 0.25))
            me_f = float(node.args[2]) if len(node.args) > 2 else float(node.kwargs.get("min_eps", 1e-6))
            sb_sh, _ = _node_shape_dtype(sb_n)
            C_i, d_i = int(sb_sh[0]), int(sb_sh[1])
            outs_g = [None, None]
            for uu in node.users:
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            def_specs = [((C_i, d_i, d_i), MG_DTYPE_F32, 4), ((C_i, d_i, d_i), MG_DTYPE_F32, 4)]
            out_names = []
            for gi in range(2):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_F32,
                inputs=[resolve(sb_n)],
                outputs=out_names,
                u=[C_i, d_i, 0, 0, 0, 0, 0, 9],
                f=[rf_f, me_f, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::rel_cov_compare"):
            rc_n, rt_n, wt_n = node.args[:3]
            rc_sh, _ = _node_shape_dtype(rc_n)
            C_i = int(rc_sh[0])
            dd_i = math.prod(int(x) for x in rc_sh[1:])
            outs_g = [None, None]
            for uu in node.users:
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            def_specs = [((C_i, 4), MG_DTYPE_F32, 4), ((6,), MG_DTYPE_F32, 4)]
            out_names = []
            for gi in range(2):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_UNIFORM_PORT_STATS, MG_DTYPE_F32,
                inputs=[resolve(rc_n), resolve(rt_n), resolve(wt_n)],
                outputs=out_names,
                u=[C_i, dd_i, 0, 0, 0, 0, 0, 10],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Factorized Speculative Draft & Weight-Grad Lowerings ----
        if _is_op(node, "mesh::linear_dw"):
            dy_n, x_n = node.args[0], node.args[1]
            gw_n = node.args[2] if len(node.args) > 2 else node.kwargs.get("grad_w_f32", None)
            ov = ensure_val(node)
            dy_sh = _node_shape_dtype(dy_n)[0]
            x_sh = _node_shape_dtype(x_n)[0]
            M_red = math.prod(dy_sh[:-1])
            N_out = int(dy_sh[-1])
            K_in = int(x_sh[-1])
            if gw_n is not None:
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, MG_DTYPE_F32,
                    inputs=[resolve(gw_n), None],
                    outputs=[node.name],
                    u=[N_out * K_in, MG_EW_COPY, 0, 0, 0, 0, 0, 0],
                ))
            ops.append(IRNode(
                MG_OP_LINEAR_DW, MG_DTYPE_F32,
                inputs=[resolve(dy_n), resolve(x_n)],
                outputs=[node.name],
                u=[N_out, K_in, M_red, 1 if gw_n is not None else 0, 0, 0, 0, 0],
            ))
            continue

        if _is_op(node, "mesh::zero_f32"):
            ov = ensure_val(node)
            ops.append(IRNode(
                MG_OP_ZERO_F32, MG_DTYPE_F32,
                inputs=[],
                outputs=[node.name],
                u=[math.prod(ov.shape), 0, 0, 0, 0, 0, 0, 0],
            ))
            continue

        if _is_op(node, "mesh::draft_gather_gqa_fwd"):
            (q_n, ck_n, cv_n, kd_n, vd_n, ci_n, va_n, fb_n, scale, blk_sz, mask_mode, sub_blk) = node.args[:12]
            q_sh = _node_shape_dtype(q_n)[0]
            ck_sh = _node_shape_dtype(ck_n)[0]
            kd_sh = _node_shape_dtype(kd_n)[0]
            ci_sh = _node_shape_dtype(ci_n)[0]
            N_q, H_q, D = int(q_sh[0]), int(q_sh[1]), int(q_sh[2])
            blk = int(blk_sz)
            nb = N_q // blk
            H_kv = int(kd_sh[1])
            C_ctx = int(ck_sh[0])
            K_ctx = int(ci_sh[1]) if len(ci_sh) >= 2 else 0
            has_fb = (fb_n is not None) and (K_ctx > 0)
            fb_is_f32 = has_fb and (_node_shape_dtype(fb_n)[1] == MG_DTYPE_F32)
            u7 = (int(mask_mode) & 3) | (4 if has_fb else 0) | (8 if fb_is_f32 else 0) | ((max(1, int(sub_blk)) & 0xFF) << 8)
            outs_g = [None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            def_specs = [((N_q, H_q, D), MG_DTYPE_BF16, 2), ((N_q, H_q), MG_DTYPE_F32, 4)]
            out_names = []
            for gi in range(2):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_DRAFT_GATHER_GQA_FWD, MG_DTYPE_BF16,
                inputs=[
                    resolve(q_n), resolve(ck_n), resolve(cv_n), resolve(kd_n), resolve(vd_n),
                    resolve(ci_n), resolve(va_n), resolve_opt(fb_n),
                ],
                outputs=out_names,
                u=[nb, blk, H_q, H_kv, D, K_ctx, C_ctx, u7],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::draft_gather_gqa_bwd"):
            (do_n, q_n, o_n, lse_n, ck_n, cv_n, kd_n, vd_n, ci_n, va_n, fb_n, scale, blk_sz, mask_mode, sub_blk) = node.args[:15]
            q_sh = _node_shape_dtype(q_n)[0]
            ck_sh = _node_shape_dtype(ck_n)[0]
            kd_sh = _node_shape_dtype(kd_n)[0]
            ci_sh = _node_shape_dtype(ci_n)[0]
            N_q, H_q, D = int(q_sh[0]), int(q_sh[1]), int(q_sh[2])
            blk = int(blk_sz)
            nb = N_q // blk
            H_kv = int(kd_sh[1])
            C_ctx = int(ck_sh[0])
            K_ctx = int(ci_sh[1]) if len(ci_sh) >= 2 else 0
            has_fb = (fb_n is not None) and (K_ctx > 0)
            fb_mg_dt = _node_shape_dtype(fb_n)[1] if has_fb else MG_DTYPE_BF16
            fb_is_f32 = has_fb and (fb_mg_dt == MG_DTYPE_F32)
            u7 = (int(mask_mode) & 3) | (4 if has_fb else 0) | (8 if fb_is_f32 else 0) | ((max(1, int(sub_blk)) & 0xFF) << 8)
            outs_g = [None, None, None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 4:
                        outs_g[gi] = uu
            fb_sh = _node_shape_dtype(fb_n)[0] if has_fb else (1,)
            def_specs = [
                (q_sh, MG_DTYPE_BF16, 2),
                (kd_sh, MG_DTYPE_BF16, 2),
                (kd_sh, MG_DTYPE_BF16, 2),
                (fb_sh, fb_mg_dt, 4 if fb_is_f32 else 2),
            ]
            out_names = []
            for gi in range(4):
                if gi == 3 and not has_fb:
                    if outs_g[gi] is not None:
                        consumed.add(outs_g[gi])
                        ensure_val(outs_g[gi])
                    out_names.append(None)
                elif outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_DRAFT_GATHER_GQA_BWD, MG_DTYPE_BF16,
                inputs=[
                    resolve(do_n), resolve(q_n), resolve(o_n), resolve(lse_n),
                    resolve(ck_n), resolve(cv_n), resolve(kd_n), resolve(vd_n),
                    resolve(ci_n), resolve(va_n), resolve_opt(fb_n),
                ],
                outputs=out_names,
                u=[nb, blk, H_q, H_kv, D, K_ctx, C_ctx, u7],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::draft_gather_gqa_bwd_ctx"):
            (do_n, q_n, o_n, lse_n, ck_n, cv_n, ci_n, va_n, fb_n, scale, blk_sz, mask_mode, sub_blk) = node.args[:13]
            q_sh = _node_shape_dtype(q_n)[0]
            ck_sh = _node_shape_dtype(ck_n)[0]
            ci_sh = _node_shape_dtype(ci_n)[0]
            N_q, H_q, D = int(q_sh[0]), int(q_sh[1]), int(q_sh[2])
            blk = int(blk_sz)
            nb = N_q // blk
            C_ctx, H_kv = int(ck_sh[0]), int(ck_sh[1])
            K_ctx = int(ci_sh[1]) if len(ci_sh) >= 2 else 0
            has_fb = (fb_n is not None) and (K_ctx > 0)
            fb_is_f32 = has_fb and (_node_shape_dtype(fb_n)[1] == MG_DTYPE_F32)
            u7 = (int(mask_mode) & 3) | (4 if has_fb else 0) | (8 if fb_is_f32 else 0) | ((max(1, int(sub_blk)) & 0xFF) << 8)
            outs_g = [None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            out_names = []
            for gi in range(2):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    vals[nm] = IRValue(nm, ck_sh, MG_DTYPE_BF16, math.prod(ck_sh) * 2)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_DRAFT_GATHER_GQA_BWD_CTX, MG_DTYPE_BF16,
                inputs=[
                    resolve(do_n), resolve(q_n), resolve(o_n), resolve(lse_n),
                    resolve(ck_n), resolve(cv_n), resolve(ci_n), resolve(va_n), resolve_opt(fb_n),
                ],
                outputs=out_names,
                u=[nb, blk, H_q, H_kv, D, K_ctx, C_ctx, u7],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::lm_head_topk_ce_bwd"):
            (h_n, w_n, id_n, pr_n, rw_n, softcap) = node.args[:6]
            h_sh = _node_shape_dtype(h_n)[0]
            w_sh = _node_shape_dtype(w_n)[0]
            id_sh = _node_shape_dtype(id_n)[0]
            pr_dt = _node_shape_dtype(pr_n)[1]
            N = math.prod(h_sh[:-1])
            D = int(h_sh[-1])
            V = int(w_sh[0])
            K_top = int(id_sh[-1])
            flags = 2 if pr_dt == MG_DTYPE_BF16 else 0
            outs_g = [None, None]
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    gi = int(uu.args[1])
                    if 0 <= gi < 2:
                        outs_g[gi] = uu
            def_specs = [((N,), MG_DTYPE_F32, 4), (h_sh, MG_DTYPE_BF16, 2)]
            out_names = []
            for gi in range(2):
                if outs_g[gi] is not None:
                    consumed.add(outs_g[gi])
                    ensure_val(outs_g[gi])
                    out_names.append(outs_g[gi].name)
                else:
                    nm = f"{node.name}__o{gi}"
                    sh, dt, es = def_specs[gi]
                    vals[nm] = IRValue(nm, sh, dt, math.prod(sh) * es)
                    out_names.append(nm)
            ops.append(IRNode(
                MG_OP_LM_HEAD_TOPK_CE_BWD, MG_DTYPE_BF16,
                inputs=[resolve(h_n), resolve(w_n), resolve(id_n), resolve(pr_n), resolve(rw_n)],
                outputs=out_names,
                u=[N, D, V, K_top, flags, 0, 0, 0],
                f=[float(softcap), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::opt_adamw_step"):
            (p_n, g_n, m_n, v_n, s_n, beta1, beta2, eps_v, wd) = node.args[:9]
            p_sh, p_dt = _node_shape_dtype(p_n)
            g_sh, g_dt = _node_shape_dtype(g_n)
            if p_dt != MG_DTYPE_BF16:
                raise ValueError(f"mesh::opt_adamw_step requires BF16 param, got mg_dtype={p_dt}")
            if g_dt not in (MG_DTYPE_F32, MG_DTYPE_BF16):
                raise ValueError(f"mesh::opt_adamw_step requires F32 or BF16 grad, got mg_dtype={g_dt}")
            n_elems = math.prod(p_sh)
            if math.prod(g_sh) != n_elems:
                raise ValueError(f"mesh::opt_adamw_step param/grad numel mismatch: {p_sh} vs {g_sh}")
            p_res = resolve(p_n)
            g_res = resolve(g_n)
            m_res = resolve(m_n)
            v_res = resolve(v_n)
            s_res = resolve(s_n)
            for rn in (p_res, m_res, v_res, s_res):
                if rn in vals:
                    vals[rn].is_persistent = True
                    if vals[rn].buf_kind != MG_BUF_VIEW:
                        vals[rn].buf_kind = MG_BUF_STATE
            alias_map[node.name] = p_res
            ops.append(IRNode(
                MG_OP_OPT_ADAMW, MG_DTYPE_BF16,
                inputs=[p_res, g_res, m_res, v_res, s_res],
                outputs=[p_res, m_res, v_res],
                u=[n_elems, 0, int(g_dt), 0, 0, 0, 0, 0],
                f=[float(beta1), float(beta2), float(eps_v), float(wd)],
                attrs={"mutates": (p_res, m_res, v_res)},
            ))
            continue

        if _is_op(node, "mesh::sconv_commit"):
            (pre_n, xh_n, ctrl_n, st_n, n_vis, c_dim, t_len_sc, mode_sc) = node.args[:8]
            acc_s = int(node.args[8]) if len(node.args) > 8 else int(node.kwargs.get("accept_scalar", 0))
            st_res = resolve(st_n)
            pre_res = resolve(pre_n)
            alias_map[node.name] = st_res
            if int(mode_sc) == 0:
                ops.append(IRNode(
                    MG_OP_SCONV_COMMIT, MG_DTYPE_BF16,
                    inputs=[st_res],
                    outputs=[pre_res],
                    u=[int(n_vis), int(c_dim), int(t_len_sc), 0, 0, 0, 0, 0],
                ))
            else:
                ops.append(IRNode(
                    MG_OP_SCONV_COMMIT, MG_DTYPE_BF16,
                    inputs=[pre_res, resolve(xh_n), resolve_opt(ctrl_n)],
                    outputs=[st_res],
                    u=[int(n_vis), int(c_dim), int(t_len_sc), int(mode_sc), acc_s, 0, 0, 0],
                ))
            continue

        # ---- Pattern C: RMSNorm / Fused AddNorm(p, res, w1, [scalar], [w2], eps) ----
        rn = _resolve_rms_norm_weight(node)
        if rn is not None:
            px_n, w1_n, eps1 = rn
            u1 = _single_user_chain(node)
            if u1 is not None and _is_op(u1, "aten::add") and isinstance(u1.args[0], fx.Node) and isinstance(u1.args[1], fx.Node):
                res_n = u1.args[1] if u1.args[0] is node else u1.args[0]
                h_node = u1
                scal_n = None
                u2 = _single_user_chain(u1)
                if u2 is not None and _is_op(u2, "aten::mul") and isinstance(u2.args[0], fx.Node) and isinstance(u2.args[1], fx.Node):
                    cand_s = u2.args[1] if u2.args[0] is u1 else u2.args[0]
                    sv = vals.get(resolve(cand_s))
                    if sv is not None and math.prod(sv.shape) == 1:
                        scal_n = cand_s
                        h_node = u2
                w2_node = None
                w2_n = None
                for uu in list(h_node.users):
                    rn2 = _resolve_rms_norm_weight(uu)
                    if rn2 is not None and abs(rn2[2] - eps1) < 1e-9:
                        w2_node = uu
                        w2_n = rn2[1]
                        break
                ov = ensure_val(h_node)
                rv = vals.get(resolve(res_n))
                if rv is not None and rv.shape == ov.shape and rv.mg_dtype == ov.mg_dtype:
                    consumed.add(u1)
                    if h_node is not u1:
                        consumed.add(h_node)
                    if w2_node is not None:
                        consumed.add(w2_node)
                        ensure_val(w2_node)
                    rows = math.prod(ov.shape[:-1])
                    dim = ov.shape[-1]
                    ops.append(IRNode(
                        MG_OP_RMS_NORM, ov.mg_dtype,
                        inputs=[
                            resolve(px_n),
                            resolve(res_n),
                            resolve(w1_n) if w1_n is not None else None,
                            resolve(scal_n) if scal_n is not None else None,
                            resolve(w2_n) if (w2_node is not None and w2_n is not None) else None,
                        ],
                        outputs=[h_node.name, w2_node.name if w2_node is not None else None],
                        u=[rows, dim, 0, 0, 0, 0, 0, 0],
                        f=[eps1, 0.0, 0.0, 0.0],
                    ))
                    continue
            ov = ensure_val(node)
            rows = math.prod(ov.shape[:-1])
            dim = ov.shape[-1]
            ops.append(IRNode(
                MG_OP_RMS_NORM, ov.mg_dtype,
                inputs=[resolve(px_n), None, resolve(w1_n) if w1_n is not None else None, None, None],
                outputs=[node.name, None],
                u=[rows, dim, 0, 0, 0, 0, 0, 0],
                f=[eps1, 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Pattern D: HeadNorm + RoPE + Direct KV Cache Write ----
        if _is_op(node, "mesh::head_norm_rope_kv"):
            args = node.args
            (qkv_n, wq_n, wk_n, pos_n, freqs_n, h_q, h_kv, head_dim, rope_mode, rope_base, max_seq, window, eps, kc_n, vc_n) = args[:15]
            q_len = int(args[15]) if len(args) > 15 else int(node.kwargs.get("q_len", 1))
            ov = ensure_val(node)
            B = ov.shape[0]
            rope_packed = (int(rope_mode) & 0xFF) | ((max(1, q_len) & 0xFFFF) << 8)
            ops.append(IRNode(
                MG_OP_HEAD_NORM_ROPE, ov.mg_dtype,
                inputs=[resolve(qkv_n), resolve(wq_n), resolve(wk_n), resolve(pos_n), resolve(freqs_n)],
                outputs=[node.name, resolve(kc_n) if h_kv > 0 else None, resolve(vc_n) if h_kv > 0 else None],
                u=[B, int(h_q), int(h_kv), int(h_kv), int(head_dim), rope_packed, int(max_seq), int(window)],
                f=[float(eps), math.log2(float(rope_base)) if rope_base > 0 else 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Pattern D2: Compressed Heterogeneous KV Store ----
        if _is_op(node, "mesh::kv_compressed_store"):
            (k_n, v_n, pool_n, pc_n, po_n, sm_n, bos_n, head_dim, k_eq_v) = node.args[:9]
            kv_v = vals[resolve(k_n)]
            n_tok = int(kv_v.shape[0])
            h_kv = int(kv_v.shape[1])
            compact_flag = 1 if (kv_policy is not None and bool(getattr(kv_policy, "compact_slots", False))) else 0
            ops.append(IRNode(
                MG_OP_KV_COMPRESSED_STORE, kv_v.mg_dtype,
                inputs=[resolve(k_n), resolve(v_n), resolve(pc_n), resolve(po_n), resolve(sm_n), resolve_opt(bos_n)],
                outputs=[resolve(pool_n)],
                u=[n_tok, h_kv, int(head_dim), 1 if k_eq_v else 0, 0, compact_flag, 0, 0],
            ))
            continue

        # ---- Pattern E: Fused GQA KV SDPA Decode ----
        if _is_op(node, "mesh::kv_sdpa_decode"):
            args = node.args
            (q_n, kc_n, vc_n, pos_n, h_q, h_kv, head_dim, max_seq, window, scale) = args[:10]
            q_len = int(args[10]) if len(args) > 10 else int(node.kwargs.get("q_len", 1))
            shared_b0 = bool(args[11]) if len(args) > 11 else bool(node.kwargs.get("shared_kv_b0", False))
            ov = ensure_val(node)
            B = ov.shape[0]
            ops.append(IRNode(
                MG_OP_KV_SDPA_DECODE, ov.mg_dtype,
                inputs=[resolve(q_n), resolve(kc_n), resolve(vc_n), resolve(pos_n)],
                outputs=[node.name],
                u=[B, int(h_q), int(h_kv), int(head_dim), int(max_seq), int(window), max(1, q_len), 1 if shared_b0 else 0],
                f=[float(scale), 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Pattern E2: Paged Mixed-Precision Attention (Heterogeneous KV codecs + RelPos + Sink + Gate + DSA) ----
        if _is_op(node, "mesh::paged_mixed_attention"):
            (
                q_n, rq_n, pool_n, pc_n, po_n, bt_n, sl_n,
                rt_n, sink_n, gate_n, sp_n,
                h_q, h_kv, head_dim, d_rel, rel_extent, window, scale, q_len, k_eq_v,
            ) = node.args[:20]
            qpos_n = node.args[20] if len(node.args) > 20 else node.kwargs.get("q_positions", None)
            ov = ensure_val(node)
            B_tot = ov.shape[0]
            packed_cfg = (int(window) & 0xFFFF) | ((max(1, int(q_len)) & 0x7FFF) << 16) | ((1 if k_eq_v else 0) << 31)
            cold_c = kv_policy.cold_codec if kv_policy is not None else StorageCodec.STREAM_LUT_I8
            compact_aflag = 8 if (kv_policy is not None and bool(getattr(kv_policy, "compact_slots", False))) else 0
            aflags = (1 if int(window) > 0 else 0) | compact_aflag | (16 << 8)
            sink_res = resolve_opt(sink_n)
            if sink_res is not None:
                sv = vals[sink_res]
                if math.prod(sv.shape) >= B_tot * int(h_q):
                    aflags |= 2
                else:
                    aflags |= 4
                if sv.mg_dtype == MG_DTYPE_BF16:
                    aflags |= 16
            ops.append(IRNode(
                MG_OP_PAGED_MIXED_ATTENTION, ov.mg_dtype,
                inputs=[
                    resolve(q_n), resolve(pool_n), resolve(pc_n), resolve(po_n),
                    resolve(bt_n), resolve(sl_n), resolve_opt(rq_n), resolve_opt(rt_n),
                    resolve_opt(gate_n), sink_res, resolve_opt(qpos_n),
                ],
                outputs=[node.name],
                u=[B_tot, int(h_q), int(h_kv), int(head_dim), int(d_rel), int(rel_extent), packed_cfg, aflags],
                f=[float(scale), 0.0, 0.0, 0.0],
                attrs={
                    "cold_codec": cold_c,
                    "kv_policy": kv_policy,
                    "rel_q_buf": resolve_opt(rq_n),
                    "rel_table_buf": resolve_opt(rt_n),
                    "attn_sink_buf": sink_res,
                    "gate_attn_buf": resolve_opt(gate_n),
                    "sparse_idx_buf": resolve_opt(sp_n),
                },
            ))
            continue

        # ---- Pattern E3: Causal Short Depthwise Convolution Update (Inkling-2 SConv) ----
        if _is_op(node, "mesh::sconv_update"):
            (x_n, wc_n, st_n, ks, is_dyn) = node.args[:5]
            tp_n = node.args[5] if len(node.args) > 5 else node.kwargs.get("tree_parent", None)
            ov = ensure_val(node)
            st_res = resolve(st_n)
            st_v = vals[st_res]
            if len(ov.shape) == 2:
                D = ov.shape[1]
                if st_v.shape[0] == 1 or math.prod(st_v.shape) == D * max(1, int(ks) - 1):
                    B, T = 1, ov.shape[0]
                else:
                    B, T = ov.shape[0], 1
            else:
                B, T, D = ov.shape[0], ov.shape[1], ov.shape[-1]
            sc_ins: list[str | None] = [resolve(x_n), resolve(wc_n), None, resolve_opt(tp_n)]
            ops.append(IRNode(
                MG_OP_SCONV_UPDATE, ov.mg_dtype,
                inputs=sc_ins,
                outputs=[node.name, st_res],
                u=[B, T, D, int(ks), 1 if is_dyn else 0, D, 0, 0],
                f=[0.0, 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::sconv_dynamic_update"):
            (x_n, sw_n, dw_n, st_n, h_dyn, inv_norm) = node.args[:6]
            tp_n = node.args[6] if len(node.args) > 6 else node.kwargs.get("tree_parent", None)
            ov = ensure_val(node)
            st_res = resolve(st_n)
            if len(ov.shape) == 2:
                B, T, D = 1, ov.shape[0], ov.shape[1]
            else:
                B, T, D = ov.shape[0], ov.shape[1], ov.shape[-1]
            ops.append(IRNode(
                MG_OP_SCONV_UPDATE, ov.mg_dtype,
                inputs=[resolve(x_n), resolve(sw_n), resolve(dw_n), resolve_opt(tp_n)],
                outputs=[node.name, st_res],
                u=[B, T, D, 4, 1, int(h_dyn), 1, 0],
                f=[float(inv_norm), 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Pattern E4: Depth-Wise Attention Residuals Mix (Inkling-2 AttnRes) ----
        if _is_op(node, "mesh::attn_res_mix"):
            (bs_n, part_n, qry_n, nw_n, eps, norm_v) = node.args[:6]
            ov = ensure_val(node)
            n_blk = _node_shape_dtype(bs_n)[0][0]
            M = math.prod(ov.shape[:-1]) if len(ov.shape) > 1 else 1
            D = ov.shape[-1]
            ops.append(IRNode(
                MG_OP_ATTN_RES_MIX, ov.mg_dtype,
                inputs=[resolve(bs_n), resolve(part_n), resolve(qry_n), resolve_opt(nw_n)],
                outputs=[node.name],
                u=[n_blk, M, D, 1 if norm_v else 0, 1, 0, 0, 0],
                f=[float(eps), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_op(node, "mesh::attn_res_mix_q"):
            (bs_n, part_n, add_n, qry_n, nw_n, eps, norm_v) = node.args[:7]
            ov = ensure_val(node)
            bs_res = resolve_opt(bs_n)
            n_blk = _node_shape_dtype(bs_n)[0][0] if bs_n is not None else 0
            q_s = int(_node_shape_dtype(qry_n)[0][0])
            part_sh = _node_shape_dtype(part_n)[0]
            T = int(part_sh[0])
            D = int(part_sh[-1])
            ops.append(IRNode(
                MG_OP_ATTN_RES_MIX, ov.mg_dtype,
                inputs=[bs_res, resolve(part_n), resolve(qry_n), resolve_opt(nw_n), resolve_opt(add_n)],
                outputs=[node.name],
                u=[n_blk, T, D, 1 if norm_v else 0, q_s, 0, 0, 0],
                f=[float(eps), 0.0, 0.0, 0.0],
            ))
            continue

        # ---- Pattern F: Per-Layer Input Gate ----
        if _is_op(node, "mesh::ple_gate"):
            x_n, wg_n, pli_n, layer_idx = node.args
            ov = ensure_val(node)
            B = ov.shape[0]
            N = ov.shape[-1]
            K = vals[resolve(x_n)].shape[-1]
            pli_v = vals[resolve(pli_n)]
            stride = math.prod(pli_v.shape[1:])
            ops.append(IRNode(
                MG_OP_PLE_GATE, ov.mg_dtype,
                inputs=[resolve(x_n), resolve(wg_n), resolve(pli_n)],
                outputs=[node.name],
                u=[B, N, K, stride, int(layer_idx), 0, 0, 0],
            ))
            continue

        # ---- Pattern G: Vocab-Parallel Global Argmax ----
        if _is_op(node, "mesh::vocab_argmax"):
            lg_n, tok_n, pos_n, v_off, upd = node.args
            ov = ensure_val(node)
            lg_v = vals[resolve(lg_n)]
            B = lg_v.shape[0]
            V = lg_v.shape[-1]
            P = (V + 2047) // 2048
            if upd:
                hist_bytes = max(1, max_decode_steps) * B * 4
                hist_bid = (
                    lib.mesh_graph_add_buffer(handle, hist_bytes, MG_BUF_STATE, None, -1, 0)
                    if (lib is not None and handle)
                    else -1
                )
                ov.buf_id = hist_bid
                ov.buf_kind = MG_BUF_STATE
                ov.is_persistent = True
                state_meta[node.name] = (hist_bid, (max_decode_steps, B), torch.int32)
            p_name = f"{node.name}__parts"
            lb_name = f"{node.name}__lbest"
            vals[p_name] = IRValue(p_name, (B, P, 2), MG_DTYPE_U32, B * P * 8)
            vals[lb_name] = IRValue(lb_name, (B, 2), MG_DTYPE_U32, B * 8)
            ops.append(IRNode(
                MG_OP_VOCAB_ARGMAX, MG_DTYPE_I32,
                inputs=[resolve(lg_n), resolve(tok_n), resolve(pos_n)],
                outputs=[node.name, p_name, lb_name],
                u=[B, V, int(v_off), 0, 1 if upd else 0, 0, 0, 0],
                crossing_spec=(B, 8, MG_WIRE_GATHER, 1) if world_size > 1 else None,
            ))
            continue

        # ---- Pattern G2: In-GPU Lossless Speculative Verify + Commit ----
        if _is_op(node, "mesh::spec_verify_commit"):
            targ_n, draft_n, xn_n, pos_n, apos_n, stats_n, K_spec = node.args
            K_spec = int(K_spec)
            D = vals[resolve(xn_n)].shape[-1]
            stats_v = vals[resolve(stats_n)]
            s_stride = stats_v.shape[-1]
            gi_tok, gi_hid = None, None
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    if int(uu.args[1]) == 0:
                        gi_tok = uu
                    elif int(uu.args[1]) == 1:
                        gi_hid = uu
            tok_name = gi_tok.name if gi_tok is not None else f"{node.name}__tok"
            hid_name = gi_hid.name if gi_hid is not None else f"{node.name}__hid"
            if gi_tok is not None:
                consumed.add(gi_tok)
                ensure_val(gi_tok)
            else:
                vals[tok_name] = IRValue(tok_name, (1,), MG_DTYPE_I32, 4)
            if gi_hid is not None:
                consumed.add(gi_hid)
                ensure_val(gi_hid)
            else:
                vals[hid_name] = IRValue(hid_name, (1, D), vals[resolve(xn_n)].mg_dtype, D * 2)
            ops.append(IRNode(
                MG_OP_SPEC_VERIFY_COMMIT, vals[resolve(xn_n)].mg_dtype,
                inputs=[resolve(targ_n), resolve(draft_n), resolve(xn_n), resolve(pos_n), resolve(apos_n), resolve(stats_n)],
                outputs=[tok_name, hid_name],
                u=[K_spec, D, s_stride, 0, 0, 0, 0, 0],
            ))
            continue

        # ---- Pattern G2b: In-GPU Stochastic/Greedy Speculative Sample + Verify (Linear or Tree) ----
        if _is_op(node, "mesh::stochastic_sample_verify"):
            (lg_n, draft_n, hid_n, pos_n, apos_n, stats_n, seed, temp, top_k, top_p, k_spec) = node.args[:11]
            tp_n = node.args[11] if len(node.args) > 11 else node.kwargs.get("tree_parent", None)
            dp_n = node.args[12] if len(node.args) > 12 else node.kwargs.get("draft_probs", None)
            tb_n = node.args[13] if len(node.args) > 13 else node.kwargs.get("temp_buf", None)
            k_spec = int(k_spec)
            V = vals[resolve(lg_n)].shape[-1]
            D = vals[resolve(hid_n)].shape[-1]
            s_stride = vals[resolve(stats_n)].shape[-1]
            gi_tok, gi_hid, gi_acc, gi_sc = None, None, None, None
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    idx_u = int(uu.args[1])
                    if idx_u == 0:
                        gi_tok = uu
                    elif idx_u == 1:
                        gi_hid = uu
                    elif idx_u == 2:
                        gi_acc = uu
                    elif idx_u == 3:
                        gi_sc = uu
            tok_name = gi_tok.name if gi_tok is not None else f"{node.name}__tok"
            hid_name = gi_hid.name if gi_hid is not None else f"{node.name}__hid"
            acc_name = gi_acc.name if gi_acc is not None else f"{node.name}__acc_slots"
            sc_name = gi_sc.name if gi_sc is not None else f"{node.name}__sconv_ctrl"
            if gi_tok is not None:
                consumed.add(gi_tok)
                ensure_val(gi_tok)
            else:
                vals[tok_name] = IRValue(tok_name, (1,), MG_DTYPE_I32, 4)
            if gi_hid is not None:
                consumed.add(gi_hid)
                ensure_val(gi_hid)
            else:
                vals[hid_name] = IRValue(hid_name, (1, D), vals[resolve(hid_n)].mg_dtype, D * 2)
            if gi_acc is not None:
                consumed.add(gi_acc)
                ensure_val(gi_acc)
            else:
                vals[acc_name] = IRValue(acc_name, (k_spec + 1,), MG_DTYPE_I32, (k_spec + 1) * 4)
            if gi_sc is not None:
                consumed.add(gi_sc)
                ensure_val(gi_sc)
            else:
                vals[sc_name] = IRValue(sc_name, (3,), MG_DTYPE_I32, 12)
            seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF
            ops.append(IRNode(
                MG_OP_STOCHASTIC_SAMPLE_VERIFY, vals[resolve(hid_n)].mg_dtype,
                inputs=[
                    resolve(lg_n), resolve(draft_n), resolve(hid_n),
                    resolve(pos_n), resolve(apos_n), resolve(stats_n),
                    resolve_opt(tp_n), resolve_opt(dp_n), resolve_opt(tb_n),
                ],
                outputs=[tok_name, hid_name, acc_name, sc_name],
                u=[k_spec, V, D, int(top_k), seed_u64 & 0xFFFFFFFF, (seed_u64 >> 32) & 0xFFFFFFFF, s_stride, 0],
                f=[float(temp), float(top_p), 0.0, 0.0],
            ))
            continue

        # ---- Pattern G2c: Fused DSpark Markov RNN + Folded Vocab Bias (BF16 or INT8) + Top-8/Tree/Philox ----
        if _is_op(node, "mesh::dspark_markov_chain"):
            (blg_n, ctx_n, anc_n, w1_n, rnn_n, fw_n, fb_n, b_fan, n_spec, write_lg, softcap) = node.args[:11]
            ak_n = node.args[11] if len(node.args) > 11 else node.kwargs.get("active_k", None)
            tb_n = node.args[12] if len(node.args) > 12 else node.kwargs.get("temp_buf", None)
            temp_val = float(node.args[13]) if len(node.args) > 13 else float(node.kwargs.get("temperature", 0.0))
            seed_val = int(node.args[14]) if len(node.args) > 14 else int(node.kwargs.get("seed", 0))
            tp_n = node.args[15] if len(node.args) > 15 else node.kwargs.get("tree_plan", None)
            fs_n = node.args[16] if len(node.args) > 16 else node.kwargs.get("fold_scale", None)
            ret_top8_probs = bool(node.args[17]) if len(node.args) > 17 else bool(node.kwargs.get("return_top8_probs", False))
            bf = int(b_fan)
            ns = int(n_spec)
            fw_v = vals[resolve(fw_n)]
            v_sz = int(fw_v.shape[0])
            rk = int(fw_v.shape[1])
            w_lg = bool(write_lg)
            use_i8 = fs_n is not None
            gi_tok, gi_top, gi_lg, gi_conf = None, None, None, None
            for uu in list(node.users):
                if uu.op == "call_function" and "getitem" in _target_name(uu.target):
                    idx_u = int(uu.args[1])
                    if idx_u == 0:
                        gi_tok = uu
                    elif idx_u == 1:
                        gi_top = uu
                    elif idx_u == 2:
                        gi_lg = uu
                    elif idx_u == 3:
                        gi_conf = uu
            tok_name = gi_tok.name if gi_tok is not None else f"{node.name}__tok"
            top_name = gi_top.name if gi_top is not None else f"{node.name}__top8"
            lg_name = gi_lg.name if gi_lg is not None else f"{node.name}__logits"
            conf_name = gi_conf.name if gi_conf is not None else f"{node.name}__conf"
            if gi_tok is not None:
                consumed.add(gi_tok)
                ensure_val(gi_tok)
            else:
                vals[tok_name] = IRValue(tok_name, (bf, ns), MG_DTYPE_I32, bf * ns * 4)
            if gi_top is not None:
                consumed.add(gi_top)
                ensure_val(gi_top)
            else:
                vals[top_name] = IRValue(top_name, (bf, ns, 8), MG_DTYPE_I32, bf * ns * 32)
            if w_lg:
                if gi_lg is not None:
                    consumed.add(gi_lg)
                    ensure_val(gi_lg)
                else:
                    vals[lg_name] = IRValue(lg_name, (bf, ns, v_sz), MG_DTYPE_BF16, bf * ns * v_sz * 2)
            else:
                if gi_lg is not None:
                    consumed.add(gi_lg)
                    ensure_val(gi_lg)
                else:
                    vals[lg_name] = IRValue(lg_name, (1,), MG_DTYPE_BF16, 2)
            if gi_conf is not None:
                consumed.add(gi_conf)
                ensure_val(gi_conf)
            else:
                if ret_top8_probs:
                    vals[conf_name] = IRValue(conf_name, (bf, ns, 8), MG_DTYPE_F32, bf * ns * 32)
                else:
                    vals[conf_name] = IRValue(conf_name, (bf, ns), MG_DTYPE_F32, bf * ns * 4)
            out_list = [tok_name, top_name, lg_name, conf_name]
            in_list: list[str | None] = [
                resolve(blg_n), resolve(ctx_n), resolve(anc_n), resolve(w1_n),
                resolve(rnn_n), resolve(fw_n), resolve(fb_n),
                resolve_opt(ak_n), resolve_opt(tb_n), resolve_opt(tp_n), resolve_opt(fs_n),
            ]
            u4_flags = (1 if w_lg else 0) | (2 if ret_top8_probs else 0) | (4 if use_i8 else 0)
            ops.append(IRNode(
                MG_OP_MARKOV_CHAIN, MG_DTYPE_BF16,
                inputs=in_list,
                outputs=out_list,
                u=[bf, ns, v_sz, rk, u4_flags, seed_val & 0xFFFFFFFF, (seed_val >> 32) & 0xFFFFFFFF, 0],
                f=[float(softcap), temp_val, 0.0, 0.0],
            ))
            continue

        # ---- Pattern G3: Write 1 draft token into draft_tok[slot_idx] ----
        if _is_op(node, "mesh::write_tok_slot"):
            src_n, dst_n, slot_idx = node.args
            src_res = resolve(src_n)
            alias_map[node.name] = src_res
            ops.append(IRNode(
                MG_OP_WRITE_TOK_SLOT, MG_DTYPE_I32,
                inputs=[src_res, resolve(dst_n)],
                outputs=[],
                u=[int(slot_idx), 0, 0, 0, 0, 0, 0, 0],
            ))
            continue

        # ---- Pattern G4: Concat / Stack along dim 0 or last dim (aten::cat / aten::stack) ----
        if _is_op(node, "aten::cat", "aten::stack"):
            tensors_arg = list(node.args[0])
            if len(tensors_arg) == 0:
                raise ValueError("aten::cat/stack requires at least 1 input")
            ov = ensure_val(node)
            is_stack = _is_op(node, "aten::stack")
            cat_dim = int(node.args[1]) if len(node.args) > 1 else 0
            if cat_dim < 0:
                cat_dim += len(ov.shape)
            if len(tensors_arg) == 1:
                alias_map[node.name] = resolve(tensors_arg[0])
                continue
            # Balanced binary tree of MG_OP_CONCAT for N >= 2 inputs (collapsed by PassCollapseAppendAndCopyBisim!)
            items = []
            for t_n in tensors_arg:
                tsh = _node_shape_dtype(t_n)[0]
                if is_stack:
                    tsh_l = list(tsh)
                    tsh_l.insert(cat_dim, 1)
                    tsh = tuple(tsh_l)
                items.append((resolve(t_n), tsh))
            tmp_idx = 0
            while len(items) > 1:
                nxt = []
                for pi in range(0, len(items), 2):
                    if pi + 1 >= len(items):
                        nxt.append(items[pi])
                        continue
                    (an, ash), (bn, bsh) = items[pi], items[pi + 1]
                    is_final = (len(items) == 2 and pi == 0)
                    out_nm = node.name if is_final else f"{node.name}__cat_{tmp_idx}"
                    tmp_idx += 1
                    merged_sh = list(ash)
                    merged_sh[cat_dim] = ash[cat_dim] + bsh[cat_dim]
                    merged_sh_t = tuple(merged_sh)
                    if not is_final:
                        vals[out_nm] = IRValue(out_nm, merged_sh_t, ov.mg_dtype, math.prod(merged_sh_t) * _dtype_itemsize(ov.mg_dtype))
                    if cat_dim == 0:
                        M = 1
                        K0 = math.prod(ash)
                        K1 = math.prod(bsh)
                    else:
                        M = math.prod(merged_sh_t[:-1])
                        K0 = ash[-1]
                        K1 = bsh[-1]
                    ops.append(IRNode(
                        MG_OP_CONCAT, ov.mg_dtype,
                        inputs=[an, bn],
                        outputs=[out_nm],
                        u=[M, K0, K1, 0, 0, 0, 0, 0],
                    ))
                    nxt.append((out_nm, merged_sh_t))
                items = nxt
            continue

        # ---- Pattern H: Standalone AllReduce & Router-Subspace AllReduce ----
        if _is_op(node, "mesh::all_reduce_sum", "c10d_functional::all_reduce"):
            x_n = node.args[0]
            ov = ensure_val(node)
            rows = math.prod(ov.shape[:-1]) if len(ov.shape) > 1 else 1
            dim = ov.shape[-1]
            _emit_crossing_tail(
                resolve(x_n), ov, rows, dim, node, published=0,
                crossing_spec=(rows * dim, _dtype_itemsize(ov.mg_dtype), wm_int, 0),
            )
            continue

        if _is_op(node, "mesh::router_subspace_allreduce"):
            x_n, qr_n, perp_cid = node.args[:3]
            ov = ensure_val(node)
            rows = math.prod(ov.shape[:-1]) if len(ov.shape) > 1 else 1
            dim = ov.shape[-1]
            r_sub = vals[resolve(qr_n)].shape[-1]
            ops.append(IRNode(
                MG_OP_ROUTER_SUBSPACE_ALLREDUCE, ov.mg_dtype,
                inputs=[resolve(x_n), resolve(qr_n)],
                outputs=[node.name],
                u=[0, rows, dim, r_sub, int(perp_cid), 0, 0, 0],
                crossing_spec=(rows * dim, _dtype_itemsize(ov.mg_dtype), wm_int, 0) if world_size > 1 else None,
            ))
            continue

        # ---- Pattern I: Elementwise & Weak-Bisimulation Canonicalization (causal masks, decomposed softmax, einsum/matmul) ----
        if _is_op(node, "aten::full", "aten::ones"):
            fill_v = 1.0 if _is_op(node, "aten::ones") else (node.args[1] if len(node.args) > 1 else None)
            if (
                isinstance(fill_v, (int, float, bool))
                and node not in output_nodes
                and list(node.users)
                and all(_is_op(u, "aten::triu") for u in node.users)
            ):
                full_const_nodes[node.name] = float(fill_v)
                continue

        if _is_op(node, "aten::triu"):
            src_n = node.args[0]
            if (
                isinstance(src_n, fx.Node)
                and src_n.name in full_const_nodes
                and node not in output_nodes
            ):
                fv = full_const_nodes[src_n.name]
                diag = int(node.args[1]) if len(node.args) > 1 else int(node.kwargs.get("diagonal", 0))
                # Supports both additive `-inf` mask (`triu(full(-inf), d)`) and bool mask (`triu(ones(bool), d)`)!
                if fv < -1.0e9 or fv == 1.0:
                    causal_mask_nodes[node.name] = diag
                    continue

        if _is_op(node, "aten::masked_fill"):
            x_n, m_n, val_v = node.args[0], node.args[1], node.args[2]
            if (
                isinstance(m_n, fx.Node)
                and m_n.name in causal_mask_nodes
                and isinstance(val_v, (int, float))
                and float(val_v) < -1.0e9
            ):
                from .numerics_ir import MG_OP_AIR_KERNEL

                ov = ensure_val(node)
                ops.append(IRNode(
                    MG_OP_AIR_KERNEL, ov.mg_dtype,
                    inputs=[resolve(x_n)],
                    outputs=[node.name],
                    u=[0] * 8,
                    attrs={"causal_mask_diag": causal_mask_nodes[m_n.name]},
                ))
                continue

        # Weak-bisimulation canonicalization of decomposed softmax (canonical matcher: .fx_lower)
        if (dm := _match_decomposed_softmax(node)) is not None:
            from .numerics_ir import MG_OP_AIR_KERNEL

            x_n, dim_i, div_u, sm_consumed = dm
            consumed.update(sm_consumed)
            ov = ensure_val(div_u)
            ops.append(IRNode(
                MG_OP_AIR_KERNEL, ov.mg_dtype,
                inputs=[resolve(x_n)],
                outputs=[div_u.name],
                u=[0] * 8,
                attrs={"softmax_dim": dim_i},
            ))
            continue

        if _is_op(node, "aten::einsum", "aten::bmm", "aten::matmul", "aten::mm"):
            from .contract_ir import TensorContract, row_major_strides
            from .numerics_ir import MG_OP_AIR_KERNEL

            def _resolve_contract_op(op_n: fx.Node) -> tuple[str, tuple[int, ...], tuple[int, ...] | None]:
                if op_n.name in strided_views:
                    return strided_views[op_n.name]
                sh_n, _ = _node_shape_dtype(op_n)
                return resolve(op_n), tuple(int(x) for x in sh_n), None

            ov = ensure_val(node)
            if _is_op(node, "aten::einsum"):
                from .fx_einsum_desugar import (
                    decompose_multi_einsum,
                    desugar_binary_einsum,
                    desugar_unary_einsum_permute,
                )

                eq = str(node.args[0])
                op_nodes = list(node.args[1])
                resolved_ops = [_resolve_contract_op(n) for n in op_nodes]
                if len(resolved_ops) == 1:
                    b0, sh0, st0 = resolved_ops[0]
                    perm = desugar_unary_einsum_permute(eq, sh0)
                    if perm is not None:
                        base_st = st0 if st0 is not None else row_major_strides(sh0)
                        strided_views[node.name] = (b0, tuple(sh0[p] for p in perm), tuple(base_st[p] for p in perm))
                        continue
                    raise NotImplementedError(f"Unsupported unary einsum {eq!r}")
                if len(resolved_ops) == 2:
                    (b0, sh0, st0), (b1, sh1, st1) = resolved_ops
                    contract = desugar_binary_einsum(eq, sh0, sh1, a_strides=st0, b_strides=st1)
                    if contract is None:
                        raise NotImplementedError(f"Unsupported einsum contraction {eq!r} on shapes {sh0}, {sh1}")
                    ops.append(IRNode(
                        MG_OP_AIR_KERNEL, ov.mg_dtype,
                        inputs=[b0, b1],
                        outputs=[node.name],
                        u=[0] * 8,
                        attrs={"contract": contract},
                    ))
                    continue
                steps = decompose_multi_einsum(eq, [x[1] for x in resolved_ops])
                pool: list[tuple[str, tuple[int, ...], tuple[int, ...] | None]] = list(resolved_ops)
                eb = _dtype_itemsize(ov.mg_dtype)
                for si, (bin_eq, ia, ib) in enumerate(steps):
                    ba, sha, sta = pool[ia]
                    bb, shb, stb = pool[ib]
                    c_step = desugar_binary_einsum(bin_eq, sha, shb, a_strides=sta, b_strides=stb)
                    if c_step is None:
                        raise NotImplementedError(f"Unsupported decomposed einsum step {bin_eq!r} on {sha}, {shb}")
                    is_last = si == (len(steps) - 1)
                    out_nm = node.name if is_last else f"{node.name}__ein{si}"
                    if not is_last:
                        vals[out_nm] = IRValue(out_nm, c_step.out_shape, ov.mg_dtype, math.prod(c_step.out_shape) * eb)
                    ops.append(IRNode(
                        MG_OP_AIR_KERNEL, ov.mg_dtype,
                        inputs=[ba, bb],
                        outputs=[out_nm],
                        u=[0] * 8,
                        attrs={"contract": c_step},
                    ))
                    pool.append((out_nm, c_step.out_shape, None))
                continue
            else:
                (b0, sh0, st0) = _resolve_contract_op(node.args[0])
                (b1, sh1, st1) = _resolve_contract_op(node.args[1])
                if len(sh0) < 2 or len(sh1) < 2:
                    raise NotImplementedError(f"Unsupported matmul ranks {sh0} x {sh1}")
                contract = TensorContract.from_matmul(sh0, sh1, a_strides=st0, b_strides=st1)
                ops.append(IRNode(
                    MG_OP_AIR_KERNEL, ov.mg_dtype,
                    inputs=[b0, b1],
                    outputs=[node.name],
                    u=[0] * 8,
                    attrs={"contract": contract},
                ))
                u1_mm = _single_user_chain(node)
                if u1_mm is not None and _is_op(u1_mm, "mesh::all_reduce_sum", "c10d_functional::all_reduce"):
                    consumed.add(u1_mm)
                    m_mm = math.prod(ov.shape[:-1]) if len(ov.shape) >= 2 else 1
                    n_mm = int(ov.shape[-1])
                    cid_mm = (m_mm * n_mm, _dtype_itemsize(ov.mg_dtype), wm_int, 0) if world_size > 1 else None
                    _emit_crossing_tail(node.name, ov, m_mm, n_mm, u1_mm, published=0, crossing_spec=cid_mm)
                continue

        if _is_op(node, "aten::softmax", "aten::_softmax"):
            from .numerics_ir import MG_OP_AIR_KERNEL

            x_n = node.args[0]
            dim = int(node.args[1])
            ov = ensure_val(node)
            ops.append(IRNode(
                MG_OP_AIR_KERNEL, ov.mg_dtype,
                inputs=[resolve(x_n)],
                outputs=[node.name],
                u=[0] * 8,
                attrs={"softmax_dim": dim},
            ))
            continue

        if _is_op(node, "aten::add"):
            a0, a1 = node.args[0], node.args[1]
            if isinstance(a0, fx.Node) and a0.name in causal_mask_nodes and isinstance(a1, fx.Node):
                from .numerics_ir import MG_OP_AIR_KERNEL

                ov = ensure_val(node)
                ops.append(IRNode(
                    MG_OP_AIR_KERNEL, ov.mg_dtype,
                    inputs=[resolve(a1)],
                    outputs=[node.name],
                    u=[0] * 8,
                    attrs={"causal_mask_diag": causal_mask_nodes[a0.name]},
                ))
                continue
            if isinstance(a1, fx.Node) and a1.name in causal_mask_nodes and isinstance(a0, fx.Node):
                from .numerics_ir import MG_OP_AIR_KERNEL

                ov = ensure_val(node)
                ops.append(IRNode(
                    MG_OP_AIR_KERNEL, ov.mg_dtype,
                    inputs=[resolve(a0)],
                    outputs=[node.name],
                    u=[0] * 8,
                    attrs={"causal_mask_diag": causal_mask_nodes[a1.name]},
                ))
                continue
            if isinstance(a0, fx.Node) and isinstance(a1, (int, float)):
                ov = ensure_val(node)
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(a0), None],
                    outputs=[node.name],
                    u=[math.prod(ov.shape), MG_EW_ADD_CONST, 0, 0, 0, 0, 0, 0],
                    f=[float(a1), 0.0, 0.0, 0.0],
                ))
                continue
            if isinstance(a1, fx.Node) and isinstance(a0, (int, float)):
                ov = ensure_val(node)
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(a1), None],
                    outputs=[node.name],
                    u=[math.prod(ov.shape), MG_EW_ADD_CONST, 0, 0, 0, 0, 0, 0],
                    f=[float(a0), 0.0, 0.0, 0.0],
                ))
                continue
            u1 = _single_user_chain(node)
            if u1 is not None and _is_op(u1, "aten::mul") and isinstance(u1.args[1], (int, float)):
                consumed.add(u1)
                ov = ensure_val(u1)
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(a0), resolve(a1)],
                    outputs=[u1.name],
                    u=[math.prod(ov.shape), MG_EW_ADD_SCALE, 0, 0, 0, 0, 0, 0],
                    f=[float(u1.args[1]), 0.0, 0.0, 0.0],
                ))
            else:
                ov = ensure_val(node)
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(a0), resolve(a1)],
                    outputs=[node.name],
                    u=[math.prod(ov.shape), MG_EW_ADD, 0, 0, 0, 0, 0, 0],
                ))
            continue

        if _is_op(node, "aten::mul"):
            a0, a1 = node.args[0], node.args[1]
            ov = ensure_val(node)
            if isinstance(a1, (int, float)):
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(a0), None],
                    outputs=[node.name],
                    u=[math.prod(ov.shape), MG_EW_SCALE, 0, 0, 0, 0, 0, 0],
                    f=[float(a1), 0.0, 0.0, 0.0],
                ))
            elif isinstance(a0, (int, float)):
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(a1), None],
                    outputs=[node.name],
                    u=[math.prod(ov.shape), MG_EW_SCALE, 0, 0, 0, 0, 0, 0],
                    f=[float(a0), 0.0, 0.0, 0.0],
                ))
            else:
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(a0), resolve(a1)],
                    outputs=[node.name],
                    u=[math.prod(ov.shape), MG_EW_MUL, 0, 0, 0, 0, 0, 0],
                ))
            continue

        if _is_op(node, "aten::div") and isinstance(node.args[1], (int, float)) and float(node.args[1]) != 0.0:
            ov = ensure_val(node)
            ops.append(IRNode(
                MG_OP_ELEMENTWISE, ov.mg_dtype,
                inputs=[resolve(node.args[0]), None],
                outputs=[node.name],
                u=[math.prod(ov.shape), MG_EW_SCALE, 0, 0, 0, 0, 0, 0],
                f=[1.0 / float(node.args[1]), 0.0, 0.0, 0.0],
            ))
            continue

        if _is_gelu_op(node) or _is_silu_op(node) or _is_op(node, "aten::relu", "aten::tanh", "aten::sigmoid"):
            if _is_gelu_op(node):
                sub = MG_EW_GELU
            elif _is_silu_op(node):
                sub = MG_EW_SILU
            elif _is_op(node, "aten::tanh"):
                sub = MG_EW_TANH
            elif _is_op(node, "aten::sigmoid"):
                sub = MG_EW_SIGMOID
            else:
                sub = MG_EW_RELU
            ov = ensure_val(node)
            ops.append(IRNode(
                MG_OP_ELEMENTWISE, ov.mg_dtype,
                inputs=[resolve(node.args[0]), None],
                outputs=[node.name],
                u=[math.prod(ov.shape), sub, 0, 0, 0, 0, 0, 0],
            ))
            continue

        if _is_op(node, "aten::sub", "aten::rsub"):
            a, b = node.args[0], node.args[1]
            ov = ensure_val(node)
            is_rsub = _is_op(node, "aten::rsub")
            if isinstance(a, fx.Node) and isinstance(b, fx.Node):
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(b if is_rsub else a), resolve(a if is_rsub else b)],
                    outputs=[node.name],
                    u=[math.prod(ov.shape), MG_EW_SUB, 0, 0, 0, 0, 0, 0],
                ))
            elif isinstance(a, fx.Node) and isinstance(b, (int, float)):
                sub = MG_EW_RSUB_CONST if is_rsub else MG_EW_ADD_CONST
                cval = float(b) if is_rsub else -float(b)
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(a), None],
                    outputs=[node.name],
                    u=[math.prod(ov.shape), sub, 0, 0, 0, 0, 0, 0],
                    f=[cval, 0.0, 0.0, 0.0],
                ))
            elif isinstance(b, fx.Node) and isinstance(a, (int, float)):
                sub = MG_EW_ADD_CONST if is_rsub else MG_EW_RSUB_CONST
                cval = -float(a) if is_rsub else float(a)
                ops.append(IRNode(
                    MG_OP_ELEMENTWISE, ov.mg_dtype,
                    inputs=[resolve(b), None],
                    outputs=[node.name],
                    u=[math.prod(ov.shape), sub, 0, 0, 0, 0, 0, 0],
                    f=[cval, 0.0, 0.0, 0.0],
                ))
            else:
                raise NotImplementedError(f"Unsupported sub/rsub args: {node.args}")
            continue

        if _is_op(node, "aten::clone", "aten::copy"):
            ov = ensure_val(node)
            ops.append(IRNode(
                MG_OP_ELEMENTWISE, ov.mg_dtype,
                inputs=[resolve(node.args[0]), None],
                outputs=[node.name],
                u=[math.prod(ov.shape), MG_EW_COPY, 0, 0, 0, 0, 0, 0],
            ))
            continue

        raise NotImplementedError(f"Unsupported FX node in mesh-graph Metal lowering: {node.name} ({node.target})")

    # Mark graph outputs (and any alias ancestors) as persistent before IR passes so PassHoistTransientBuffers never marks them transient!
    for on in output_nodes:
        rn_name = resolve(on)
        cur_nm: str | None = rn_name
        while cur_nm is not None and cur_nm in vals:
            vals[cur_nm].is_persistent = True
            vals[cur_nm].buf_kind = MG_BUF_STATE
            cur_nm = vals[cur_nm].alias_of

    # Measure real per-channel weight RMS norms for Transform 1 (CodecExpr + NodeArch solver).
    if enable_ir_passes and ops and weight_tensors:
        from .numerics_ir import MG_OP_AIR_KERNEL as _MG_AIR_N
        _norms_cache: dict[tuple[str, int], list[float]] = {}

        def _col_rms(nm: str | None, rdim: int) -> list[float] | None:
            if nm is None or nm not in weight_tensors:
                return None
            ck = (nm, rdim)
            if ck not in _norms_cache:
                wt = weight_tensors[nm]
                _norms_cache[ck] = wt.float().pow(2).mean(dim=rdim).sqrt().cpu().tolist()
            return _norms_cache[ck]

        for _op in ops:
            if _op.attrs.get("channel_norms") is not None:
                continue
            if _op.kind == MG_OP_LINEAR and len(_op.inputs) >= 2:
                ns = _col_rms(_op.inputs[1], 0)
                if ns is not None and len(ns) == int(_op.u[2]):
                    _op.attrs["channel_norms"] = ns
            elif _op.kind == _MG_AIR_N and "contract" in _op.attrs and len(_op.inputs) >= 2:
                ec_n = _op.attrs["contract"]
                ns = _col_rms(_op.inputs[1], 0 if ec_n.trans_b else 1)
                if ns is not None and len(ns) == int(ec_n.K):
                    _op.attrs["channel_norms"] = ns
            elif _op.kind == MG_OP_GATE_UP_ACT and len(_op.inputs) >= 3:
                ng = _col_rms(_op.inputs[1], 0)
                nu = _col_rms(_op.inputs[2], 0)
                if ng is not None and nu is not None and len(ng) == int(_op.u[2]) == len(nu):
                    _op.attrs["channel_norms"] = [math.sqrt(0.5 * (a * a + b * b)) for a, b in zip(ng, nu)]
            elif _op.kind == _MG_AIR_N and "dual_contract_act" in _op.attrs and len(_op.inputs) >= 3:
                du_n = _op.attrs["dual_contract_act"]
                ng = _col_rms(_op.inputs[1], 0 if du_n.trans_b_g else 1)
                nu = _col_rms(_op.inputs[2], 0 if du_n.trans_b_u else 1)
                if ng is not None and nu is not None and len(ng) == int(du_n.K) == len(nu):
                    _op.attrs["channel_norms"] = [math.sqrt(0.5 * (a * a + b * b)) for a, b in zip(ng, nu)]

    resolved_arch = _resolve_node_arch_safe(node_arch, hardware)
    ir_graph = MeshIRGraph(nodes=ops, values=vals)
    ir_graph.metadata["node_arch"] = resolved_arch
    if enable_ir_passes:
        reg = build_node_kernel_specs(resolved_arch)
        run_numerics_ir_pipeline(
            ir_graph,
            min_snr_db=min_snr_db,
            tp_size=max(1, int(world_size)),
            tp_rank=int(rank),
            registry=reg,
            node_arch=resolved_arch,
            enable_auto_residual_carry=enable_auto_residual_carry,
            allow_air_kernels=allow_air_casts,
        )
        # Promote final BlockSplit MG_OP_WCODEC_LINEAR tier -> MG_OP_WCODEC_LINEAR_PUBLISH when
        # directly feeding a crossing tail (preserves PassAutoBlockSplitLinear expansion while
        # fusing the final tier into direct /mesh0 publish!).
        if world_size > 1:
            _ir_ops = ir_graph.nodes
            for _bi in range(len(_ir_ops) - 1):
                _prod = _ir_ops[_bi]
                _tail = _ir_ops[_bi + 1]
                if (
                    _prod.kind == MG_OP_WCODEC_LINEAR
                    and _prod.crossing_spec is None
                    and _prod.outputs
                    and _prod.outputs[0] is not None
                    and _tail.kind in (MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_CROSSING_SUM_SCONV)
                    and _tail.crossing_spec is not None
                    and _tail.inputs
                    and _tail.inputs[0] == _prod.outputs[0]
                    and (int(_tail.u[3]) & 1) == 0
                    and (int(_tail.u[4]) == 0)
                ):
                    _prod.kind = MG_OP_WCODEC_LINEAR_PUBLISH
                    _prod.crossing_spec = _tail.crossing_spec
                    _tail.crossing_spec = None
                    _tail.u[3] = int(_tail.u[3]) | 1

    return ir_graph, output_nodes, alias_map, state_meta, kept_weights, weight_bytes, len(nodes), horiz_packed_meta


def _resolve_metal_node_arch(node_arch: str | NodeArch | None = None) -> NodeArch:
    """Resolve an explicit ``NodeArch`` or auto-detect the host Apple Silicon ``NodeArch``."""
    if isinstance(node_arch, NodeArch):
        return node_arch
    if isinstance(node_arch, str) and node_arch.strip():
        return get_node_arch(node_arch)
    try:
        from .air_target import resolve_air_capability
        from .numerics_ir import _node_arch_from_air_cap

        det_cap = resolve_air_capability()
        if det_cap is not None:
            return _node_arch_from_air_cap(det_cap)
    except Exception:
        pass
    return M5_ULTRA_NODE


def solve_metal_graph_lowering_plan(
    ir_graph: MeshIRGraph,
    node_arch: str | NodeArch | None = None,
    *,
    candidate_states: Sequence[Any] | None = None,
    cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None,
) -> Any:
    """Solve graph-level ``(Basis, Gauge, Codec)`` seam DP and ``SolvedTileGraph`` on Apple Silicon."""
    from .fx_lower import lift_mesh_ir_to_tile_graph
    from .graph_lowering_dp import compile_to_solved_tile_graph

    eff_node = _resolve_metal_node_arch(node_arch)
    eff_cluster = cluster if cluster is not None else ir_graph.metadata.get("cluster_graph")
    eff_caps = (
        dma_caps
        if dma_caps is not None
        else getattr(ir_graph.metadata.get("resolved_fabric"), "dma_caps", None)
        or DmaDriverCaps.from_live_mesh0()
    )
    tile_graph = lift_mesh_ir_to_tile_graph(ir_graph)
    solved = compile_to_solved_tile_graph(
        ir_graph,
        eff_node,
        candidate_states=candidate_states,
        cluster=eff_cluster,
        dma_caps=eff_caps,
    )
    plan = solved.dp_plan
    summary = plan.to_summary_dict()
    ir_graph.metadata["tile_graph"] = tile_graph
    ir_graph.metadata["solved_tile_graph"] = solved
    ir_graph.metadata["solved_tile_graph_summary"] = solved.to_summary_dict()
    ir_graph.metadata["graph_lowering_plan"] = plan
    ir_graph.metadata["graph_lowering_plan_summary"] = summary
    for idx, ir_node in enumerate(ir_graph.nodes):
        raw_name = ir_node.attrs.get("node_id", ir_node.attrs.get("name"))
        choice = plan.choices.get(str(raw_name)) if raw_name else None
        if choice is None:
            prefix = f"n{idx}_"
            for cid, ch in plan.choices.items():
                if cid.startswith(prefix):
                    choice = ch
                    break
        if choice is not None:
            ir_node.attrs["solver_isa"] = choice.isa.value
            if choice.plan is not None:
                ir_node.attrs["solver_plan"] = choice.plan
    return plan


def compile_solved_tile_graph_to_metal(
    ir_graph_or_solved: Any,
    node_arch: str | NodeArch | None = None,
    *,
    candidate_states: Sequence[Any] | None = None,
) -> Any:
    """Thin consumer: lift/solve if needed and lower every op through ``solver_dispatch.lower_solved_tile_graph``."""
    from .fx_lower import lift_mesh_ir_to_tile_graph
    from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
    from .solver_dispatch import lower_solved_tile_graph

    eff_node = _resolve_metal_node_arch(node_arch)
    if isinstance(ir_graph_or_solved, SolvedTileGraph):
        solved = ir_graph_or_solved
    else:
        lift_mesh_ir_to_tile_graph(ir_graph_or_solved)
        solved = compile_to_solved_tile_graph(
            ir_graph_or_solved,
            eff_node,
            candidate_states=candidate_states,
        )
        meta = getattr(ir_graph_or_solved, "metadata", None)
        if isinstance(meta, dict):
            meta["solved_tile_graph"] = solved
            meta["solved_tile_graph_summary"] = solved.to_summary_dict()
    return lower_solved_tile_graph(solved, eff_node)


def lower_tile_program_via_solver(
    prog: Any,
    node_arch: str | NodeArch | None = None,
    *,
    measure_fn: Callable[[Any], float] | None = None,
) -> Any:
    """Solve and lower a standalone/lifted ``TileMonoidProgram`` via ``solver_dispatch.solve_and_lower``.

    Activates ``LoweringISA.APPLE_AIR_C2_CHUNKED`` automatically when ``solve_and_lower``
    selects chunked C2 affine scan on Apple Silicon (and routes NAX/SG8x8/Split-Reduce/SIMT
    strictly through ``solver_dispatch.EMITTERS``).
    """
    from .solver_dispatch import solve_and_lower

    eff_node = _resolve_metal_node_arch(node_arch)
    return solve_and_lower(prog, eff_node, measure_fn=measure_fn)


def lower_fx_to_mesh_ir(
    exported_program,
    *,
    world_size: int = 1,
    rank: int = 0,
    wire_mode: str | None = None,
    max_decode_steps: int = 128,
    hardware: str = "m5_ultra",
    node_arch: Any = None,
    enable_auto_residual_carry: bool = False,
    kv_policy: MixedKVPolicy | None = None,
    min_snr_db: float = 28.0,
    fabric: Any = None,
    participants: Sequence[Any] | None = None,
    coded_ir: Any = None,
) -> MeshIRGraph:
    """Lower a torch.export.ExportedProgram into an optimized MeshIRGraph without needing Metal runtime."""
    wm_str = wire_mode or os.environ.get("MESH_FX_WIRE", "auto")
    wm_int = WIRE_MODE_MAP[wm_str]
    ir_graph, _, _, _, _, _, _, _ = _lower_fx_to_ir_internal(
        exported_program,
        world_size=world_size,
        rank=rank,
        wm_int=wm_int,
        max_decode_steps=max_decode_steps,
        hardware=hardware,
        node_arch=node_arch,
        enable_ir_passes=True,
        enable_auto_residual_carry=enable_auto_residual_carry,
        kv_policy=kv_policy,
        min_snr_db=min_snr_db,
        allow_air_casts=True,
        coded_ir=coded_ir,
    )
    if world_size > 1:
        _schedule_mesh_ir_fabric_collectives(ir_graph, world_size, fabric=fabric, participants=participants)
    solve_metal_graph_lowering_plan(ir_graph, node_arch=node_arch or hardware)
    return ir_graph


def _emit_compiled_metal_from_ir(
    lib,
    handle,
    ir_graph: MeshIRGraph,
    output_specs: list[tuple[str, str, torch.dtype]],
    alias_map: dict[str, str],
    state_meta: dict[str, tuple[int, tuple[int, ...], torch.dtype]],
    kept_weights: list[torch.Tensor],
    weight_bytes: int,
    fx_node_count: int,
    horiz_packed_meta: dict[tuple[str, ...], tuple[int, int, int]],
    *,
    world_size: int = 1,
    rank: int = 0,
    wm_str: str = "auto",
    page_table_page_bytes: int = 4096,
    ring_transfers: tuple[RingWeightTransfer, ...] = (),
    shared_page_table_from: CompiledFXMetal | None = None,
    absorb_kv_buffers: tuple[str, ...] = (),
    page_table_reserve_bytes: int = 0,
    concurrent_with: tuple[CompiledFXMetal, ...] = (),
    lowering_backend: str | None = None,
    min_snr_db: float = 28.0,
    fabric: Any = None,
    participants: Sequence[Any] | None = None,
    coded_ir: Any = None,
) -> CompiledFXMetal:
    """Emit a native Metal command-buffer graph (`CompiledFXMetal`) from an optimized `MeshIRGraph`."""
    fabric_schedules, est_exposed_comm_us, fabric_relay_edges = _schedule_mesh_ir_fabric_collectives(
        ir_graph, world_size, fabric=fabric, participants=participants
    )
    vals = ir_graph.values
    ops = ir_graph.nodes

    def resolve_name(nm: str) -> str:
        cur = nm
        while cur in alias_map:
            cur = alias_map[cur]
        return cur

    # 3. Assign persistent state buffers to graph outputs (so callers can read them zero-copy!)
    def _ensure_output_buf(nm: str) -> int:
        tv = vals[nm]
        if tv.buf_id >= 0:
            return tv.buf_id
        if tv.alias_of is not None:
            pbid = _ensure_output_buf(tv.alias_of)
            tv.buf_id = lib.mesh_graph_add_buffer(handle, tv.nbytes, MG_BUF_VIEW, None, pbid, tv.alias_byte_off)
            tv.buf_kind = MG_BUF_VIEW
            tv.is_persistent = True
            return tv.buf_id
        tv.buf_id = lib.mesh_graph_add_buffer(handle, tv.nbytes, MG_BUF_STATE, None, -1, 0)
        tv.buf_kind = MG_BUF_STATE
        tv.is_persistent = True
        return tv.buf_id

    output_meta: list[tuple[str, int, tuple[int, ...], torch.dtype]] = []
    output_val_names: set[str] = set()
    for on_name, raw_rn_name, dt in output_specs:
        rn_name = resolve_name(raw_rn_name)
        output_val_names.add(rn_name)
        tv = vals[rn_name]
        bid = _ensure_output_buf(rn_name)
        output_meta.append((on_name, bid, tv.shape, dt))

    # 3a. Compile-time constant-folding of static weight `pack_domain` ops:
    #     Pre-pack immutable DataDomain.WEIGHT buffers ONCE at compile time into
    #     persistent MG_BUF_WEIGHT multi-dtype strata, eliding runtime GPU weight
    #     packing and freeing transient page-table bytes.
    mutated_vals: set[str] = set()
    for _op in ops:
        for _o in _op.outputs:
            if _o is not None:
                mutated_vals.add(_o)
    folded_weight_packs = 0
    if ops and hasattr(lib, "mesh_graph_buffer_ptr"):
        from .numerics_ir import MG_OP_AIR_KERNEL

        def _alloc_weight_buf(t: torch.Tensor) -> int:
            t_c = t.contiguous()
            nb = int(t_c.numel() * t_c.element_size())
            bid = lib.mesh_graph_add_buffer(handle, max(nb, 4), MG_BUF_WEIGHT, None, -1, 0)
            if bid < 0:
                raise RuntimeError(f"mesh_graph_add_buffer(folded weight, {nb}B) failed with rc={bid}")
            dptr = lib.mesh_graph_buffer_ptr(handle, bid)
            if dptr and nb:
                C.memmove(dptr, C.c_void_p(t_c.data_ptr()), nb)
            return bid

        # First fold static MG_OP_TRANSPOSE on immutable weights (e.g. trans_b=False [K, N] -> [N, K])
        pre_ops: list[IRNode] = []
        for _op in ops:
            if (
                _op.kind == MG_OP_TRANSPOSE
                and _op.mg_dtype == MG_DTYPE_BF16
                and _op.inputs
                and _op.inputs[0] is not None
                and _op.inputs[0] in vals
                and _op.inputs[0] not in mutated_vals
                and int(_op.u[2]) == 1
                and int(_op.u[4]) in (0, 1)
                and _op.outputs
                and _op.outputs[0] is not None
                and _op.outputs[0] not in output_val_names
            ):
                src_v = vals[_op.inputs[0]]
                if src_v.domain == DataDomain.WEIGHT and src_v.buf_kind in (MG_BUF_WEIGHT, MG_BUF_VIEW) and src_v.buf_id >= 0:
                    src_ptr = lib.mesh_graph_buffer_ptr(handle, src_v.buf_id)
                    a_d, b_d = int(_op.u[0]), int(_op.u[1])
                    if src_ptr and src_v.nbytes >= a_d * b_d * 2:
                        raw_t = torch.frombuffer(
                            (C.c_uint8 * (a_d * b_d * 2)).from_address(src_ptr),
                            dtype=torch.uint16,
                        ).view(a_d, b_d)
                        trans_arr = raw_t.t().contiguous()
                        ov = vals[_op.outputs[0]]
                        ov.buf_id = _alloc_weight_buf(trans_arr)
                        ov.buf_kind = MG_BUF_WEIGHT
                        ov.is_persistent = True
                        ov.domain = DataDomain.WEIGHT
                        ov.nbytes = int(trans_arr.numel() * trans_arr.element_size())
                        weight_bytes += ov.nbytes
                        mutated_vals.discard(_op.outputs[0])
                        continue
            pre_ops.append(_op)
        ops = pre_ops

        # Populate static int32 permutation buffers referenced by any dynamic pack_domain / fused pack node
        for _op in ops:
            if _op.kind != MG_OP_AIR_KERNEL:
                continue
            for _ak in ("pack_domain", "rmsnorm_pack_domain", "act_mul_pack_domain"):
                _ps = _op.attrs.get(_ak)
                if _ps is None:
                    continue
                _pbuf = _ps.get("perm_buf")
                _pidx = _ps.get("perm_indices")
                if _pbuf and _pidx and _pbuf in vals and vals[_pbuf].buf_id < 0:
                    parr = torch.tensor(_pidx, dtype=torch.int32)
                    pv = vals[_pbuf]
                    pv.buf_id = _alloc_weight_buf(parr)
                    pv.buf_kind = MG_BUF_WEIGHT
                    pv.is_persistent = True
                    pv.nbytes = int(parr.numel() * parr.element_size())
                    weight_bytes += pv.nbytes

        folded_ops: list[IRNode] = []
        folded_src_names: set[str] = set()
        for _op in ops:
            pk = _op.attrs.get("pack_domain") if _op.kind == MG_OP_AIR_KERNEL else None
            if (
                pk is not None
                and _op.inputs
                and _op.inputs[0] is not None
                and _op.inputs[0] in vals
                and _op.inputs[0] not in mutated_vals
                and pk.get("kind") in ("pack_mixed_stratum", "quant_row_i8")
            ):
                src_nm = _op.inputs[0]
                src_v = vals[src_nm]
                if (
                    src_v.domain == DataDomain.WEIGHT
                    and src_v.buf_kind in (MG_BUF_WEIGHT, MG_BUF_VIEW)
                    and src_v.buf_id >= 0
                    and src_v.mg_dtype == MG_DTYPE_BF16
                    and all(o is not None and o not in output_val_names for o in _op.outputs)
                ):
                    src_ptr = lib.mesh_graph_buffer_ptr(handle, src_v.buf_id)
                    rows_p = int(pk["rows"])
                    k_p = int(pk["K"])
                    k_raw = int(pk.get("K_raw", k_p))
                    perm_idx = pk.get("perm_indices") or ()
                    if src_ptr and rows_p > 0 and k_p > 0 and src_v.nbytes >= rows_p * k_raw * 2:
                        raw_src = torch.frombuffer(
                            (C.c_uint8 * (rows_p * k_raw * 2)).from_address(src_ptr),
                            dtype=torch.uint16,
                        ).view(rows_p, k_raw)
                        if perm_idx and len(perm_idx) == k_raw:
                            raw_src = raw_src[:, torch.tensor(perm_idx, dtype=torch.int64)]
                        if k_raw < k_p:
                            raw_u16 = torch.zeros((rows_p, k_p), dtype=torch.uint16)
                            raw_u16[:, :k_raw].copy_(raw_src)
                        else:
                            raw_u16 = raw_src
                        w_f32 = (raw_u16.to(torch.int32) << 16).view(torch.float32)
                        if pk["kind"] == "pack_mixed_stratum" and len(_op.outputs) == 3:
                            k_bf = int(pk["k_bf16"])
                            qb = int(pk.get("q_bits", 8))
                            hi_u16 = raw_u16[:, :k_bf].contiguous()
                            lo_f = w_f32[:, k_bf:]
                            qmax = 7.0 if qb == 4 else 127.0
                            amax = lo_f.abs().amax(dim=1).clamp(min=1.0e-8).to(torch.float32)
                            sc_f = (amax / qmax).to(torch.float32)
                            inv_sc = (1.0 / sc_f).unsqueeze(1)
                            q_i8 = torch.round(lo_f * inv_sc).clamp(-qmax, qmax).to(torch.int8)
                            if qb == 4:
                                q_u8 = q_i8.view(torch.uint8)
                                lo_arr = ((q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)).contiguous()
                            else:
                                lo_arr = q_i8.contiguous()
                            for out_nm, arr in zip(_op.outputs, (hi_u16, lo_arr, sc_f)):
                                ov = vals[out_nm]
                                ov.buf_id = _alloc_weight_buf(arr)
                                ov.buf_kind = MG_BUF_WEIGHT
                                ov.is_persistent = True
                                ov.domain = DataDomain.WEIGHT
                                ov.nbytes = int(arr.numel() * arr.element_size())
                                weight_bytes += ov.nbytes
                            folded_src_names.add(src_nm)
                            folded_weight_packs += 1
                            continue
                        if pk["kind"] == "quant_row_i8" and len(_op.outputs) == 2:
                            amax = w_f32.abs().amax(dim=1).clamp(min=1.0e-8).to(torch.float32)
                            sc_f = (amax / 127.0).to(torch.float32)
                            inv_sc = (1.0 / sc_f).unsqueeze(1)
                            q_i8 = torch.round(w_f32 * inv_sc).clamp(-127.0, 127.0).to(torch.int8).contiguous()
                            for out_nm, arr in zip(_op.outputs, (q_i8, sc_f)):
                                ov = vals[out_nm]
                                ov.buf_id = _alloc_weight_buf(arr)
                                ov.buf_kind = MG_BUF_WEIGHT
                                ov.is_persistent = True
                                ov.domain = DataDomain.WEIGHT
                                ov.nbytes = int(arr.numel() * arr.element_size())
                                weight_bytes += ov.nbytes
                            folded_src_names.add(src_nm)
                            folded_weight_packs += 1
                            continue
            folded_ops.append(_op)
        if folded_weight_packs:
            ir_graph.nodes = folded_ops
            ops = ir_graph.nodes
            ir_graph.metadata["folded_weight_packs"] = folded_weight_packs
            # Release dead BF16 original weight MTLBuffers whose pack_domain consumers were all folded.
            live_buf_ids: set[int] = set()
            for _op in ops:
                for _nm in (*_op.inputs, *_op.outputs):
                    if _nm is not None and _nm in vals:
                        _v = vals[_nm]
                        if _v.buf_id >= 0:
                            live_buf_ids.add(_v.buf_id)
            for _onm in output_val_names:
                if _onm in vals and vals[_onm].buf_id >= 0:
                    live_buf_ids.add(vals[_onm].buf_id)
            for _v in vals.values():
                if _v.alias_of is not None and _v.alias_of in vals and _v.buf_id in live_buf_ids:
                    _pv = vals[_v.alias_of]
                    if _pv.buf_id >= 0:
                        live_buf_ids.add(_pv.buf_id)
            released_bids: set[int] = set()
            released_ptrs: set[int] = set()
            for _snm in folded_src_names:
                _sv = vals.get(_snm)
                if (
                    _sv is not None
                    and _sv.buf_kind == MG_BUF_WEIGHT
                    and _sv.buf_id >= 0
                    and _sv.buf_id not in live_buf_ids
                    and _sv.buf_id not in released_bids
                ):
                    _sptr = lib.mesh_graph_buffer_ptr(handle, _sv.buf_id)
                    if _sptr:
                        released_ptrs.add(int(_sptr))
                    if hasattr(lib, "mesh_graph_release_buffer"):
                        lib.mesh_graph_release_buffer(handle, _sv.buf_id)
                    weight_bytes = max(0, weight_bytes - _sv.nbytes)
                    released_bids.add(_sv.buf_id)
                    _sv.buf_id = -1
                    _sv.nbytes = 0
            if released_bids:
                for _st_k in [k for k, (bid, _, _) in state_meta.items() if bid in released_bids]:
                    state_meta.pop(_st_k, None)
                if released_ptrs:
                    kept_weights = [t for t in kept_weights if int(t.data_ptr()) not in released_ptrs]

    # 3a2. MonoidFold Split-KV materialization driven by TileMonoidIR PassFactorMonoidFold (ALG_C1_LIFTED):
    #      Reads sched.split_kv directly from the elaborated TileMonoidProgram instead of re-deriving
    #      Split-KV heuristics inside the Metal frontend.
    if ops:
        from .numerics_ir import MG_OP_AIR_KERNEL as _MG_OP_AIR_SKV

        skv_nodes: list[IRNode] = []
        skv_seq = 0
        skv_rewrites = 0
        for _op in ops:
            if (
                _op.kind == _MG_OP_AIR_SKV
                and "streaming_softmax" in _op.attrs
                and len(_op.inputs) == 5
                and len(_op.outputs) == 1
            ):
                sc = _op.attrs["streaming_softmax"]
                sched = getattr(sc, "schedule", None)
                if (
                    sched is not None
                    and sc.q_domain is not None
                    and sc.k_domain is not None
                    and sc.q_domain.mma_flavor(sc.k_domain) == "8@8_i8"
                    and not sc.causal
                    and int(sc.window_size) == 0
                    and not sc.save_lse
                    and sc.index_gather is None
                    and int(sc.D_v) <= 256
                ):
                    BKV = int(sched.bkv)
                    Q_l, KV_l, D_v, TB = int(sc.Q_len), int(sc.KV_len), int(sc.D_v), int(sc.total_batch)
                    # Honor PassFactorMonoidFold's split_kv (clamped to exact power-of-2 BKV divisor)
                    req_s = int(getattr(sched, "split_kv", 1))
                    num_splits = 1
                    for cand_s in (8, 4, 2):
                        if cand_s <= req_s and (KV_l % (cand_s * BKV)) == 0 and (KV_l // cand_s) >= 256:
                            num_splits = cand_s
                            break
                    if num_splits > 1:
                        skv_seq += 1
                        op_nm = f"__skv_opart_{skv_seq}"
                        lse_nm = f"__skv_lse_{skv_seq}"
                        vals[op_nm] = IRValue(
                            op_nm,
                            (TB * num_splits, Q_l, D_v),
                            MG_DTYPE_F32,
                            TB * num_splits * Q_l * D_v * 4,
                        )
                        vals[lse_nm] = IRValue(
                            lse_nm,
                            (TB * num_splits, Q_l),
                            MG_DTYPE_F32,
                            TB * num_splits * Q_l * 4,
                        )
                        skv_nodes.append(
                            IRNode(
                                _MG_OP_AIR_SKV,
                                MG_DTYPE_F32,
                                inputs=list(_op.inputs),
                                outputs=[op_nm, lse_nm],
                                attrs={"streaming_softmax_splitkv": {"sc": sc, "num_splits": num_splits}},
                            )
                        )
                        skv_nodes.append(
                            IRNode(
                                _MG_OP_AIR_SKV,
                                MG_DTYPE_BF16,
                                inputs=[op_nm, lse_nm],
                                outputs=list(_op.outputs),
                                attrs={
                                    "splitkv_reduce": {
                                        "total_batch": TB,
                                        "Q_len": Q_l,
                                        "D_v": D_v,
                                        "num_splits": num_splits,
                                    }
                                },
                            )
                        )
                        skv_rewrites += 1
                        continue
            skv_nodes.append(_op)
        if skv_rewrites:
            ir_graph.nodes = skv_nodes
            ops = ir_graph.nodes
            ir_graph.metadata["splitkv_rewrites"] = skv_rewrites

    # 3b. Actively consume PassTileAlgebraify annotations BEFORE unified page-table packing:
    #   - Elide tile_elidable_slice_pad ops and rewire consumer inputs to upstream padded buffers.
    #   - Bump transient/activation IRValue nbytes to cover tile-aligned columns (n_aligned > n_valid).
    tile_value_extents: dict[str, tuple[int, int]] = dict(
        ir_graph.metadata.get("tile_value_extents", {})
    )
    elided_redirect: dict[str, str] = {}
    elided_ops: list[dict[str, Any]] = []
    kept_ops: list[IRNode] = []

    def _resolve_elided(nm: str | None) -> str | None:
        if nm is None:
            return None
        cur = nm
        seen: set[str] = set()
        while cur in elided_redirect and cur not in seen:
            seen.add(cur)
            cur = elided_redirect[cur]
        return cur

    for op_idx, op in enumerate(ops):
        op.inputs = [_resolve_elided(inp) for inp in op.inputs]
        out_names = [nm for nm in op.outputs if nm is not None]
        in_names = [nm for nm in op.inputs if nm is not None]
        if (
            op.attrs.get("tile_elidable_slice_pad")
            and len(out_names) == 1
            and len(in_names) >= 1
            and out_names[0] not in output_val_names
        ):
            out_nm = out_names[0]
            src_nm = in_names[0]
            elided_redirect[out_nm] = src_nm
            alias_map[out_nm] = src_nm
            elided_ops.append(
                {
                    "op_idx": op_idx,
                    "kind": int(op.kind),
                    "elided_output": out_nm,
                    "wired_to": src_nm,
                }
            )
            continue
        kept_ops.append(op)

    if elided_ops:
        ir_graph.nodes = kept_ops
        ops = ir_graph.nodes

    aligned_buffers: dict[str, dict[str, int]] = {}
    for val_nm, ext_pair in tile_value_extents.items():
        if val_nm in elided_redirect:
            continue
        tv = vals.get(val_nm)
        if tv is None or tv.is_persistent or tv.alias_of is not None or tv.buf_id >= 0:
            continue
        valid_ext, aligned_ext = int(ext_pair[0]), int(ext_pair[1])
        if aligned_ext > valid_ext > 0 and tv.shape:
            last_dim = tv.shape[-1]
            if isinstance(last_dim, int) and last_dim == valid_ext:
                rows = (
                    math.prod(int(d) for d in tv.shape[:-1])
                    if len(tv.shape) > 1
                    else 1
                )
                aligned_nbytes = rows * aligned_ext * _dtype_itemsize(tv.mg_dtype)
                if aligned_nbytes > tv.nbytes:
                    aligned_buffers[val_nm] = {
                        "orig_nbytes": int(tv.nbytes),
                        "aligned_nbytes": int(aligned_nbytes),
                        "valid_extent": valid_ext,
                        "aligned_extent": aligned_ext,
                    }
                    tv.nbytes = aligned_nbytes

    # 3b1. Same-Wave Coflow Coalescing Pass (world_size > 1):
    #      Detects >= 2 independent same-wave MG_OP_ALLREDUCE ops with identical (dtype, wire, peer_mask, dim)
    #      produced by disjoint parallel ops and coalesces them into ONE single crossing (1 doorbell,
    #      1 Steiner multicast tree, 1 mesh_ring_ret, zero extra copies via destination-passing MG_BUF_VIEWs!).
    if world_size > 1 and os.environ.get("MESH_COALESCE_COFLOWS", "1") != "0" and len(ops) >= 2:
        _cc_c1: dict[str, int] = {}
        _prod_of_c1: dict[str, int] = {}
        _first_cons_c1: dict[str, int] = {}
        for _oi, _n in enumerate(ops):
            for _inp in _n.inputs:
                if _inp is not None:
                    _cc_c1[_inp] = _cc_c1.get(_inp, 0) + 1
                    if _inp not in _first_cons_c1:
                        _first_cons_c1[_inp] = _oi
            for _out in _n.outputs:
                if _out is not None:
                    _prod_of_c1[_out] = _oi
        # Compute simple wave per op to identify truly concurrent independent AllReduces
        _vw_c1: dict[str, int] = {}
        _ow_c1: list[int] = [0] * len(ops)
        for _oi, _n in enumerate(ops):
            _w = 0
            for _inp in _n.inputs:
                if _inp is not None:
                    _r = _inp
                    while _r in vals and vals[_r].alias_of is not None:
                        _r = vals[_r].alias_of
                    if _r in _vw_c1:
                        _w = max(_w, _vw_c1[_r] + 1)
            _ow_c1[_oi] = _w
            for _out in _n.outputs:
                if _out is not None:
                    _r = _out
                    while _r in vals and vals[_r].alias_of is not None:
                        _r = vals[_r].alias_of
                    _vw_c1[_r] = max(_vw_c1.get(_r, -1), _w)

        _c1_buckets: dict[tuple[int, int, int, int, int, str], list[int]] = {}
        for _oi, _n in enumerate(ops):
            if (
                _n.kind == MG_OP_ALLREDUCE
                and int(_n.u[3]) == 0
                and int(_n.u[4]) == 0
                and _n.crossing_spec is not None
                and len(_n.inputs) >= 1 and _n.inputs[0] is not None
                and all(_xi is None for _xi in _n.inputs[1:])
                and len(_n.outputs) >= 1 and _n.outputs[0] is not None
                and all(_xo is None for _xo in _n.outputs[1:])
            ):
                _xnm = _n.inputs[0]
                _ynm = _n.outputs[0]
                _xv = vals.get(_xnm)
                _yv = vals.get(_ynm)
                if (
                    _xv is not None and _yv is not None
                    and not _xv.is_persistent and _xv.buf_id < 0
                    and not _yv.is_persistent and _yv.alias_of is None and _yv.buf_id < 0
                    and _cc_c1.get(_xnm, 0) == 1
                ):
                    if _xv.alias_of is None and _xnm in _prod_of_c1:
                        _mode_tag = ""
                    elif (
                        _xv.alias_of is not None
                        and _xv.alias_of in vals
                        and not vals[_xv.alias_of].is_persistent
                        and vals[_xv.alias_of].alias_of is None
                        and _xv.alias_of in _prod_of_c1
                    ):
                        _mode_tag = f"view:{_xv.alias_of}"
                    else:
                        continue
                    _key = (
                        _ow_c1[_oi],
                        int(_n.mg_dtype),
                        int(_n.crossing_spec[2]),
                        int(_n.attrs.get("crossing_peer_mask", 0)),
                        int(_n.u[2]),
                        _mode_tag,
                    )
                    _c1_buckets.setdefault(_key, []).append(_oi)

        _c1_skip: set[int] = set()
        _c1_insert_after: dict[int, list[IRNode]] = {}
        _c1_seq = 0
        _c1_coalesced = 0
        for (_w_k, _dt_k, _wm_k, _pm_k, _dim_k, _mode_tag), _grp_ois in _c1_buckets.items():
            if len(_grp_ois) < 2:
                continue
            _esz_k = int(ops[_grp_ois[0]].crossing_spec[1])
            _min_cons = min(_first_cons_c1.get(ops[oi].outputs[0], len(ops)) for oi in _grp_ois)
            if _mode_tag.startswith("view:"):
                _parent_nm = _mode_tag[5:]
                _max_prod = _prod_of_c1[_parent_nm]
                if _max_prod >= _min_cons:
                    continue
                # Sort by byte offset and verify exact contiguity inside the shared horizontal-GEMM parent buffer
                _grp_sorted = sorted(_grp_ois, key=lambda oi: int(vals[ops[oi].inputs[0]].alias_byte_off))
                _base_off = int(vals[ops[_grp_sorted[0]].inputs[0]].alias_byte_off)
                _cur_off = _base_off
                _contig = True
                for _oi in _grp_sorted:
                    _xv_m = vals[ops[_oi].inputs[0]]
                    _mb = int(ops[_oi].u[1]) * _dim_k * _esz_k
                    if int(_xv_m.alias_byte_off) != _cur_off or int(_xv_m.nbytes) != _mb:
                        _contig = False
                        break
                    _cur_off += _mb
                if not _contig:
                    continue
                _grp_ois = _grp_sorted
                _c1_seq += 1
                _tot_rows = sum(int(ops[oi].u[1]) for oi in _grp_ois)
                _tot_bytes = _tot_rows * _dim_k * _esz_k
                if _base_off == 0 and _tot_bytes == int(vals[_parent_nm].nbytes):
                    _tx_cat_nm = _parent_nm
                else:
                    _tx_cat_nm = f"__cf_txv_{_c1_seq}"
                    vals[_tx_cat_nm] = IRValue(
                        _tx_cat_nm, (_tot_rows, _dim_k), _dt_k, _tot_bytes,
                        buf_kind=MG_BUF_VIEW, alias_of=_parent_nm, alias_byte_off=_base_off,
                    )
                _yo_cat_nm = f"__cf_yo_{_c1_seq}"
                vals[_yo_cat_nm] = IRValue(_yo_cat_nm, (_tot_rows, _dim_k), _dt_k, _tot_bytes, buf_kind=MG_BUF_TRANSIENT)
                _row_off = 0
                for _oi in _grp_ois:
                    _nd_m = ops[_oi]
                    _mr = int(_nd_m.u[1])
                    _boff = _row_off * _dim_k * _esz_k
                    _ynm = _nd_m.outputs[0]
                    vals[_ynm].buf_kind = MG_BUF_VIEW
                    vals[_ynm].alias_of = _yo_cat_nm
                    vals[_ynm].alias_byte_off = _boff
                    _row_off += _mr
                    _c1_skip.add(_oi)
            else:
                # Ensure all producers are distinct and topologically precede every consumer of every coalesced output
                _prods = [_prod_of_c1[ops[oi].inputs[0]] for oi in _grp_ois]
                if len(set(_prods)) != len(_prods):
                    continue
                _max_prod = max(_prods)
                if _max_prod >= _min_cons:
                    continue
                _c1_seq += 1
                _tot_rows = sum(int(ops[oi].u[1]) for oi in _grp_ois)
                _tot_bytes = _tot_rows * _dim_k * _esz_k
                _tx_cat_nm = f"__cf_tx_{_c1_seq}"
                _yo_cat_nm = f"__cf_yo_{_c1_seq}"
                vals[_tx_cat_nm] = IRValue(_tx_cat_nm, (_tot_rows, _dim_k), _dt_k, _tot_bytes, buf_kind=MG_BUF_TRANSIENT)
                vals[_yo_cat_nm] = IRValue(_yo_cat_nm, (_tot_rows, _dim_k), _dt_k, _tot_bytes, buf_kind=MG_BUF_TRANSIENT)
                _row_off = 0
                for _oi in _grp_ois:
                    _nd_m = ops[_oi]
                    _mr = int(_nd_m.u[1])
                    _boff = _row_off * _dim_k * _esz_k
                    _xnm = _nd_m.inputs[0]
                    _ynm = _nd_m.outputs[0]
                    # Redirect producer's output buffer into a zero-copy view of _tx_cat_nm
                    vals[_xnm].buf_kind = MG_BUF_VIEW
                    vals[_xnm].alias_of = _tx_cat_nm
                    vals[_xnm].alias_byte_off = _boff
                    # Redirect AllReduce's output buffer into a zero-copy view of _yo_cat_nm
                    vals[_ynm].buf_kind = MG_BUF_VIEW
                    vals[_ynm].alias_of = _yo_cat_nm
                    vals[_ynm].alias_byte_off = _boff
                    _row_off += _mr
                    _c1_skip.add(_oi)
            _first_nd = ops[_grp_ois[0]]
            _cf_attrs = {}
            for _ak in ("crossing_peer_mask", "coflow_id", "coflow_priority", "coflow_pacing_bulk8", "fabric_collective_schedule"):
                if _ak in _first_nd.attrs:
                    _cf_attrs[_ak] = _first_nd.attrs[_ak]
            _cf_attrs["coalesced_coflow_count"] = len(_grp_ois)
            _c1_insert_after.setdefault(_max_prod, []).append(IRNode(
                MG_OP_ALLREDUCE,
                _dt_k,
                inputs=[_tx_cat_nm, None, None, None],
                outputs=[_yo_cat_nm, None],
                u=[0, _tot_rows, _dim_k, 0, 0, 0, 0, 0],
                f=list(_first_nd.f),
                crossing_spec=(_tot_rows * _dim_k, _esz_k, _wm_k, 0),
                attrs=_cf_attrs,
            ))
            _c1_coalesced += len(_grp_ois) - 1
        if _c1_coalesced:
            _new_ops_c1: list[IRNode] = []
            for _oi, _n in enumerate(ops):
                if _oi not in _c1_skip:
                    _new_ops_c1.append(_n)
                if _oi in _c1_insert_after:
                    _new_ops_c1.extend(_c1_insert_after[_oi])
            ir_graph.nodes = _new_ops_c1
            ops = ir_graph.nodes
            ir_graph.metadata["coalesced_coflows"] = _c1_coalesced

    # 3b2. Cost-Model-Driven TP4 Hierarchical Pairwise Plan (world_size == 4 on asymmetric fabric):
    #      MESH_TP4_HIER="auto" (default) queries solve_tp4_hierarchical_plan to enable 4-stage
    #      pipelined disjoint-cable hierarchical streaming in Step 3c whenever cut-bandwidth savings
    #      beat flat Steiner streaming (e.g. M >= 512 lossless BF16 gather on asymmetric 4-3-2-1-0+Mini).
    #      Explicit MESH_TP4_HIER="1" also lowers standalone non-GEMM AllReduces in Step 3b2.
    _eff_emit_node = _resolve_node_arch_safe(ir_graph.metadata.get("node_arch"), "m5_ultra")
    _tp4_fab = ir_graph.metadata.get("resolved_fabric")
    _eff_dma_caps = getattr(_tp4_fab, "dma_caps", None) or DmaDriverCaps.from_live_mesh0()
    _eff_page_bytes = max(1, int(_eff_dma_caps.page_bytes))
    _eff_fwht_q = max(1, int(_eff_emit_node.fwht_quantum))
    _tp4_hier_env = os.environ.get("MESH_TP4_HIER", "auto").strip().lower()
    _tp4_hier_oriented: tuple[int, int, int, int] | None = None
    _tp4_hier_op_chunks: dict[int, int] = {}
    if (
        world_size == 4
        and _tp4_hier_env != "0"
        and _tp4_fab is not None
        and len(ir_graph.metadata.get("fabric_participants", ())) == 4
    ):
        from .tile_monoid_ir import solve_tp4_hierarchical_plan as _solve_tp4_hier

        _tp4_parts = ir_graph.metadata["fabric_participants"]
        _cf_plan_h4 = ir_graph.metadata.get("coflow_schedule_plan")
        _rp_h4 = getattr(_cf_plan_h4, "rank_permutation", None) if _cf_plan_h4 is not None else None
        for _oi_h4, _nd_h4 in enumerate(ops):
            if (
                _nd_h4.kind == MG_OP_ALLREDUCE
                and int(_nd_h4.u[3]) == 0
                and int(_nd_h4.u[4]) == 0
                and _nd_h4.crossing_spec is not None
            ):
                _nel_h4, _esz_h4, _raw_wm_h4, _arg_h4 = _nd_h4.crossing_spec
                _wm_h4 = _resolve_effective_wire_mode(
                    int(_raw_wm_h4),
                    int(_nel_h4),
                    int(_esz_h4),
                    int(_arg_h4),
                    default_wm_str=wm_str,
                    page_bytes=_eff_page_bytes,
                )
                _wr_h4, _is_pk_h4 = _wire_mode_ratio_and_packed(_wm_h4)
                _use_h4, _ch_h4, _ori_h4 = _solve_tp4_hier(
                    int(_nd_h4.u[1]), int(_nd_h4.u[2]),
                    wire_ratio=_wr_h4, is_packed_wire=_is_pk_h4,
                    fabric=_tp4_fab, participants=_tp4_parts, rank_perm=_rp_h4,
                    node=M5_ULTRA_NODE, dma_caps=_eff_dma_caps.consensus_caps(),
                )
                _tp4_hier_oriented = _ori_h4
                if _use_h4 and _ch_h4 >= 2:
                    _nd_h4.attrs["tp4_hier_pipe_chunks"] = int(_ch_h4)
                    _tp4_hier_op_chunks[_oi_h4] = int(_ch_h4)
                elif _tp4_hier_env == "1" and int(_nd_h4.u[1]) >= 256 and (int(_nd_h4.u[1]) % 4) == 0:
                    _ch_f = 4 if int(_nd_h4.u[1]) >= 1024 else 2
                    _nd_h4.attrs["tp4_hier_pipe_chunks"] = _ch_f
                    _tp4_hier_op_chunks[_oi_h4] = _ch_f

    if (
        world_size == 4
        and _tp4_hier_env == "1"
        and _tp4_fab is not None
        and len(ir_graph.metadata.get("fabric_participants", ())) == 4
    ):
        _p_nodes = [int(p.node_id) for p in ir_graph.metadata["fabric_participants"]]
        _direct_bw: dict[tuple[int, int], float] = {}
        for _lk in _tp4_fab.links:
            _k2 = (int(_lk.src_node), int(_lk.dst_node))
            _direct_bw[_k2] = _direct_bw.get(_k2, 0.0) + float(_lk.bandwidth_gbs)
        _pair_w = [
            [_direct_bw.get((_p_nodes[i], _p_nodes[j]), 0.0) for j in range(4)]
            for i in range(4)
        ]
        _matchings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
        _cf_plan_h4 = ir_graph.metadata.get("coflow_schedule_plan")
        _rp_h4 = getattr(_cf_plan_h4, "rank_permutation", ()) if _cf_plan_h4 is not None else ()
        if len(_rp_h4) == 4 and len(set(_rp_h4)) == 4:
            _best_m = ((int(_rp_h4[0]), int(_rp_h4[1])), (int(_rp_h4[2]), int(_rp_h4[3])))
        else:
            _best_m = max(
                _matchings,
                key=lambda m: (_pair_w[m[0][0]][m[0][1]] + _pair_w[m[1][0]][m[1][1]], min(_pair_w[m[0][0]][m[0][1]], _pair_w[m[1][0]][m[1][1]])),
            )
        _worst_m = min(
            _matchings,
            key=lambda m: (_pair_w[m[0][0]][m[0][1]] + _pair_w[m[1][0]][m[1][1]]),
        )
        _heavy_sum = _pair_w[_best_m[0][0]][_best_m[0][1]] + _pair_w[_best_m[1][0]][_best_m[1][1]]
        _worst_sum = _pair_w[_worst_m[0][0]][_worst_m[0][1]] + _pair_w[_worst_m[1][0]][_worst_m[1][1]]
        if _heavy_sum > _worst_sum:
            (p0a, p0b), (p1a, p1b) = _best_m
            # Pick cut partner orientation maximizing direct + 2-hop relay bandwidth across the cut
            _relays = [
                int(nd_id)
                for nd_id in sorted({int(lk.src_node) for lk in _tp4_fab.links})
                if int(nd_id) not in _p_nodes
            ]
            def _cut_cap(u_r: int, v_r: int) -> float:
                nu, nv = _p_nodes[u_r], _p_nodes[v_r]
                cap_c = _direct_bw.get((nu, nv), 0.0)
                for rn in _relays:
                    cap_c += min(_direct_bw.get((nu, rn), 0.0), _direct_bw.get((rn, nv), 0.0))
                return cap_c
            _ori_a = min(_cut_cap(p0a, p1a), _cut_cap(p0b, p1b)) * 1000.0 + (_cut_cap(p0a, p1a) + _cut_cap(p0b, p1b))
            _ori_b = min(_cut_cap(p0a, p1b), _cut_cap(p0b, p1a)) * 1000.0 + (_cut_cap(p0a, p1b) + _cut_cap(p0b, p1a))
            if _ori_b > _ori_a:
                p1a, p1b = p1b, p1a
            # Top-half owners: p0a <-> p1a ; Bot-half owners: p0b <-> p1b
            _intra_peer = {p0a: p0b, p0b: p0a, p1a: p1b, p1b: p1a}
            _cut_peer = {p0a: p1a, p1a: p0a, p0b: p1b, p1b: p0b}
            _owns_top = rank in (p0a, p1a)
            _my_intra = _intra_peer[rank]
            _my_cut = _cut_peer[rank]
            _intra_mask = (1 << rank) | (1 << _my_intra)
            _cut_mask = (1 << rank) | (1 << _my_cut)

            h4_nodes: list[IRNode] = []
            h4_seq = 0
            h4_rewrites = 0
            for _nd in ops:
                if (
                    _nd.kind == MG_OP_ALLREDUCE
                    and int(_nd.u[3]) == 0
                    and int(_nd.u[4]) == 0
                    and "tp4_hier_pipe_chunks" not in _nd.attrs
                    and _nd.crossing_spec is not None
                    and len(_nd.inputs) >= 1 and _nd.inputs[0] is not None
                    and len(_nd.outputs) >= 1 and _nd.outputs[0] is not None
                ):
                    rows_4, dim_4 = int(_nd.u[1]), int(_nd.u[2])
                    _, esz_4, wm_4, is_arg_4 = _nd.crossing_spec
                    mh = rows_4 // 2
                    if (
                        rows_4 >= 2
                        and (rows_4 % 2) == 0
                        and ((mh * dim_4 * esz_4) % _eff_page_bytes) == 0
                        and ((mh * dim_4) % _eff_fwht_q) == 0
                    ):
                        h4_seq += 1
                        x_nm = _nd.inputs[0]
                        y_nm = _nd.outputs[0]
                        xv = vals[x_nm]
                        yv = vals[y_nm]
                        half_bytes = mh * dim_4 * esz_4
                        xt_nm = f"{x_nm}__h4_{h4_seq}_top"
                        xb_nm = f"{x_nm}__h4_{h4_seq}_bot"
                        yt_nm = f"{y_nm}__h4_{h4_seq}_top"
                        yb_nm = f"{y_nm}__h4_{h4_seq}_bot"
                        tmp_nm = f"{y_nm}__h4_{h4_seq}_tmp"
                        vals[xt_nm] = IRValue(xt_nm, (mh, dim_4), xv.mg_dtype, half_bytes, buf_kind=MG_BUF_VIEW, alias_of=x_nm, alias_byte_off=0)
                        vals[xb_nm] = IRValue(xb_nm, (mh, dim_4), xv.mg_dtype, half_bytes, buf_kind=MG_BUF_VIEW, alias_of=x_nm, alias_byte_off=half_bytes)
                        vals[yt_nm] = IRValue(yt_nm, (mh, dim_4), yv.mg_dtype, half_bytes, buf_kind=MG_BUF_VIEW, alias_of=y_nm, alias_byte_off=0)
                        vals[yb_nm] = IRValue(yb_nm, (mh, dim_4), yv.mg_dtype, half_bytes, buf_kind=MG_BUF_VIEW, alias_of=y_nm, alias_byte_off=half_bytes)
                        vals[tmp_nm] = IRValue(tmp_nm, (mh, dim_4), yv.mg_dtype, half_bytes, buf_kind=MG_BUF_TRANSIENT)
                        my_x, oth_x = (xt_nm, xb_nm) if _owns_top else (xb_nm, xt_nm)
                        my_y, oth_y = (yt_nm, yb_nm) if _owns_top else (yb_nm, yt_nm)
                        cs_half = (mh * dim_4, int(esz_4), int(wm_4), int(is_arg_4))
                        # Phase 1: Reduce-Scatter over heavy intra-pair (tx=other_half, own=my_half -> tmp)
                        h4_nodes.append(IRNode(
                            MG_OP_ALLREDUCE, _nd.mg_dtype,
                            inputs=[oth_x, my_x], outputs=[tmp_nm],
                            u=[0, mh, dim_4, 0, 0, 0, 0, 0], f=list(_nd.f),
                            crossing_spec=cs_half,
                            attrs={"crossing_peer_mask": _intra_mask},
                        ))
                        # Phase 2: Disjoint Cut Exchange over 2-cable A<->C || 2-path D<->(direct+Mini)<->B
                        h4_nodes.append(IRNode(
                            MG_OP_ALLREDUCE, _nd.mg_dtype,
                            inputs=[tmp_nm], outputs=[my_y],
                            u=[0, mh, dim_4, 0, 0, 0, 0, 0], f=list(_nd.f),
                            crossing_spec=cs_half,
                            attrs={"crossing_peer_mask": _cut_mask},
                        ))
                        # Phase 3: AllGather Swap over heavy intra-pair (tx=my_y, skip_own=2 -> oth_y)
                        h4_nodes.append(IRNode(
                            MG_OP_ALLREDUCE, _nd.mg_dtype,
                            inputs=[my_y], outputs=[oth_y],
                            u=[0, mh, dim_4, 2, 0, 0, 0, 0], f=list(_nd.f),
                            crossing_spec=cs_half,
                            attrs={"crossing_peer_mask": _intra_mask},
                        ))
                        h4_rewrites += 1
                        continue
                h4_nodes.append(_nd)
            if h4_rewrites:
                ir_graph.nodes = h4_nodes
                ops = ir_graph.nodes
                ir_graph.metadata["tp4_hier_rewrites"] = h4_rewrites

    # 3b3. Fuse MG_OP_ALLREDUCE / MG_OP_CROSSING_SUM_NORM -> quant_row_i8 directly into crossing epilogue:
    #      Eliminates interior BF16 DRAM writes/reads, all interior quant_row_i8 dispatches & wave
    #      barriers, and collapses the systolic streaming loop from 4 waves/layer -> 3 waves/layer!
    if world_size > 1 and os.environ.get("MESH_FUSE_AR_QI8", "1") != "0":
        from .numerics_ir import MG_OP_AIR_KERNEL as _MG_AIR_FQ

        _out_set_fq = {resolve_name(on) for on, _, _ in output_specs}
        _cc_fq: dict[str, int] = {}
        _qi8_by_in: dict[str, int] = {}
        for _oi_fq, _n in enumerate(ops):
            for _inp in _n.inputs:
                if _inp is not None:
                    _cc_fq[_inp] = _cc_fq.get(_inp, 0) + 1
            if (
                _n.kind == _MG_AIR_FQ
                and "pack_domain" in _n.attrs
                and _n.attrs["pack_domain"].get("kind") == "quant_row_i8"
                and not _n.attrs["pack_domain"].get("perm_buf")
                and len(_n.inputs) >= 1 and _n.inputs[0] is not None
                and len(_n.outputs) >= 2 and _n.outputs[0] is not None and _n.outputs[1] is not None
            ):
                _qi8_by_in[_n.inputs[0]] = _oi_fq
        _skip_fq: set[int] = set()
        _fq_fused = 0
        for _fi, _a0 in enumerate(ops):
            if _fi in _skip_fq:
                continue
            _is_ar_fq = (_a0.kind == MG_OP_ALLREDUCE)
            _is_csn_fq = (_a0.kind == MG_OP_CROSSING_SUM_NORM)
            if not (_is_ar_fq or _is_csn_fq):
                continue
            if (
                _a0.mg_dtype != MG_DTYPE_BF16
                or int(_a0.u[4]) != 0
                or (_is_ar_fq and (int(_a0.u[3]) & 2) != 0)
                or "tp4_hier_pipe_chunks" in _a0.attrs
                or int(_a0.u[2]) > 8192 or (int(_a0.u[2]) % 64) != 0
            ):
                continue
            _tgt_out = (_a0.outputs[0] if len(_a0.outputs) >= 1 else None) if _is_ar_fq else (
                _a0.outputs[1] if len(_a0.outputs) >= 2 else None
            )
            if (
                _tgt_out is None
                or _tgt_out in _out_set_fq
                or _cc_fq.get(_tgt_out, 0) != 1
                or _tgt_out not in _qi8_by_in
            ):
                continue
            _pj = _qi8_by_in[_tgt_out]
            if _pj <= _fi or _pj in _skip_fq:
                continue
            _p1 = ops[_pj]
            if (
                int(_p1.attrs["pack_domain"].get("rows", 0)) != int(_a0.u[1])
                or int(_p1.attrs["pack_domain"].get("K", 0)) != int(_a0.u[2])
            ):
                continue
            if _a0.crossing_spec is not None:
                _nel_fq, _esz_fq, _raw_wm_fq, _arg_fq = _a0.crossing_spec
            else:
                _nel_fq = int(_a0.u[1]) * int(_a0.u[2])
                _esz_fq = _dtype_itemsize(_a0.mg_dtype)
                _raw_wm_fq = int(_a0.attrs.get("wire_mode", -1))
                _arg_fq = 0
            _eff_wm_fq = _resolve_effective_wire_mode(
                int(_raw_wm_fq),
                int(_nel_fq),
                int(_esz_fq),
                int(_arg_fq),
                default_wm_str=wm_str,
                page_bytes=_eff_page_bytes,
            )
            if _eff_wm_fq not in (MG_WIRE_BF16, MG_WIRE_GATHER, MG_WIRE_HAD6_PK, MG_WIRE_NVFP4_PK):
                continue
            if _is_ar_fq:
                _a0.outputs = [None, _p1.outputs[0], _p1.outputs[1]]
            else:
                _a0.outputs = [_a0.outputs[0], _p1.outputs[0], _p1.outputs[1]]
            _skip_fq.add(_pj)
            _fq_fused += 1
        if _fq_fused:
            ir_graph.nodes = [_n for _oi_fq, _n in enumerate(ops) if _oi_fq not in _skip_fq]
            ops = ir_graph.nodes
            ir_graph.metadata["fused_allreduce_qi8"] = _fq_fused

    # 3c. Row-Tile Streaming Overlap Pass (world_size > 1):
    #     Decomposes large row-parallel [pack ->] AIR GEMM -> AllReduce chains into C=4 staggered
    #     zero-copy row chunks with split PUBLISH_ONLY / AWAIT_REDUCE_ONLY ops so chunk c's TB5 RDMA
    #     overlaps directly with chunk c+1's AIR NAX GEMM and next-layer chunk c-1's quant/GEMM!
    if world_size > 1 and os.environ.get("MESH_STREAM_ALLREDUCE", "1") != "0":
        from dataclasses import replace as _dc_replace
        from .numerics_ir import MG_OP_AIR_KERNEL as _MG_AIR_ST

        consumer_counts: dict[str, int] = {}
        for _n in ops:
            for _inp in _n.inputs:
                if _inp is not None:
                    consumer_counts[_inp] = consumer_counts.get(_inp, 0) + 1

        st_nodes: list[IRNode] = []
        st_seq = 0
        st_rewrites = 0
        pending_tail_wait: tuple[int, int, str, IRNode] | None = None
        idx_i = 0
        n_ops = len(ops)
        while idx_i < n_ops:
            matched = False
            # Pattern A: pack_domain(quant_row_i8) -> contract(GEMM) -> MG_OP_ALLREDUCE
            # Pattern B: contract(GEMM) -> MG_OP_ALLREDUCE
            nd_pack: IRNode | None = None
            nd_mm: IRNode | None = None
            nd_ar: IRNode | None = None
            advance = 1
            def _is_streamable_crossing(nd_c: IRNode) -> bool:
                if nd_c.kind == MG_OP_ALLREDUCE:
                    return int(nd_c.u[3]) == 0 and int(nd_c.u[4]) == 0
                if nd_c.kind == MG_OP_CROSSING_SUM_NORM:
                    return (int(nd_c.u[3]) & 4) != 0 and (int(nd_c.u[3]) & 1) == 0 and int(nd_c.u[4]) == 0
                return False

            if idx_i + 2 < n_ops:
                p0, p1, p2 = ops[idx_i], ops[idx_i + 1], ops[idx_i + 2]
                if (
                    p0.kind == _MG_AIR_ST
                    and "pack_domain" in p0.attrs
                    and p0.attrs["pack_domain"].get("kind") == "quant_row_i8"
                    and not p0.attrs["pack_domain"].get("perm_buf")
                    and len(p0.inputs) >= 1 and p0.inputs[0] is not None
                    and len(p0.outputs) >= 2 and p0.outputs[0] is not None and p0.outputs[1] is not None
                    and p1.kind == _MG_AIR_ST
                    and "contract" in p1.attrs
                    and len(p1.inputs) >= 4
                    and p1.inputs[0] == p0.outputs[0]
                    and p1.inputs[2] == p0.outputs[1]
                    and consumer_counts.get(p0.outputs[0], 0) == 1
                    and consumer_counts.get(p0.outputs[1], 0) == 1
                    and _is_streamable_crossing(p2)
                    and p2.inputs and p2.inputs[0] == p1.outputs[0]
                    and consumer_counts.get(p1.outputs[0], 0) == 1
                ):
                    nd_pack, nd_mm, nd_ar, advance = p0, p1, p2, 3
            if nd_mm is None and idx_i + 1 < n_ops:
                p1, p2 = ops[idx_i], ops[idx_i + 1]
                if (
                    p1.kind == _MG_AIR_ST
                    and "contract" in p1.attrs
                    and len(p1.inputs) >= 2 and p1.inputs[0] is not None
                    and _is_streamable_crossing(p2)
                    and p2.inputs and p2.inputs[0] == p1.outputs[0]
                    and consumer_counts.get(p1.outputs[0], 0) == 1
                ):
                    nd_mm, nd_ar, advance = p1, p2, 2

            if nd_mm is not None and nd_ar is not None:
                c_mm = nd_mm.attrs["contract"]
                M_tot = int(c_mm.M)
                N_tot = int(c_mm.N)
                K_tot = int(c_mm.K)
                _env_c = os.environ.get("MESH_STREAM_CHUNKS", "").strip()
                if nd_ar.crossing_spec is not None:
                    _nel_st, _esz_st, _raw_wm_st, _arg_st = nd_ar.crossing_spec
                else:
                    _nel_st = M_tot * N_tot
                    _esz_st = _dtype_itemsize(nd_ar.mg_dtype)
                    _raw_wm_st = int(nd_ar.attrs.get("wire_mode", -1))
                    _arg_st = 0
                _esz_st_i = max(1, int(_esz_st))
                _eff_wm_st = _resolve_effective_wire_mode(
                    int(_raw_wm_st),
                    int(_nel_st),
                    _esz_st_i,
                    int(_arg_st),
                    default_wm_str=wm_str,
                    page_bytes=_eff_page_bytes,
                )
                _wratio, _is_packed_wm = _wire_mode_ratio_and_packed(_eff_wm_st)
                _max_c_caps = max(1, min(int(_eff_dma_caps.gen_slots), int(_eff_dma_caps.max_row_strips)))
                if _env_c.isdigit() and int(_env_c) in (2, 4):
                    _req_c = min(int(_env_c), _max_c_caps)
                    C_chunks = _req_c if (M_tot >= _req_c * _eff_fwht_q and (M_tot % _req_c) == 0) else 1
                elif (
                    lowering_backend == "air"
                    and _eff_wm_st == MG_WIRE_GATHER
                    and not _is_packed_wm
                    and int(_eff_dma_caps.max_row_strips) >= 2
                ):
                    # Fused GENERIC_AIR_PUB (abi=23) pipelines row strips directly onto DIRECT_RING
                    # inside a single crossing (100% rank-invariant topology + zero separate pub kernel).
                    C_chunks = 1
                else:
                    # Query the joint compute+comm dependent-flow chunk solver (TileMonoidIR) using
                    # rank-invariant consensus_caps() so all ranks emit identical crossing topologies!
                    from .tile_monoid_ir import solve_dependent_flow_chunks as _solve_df_chunks

                    _cf_plan = ir_graph.metadata.get("coflow_schedule_plan")
                    _cut_bw = float(getattr(_cf_plan, "effective_cut_bw_gbs", 20.0)) if _cf_plan is not None else 20.0
                    _cut_eff = float(getattr(_cf_plan, "cut_efficiency", 0.88)) if _cf_plan is not None else 0.88
                    C_chunks = _solve_df_chunks(
                        M_tot,
                        N_tot,
                        world_size=int(world_size),
                        wire_ratio=_wratio,
                        is_packed_wire=_is_packed_wm,
                        cut_bw_gbs=_cut_bw,
                        cut_efficiency=_cut_eff,
                        node=M5_ULTRA_NODE,
                        dma_caps=_eff_dma_caps.consensus_caps(),
                    )
                C_chunks = max(1, min(C_chunks, _max_c_caps))
                Mc = M_tot // C_chunks
                _tp_st = solve_tile_plan(M5_ULTRA_NODE, max(1, Mc), N_tot, K_tot)
                _min_mc_tile = max(1, int(_tp_st.tile_m))
                _min_mc_page = max(1, (_eff_page_bytes + max(1, N_tot * _esz_st_i) - 1) // max(1, N_tot * _esz_st_i))
                _min_mc_floor = max(_min_mc_tile, _min_mc_page)
                _hier_pipe_c = int(nd_ar.attrs.get("tp4_hier_pipe_chunks", 0)) if (
                    world_size == 4 and nd_ar.kind == MG_OP_ALLREDUCE and _tp4_hier_oriented is not None
                ) else 0
                if _hier_pipe_c >= 2 and (M_tot % (_hier_pipe_c * 2)) == 0:
                    C_chunks = min(_hier_pipe_c, _max_c_caps)
                    Mc = M_tot // C_chunks
                    _tp_st = solve_tile_plan(M5_ULTRA_NODE, max(1, Mc), N_tot, K_tot)
                    _min_mc_tile = max(1, int(_tp_st.tile_m))
                    _min_mc_floor = max(_min_mc_tile, _min_mc_page)
                _is_csn_st = (nd_ar.kind == MG_OP_CROSSING_SUM_NORM)
                _ar_is_qi8 = (
                    len(nd_ar.outputs) >= 3
                    and nd_ar.outputs[1] is not None
                    and nd_ar.outputs[2] is not None
                )
                _ar_has_bf16 = len(nd_ar.outputs) >= 1 and nd_ar.outputs[0] is not None
                if (
                    _hier_pipe_c >= 2
                    and not _ar_is_qi8
                    and _ar_has_bf16
                    and int(c_mm.total_batch) == 1
                    and bool(c_mm.trans_b)
                    and not bool(c_mm.trans_a)
                    and ((Mc // 2) >= _min_mc_floor)
                    and (((Mc // 2) * N_tot * _esz_st_i) % _eff_page_bytes) == 0
                    and (((Mc // 2) * N_tot) % _eff_fwht_q) == 0
                    and ((Mc * K_tot) % _eff_fwht_q) == 0
                    and nd_ar.crossing_spec is not None
                ):
                    # 4-Stage Diagonal Pipelined Disjoint-Cable Hierarchical TP4:
                    #   GEMM(c) -> P1(intra 4x/3x) -> P2(cut 2x || 1x+Mini) -> P3(intra 4x/3x)
                    #   Intra cables and cut cables are 100% physically disjoint!
                    st_seq += 1
                    p0a, p0b, p1a, p1b = _tp4_hier_oriented
                    _intra_peer_s = {p0a: p0b, p0b: p0a, p1a: p1b, p1b: p1a}
                    _cut_peer_s = {p0a: p1a, p1a: p0a, p0b: p1b, p1b: p0b}
                    _owns_top_s = rank in (p0a, p1a)
                    _intra_mask_s = (1 << rank) | (1 << _intra_peer_s[rank])
                    _cut_mask_s = (1 << rank) | (1 << _cut_peer_s[rank])
                    _, esz_ar, wm_ar, is_arg_ar = nd_ar.crossing_spec
                    x_src_nm = nd_pack.inputs[0] if nd_pack is not None else nd_mm.inputs[0]
                    x_src_v = vals[x_src_nm]
                    x_esize = max(1, int(x_src_v.nbytes) // max(1, math.prod(x_src_v.shape)))
                    y_loc_v = vals[nd_mm.outputs[0]]
                    y_loc_esize = _dtype_itemsize(y_loc_v.mg_dtype)
                    y_out_nm = nd_ar.outputs[0]
                    y_out_v = vals[y_out_nm]
                    y_esize = _dtype_itemsize(y_out_v.mg_dtype)
                    mh = Mc // 2
                    half_bytes = mh * N_tot * int(esz_ar)
                    cs_half = (mh * N_tot, int(esz_ar), int(wm_ar), int(is_arg_ar))

                    pack_chunk_ops = []
                    mm_chunk_ops = []
                    p1_pub_ops: list[IRNode] = []
                    p1_wait_ops: list[IRNode] = []
                    p2_pub_ops: list[IRNode] = []
                    p2_wait_ops: list[IRNode] = []
                    p3_pub_ops: list[IRNode] = []
                    p3_wait_ops: list[IRNode] = []
                    _base_cf_attrs = {
                        _ak: nd_ar.attrs[_ak]
                        for _ak in ("coflow_id", "coflow_priority", "coflow_pacing_bulk8")
                        if _ak in nd_ar.attrs
                    }
                    for ci in range(C_chunks):
                        tag = f"__h4st{st_seq}_c{ci}"
                        x_c_nm = f"{x_src_nm}{tag}_x"
                        vals[x_c_nm] = IRValue(
                            name=x_c_nm, shape=(Mc, K_tot), mg_dtype=x_src_v.mg_dtype,
                            nbytes=Mc * K_tot * x_esize, buf_kind=MG_BUF_VIEW,
                            alias_of=x_src_nm, alias_byte_off=ci * Mc * K_tot * x_esize,
                        )
                        y_loc_nm = f"{nd_mm.outputs[0]}{tag}_yl"
                        vals[y_loc_nm] = IRValue(
                            name=y_loc_nm, shape=(Mc, N_tot), mg_dtype=y_loc_v.mg_dtype,
                            nbytes=Mc * N_tot * y_loc_esize, buf_kind=MG_BUF_TRANSIENT,
                        )
                        xt_nm = f"{y_loc_nm}_top"
                        xb_nm = f"{y_loc_nm}_bot"
                        vals[xt_nm] = IRValue(xt_nm, (mh, N_tot), y_loc_v.mg_dtype, half_bytes, buf_kind=MG_BUF_VIEW, alias_of=y_loc_nm, alias_byte_off=0)
                        vals[xb_nm] = IRValue(xb_nm, (mh, N_tot), y_loc_v.mg_dtype, half_bytes, buf_kind=MG_BUF_VIEW, alias_of=y_loc_nm, alias_byte_off=half_bytes)
                        yo_base = ci * Mc * N_tot * y_esize
                        yt_nm = f"{y_out_nm}{tag}_top"
                        yb_nm = f"{y_out_nm}{tag}_bot"
                        vals[yt_nm] = IRValue(yt_nm, (mh, N_tot), y_out_v.mg_dtype, half_bytes, buf_kind=MG_BUF_VIEW, alias_of=y_out_nm, alias_byte_off=yo_base)
                        vals[yb_nm] = IRValue(yb_nm, (mh, N_tot), y_out_v.mg_dtype, half_bytes, buf_kind=MG_BUF_VIEW, alias_of=y_out_nm, alias_byte_off=yo_base + half_bytes)
                        tmp_nm = f"{y_out_nm}{tag}_tmp"
                        vals[tmp_nm] = IRValue(tmp_nm, (mh, N_tot), y_out_v.mg_dtype, half_bytes, buf_kind=MG_BUF_TRANSIENT)
                        my_x, oth_x = (xt_nm, xb_nm) if _owns_top_s else (xb_nm, xt_nm)
                        my_y, oth_y = (yt_nm, yb_nm) if _owns_top_s else (yb_nm, yt_nm)

                        mm_inputs = list(nd_mm.inputs)
                        if nd_pack is not None:
                            xi8_c_nm = f"{nd_pack.outputs[0]}{tag}_xi8"
                            sx_c_nm = f"{nd_pack.outputs[1]}{tag}_sx"
                            vals[xi8_c_nm] = IRValue(xi8_c_nm, (Mc, K_tot), vals[nd_pack.outputs[0]].mg_dtype, Mc * K_tot, buf_kind=MG_BUF_TRANSIENT)
                            vals[sx_c_nm] = IRValue(sx_c_nm, (Mc,), MG_DTYPE_F32, Mc * 4, buf_kind=MG_BUF_TRANSIENT)
                            pk_spec = dict(nd_pack.attrs["pack_domain"])
                            pk_spec["rows"] = Mc
                            pack_chunk_ops.append(IRNode(
                                _MG_AIR_ST, nd_pack.mg_dtype,
                                inputs=[x_c_nm] + list(nd_pack.inputs[1:]), outputs=[xi8_c_nm, sx_c_nm],
                                u=list(nd_pack.u), f=list(nd_pack.f), attrs={"pack_domain": pk_spec},
                            ))
                            mm_inputs[0] = xi8_c_nm
                            mm_inputs[2] = sx_c_nm
                        else:
                            mm_inputs[0] = x_c_nm
                            if len(mm_inputs) >= 4 and mm_inputs[2] is not None:
                                sx_in_nm = mm_inputs[2]
                                sx_in_v = vals.get(sx_in_nm)
                                if sx_in_v is not None and math.prod(sx_in_v.shape) == M_tot:
                                    sx_in_c_nm = f"{sx_in_nm}{tag}_sxi"
                                    vals[sx_in_c_nm] = IRValue(sx_in_c_nm, (Mc,), MG_DTYPE_F32, Mc * 4, buf_kind=MG_BUF_VIEW, alias_of=sx_in_nm, alias_byte_off=ci * Mc * 4)
                                    mm_inputs[2] = sx_in_c_nm

                        c_sub = _dc_replace(c_mm, M=Mc)
                        mm_u = list(nd_mm.u)
                        mm_u[5] = ((st_seq & 0xFFFF) << 8) | ci
                        mm_chunk_ops.append(IRNode(
                            _MG_AIR_ST, nd_mm.mg_dtype, inputs=mm_inputs, outputs=[y_loc_nm],
                            u=mm_u, f=list(nd_mm.f), attrs={"contract": c_sub},
                        ))
                        # Phase 1: Reduce-Scatter over heavy intra-pair cables
                        p1_p = IRNode(MG_OP_ALLREDUCE, nd_ar.mg_dtype, inputs=[oth_x], outputs=[], u=[0, mh, N_tot, 0, 1, 0, 0, 0], f=list(nd_ar.f), crossing_spec=cs_half, attrs={**_base_cf_attrs, "crossing_peer_mask": _intra_mask_s})
                        p1_w = IRNode(MG_OP_ALLREDUCE, nd_ar.mg_dtype, inputs=[oth_x, my_x], outputs=[tmp_nm], u=[0, mh, N_tot, 1, 2, 0, 0, 0], f=list(nd_ar.f), crossing_spec=None, attrs={"shared_crossing_node": p1_p, "crossing_peer_mask": _intra_mask_s})
                        # Phase 2: Disjoint Cut Exchange over A<->C || D<->(1+Mini)<->B
                        p2_p = IRNode(MG_OP_ALLREDUCE, nd_ar.mg_dtype, inputs=[tmp_nm], outputs=[], u=[0, mh, N_tot, 0, 1, 0, 0, 0], f=list(nd_ar.f), crossing_spec=cs_half, attrs={**_base_cf_attrs, "crossing_peer_mask": _cut_mask_s})
                        p2_w = IRNode(MG_OP_ALLREDUCE, nd_ar.mg_dtype, inputs=[tmp_nm], outputs=[my_y], u=[0, mh, N_tot, 1, 2, 0, 0, 0], f=list(nd_ar.f), crossing_spec=None, attrs={"shared_crossing_node": p2_p, "crossing_peer_mask": _cut_mask_s})
                        # Phase 3: AllGather Swap over heavy intra-pair cables (skip_own=2)
                        p3_p = IRNode(MG_OP_ALLREDUCE, nd_ar.mg_dtype, inputs=[my_y], outputs=[], u=[0, mh, N_tot, 0, 1, 0, 0, 0], f=list(nd_ar.f), crossing_spec=cs_half, attrs={**_base_cf_attrs, "crossing_peer_mask": _intra_mask_s})
                        p3_w = IRNode(MG_OP_ALLREDUCE, nd_ar.mg_dtype, inputs=[my_y], outputs=[oth_y], u=[0, mh, N_tot, 3, 2, 0, 0, 0], f=list(nd_ar.f), crossing_spec=None, attrs={"shared_crossing_node": p3_p, "crossing_peer_mask": _intra_mask_s})
                        p1_pub_ops.append(p1_p); p1_wait_ops.append(p1_w)
                        p2_pub_ops.append(p2_p); p2_wait_ops.append(p2_w)
                        p3_pub_ops.append(p3_p); p3_wait_ops.append(p3_w)

                    if pending_tail_wait is not None:
                        st_nodes.append(pending_tail_wait[3])
                        pending_tail_wait = None
                    st_nodes.extend(pack_chunk_ops)
                    # 4-stage diagonal wavefront: at step t, GEMM[t]+P1[t] (intra), P2[t-1] (cut), P3[t-2] (intra) overlap!
                    for _t in range(C_chunks + 3):
                        if _t < C_chunks:
                            st_nodes.append(mm_chunk_ops[_t])
                            st_nodes.append(p1_pub_ops[_t])
                        if 0 <= _t - 1 < C_chunks:
                            st_nodes.append(p1_wait_ops[_t - 1])
                            st_nodes.append(p2_pub_ops[_t - 1])
                        if 0 <= _t - 2 < C_chunks:
                            st_nodes.append(p2_wait_ops[_t - 2])
                            st_nodes.append(p3_pub_ops[_t - 2])
                        if 0 <= _t - 3 < C_chunks:
                            st_nodes.append(p3_wait_ops[_t - 3])
                    st_rewrites += 1
                    ir_graph.metadata["tp4_hier_pipelined_rewrites"] = ir_graph.metadata.get("tp4_hier_pipelined_rewrites", 0) + 1
                    matched = True
                elif (
                    C_chunks > 1
                    and int(c_mm.total_batch) == 1
                    and bool(c_mm.trans_b)
                    and not bool(c_mm.trans_a)
                    and (Mc >= _min_mc_floor)
                    and ((Mc * N_tot * _esz_st_i) % _eff_page_bytes) == 0
                    and ((Mc * K_tot) % _eff_fwht_q) == 0
                    and nd_ar.crossing_spec is not None
                    and (_ar_has_bf16 or _ar_is_qi8)
                ):
                    st_seq += 1
                    _, esz_ar, wm_ar, is_arg_ar = nd_ar.crossing_spec
                    x_src_nm = nd_pack.inputs[0] if nd_pack is not None else nd_mm.inputs[0]
                    x_src_v = vals[x_src_nm]
                    x_esize = max(1, int(x_src_v.nbytes) // max(1, math.prod(x_src_v.shape)))
                    y_loc_v = vals[nd_mm.outputs[0]]
                    y_loc_esize = _dtype_itemsize(y_loc_v.mg_dtype)
                    y_out_nm = nd_ar.outputs[1] if (_is_csn_st and len(nd_ar.outputs) >= 2 and nd_ar.outputs[1] is not None) else (
                        nd_ar.outputs[0] if _ar_has_bf16 else nd_ar.outputs[1]
                    )

                    pack_chunk_ops: list[IRNode] = []
                    mm_chunk_ops: list[IRNode] = []
                    pub_chunk_ops: list[IRNode] = []
                    wait_chunk_ops: list[IRNode] = []
                    for ci in range(C_chunks):
                        tag = f"__st{st_seq}_c{ci}"
                        x_c_nm = f"{x_src_nm}{tag}_x"
                        vals[x_c_nm] = IRValue(
                            name=x_c_nm,
                            shape=(Mc, K_tot),
                            mg_dtype=x_src_v.mg_dtype,
                            nbytes=Mc * K_tot * x_esize,
                            buf_kind=MG_BUF_VIEW,
                            alias_of=x_src_nm,
                            alias_byte_off=ci * Mc * K_tot * x_esize,
                        )
                        y_loc_nm = f"{nd_mm.outputs[0]}{tag}_yl"
                        vals[y_loc_nm] = IRValue(
                            name=y_loc_nm,
                            shape=(Mc, N_tot),
                            mg_dtype=y_loc_v.mg_dtype,
                            nbytes=Mc * N_tot * y_loc_esize,
                            buf_kind=MG_BUF_TRANSIENT,
                        )
                        if _is_csn_st:
                            res_in_nm = nd_ar.inputs[1] if len(nd_ar.inputs) >= 2 else None
                            res_c_nm: str | None = None
                            if res_in_nm is not None:
                                res_v = vals[res_in_nm]
                                res_es = _dtype_itemsize(res_v.mg_dtype)
                                res_c_nm = f"{res_in_nm}{tag}_res"
                                vals[res_c_nm] = IRValue(
                                    name=res_c_nm,
                                    shape=(Mc, N_tot),
                                    mg_dtype=res_v.mg_dtype,
                                    nbytes=Mc * N_tot * res_es,
                                    buf_kind=MG_BUF_VIEW,
                                    alias_of=res_in_nm,
                                    alias_byte_off=ci * Mc * N_tot * res_es,
                                )
                            h_out_nm = nd_ar.outputs[0]
                            h_v = vals[h_out_nm]
                            h_es = _dtype_itemsize(h_v.mg_dtype)
                            h_c_nm = f"{h_out_nm}{tag}_ho"
                            vals[h_c_nm] = IRValue(
                                name=h_c_nm,
                                shape=(Mc, N_tot),
                                mg_dtype=h_v.mg_dtype,
                                nbytes=Mc * N_tot * h_es,
                                buf_kind=MG_BUF_VIEW,
                                alias_of=h_out_nm,
                                alias_byte_off=ci * Mc * N_tot * h_es,
                            )
                            if _ar_is_qi8:
                                xo_i8_nm = nd_ar.outputs[1]
                                xo_sx_nm = nd_ar.outputs[2]
                                yi8_c_nm = f"{xo_i8_nm}{tag}_yi8"
                                ysx_c_nm = f"{xo_sx_nm}{tag}_ysx"
                                vals[yi8_c_nm] = IRValue(
                                    name=yi8_c_nm,
                                    shape=(Mc, N_tot),
                                    mg_dtype=vals[xo_i8_nm].mg_dtype,
                                    nbytes=Mc * N_tot,
                                    buf_kind=MG_BUF_VIEW,
                                    alias_of=xo_i8_nm,
                                    alias_byte_off=ci * Mc * N_tot,
                                )
                                vals[ysx_c_nm] = IRValue(
                                    name=ysx_c_nm,
                                    shape=(Mc,),
                                    mg_dtype=MG_DTYPE_F32,
                                    nbytes=Mc * 4,
                                    buf_kind=MG_BUF_VIEW,
                                    alias_of=xo_sx_nm,
                                    alias_byte_off=ci * Mc * 4,
                                )
                                wait_outputs: list[str | None] = [h_c_nm, yi8_c_nm, ysx_c_nm]
                            elif len(nd_ar.outputs) >= 2 and nd_ar.outputs[1] is not None:
                                nrm_out_nm = nd_ar.outputs[1]
                                nrm_v = vals[nrm_out_nm]
                                nrm_es = _dtype_itemsize(nrm_v.mg_dtype)
                                nrm_c_nm = f"{nrm_out_nm}{tag}_no"
                                vals[nrm_c_nm] = IRValue(
                                    name=nrm_c_nm,
                                    shape=(Mc, N_tot),
                                    mg_dtype=nrm_v.mg_dtype,
                                    nbytes=Mc * N_tot * nrm_es,
                                    buf_kind=MG_BUF_VIEW,
                                    alias_of=nrm_out_nm,
                                    alias_byte_off=ci * Mc * N_tot * nrm_es,
                                )
                                wait_outputs = [h_c_nm, nrm_c_nm, None]
                            else:
                                wait_outputs = [h_c_nm, None, None]
                            wait_inputs: list[str | None] = [
                                y_loc_nm,
                                res_c_nm,
                                nd_ar.inputs[2] if len(nd_ar.inputs) >= 3 else None,
                                nd_ar.inputs[3] if len(nd_ar.inputs) >= 4 else None,
                            ]
                        elif _ar_is_qi8:
                            xo_i8_nm = nd_ar.outputs[1]
                            xo_sx_nm = nd_ar.outputs[2]
                            yi8_c_nm = f"{xo_i8_nm}{tag}_yi8"
                            ysx_c_nm = f"{xo_sx_nm}{tag}_ysx"
                            vals[yi8_c_nm] = IRValue(
                                name=yi8_c_nm,
                                shape=(Mc, N_tot),
                                mg_dtype=vals[xo_i8_nm].mg_dtype,
                                nbytes=Mc * N_tot,
                                buf_kind=MG_BUF_VIEW,
                                alias_of=xo_i8_nm,
                                alias_byte_off=ci * Mc * N_tot,
                            )
                            vals[ysx_c_nm] = IRValue(
                                name=ysx_c_nm,
                                shape=(Mc,),
                                mg_dtype=MG_DTYPE_F32,
                                nbytes=Mc * 4,
                                buf_kind=MG_BUF_VIEW,
                                alias_of=xo_sx_nm,
                                alias_byte_off=ci * Mc * 4,
                            )
                            wait_outputs = [None, yi8_c_nm, ysx_c_nm]
                            wait_inputs = [y_loc_nm]
                        else:
                            y_out_v = vals[y_out_nm]
                            y_esize = _dtype_itemsize(y_out_v.mg_dtype)
                            y_out_c_nm = f"{y_out_nm}{tag}_yo"
                            vals[y_out_c_nm] = IRValue(
                                name=y_out_c_nm,
                                shape=(Mc, N_tot),
                                mg_dtype=y_out_v.mg_dtype,
                                nbytes=Mc * N_tot * y_esize,
                                buf_kind=MG_BUF_VIEW,
                                alias_of=y_out_nm,
                                alias_byte_off=ci * Mc * N_tot * y_esize,
                            )
                            wait_outputs = [y_out_c_nm]
                            wait_inputs = [y_loc_nm]
                        mm_inputs = list(nd_mm.inputs)
                        if nd_pack is not None:
                            xi8_c_nm = f"{nd_pack.outputs[0]}{tag}_xi8"
                            sx_c_nm = f"{nd_pack.outputs[1]}{tag}_sx"
                            vals[xi8_c_nm] = IRValue(
                                name=xi8_c_nm,
                                shape=(Mc, K_tot),
                                mg_dtype=vals[nd_pack.outputs[0]].mg_dtype,
                                nbytes=Mc * K_tot,
                                buf_kind=MG_BUF_TRANSIENT,
                            )
                            vals[sx_c_nm] = IRValue(
                                name=sx_c_nm,
                                shape=(Mc,),
                                mg_dtype=MG_DTYPE_F32,
                                nbytes=Mc * 4,
                                buf_kind=MG_BUF_TRANSIENT,
                            )
                            pk_spec = dict(nd_pack.attrs["pack_domain"])
                            pk_spec["rows"] = Mc
                            pack_chunk_ops.append(
                                IRNode(
                                    _MG_AIR_ST,
                                    nd_pack.mg_dtype,
                                    inputs=[x_c_nm] + list(nd_pack.inputs[1:]),
                                    outputs=[xi8_c_nm, sx_c_nm],
                                    u=list(nd_pack.u),
                                    f=list(nd_pack.f),
                                    attrs={"pack_domain": pk_spec},
                                )
                            )
                            mm_inputs[0] = xi8_c_nm
                            mm_inputs[2] = sx_c_nm
                        else:
                            mm_inputs[0] = x_c_nm
                            if len(mm_inputs) >= 4 and mm_inputs[2] is not None:
                                sx_in_nm = mm_inputs[2]
                                sx_in_v = vals.get(sx_in_nm)
                                if sx_in_v is not None and math.prod(sx_in_v.shape) == M_tot:
                                    sx_in_c_nm = f"{sx_in_nm}{tag}_sxi"
                                    vals[sx_in_c_nm] = IRValue(
                                        name=sx_in_c_nm,
                                        shape=(Mc,),
                                        mg_dtype=MG_DTYPE_F32,
                                        nbytes=Mc * 4,
                                        buf_kind=MG_BUF_VIEW,
                                        alias_of=sx_in_nm,
                                        alias_byte_off=ci * Mc * 4,
                                    )
                                    mm_inputs[2] = sx_in_c_nm

                        c_sub = _dc_replace(c_mm, M=Mc)
                        mm_u = list(nd_mm.u)
                        mm_u[5] = ((st_seq & 0xFFFF) << 8) | ci
                        mm_chunk_ops.append(
                            IRNode(
                                _MG_AIR_ST,
                                nd_mm.mg_dtype,
                                inputs=mm_inputs,
                                outputs=[y_loc_nm],
                                u=mm_u,
                                f=list(nd_mm.f),
                                attrs={"contract": c_sub},
                            )
                        )
                        pub_attrs = {}
                        for _ak in ("fabric_collective_schedule", "coflow_id", "coflow_priority", "coflow_pacing_bulk8"):
                            if _ak in nd_ar.attrs:
                                pub_attrs[_ak] = nd_ar.attrs[_ak]
                        pub_nd = IRNode(
                            MG_OP_ALLREDUCE,
                            nd_ar.mg_dtype,
                            inputs=[y_loc_nm],
                            outputs=[],
                            u=[0, Mc, N_tot, 0, 1, 0, 0, 0],
                            f=list(nd_ar.f),
                            crossing_spec=(Mc * N_tot, int(esz_ar), int(wm_ar), int(is_arg_ar)),
                            attrs=pub_attrs,
                        )
                        wait_nd = IRNode(
                            nd_ar.kind,
                            nd_ar.mg_dtype,
                            inputs=wait_inputs,
                            outputs=wait_outputs,
                            u=[0, Mc, N_tot, int(nd_ar.u[3]) | 1, 2, 0, 0, 0],
                            f=list(nd_ar.f),
                            crossing_spec=None,
                            attrs={"shared_crossing_node": pub_nd},
                        )
                        pub_chunk_ops.append(pub_nd)
                        wait_chunk_ops.append(wait_nd)

                    # Emit in double-buffered systolic order:
                    # Wave 2k:   PUB(chunk A) [prio 0] || PACK(chunk B) [prio 1]
                    # Wave 2k+1: GEMM(chunk B) [prio 1] || WAIT(chunk A) [prio 2]
                    if pending_tail_wait is not None:
                        p_seq, p_C, p_yout, p_wait = pending_tail_wait
                        if pack_chunk_ops and x_src_nm == p_yout:
                            pack_chunk_ops[0].u[5] = ((p_seq & 0xFFFF) << 8) | p_C
                            p_wait.u[5] = ((p_seq & 0xFFFF) << 8) | (p_C + 1)
                            st_nodes.append(pack_chunk_ops[0])
                            st_nodes.append(p_wait)
                            st_nodes.extend(pack_chunk_ops[1:])
                        else:
                            st_nodes.append(p_wait)
                            st_nodes.extend(pack_chunk_ops)
                        pending_tail_wait = None
                    else:
                        st_nodes.extend(pack_chunk_ops)
                    for ci in range(C_chunks):
                        st_nodes.append(mm_chunk_ops[ci])
                        st_nodes.append(pub_chunk_ops[ci])
                        if ci > 0:
                            st_nodes.append(wait_chunk_ops[ci - 1])
                    pending_tail_wait = (st_seq, C_chunks, y_out_nm, wait_chunk_ops[C_chunks - 1])
                    st_rewrites += 1
                    matched = True
            if not matched:
                if pending_tail_wait is not None:
                    st_nodes.append(pending_tail_wait[3])
                    pending_tail_wait = None
                st_nodes.append(ops[idx_i])
            idx_i += advance
        if pending_tail_wait is not None:
            st_nodes.append(pending_tail_wait[3])
            pending_tail_wait = None
        if st_rewrites:
            ir_graph.nodes = st_nodes
            ops = ir_graph.nodes
            ir_graph.metadata["stream_allreduce_rewrites"] = st_rewrites

    # 4. Unified Single Page-Table Packing Solver (ONLY allocation path; legacy MG_BUF_ARENA & MG_BUF_TRANSIENT eradicated)
    transient_count = 0
    transient_raw_bytes = 0
    arena_bytes = 0
    pt_plan: UnifiedPageTablePlan | None = None

    alias_nodes: list[str] = []

    used_shared_pt = False
    pt_base_bytes = 0
    pt_plan = solve_unified_page_table(
        ir_graph,
        page_bytes=int(page_table_page_bytes) if int(page_table_page_bytes) > 0 else _eff_page_bytes,
        pack_op_scratch=True,
        ring_transfers=ring_transfers,
        absorb_kv_buffers=absorb_kv_buffers,
        dma_caps=_eff_dma_caps,
    )
    ops = ir_graph.nodes
    if pt_plan.total_pages > 0:
        pb = int(pt_plan.page_bytes)
        for peer_cg in concurrent_with:
            if peer_cg is None:
                continue
            peer_end = int(peer_cg.stats.page_table_base_bytes) + int(peer_cg.stats.page_table_bytes)
            peer_end = ((peer_end + pb - 1) // pb) * pb
            if peer_end > pt_base_bytes:
                pt_base_bytes = peer_end
        src_pt_bytes = (
            int(lib.mesh_graph_page_table_bytes(shared_page_table_from._handle))
            if shared_page_table_from is not None
            else 0
        )
        if shared_page_table_from is not None and src_pt_bytes >= (pt_base_bytes + pt_plan.total_bytes):
            pt_bid = lib.mesh_graph_import_page_table_pool(handle, shared_page_table_from._handle)
            used_shared_pt = pt_bid >= 0
        else:
            pt_base_bytes = 0
            extra_pages = (max(0, int(page_table_reserve_bytes)) + pb - 1) // pb
            pt_bid = lib.mesh_graph_set_page_table_pool(
                handle,
                int(pt_plan.total_pages) + extra_pages,
                pb,
            )
        if pt_bid < 0:
            lib.mesh_graph_destroy(handle)
            raise RuntimeError(f"page table pool setup failed with rc={pt_bid}")
        for nm, ent in pt_plan.entries.items():
            tv = vals[nm]
            tv.buf_id = lib.mesh_graph_add_buffer(
                handle, tv.nbytes, MG_BUF_VIEW, None, pt_bid, pt_base_bytes + ent.byte_offset
            )
            tv.buf_kind = MG_BUF_VIEW
        arena_bytes = 0 if used_shared_pt else int(lib.mesh_graph_page_table_bytes(handle))
        transient_count = len(pt_plan.entries)
        transient_raw_bytes = pt_plan.raw_bytes
    for op in ops:
        for nm in op.outputs + op.inputs:
            if nm is not None and vals[nm].alias_of is not None and nm not in alias_nodes:
                alias_nodes.append(nm)

    # 4b. Bind zero-copy MG_BUF_VIEW buffers for dim-0 select/slice & destination-passing aliases
    def _ensure_alias_buf(nm: str) -> int:
        tv = vals[nm]
        if tv.buf_id >= 0:
            return tv.buf_id
        assert tv.alias_of is not None
        pbid = _ensure_alias_buf(tv.alias_of)
        tv.buf_id = lib.mesh_graph_add_buffer(handle, tv.nbytes, MG_BUF_VIEW, None, pbid, tv.alias_byte_off)
        return tv.buf_id

    for nm in alias_nodes:
        _ensure_alias_buf(nm)

    # 5. Allocate flat-DMA crossings & emit flat C MeshGraphOpStruct tape!
    _has_transport_api = _bind_optional_crossing_transport(lib)
    if world_size > 1:
        _eff_fab_m = ir_graph.metadata.get("resolved_fabric")
        _eff_parts_m = ir_graph.metadata.get("fabric_participants", ())
        _eff_cluster = ir_graph.metadata.get("cluster_graph") or _cluster_graph_from_interconnect_fabric(
            _eff_fab_m, _eff_parts_m, _eff_emit_node
        )
        _src_node_id: Any = int(rank)
        if _eff_parts_m and 0 <= int(rank) < len(_eff_parts_m):
            _src_node_id = int(_eff_parts_m[int(rank)].node_id)
        _dag_tile_plans, _dag_crossing_plans = graph_solver.solve_crossing_transports_for_dag(
            ir_graph,
            cluster=_eff_cluster,
            node_arch=_eff_emit_node,
            dma_caps=_eff_dma_caps,
            src_rank=_src_node_id,
            world_size=int(world_size),
        )
        ir_graph.metadata["crossing_transport_plans"] = _dag_crossing_plans
        for _oi, _nd in enumerate(ops):
            _ok = f"op_{_oi}"
            if _ok in _dag_tile_plans and "tile_plan" not in _nd.attrs:
                _nd.attrs["tile_plan"] = _dag_tile_plans[_ok]
            if _ok in _dag_crossing_plans and "crossing_transport_plan" not in _nd.attrs:
                _nd.attrs["crossing_transport_plan"] = _dag_crossing_plans[_ok]

    crossing_count = 0
    last_cid = -1
    crossing_id_by_node: dict[int, int] = {}
    boundary_masks: list[dict[str, Any]] = []
    annotated_matmuls = 0
    cancelled_pad_slices = 0
    _BOUNDARY_DIM_U_SLOT: dict[int, int] = {
        MG_OP_RMS_NORM: 1,
        MG_OP_MP_NORM: 1,
        MG_OP_VOCAB_ARGMAX: 1,
        MG_OP_HIER_SOFTMAX_REDUCE: 1,
        MG_OP_CROSSING_SUM_NORM: 2,
    }
    for op_idx, op in enumerate(ops):
        if "tile_factorization" in op.attrs:
            annotated_matmuls += 1
        if op.attrs.get("tile_pad_slice_cancelled"):
            cancelled_pad_slices += 1
        if op.crossing_spec is not None and world_size > 1:
            n_el, esz, wm, is_arg = op.crossing_spec
            cid = lib.mesh_graph_add_crossing(handle, int(n_el), int(esz), int(wm), int(is_arg))
            if cid < 0:
                lib.mesh_graph_destroy(handle)
                raise RuntimeError(f"mesh_graph_add_crossing failed with rc={cid}")
            last_cid = cid
            crossing_id_by_node[id(op)] = cid
            crossing_count += 1
            # Lower compiled FabricTileTransferSchedule / peer_mask & Coflow QoS into C CrossingSlot!
            peer_mask = int(op.attrs.get("crossing_peer_mask", 0))
            fsched = op.attrs.get("fabric_collective_schedule")
            if peer_mask != 0 or (isinstance(fsched, dict) and fsched.get("route_edges")):
                redges = list(fsched.get("route_edges", ())) if isinstance(fsched, dict) else []
                if redges:
                    n_e = len(redges)
                    dst_a = (C.c_uint32 * n_e)(*(int(e["dst_rank"]) for e in redges))
                    rel_a = (C.c_uint32 * n_e)(*(int(e.get("relay_node", 0)) for e in redges))
                    ps_a = (C.c_uint32 * n_e)(*(int(e["page_start"]) for e in redges))
                    pc_a = (C.c_uint32 * n_e)(*(int(e["page_count"]) for e in redges))
                    lib.mesh_graph_set_crossing_route(handle, cid, peer_mask, dst_a, rel_a, ps_a, pc_a, n_e)
                else:
                    lib.mesh_graph_set_crossing_route(handle, cid, peer_mask, None, None, None, None, 0)
            cf_id = int(op.attrs.get("coflow_id", 0))
            cf_prio = int(op.attrs.get("coflow_priority", 0))
            cf_pace = int(op.attrs.get("coflow_pacing_bulk8", 0))
            if cf_id != 0 or cf_prio != 0 or cf_pace != 0:
                lib.mesh_graph_set_crossing_qos(handle, cid, cf_id, cf_prio, cf_pace)
            cplan = op.attrs.get("crossing_transport_plan")
            if cplan is not None and _has_transport_api:
                lib.mesh_graph_set_crossing_transport(
                    handle,
                    cid,
                    int(cplan.transport_mode),
                    int(cplan.strip_count),
                    int(cplan.multipath),
                )
            if op.kind == MG_OP_LINEAR_PUBLISH:
                op.u[3] = cid
            elif op.kind == MG_OP_WCODEC_LINEAR_PUBLISH:
                op.u[7] = cid
            elif op.kind == MG_OP_MOE_GROUPED_WCODEC_PUBLISH:
                op.u[5] = cid
            elif op.kind == MG_OP_VOCAB_ARGMAX:
                op.u[3] = cid
            elif op.kind == MG_OP_HIER_SOFTMAX_REDUCE:
                op.u[5] = cid
            elif op.kind in (
                MG_OP_ALLREDUCE,
                MG_OP_CROSSING_SUM_NORM,
                MG_OP_CROSSING_SUM_SCONV,
                MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
                MG_OP_EP_RDMA_DISPATCH,
                MG_OP_EP_RDMA_COMBINE,
            ):
                op.u[0] = cid
        elif op.kind in (MG_OP_CROSSING_SUM_NORM, MG_OP_CROSSING_SUM_SCONV, MG_OP_ALLREDUCE) and op.crossing_spec is None and world_size > 1:
            sh_node = op.attrs.get("shared_crossing_node")
            op.u[0] = crossing_id_by_node[id(sh_node)] if (sh_node is not None and id(sh_node) in crossing_id_by_node) else last_cid
        elif op.kind == MG_OP_WEIGHT_RING_FETCH and world_size > 1:
            rt = op.attrs.get("ring_transfer")
            if rt is not None and int(rt.donor_rank) != int(rt.dst_rank):
                n_b = vals[op.outputs[0]].nbytes if op.outputs and op.outputs[0] is not None else int(rt.nbytes)
                rw_id = lib.mesh_graph_add_ring_weight_slot(
                    handle, int(rt.donor_rank), int(rt.dst_rank), int(n_b)
                )
                if rw_id < 0:
                    lib.mesh_graph_destroy(handle)
                    raise RuntimeError(f"mesh_graph_add_ring_weight_slot failed with rc={rw_id}")
                op.u[3] = rw_id
                op.u[4] = 1
                rw_cf_id = int(op.attrs.get("coflow_id", 0))
                rw_prio = int(op.attrs.get("coflow_priority", 2))
                rw_pace = int(op.attrs.get("coflow_pacing_bulk8", 1 if crossing_count > 0 else 0))
                lib.mesh_graph_set_ring_weight_qos(handle, rw_id, rw_cf_id, rw_prio, rw_pace)

        st = MeshGraphOpStruct()
        st.kind = op.kind
        st.dtype = op.mg_dtype
        for k in range(12):
            st.in_buf[k] = vals[op.inputs[k]].buf_id if (k < len(op.inputs) and op.inputs[k] is not None) else -1
        for k in range(4):
            st.out_buf[k] = vals[op.outputs[k]].buf_id if (k < len(op.outputs) and op.outputs[k] is not None) else -1
        for k in range(8):
            st.u[k] = op.u[k]
        if op.kind in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
            _u6_packed, _tp_emit = _pack_stream_lut_tile_plan_u6(
                int(st.u[6]),
                int(st.u[3]),
                _eff_emit_node,
                int(st.u[0]),
                int(st.u[1]),
                int(st.u[2]),
                depth_idx=int(op.attrs.get("antithetic_depth_idx", 0)),
                existing_plan=op.attrs.get("tile_plan"),
            )
            if _tp_emit is not None:
                st.u[6] = _u6_packed
                op.u[6] = _u6_packed
                op.attrs["tile_plan"] = _tp_emit
        if "tile_valid_extent" in op.attrs:
            valid_ext = int(op.attrs["tile_valid_extent"])
            aligned_ext = int(op.attrs.get("tile_aligned_extent", valid_ext))
            u_slot = _BOUNDARY_DIM_U_SLOT.get(op.kind)
            if u_slot is not None and valid_ext > 0:
                st.u[u_slot] = valid_ext
            boundary_masks.append(
                {
                    "op_idx": op_idx,
                    "kind": int(op.kind),
                    "valid_extent": valid_ext,
                    "aligned_extent": aligned_ext,
                    "u_dim_slot": u_slot,
                }
            )
        for k in range(4):
            st.f[k] = op.f[k]
        rc = lib.mesh_graph_add_op(handle, C.byref(st))
        if rc < 0:
            lib.mesh_graph_destroy(handle)
            raise RuntimeError(f"mesh_graph_add_op({op.kind}) failed with rc={rc}")

    ir_graph.metadata["metal_tile_codegen_report"] = {
        "annotated_matmuls": annotated_matmuls,
        "cancelled_pad_slices": cancelled_pad_slices,
        "elided_ops": elided_ops,
        "aligned_buffers": aligned_buffers,
        "boundary_masks": boundary_masks,
    }
    if "graph_lowering_plan_summary" in ir_graph.metadata:
        ir_graph.metadata["metal_tile_codegen_report"]["graph_lowering_plan"] = (
            ir_graph.metadata["graph_lowering_plan_summary"]
        )

    from .air_emitter import lower_mesh_ir_to_air
    from .air_target import (
        resolve_air_capability,
        resolve_lowering_backend,
    )

    eff_backend = resolve_lowering_backend(lowering_backend)
    air_artifact = None
    if eff_backend == "air":
        air_cap = resolve_air_capability()
        if air_cap is not None:
            air_artifact = lower_mesh_ir_to_air(ir_graph, cap=air_cap)
            if air_artifact is not None:
                rc_air = 0
                if air_artifact.metallib_bytes:
                    rc_air = lib.mesh_graph_load_air_metallib(
                        handle,
                        air_artifact.metallib_bytes,
                        len(air_artifact.metallib_bytes),
                    )
                if rc_air != 0:
                    lib.mesh_graph_destroy(handle)
                    raise RuntimeError(f"mesh_graph_load_air_metallib failed with rc={rc_air}")
                fused_reducer_ops: set[int] = set()
                for (op_g, op_u, op_s, op_r, act_kind, wrow_red) in ir_graph.metadata.get("as4_fused_reducers", ()):
                    rc_fr = lib.mesh_graph_set_as4_fused_reducer(
                        handle,
                        int(op_g),
                        int(op_u),
                        int(op_s),
                        int(op_r),
                        int(act_kind),
                        int(wrow_red),
                    )
                    if rc_fr == 0:
                        fused_reducer_ops.update((int(op_g), int(op_u), int(op_s), int(op_r)))
                for op_idx_air, plan in air_artifact.op_plans:
                    if int(op_idx_air) in fused_reducer_ops:
                        continue
                    if getattr(plan, "as4_hetero_mode", 0) > 0:
                        rc_h = lib.mesh_graph_set_op_as4_hetero(
                            handle,
                            int(op_idx_air),
                            int(plan.as4_hetero_mode),
                            int(plan.as4_n_ane),
                            int(plan.as4_n_sme),
                            int(plan.as4_n_gpu),
                        )
                        if rc_h != 0:
                            continue
                        if not plan.kernel:
                            continue
                    lib.mesh_graph_set_op_air_plan(
                        handle,
                        int(op_idx_air),
                        plan.kernel.encode("utf-8"),
                        int(plan.grid[0]), int(plan.grid[1]), int(plan.grid[2]),
                        int(plan.tg[0]), int(plan.tg[1]), int(plan.tg[2]),
                        int(plan.abi_tag),
                        int(plan.weight_transform),
                        plan.post_kernel.encode("utf-8") if plan.post_kernel else b"",
                        int(plan.post_grid[0]), int(plan.post_grid[1]), int(plan.post_grid[2]),
                        int(plan.post_tg[0]), int(plan.post_tg[1]), int(plan.post_tg[2]),
                        int(plan.post_abi_tag),
                    )

    rc = lib.mesh_graph_compile(handle)
    if rc != 0:
        lib.mesh_graph_destroy(handle)
        raise RuntimeError(f"mesh_graph_compile failed with rc={rc}")

    raw_c_pages = C.c_uint32(0)
    alloc_c_pages = int(lib.mesh_graph_crossing_pages(handle, C.byref(raw_c_pages)))
    sec_scratch_bytes = int(lib.mesh_graph_secondary_scratch_bytes(handle))
    stats = FXCompileStats(
        fx_nodes=fx_node_count,
        fused_ops=len(ops),
        crossings=crossing_count,
        arena_bytes=arena_bytes,
        weight_bytes=weight_bytes,
        wire_mode=wm_str,
        transient_buffers=transient_count,
        transient_raw_bytes=transient_raw_bytes,
        ir_passes=tuple(ir_graph.pass_log),
        page_table_bytes=pt_plan.total_bytes if pt_plan is not None else 0,
        page_table_pages=pt_plan.total_pages if pt_plan is not None else 0,
        page_table_reuse_ratio=pt_plan.reuse_ratio if pt_plan is not None else 1.0,
        ring_weight_count=len(pt_plan.ring_transfers) if pt_plan is not None else 0,
        crossing_alloc_pages=alloc_c_pages,
        crossing_raw_pages=int(raw_c_pages.value),
        shared_page_table=used_shared_pt,
        page_table_base_bytes=pt_base_bytes,
        secondary_scratch_bytes=sec_scratch_bytes,
        recurrent_codec_certificate=ir_graph.metadata.get("recurrent_codec_certificate"),
        lowering_backend="air" if air_artifact is not None else "msl",
        air_capability_key=air_artifact.capability.key if air_artifact is not None else "",
        air_kernels_compiled=len(air_artifact.kernels) if air_artifact is not None else 0,
        air_ops_covered=air_artifact.ops_covered if air_artifact is not None else 0,
        air_compile_ms=air_artifact.compile_ms if air_artifact is not None else 0.0,
        est_exposed_comm_us=est_exposed_comm_us,
        fabric_relay_edges=fabric_relay_edges,
        crossing_dma_entries=pt_plan.crossing_dma_entries if pt_plan is not None else 0,
        page_table_is_mesh0=bool(getattr(lib, "mesh_graph_page_table_is_mesh0", lambda _h: 0)(handle)),
        graph_lowering_plan_summary=ir_graph.metadata.get("graph_lowering_plan_summary"),
    )
    return CompiledFXMetal(
        lib,
        handle,
        state_meta,
        output_meta,
        kept_weights,
        stats,
        horiz_packed_meta=horiz_packed_meta,
        page_table_plan=pt_plan,
        fabric_collective_schedules=tuple(fabric_schedules),
        coflow_schedule_plan=ir_graph.metadata.get("coflow_schedule_plan"),
        graph_lowering_plan=ir_graph.metadata.get("graph_lowering_plan"),
        solved_tile_graph=ir_graph.metadata.get("solved_tile_graph"),
    )


def compile_fx_to_metal(
    exported_program,
    *,
    world_size: int = 1,
    rank: int = 0,
    comm_id: str = "",
    wire_mode: str | None = None,
    cluster_plan_bundle_path: str | None = None,
    transport: str = METAL_EP_TRANSPORT,
    max_decode_steps: int = 128,
    shared_buffers: dict[str, tuple[CompiledFXMetal, str]] | None = None,
    weight_loader: Any | None = None,
    lib_path: str | pathlib.Path | None = None,
    hardware: str | None = None,
    node_arch: Any = None,
    enable_auto_residual_carry: bool = False,
    kv_policy: MixedKVPolicy | None = None,
    page_table_page_bytes: int = 4096,
    ring_transfers: tuple[RingWeightTransfer, ...] = (),
    shared_page_table_from: CompiledFXMetal | None = None,
    absorb_kv_buffers: tuple[str, ...] = (),
    page_table_reserve_bytes: int = 0,
    concurrent_with: tuple[CompiledFXMetal, ...] = (),
    lowering_backend: str | None = None,
    min_snr_db: float = 28.0,
    fabric: Any = None,
    participants: Sequence[Any] | None = None,
    coded_ir: Any = None,
) -> CompiledFXMetal:
    """Compile a torch.export.ExportedProgram end-to-end into ONE single native Metal command buffer."""
    if hardware is None and node_arch is None:
        from .air_target import resolve_air_capability
        from .numerics_ir import _node_arch_from_air_cap

        det_cap = resolve_air_capability()
        node_arch = _node_arch_from_air_cap(det_cap)
        hardware = node_arch.sku_id
    elif hardware is None:
        hardware = getattr(node_arch, "sku_id", None) or (node_arch if isinstance(node_arch, str) else "m5_ultra")
    wm_str = wire_mode or os.environ.get("MESH_FX_WIRE", "auto")
    if cluster_plan_bundle_path is not None:
        try:
            bundle = json.loads(pathlib.Path(cluster_plan_bundle_path).read_bytes())
        except (OSError, ValueError) as exc:
            raise MetalEpRdmaError(f"Unable to read Metal plan bundle: {exc}") from exc
        attestation = verify_metal_bundle_attestation(
            bundle,
            world_size=world_size,
            transport=transport,
            wire_mode=None if wm_str == "auto" else wm_str,
        )
        for section in (bundle, bundle["mesh"], bundle["parallelism"]):
            if section.get("transport", transport) != transport:
                raise MetalEpRdmaError("Bundle transport must match /mesh0")
        if wm_str == "auto" or wm_str not in WIRE_MODE_MAP:
            wm_str = attestation["normalized_wire_codec"]
    elif transport != METAL_EP_TRANSPORT:
        raise MetalEpRdmaError("Metal RDMA graphs require /mesh0 transport")
    wm_int = WIRE_MODE_MAP[wm_str]
    from .dtype_lint import lint_fx_manual_dtype_casts
    lint_fx_manual_dtype_casts(exported_program)
    lib = load_libmesh_graph(lib_path)
    handle = lib.mesh_graph_create(int(world_size), int(rank), comm_id.encode("utf-8"), int(wm_int))
    if not handle:
        raise RuntimeError("mesh_graph_create failed")

    ir_graph, output_nodes, alias_map, state_meta, kept_weights, weight_bytes, fx_node_count, horiz_packed_meta = _lower_fx_to_ir_internal(
        exported_program,
        world_size=world_size,
        rank=rank,
        wm_int=wm_int,
        max_decode_steps=max_decode_steps,
        shared_buffers=shared_buffers,
        weight_loader=weight_loader,
        lib=lib,
        handle=handle,
        hardware=hardware,
        node_arch=node_arch,
        enable_ir_passes=True,
        enable_auto_residual_carry=enable_auto_residual_carry,
        kv_policy=kv_policy,
        min_snr_db=min_snr_db,
        allow_air_casts=(lowering_backend != "msl"),
        coded_ir=coded_ir,
    )
    solve_metal_graph_lowering_plan(ir_graph, node_arch=node_arch or hardware)
    output_specs = [
        (on.name, on.name, torch.int32 if on.meta["val"].dtype == torch.int64 else on.meta["val"].dtype)
        for on in output_nodes
    ]
    return _emit_compiled_metal_from_ir(
        lib,
        handle,
        ir_graph,
        output_specs,
        alias_map,
        state_meta,
        kept_weights,
        weight_bytes,
        fx_node_count,
        horiz_packed_meta,
        world_size=world_size,
        rank=rank,
        wm_str=wm_str,
        page_table_page_bytes=page_table_page_bytes,
        ring_transfers=ring_transfers,
        shared_page_table_from=shared_page_table_from,
        absorb_kv_buffers=absorb_kv_buffers,
        page_table_reserve_bytes=page_table_reserve_bytes,
        concurrent_with=concurrent_with,
        lowering_backend=lowering_backend,
        fabric=fabric,
        participants=participants,
    )


def _set_submodule_by_path(root: torch.nn.Module, path: str, mod: torch.nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def _get_submodule_by_path(root: torch.nn.Module, path: str) -> torch.nn.Module | None:
    cur: Any = root
    for p in path.split("."):
        cur = getattr(cur, p, None)
        if cur is None:
            return None
    return cur if isinstance(cur, torch.nn.Module) else None


def compile_compressed_module(
    module: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    *,
    node_arch: Any = "m5_ultra",
    max_avg_bpe: float | None = 5.5,
    max_total_kl: float | None = None,
    temperature: float = 0.7,
    calib_hessians: dict[str, torch.Tensor] | None = None,
    act_scales: dict[str, torch.Tensor] | None = None,
    fisher_sensitivities: dict[str, float] | None = None,
    norm_pairs: dict[str, str] | None = None,
    allow_ldlq: bool = True,
    allow_lut_atoms: bool = True,
    enable_auto_residual_carry: bool = True,
    inplace: bool = False,
    compile_metal: bool = True,
    **compile_kwargs: Any,
) -> tuple[CompiledFXMetal | MeshIRGraph, Any, torch.nn.Module]:
    """Unified whole-model compression & Metal 4 / MeshIR compiler frontend.

    1. Discovers all eligible ``nn.Linear`` layers and solves global multi-layer
       Lagrangian composition via ``optimize_network_codecs(specs, target=node_arch)``.
    2. Folds shared-norm ``DiagonalGauge`` (SmoothQuant/AWQ) into preceding RMSNorm/LayerNorm
       weights at +0.00 bpe / +0.00 us whenever ``norm_pairs`` + ``act_scales`` are supplied.
    3. Packs weights with Walsh-antithetic ``FWHT64(depth_idx)``, Block-64 Cholesky LDLQ
       (when ``calib_hessians`` are supplied), ``LUT4_16`` Lloyd-Max codebooks,
       ``ResidualCode`` SVD+MMSE, and nested ``BlockSplitSum``.
    4. Traces via ``torch.export.export`` and runs the complete ``run_numerics_ir_pipeline``
       (including ``PassRewriteRecurrentCarry``, ``PassHoistOrthoBasisTransforms``,
       and ``NodeArch``-derived ``PassSelectExecCodomain``).
    """
    import copy
    from .codec_optimizer import (
        LayerCodecSpec,
        extract_codec_pack_spec,
        optimize_network_codecs,
        solve_diagonal_gauge,
    )
    from .inkling2_draft import BlockSplitCompiledLinear, _fit_codec_expr_to_k

    work_mod = module if inplace else copy.deepcopy(module)
    work_mod.eval()

    # Infer batch/token dimension M from first floating example input.
    m_infer = 1
    for t in example_inputs:
        if isinstance(t, torch.Tensor) and t.ndim >= 2 and t.is_floating_point():
            m_infer = int(math.prod(t.shape[:-1]))
            break

    eligible: list[tuple[str, torch.nn.Linear]] = []
    for name, sub in work_mod.named_modules():
        if isinstance(sub, torch.nn.Linear) and (sub.in_features % 64) == 0:
            eligible.append((name, sub))

    if not eligible:
        ep = torch.export.export(work_mod, example_inputs)
        if compile_metal:
            compiled = compile_fx_to_metal(
                ep,
                node_arch=node_arch,
                enable_auto_residual_carry=enable_auto_residual_carry,
                **compile_kwargs,
            )
            return compiled, None, work_mod
        ir = lower_fx_to_mesh_ir(
            ep,
            node_arch=node_arch,
            enable_auto_residual_carry=enable_auto_residual_carry,
            **compile_kwargs,
        )
        return ir, None, work_mod

    from .codec_optimizer import measure_tensor_moments
    from .eager_guard import allow_compiler_frontend

    with allow_compiler_frontend("compile_compressed_module"):
        specs: list[LayerCodecSpec] = []
        for idx, (name, lin) in enumerate(eligible):
            w_f = lin.weight.detach().float()
            col_norms = tuple(w_f.norm(dim=0).tolist())
            t_mom = measure_tensor_moments(w_f)
            default_fisher = 1.5 if (idx == 0 or idx == len(eligible) - 1) else 1.0
            if any(tok in name.lower() for tok in ("gate", "head", "router", "proj_z")):
                default_fisher = max(default_fisher, 1.4)
            fisher = float((fisher_sensitivities or {}).get(name, default_fisher))
            is_rec = any(tok in name.lower() for tok in ("gru", "ssm", "recur", "proj_z", "proj_h"))
            has_norm = bool(norm_pairs and name in norm_pairs and act_scales and name in act_scales)
            specs.append(
                LayerCodecSpec(
                    name=name,
                    layer_idx=idx,
                    m=m_infer,
                    n=int(lin.out_features),
                    k=int(lin.in_features),
                    fisher_sensitivity=fisher,
                    channel_norms=col_norms,
                    tensor_moments=t_mom,
                    is_recurrent=is_rec,
                    allow_diagonal_gauge=has_norm or True,
                    allow_subspace_split=False,
                )
            )

        plan = optimize_network_codecs(
            specs,
            target=node_arch,
            max_avg_bpe=max_avg_bpe,
            max_total_kl=max_total_kl,
            temperature=temperature,
            allow_ldlq=allow_ldlq,
            allow_lut_atoms=allow_lut_atoms,
            cost_objective="byte_time",
        )
        asgn_by_name = {a.name: a for a in plan.assignments}

        # Group shared-norm DiagonalGauge folds so multiple consumers of the same norm share ONE gauge d.
        norm_consumers: dict[str, list[str]] = {}
        if norm_pairs and act_scales:
            for lname, nname in norm_pairs.items():
                if lname in asgn_by_name and lname in act_scales:
                    p_spec = extract_codec_pack_spec(asgn_by_name[lname].expr)
                    if p_spec["use_diagonal_gauge"]:
                        norm_consumers.setdefault(nname, []).append(lname)

        folded_gauge_d: dict[str, torch.Tensor] = {}
        lin_by_name = dict(eligible)
        for nname, lnames in norm_consumers.items():
            norm_mod = _get_submodule_by_path(work_mod, nname)
            if norm_mod is None or not hasattr(norm_mod, "weight") or norm_mod.weight is None:
                continue
            k_norm = int(norm_mod.weight.numel())
            valid = [ln for ln in lnames if lin_by_name[ln].in_features == k_norm]
            if not valid:
                continue
            w_stack = torch.cat([lin_by_name[ln].weight.detach().float() for ln in valid], dim=0)
            a_max = act_scales[valid[0]].detach().float().reshape(k_norm)
            h_ref = (calib_hessians or {}).get(valid[0])
            from .codec_optimizer import solve_optimal_diagonal_gauge
            ps0 = extract_codec_pack_spec(asgn_by_name[valid[0]].expr)
            d_vec, _ = solve_optimal_diagonal_gauge(
                w_stack, a_max, hessian_64=h_ref, desc=ps0.get("codec_desc")
            )
            with torch.no_grad():
                nw = norm_mod.weight.detach().float()
                norm_mod.weight.data.copy_((nw / d_vec.to(nw.device)).to(norm_mod.weight.dtype))
            for ln in valid:
                folded_gauge_d[ln] = d_vec

        # Replace every eligible nn.Linear with its packed compressed module.
        for name, lin in eligible:
            asgn = asgn_by_name[name]
            ps = extract_codec_pack_spec(asgn.expr)
            w_eff = lin.weight.detach().float()
            if name in folded_gauge_d:
                d_vec = folded_gauge_d[name].to(w_eff.device)
                w_eff = w_eff * d_vec.unsqueeze(0)
            h64 = (calib_hessians or {}).get(name)
            if h64 is not None and name in folded_gauge_d:
                # Transform block-64 Hessian under X' = X / d: H' = diag(1/d) H diag(1/d)
                inv_d = (1.0 / folded_gauge_d[name].to(h64.device)).reshape(-1, 64)
                if h64.ndim == 3:
                    h64 = h64 * inv_d.unsqueeze(2) * inv_d.unsqueeze(1)
            has_bias = lin.bias is not None
            d_idx = int(ps["depth_idx"])
            use_ldlq = bool(ps["use_ldlq"]) and allow_ldlq

            if ps["kind"] == "block_split":
                fitted = _fit_codec_expr_to_k(ps["expr"], lin.in_features)
                mod: torch.nn.Module = CompiledCodecLinear(
                    lin.in_features,
                    lin.out_features,
                    fitted,
                    use_ldlq=use_ldlq,
                    bias=has_bias,
                )
                mod.load_weights(w_eff, bias=lin.bias, hessian_64=h64)
            elif ps["kind"] == "residual" and min(lin.in_features, lin.out_features) >= 64:
                mod = CompiledCodecLinear(
                    lin.in_features,
                    lin.out_features,
                    asgn.expr,
                    use_ldlq=use_ldlq,
                    bias=has_bias,
                )
                mod.load_weights(w_eff, bias=lin.bias, hessian_64=h64)
            else:
                mod = WCodecCompiledLinear(
                    lin.in_features,
                    lin.out_features,
                    codec=ps.get("codec_desc") or ps["base_codec"],
                    depth_idx=d_idx,
                    use_ldlq=use_ldlq,
                    bias=has_bias,
                )
                mod.load_weights(w_eff, bias=lin.bias, hessian_64=h64)
            _set_submodule_by_path(work_mod, name, mod)

    ep = torch.export.export(work_mod, example_inputs)
    if compile_metal:
        compiled = compile_fx_to_metal(
            ep,
            node_arch=node_arch,
            enable_auto_residual_carry=enable_auto_residual_carry,
            **compile_kwargs,
        )
        return compiled, plan, work_mod
    ir = lower_fx_to_mesh_ir(
        ep,
        node_arch=node_arch,
        enable_auto_residual_carry=enable_auto_residual_carry,
        **compile_kwargs,
    )
    return ir, plan, work_mod


def lift_module_to_alg_ir(
    module: torch.nn.Module,
    example_inputs: tuple[Any, ...],
    *,
    name: str = "module",
    distortion_contracts: dict[str, Any] | None = None,
    sensitivities: dict[str, float] | None = None,
) -> Any:
    """Container-Erasure frontend lift: strip host float containers into ``AlgIR[Unencoded]``.

    All ``nn.Linear`` weights and example activations are lifted strictly through
    ``magnitude_ir.lift_host_tensor`` so nominal container types (``fp16``/``bf16``/
    ``fp32``/``fp64``) are erased before any compiler transform or solver runs.
    """
    from .magnitude_ir import AlgContractNode, AlgIR, lift_host_tensor

    values: dict[str, Any] = {}
    nodes: list[Any] = []
    contracts = distortion_contracts or {}
    sens = sensitivities or {}

    m_dim = 16
    first_act = "x_in"
    for idx, t in enumerate(example_inputs):
        if isinstance(t, torch.Tensor) and t.ndim >= 2 and t.is_floating_point():
            m_dim = int(math.prod(t.shape[:-1]))
            first_act = f"x_in_{idx}"
            values[first_act] = lift_host_tensor(
                first_act,
                t,
                domain=DataDomain.RESIDUAL_ACT,
                distortion_contract=contracts.get(first_act),
                sensitivity=float(sens.get(first_act, 1.0)),
                lineage="module_input",
            )
            break

    cur_act = first_act
    layer_idx = 0
    for mod_name, sub in module.named_modules():
        if isinstance(sub, torch.nn.Linear):
            w_id = f"w_{mod_name.replace('.', '_')}"
            out_id = f"y_{mod_name.replace('.', '_')}"
            values[w_id] = lift_host_tensor(
                w_id,
                sub.weight,
                domain=DataDomain.WEIGHT,
                distortion_contract=contracts.get(mod_name) or contracts.get(w_id),
                sensitivity=float(sens.get(mod_name, sens.get(w_id, 1.0))),
                lineage=f"linear:{mod_name}",
            )
            nodes.append(
                AlgContractNode(
                    node_id=f"lin_{layer_idx}_{mod_name.replace('.', '_')}",
                    lhs=cur_act,
                    rhs=w_id,
                    out=out_id,
                    m=m_dim,
                    n=int(sub.out_features),
                    k=int(sub.in_features),
                    layer_idx=layer_idx,
                    distortion_contract=contracts.get(mod_name),
                    sensitivity=float(sens.get(mod_name, 1.0)),
                )
            )
            cur_act = out_id
            layer_idx += 1

    return AlgIR(name=name, values=values, nodes=tuple(nodes))


def compile_algebraic_to_metal(
    alg_ir: Any,
    *,
    target: str | NodeArch = M5_ULTRA_NODE,
    max_total_kl: float | None = None,
    temperature: float = 0.7,
    link_gbs: float | None = None,
    link_latency_us: float | None = None,
    cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None,
    src_rank: Any = 0,
) -> tuple[Any, dict[str, Any]]:
    """Closed compiler pipeline: ``AlgIR[Unencoded] -> solve_representations -> CodedIR -> AIR``."""
    from .codec_optimizer import solve_representations
    from .tile_air_lowering import lower_coded_ir_to_air

    eff_caps = dma_caps if dma_caps is not None else DmaDriverCaps.from_live_mesh0()
    if link_latency_us is not None:
        eff_lat = float(link_latency_us)
    elif cluster is not None and cluster.world_size > 1:
        eff_lat = max(
            float(cluster.subgroup_diameter_us(cluster.node_ids)),
            float(eff_caps.hop_alpha_us),
        )
    else:
        eff_lat = float(eff_caps.hop_alpha_us)
    if link_gbs is not None:
        eff_bw = float(link_gbs)
    elif cluster is not None and cluster.world_size > 1:
        eff_bw = max(0.1, float(cluster.topology.bottleneck_rate_gbs(cluster.node_ids)))
    else:
        eff_fab_c, _ = _resolve_metal_interconnect_fabric(2)
        eff_bw = (
            min(
                (float(lk.effective_bw_gbs()) for lk in eff_fab_c.links),
                default=4.74,
            )
            if (eff_fab_c is not None and getattr(eff_fab_c, "links", None))
            else 4.74
        )
    coded_ir = solve_representations(
        alg_ir,
        target=target,
        max_total_kl=max_total_kl,
        temperature=temperature,
        link_gbs=eff_bw,
        link_latency_us=eff_lat,
        cluster=cluster,
        dma_caps=eff_caps,
        src_rank=src_rank,
    )
    air_plan = lower_coded_ir_to_air(coded_ir)
    return coded_ir, air_plan
