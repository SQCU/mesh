# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct PyTorch FX Graph -> MeshIRGraph -> SM120 (sm_120a) Literal-SASS Lowering Backend.

Peer to ``mesh_compiler.fx_metal``: shares the exact same ``MeshIRGraph``,
``IRValue``, ``IRNode``, ``StorageCodec``, ``ExecCodomain``, ``DataDomain``,
and composable ``numerics_ir`` passes, differing only in the target hardware
registry (``SM120_RTX5090_REGISTRY``) and final lowering (direct SM120 literal
SASS cubins + PCIe P2P instead of Metal command buffers + TB5 ``/mesh0`` DMA).

Zero PyTorch Inductor involvement and zero ``os.environ`` side channels.
"""

from __future__ import annotations

import contextlib
import math
import operator
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import torch
from torch import fx

from . import numerics_ir as _numerics_ir
from .codec_registry import RAD_FWHT64_BASIS, OrthoBasis, ShardSpec, from_abi_id
from .compiled_plan import ScopedWorkspacePlan, WorkspaceSlotSpec
from .hardware_model import RTX_5090_NODE
from .numerics_ir import (
    ALG_C0_COMM,
    MG_BUF_ARENA,
    MG_BUF_TRANSIENT,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_DTYPE_F16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_DTYPE_U32,
    MG_EW_ADD,
    MG_EW_ADD_CONST,
    MG_EW_MUL,
    MG_EW_RSUB_CONST,
    MG_EW_SCALE,
    MG_EW_SIGMOID,
    MG_EW_SUB,
    MG_OP_ALLREDUCE,
    MG_OP_BLOCK_SPLIT_PACK,
    MG_OP_DUAL_CROSSING_NORM,
    MG_OP_ELEMENTWISE,
    MG_OP_KV_COMPRESSED_STORE,
    MG_OP_LINEAR,
    MG_OP_MOE_GROUPED_WCODEC,
    MG_OP_PAGED_MIXED_ATTENTION,
    MG_OP_PARALLEL_FORK,
    MG_OP_PARALLEL_JOIN,
    MG_OP_RECURRENT_CARRY_STEP,
    MG_OP_RMS_NORM,
    MG_OP_WCODEC_LINEAR,
    SM120_RTX5090_REGISTRY,
    AS5BlockSplitPlan,
    AS5KernelSpec,
    CollectiveEffect,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    IRNode,
    IRValue,
    LoweringCertificate,
    MemScope,
    MeshIRGraph,
    NumericsContract,
    PassAutoBlockSplitLinear,
    PassBuildPartialOrderAndEffects,
    PassCancelOrthogonalTransforms,
    PassCoalesceCollectivesAndScheduleStreams,
    PassHoistOrthoBasisTransforms,
    PassHoistTransientBuffers,
    PassLowerCodecExpr,
    PassRewriteRecurrentCarry,
    PassSelectExecCodomain,
    PassTileAlgebraify,
    PassTypeRecurrentCodecs,
    StorageCodec,
    _effective_collective_for_node,
)
from .page_table_solver import UnifiedPageTablePlan, solve_unified_page_table
from .tile_algebra import SM120_TILE_ALGEBRA, is_tile_multiple
from .sm120_block_split_sass import BLOCK_SPLIT_SASS_MAX_K
from .sm120_glue_sass import GLUE_MAX_H
from .sm120_runtime import (
    BLOCK_SPLIT_TILED_MAX_M,
    TILED_BLOCK_SPLIT,
    block_split_gemv_bf16,
    block_split_tiled_bf16,
    block_split_tiled_shape_supported,
    block_split_wire_packet_bytes,
    dual_p2p_ar_norm_post_ffn_bf16,
    dual_p2p_ar_norm_post_ffn_spin_bf16,
    fused_add_rmsnorm_bf16,
    fwht64_antithetic_pack_bf16,
    is_sm120_cuda_device,
    moe_nvfp4_geglu_bf16,
    p2p_peer_reduce,
    post_ffn_fused_chain_bf16,
    preload_sm120_kernels,
    recurrent_carry_step_bf16_i8,
    select_block_split_tc_profile,
    skinny_gemv_bf16,
    tp2_group_dual_p2p_ar_norm_post_ffn_bf16,
    tp2_p2p_ar_rmsnorm_bf16,
    tp2_p2p_ar_rmsnorm_monotonic_spin_bf16,
    tp2_p2p_ar_rmsnorm_spin_bf16,
    valid_block_split_softcap,
    wcodec_blk64_linear,
)

# Canonical factorized draft opcodes (dynamic lookup avoids merge races)
MG_OP_LINEAR_DW: int = int(getattr(_numerics_ir, "MG_OP_LINEAR_DW", 30))
MG_OP_ZERO_F32: int = int(getattr(_numerics_ir, "MG_OP_ZERO_F32", 42))
MG_OP_DRAFT_GATHER_GQA_FWD: int = int(
    getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_FWD", 115)
)
MG_OP_DRAFT_GATHER_GQA_BWD: int = int(
    getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD", 116)
)
MG_OP_LM_HEAD_TOPK_CE_BWD: int = int(
    getattr(_numerics_ir, "MG_OP_LM_HEAD_TOPK_CE_BWD", 117)
)
MG_OP_DRAFT_GATHER_GQA_BWD_CTX: int = int(
    getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", 118)
)
MG_OP_OPT_ADAMW: int = int(getattr(_numerics_ir, "MG_OP_OPT_ADAMW", 119))
MG_OP_OPT_MUON_NS: int = int(getattr(_numerics_ir, "MG_OP_OPT_MUON_NS", 125))

# SM120-private IR op kinds (non-colliding with native mesh-graph.h opcodes 1..999)
SM120_OP_FUSED_ADD_RMS_NORM = 1001
SM120_OP_SKINNY_GEMV_BF16 = 1002
SM120_OP_P2P_AR_ADD_RMS_NORM = 1003
SM120_OP_OPAQUE_USE = 1004
SM120_OP_BLOCK_SPLIT_GEMV = 1005
SM120_OP_DUAL_P2P_AR_NORM_POST_FFN = 1006
SM120_OP_POST_FFN_CHAIN = 1007
SM120_OP_BLOCK_SPLIT_TILED = 1008


class UnsupportedSm120OpError(RuntimeError):
    """Raised at compile time when SM120 fail-closed lowering rejects a candidate op."""


class LoweringTarget(str, Enum):
    """Roofline/shape-driven lowering target selected per MeshIRGraph node."""

    SM120_LITERAL_SASS = "sm120_literal_sass"
    CUSTOM_CUDA = "custom_cuda"
    SM120_CERTIFIED_TC_CUDA = "sm120_certified_tc_cuda"
    REJECTED = "rejected"


_SM120_LOWERABLE_CANDIDATE_KINDS: frozenset[int] = frozenset({
    SM120_OP_FUSED_ADD_RMS_NORM,
    SM120_OP_P2P_AR_ADD_RMS_NORM,
    MG_OP_DUAL_CROSSING_NORM,
    SM120_OP_DUAL_P2P_AR_NORM_POST_FFN,
    SM120_OP_POST_FFN_CHAIN,
    SM120_OP_SKINNY_GEMV_BF16,
    SM120_OP_BLOCK_SPLIT_GEMV,
    SM120_OP_BLOCK_SPLIT_TILED,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_DRAFT_GATHER_GQA_BWD,
    MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
    MG_OP_LM_HEAD_TOPK_CE_BWD,
    MG_OP_OPT_ADAMW,
    MG_OP_OPT_MUON_NS,
})


@dataclass(frozen=True)
class SasserCompileConfig:
    """Explicit, immutable compile configuration (zero os.environ side channels)."""

    enable_fused_add_rmsnorm: bool = True
    enable_skinny_gemv: bool = True
    enable_tp2_p2p_ar_rmsnorm: bool = True
    enable_block_split_gemv: bool = True
    enable_dual_p2p_post_ffn: bool = True
    enable_post_ffn_chain: bool = True
    enable_parallel_branch_overlap: bool = False
    enable_recurrent_carry: bool = True
    enable_auto_residual_carry: bool = False
    enable_wcodec_blk64: bool = True
    enable_sm120_draft_kernels: bool = True
    max_skinny_gemv_m: int = 4
    min_skinny_gemv_k: int = 64
    max_skinny_gemv_n: int = 16384
    allow_symbolic_batch: bool = True
    require_sm120_device: bool = False
    preload_kernels: bool = False
    strict_fail_closed: bool = True
    node_arch: Any = RTX_5090_NODE
    registry: tuple[AS5KernelSpec, ...] = SM120_RTX5090_REGISTRY
    max_block_split_tiled_m: int = BLOCK_SPLIT_TILED_MAX_M

    @property
    def fail_closed(self) -> bool:
        return self.strict_fail_closed

    def __post_init__(self) -> None:
        if not self.registry:
            raise ValueError("SasserCompileConfig.registry must be non-empty")
        if not any(s.codec == StorageCodec.BF16 for s in self.registry):
            raise ValueError("SasserCompileConfig.registry must include a StorageCodec.BF16 entry")
        if not self.enable_block_split_gemv:
            raise ValueError("enable_block_split_gemv=False is forbidden: every op must use optimal BlockSplit composed dtypes")
        if not 0 <= self.max_block_split_tiled_m <= BLOCK_SPLIT_TILED_MAX_M:
            raise ValueError("max_block_split_tiled_m must be between 0 and 16")


@dataclass
class ArenaSlotPlan:
    """Static partial-order interference arena coloring result for transient IRValues."""

    value_to_slot: dict[str, int] = field(default_factory=dict)
    slot_sizes: list[int] = field(default_factory=list)
    raw_transient_bytes: int = 0
    aliased_arena_bytes: int = 0
    escaped_values: tuple[str, ...] = ()
    workspace_plan: ScopedWorkspacePlan | None = None
    page_table_plan: UnifiedPageTablePlan | None = None


@dataclass
class SasserLoweringReport:
    """Structured telemetry returned by SM120 FX lowering."""

    fx_nodes_before: int
    fx_nodes_after: int
    ir_nodes: int
    matched_add_rmsnorm: int = 0
    matched_skinny_gemv: int = 0
    matched_p2p_ar_rmsnorm: int = 0
    matched_block_split_gemv: int = 0
    matched_dual_p2p_post_ffn: int = 0
    matched_post_ffn_chain: int = 0
    cancelled_redundant_ops: int = 0
    pass_log: tuple[str, ...] = ()
    arena_plan: ArenaSlotPlan = field(default_factory=ArenaSlotPlan)
    workspace_scope_id: str | None = None
    certificates: tuple[LoweringCertificate, ...] = ()
    matched_block_split_tiled: int = 0
    matched_parallel_branch_overlap: int = 0
    matched_recurrent_carry: int = 0
    matched_fwht_pack: int = 0
    matched_wcodec_blk64: int = 0
    matched_kv_ops: int = 0
    matched_moe_ops: int = 0
    matched_wire_ops: int = 0
    matched_draft_ops: int = 0
    rejected_ops: int = 0
    rejected_reasons: tuple[str, ...] = ()
    tile_algebra_summary: dict[str, Any] = field(default_factory=dict)
    collective_stream_summary: dict[str, Any] = field(default_factory=dict)
    recurrent_codec_certificate: dict[str, Any] = field(default_factory=dict)
    hoisted_fwht_ops: int = 0

    @property
    def total_matches(self) -> int:
        return (
            self.matched_add_rmsnorm
            + self.matched_skinny_gemv
            + self.matched_p2p_ar_rmsnorm
            + self.matched_block_split_gemv
            + self.matched_block_split_tiled
            + self.matched_dual_p2p_post_ffn
            + self.matched_post_ffn_chain
            + self.matched_parallel_branch_overlap
            + self.matched_recurrent_carry
            + self.matched_fwht_pack
            + self.matched_wcodec_blk64
            + self.matched_kv_ops
            + self.matched_moe_ops
            + self.matched_wire_ops
            + self.matched_draft_ops
        )


# Exact functional overload whitelists (NEVER match .out / .maybe_inplace / in-place ops!)
_FUNCTIONAL_ADD_TARGETS = frozenset({
    "aten::add.Tensor",
    "aten::add",
    "torch.add",
    "operator.add",
})
_FUNCTIONAL_MUL_TARGETS = frozenset({
    "aten::mul.Tensor",
    "aten::mul",
    "torch.mul",
    "operator.mul",
})
_FUNCTIONAL_RMS_NORM_TARGETS = frozenset({
    "vllm_ir::rms_norm.default",
    "vllm_ir::rms_norm",
    "mesh::rms_norm.default",
    "mesh::rms_norm",
})
_FUNCTIONAL_FUSED_ADD_RMS_NORM_TARGETS = frozenset({
    "vllm_ir::fused_add_rms_norm.default",
    "vllm_ir::fused_add_rms_norm",
})
_FUNCTIONAL_LINEAR_TARGETS = frozenset({
    "aten::linear.default",
    "aten::linear",
    "torch._C._nn.linear",
    "linear",
})
_FUNCTIONAL_MM_TARGETS = frozenset({
    "aten::mm.default",
    "aten::mm",
    "aten::matmul.default",
    "aten::matmul",
})
_EXPLICIT_P2P_REDUCE_TARGETS = frozenset({
    "vllm_sasser::p2p_peer_reduce.default",
    "vllm_sasser::p2p_peer_reduce",
})
_VLLM_ALLREDUCE_TARGETS = frozenset({
    "vllm::all_reduce.default",
    "vllm::all_reduce",
})
_BLOCK_SPLIT_LINEAR_TARGETS = frozenset({
    "sm120::block_split_linear.default",
    "sm120::block_split_linear",
})
_PARALLEL_FORK_TARGETS = frozenset({
    "vllm::launch_parallel_branch.default",
    "vllm::launch_parallel_branch",
    "mesh::parallel_fork.default",
    "mesh::parallel_fork",
})
_PARALLEL_JOIN_TARGETS = frozenset({
    "vllm::join_parallel_branch.default",
    "vllm::join_parallel_branch",
    "mesh::parallel_join.default",
    "mesh::parallel_join",
})
_DRAFT_GATHER_GQA_FWD_TARGETS = frozenset({
    "mesh::draft_gather_gqa_fwd.default",
    "mesh::draft_gather_gqa_fwd",
    "vllm_sasser::draft_gather_gqa_fwd.default",
    "vllm_sasser::draft_gather_gqa_fwd",
})
_DRAFT_GATHER_GQA_BWD_TARGETS = frozenset({
    "mesh::draft_gather_gqa_bwd.default",
    "mesh::draft_gather_gqa_bwd",
    "vllm_sasser::draft_gather_gqa_bwd.default",
    "vllm_sasser::draft_gather_gqa_bwd",
})
_DRAFT_GATHER_GQA_BWD_CTX_TARGETS = frozenset({
    "mesh::draft_gather_gqa_bwd_ctx.default",
    "mesh::draft_gather_gqa_bwd_ctx",
    "vllm_sasser::draft_gather_gqa_bwd_ctx.default",
    "vllm_sasser::draft_gather_gqa_bwd_ctx",
})
_LM_HEAD_TOPK_CE_BWD_TARGETS = frozenset({
    "mesh::lm_head_topk_ce_bwd.default",
    "mesh::lm_head_topk_ce_bwd",
    "vllm_sasser::lm_head_topk_ce_bwd.default",
    "vllm_sasser::lm_head_topk_ce_bwd",
})
_OPT_ADAMW_TARGETS = frozenset({
    "mesh::opt_adamw_step.default",
    "mesh::opt_adamw_step",
    "vllm_sasser::opt_adamw_step.default",
    "vllm_sasser::opt_adamw_step",
})
_OPT_MUON_NS_TARGETS = frozenset({
    "mesh::opt_muon_ns_step.default",
    "mesh::opt_muon_ns_step",
    "vllm_sasser::opt_muon_ns_step.default",
    "vllm_sasser::opt_muon_ns_step",
})


def _torch_to_mg_dtype(dt: torch.dtype | None) -> int:
    if dt == torch.bfloat16:
        return MG_DTYPE_BF16
    if dt == torch.float16:  # mesh-dtype-allow: metadata classifier for fail-closed rejection
        return MG_DTYPE_F16
    if dt == torch.float32:
        return MG_DTYPE_F32
    if dt in (torch.int32, torch.int64):
        return MG_DTYPE_I32
    return MG_DTYPE_U32


def _target_name(target: Any) -> str:
    if target is operator.add:
        return "operator.add"
    if target is operator.mul:
        return "operator.mul"
    if target is torch.add:
        return "torch.add"
    if target is torch.mul:
        return "torch.mul"
    if target is torch.nn.functional.linear:
        return "aten::linear.default"
    if isinstance(target, str):
        return target
    if hasattr(target, "name"):
        try:
            return str(target.name())
        except TypeError:
            pass
    if hasattr(target, "_qualified_op_name"):
        return str(target._qualified_op_name)
    return getattr(target, "__qualname__", str(target))


def _is_exact_target(node: fx.Node, allowed: frozenset[str]) -> bool:
    return node.op == "call_function" and _target_name(node.target) in allowed


def _is_potentially_mutating(node: fx.Node) -> bool:
    """Conservatively detect FX ops that mutate inputs or alias storage."""
    if node.op == "call_method":
        return str(node.target).endswith("_")
    if node.op != "call_function":
        return False
    schema = getattr(node.target, "_schema", None)
    if schema is not None:
        return bool(schema.is_mutable)
    tn = _target_name(node.target)
    base = tn.split(".")[0]
    return base.endswith("_") or ".out" in tn or "inplace" in tn


def _node_meta_info(
    node: fx.Node,
) -> tuple[tuple[int, ...] | None, torch.dtype | None, torch.device | None]:
    """Extract concrete integer shape, dtype, and device safely without specializing SymInts."""
    dims_sym, dt, dev, _ = _node_meta_info_sym(node)
    if dims_sym is None or any(d is None for d in dims_sym):
        return None, dt, dev
    return tuple(int(d) for d in dims_sym if d is not None), dt, dev


def _node_meta_info_sym(
    node: fx.Node,
) -> tuple[
    tuple[int | None, ...] | None,
    torch.dtype | None,
    torch.device | None,
    tuple[Any, ...] | None,
]:
    """Extract shape preserving concrete ints while marking SymInts as None."""
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        raw = tuple(val.shape)
        dims = tuple(
            int(s) if (isinstance(s, int) and not isinstance(s, bool)) else None
            for s in raw
        )
        return dims, val.dtype, val.device, raw
    tm = node.meta.get("tensor_meta")
    if tm is not None and hasattr(tm, "shape"):
        raw = tuple(tm.shape)
        dims = tuple(
            int(s) if (isinstance(s, int) and not isinstance(s, bool)) else None
            for s in raw
        )
        return dims, getattr(tm, "dtype", None), getattr(tm, "device", None), raw
    return None, None, None, None


def _leading_m_from_dims(dims: tuple[int | None, ...]) -> int:
    """Return concrete leading rows M, or -1 if any leading dim is symbolic."""
    if len(dims) <= 1:
        return 1
    lead = dims[:-1]
    if any(d is None for d in lead):
        return -1
    return math.prod(int(d) for d in lead if d is not None)


def verify_block_split_wire_basis(
    upstream: OrthoBasis,
    expected: OrthoBasis,
    *,
    permutation: tuple[int, ...],
    upstream_shard: ShardSpec,
    block_split_shard: ShardSpec,
    tier_start: int = 0,
    tier_size: int | None = None,
) -> bool:
    """Prove that the tier is the same ordered slice of complete wire H64 blocks."""
    k = len(permutation)
    size = k if tier_size is None else tier_size
    shard = block_split_shard
    end = tier_start + size
    return (
        upstream == expected
        and expected.is_hadamard
        and expected.axis == -1
        and expected.block_size == 64
        and upstream_shard == shard
        and shard.axis == -1
        and 0 <= shard.tp_rank < shard.tp_size
        and 0 <= shard.ep_rank < shard.ep_size
        and shard.local_start >= 0
        and shard.local_count == k
        and 0 <= tier_start < end <= k
        and size % 64 == 0
        and (shard.local_start + tier_start - expected.block_origin) % 64 == 0
        and set(permutation) == set(range(k))
        and permutation[tier_start:end] == tuple(range(tier_start, end))
    )


@dataclass(frozen=True)
class BlockSplitWireInput:
    """Typed producer packet for the consumer's mid interval in its logical shard."""

    packet: fx.Node
    codec_id: int
    basis: OrthoBasis
    shard: ShardSpec
    tier_start: int
    tier_size: int


def _block_split_wire_input(
    node: fx.Node, x: fx.Node, m: int, k: int, k_fp4: int, k_mid: int
) -> BlockSplitWireInput | None:
    wire = node.meta.get("block_split_wire")
    shard = x.meta.get("shard")
    perm_node = node.args[1]
    assert isinstance(perm_node, fx.Node)
    indices = perm_node.meta.get("block_split_perm_indices")
    if (
        not isinstance(wire, BlockSplitWireInput)
        or wire.codec_id not in (1, 2, 3)
        or (wire.tier_start, wire.tier_size) != (k_fp4, k_mid)
        or not isinstance(shard, ShardSpec)
        or not isinstance(indices, tuple)
        or len(indices) != k
        or wire.packet not in node.graph.nodes
        or node <= wire.packet
        or not verify_block_split_wire_basis(
            wire.basis,
            RAD_FWHT64_BASIS,
            permutation=indices,
            upstream_shard=wire.shard,
            block_split_shard=shard,
            tier_start=k_fp4,
            tier_size=k_mid,
        )
    ):
        return None
    shape, dtype, device = _node_meta_info(wire.packet)
    _, _, x_device = _node_meta_info(x)
    if (
        shape is None
        or dtype != torch.uint8
        or device != x_device
        or math.prod(shape) != m * block_split_wire_packet_bytes(k_mid, wire.codec_id)
    ):
        return None
    return wire


def _block_split_tiled_fx_buffers_ok(
    args: list[fx.Node], k_fp4: int, k_mid: int, k_hp: int, mid_codec_id: int
) -> bool:
    dtypes: dict[int, tuple[torch.dtype, ...]] = {
        0: (torch.bfloat16,),
        1: (torch.int32,),
        10: (torch.bfloat16,),
    }
    if k_fp4:
        dtypes.update(
            {
                2: (torch.uint8,),
                3: (torch.uint8, torch.float8_e4m3fn),
                4: (torch.float32,),
            }
        )
    if k_mid:
        if mid_codec_id == -1:
            dtypes.update({5: (torch.float8_e4m3fn,), 6: (torch.float32,)})
        elif mid_codec_id >= 0:
            dtypes.update({7: (torch.uint8,), 8: (torch.float16,)})  # mesh-dtype-allow: ScaleFmt.BLK64_FP16 scale trailer
    if k_hp:
        dtypes[9] = (torch.bfloat16,)
    for i, supported in dtypes.items():
        arg = args[i]
        shape, dtype, _ = _node_meta_info(arg)
        val = arg.meta.get("val")
        if i == 10 and shape is not None and math.prod(shape) == 0:
            continue
        if (dtype is not None and dtype not in supported) or (
            isinstance(val, torch.Tensor) and not val.is_contiguous()
        ):
            return False
    return True


def _shapes_structurally_equal(
    raw_a: tuple[Any, ...] | None, raw_b: tuple[Any, ...] | None
) -> bool:
    if raw_a is None or raw_b is None or len(raw_a) != len(raw_b):
        return False
    for a, b in zip(raw_a, raw_b):
        if a is b:
            continue
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                return False
        elif str(a) != str(b):
            return False
    return True


def _shape_nbytes(shape: tuple[int, ...] | None, dt: torch.dtype | None) -> int:
    if not shape or any(s < 0 for s in shape):
        return 0
    itemsize = dt.itemsize if dt is not None else 2
    return math.prod(shape) * itemsize


def _extract_2d_transpose_source(node: fx.Node) -> fx.Node | None:
    """Return underlying 2D matrix W iff ``node`` is an exact 2D transpose of W."""
    if node.op != "call_function":
        return None
    tn = _target_name(node.target)
    if tn in ("aten::t.default", "aten::t") and len(node.args) == 1:
        src = node.args[0]
        if isinstance(src, fx.Node):
            sh, _, _ = _node_meta_info(src)
            if sh is not None and len(sh) == 2:
                return src
        return None
    if tn in ("aten::transpose.int", "aten::transpose") and len(node.args) >= 3:
        src, d0, d1 = node.args[0], node.args[1], node.args[2]
        if (
            isinstance(src, fx.Node)
            and isinstance(d0, int)
            and isinstance(d1, int)
        ):
            sh, _, _ = _node_meta_info(src)
            if sh is not None and len(sh) == 2:
                nd0 = d0 if d0 >= 0 else d0 + 2
                nd1 = d1 if d1 >= 0 else d1 + 2
                if {nd0, nd1} == {0, 1}:
                    return src
    if tn in ("aten::permute.default", "aten::permute") and len(node.args) >= 2:
        src, pdims = node.args[0], node.args[1]
        if isinstance(src, fx.Node) and isinstance(pdims, (list, tuple)) and len(pdims) == 2:
            d_a, d_b = pdims[0], pdims[1]
            if isinstance(d_a, int) and isinstance(d_b, int):
                sh, _, _ = _node_meta_info(src)
                if sh is not None and len(sh) == 2:
                    nd0 = d_a if d_a >= 0 else d_a + 2
                    nd1 = d_b if d_b >= 0 else d_b + 2
                    if (nd0, nd1) == (1, 0):
                        return src
    return None


def _extract_const_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if math.isfinite(f):
            return f
    return None


def _collect_fx_node_inputs(obj: Any, out: list[str]) -> None:
    if isinstance(obj, fx.Node):
        out.append(obj.name)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            _collect_fx_node_inputs(x, out)
    elif isinstance(obj, dict):
        for x in obj.values():
            _collect_fx_node_inputs(x, out)


def _resolve_fx_comm_group(
    fx_node: fx.Node, group_name: str
) -> tuple[tuple[int, ...], int | None]:
    """Resolve communicator ranks and live group object identity for an AllReduce node."""
    meta_ranks = fx_node.meta.get("group_ranks", fx_node.meta.get("comm_ranks"))
    ranks: tuple[int, ...] = (
        tuple(int(r) for r in meta_ranks) if meta_ranks is not None else ()
    )
    inst_id: int | None = None
    if group_name:
        try:
            from vllm.distributed import parallel_state as _ps

            gref = _ps._groups.get(group_name)
            grp = gref() if gref is not None else None
            if grp is not None:
                inst_id = id(grp)
                if not ranks:
                    raw_r = getattr(grp, "ranks", ())
                    ranks = tuple(int(r) for r in raw_r)
        except Exception:
            pass
    return ranks, inst_id


def _trace_branch_nodes(
    start_val: str, prod_in_region: dict[str, int], nodes: list[IRNode]
) -> set[int]:
    seen: set[int] = set()
    stack: list[int] = []
    start_idx = prod_in_region.get(start_val)
    if start_idx is not None:
        stack.append(start_idx)
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for inp in nodes[cur].inputs:
            if inp is None:
                continue
            p_idx = prod_in_region.get(inp)
            if p_idx is not None and p_idx not in seen:
                stack.append(p_idx)
    return seen


def _assign_fork_branch_ids(graph: MeshIRGraph) -> None:
    """Propagate disjoint branch_id={1,2} inside unlabelled FORK..JOIN pairs."""
    fork_pairs, enclosing_fork = graph._fork_structure()
    for f_idx, j_idx, reg_id in fork_pairs:
        j_node = graph.nodes[j_idx]
        if len(j_node.inputs) != 2:
            continue
        in1, in2 = j_node.inputs[0], j_node.inputs[1]
        if in1 is None or in2 is None:
            continue
        prod_in_region: dict[str, int] = {}
        for k in range(f_idx + 1, j_idx):
            for out_nm in graph.nodes[k].outputs:
                if out_nm is not None:
                    prod_in_region[out_nm] = k

        b1 = _trace_branch_nodes(in1, prod_in_region, graph.nodes)
        b2 = _trace_branch_nodes(in2, prod_in_region, graph.nodes)
        for k in range(f_idx + 1, j_idx):
            if enclosing_fork.get(k) != f_idx:
                continue
            node = graph.nodes[k]
            if node.branch_id != 0:
                continue
            if k in b1 and k not in b2:
                node.branch_id = 1
                if node.region_id == 0 and reg_id != 0:
                    node.region_id = reg_id
            elif k in b2 and k not in b1:
                node.branch_id = 2
                if node.region_id == 0 and reg_id != 0:
                    node.region_id = reg_id


# ---- Direct FX Graph -> MeshIRGraph Lifter ----


def _decode_desc_sm120(codec_id: int, depth_idx: int = 0):
    from .codec_algebra import CodecDescriptor

    return CodecDescriptor.from_legacy(int(codec_id), depth_idx=int(depth_idx) & 63)


def lift_fx_to_mesh_ir(graph: fx.Graph) -> tuple[MeshIRGraph, dict[str, fx.Node]]:
    """Lift a PyTorch FX Graph directly into ``MeshIRGraph`` without PyTorch Inductor."""
    values: dict[str, IRValue] = {}
    nodes: list[IRNode] = []
    fx_map: dict[str, fx.Node] = {}
    fork_region_stack: list[int] = []
    next_region_id = 1

    for fx_node in graph.nodes:
        fx_map[fx_node.name] = fx_node
        shape, dt, dev = _node_meta_info(fx_node)
        mg_dt = _torch_to_mg_dtype(dt)
        nbytes = _shape_nbytes(shape, dt)
        cur_region = fork_region_stack[-1] if fork_region_stack else 0
        cur_branch = int(fx_node.meta.get("branch_id", 0))

        if fx_node.op in ("placeholder", "get_attr"):
            is_weight = fx_node.op == "get_attr" or "weight" in fx_node.name
            values[fx_node.name] = IRValue(
                name=fx_node.name,
                shape=shape or (),
                mg_dtype=mg_dt,
                nbytes=nbytes,
                buf_kind=MG_BUF_WEIGHT if is_weight else MG_BUF_ARENA,
                is_persistent=True,
                domain=DataDomain.WEIGHT if is_weight else DataDomain.RESIDUAL_ACT,
                storage_codec=StorageCodec.BF16,
            )
            continue

        if fx_node.op == "output":
            # Record graph outputs as persistent escapes for accurate arena liveness!
            esc: list[str] = []
            _collect_fx_node_inputs(fx_node.args, esc)
            for nm in esc:
                if nm in values:
                    values[nm].is_persistent = True
            nodes.append(
                IRNode(
                    kind=SM120_OP_OPAQUE_USE,
                    mg_dtype=MG_DTYPE_U32,
                    inputs=list(esc),
                    outputs=[],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "is_graph_output": True},
                )
            )
            continue

        values[fx_node.name] = IRValue(
            name=fx_node.name,
            shape=shape or (),
            mg_dtype=mg_dt,
            nbytes=nbytes,
            buf_kind=MG_BUF_TRANSIENT,
            is_persistent=False,
            domain=DataDomain.RESIDUAL_ACT,
            storage_codec=StorageCodec.BF16,
        )

        if fx_node.op != "call_function":
            raw_inps: list[str] = []
            _collect_fx_node_inputs(fx_node.args, raw_inps)
            _collect_fx_node_inputs(fx_node.kwargs, raw_inps)
            nodes.append(
                IRNode(
                    kind=SM120_OP_OPAQUE_USE,
                    mg_dtype=mg_dt,
                    inputs=list(raw_inps),
                    outputs=[fx_node.name],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name},
                )
            )
            continue

        matched = False

        # 0. Structured concurrency delimiters (parallel branch fork / join)
        if _is_exact_target(fx_node, _PARALLEL_FORK_TARGETS):
            reg_id = int(fx_node.meta.get("region_id", 0)) or next_region_id
            next_region_id = max(next_region_id + 1, reg_id + 1)
            fork_region_stack.append(reg_id)
            fork_inps: list[str] = []
            _collect_fx_node_inputs(fx_node.args, fork_inps)
            _collect_fx_node_inputs(fx_node.kwargs, fork_inps)
            nodes.append(
                IRNode(
                    kind=MG_OP_PARALLEL_FORK,
                    mg_dtype=mg_dt,
                    inputs=list(fork_inps),
                    outputs=[fx_node.name],
                    region_id=reg_id,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "op_name": _target_name(fx_node.target),
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _PARALLEL_JOIN_TARGETS):
            reg_id = fork_region_stack.pop() if fork_region_stack else int(
                fx_node.meta.get("region_id", 0)
            )
            join_inps: list[str] = []
            _collect_fx_node_inputs(fx_node.args, join_inps)
            _collect_fx_node_inputs(fx_node.kwargs, join_inps)
            nodes.append(
                IRNode(
                    kind=MG_OP_PARALLEL_JOIN,
                    mg_dtype=mg_dt,
                    inputs=list(join_inps),
                    outputs=[fx_node.name],
                    region_id=reg_id,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "op_name": _target_name(fx_node.target),
                    },
                )
            )
            matched = True

        # 1. Exact functional elementwise add (alpha == 1, structurally equal shapes, same device)
        elif _is_exact_target(fx_node, _FUNCTIONAL_ADD_TARGETS):
            alpha = fx_node.kwargs.get("alpha", 1)
            if (
                alpha == 1
                and len(fx_node.args) == 2
                and isinstance(fx_node.args[0], fx.Node)
                and isinstance(fx_node.args[1], fx.Node)
            ):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                s0, dt0, dev0, r0 = _node_meta_info_sym(a0)
                s1, dt1, dev1, r1 = _node_meta_info_sym(a1)
                if (
                    s0 is not None
                    and _shapes_structurally_equal(r0, r1)
                    and dt0 == dt1
                    and dev0 == dev1
                ):
                    nodes.append(
                        IRNode(
                            kind=MG_OP_ELEMENTWISE,
                            mg_dtype=_torch_to_mg_dtype(dt0),
                            inputs=[a0.name, a1.name],
                            outputs=[fx_node.name],
                            u=[math.prod(shape) if shape else 0, MG_EW_ADD, 0, 0, 0, 0, 0, 0],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={
                                "fx_node": fx_node.name,
                                "torch_dtype": dt0,
                                "device": dev0,
                                "shape": s0,
                            },
                        )
                    )
                    matched = True

        # 1b. Exact functional elementwise mul / scalar mul (layer_scalar / scaling)
        elif _is_exact_target(fx_node, _FUNCTIONAL_MUL_TARGETS):
            if len(fx_node.args) == 2 and not fx_node.kwargs:
                raw0, raw1 = fx_node.args[0], fx_node.args[1]
                const1 = _extract_const_float(raw1)
                const0 = _extract_const_float(raw0)
                if isinstance(raw0, fx.Node) and isinstance(raw1, fx.Node):
                    s0, dt0, dev0, r0 = _node_meta_info_sym(raw0)
                    s1, dt1, dev1, r1 = _node_meta_info_sym(raw1)
                    if s0 is not None and s1 is not None and dev0 == dev1:
                        same_shape = _shapes_structurally_equal(r0, r1) and dt0 == dt1
                        s1_scalar = all(d == 1 for d in s1) and dt1 in (
                            torch.bfloat16,
                            torch.float32,
                        )
                        s0_scalar = all(d == 1 for d in s0) and dt0 in (
                            torch.bfloat16,
                            torch.float32,
                        )
                        if same_shape or s1_scalar or s0_scalar:
                            x_nd, sc_nd = (raw1, raw0) if (s0_scalar and not s1_scalar) else (raw0, raw1)
                            out_dt = dt or (dt1 if (s0_scalar and not s1_scalar) else dt0)
                            nodes.append(
                                IRNode(
                                    kind=MG_OP_ELEMENTWISE,
                                    mg_dtype=_torch_to_mg_dtype(out_dt),
                                    inputs=[x_nd.name, sc_nd.name],
                                    outputs=[fx_node.name],
                                    u=[math.prod(shape) if shape else 0, MG_EW_MUL, 0, 0, 0, 0, 0, 0],
                                    region_id=cur_region,
                                    branch_id=cur_branch,
                                    attrs={
                                        "fx_node": fx_node.name,
                                        "torch_dtype": out_dt,
                                        "device": dev0,
                                        "shape": shape or s0,
                                        "is_scalar_broadcast": bool(
                                            (s1_scalar or s0_scalar) and not same_shape
                                        ),
                                    },
                                )
                            )
                            matched = True
                elif isinstance(raw0, fx.Node) and const1 is not None:
                    s0, dt0, dev0, _ = _node_meta_info_sym(raw0)
                    if s0 is not None:
                        nodes.append(
                            IRNode(
                                kind=MG_OP_ELEMENTWISE,
                                mg_dtype=_torch_to_mg_dtype(dt or dt0),
                                inputs=[raw0.name],
                                outputs=[fx_node.name],
                                u=[0, MG_EW_SCALE, 0, 0, 0, 0, 0, 0],
                                f=[const1, 0.0, 0.0, 0.0],
                                region_id=cur_region,
                                branch_id=cur_branch,
                                attrs={
                                    "fx_node": fx_node.name,
                                    "torch_dtype": dt or dt0,
                                    "device": dev0,
                                    "shape": s0,
                                },
                            )
                        )
                        matched = True
                elif isinstance(raw1, fx.Node) and const0 is not None:
                    s1, dt1, dev1, _ = _node_meta_info_sym(raw1)
                    if s1 is not None:
                        nodes.append(
                            IRNode(
                                kind=MG_OP_ELEMENTWISE,
                                mg_dtype=_torch_to_mg_dtype(dt or dt1),
                                inputs=[raw1.name],
                                outputs=[fx_node.name],
                                u=[0, MG_EW_SCALE, 0, 0, 0, 0, 0, 0],
                                f=[const0, 0.0, 0.0, 0.0],
                                region_id=cur_region,
                                branch_id=cur_branch,
                                attrs={
                                    "fx_node": fx_node.name,
                                    "torch_dtype": dt or dt1,
                                    "device": dev1,
                                    "shape": s1,
                                },
                            )
                        )
                        matched = True

        # 2. Exact functional RMSNorm (variance_size is None, constant eps, concrete 1D weight)
        elif _is_exact_target(fx_node, _FUNCTIONAL_RMS_NORM_TARGETS):
            var_sz = fx_node.kwargs.get("variance_size")
            if len(fx_node.args) >= 4:
                var_sz = fx_node.args[3]
            if var_sz is None and len(fx_node.args) >= 2:
                x_arg = fx_node.args[0]
                w_arg = fx_node.args[1]
                eps_raw = (
                    fx_node.args[2]
                    if len(fx_node.args) >= 3
                    else fx_node.kwargs.get("epsilon", fx_node.kwargs.get("eps", 1e-6))
                )
                eps = _extract_const_float(eps_raw)
                if (
                    eps is not None
                    and isinstance(x_arg, fx.Node)
                    and isinstance(w_arg, fx.Node)
                ):
                    x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                    w_sh, w_dt, w_dev = _node_meta_info(w_arg)
                    if (
                        x_sh is not None
                        and w_sh is not None
                        and len(x_sh) >= 1
                        and x_sh[-1] is not None
                        and len(w_sh) == 1
                        and w_sh[0] == x_sh[-1]
                        and x_dt == w_dt
                        and x_dev == w_dev
                    ):
                        h = int(x_sh[-1])
                        m = _leading_m_from_dims(x_sh)
                        nodes.append(
                            IRNode(
                                kind=MG_OP_RMS_NORM,
                                mg_dtype=_torch_to_mg_dtype(x_dt),
                                inputs=[x_arg.name, None, w_arg.name],
                                outputs=[fx_node.name],
                                u=[m, h, 0, 0, 0, 0, 0, 0],
                                f=[eps, 0.0, 0.0, 0.0],
                                region_id=cur_region,
                                branch_id=cur_branch,
                                attrs={
                                    "fx_node": fx_node.name,
                                    "torch_dtype": x_dt,
                                    "device": x_dev,
                                    "shape": x_sh,
                                },
                            )
                        )
                        matched = True

        # 3. Exact functional vllm_ir::fused_add_rms_norm (never .maybe_inplace!)
        elif _is_exact_target(fx_node, _FUNCTIONAL_FUSED_ADD_RMS_NORM_TARGETS):
            var_sz = fx_node.kwargs.get("variance_size")
            if len(fx_node.args) >= 5:
                var_sz = fx_node.args[4]
            if var_sz is None and len(fx_node.args) >= 3:
                x_arg, res_arg, w_arg = fx_node.args[0], fx_node.args[1], fx_node.args[2]
                eps_raw = (
                    fx_node.args[3]
                    if len(fx_node.args) >= 4
                    else fx_node.kwargs.get("epsilon", fx_node.kwargs.get("eps", 1e-6))
                )
                eps = _extract_const_float(eps_raw)
                if (
                    eps is not None
                    and isinstance(x_arg, fx.Node)
                    and isinstance(res_arg, fx.Node)
                    and isinstance(w_arg, fx.Node)
                ):
                    x_sh, x_dt, x_dev, x_raw = _node_meta_info_sym(x_arg)
                    r_sh, r_dt, r_dev, r_raw = _node_meta_info_sym(res_arg)
                    w_sh, w_dt, w_dev = _node_meta_info(w_arg)
                    if (
                        x_sh is not None
                        and _shapes_structurally_equal(x_raw, r_raw)
                        and w_sh is not None
                        and len(x_sh) >= 1
                        and x_sh[-1] is not None
                        and len(w_sh) == 1
                        and w_sh[0] == x_sh[-1]
                        and x_dt == r_dt == w_dt
                        and x_dev == r_dev == w_dev
                    ):
                        h = int(x_sh[-1])
                        m = _leading_m_from_dims(x_sh)
                        nodes.append(
                            IRNode(
                                kind=SM120_OP_FUSED_ADD_RMS_NORM,
                                mg_dtype=_torch_to_mg_dtype(x_dt),
                                inputs=[x_arg.name, res_arg.name, w_arg.name],
                                outputs=[fx_node.name],
                                u=[m, h, 0, 0, 0, 0, 0, 0],
                                f=[eps, 0.0, 0.0, 0.0],
                                region_id=cur_region,
                                branch_id=cur_branch,
                                attrs={
                                    "fx_node": fx_node.name,
                                    "torch_dtype": x_dt,
                                    "device": x_dev,
                                    "shape": x_sh,
                                    "already_fused_ir": True,
                                },
                            )
                        )
                        matched = True

        # 4. Exact bias-free functional linear or mm/matmul(x, transpose_2d(w))
        elif _is_exact_target(fx_node, _FUNCTIONAL_LINEAR_TARGETS | _FUNCTIONAL_MM_TARGETS):
            x_arg = fx_node.args[0] if len(fx_node.args) >= 1 else None
            w_raw = fx_node.args[1] if len(fx_node.args) >= 2 else None
            bias_pos = fx_node.args[2] if len(fx_node.args) >= 3 else None
            bias_kw = fx_node.kwargs.get("bias")
            has_bias = (bias_pos is not None) or (bias_kw is not None)
            w_arg_lin: fx.Node | None = None
            via_mm_t = False
            if not has_bias and isinstance(x_arg, fx.Node) and isinstance(w_raw, fx.Node):
                if _is_exact_target(fx_node, _FUNCTIONAL_LINEAR_TARGETS):
                    w_arg_lin = w_raw
                else:
                    w_arg_lin = _extract_2d_transpose_source(w_raw)
                    via_mm_t = w_arg_lin is not None
            if w_arg_lin is not None and isinstance(x_arg, fx.Node):
                x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                w_sh, w_dt, w_dev = _node_meta_info(w_arg_lin)
                if (
                    x_sh is not None
                    and w_sh is not None
                    and len(x_sh) >= 1
                    and x_sh[-1] is not None
                    and len(w_sh) == 2
                    and x_sh[-1] == w_sh[1]
                    and x_dt == w_dt
                    and x_dev == w_dev
                ):
                    m = _leading_m_from_dims(x_sh)
                    n_out, k_in = w_sh[0], w_sh[1]
                    nodes.append(
                        IRNode(
                            kind=MG_OP_LINEAR,
                            mg_dtype=_torch_to_mg_dtype(x_dt),
                            inputs=[x_arg.name, w_arg_lin.name],
                            outputs=[fx_node.name],
                            u=[
                                m,
                                n_out,
                                k_in,
                                int(StorageCodec.BF16),
                                int(ExecCodomain.AUTO),
                                0,
                                0,
                                0,
                            ],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={
                                "fx_node": fx_node.name,
                                "torch_dtype": x_dt,
                                "weight_dtype": w_dt,
                                "device": x_dev,
                                "via_mm_t": via_mm_t,
                            },
                        )
                    )
                    matched = True

        # 5. Explicit 2-buffer TP2 P2P peer reduce contract OR vllm::all_reduce collective
        elif _is_exact_target(fx_node, _EXPLICIT_P2P_REDUCE_TARGETS):
            if (
                len(fx_node.args) == 2
                and not fx_node.kwargs
                and isinstance(fx_node.args[0], fx.Node)
                and isinstance(fx_node.args[1], fx.Node)
            ):
                l_arg, p_arg = fx_node.args[0], fx_node.args[1]
                l_sh, l_dt, l_dev, l_raw = _node_meta_info_sym(l_arg)
                p_sh, p_dt, _p_dev, p_raw = _node_meta_info_sym(p_arg)
                if (
                    l_sh is not None
                    and _shapes_structurally_equal(l_raw, p_raw)
                    and l_dt == p_dt
                ):
                    gname = str(fx_node.meta.get("group_name", "tp"))
                    ranks, inst_id = _resolve_fx_comm_group(fx_node, gname)
                    if not ranks:
                        ranks = (0, 1)
                    nodes.append(
                        IRNode(
                            kind=MG_OP_ALLREDUCE,
                            mg_dtype=_torch_to_mg_dtype(l_dt),
                            inputs=[l_arg.name, p_arg.name],
                            outputs=[fx_node.name],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            effects=EffectSpec(
                                reads=(l_arg.name, p_arg.name),
                                writes=(fx_node.name,),
                                collective=CollectiveEffect(
                                    kind="allreduce",
                                    alg_class=ALG_C0_COMM,
                                    red_op=0,
                                    group_ranks=ranks,
                                    group_name=gname,
                                    payload_count=1,
                                    sync_mode="event",
                                ),
                            ),
                            attrs={
                                "fx_node": fx_node.name,
                                "torch_dtype": l_dt,
                                "device": l_dev,
                                "shape": l_sh,
                                "explicit_tp2_p2p": True,
                                "group_name": gname,
                                "group_ranks": ranks,
                                "instantiated_group_id": inst_id,
                            },
                        )
                    )
                    matched = True

        elif _is_exact_target(fx_node, _VLLM_ALLREDUCE_TARGETS):
            t_arg = fx_node.args[0] if len(fx_node.args) >= 1 else None
            g_arg = (
                fx_node.args[1]
                if len(fx_node.args) >= 2
                else fx_node.kwargs.get("group_name")
            )
            if isinstance(t_arg, fx.Node) and isinstance(g_arg, str) and g_arg:
                t_sh, t_dt, t_dev, _ = _node_meta_info_sym(t_arg)
                if t_sh is not None:
                    ranks, inst_id = _resolve_fx_comm_group(fx_node, g_arg)
                    nodes.append(
                        IRNode(
                            kind=MG_OP_ALLREDUCE,
                            mg_dtype=_torch_to_mg_dtype(t_dt),
                            inputs=[t_arg.name],
                            outputs=[fx_node.name],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            effects=EffectSpec(
                                reads=(t_arg.name,),
                                writes=(fx_node.name,),
                                collective=CollectiveEffect(
                                    kind="allreduce",
                                    alg_class=ALG_C0_COMM,
                                    red_op=0,
                                    group_ranks=ranks,
                                    group_name=g_arg,
                                    payload_count=1,
                                    sync_mode="group",
                                ),
                            ),
                            attrs={
                                "fx_node": fx_node.name,
                                "torch_dtype": t_dt,
                                "device": t_dev,
                                "shape": t_sh,
                                "explicit_tp2_p2p": False,
                                "group_name": g_arg,
                                "group_ranks": ranks,
                                "instantiated_group_id": inst_id,
                            },
                        )
                    )
                    matched = True

        # 6. Prepacked multi-precision BlockSplit linear.
        elif _is_exact_target(fx_node, _BLOCK_SPLIT_LINEAR_TARGETS):
            if (
                len(fx_node.args) in (16, 17)
                and not fx_node.kwargs
                and all(isinstance(arg, fx.Node) for arg in fx_node.args[:11])
                and all(isinstance(fx_node.args[i], int) for i in range(11, 16))
                and (
                    len(fx_node.args) == 16
                    or isinstance(fx_node.args[16], (float, int))
                )
            ):
                x_arg = fx_node.args[0]
                assert isinstance(x_arg, fx.Node)
                x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                softcap = float(fx_node.args[16]) if len(fx_node.args) == 17 else 0.0
                k_fp4, k_fp8, k_hp, mid_codec_id, out_features = (
                    int(fx_node.args[11]),
                    int(fx_node.args[12]),
                    int(fx_node.args[13]),
                    int(fx_node.args[14]),
                    int(fx_node.args[15]),
                )
                if (
                    x_sh is not None
                    and len(x_sh) >= 1
                    and x_sh[-1] is not None
                    and x_dt == torch.bfloat16
                    and valid_block_split_softcap(softcap)
                ):
                    k_total = int(x_sh[-1])
                    m = _leading_m_from_dims(x_sh)
                    tensor_args = [
                        arg for arg in fx_node.args[:11] if isinstance(arg, fx.Node)
                    ]
                    bs_inps = [arg.name for arg in tensor_args]
                    wire = (
                        _block_split_wire_input(
                            fx_node, x_arg, m, k_total, k_fp4, k_fp8
                        )
                        if mid_codec_id >= 0
                        else None
                    )
                    if wire is not None:
                        bs_inps.append(wire.packet.name)
                    nodes.append(
                        IRNode(
                            kind=SM120_OP_BLOCK_SPLIT_GEMV,
                            mg_dtype=MG_DTYPE_BF16,
                            inputs=list(bs_inps),
                            outputs=[fx_node.name],
                            u=[
                                m,
                                out_features,
                                k_total,
                                k_fp4,
                                k_fp8,
                                k_hp,
                                mid_codec_id,
                                0,
                            ],
                            f=[softcap, 0.0, 0.0, 0.0],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={
                                "fx_node": fx_node.name,
                                "torch_dtype": x_dt,
                                "device": x_dev,
                                "shape": x_sh,
                                "tiled_buffers_ok": _block_split_tiled_fx_buffers_ok(
                                    tensor_args, k_fp4, k_fp8, k_hp, mid_codec_id
                                ),
                                "wire": wire,
                                "skip_fwd_fwht": wire is not None,
                                "activation_shard": x_arg.meta.get("shard"),
                                "perm_indices": tensor_args[1].meta.get(
                                    "block_split_perm_indices", ()
                                ),
                            },
                        )
                    )
                    matched = True

        # 7. Uniform decay-aware ΣΔ recurrent carry step (minGRU, ResNet, SSM)
        elif _target_name(fx_node.target) in (
            "mesh::recurrent_carry_step.default",
            "mesh::recurrent_carry_step",
        ):
            hb_arg = fx_node.args[0]
            hcq_arg = fx_node.args[1] if len(fx_node.args) > 1 else None
            hcs_arg = fx_node.args[2] if len(fx_node.args) > 2 else None
            u_arg = fx_node.args[3]
            dec_arg = fx_node.args[4] if len(fx_node.args) > 4 else fx_node.kwargs.get("decay")
            omd = bool(fx_node.args[5]) if len(fx_node.args) > 5 else bool(fx_node.kwargs.get("one_minus_decay", False))
            if isinstance(hb_arg, fx.Node) and isinstance(u_arg, fx.Node):
                hb_sh, _, hb_dev, _ = _node_meta_info_sym(hb_arg)
                d_dim = int(hb_sh[-1]) if (hb_sh and hb_sh[-1] is not None) else 0
                m_dim = _leading_m_from_dims(hb_sh) if hb_sh else 1
                nodes.append(
                    IRNode(
                        kind=MG_OP_RECURRENT_CARRY_STEP,
                        mg_dtype=MG_DTYPE_BF16,
                        inputs=[
                            hb_arg.name,
                            hcq_arg.name if isinstance(hcq_arg, fx.Node) else None,
                            hcs_arg.name if isinstance(hcs_arg, fx.Node) else None,
                            u_arg.name,
                            dec_arg.name if isinstance(dec_arg, fx.Node) else None,
                        ],
                        outputs=[fx_node.name],
                        u=[m_dim, d_dim, 4 if omd else 0, 0, 0, 0, 0, 0],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={"fx_node": fx_node.name, "device": hb_dev, "one_minus_decay": omd},
                    )
                )
                matched = True

        # 8. Composable static ResidualCode(Base ⊕ LowRank(r)) linear
        elif _target_name(fx_node.target) in (
            "mesh::residual_codec_linear.default",
            "mesh::residual_codec_linear",
        ):
            x_arg, wp_arg, ws_arg, wm_arg, ur_arg, vr_arg = fx_node.args[:6]
            codec_id = int(fx_node.args[6])
            n_out = int(fx_node.args[7])
            k_in = int(fx_node.args[8])
            softcap = float(fx_node.args[9]) if len(fx_node.args) > 9 else 0.0
            depth_idx = int(fx_node.args[10]) if len(fx_node.args) > 10 else int(fx_node.kwargs.get("depth_idx", 0))
            if isinstance(x_arg, fx.Node) and isinstance(wp_arg, fx.Node) and isinstance(vr_arg, fx.Node):
                x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                vr_sh, _, _ = _node_meta_info(vr_arg)
                m_dim = _leading_m_from_dims(x_sh) if x_sh else 1
                rank_r = int(vr_sh[0]) if (vr_sh and len(vr_sh) >= 1) else 0
                nodes.append(
                    IRNode(
                        kind=MG_OP_WCODEC_LINEAR,
                        mg_dtype=_torch_to_mg_dtype(x_dt),
                        inputs=[
                            x_arg.name,
                            wp_arg.name,
                            ws_arg.name if isinstance(ws_arg, fx.Node) else None,
                            wm_arg.name if isinstance(wm_arg, fx.Node) else None,
                            None,
                            None,
                            ur_arg.name if isinstance(ur_arg, fx.Node) else None,
                            vr_arg.name,
                        ],
                        outputs=[fx_node.name],
                        u=[m_dim, n_out, k_in, codec_id, int(ExecCodomain.AUTO), 0, 0, 0],
                        f=[softcap, 0.0, 0.0, 0.0],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={
                            "fx_node": fx_node.name,
                            "codec_desc": _decode_desc_sm120(codec_id, depth_idx),
                            "codec": _decode_desc_sm120(codec_id, depth_idx).to_legacy_storage_codec() or StorageCodec.LUT4_16,
                            "residual_rank": rank_r,
                            "antithetic_depth_idx": depth_idx & 63,
                            "device": x_dev,
                        },
                    )
                )
                matched = True

        # 9. Generic mesh::wcodec_linear
        elif _target_name(fx_node.target) in ("mesh::wcodec_linear.default", "mesh::wcodec_linear"):
            x_arg, wp_arg, ws_arg, wm_arg = fx_node.args[:4]
            codec_id = int(fx_node.args[4])
            exec_cd = int(fx_node.args[5])
            n_out = int(fx_node.args[6])
            k_in = int(fx_node.args[7])
            acc_arg = fx_node.args[8] if len(fx_node.args) > 8 else None
            softcap = float(fx_node.args[9]) if len(fx_node.args) > 9 else 0.0
            depth_idx = int(fx_node.args[10]) if len(fx_node.args) > 10 else int(fx_node.kwargs.get("depth_idx", 0))
            if isinstance(x_arg, fx.Node) and isinstance(wp_arg, fx.Node):
                x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                m_dim = _leading_m_from_dims(x_sh) if x_sh else 1
                nodes.append(
                    IRNode(
                        kind=MG_OP_WCODEC_LINEAR,
                        mg_dtype=_torch_to_mg_dtype(x_dt),
                        inputs=[
                            x_arg.name,
                            wp_arg.name,
                            ws_arg.name if isinstance(ws_arg, fx.Node) else None,
                            wm_arg.name if isinstance(wm_arg, fx.Node) else None,
                            acc_arg.name if isinstance(acc_arg, fx.Node) else None,
                        ],
                        outputs=[fx_node.name],
                        u=[m_dim, n_out, k_in, codec_id, exec_cd, 1 if isinstance(acc_arg, fx.Node) else 0, 0, 0],
                        f=[softcap, 0.0, 0.0, 0.0],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={
                            "fx_node": fx_node.name,
                            "codec_desc": _decode_desc_sm120(codec_id, depth_idx),
                            "codec": _decode_desc_sm120(codec_id, depth_idx).to_legacy_storage_codec() or StorageCodec.LUT4_16,
                            "antithetic_depth_idx": depth_idx & 63,
                            "device": x_dev,
                        },
                    )
                )
                matched = True

        # 10. Generic mesh::rms_norm
        elif _target_name(fx_node.target) in ("mesh::rms_norm.default", "mesh::rms_norm"):
            x_arg, w_arg = fx_node.args[0], fx_node.args[1]
            eps = float(fx_node.args[2]) if len(fx_node.args) > 2 else 1e-6
            if isinstance(x_arg, fx.Node) and isinstance(w_arg, fx.Node):
                x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                h = int(x_sh[-1]) if (x_sh and x_sh[-1] is not None) else 0
                m = _leading_m_from_dims(x_sh) if x_sh else 1
                nodes.append(
                    IRNode(
                        kind=MG_OP_RMS_NORM,
                        mg_dtype=_torch_to_mg_dtype(x_dt),
                        inputs=[x_arg.name, None, w_arg.name],
                        outputs=[fx_node.name],
                        u=[m, h, 0, 0, 0, 0, 0, 0],
                        f=[eps, 0.0, 0.0, 0.0],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={"fx_node": fx_node.name, "torch_dtype": x_dt, "device": x_dev, "shape": x_sh},
                    )
                )
                matched = True

        # 11. Generic elementwise sigmoid / sub / rsub (minGRU / gating probes)
        elif _target_name(fx_node.target) in (
            "aten::sigmoid.default",
            "aten::sigmoid",
            "aten::sub.Tensor",
            "aten::sub.Scalar",
            "aten::rsub.Scalar",
        ):
            tname = _target_name(fx_node.target)
            a_arg = fx_node.args[0]
            if tname.startswith("aten::sigmoid") and isinstance(a_arg, fx.Node):
                nodes.append(
                    IRNode(
                        kind=MG_OP_ELEMENTWISE,
                        mg_dtype=mg_dt,
                        inputs=[a_arg.name, None],
                        outputs=[fx_node.name],
                        u=[math.prod(shape) if shape else 0, MG_EW_SIGMOID, 0, 0, 0, 0, 0, 0],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={"fx_node": fx_node.name},
                    )
                )
                matched = True
            elif len(fx_node.args) >= 2 and isinstance(a_arg, fx.Node):
                b_arg = fx_node.args[1]
                is_rsub = tname.startswith("aten::rsub")
                if isinstance(b_arg, fx.Node):
                    nodes.append(
                        IRNode(
                            kind=MG_OP_ELEMENTWISE,
                            mg_dtype=mg_dt,
                            inputs=[b_arg.name if is_rsub else a_arg.name, a_arg.name if is_rsub else b_arg.name],
                            outputs=[fx_node.name],
                            u=[math.prod(shape) if shape else 0, MG_EW_SUB, 0, 0, 0, 0, 0, 0],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={"fx_node": fx_node.name},
                        )
                    )
                    matched = True
                elif isinstance(b_arg, (int, float)):
                    sub_op = MG_EW_RSUB_CONST if is_rsub else MG_EW_ADD_CONST
                    cval = float(b_arg) if is_rsub else -float(b_arg)
                    nodes.append(
                        IRNode(
                            kind=MG_OP_ELEMENTWISE,
                            mg_dtype=mg_dt,
                            inputs=[a_arg.name, None],
                            outputs=[fx_node.name],
                            u=[math.prod(shape) if shape else 0, sub_op, 0, 0, 0, 0, 0, 0],
                            f=[cval, 0.0, 0.0, 0.0],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={"fx_node": fx_node.name},
                        )
                    )
                    matched = True

        # 12. First-class KV / Wire / MoE-Router ops (parity with fx_metal.py)
        elif _target_name(fx_node.target) in ("mesh::kv_append.default", "mesh::kv_append"):
            inps: list[str] = []
            _collect_fx_node_inputs(fx_node.args, inps)
            codec_id = int(fx_node.kwargs.get("codec_id", int(StorageCodec.BF16)))
            nodes.append(
                IRNode(
                    kind=MG_OP_KV_COMPRESSED_STORE,
                    mg_dtype=mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[0, 0, 0, codec_id, 0, 0, 0, 0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "codec": StorageCodec(codec_id), "domain": DataDomain.KV_HOT},
                )
            )
            matched = True

        elif _target_name(fx_node.target) in ("mesh::paged_mixed_attention.default", "mesh::paged_mixed_attention"):
            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            cold_c = StorageCodec(int(fx_node.kwargs.get("cold_codec", int(StorageCodec.HAD_INT6))))
            nodes.append(
                IRNode(
                    kind=MG_OP_PAGED_MIXED_ATTENTION,
                    mg_dtype=mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[0, 0, 0, 0, 0, 0, 0, int(ExecCodomain.AUTO)],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "cold_codec": cold_c, "domain": DataDomain.KV_COLD},
                )
            )
            matched = True

        elif _target_name(fx_node.target) in (
            "mesh::moe_routed_wcodec.default",
            "mesh::moe_routed_wcodec",
            "mesh::inkling2_moe_wcodec.default",
            "mesh::inkling2_moe_wcodec",
        ):
            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            codec_id = int(fx_node.args[9]) if len(fx_node.args) > 9 and isinstance(fx_node.args[9], int) else int(StorageCodec.NVFP4)
            nodes.append(
                IRNode(
                    kind=MG_OP_MOE_GROUPED_WCODEC,
                    mg_dtype=mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[_leading_m_from_dims(shape) if shape else 1, 0, 0, 0, codec_id, int(ExecCodomain.AUTO), 0, 0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "codec": StorageCodec(codec_id), "domain": DataDomain.WEIGHT},
                )
            )
            matched = True

        elif _target_name(fx_node.target) in ("mesh::all_reduce_sum.default", "mesh::all_reduce_sum"):
            t_arg = fx_node.args[0] if fx_node.args else None
            if isinstance(t_arg, fx.Node):
                nodes.append(
                    IRNode(
                        kind=MG_OP_ALLREDUCE,
                        mg_dtype=mg_dt,
                        inputs=[t_arg.name],
                        outputs=[fx_node.name],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={"fx_node": fx_node.name, "domain": DataDomain.WIRE_COMM},
                    )
                )
                matched = True

        # 13. Factorized SM120 draft ops (MG_OP_DRAFT_GATHER_GQA_FWD/BWD/BWD_CTX, MG_OP_LM_HEAD_TOPK_CE_BWD)
        elif _is_exact_target(fx_node, _DRAFT_GATHER_GQA_FWD_TARGETS):
            from .sm120_einsum_backend import (
                estimate_draft_gqa_fwd_scratch_bytes,
                parse_draft_mask_mode,
            )

            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            q_node = fx_node.args[0] if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node) else None
            kd_node = fx_node.args[3] if len(fx_node.args) > 3 and isinstance(fx_node.args[3], fx.Node) else None
            ci_node = fx_node.args[5] if len(fx_node.args) > 5 and isinstance(fx_node.args[5], fx.Node) else None
            q_sh, q_dt, q_dev = _node_meta_info(q_node) if q_node is not None else (None, None, None)
            kd_sh, _, _ = _node_meta_info(kd_node) if kd_node is not None else (None, None, None)
            ci_sh, _, _ = _node_meta_info(ci_node) if ci_node is not None else (None, None, None)
            nb_i = int(ci_sh[0]) if ci_sh and len(ci_sh) >= 2 else 1
            k_ctx_i = int(ci_sh[1]) if ci_sh and len(ci_sh) >= 2 else 0
            h_q_i = int(q_sh[1]) if q_sh and len(q_sh) >= 3 else 0
            d_i = int(q_sh[2]) if q_sh and len(q_sh) >= 3 else 0
            h_kv_i = int(kd_sh[1]) if kd_sh and len(kd_sh) >= 3 else h_q_i
            scale_f = float(fx_node.args[8]) if len(fx_node.args) > 8 and isinstance(fx_node.args[8], (int, float)) else float(fx_node.kwargs.get("scale", (d_i**-0.5) if d_i > 0 else 1.0))
            blk_arg = fx_node.args[9] if len(fx_node.args) > 9 else fx_node.kwargs.get("block_size", None)
            blk_i = int(blk_arg) if isinstance(blk_arg, int) and blk_arg > 0 else ((int(q_sh[0]) // nb_i) if (q_sh and len(q_sh) >= 3 and nb_i > 0) else 1)
            g_i = (h_q_i // h_kv_i) if (h_q_i > 0 and h_kv_i > 0) else 1
            raw_mm = fx_node.args[10] if len(fx_node.args) > 10 else fx_node.kwargs.get("mask_mode", 0)
            mm_i = parse_draft_mask_mode(raw_mm)
            sb_i = int(fx_node.args[11]) if len(fx_node.args) > 11 and isinstance(fx_node.args[11], int) else int(fx_node.kwargs.get("sub_block_size", 1))
            scratch_b = (
                estimate_draft_gqa_fwd_scratch_bytes(nb_i, h_kv_i, g_i, blk_i, k_ctx_i, d_i)
                if d_i > 0 and h_kv_i > 0
                else 256
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_DRAFT_GATHER_GQA_FWD,
                    mg_dtype=_torch_to_mg_dtype(q_dt) if q_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[nb_i, blk_i, h_q_i, h_kv_i, d_i, k_ctx_i, mm_i, sb_i],
                    f=[scale_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": q_dev or dev,
                        "scratch_bytes": scratch_b,
                        "mask_mode": mm_i,
                        "sub_block_size": sb_i,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _DRAFT_GATHER_GQA_BWD_TARGETS):
            from .sm120_einsum_backend import (
                estimate_draft_gqa_bwd_scratch_bytes,
                parse_draft_mask_mode,
            )

            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            # Canonical schema: (d_out, q, out, lse, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size)
            q_node = fx_node.args[1] if len(fx_node.args) > 1 and isinstance(fx_node.args[1], fx.Node) else None
            kd_node = fx_node.args[6] if len(fx_node.args) > 6 and isinstance(fx_node.args[6], fx.Node) else None
            ci_node = fx_node.args[8] if len(fx_node.args) > 8 and isinstance(fx_node.args[8], fx.Node) else None
            q_sh, q_dt, q_dev = _node_meta_info(q_node) if q_node is not None else (None, None, None)
            kd_sh, _, _ = _node_meta_info(kd_node) if kd_node is not None else (None, None, None)
            ci_sh, _, _ = _node_meta_info(ci_node) if ci_node is not None else (None, None, None)
            nb_i = int(ci_sh[0]) if ci_sh and len(ci_sh) >= 2 else 1
            k_ctx_i = int(ci_sh[1]) if ci_sh and len(ci_sh) >= 2 else 0
            h_q_i = int(q_sh[1]) if q_sh and len(q_sh) >= 3 else 0
            d_i = int(q_sh[2]) if q_sh and len(q_sh) >= 3 else 0
            h_kv_i = int(kd_sh[1]) if kd_sh and len(kd_sh) >= 3 else h_q_i
            scale_f = float(fx_node.args[11]) if len(fx_node.args) > 11 and isinstance(fx_node.args[11], (int, float)) else float(fx_node.kwargs.get("scale", (d_i**-0.5) if d_i > 0 else 1.0))
            blk_arg = fx_node.args[12] if len(fx_node.args) > 12 else fx_node.kwargs.get("block_size", None)
            blk_i = int(blk_arg) if isinstance(blk_arg, int) and blk_arg > 0 else ((int(q_sh[0]) // nb_i) if (q_sh and len(q_sh) >= 3 and nb_i > 0) else 1)
            g_i = (h_q_i // h_kv_i) if (h_q_i > 0 and h_kv_i > 0) else 1
            raw_mm = fx_node.args[13] if len(fx_node.args) > 13 else fx_node.kwargs.get("mask_mode", 0)
            mm_i = parse_draft_mask_mode(raw_mm)
            sb_i = int(fx_node.args[14]) if len(fx_node.args) > 14 and isinstance(fx_node.args[14], int) else int(fx_node.kwargs.get("sub_block_size", 1))
            scratch_b = (
                estimate_draft_gqa_bwd_scratch_bytes(nb_i, h_kv_i, g_i, blk_i, k_ctx_i, d_i)
                if d_i > 0 and h_kv_i > 0
                else 256
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_DRAFT_GATHER_GQA_BWD,
                    mg_dtype=_torch_to_mg_dtype(q_dt) if q_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[nb_i, blk_i, h_q_i, h_kv_i, d_i, k_ctx_i, mm_i, sb_i],
                    f=[scale_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": q_dev or dev,
                        "scratch_bytes": scratch_b,
                        "mask_mode": mm_i,
                        "sub_block_size": sb_i,
                        "need_ctx_grad": False,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _DRAFT_GATHER_GQA_BWD_CTX_TARGETS):
            from .sm120_einsum_backend import (
                estimate_draft_gqa_bwd_scratch_bytes,
                parse_draft_mask_mode,
            )

            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            # Canonical schema: (d_out, q, out, lse, ctx_k, ctx_v, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size)
            q_node = fx_node.args[1] if len(fx_node.args) > 1 and isinstance(fx_node.args[1], fx.Node) else None
            ck_node = fx_node.args[4] if len(fx_node.args) > 4 and isinstance(fx_node.args[4], fx.Node) else None
            ci_node = fx_node.args[6] if len(fx_node.args) > 6 and isinstance(fx_node.args[6], fx.Node) else None
            q_sh, q_dt, q_dev = _node_meta_info(q_node) if q_node is not None else (None, None, None)
            ck_sh, _, _ = _node_meta_info(ck_node) if ck_node is not None else (None, None, None)
            ci_sh, _, _ = _node_meta_info(ci_node) if ci_node is not None else (None, None, None)
            nb_i = int(ci_sh[0]) if ci_sh and len(ci_sh) >= 2 else 1
            k_ctx_i = int(ci_sh[1]) if ci_sh and len(ci_sh) >= 2 else 0
            h_q_i = int(q_sh[1]) if q_sh and len(q_sh) >= 3 else 0
            d_i = int(q_sh[2]) if q_sh and len(q_sh) >= 3 else 0
            h_kv_i = int(ck_sh[1]) if ck_sh and len(ck_sh) >= 3 else h_q_i
            scale_f = float(fx_node.args[9]) if len(fx_node.args) > 9 and isinstance(fx_node.args[9], (int, float)) else float(fx_node.kwargs.get("scale", (d_i**-0.5) if d_i > 0 else 1.0))
            blk_arg = fx_node.args[10] if len(fx_node.args) > 10 else fx_node.kwargs.get("block_size", None)
            blk_i = int(blk_arg) if isinstance(blk_arg, int) and blk_arg > 0 else ((int(q_sh[0]) // nb_i) if (q_sh and len(q_sh) >= 3 and nb_i > 0) else 1)
            g_i = (h_q_i // h_kv_i) if (h_q_i > 0 and h_kv_i > 0) else 1
            raw_mm = fx_node.args[11] if len(fx_node.args) > 11 else fx_node.kwargs.get("mask_mode", 0)
            mm_i = parse_draft_mask_mode(raw_mm)
            sb_i = int(fx_node.args[12]) if len(fx_node.args) > 12 and isinstance(fx_node.args[12], int) else int(fx_node.kwargs.get("sub_block_size", 1))
            scratch_b = (
                estimate_draft_gqa_bwd_scratch_bytes(nb_i, h_kv_i, g_i, blk_i, k_ctx_i, d_i)
                if d_i > 0 and h_kv_i > 0
                else 256
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
                    mg_dtype=_torch_to_mg_dtype(q_dt) if q_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[nb_i, blk_i, h_q_i, h_kv_i, d_i, k_ctx_i, mm_i, sb_i],
                    f=[scale_f, 0.0, 1.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": q_dev or dev,
                        "scratch_bytes": scratch_b,
                        "mask_mode": mm_i,
                        "sub_block_size": sb_i,
                        "need_ctx_grad": True,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _LM_HEAD_TOPK_CE_BWD_TARGETS):
            from .sm120_einsum_backend import estimate_lm_head_topk_ce_scratch_bytes

            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            h_node = fx_node.args[0] if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node) else None
            w_node = fx_node.args[1] if len(fx_node.args) > 1 and isinstance(fx_node.args[1], fx.Node) else None
            t_node = fx_node.args[2] if len(fx_node.args) > 2 and isinstance(fx_node.args[2], fx.Node) else None
            h_sh, h_dt, h_dev = _node_meta_info(h_node) if h_node is not None else (None, None, None)
            w_sh, _, _ = _node_meta_info(w_node) if w_node is not None else (None, None, None)
            t_sh, _, _ = _node_meta_info(t_node) if t_node is not None else (None, None, None)
            d_i = int(h_sh[-1]) if h_sh and len(h_sh) >= 1 else 0
            n_i = (math.prod(h_sh[:-1]) if len(h_sh) > 1 else 1) if h_sh else 0
            v_i = int(w_sh[0]) if w_sh and len(w_sh) >= 2 else 0
            k_i = int(t_sh[-1]) if t_sh and len(t_sh) >= 1 else 0
            sc_f = float(fx_node.args[5]) if len(fx_node.args) > 5 and isinstance(fx_node.args[5], (int, float)) else float(fx_node.kwargs.get("softcap", 30.0))
            scratch_b = (
                estimate_lm_head_topk_ce_scratch_bytes(n_i, d_i, v_i)
                if n_i > 0 and d_i > 0 and v_i > 0
                else 256
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_LM_HEAD_TOPK_CE_BWD,
                    mg_dtype=_torch_to_mg_dtype(h_dt) if h_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[n_i, d_i, v_i, k_i, 0, 0, 0, 0],
                    f=[sc_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": h_dev or dev,
                        "scratch_bytes": scratch_b,
                        "softcap": sc_f,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _OPT_ADAMW_TARGETS):
            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            p_node = (
                fx_node.args[0]
                if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node)
                else None
            )
            p_sh, p_dt, p_dev = (
                _node_meta_info(p_node) if p_node is not None else (None, None, None)
            )
            numel_i = int(math.prod(p_sh)) if p_sh else 0
            lr_f = (
                float(fx_node.args[6])
                if len(fx_node.args) > 6 and isinstance(fx_node.args[6], (int, float))
                else float(fx_node.kwargs.get("lr", 1e-4))
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_OPT_ADAMW,
                    mg_dtype=_torch_to_mg_dtype(p_dt) if p_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[numel_i, 0, 0, 0, 0, 0, 0, 0],
                    f=[lr_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": p_dev or dev,
                        "scratch_bytes": 0,
                        "lr": lr_f,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _OPT_MUON_NS_TARGETS):
            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            p_node = (
                fx_node.args[0]
                if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node)
                else None
            )
            p_sh, p_dt, p_dev = (
                _node_meta_info(p_node) if p_node is not None else (None, None, None)
            )
            from .sm120_einsum_backend import estimate_muon_ns_scratch_bytes

            rows_i = int(p_sh[0]) if (p_sh and len(p_sh) >= 2) else 0
            cols_i = int(p_sh[1]) if (p_sh and len(p_sh) >= 2) else 0
            sb_est = (
                estimate_muon_ns_scratch_bytes(rows_i, cols_i)
                if (rows_i > 0 and cols_i > 0)
                else 0
            )
            lr_f = (
                float(fx_node.args[4])
                if len(fx_node.args) > 4 and isinstance(fx_node.args[4], (int, float))
                else float(fx_node.kwargs.get("lr", 0.02))
            )
            steps_i = (
                int(fx_node.args[7])
                if len(fx_node.args) > 7 and isinstance(fx_node.args[7], int)
                else int(fx_node.kwargs.get("steps", 3))
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_OPT_MUON_NS,
                    mg_dtype=_torch_to_mg_dtype(p_dt) if p_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[rows_i, cols_i, steps_i, 0, 0, 0, 0, 0],
                    f=[lr_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": p_dev or dev,
                        "scratch_bytes": sb_est,
                        "lr": lr_f,
                        "steps": steps_i,
                    },
                )
            )
            matched = True

        if not matched:
            opaque_inps: list[str] = []
            _collect_fx_node_inputs(fx_node.args, opaque_inps)
            _collect_fx_node_inputs(fx_node.kwargs, opaque_inps)
            nodes.append(
                IRNode(
                    kind=SM120_OP_OPAQUE_USE,
                    mg_dtype=mg_dt,
                    inputs=list(opaque_inps),
                    outputs=[fx_node.name],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "op_name": _target_name(fx_node.target)},
                )
            )

    ir_graph = MeshIRGraph(nodes=nodes, values=values)
    _assign_fork_branch_ids(ir_graph)
    return ir_graph, fx_map


# ---- Composable SM120 IR Passes ----


@dataclass(frozen=True)
class _PostFfnChainMatch:
    sum_idx: int
    norm_post_idx: int
    res_add_idx: int
    h1_in: str
    h2_in: str
    res_in: str
    w_post_in: str
    mul_idx: int | None
    scalar_in: str | None
    final_idx: int
    final_out: str
    next_norm_idx: int | None
    w_next_in: str | None
    next_out: str | None
    h_dim: int
    m_rows: int
    eps: float
    torch_dtype: Any
    device: Any
    region_id: int
    branch_id: int
    is_parallel_join: bool


def _is_scalar_one_elem(graph: MeshIRGraph, val_name: str, mul_node: IRNode) -> bool:
    if mul_node.attrs.get("is_scalar_broadcast"):
        return True
    v = graph.values.get(val_name)
    if v is None:
        return False
    return len(v.shape) == 0 or all(d == 1 for d in v.shape)


def _match_post_ffn_chain_from_sum(
    graph: MeshIRGraph,
    sum_idx: int,
    removed: set[int],
) -> _PostFfnChainMatch | None:
    """Match sum/join(h1, h2) -> RMSNorm(w_post) -> + res [-> * scalar] [-> next_norm]."""
    sum_node = graph.nodes[sum_idx]
    if sum_idx in removed or len(sum_node.inputs) != 2 or not sum_node.outputs:
        return None
    is_pjoin = sum_node.kind == MG_OP_PARALLEL_JOIN
    if not is_pjoin and not (
        sum_node.kind == MG_OP_ELEMENTWISE and int(sum_node.u[1]) == MG_EW_ADD
    ):
        return None
    h1_in, h2_in = sum_node.inputs[0], sum_node.inputs[1]
    sum_out = sum_node.outputs[0]
    if h1_in is None or h2_in is None or sum_out is None:
        return None
    sum_val = graph.values.get(sum_out)
    if sum_val is not None and sum_val.is_persistent:
        return None

    sum_users = [u for u in graph.users_of(sum_out) if u not in removed]
    if len(sum_users) != 1:
        return None
    norm_post_idx = sum_users[0]
    norm_post = graph.nodes[norm_post_idx]
    if (
        norm_post.kind != MG_OP_RMS_NORM
        or norm_post.mg_dtype != MG_DTYPE_BF16
        or len(norm_post.inputs) < 3
        or norm_post.inputs[0] != sum_out
        or norm_post.inputs[2] is None
        or not norm_post.outputs
        or norm_post.outputs[0] is None
    ):
        return None
    m_rows = int(norm_post.u[0])
    h_dim = int(norm_post.u[1])
    if h_dim <= 0 or (h_dim % 8) != 0 or h_dim > GLUE_MAX_H:
        return None
    eps = float(norm_post.f[0])
    norm_post_out = norm_post.outputs[0]
    np_val = graph.values.get(norm_post_out)
    if np_val is not None and np_val.is_persistent:
        return None

    np_users = [u for u in graph.users_of(norm_post_out) if u not in removed]
    if len(np_users) != 1:
        return None
    res_add_idx = np_users[0]
    res_add = graph.nodes[res_add_idx]
    if (
        res_add.kind != MG_OP_ELEMENTWISE
        or int(res_add.u[1]) != MG_EW_ADD
        or res_add.mg_dtype != MG_DTYPE_BF16
        or len(res_add.inputs) != 2
        or norm_post_out not in res_add.inputs
        or not res_add.outputs
        or res_add.outputs[0] is None
    ):
        return None
    res_in = res_add.inputs[1] if res_add.inputs[0] == norm_post_out else res_add.inputs[0]
    if res_in is None or res_in == norm_post_out:
        return None

    res_add_out = res_add.outputs[0]
    mul_idx: int | None = None
    scalar_in: str | None = None
    final_idx = res_add_idx
    final_out = res_add_out

    ra_val = graph.values.get(res_add_out)
    ra_users = [u for u in graph.users_of(res_add_out) if u not in removed]
    if len(ra_users) == 1 and (ra_val is None or not ra_val.is_persistent):
        m_idx = ra_users[0]
        m_node = graph.nodes[m_idx]
        if (
            m_node.kind == MG_OP_ELEMENTWISE
            and int(m_node.u[1]) in (MG_EW_MUL, MG_EW_SCALE)
            and m_node.mg_dtype == MG_DTYPE_BF16
            and len(m_node.inputs) == 2
            and res_add_out in m_node.inputs
            and m_node.outputs
            and m_node.outputs[0] is not None
        ):
            sc_cand = (
                m_node.inputs[1] if m_node.inputs[0] == res_add_out else m_node.inputs[0]
            )
            if (
                sc_cand is not None
                and sc_cand != res_add_out
                and _is_scalar_one_elem(graph, sc_cand, m_node)
            ):
                mul_idx = m_idx
                scalar_in = sc_cand
                final_idx = m_idx
                final_out = m_node.outputs[0]

    # Optional Layer L+1 input_layernorm (explicitly allows additional users of final_out
    # such as TARGET_LAYERS capture and Layer L+1 residual connection!).
    next_norm_idx: int | None = None
    w_next_in: str | None = None
    next_out: str | None = None
    final_users = [u for u in graph.users_of(final_out) if u not in removed]
    next_cands = sorted(
        u
        for u in final_users
        if graph.nodes[u].kind == MG_OP_RMS_NORM
        and graph.nodes[u].mg_dtype == MG_DTYPE_BF16
        and len(graph.nodes[u].inputs) >= 3
        and graph.nodes[u].inputs[0] == final_out
        and graph.nodes[u].inputs[2] is not None
        and int(graph.nodes[u].u[1]) == h_dim
        and abs(float(graph.nodes[u].f[0]) - eps) <= 1e-12
        and graph.nodes[u].outputs
        and graph.nodes[u].outputs[0] is not None
        and u > final_idx
    )
    if next_cands:
        nn_idx = next_cands[0]
        nn_node = graph.nodes[nn_idx]
        next_norm_idx = nn_idx
        w_next_in = nn_node.inputs[2]
        next_out = nn_node.outputs[0]

    return _PostFfnChainMatch(
        sum_idx=sum_idx,
        norm_post_idx=norm_post_idx,
        res_add_idx=res_add_idx,
        h1_in=h1_in,
        h2_in=h2_in,
        res_in=res_in,
        w_post_in=norm_post.inputs[2],
        mul_idx=mul_idx,
        scalar_in=scalar_in,
        final_idx=final_idx,
        final_out=final_out,
        next_norm_idx=next_norm_idx,
        w_next_in=w_next_in,
        next_out=next_out,
        h_dim=h_dim,
        m_rows=m_rows,
        eps=eps,
        torch_dtype=norm_post.attrs.get("torch_dtype", torch.bfloat16),
        device=norm_post.attrs.get("device"),
        region_id=sum_node.region_id,
        branch_id=sum_node.branch_id,
        is_parallel_join=is_pjoin,
    )


def _is_norm_of_allreduce(graph: MeshIRGraph, val_name: str, removed: set[int]) -> bool:
    n_idx = graph.producer_of(val_name)
    if n_idx is None or n_idx in removed:
        return False
    n_node = graph.nodes[n_idx]
    if n_node.kind != MG_OP_RMS_NORM or not n_node.inputs or n_node.inputs[0] is None:
        return False
    a_idx = graph.producer_of(n_node.inputs[0])
    if a_idx is None or a_idx in removed:
        return False
    return _effective_collective_for_node(graph.nodes[a_idx]) is not None


_TILE_PROP_ATTR_KEYS: tuple[str, ...] = (
    "tile_factorization",
    "tile_valid_extent",
    "tile_aligned_extent",
    "tile_pad_slice_cancelled",
    "tile_pad_bisim_witness",
    "tile_pad_propagated",
)


def _propagate_tile_attrs(dst: IRNode, *srcs: IRNode | None) -> None:
    """Propagate PassTileAlgebraify annotations onto rewritten SM120 IR nodes."""
    for src in srcs:
        if src is None:
            continue
        for key in _TILE_PROP_ATTR_KEYS:
            if key in src.attrs and key not in dst.attrs:
                dst.attrs[key] = src.attrs[key]


def _is_sm120_tile_aligned(
    dim: int,
    node: IRNode | None = None,
    *,
    allow_zero: bool = False,
) -> bool:
    """Check SM120 vector/MMA lane alignment using ``tile_factorization`` / ``SM120_TILE_ALGEBRA``."""
    if dim == 0:
        return allow_zero
    tf = node.attrs.get("tile_factorization") if node is not None else None
    quantum = (
        int(tf["tile_n"])
        if isinstance(tf, dict) and isinstance(tf.get("tile_n"), int) and tf["tile_n"] > 0
        else SM120_TILE_ALGEBRA.mma_n
    )
    return is_tile_multiple(dim, quantum)


def _build_post_ffn_chain_ir_node(
    graph: MeshIRGraph, match: _PostFfnChainMatch
) -> IRNode:
    sum_node = graph.nodes[match.sum_idx]
    norm_post = graph.nodes[match.norm_post_idx]
    res_add = graph.nodes[match.res_add_idx]
    mul_node = graph.nodes[match.mul_idx] if match.mul_idx is not None else None
    next_norm = (
        graph.nodes[match.next_norm_idx] if match.next_norm_idx is not None else None
    )
    outputs: list[str | None] = (
        [match.final_out, match.next_out]
        if match.next_out is not None
        else [match.final_out]
    )
    cast_pts = ["crossing_sum_bf16", "post_ffn_res_fp32_to_bf16"]
    if match.scalar_in is not None:
        cast_pts = ["crossing_sum_bf16", "post_ffn_res_scalar_fp32_to_bf16"]
    if match.next_out is not None:
        cast_pts.append("next_input_norm_bf16")
    fused_node = IRNode(
        kind=SM120_OP_POST_FFN_CHAIN,
        mg_dtype=MG_DTYPE_BF16,
        inputs=[
            match.h1_in,
            match.h2_in,
            match.res_in,
            norm_post.inputs[2],
            match.scalar_in,
            match.w_next_in,
        ],
        outputs=outputs,
        u=[match.m_rows, match.h_dim, 0, 0, 0, 0, 0, 0],
        f=[match.eps, 0.0, 0.0, 0.0],
        region_id=match.region_id,
        branch_id=match.branch_id,
        numerics=NumericsContract.BOUNDED_ROUNDING,
        cert=LoweringCertificate(
            node_idx=0,
            witnesses=(
                EquivalenceWitness(
                    kind="bounded_rounding",
                    rule="post_ffn_fp32_contract",
                    cast_points=tuple(cast_pts),
                ),
            ),
            uniform_barrier_ok=True,
            alignment_ok=True,
        ),
        attrs={
            "fx_sum_node": sum_node.attrs.get("fx_node"),
            "fx_norm_post_node": norm_post.attrs.get("fx_node"),
            "fx_res_add_node": res_add.attrs.get("fx_node"),
            "fx_mul_node": mul_node.attrs.get("fx_node") if mul_node is not None else None,
            "fx_final_node": (mul_node or res_add).attrs.get("fx_node"),
            "fx_next_norm_node": (
                next_norm.attrs.get("fx_node") if next_norm is not None else None
            ),
            "torch_dtype": match.torch_dtype,
            "device": match.device,
        },
    )
    _propagate_tile_attrs(fused_node, norm_post, next_norm, res_add, sum_node)
    return fused_node


class PassMatchStereotypicalPatterns:
    """Matches repetitive SM120 decode/prefill bottleneck subgraphs in ``MeshIRGraph``."""

    def __init__(self, config: SasserCompileConfig) -> None:
        self.config = config

    def run(self, graph: MeshIRGraph) -> int:
        rewrites = 0
        removed: set[int] = set()
        replacements: dict[int, IRNode] = {}

        # Pass A: Explicit TP2 P2P 2-buffer reduce + residual add + RMSNorm
        if self.config.enable_tp2_p2p_ar_rmsnorm:
            for i, node in enumerate(graph.nodes):
                if (
                    i in removed
                    or node.kind != MG_OP_ALLREDUCE
                    or not node.attrs.get("explicit_tp2_p2p")
                    or len(node.inputs) != 2
                ):
                    continue
                ar_out = node.outputs[0]
                if ar_out is None:
                    continue
                ar_users = [u for u in graph.users_of(ar_out) if u not in removed]
                if len(ar_users) != 1:
                    continue
                add_idx = ar_users[0]
                add_node = graph.nodes[add_idx]
                if add_node.kind != MG_OP_ELEMENTWISE or int(add_node.u[1]) != MG_EW_ADD:
                    continue
                res_in = add_node.inputs[1] if add_node.inputs[0] == ar_out else add_node.inputs[0]
                add_out = add_node.outputs[0]
                if res_in is None or add_out is None:
                    continue
                add_users = [u for u in graph.users_of(add_out) if u not in removed]
                norm_cands = sorted(
                    u
                    for u in add_users
                    if graph.nodes[u].kind == MG_OP_RMS_NORM
                    and graph.nodes[u].inputs[0] == add_out
                )
                if not norm_cands:
                    continue
                norm_idx = norm_cands[0]
                norm_node = graph.nodes[norm_idx]

                fused = IRNode(
                    kind=SM120_OP_P2P_AR_ADD_RMS_NORM,
                    mg_dtype=norm_node.mg_dtype,
                    inputs=[node.inputs[0], node.inputs[1], res_in, norm_node.inputs[2]],
                    outputs=[norm_node.outputs[0], add_out],
                    u=list(norm_node.u),
                    f=list(norm_node.f),
                    region_id=norm_node.region_id,
                    branch_id=norm_node.branch_id,
                    attrs={
                        "fx_ar_node": node.attrs.get("fx_node"),
                        "fx_add_node": add_node.attrs.get("fx_node"),
                        "fx_norm_node": norm_node.attrs.get("fx_node"),
                        "torch_dtype": norm_node.attrs.get("torch_dtype"),
                        "device": norm_node.attrs.get("device"),
                    },
                )
                _propagate_tile_attrs(fused, norm_node, add_node, node)
                replacements[norm_idx] = fused
                removed.add(i)
                removed.add(add_idx)
                rewrites += 1

        # Pass D: Standalone Post-FFN + Next-Input-Norm chain (non-FORK..JOIN and non-dual-AR)
        # Matches before Pass B so add(h1, h2) -> post_ffn_norm -> + res -> ... isn't
        # prematurely split into a bare fused_add_rmsnorm! Dual-AR chains are preserved for
        # PassCoalesceParallelCollectivesAndNorms after PassBuildPartialOrderAndEffects.
        deferred_dual_ar_sums: set[int] = set()
        if self.config.enable_post_ffn_chain or self.config.enable_dual_p2p_post_ffn:
            for i, node in enumerate(graph.nodes):
                if i in removed:
                    continue
                is_add_join = node.kind == MG_OP_PARALLEL_JOIN or (
                    node.kind == MG_OP_ELEMENTWISE and int(node.u[1]) == MG_EW_ADD
                )
                if is_add_join and len(node.inputs) == 2:
                    h1_n, h2_n = node.inputs[0], node.inputs[1]
                    if (
                        node.kind == MG_OP_PARALLEL_JOIN
                        or (
                            h1_n is not None
                            and h2_n is not None
                            and self.config.enable_dual_p2p_post_ffn
                            and _is_norm_of_allreduce(graph, h1_n, removed)
                            and _is_norm_of_allreduce(graph, h2_n, removed)
                        )
                    ):
                        deferred_dual_ar_sums.add(i)
                        d_match = _match_post_ffn_chain_from_sum(graph, i, removed)
                        if d_match is not None:
                            deferred_dual_ar_sums.add(d_match.res_add_idx)
                        continue
                    if not self.config.enable_post_ffn_chain:
                        continue
                    match = _match_post_ffn_chain_from_sum(graph, i, removed)
                    if match is None:
                        continue
                    fused_chain = _build_post_ffn_chain_ir_node(graph, match)
                    replacements[match.final_idx] = fused_chain
                    removed.update((match.sum_idx, match.norm_post_idx, match.res_add_idx))
                    if match.mul_idx is not None:
                        removed.add(match.mul_idx)
                    if match.next_norm_idx is not None:
                        removed.add(match.next_norm_idx)
                    removed.discard(match.final_idx)
                    rewrites += 1

        # Pass B: Residual ADD + earliest RMSNorm (supports fan-out like Gemma-4 pre_ffn_1 + pre_ffn_2)
        if self.config.enable_fused_add_rmsnorm:
            for i, node in enumerate(graph.nodes):
                if (
                    i in removed
                    or i in deferred_dual_ar_sums
                    or node.kind != MG_OP_ELEMENTWISE
                    or int(node.u[1]) != MG_EW_ADD
                ):
                    continue
                add_out = node.outputs[0]
                if add_out is None:
                    continue
                users = [u for u in graph.users_of(add_out) if u not in removed]
                norm_cands = sorted(
                    u
                    for u in users
                    if graph.nodes[u].kind == MG_OP_RMS_NORM
                    and graph.nodes[u].inputs[0] == add_out
                )
                if not norm_cands:
                    continue
                norm_idx = norm_cands[0]
                norm_node = graph.nodes[norm_idx]

                fused = IRNode(
                    kind=SM120_OP_FUSED_ADD_RMS_NORM,
                    mg_dtype=norm_node.mg_dtype,
                    inputs=[node.inputs[0], node.inputs[1], norm_node.inputs[2]],
                    outputs=[norm_node.outputs[0], add_out],
                    u=list(norm_node.u),
                    f=list(norm_node.f),
                    region_id=norm_node.region_id,
                    branch_id=norm_node.branch_id,
                    attrs={
                        "fx_add_node": node.attrs.get("fx_node"),
                        "fx_norm_node": norm_node.attrs.get("fx_node"),
                        "torch_dtype": norm_node.attrs.get("torch_dtype"),
                        "device": norm_node.attrs.get("device"),
                    },
                )
                _propagate_tile_attrs(fused, norm_node, node)
                replacements[norm_idx] = fused
                removed.add(i)
                rewrites += 1

        # Pass C: Small-M skinny BF16 GEMV (concrete M<=max or symbolic M with runtime dispatch)
        if self.config.enable_skinny_gemv:
            for i, node in enumerate(graph.nodes):
                if i in removed or node.kind != MG_OP_LINEAR:
                    continue
                m, n_out, k_in = int(node.u[0]), int(node.u[1]), int(node.u[2])
                m_ok = (1 <= m <= self.config.max_skinny_gemv_m) or (
                    m == -1
                    and self.config.allow_symbolic_batch
                    and self.config.max_skinny_gemv_m >= 4
                )
                if (
                    m_ok
                    and k_in >= self.config.min_skinny_gemv_k
                    and _is_sm120_tile_aligned(k_in, node)
                    and 0 < n_out <= self.config.max_skinny_gemv_n
                    and node.mg_dtype == MG_DTYPE_BF16
                    and node.attrs.get("weight_dtype") == torch.bfloat16
                ):
                    node.kind = SM120_OP_SKINNY_GEMV_BF16
                    node.u[4] = int(ExecCodomain.SIMD_GEMV)
                    node.attrs["exec_codomain"] = ExecCodomain.SIMD_GEMV
                    rewrites += 1

        if removed or replacements:
            new_nodes: list[IRNode] = []
            for i, n in enumerate(graph.nodes):
                if i in removed:
                    continue
                new_nodes.append(replacements.get(i, n))
            graph.nodes = new_nodes
            graph.preds = {}

        graph.pass_log.append(f"PassMatchStereotypicalPatterns(rewrites={rewrites})")
        return rewrites


class PassCoalesceParallelCollectivesAndNorms:
    """Product-monoid collective coalescing + dual RMSNorm + post-FFN+next-norm fusion.

    Runs immediately after ``PassBuildPartialOrderAndEffects``:
      1. Detects ``MG_OP_PARALLEL_FORK .. MG_OP_PARALLEL_JOIN`` or traceable sibling
         ``mlp || moe`` branches ending in independent ``ALG_C0_COMM`` AllReduces.
      2. Verifies identical instantiated communicator groups, Mazurkiewicz independence
         (``graph.are_independent``), and non-escaping intermediate observers between
         ``ar1`` and ``ar2``.
      3. Rewrites the 2 collectives + dual branch RMSNorms + join/post-FFN chain into
         ONE ``MG_OP_DUAL_CROSSING_NORM`` carrying ``EquivalenceWitness`` (``weak_bisim``
         and ``bounded_rounding``) and ``LoweringCertificate(uniform_barrier_ok=True, ...)``.
      4. Optionally collapses unmatched ``MG_OP_PARALLEL_JOIN`` post-FFN chains into
         ``SM120_OP_POST_FFN_CHAIN``.
    """

    def __init__(self, config: SasserCompileConfig | None = None) -> None:
        self.config = config or SasserCompileConfig()

    @staticmethod
    def _comm_groups_identical(ar1: IRNode, ar2: IRNode) -> tuple[bool, CollectiveEffect | None]:
        from .numerics_ir import _effective_collective_for_node

        c1 = _effective_collective_for_node(ar1)
        c2 = _effective_collective_for_node(ar2)
        if c1 is None or c2 is None:
            return False, None
        if (
            c1.alg_class != ALG_C0_COMM
            or c2.alg_class != ALG_C0_COMM
            or c1.kind != "allreduce"
            or c2.kind != "allreduce"
            or c1.red_op != c2.red_op
        ):
            return False, None
        exp1 = bool(ar1.attrs.get("explicit_tp2_p2p"))
        exp2 = bool(ar2.attrs.get("explicit_tp2_p2p"))
        if exp1 != exp2:
            return False, None
        if c1.group_name != c2.group_name:
            return False, None
        if (not exp1) and not c1.group_name:
            return False, None
        if (c1.group_ranks or c2.group_ranks) and c1.group_ranks != c2.group_ranks:
            return False, None
        if exp1 and c1.group_ranks and len(c1.group_ranks) != 2:
            return False, None
        if exp1 and ar1.attrs.get("device") != ar2.attrs.get("device"):
            return False, None
        id1 = ar1.attrs.get("instantiated_group_id")
        id2 = ar2.attrs.get("instantiated_group_id")
        if (id1 is not None or id2 is not None) and id1 != id2:
            return False, None
        if not exp1 and c1.group_name:
            try:
                from vllm.distributed import parallel_state as _ps

                if c1.group_name in _ps._groups:
                    grp = _ps._groups[c1.group_name]()
                    if grp is None:
                        return False, None
            except Exception:
                pass
        return True, c1

    @staticmethod
    def _has_intervening_or_escaping_observer(
        graph: MeshIRGraph,
        *,
        a1_idx: int,
        a2_idx: int,
        n1_idx: int,
        n2_idx: int,
        ar1_out: str,
        ar2_out: str,
        n1_out: str,
        n2_out: str,
        sum_idx: int,
    ) -> bool:
        from .numerics_ir import _effective_collective_for_node

        lo = min(a1_idx, a2_idx)
        hi = max(a1_idx, a2_idx)
        later_ar = hi
        later_norm = n2_idx if hi == a2_idx else n1_idx
        protected_outs = {ar1_out, ar2_out, n1_out, n2_out}
        # Collect pure second-branch values consumed internally before later_ar/later_norm.
        allowed_mid_consumers = {later_ar, later_norm, sum_idx}
        for k in range(lo + 1, hi):
            node = graph.nodes[k]
            if k in (n1_idx, n2_idx):
                continue
            if _effective_collective_for_node(node) is not None:
                return True
            if (node.effects.fence_scope or "NONE").upper() != "NONE":
                return True
            if node.effects.mutates:
                return True
            # Observer reading earlier collective result before coalesced barrier
            if any(r in protected_outs for r in list(node.inputs) + list(node.effects.reads) if r):
                return True
            # Ensure no intermediate produced between ar1 and ar2 escapes outside [lo, hi] / sum
            for out_nm in list(node.outputs) + list(node.effects.writes):
                if out_nm is None:
                    continue
                val = graph.values.get(out_nm)
                if val is not None and val.is_persistent:
                    return True
                for u in graph.users_of(out_nm):
                    if u not in allowed_mid_consumers and not (lo < u < hi):
                        return True
        return False

    def run(self, graph: MeshIRGraph) -> int:
        _assign_fork_branch_ids(graph)
        if not graph.preds or len(graph.preds) != len(graph.nodes):
            graph.build_partial_order()
        fork_pairs, enclosing_fork = graph._fork_structure()
        fork_by_join = {j_idx: (f_idx, reg_id) for f_idx, j_idx, reg_id in fork_pairs}

        rewrites = 0
        removed: set[int] = set()
        replacements: dict[int, IRNode] = {}
        dissolved_forks: list[tuple[int, int, int]] = []

        if self.config.enable_dual_p2p_post_ffn:
            for sum_idx, sum_node in enumerate(graph.nodes):
                if sum_idx in removed:
                    continue
                match = _match_post_ffn_chain_from_sum(graph, sum_idx, removed)
                if match is None:
                    continue
                n1_idx = graph.producer_of(match.h1_in)
                n2_idx = graph.producer_of(match.h2_in)
                if (
                    n1_idx is None
                    or n2_idx is None
                    or n1_idx == n2_idx
                    or n1_idx in removed
                    or n2_idx in removed
                ):
                    continue
                n1 = graph.nodes[n1_idx]
                n2 = graph.nodes[n2_idx]
                if (
                    n1.kind != MG_OP_RMS_NORM
                    or n2.kind != MG_OP_RMS_NORM
                    or n1.mg_dtype != MG_DTYPE_BF16
                    or n2.mg_dtype != MG_DTYPE_BF16
                    or not n1.inputs
                    or not n2.inputs
                    or n1.inputs[0] is None
                    or n2.inputs[0] is None
                    or n1.inputs[2] is None
                    or n2.inputs[2] is None
                    or int(n1.u[1]) != match.h_dim
                    or int(n2.u[1]) != match.h_dim
                    or abs(float(n1.f[0]) - match.eps) > 1e-12
                    or abs(float(n2.f[0]) - match.eps) > 1e-12
                ):
                    continue
                n1_users = [u for u in graph.users_of(match.h1_in) if u not in removed]
                n2_users = [u for u in graph.users_of(match.h2_in) if u not in removed]
                if n1_users != [sum_idx] or n2_users != [sum_idx]:
                    continue
                for vname in (match.h1_in, match.h2_in):
                    vobj = graph.values.get(vname)
                    if vobj is not None and vobj.is_persistent:
                        n1_idx = -1
                        break
                if n1_idx < 0:
                    continue

                ar1_out = n1.inputs[0]
                ar2_out = n2.inputs[0]
                a1_idx = graph.producer_of(ar1_out)
                a2_idx = graph.producer_of(ar2_out)
                if (
                    a1_idx is None
                    or a2_idx is None
                    or a1_idx == a2_idx
                    or a1_idx in removed
                    or a2_idx in removed
                ):
                    continue
                ar1 = graph.nodes[a1_idx]
                ar2 = graph.nodes[a2_idx]
                if (
                    [u for u in graph.users_of(ar1_out) if u not in removed] != [n1_idx]
                    or [u for u in graph.users_of(ar2_out) if u not in removed] != [n2_idx]
                ):
                    continue
                if any(
                    graph.values.get(nm) is not None and graph.values[nm].is_persistent
                    for nm in (ar1_out, ar2_out)
                ):
                    continue

                same_group, coll = self._comm_groups_identical(ar1, ar2)
                if not same_group or coll is None:
                    continue

                # Proven Mazurkiewicz independence (strict fork branches or sibling non-collective DAG)
                in_explicit_fork = sum_idx in fork_by_join
                if in_explicit_fork:
                    fork_idx, fork_reg = fork_by_join[sum_idx]
                    if (
                        enclosing_fork.get(a1_idx) != fork_idx
                        or enclosing_fork.get(a2_idx) != fork_idx
                        or ar1.branch_id == 0
                        or ar2.branch_id == 0
                        or ar1.branch_id == ar2.branch_id
                    ):
                        continue
                    indep_ok = graph.are_independent(a1_idx, a2_idx) and graph.are_independent(
                        n1_idx, n2_idx
                    )
                else:
                    indep_ok = graph.are_independent(
                        a1_idx, a2_idx, allow_shared_collective=True
                    ) and graph.are_independent(
                        n1_idx, n2_idx, allow_shared_collective=True
                    )
                if not indep_ok:
                    continue

                if self._has_intervening_or_escaping_observer(
                    graph,
                    a1_idx=a1_idx,
                    a2_idx=a2_idx,
                    n1_idx=n1_idx,
                    n2_idx=n2_idx,
                    ar1_out=ar1_out,
                    ar2_out=ar2_out,
                    n1_out=match.h1_in,
                    n2_out=match.h2_in,
                    sum_idx=sum_idx,
                ):
                    continue

                is_explicit_p2p = bool(ar1.attrs.get("explicit_tp2_p2p"))
                if len(ar1.inputs) < (2 if is_explicit_p2p else 1) or len(ar2.inputs) < (
                    2 if is_explicit_p2p else 1
                ):
                    continue
                h1_local = ar1.inputs[0]
                h1_peer = ar1.inputs[1] if is_explicit_p2p else None
                h2_local = ar2.inputs[0]
                h2_peer = ar2.inputs[1] if is_explicit_p2p else None
                if h1_local is None or h2_local is None:
                    continue
                if is_explicit_p2p and (h1_peer is None or h2_peer is None):
                    continue

                norm_post = graph.nodes[match.norm_post_idx]
                res_add = graph.nodes[match.res_add_idx]
                mul_node = graph.nodes[match.mul_idx] if match.mul_idx is not None else None
                next_norm = (
                    graph.nodes[match.next_norm_idx]
                    if match.next_norm_idx is not None
                    else None
                )
                cast_pts = [
                    "ar_sum_bf16",
                    "branch_rms_norm_bf16",
                    "crossing_sum_bf16",
                    "post_ffn_res_fp32_to_bf16",
                ]
                if match.scalar_in is not None:
                    cast_pts[-1] = "post_ffn_res_scalar_fp32_to_bf16"
                if match.next_out is not None:
                    cast_pts.append("next_input_norm_bf16")

                reads_tup = tuple(
                    x
                    for x in (
                        h1_local,
                        h1_peer,
                        h2_local,
                        h2_peer,
                        match.res_in,
                        n1.inputs[2],
                        n2.inputs[2],
                        match.w_post_in,
                        match.scalar_in,
                        match.w_next_in,
                    )
                    if x is not None
                )
                outputs: list[str | None] = (
                    [match.final_out, match.next_out]
                    if match.next_out is not None
                    else [match.final_out]
                )
                writes_tup = tuple(x for x in outputs if x is not None)
                sync_cert = {
                    "protocol": "publish_acquire_consume_retire",
                    "n_slots": 2,
                    "generation_cmp": "eq",
                    "group_name": coll.group_name,
                    "group_ranks": list(coll.group_ranks),
                    "coalesced_collectives": 2,
                    "explicit_tp2_p2p": is_explicit_p2p,
                    "retire_verified": True,
                    "sync_mode": "event" if is_explicit_p2p else "spin_retire",
                }
                coalesced_coll = CollectiveEffect(
                    kind="allreduce",
                    alg_class=ALG_C0_COMM,
                    red_op=coll.red_op,
                    group_ranks=coll.group_ranks,
                    group_name=coll.group_name,
                    payload_count=2,
                    sync_mode="event" if is_explicit_p2p else "spin_retire",
                )
                cert = LoweringCertificate(
                    node_idx=0,
                    witnesses=(
                        EquivalenceWitness(
                            kind="weak_bisim",
                            rule="product_monoid_ar_coalesce",
                            achieved_snr_db=52.0,
                            eps_kl=0.0,
                        ),
                        EquivalenceWitness(
                            kind="bounded_rounding",
                            rule="post_ffn_fp32_contract",
                            achieved_snr_db=52.0,
                            eps_kl=0.0,
                            cast_points=tuple(cast_pts),
                        ),
                    ),
                    uniform_barrier_ok=True,
                    p2p_sync_cert=sync_cert,
                    alignment_ok=True,
                )

                fork_fx_name = None
                if in_explicit_fork:
                    fork_idx, fork_reg = fork_by_join[sum_idx]
                    fork_fx_name = graph.nodes[fork_idx].attrs.get("fx_node")
                    dissolved_forks.append((fork_idx, sum_idx, fork_reg))
                    removed.add(fork_idx)

                fused = IRNode(
                    kind=MG_OP_DUAL_CROSSING_NORM,
                    mg_dtype=MG_DTYPE_BF16,
                    inputs=[
                        h1_local,
                        h1_peer,
                        h2_local,
                        h2_peer,
                        match.res_in,
                        n1.inputs[2],
                        n2.inputs[2],
                        match.w_post_in,
                        match.scalar_in,
                        match.w_next_in,
                    ],
                    outputs=outputs,
                    u=[
                        match.m_rows,
                        match.h_dim,
                        2,
                        int(is_explicit_p2p),
                        0,
                        0,
                        0,
                        0,
                    ],
                    f=[match.eps, 0.0, 0.0, 0.0],
                    region_id=0,
                    branch_id=0,
                    effects=EffectSpec(
                        reads=reads_tup,
                        writes=writes_tup,
                        collective=coalesced_coll,
                    ),
                    numerics=NumericsContract.BOUNDED_ROUNDING,
                    cert=cert,
                    attrs={
                        "sm120_op": SM120_OP_DUAL_P2P_AR_NORM_POST_FFN,
                        "explicit_tp2_p2p": is_explicit_p2p,
                        "group_name": coll.group_name,
                        "group_ranks": coll.group_ranks,
                        "payload_count": 2,
                        "sync_mode": sync_cert["sync_mode"],
                        "fx_fork_node": fork_fx_name,
                        "fx_ar1_node": ar1.attrs.get("fx_node"),
                        "fx_ar2_node": ar2.attrs.get("fx_node"),
                        "fx_n1_node": n1.attrs.get("fx_node"),
                        "fx_n2_node": n2.attrs.get("fx_node"),
                        "fx_sum_node": sum_node.attrs.get("fx_node"),
                        "fx_norm_post_node": norm_post.attrs.get("fx_node"),
                        "fx_res_add_node": res_add.attrs.get("fx_node"),
                        "fx_mul_node": (
                            mul_node.attrs.get("fx_node")
                            if mul_node is not None
                            else None
                        ),
                        "fx_final_node": (mul_node or res_add).attrs.get("fx_node"),
                        "fx_next_norm_node": (
                            next_norm.attrs.get("fx_node")
                            if next_norm is not None
                            else None
                        ),
                        "torch_dtype": match.torch_dtype,
                        "device": match.device,
                    },
                )
                replacements[match.final_idx] = fused
                removed.update((a1_idx, a2_idx, n1_idx, n2_idx, sum_idx, match.norm_post_idx, match.res_add_idx))
                if match.mul_idx is not None:
                    removed.add(match.mul_idx)
                if match.next_norm_idx is not None:
                    removed.add(match.next_norm_idx)
                removed.discard(match.final_idx)
                rewrites += 1

        # Collapse unmatched non-collective PARALLEL_JOIN chains (e.g. TP=1)
        if self.config.enable_post_ffn_chain:
            for sum_idx, sum_node in enumerate(graph.nodes):
                if sum_idx in removed or sum_node.kind != MG_OP_PARALLEL_JOIN:
                    continue
                match = _match_post_ffn_chain_from_sum(graph, sum_idx, removed)
                if match is None:
                    continue
                if _is_norm_of_allreduce(graph, match.h1_in, removed) or _is_norm_of_allreduce(
                    graph, match.h2_in, removed
                ):
                    continue
                fork_fx_name = None
                if sum_idx in fork_by_join:
                    fork_idx, fork_reg = fork_by_join[sum_idx]
                    fork_fx_name = graph.nodes[fork_idx].attrs.get("fx_node")
                    dissolved_forks.append((fork_idx, sum_idx, fork_reg))
                    removed.add(fork_idx)
                fused_chain = _build_post_ffn_chain_ir_node(graph, match)
                fused_chain.attrs["fx_fork_node"] = fork_fx_name
                replacements[match.final_idx] = fused_chain
                removed.update((match.sum_idx, match.norm_post_idx, match.res_add_idx))
                if match.mul_idx is not None:
                    removed.add(match.mul_idx)
                if match.next_norm_idx is not None:
                    removed.add(match.next_norm_idx)
                removed.discard(match.final_idx)
                rewrites += 1

        if removed or replacements:
            # Resolve dissolved fork value aliases (fork_out -> fork_in) cleanly
            fork_remaps: list[tuple[str, str]] = []
            dissolved_indices = {f for f, _j, _r in dissolved_forks}
            dissolved_spans = [(f, j) for f, j, _r in dissolved_forks]
            for f_idx in dissolved_indices:
                fn = graph.nodes[f_idx]
                if fn.outputs and fn.outputs[0] is not None and fn.inputs and fn.inputs[0] is not None:
                    fork_remaps.append((fn.outputs[0], fn.inputs[0]))

            new_nodes: list[IRNode] = []
            for i, n in enumerate(graph.nodes):
                if i in removed:
                    continue
                rep = replacements.get(i, n)
                if any(f < i < j for f, j in dissolved_spans):
                    rep.region_id = 0
                    rep.branch_id = 0
                new_nodes.append(rep)
            graph.nodes = new_nodes
            for old_nm, new_nm in fork_remaps:
                graph.replace_all_uses(old_nm, new_nm)
            graph.preds = {}

        graph.pass_log.append(
            f"PassCoalesceParallelCollectivesAndNorms(rewrites={rewrites})"
        )
        return rewrites


class PassCancelRedundantCastsAndFills:
    """Eliminates dead pure zero-fills in IR telemetry without altering live FX operands."""

    def run(self, graph: MeshIRGraph) -> int:
        removed: set[int] = set()
        cancelled = 0
        for i, node in enumerate(graph.nodes):
            if node.kind not in (MG_OP_ELEMENTWISE, SM120_OP_OPAQUE_USE):
                continue
            op_name = str(node.attrs.get("op_name", ""))
            if "zeros" not in op_name or not node.outputs or node.outputs[0] is None:
                continue
            out_name = node.outputs[0]
            val = graph.values.get(out_name)
            if val is not None and val.is_persistent:
                continue
            if not graph.users_of(out_name):
                removed.add(i)
                cancelled += 1

        if removed:
            graph.nodes = [n for i, n in enumerate(graph.nodes) if i not in removed]
            graph.preds = {}
        graph.pass_log.append(f"PassCancelRedundantCastsAndFills(cancelled={cancelled})")
        return cancelled


def _plan_prepacked_block_split(
    graph: MeshIRGraph, config: SasserCompileConfig
) -> None:
    """Run MeshIR tier planning for FX calls whose calibrated weights are already packed."""
    planner = PassAutoBlockSplitLinear(registry=config.registry)
    rewrites = 0
    for node in graph.nodes:
        if node.kind != SM120_OP_BLOCK_SPLIT_GEMV:
            continue
        _, n, k, k_fp4, k_mid, k_hp, mid_codec_id, _ = node.u
        if not block_split_tiled_shape_supported(k, k_fp4, k_mid, k_hp, n):
            continue
        # FP8 rowwise preparation stages BF16 before quantization. Its physical
        # weight layout is carried by the FX ABI, separately from this pack view.
        mid_codec = StorageCodec.BF16
        if k_mid and mid_codec_id >= 0:
            try:
                codec = from_abi_id(mid_codec_id, "sm120_wcodec_cu").storage_codec
            except ValueError:
                continue
            if codec is None:
                continue
            mid_codec = codec
        x_name = node.inputs[0]
        assert x_name is not None
        act = graph.values[x_name]
        shard = node.attrs.get("activation_shard")
        tp_size, tp_rank = (
            (shard.tp_size, shard.tp_rank) if isinstance(shard, ShardSpec) else (1, 0)
        )
        plan = AS5BlockSplitPlan(
            k_total=k * tp_size,
            k_local=k,
            k_bulk=k_fp4,
            k_mid=k_mid,
            k_hp=k_hp,
            bulk_codec=StorageCodec.NVFP4,
            mid_codec=mid_codec,
            hp_codec=StorageCodec.BF16,
            tp_size=tp_size,
            tp_rank=tp_rank,
            perm_indices=node.attrs.get("perm_indices", ()),
            predicted_us=0.0,
            predicted_snr_db=0.0,
        )
        inputs = node.inputs
        logical = replace(
            node,
            kind=MG_OP_LINEAR,
            attrs={
                "block_split": True,
                "block_split_plan": plan,
                "perm_buf": inputs[1],
                "w_bulk_buf": inputs[2],
                "s_bulk_buf": inputs[3],
                "w_mid_buf": inputs[7] if mid_codec_id >= 0 else inputs[5],
                "s_mid_buf": inputs[8] if mid_codec_id >= 0 else inputs[6],
                "w_hp_buf": inputs[9],
                "softcap": node.f[0],
            },
        )
        # The logical pack and GEMMs are realized by one certified runtime op;
        # their virtual intermediates must never enter the FX allocation plan.
        transient = MeshIRGraph([logical], {act.name: act})
        rewrites += planner.run(transient)
        pack = transient.nodes[0]
        if pack.kind == MG_OP_BLOCK_SPLIT_PACK:
            node.attrs["block_split_plan"] = pack.attrs["block_split_plan"]
            node.u[2:6] = pack.u[1:5]
    graph.pass_log.append(f"PassAutoBlockSplitLinear(rewrites={rewrites})")


class PassSelectSm120Lowering:
    """Roofline/shape-driven lowering target selector for SM120 native kernels (fail-closed)."""

    def __init__(self, config: SasserCompileConfig) -> None:
        self.config = config

    def run(self, graph: MeshIRGraph) -> int:
        selected = 0
        rejected = 0
        bf16_spec = next(s for s in self.config.registry if s.codec == StorageCodec.BF16)
        for node in graph.nodes:
            dev = node.attrs.get("device")
            if self.config.require_sm120_device and not is_sm120_cuda_device(dev):
                node.attrs["lowering_target"] = LoweringTarget.REJECTED
                node.attrs["rejection_reason"] = (
                    f"require_sm120_device=True but device={dev!r} is not SM120 CUDA"
                )
                rejected += int(node.kind in _SM120_LOWERABLE_CANDIDATE_KINDS)
                continue

            if node.kind == SM120_OP_FUSED_ADD_RMS_NORM:
                h = int(node.u[1])
                if (
                    self.config.enable_fused_add_rmsnorm
                    and node.mg_dtype == MG_DTYPE_BF16
                    and h > 0
                    and _is_sm120_tile_aligned(h, node)
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    node.attrs.pop("rejection_reason", None)
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"fused_add_rmsnorm ineligible (enabled={self.config.enable_fused_add_rmsnorm}, "
                        f"dtype={node.mg_dtype}, h={h}, tile_aligned={_is_sm120_tile_aligned(h, node)})"
                    )
                    rejected += 1
            elif node.kind == SM120_OP_P2P_AR_ADD_RMS_NORM:
                h = int(node.u[1])
                if (
                    self.config.enable_tp2_p2p_ar_rmsnorm
                    and node.mg_dtype == MG_DTYPE_BF16
                    and h > 0
                    and _is_sm120_tile_aligned(h, node)
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    node.attrs.pop("rejection_reason", None)
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"p2p_ar_add_rmsnorm ineligible (enabled={self.config.enable_tp2_p2p_ar_rmsnorm}, "
                        f"dtype={node.mg_dtype}, h={h}, tile_aligned={_is_sm120_tile_aligned(h, node)})"
                    )
                    rejected += 1
            elif node.kind in (MG_OP_DUAL_CROSSING_NORM, SM120_OP_DUAL_P2P_AR_NORM_POST_FFN):
                h = int(node.u[1])
                if (
                    self.config.enable_dual_p2p_post_ffn
                    and node.mg_dtype == MG_DTYPE_BF16
                    and 0 < h <= GLUE_MAX_H
                    and _is_sm120_tile_aligned(h, node)
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    node.attrs.pop("rejection_reason", None)
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"dual_p2p_post_ffn ineligible (enabled={self.config.enable_dual_p2p_post_ffn}, "
                        f"dtype={node.mg_dtype}, h={h}, max_h={GLUE_MAX_H}, "
                        f"tile_aligned={_is_sm120_tile_aligned(h, node)})"
                    )
                    rejected += 1
            elif node.kind == SM120_OP_POST_FFN_CHAIN:
                h = int(node.u[1])
                if (
                    self.config.enable_post_ffn_chain
                    and node.mg_dtype == MG_DTYPE_BF16
                    and 0 < h <= GLUE_MAX_H
                    and _is_sm120_tile_aligned(h, node)
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    node.attrs.pop("rejection_reason", None)
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"post_ffn_chain ineligible (enabled={self.config.enable_post_ffn_chain}, "
                        f"dtype={node.mg_dtype}, h={h}, max_h={GLUE_MAX_H}, "
                        f"tile_aligned={_is_sm120_tile_aligned(h, node)})"
                    )
                    rejected += 1
            elif node.kind == SM120_OP_SKINNY_GEMV_BF16:
                m, n_out, k_in = int(node.u[0]), int(node.u[1]), int(node.u[2])
                pred_m = m if m > 0 else 1
                pred_us = bf16_spec.linear_time_us(pred_m, n_out, k_in)
                node.attrs["predicted_us"] = round(pred_us, 3)
                m_ok = (1 <= m <= self.config.max_skinny_gemv_m) or (
                    m == -1
                    and self.config.allow_symbolic_batch
                    and self.config.max_skinny_gemv_m >= 4
                )
                if (
                    self.config.enable_skinny_gemv
                    and m_ok
                    and _is_sm120_tile_aligned(k_in, node)
                    and k_in >= self.config.min_skinny_gemv_k
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    node.attrs.pop("rejection_reason", None)
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"skinny_gemv_bf16 ineligible (enabled={self.config.enable_skinny_gemv}, "
                        f"m={m}, m_ok={m_ok}, k={k_in}, min_k={self.config.min_skinny_gemv_k}, "
                        f"tile_aligned={_is_sm120_tile_aligned(k_in, node)})"
                    )
                    rejected += 1
            elif node.kind in (SM120_OP_BLOCK_SPLIT_GEMV, SM120_OP_BLOCK_SPLIT_TILED):
                m, n, k, k_fp4, k_mid, k_hp, mid_codec_id, _ = node.u
                plan = node.attrs.get("block_split_plan")
                node.attrs["lowering_target"] = LoweringTarget.REJECTED
                if plan is None:
                    node.attrs["rejection_reason"] = (
                        f"block_split missing plan (m={m}, n={n}, k={k}, mid_codec_id={mid_codec_id})"
                    )
                    rejected += 1
                    continue
                symbolic_m = m == -1 and self.config.allow_symbolic_batch
                if (
                    symbolic_m
                    and node.f[0] == 0.0
                    and node.attrs["tiled_buffers_ok"]
                    and (
                        mid_codec_id == -1
                        or select_block_split_tc_profile(
                            BLOCK_SPLIT_TILED_MAX_M + 1,
                            n,
                            k_fp4,
                            k_mid,
                            k_hp,
                            mid_codec_id,
                        )
                        is not None
                    )
                ):
                    node.kind = SM120_OP_BLOCK_SPLIT_TILED
                    node.attrs["dynamic_max_tiled_m"] = (
                        self.config.max_block_split_tiled_m
                    )
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    node.attrs.pop("rejection_reason", None)
                    node.numerics = NumericsContract.APPROX_VARIANT
                elif (
                    (1 <= m <= 4 or symbolic_m)
                    and mid_codec_id == -1
                    and k <= BLOCK_SPLIT_SASS_MAX_K
                    and _is_sm120_tile_aligned(k_hp, node, allow_zero=True)
                    and node.f[0] == 0.0
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    node.attrs.pop("rejection_reason", None)
                elif node.attrs["tiled_buffers_ok"]:
                    profile = select_block_split_tc_profile(
                        m, n, k_fp4, k_mid, k_hp, mid_codec_id
                    )
                    if profile is not None:
                        node.kind = SM120_OP_BLOCK_SPLIT_TILED
                        node.attrs["implementation_profile"] = profile
                        node.attrs["lowering_target"] = (
                            LoweringTarget.SM120_CERTIFIED_TC_CUDA
                        )
                        node.attrs.pop("rejection_reason", None)
                        node.cert = LoweringCertificate(
                            node_idx=-1,
                            workspace_scope_id=profile.recipe_id,
                            witnesses=(
                                EquivalenceWitness(
                                    kind="bounded_rounding",
                                    rule="sm120_block_split_tc_wire"
                                    if node.attrs["skip_fwd_fwht"]
                                    else "sm120_block_split_tc",
                                    achieved_snr_db=0.0,
                                    cast_points=("tier_bf16",),
                                ),
                            ),
                        )
                    elif (
                        1 <= m <= self.config.max_block_split_tiled_m
                        and mid_codec_id == -1
                    ):
                        node.kind = SM120_OP_BLOCK_SPLIT_TILED
                        node.attrs["lowering_target"] = (
                            LoweringTarget.SM120_LITERAL_SASS
                        )
                        node.attrs.pop("rejection_reason", None)
                        node.numerics = NumericsContract.APPROX_VARIANT
                        node.cert = LoweringCertificate(
                            node_idx=-1,
                            witnesses=(
                                EquivalenceWitness(
                                    kind="approx_variant",
                                    rule="sm120_block_split_tiled_w4a16_w8a16",
                                    achieved_snr_db=0.0,
                                    cast_points=("fwht_bf16", "output_bf16"),
                                ),
                            ),
                        )
                if node.attrs["lowering_target"] == LoweringTarget.REJECTED:
                    node.attrs["rejection_reason"] = (
                        f"block_split outside SM120 admission (m={m}, n={n}, k={k}, "
                        f"k_fp4={k_fp4}, k_mid={k_mid}, k_hp={k_hp}, mid_codec_id={mid_codec_id})"
                    )
                    rejected += 1
                else:
                    selected += 1
            elif node.kind in (
                MG_OP_DRAFT_GATHER_GQA_FWD,
                MG_OP_DRAFT_GATHER_GQA_BWD,
                MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
            ):
                d_head = int(node.u[4]) if len(node.u) > 4 else 0
                d_ok = d_head in (0, 64, 128, 256, 512)
                if self.config.enable_sm120_draft_kernels and d_ok:
                    node.attrs["lowering_target"] = LoweringTarget.SM120_CERTIFIED_TC_CUDA
                    node.attrs["backend"] = "sm120_einsum_backend"
                    node.attrs.pop("rejection_reason", None)
                    node.cert = LoweringCertificate(
                        node_idx=-1,
                        workspace_scope_id="sm120_draft_arena",
                        witnesses=(
                            EquivalenceWitness(
                                kind="bounded_rounding",
                                rule=f"sm120_draft_gqa_mma_op_{int(node.kind)}",
                                achieved_snr_db=0.0,
                                cast_points=("bf16_mma_fp32_accum",),
                            ),
                        ),
                    )
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"draft_gather_gqa ineligible (enabled={self.config.enable_sm120_draft_kernels}, "
                        f"d_head={d_head})"
                    )
                    rejected += 1
            elif node.kind == MG_OP_LM_HEAD_TOPK_CE_BWD:
                if self.config.enable_sm120_draft_kernels:
                    node.attrs["lowering_target"] = LoweringTarget.SM120_CERTIFIED_TC_CUDA
                    node.attrs["backend"] = "sm120_einsum_backend"
                    node.attrs.pop("rejection_reason", None)
                    node.cert = LoweringCertificate(
                        node_idx=-1,
                        workspace_scope_id="sm120_draft_arena",
                        witnesses=(
                            EquivalenceWitness(
                                kind="bounded_rounding",
                                rule="sm120_lm_head_topk_ce_l2_1pass_mma",
                                achieved_snr_db=0.0,
                                cast_points=("bf16_mma_fp32_online_lse",),
                            ),
                        ),
                    )
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        "lm_head_topk_ce_bwd disabled (enable_sm120_draft_kernels=False)"
                    )
                    rejected += 1
            elif node.kind == MG_OP_OPT_ADAMW:
                if self.config.enable_sm120_draft_kernels:
                    node.attrs["lowering_target"] = LoweringTarget.SM120_CERTIFIED_TC_CUDA
                    node.attrs["backend"] = "sm120_einsum_backend"
                    node.attrs.pop("rejection_reason", None)
                    node.cert = LoweringCertificate(
                        node_idx=-1,
                        workspace_scope_id="sm120_draft_arena",
                        witnesses=(
                            EquivalenceWitness(
                                kind="bounded_rounding",
                                rule="sm120_fused_adamw_u4_single_launch",
                                achieved_snr_db=0.0,
                                cast_points=("fp32_decoupled_adamw",),
                            ),
                        ),
                    )
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        "opt_adamw disabled (enable_sm120_draft_kernels=False)"
                    )
                    rejected += 1
            elif node.kind == MG_OP_OPT_MUON_NS:
                if self.config.enable_sm120_draft_kernels:
                    node.attrs["lowering_target"] = LoweringTarget.SM120_CERTIFIED_TC_CUDA
                    node.attrs["backend"] = "sm120_einsum_backend"
                    node.attrs.pop("rejection_reason", None)
                    node.cert = LoweringCertificate(
                        node_idx=-1,
                        workspace_scope_id="sm120_draft_arena",
                        witnesses=(
                            EquivalenceWitness(
                                kind="bounded_rounding",
                                rule="sm120_fused_muon_ns_bf16_fp8_mma",
                                achieved_snr_db=0.0,
                                cast_points=("bf16_fp8_mma_polar_express_ns",),
                            ),
                        ),
                    )
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        "opt_muon_ns disabled (enable_sm120_draft_kernels=False)"
                    )
                    rejected += 1
            else:
                node.attrs.setdefault("lowering_target", LoweringTarget.REJECTED)
                if node.attrs["lowering_target"] == LoweringTarget.REJECTED:
                    node.attrs.setdefault(
                        "rejection_reason",
                        f"no_sm120_lowering_rule_for_kind={int(node.kind)}",
                    )

        graph.pass_log.append(
            f"PassSelectSm120Lowering(selected={selected}, rejected={rejected})"
        )
        return selected


class PassPlanTransientArena:
    """Wave-colored transient interval packing via ``solve_unified_page_table``."""

    @staticmethod
    def _aligned_transient_nbytes(
        name: str,
        val: IRValue,
        tile_value_extents: dict[str, tuple[int, int]],
    ) -> int:
        nbytes = int(val.nbytes)
        ext = tile_value_extents.get(name)
        if ext is None or not val.shape:
            return nbytes
        valid_ext, aligned_ext = int(ext[0]), int(ext[1])
        last_dim = val.shape[-1]
        if (
            aligned_ext > valid_ext > 0
            and isinstance(last_dim, int)
            and last_dim == valid_ext
        ):
            if nbytes % valid_ext == 0:
                aligned_nb = (nbytes // valid_ext) * aligned_ext
            else:
                itemsize = 2 if val.mg_dtype in (MG_DTYPE_BF16, MG_DTYPE_F16) else 4
                rows = (
                    math.prod(int(d) for d in val.shape[:-1])
                    if len(val.shape) > 1
                    else 1
                )
                aligned_nb = rows * aligned_ext * itemsize
            return max(nbytes, aligned_nb)
        return nbytes

    def run(
        self,
        graph: MeshIRGraph,
        *,
        scope_id: str = "sm120_fx_arena",
        stream_key: str = "default",
        capture_safe: bool = True,
        align: int = 256,
    ) -> ArenaSlotPlan:
        graph.build_partial_order()
        first_birth: dict[str, int] = {}
        escaped: set[str] = set()

        for name, val in graph.values.items():
            if val.is_persistent and val.buf_kind != MG_BUF_WEIGHT:
                escaped.add(name)

        for idx, node in enumerate(graph.nodes):
            if node.attrs.get("is_graph_output"):
                for inp in node.inputs:
                    if inp is not None:
                        escaped.add(inp)
                        escaped.add(graph._root_buffer_name(inp))
            for out_name in list(node.outputs) + list(node.effects.writes):
                if out_name is not None and out_name not in first_birth:
                    first_birth[out_name] = idx
            for inp_name in (
                list(node.inputs)
                + list(node.effects.reads)
                + list(node.effects.mutates)
            ):
                if inp_name is not None and inp_name not in first_birth:
                    # Used before producer in IR (escaped/external) -> do not alias
                    escaped.add(inp_name)

        # Propagate escapes up alias_of chains so root buffers of escaped aliases are excluded.
        for name, val in graph.values.items():
            if name in escaped or val.is_persistent:
                root = graph._root_buffer_name(name)
                if root in graph.values and graph.values[root].buf_kind != MG_BUF_WEIGHT:
                    escaped.add(root)

        tile_value_extents: dict[str, tuple[int, int]] = dict(
            graph.metadata.get("tile_value_extents", {})
        )
        cand_nbytes: dict[str, int] = {}
        for name, val in graph.values.items():
            if (
                val.buf_kind != MG_BUF_TRANSIENT
                or val.is_persistent
                or val.alias_of is not None
                or val.nbytes <= 0
                or name in escaped
                or val.mem_scope in (MemScope.KV_POOL, MemScope.DEVICE_EPOCH_STATE)
            ):
                continue
            if first_birth.get(name) is not None:
                cand_nbytes[name] = self._aligned_transient_nbytes(
                    name, val, tile_value_extents
                )

        eff_align = max(1, int(align))
        pt_plan: UnifiedPageTablePlan | None = None
        slot_members: list[list[str]] = []
        slot_sizes: list[int] = []
        slot_page_starts: list[int] = []
        val_to_slot: dict[str, int] = {}
        raw_bytes = sum(cand_nbytes.values())

        if cand_nbytes:
            # Build a lightweight shadow graph so solve_unified_page_table packs ONLY
            # the valid transient candidates with tile-aligned sizes and exact
            # P2P_VISIBLE / PARALLEL_FORK death lifetimes without mutating graph.nodes.
            closure = graph._transitive_preds()
            fork_pairs, enclosing_fork = graph._fork_structure()
            fork_to_join = {f_idx: j_idx for f_idx, j_idx, _ in fork_pairs}
            extra_reads_at_op: dict[int, list[str]] = {}
            for nm in cand_nbytes:
                birth, deaths, _never_dies = graph._value_birth_and_deaths(
                    nm, closure, fork_pairs
                )
                for d_op in deaths:
                    extra_reads_at_op.setdefault(d_op, []).append(nm)
                if birth is not None:
                    enc = enclosing_fork.get(birth)
                    if enc is not None and graph.nodes[birth].branch_id != 0:
                        j_idx = fork_to_join.get(enc)
                        if j_idx is not None:
                            extra_reads_at_op.setdefault(j_idx, []).append(nm)

            shadow_vals: dict[str, IRValue] = {}
            for nm, val in graph.values.items():
                is_cand = nm in cand_nbytes
                shadow_vals[nm] = IRValue(
                    nm,
                    val.shape,
                    val.mg_dtype,
                    cand_nbytes[nm] if is_cand else val.nbytes,
                    buf_kind=val.buf_kind,
                    is_persistent=not is_cand,
                    alias_of=val.alias_of,
                    alias_byte_off=val.alias_byte_off,
                    buf_id=-1,
                    mem_scope=val.mem_scope,
                )

            shadow_nodes: list[IRNode] = []
            for idx, nd in enumerate(graph.nodes):
                seen_in: set[str] = set()
                s_in: list[str | None] = []
                for nm in (
                    list(nd.inputs)
                    + list(nd.effects.reads)
                    + list(nd.effects.mutates)
                    + extra_reads_at_op.get(idx, [])
                ):
                    if nm is not None and nm in shadow_vals and nm not in seen_in:
                        seen_in.add(nm)
                        s_in.append(nm)
                seen_out: set[str] = set()
                s_out: list[str | None] = []
                for nm in (
                    list(nd.outputs)
                    + list(nd.effects.writes)
                    + list(nd.effects.mutates)
                ):
                    if nm is not None and nm in shadow_vals and nm not in seen_out:
                        seen_out.add(nm)
                        s_out.append(nm)
                shadow_nodes.append(
                    IRNode(nd.kind, nd.mg_dtype, inputs=s_in, outputs=s_out)
                )

            shadow_graph = MeshIRGraph(nodes=shadow_nodes, values=shadow_vals)
            pt_plan = solve_unified_page_table(
                shadow_graph,
                page_bytes=eff_align,
                pack_op_scratch=False,
            )
            graph.metadata["unified_page_table_plan"] = pt_plan

            ordered_entries = sorted(
                (ent for nm, ent in pt_plan.entries.items() if nm in cand_nbytes),
                key=lambda e: (e.page_start, e.first_op, -e.nbytes, e.name),
            )
            for ent in ordered_entries:
                nm = ent.name
                nb = cand_nbytes[nm]
                assigned = -1
                # Prefer reusing a slot with the exact wave-colored page_start.
                for s_idx, members in enumerate(slot_members):
                    if slot_page_starts[s_idx] == ent.page_start and not any(
                        graph.is_co_reachable(nm, other) for other in members
                    ):
                        assigned = s_idx
                        members.append(nm)
                        slot_sizes[s_idx] = max(slot_sizes[s_idx], nb)
                        break
                if assigned < 0:
                    for s_idx, members in enumerate(slot_members):
                        if not any(
                            graph.is_co_reachable(nm, other) for other in members
                        ):
                            assigned = s_idx
                            members.append(nm)
                            slot_sizes[s_idx] = max(slot_sizes[s_idx], nb)
                            break
                if assigned < 0:
                    assigned = len(slot_members)
                    slot_members.append([nm])
                    slot_sizes.append(nb)
                    slot_page_starts.append(ent.page_start)
                val_to_slot[nm] = assigned
                graph.values[nm].buf_id = assigned

        offset = 0
        slot_specs: list[WorkspaceSlotSpec] = []
        for s_idx, size in enumerate(slot_sizes):
            offset = (offset + eff_align - 1) & ~(eff_align - 1)
            members_t = tuple(slot_members[s_idx])
            slot_scope = (
                MemScope.P2P_VISIBLE
                if any(
                    graph.values[m].mem_scope == MemScope.P2P_VISIBLE
                    for m in members_t
                )
                else MemScope.TRANSIENT_ARENA
            )
            slot_specs.append(
                WorkspaceSlotSpec(
                    slot_id=s_idx,
                    byte_offset=offset,
                    nbytes=size,
                    align=eff_align,
                    value_names=members_t,
                    mem_scope=slot_scope,
                )
            )
            offset += size

        # Reserve static aligned scratch slots for SM120 draft ops (zero per-step HBM allocs!)
        draft_scratch_ops = (
            MG_OP_DRAFT_GATHER_GQA_FWD,
            MG_OP_DRAFT_GATHER_GQA_BWD,
            MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
            MG_OP_LM_HEAD_TOPK_CE_BWD,
            MG_OP_OPT_MUON_NS,
        )
        draft_scratch_max = 0
        draft_scratch_nodes: list[IRNode] = []
        for node in graph.nodes:
            if (
                node.kind in draft_scratch_ops
                and node.attrs.get("lowering_target") == LoweringTarget.SM120_CERTIFIED_TC_CUDA
            ):
                sb = int(node.attrs.get("scratch_bytes", 0))
                if sb > 0:
                    draft_scratch_max = max(draft_scratch_max, sb)
                    draft_scratch_nodes.append(node)
        if draft_scratch_max > 0 and draft_scratch_nodes:
            # Draft ops execute sequentially on the graph stream and can safely alias
            # a single bounded aligned scratch slot (always < 4 MiB for LM head).
            offset = (offset + eff_align - 1) & ~(eff_align - 1)
            draft_slot_id = len(slot_specs)
            aligned_sb = (draft_scratch_max + eff_align - 1) & ~(eff_align - 1)
            slot_specs.append(
                WorkspaceSlotSpec(
                    slot_id=draft_slot_id,
                    byte_offset=offset,
                    nbytes=aligned_sb,
                    align=eff_align,
                    value_names=("__sm120_draft_scratch",),
                    mem_scope=MemScope.TRANSIENT_ARENA,
                )
            )
            slot_sizes.append(aligned_sb)
            for node in draft_scratch_nodes:
                node.attrs["workspace_slot_id"] = draft_slot_id
                node.attrs["workspace_byte_offset"] = offset
                node.attrs["workspace_nbytes"] = aligned_sb
            offset += aligned_sb

        workspace_plan = ScopedWorkspacePlan(
            scope_id=scope_id,
            stream_key=stream_key,
            capture_safe=capture_safe,
            total_bytes=offset,
            slots=tuple(slot_specs),
            escaped_values=tuple(sorted(escaped)),
        )
        workspace_plan.validate(graph)

        for idx, node in enumerate(graph.nodes):
            if node.cert is None:
                w_kind = (
                    "weak_bisim"
                    if node.numerics == NumericsContract.BIT_EXACT
                    else "bounded_rounding"
                )
                node.cert = LoweringCertificate(
                    node_idx=idx,
                    witnesses=(
                        EquivalenceWitness(
                            kind=w_kind,
                            rule=f"sm120_ir_op_{node.kind}",
                        ),
                    ),
                    uniform_barrier_ok=True,
                    alignment_ok=True,
                    workspace_scope_id=scope_id,
                )
            else:
                node.cert = replace(
                    node.cert,
                    node_idx=idx,
                    workspace_scope_id=node.cert.workspace_scope_id or scope_id,
                )

        plan = ArenaSlotPlan(
            value_to_slot=val_to_slot,
            slot_sizes=slot_sizes,
            raw_transient_bytes=raw_bytes,
            aliased_arena_bytes=sum(slot_sizes),
            escaped_values=tuple(sorted(escaped)),
            workspace_plan=workspace_plan,
            page_table_plan=pt_plan,
        )
        graph.pass_log.append(
            f"PassPlanTransientArena(slots={len(slot_sizes)}, "
            f"raw={raw_bytes}, aliased={plan.aliased_arena_bytes}, "
            f"pt_pages={pt_plan.total_pages if pt_plan is not None else 0}, "
            f"scope={scope_id})"
        )
        return plan


def run_sm120_ir_pipeline(
    graph: MeshIRGraph,
    config: SasserCompileConfig | None = None,
) -> tuple[MeshIRGraph, ArenaSlotPlan]:
    """Execute the complete feed-forward SM120 IR pass pipeline."""
    cfg = config or SasserCompileConfig()
    PassTileAlgebraify(SM120_TILE_ALGEBRA).run(graph)
    PassMatchStereotypicalPatterns(cfg).run(graph)
    _plan_prepacked_block_split(graph, cfg)
    PassLowerCodecExpr().run(graph)
    PassRewriteRecurrentCarry(enable_auto_residual_chains=cfg.enable_auto_residual_carry).run(graph)
    PassTypeRecurrentCodecs().run(graph)
    PassHoistOrthoBasisTransforms().run(graph)
    PassCancelOrthogonalTransforms().run(graph)
    PassCancelRedundantCastsAndFills().run(graph)
    PassSelectExecCodomain(node_arch=cfg.node_arch).run(graph)
    PassTileAlgebraify(SM120_TILE_ALGEBRA).run(graph)
    PassSelectSm120Lowering(cfg).run(graph)
    PassHoistTransientBuffers().run(graph)
    PassBuildPartialOrderAndEffects().run(graph)
    PassCoalesceCollectivesAndScheduleStreams().run(graph)
    PassCoalesceParallelCollectivesAndNorms(cfg).run(graph)
    PassSelectSm120Lowering(cfg).run(graph)
    PassBuildPartialOrderAndEffects().run(graph)
    arena_plan = PassPlanTransientArena().run(graph)
    return graph, arena_plan


# ---- Topological & Aliasing Legality Helpers for FX Graph Rewriting ----


def _fx_node_order(graph: fx.Graph) -> dict[fx.Node, int]:
    return {n: idx for idx, n in enumerate(graph.nodes)}


def _has_mutation_between(
    graph_nodes: list[fx.Node], start_idx: int, end_idx: int
) -> bool:
    for idx in range(start_idx + 1, end_idx):
        if _is_potentially_mutating(graph_nodes[idx]):
            return True
    return False


def _choose_post_ffn_insertion_point(
    graph_nodes: list[fx.Node],
    order: dict[fx.Node, int],
    *,
    earliest_src: fx.Node,
    replaced_chain: tuple[fx.Node, ...],
    final_fx: fx.Node,
    next_norm_fx: fx.Node | None,
    base_inputs: tuple[fx.Node, ...],
    w_next_fx: fx.Node | None,
) -> tuple[fx.Node | None, bool]:
    """Choose safe FX insertion point for post-FFN / dual-P2P fusion.

    Prefers inserting before ``final_fx`` when ``w_next_fx`` precedes it so raw
    ``final_fx`` fanout (such as ``TARGET_LAYERS`` capture between Layer L and
    Layer L+1 ``input_layernorm``) survives cleanly without use-before-def.
    """
    start_idx = order[earliest_src]
    final_idx = order[final_fx]
    if start_idx >= final_idx:
        return None, False
    final_val = final_fx.meta.get("val")
    if isinstance(final_val, torch.Tensor):
        try:
            if not bool(final_val.is_contiguous()):
                return None, False
        except Exception:
            return None, False
    chain_set = set(replaced_chain)
    if any(inp in chain_set for inp in base_inputs):
        return None, False

    if next_norm_fx is not None and w_next_fx is not None:
        next_idx = order[next_norm_fx]
        if (
            next_idx > final_idx
            and w_next_fx not in chain_set
            and not _has_mutation_between(graph_nodes, start_idx, next_idx)
        ):
            all_inputs = (*base_inputs, w_next_fx)
            if all(order[inp] < final_idx for inp in all_inputs):
                return final_fx, True
            if all(order[inp] < next_idx for inp in all_inputs) and all(
                order[u] > next_idx for u in final_fx.users if u is not next_norm_fx
            ):
                return next_norm_fx, True

    if all(order[inp] < final_idx for inp in base_inputs) and not _has_mutation_between(
        graph_nodes, start_idx, final_idx
    ):
        return final_fx, False
    return None, False


def _can_safely_fuse_at_norm(
    graph_nodes: list[fx.Node],
    order: dict[fx.Node, int],
    *,
    earliest_src: fx.Node,
    add_fx: fx.Node,
    norm_fx: fx.Node,
    fused_inputs: tuple[fx.Node, ...],
) -> bool:
    """Prove inserting fused op before ``norm_fx`` creates no cycles, use-before-def, or mutation reorder."""
    start_idx = order[earliest_src]
    norm_idx = order[norm_fx]
    if start_idx >= norm_idx:
        return False
    # Reject self-referential weight/input (e.g. rms_norm(add, add)) that would cycle on replace
    if add_fx in fused_inputs or earliest_src in fused_inputs:
        return False
    # Preserve residual memory layout: fused kernel produces contiguous residual
    add_val = add_fx.meta.get("val")
    if isinstance(add_val, torch.Tensor):
        try:
            if not bool(add_val.is_contiguous()):
                return False
        except Exception:
            return False
    # All inputs to the fused op must strictly precede norm_fx
    if any(order[inp] >= norm_idx for inp in fused_inputs):
        return False
    # No mutating op between earliest fused node and norm_fx (prevents reading post-mutation alias!)
    if _has_mutation_between(graph_nodes, start_idx, norm_idx):
        return False
    # Every OTHER user of add_fx (besides norm_fx) must strictly follow norm_fx so replacing
    # add_fx with getitem(fused, 1) inserted before norm_fx never creates use-before-def or a cycle!
    for user in add_fx.users:
        if user is norm_fx:
            continue
        if order[user] <= norm_idx:
            return False
    return True


# ---- Direct FX Graph Rewriter (Zero PyTorch Inductor on Hot Path) ----


def _make_empty_bf16_node(
    graph: fx.Graph, ref_fx: fx.Node, val_like: torch.Tensor | None
) -> fx.Node:
    node = graph.call_function(torch.ops.aten.new_empty.default, args=(ref_fx, (0,)))
    if isinstance(val_like, torch.Tensor):
        node.meta["val"] = val_like.new_empty((0,))
    return node


_COLLECTIVE_SUBSTRINGS = (
    "all_reduce",
    "allreduce",
    "all_gather",
    "allgather",
    "reduce_scatter",
    "reducescatter",
    "all_to_all",
    "alltoall",
    "p2p_peer_reduce",
    "c10d",
    "collective",
    "nccl",
)


def _ensure_parallel_branch_ops() -> None:
    """Register ``mesh::parallel_fork`` and ``mesh::parallel_join`` if absent."""
    has_fork = hasattr(torch.ops, "mesh") and hasattr(
        torch.ops.mesh, "parallel_fork"
    )
    has_join = hasattr(torch.ops, "mesh") and hasattr(
        torch.ops.mesh, "parallel_join"
    )
    if has_fork and has_join:
        return
    with contextlib.suppress(Exception):
        import vllm.model_executor.layers.parallel_branch  # noqa: F401
    if not (
        hasattr(torch.ops, "mesh") and hasattr(torch.ops.mesh, "parallel_fork")
    ):

        @torch.library.custom_op("mesh::parallel_fork", mutates_args=())
        def _mesh_parallel_fork(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @_mesh_parallel_fork.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

    if not (
        hasattr(torch.ops, "mesh") and hasattr(torch.ops.mesh, "parallel_join")
    ):

        @torch.library.custom_op("mesh::parallel_join", mutates_args=())
        def _mesh_parallel_join(
            h1: torch.Tensor, h2: torch.Tensor
        ) -> torch.Tensor:
            return h1 + h2

        @_mesh_parallel_join.register_fake
        def _(h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(h1)


def _fx_node_target_label(fx_node: fx.Node, graph: fx.Graph) -> str:
    if fx_node.op == "call_function":
        tname = _target_name(fx_node.target).lower()
        if "auto_functionalized" in tname and fx_node.args:
            return f"{tname}:{_target_name(fx_node.args[0]).lower()}"
        return tname
    if fx_node.op == "call_module":
        mod_type = ""
        owning = getattr(graph, "owning_module", None)
        if owning is not None:
            try:
                sub = owning.get_submodule(str(fx_node.target))
                mod_type = type(sub).__name__.lower()
            except Exception:
                mod_type = ""
        return f"{fx_node.target}.{mod_type}".lower()
    return str(fx_node.target).lower()


def _is_collective_op_name(name: str) -> bool:
    if name in _VLLM_ALLREDUCE_TARGETS or name in _EXPLICIT_P2P_REDUCE_TARGETS:
        return True
    nl = name.lower()
    return any(tok in nl for tok in _COLLECTIVE_SUBSTRINGS)


def _is_collective_fx_or_ir(
    fx_node: fx.Node,
    ir_graph: MeshIRGraph,
    fx_to_ir_idx: dict[str, int],
    graph: fx.Graph,
) -> bool:
    ir_idx = fx_to_ir_idx.get(fx_node.name)
    if ir_idx is not None:
        ir_n = ir_graph.nodes[ir_idx]
        if (
            ir_n.effects.collective is not None
            or _effective_collective_for_node(ir_n) is not None
        ):
            return True
    if fx_node.op == "call_function":
        return _is_collective_op_name(_target_name(fx_node.target))
    return _is_collective_op_name(_fx_node_target_label(fx_node, graph))


def _is_moe_or_router_fx_node(fx_node: fx.Node, graph: fx.Graph) -> bool:
    lbl = _fx_node_target_label(fx_node, graph)
    return "moe" in lbl or "router" in lbl


def _is_dense_mlp_fx_or_ir(
    fx_node: fx.Node,
    ir_graph: MeshIRGraph,
    fx_to_ir_idx: dict[str, int],
    graph: fx.Graph,
) -> bool:
    ir_idx = fx_to_ir_idx.get(fx_node.name)
    if ir_idx is not None and ir_graph.nodes[ir_idx].kind in (
        MG_OP_LINEAR,
        SM120_OP_SKINNY_GEMV_BF16,
        SM120_OP_BLOCK_SPLIT_GEMV,
        SM120_OP_BLOCK_SPLIT_TILED,
    ):
        return True
    if fx_node.op == "call_function" and _is_exact_target(
        fx_node,
        _FUNCTIONAL_LINEAR_TARGETS
        | _FUNCTIONAL_MM_TARGETS
        | _BLOCK_SPLIT_LINEAR_TARGETS,
    ):
        return True
    lbl = _fx_node_target_label(fx_node, graph)
    return any(
        tok in lbl
        for tok in (
            "linear",
            "mlp",
            "addmm",
            "bmm",
            "wcodec_linear",
            "block_split_linear",
        )
    )


def _is_auto_functionalized_fx(fx_node: fx.Node) -> bool:
    return (
        fx_node.op == "call_function"
        and "auto_functionalized" in _target_name(fx_node.target).lower()
    )


def _is_scalar_or_sym_node(fx_node: fx.Node) -> bool:
    val = fx_node.meta.get("val")
    if isinstance(val, (int, float, bool, torch.SymInt, torch.SymFloat)):
        return True
    if isinstance(val, torch.Tensor):
        return val.ndim < 2
    tname = _target_name(fx_node.target).lower() if fx_node.op == "call_function" else ""
    return "sym_size" in tname or "sym_stride" in tname


def _has_mutating_effect_or_fence(
    fx_node: fx.Node, ir_graph: MeshIRGraph, fx_to_ir_idx: dict[str, int]
) -> bool:
    if _is_auto_functionalized_fx(fx_node):
        return False
    if _is_potentially_mutating(fx_node):
        return True
    ir_idx = fx_to_ir_idx.get(fx_node.name)
    if ir_idx is None:
        return False
    ir_n = ir_graph.nodes[ir_idx]
    if ir_n.effects.mutates:
        return True
    return (ir_n.effects.fence_scope or "NONE").upper() != "NONE"


def _compute_fx_reach(graph: fx.Graph) -> dict[fx.Node, set[fx.Node]]:
    reach: dict[fx.Node, set[fx.Node]] = {}
    for node in graph.nodes:
        deps: set[fx.Node] = {node}
        for inp in node.all_input_nodes:
            deps.update(reach.get(inp, (inp,)))
        reach[node] = deps
    return reach


def _has_escaping_users(
    branch_nodes: set[fx.Node], join_node: fx.Node
) -> bool:
    allowed = branch_nodes | {join_node}
    return any(u not in allowed for n in branch_nodes for u in n.users)


def lower_disjoint_parallel_branches(graph: fx.Graph) -> int:
    """Rewrite disjoint ``dense_mlp || moe`` FX diamonds to ``parallel_fork/join``.

    Scans for pure-math diamonds ``residual -> [Branch A: local dense MLP/norm
    ops with zero collective/MoE ops] + [Branch B: MoE/router ops]`` rejoining at
    ``add(branch_a_out, branch_b_out)``. Disjointness is verified through
    ``MeshIRGraph`` ``EffectSpec`` and partial-order independence before
    inserting ``torch.ops.mesh.parallel_fork`` and ``torch.ops.mesh.parallel_join``.

    Args:
        graph: PyTorch FX graph to analyze and rewrite in place.

    Returns:
        Number of diamond branch pairs lowered onto ``parallel_fork`` /
        ``parallel_join``.
    """
    if any(_is_exact_target(n, _PARALLEL_FORK_TARGETS) for n in graph.nodes):
        return 0

    ir_graph, _fx_map = lift_fx_to_mesh_ir(graph)
    PassBuildPartialOrderAndEffects().run(ir_graph)
    fx_to_ir_idx = {
        str(ir_n.attrs["fx_node"]): idx
        for idx, ir_n in enumerate(ir_graph.nodes)
        if "fx_node" in ir_n.attrs
    }

    order = _fx_node_order(graph)
    reach = _compute_fx_reach(graph)
    rewrites = 0

    for add_node in list(graph.nodes):
        if (
            add_node.graph is not graph
            or not _is_exact_target(add_node, _FUNCTIONAL_ADD_TARGETS)
            or add_node.kwargs.get("alpha", 1) != 1
            or len(add_node.args) != 2
        ):
            continue
        arg0, arg1 = add_node.args[0], add_node.args[1]
        if not isinstance(arg0, fx.Node) or not isinstance(arg1, fx.Node):
            continue
        s0, dt0, dev0, r0 = _node_meta_info_sym(arg0)
        s1, dt1, dev1, r1 = _node_meta_info_sym(arg1)
        if s0 is not None and s1 is not None and not (
            _shapes_structurally_equal(r0, r1) and dt0 == dt1 and dev0 == dev1
        ):
            continue

        nodes_0 = {
            n
            for n in reach[arg0] - reach[arg1]
            if n.op not in ("placeholder", "get_attr")
        }
        nodes_1 = {
            n
            for n in reach[arg1] - reach[arg0]
            if n.op not in ("placeholder", "get_attr")
        }
        if not nodes_0 or not nodes_1:
            continue

        coll_0 = any(
            _is_collective_fx_or_ir(n, ir_graph, fx_to_ir_idx, graph)
            for n in nodes_0
        )
        coll_1 = any(
            _is_collective_fx_or_ir(n, ir_graph, fx_to_ir_idx, graph)
            for n in nodes_1
        )
        moe_0 = any(_is_moe_or_router_fx_node(n, graph) for n in nodes_0)
        moe_1 = any(_is_moe_or_router_fx_node(n, graph) for n in nodes_1)
        dense_0 = any(
            _is_dense_mlp_fx_or_ir(n, ir_graph, fx_to_ir_idx, graph)
            for n in nodes_0
        )
        dense_1 = any(
            _is_dense_mlp_fx_or_ir(n, ir_graph, fx_to_ir_idx, graph)
            for n in nodes_1
        )

        side0_dense = dense_0 and not coll_0 and not moe_0
        side1_dense = dense_1 and not coll_1 and not moe_1
        if side0_dense and moe_1 and not moe_0:
            branch_a_nodes, branch_a_out = nodes_0, arg0
            branch_b_nodes, branch_b_out = nodes_1, arg1
        elif side1_dense and moe_0 and not moe_1:
            branch_a_nodes, branch_a_out = nodes_1, arg1
            branch_b_nodes, branch_b_out = nodes_0, arg0
        else:
            continue

        if any(
            _has_mutating_effect_or_fence(n, ir_graph, fx_to_ir_idx)
            for n in branch_a_nodes
        ) or any(
            _has_mutating_effect_or_fence(n, ir_graph, fx_to_ir_idx)
            and not _is_moe_or_router_fx_node(n, graph)
            for n in branch_b_nodes
        ):
            continue

        if _has_escaping_users(branch_a_nodes, add_node) or _has_escaping_users(
            branch_b_nodes, add_node
        ):
            continue

        shared_a_inputs = {
            inp
            for n in branch_a_nodes
            for inp in n.all_input_nodes
            if inp not in branch_a_nodes
            and inp.op != "get_attr"
            and not _is_scalar_or_sym_node(inp)
            and inp in reach[branch_b_out]
        }
        shared_b_inputs = {
            inp
            for n in branch_b_nodes
            for inp in n.all_input_nodes
            if inp not in branch_b_nodes
            and inp.op != "get_attr"
            and not _is_scalar_or_sym_node(inp)
            and inp in reach[branch_a_out]
        }
        if len(shared_a_inputs) != 1 or shared_a_inputs != shared_b_inputs:
            continue
        residual = next(iter(shared_a_inputs))

        a_ir_idxs = [fx_to_ir_idx[n.name] for n in branch_a_nodes if n.name in fx_to_ir_idx]
        b_ir_idxs = [fx_to_ir_idx[n.name] for n in branch_b_nodes if n.name in fx_to_ir_idx]
        if any(
            not ir_graph.are_independent(ia, ib)
            for ia in a_ir_idxs
            for ib in b_ir_idxs
        ):
            continue

        _ensure_parallel_branch_ops()
        earliest_all = min(
            branch_a_nodes | branch_b_nodes, key=lambda n: order[n]
        )
        if order[residual] < order[earliest_all]:
            fork_anchor = earliest_all
        else:
            res_users = [
                n
                for n in branch_a_nodes | branch_b_nodes
                if residual in n.all_input_nodes
            ]
            fork_anchor = min(res_users, key=lambda n: order[n])

        with graph.inserting_before(fork_anchor):
            forked = graph.call_function(
                torch.ops.mesh.parallel_fork.default, args=(residual,)
            )
            if "val" in residual.meta:
                forked.meta["val"] = residual.meta["val"]
            if "tensor_meta" in residual.meta:
                forked.meta["tensor_meta"] = residual.meta["tensor_meta"]

        for n in branch_a_nodes:
            n.replace_input_with(residual, forked)

        with graph.inserting_before(add_node):
            joined = graph.call_function(
                torch.ops.mesh.parallel_join.default,
                args=(branch_a_out, branch_b_out),
            )
            if "val" in add_node.meta:
                joined.meta["val"] = add_node.meta["val"]
            if "tensor_meta" in add_node.meta:
                joined.meta["tensor_meta"] = add_node.meta["tensor_meta"]

        add_node.replace_all_uses_with(joined)
        graph.erase_node(add_node)
        rewrites += 1

        order = _fx_node_order(graph)
        reach = _compute_fx_reach(graph)

    if rewrites > 0:
        graph.lint()
    return rewrites


def plan_and_mark_parallel_collectives(
    fx_graph: fx.Graph,
    config: SasserCompileConfig | None = None,
) -> dict[str, Any]:
    """Plan disjoint parallel diamonds and mark collective ownership on an FX graph.

    Intended to run inside vLLM's ``PostGradPassManager`` *before*
    ``AllReduceConsumerFusionPass`` so EffectSpec-independent parallel/dual-collective
    regions are marked on ``fx.Node.meta`` before single-AR consumer fusion runs.

    Args:
        fx_graph: Target PyTorch FX graph.
        config: Optional SM120 compile config (reserved for policy overrides).

    Returns:
        Structured dictionary with discovered parallel regions, stream schedules,
        collective ownership assignments, and FX node name groupings.
    """
    del config
    ir_graph, fx_map = lift_fx_to_mesh_ir(fx_graph)
    PassBuildPartialOrderAndEffects().run(ir_graph)
    PassCoalesceCollectivesAndScheduleStreams().run(ir_graph)
    ir_plan = dict(ir_graph.metadata.get("collective_stream_plan", {}))

    idx_to_fx_name: dict[int, str] = {}
    for idx, ir_node in enumerate(ir_graph.nodes):
        fx_nm = ir_node.attrs.get("fx_node")
        if isinstance(fx_nm, str) and fx_nm in fx_map:
            idx_to_fx_name[idx] = fx_nm

    fx_stream_schedule: dict[str, int] = {}
    fx_collective_owners: dict[str, str] = {}
    dual_fx_nodes: set[str] = set()
    single_fx_nodes: set[str] = set()

    for idx, ir_node in enumerate(ir_graph.nodes):
        fx_nm = idx_to_fx_name.get(idx)
        if fx_nm is None:
            continue
        fx_node = fx_map[fx_nm]
        if "scheduled_stream" in ir_node.attrs:
            stream_id = int(ir_node.attrs["scheduled_stream"])
            fx_node.meta["mesh_scheduled_stream"] = stream_id
            fx_stream_schedule[fx_nm] = stream_id
        if "parallel_region_id" in ir_node.attrs:
            fx_node.meta["mesh_parallel_region_id"] = int(
                ir_node.attrs["parallel_region_id"]
            )
        if "collective_owner" in ir_node.attrs:
            owner = str(ir_node.attrs["collective_owner"])
            fx_node.meta["mesh_collective_owner"] = owner
            fx_collective_owners[fx_nm] = owner
            if owner == "dual_collective_coalesced":
                dual_fx_nodes.add(fx_nm)
                fx_node.meta["mesh_skip_single_ar_fusion"] = True
                partner_idx = ir_node.attrs.get("dual_collective_partner")
                if isinstance(partner_idx, int) and partner_idx in idx_to_fx_name:
                    fx_node.meta["mesh_dual_collective_partner"] = idx_to_fx_name[
                        partner_idx
                    ]
            elif owner == "single_collective":
                single_fx_nodes.add(fx_nm)

    fx_regions: list[dict[str, Any]] = []
    for reg in ir_plan.get("regions", ()):
        fx_regions.append(
            {
                "region_id": int(reg["region_id"]),
                "branch_a_fx": [
                    idx_to_fx_name[i] for i in reg["branch_a"] if i in idx_to_fx_name
                ],
                "branch_b_fx": [
                    idx_to_fx_name[i] for i in reg["branch_b"] if i in idx_to_fx_name
                ],
                "join_fx": idx_to_fx_name.get(int(reg["join_idx"])),
                "streams": dict(reg["streams"]),
                "dual_collective_fx_pairs": [
                    (idx_to_fx_name[a], idx_to_fx_name[b])
                    for a, b in reg["dual_collective_pairs"]
                    if a in idx_to_fx_name and b in idx_to_fx_name
                ],
            }
        )

    return {
        "regions": fx_regions,
        "dual_collective_fx_nodes": sorted(dual_fx_nodes),
        "single_collective_fx_nodes": sorted(single_fx_nodes),
        "stream_schedule": fx_stream_schedule,
        "collective_owners": fx_collective_owners,
        "ir_plan": ir_plan,
    }


def lower_fx_graph_to_sm120_sass(
    graph: fx.Graph,
    config: SasserCompileConfig | None = None,
) -> SasserLoweringReport:
    """Lift ``fx.Graph`` -> ``MeshIRGraph``, run SM120 passes, and rewrite matched subgraphs safely."""
    cfg = config or SasserCompileConfig()
    fx_before = len(list(graph.nodes))

    matched_parallel_overlap = 0
    if cfg.enable_parallel_branch_overlap and not any(
        _is_exact_target(n, _PARALLEL_FORK_TARGETS) for n in graph.nodes
    ):
        matched_parallel_overlap = lower_disjoint_parallel_branches(graph)

    ir_graph, fx_map = lift_fx_to_mesh_ir(graph)
    ir_graph, arena_plan = run_sm120_ir_pipeline(ir_graph, cfg)

    # Track live replacement FX node per original value name so chained matches
    # (e.g. linear1 -> linear2 or add+rmsnorm -> linear) NEVER resurrect replaced producers!
    live_fx: dict[str, fx.Node] = dict(fx_map)

    matched_add_rms = 0
    matched_gemv = 0
    matched_p2p = 0
    matched_block_split = 0
    matched_block_split_tiled = 0
    matched_dual_p2p = 0
    matched_post_ffn = 0
    matched_recurrent_carry = 0
    matched_fwht_pack = 0
    matched_wcodec_blk64 = 0
    matched_kv_ops = 0
    matched_moe_ops = 0
    matched_wire_ops = 0
    matched_draft_ops = 0
    replaced_nodes: list[fx.Node] = []

    for ir_node in ir_graph.nodes:
        # Bind lifted factorized SM120 draft/opt ops to sm120_einsum_backend (vllm_sasser::*)
        if (
            cfg.enable_sm120_draft_kernels
            and ir_node.kind
            in (
                MG_OP_DRAFT_GATHER_GQA_FWD,
                MG_OP_DRAFT_GATHER_GQA_BWD,
                MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
                MG_OP_LM_HEAD_TOPK_CE_BWD,
                MG_OP_OPT_ADAMW,
                MG_OP_OPT_MUON_NS,
            )
            and ir_node.attrs.get("lowering_target") == LoweringTarget.SM120_CERTIFIED_TC_CUDA
        ):
            fx_n = fx_map.get(str(ir_node.attrs.get("fx_node")))
            if fx_n is not None and fx_n.graph is graph:
                from . import sm120_einsum_backend as _sm120_einsum_backend  # noqa: F401

                if ir_node.kind == MG_OP_DRAFT_GATHER_GQA_FWD:
                    sasser_target = torch.ops.vllm_sasser.draft_gather_gqa_fwd.default
                elif ir_node.kind == MG_OP_DRAFT_GATHER_GQA_BWD:
                    sasser_target = torch.ops.vllm_sasser.draft_gather_gqa_bwd.default
                elif ir_node.kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX:
                    sasser_target = torch.ops.vllm_sasser.draft_gather_gqa_bwd_ctx.default
                elif ir_node.kind == MG_OP_OPT_ADAMW:
                    sasser_target = torch.ops.vllm_sasser.opt_adamw_step.default
                elif ir_node.kind == MG_OP_OPT_MUON_NS:
                    sasser_target = torch.ops.vllm_sasser.opt_muon_ns_step.default
                else:
                    sasser_target = torch.ops.vllm_sasser.lm_head_topk_ce_bwd.default

                # Rewrite mesh::* -> vllm_sasser::* preserving live inputs & metadata
                new_args = tuple(
                    live_fx[a.name] if isinstance(a, fx.Node) and a.name in live_fx else a
                    for a in fx_n.args
                )
                new_kwargs = {
                    k: (live_fx[v.name] if isinstance(v, fx.Node) and v.name in live_fx else v)
                    for k, v in fx_n.kwargs.items()
                }
                with graph.inserting_before(fx_n):
                    bound_call = graph.call_function(
                        sasser_target, args=new_args, kwargs=new_kwargs
                    )
                    if "val" in fx_n.meta:
                        bound_call.meta["val"] = fx_n.meta["val"]
                    bound_call.meta["sm120_dispatch"] = {
                        "backend": "sm120_einsum_backend",
                        "library": "libsm120_einsum_ops.so",
                        "op_kind": int(ir_node.kind),
                        "workspace_slot_id": ir_node.attrs.get("workspace_slot_id"),
                        "workspace_byte_offset": ir_node.attrs.get("workspace_byte_offset", 0),
                        "workspace_nbytes": ir_node.attrs.get("workspace_nbytes", 0),
                    }
                fx_n.replace_all_uses_with(bound_call)
                live_fx[fx_n.name] = bound_call
                replaced_nodes.append(fx_n)
                matched_draft_ops += 1
            continue

        # Annotate lifted KV / MoE / Wire nodes with SM120 dispatch certificates & NodeArch schedules
        if ir_node.kind in (MG_OP_KV_COMPRESSED_STORE, MG_OP_PAGED_MIXED_ATTENTION):
            fx_n = fx_map.get(str(ir_node.attrs.get("fx_node")))
            if fx_n is not None and fx_n.graph is graph:
                fx_n.meta["sm120_dispatch"] = {
                    "backend": "sm120_keqv_attn_sass",
                    "op_kind": int(ir_node.kind),
                    "exec_codomain": ExecCodomain(int(ir_node.u[7])).name if ir_node.kind == MG_OP_PAGED_MIXED_ATTENTION else "ADC_LUT",
                    "codec": str(ir_node.attrs.get("cold_codec", ir_node.attrs.get("codec", StorageCodec.HAD_INT6))),
                }
                matched_kv_ops += 1
            continue

        if ir_node.kind == MG_OP_MOE_GROUPED_WCODEC:
            fx_n = fx_map.get(str(ir_node.attrs.get("fx_node")))
            if fx_n is not None and fx_n.graph is graph:
                fx_n.meta["sm120_dispatch"] = {
                    "backend": "sm120_moe_sass",
                    "codec": StorageCodec(int(ir_node.u[4])).name,
                    "exec_codomain": ExecCodomain(int(ir_node.u[5])).name,
                }
                matched_moe_ops += 1
            continue

        if ir_node.kind == MG_OP_ALLREDUCE and ir_node.attrs.get("domain") == DataDomain.WIRE_COMM:
            fx_n = fx_map.get(str(ir_node.attrs.get("fx_node")))
            if fx_n is not None and fx_n.graph is graph:
                fx_n.meta["sm120_dispatch"] = {
                    "backend": "sm120_ep_ipc",
                    "wire_codec": str(ir_node.attrs.get("wire_codec", "had_int6_pk")),
                }
                matched_wire_ops += 1
            continue
        # Hoisted Walsh-antithetic FWHT-64 activation pack (shared across consumers via CSE)
        if (
            cfg.enable_wcodec_blk64
            and ir_node.kind == MG_OP_BLOCK_SPLIT_PACK
            and ir_node.attrs.get("hoisted_fwht64")
            and ir_node.inputs
            and ir_node.inputs[0] in live_fx
            and ir_node.outputs
            and ir_node.outputs[0] is not None
        ):
            x_fx = live_fx[str(ir_node.inputs[0])]
            walsh_row = (int(ir_node.u[7]) >> 16) & 63
            out_nm = str(ir_node.outputs[0])
            with graph.inserting_after(x_fx):
                pack_call = graph.call_function(
                    torch.ops.vllm_sasser.fwht64_antithetic_pack_bf16.default,
                    args=(x_fx, walsh_row),
                )
                if "val" in x_fx.meta:
                    pack_call.meta["val"] = x_fx.meta["val"]
            live_fx[out_nm] = pack_call
            matched_fwht_pack += 1
            continue

        # Generalized Block-64 WCodec linear (LUT4_16, HAD_INT4/6/8, SEL2_HAD_INT4/6, ResidualCode)
        if (
            cfg.enable_wcodec_blk64
            and ir_node.kind == MG_OP_WCODEC_LINEAR
            and ir_node.attrs.get("fx_node") in fx_map
        ):
            wc_name = str(ir_node.attrs["fx_node"])
            wc_fx = fx_map[wc_name]
            tname = _target_name(wc_fx.target)
            if tname in (
                "mesh::wcodec_linear.default",
                "mesh::wcodec_linear",
                "mesh::residual_codec_linear.default",
                "mesh::residual_codec_linear",
            ):
                x_nm = str(ir_node.inputs[0])
                wp_nm = str(ir_node.inputs[1])
                if x_nm in live_fx and wp_nm in live_fx:
                    x_fx = live_fx[x_nm]
                    wp_fx = live_fx[wp_nm]
                    ws_fx = live_fx.get(str(ir_node.inputs[2])) if (len(ir_node.inputs) > 2 and ir_node.inputs[2] is not None) else None
                    wm_fx = live_fx.get(str(ir_node.inputs[3])) if (len(ir_node.inputs) > 3 and ir_node.inputs[3] is not None) else None
                    codec_id = int(ir_node.u[3])
                    n_out = int(ir_node.u[1])
                    k_in = int(ir_node.u[2])
                    softcap = float(ir_node.f[0])
                    skip_fwht = (int(ir_node.u[6]) & 1) != 0
                    depth_idx = int(ir_node.attrs.get("antithetic_depth_idx", 0)) & 63
                    is_res = tname.startswith("mesh::residual_codec_linear")
                    with graph.inserting_before(wc_fx):
                        wc_call = graph.call_function(
                            torch.ops.vllm_sasser.wcodec_blk64_linear.default,
                            args=(
                                x_fx,
                                wp_fx,
                                ws_fx,
                                wm_fx,
                                codec_id,
                                n_out,
                                k_in,
                                0.0 if is_res else softcap,
                                depth_idx,
                                skip_fwht,
                            ),
                        )
                        if "val" in wc_fx.meta:
                            wc_call.meta["val"] = wc_fx.meta["val"]
                        final_call = wc_call
                        if is_res and len(ir_node.inputs) >= 8 and ir_node.inputs[6] in live_fx and ir_node.inputs[7] in live_fx:
                            orig_x_fx = live_fx.get(wc_fx.args[0].name, wc_fx.args[0]) if isinstance(wc_fx.args[0], fx.Node) else x_fx
                            ur_fx = live_fx[str(ir_node.inputs[6])]
                            vr_fx = live_fx[str(ir_node.inputs[7])]
                            zr = graph.call_function(torch.nn.functional.linear, args=(orig_x_fx, vr_fx))
                            res_y = graph.call_function(torch.nn.functional.linear, args=(zr, ur_fx))
                            final_call = graph.call_function(operator.add, args=(wc_call, res_y))
                            if "val" in wc_fx.meta:
                                final_call.meta["val"] = wc_fx.meta["val"]
                    wc_fx.replace_all_uses_with(final_call)
                    live_fx[wc_name] = final_call
                    replaced_nodes.append(wc_fx)
                    matched_wcodec_blk64 += 1
                    continue

        # Explicit or auto-rewritten Decay-Aware ΣΔ Recurrent Carry Step
        if cfg.enable_recurrent_carry and ir_node.kind == MG_OP_RECURRENT_CARRY_STEP:
            h_nm = ir_node.inputs[0] if len(ir_node.inputs) > 0 else None
            ci8_nm = ir_node.inputs[1] if len(ir_node.inputs) > 1 else None
            csc_nm = ir_node.inputs[2] if len(ir_node.inputs) > 2 else None
            u_nm = ir_node.inputs[3] if len(ir_node.inputs) > 3 else None
            dec_nm = ir_node.inputs[4] if len(ir_node.inputs) > 4 else None
            out0_nm = ir_node.outputs[0] if ir_node.outputs else None
            if h_nm in live_fx and u_nm in live_fx and out0_nm is not None:
                h_fx = live_fx[str(h_nm)]
                ci8_fx = live_fx.get(str(ci8_nm)) if ci8_nm is not None else None
                csc_fx = live_fx.get(str(csc_nm)) if csc_nm is not None else None
                u_fx = live_fx[str(u_nm)]
                dec_fx = live_fx.get(str(dec_nm)) if dec_nm is not None else None
                omd = (int(ir_node.u[2]) & 4) != 0
                orig_fx = fx_map.get(str(ir_node.attrs.get("fx_node", out0_nm)))
                if orig_fx is not None and orig_fx.graph is graph:
                    is_explicit = _target_name(orig_fx.target).startswith("mesh::recurrent_carry_step")
                    with graph.inserting_before(orig_fx):
                        carry_call = graph.call_function(
                            torch.ops.vllm_sasser.recurrent_carry_step_bf16_i8.default,
                            args=(h_fx, ci8_fx, csc_fx, u_fx, dec_fx, omd),
                        )
                        if is_explicit:
                            if "val" in orig_fx.meta:
                                carry_call.meta["val"] = orig_fx.meta["val"]
                            orig_fx.replace_all_uses_with(carry_call)
                            live_fx[str(out0_nm)] = carry_call
                        else:
                            ob = graph.call_function(operator.getitem, args=(carry_call, 0))
                            oq = graph.call_function(operator.getitem, args=(carry_call, 1))
                            os_n = graph.call_function(operator.getitem, args=(carry_call, 2))
                            if "val" in orig_fx.meta:
                                ob.meta["val"] = orig_fx.meta["val"]
                            orig_fx.replace_all_uses_with(ob)
                            live_fx[str(out0_nm)] = ob
                            if len(ir_node.outputs) > 1 and ir_node.outputs[1] is not None:
                                live_fx[str(ir_node.outputs[1])] = oq
                            if len(ir_node.outputs) > 2 and ir_node.outputs[2] is not None:
                                live_fx[str(ir_node.outputs[2])] = os_n
                    replaced_nodes.append(orig_fx)
                    # Also collect dead mul/rsub producers from auto-fused gated recurrence
                    if not is_explicit:
                        for arg in orig_fx.args:
                            if isinstance(arg, fx.Node) and arg not in (h_fx, u_fx):
                                replaced_nodes.append(arg)
                                for sub_arg in arg.args:
                                    if isinstance(sub_arg, fx.Node) and sub_arg not in (h_fx, u_fx, dec_fx):
                                        replaced_nodes.append(sub_arg)
                    matched_recurrent_carry += 1
                    continue

        if ir_node.attrs.get("lowering_target") not in (
            LoweringTarget.SM120_LITERAL_SASS, LoweringTarget.SM120_CERTIFIED_TC_CUDA
        ):
            continue

        graph_nodes = list(graph.nodes)
        order = _fx_node_order(graph)

        if ir_node.kind in (MG_OP_DUAL_CROSSING_NORM, SM120_OP_DUAL_P2P_AR_NORM_POST_FFN):
            ar1_fx = fx_map.get(str(ir_node.attrs.get("fx_ar1_node")))
            ar2_fx = fx_map.get(str(ir_node.attrs.get("fx_ar2_node")))
            n1_fx = fx_map.get(str(ir_node.attrs.get("fx_n1_node")))
            n2_fx = fx_map.get(str(ir_node.attrs.get("fx_n2_node")))
            sum_fx = fx_map.get(str(ir_node.attrs.get("fx_sum_node")))
            norm_post_fx = fx_map.get(str(ir_node.attrs.get("fx_norm_post_node")))
            res_add_fx = fx_map.get(str(ir_node.attrs.get("fx_res_add_node")))
            mul_name = ir_node.attrs.get("fx_mul_node")
            mul_fx = fx_map.get(str(mul_name)) if mul_name is not None else None
            final_fx = mul_fx if mul_fx is not None else res_add_fx
            next_name = ir_node.attrs.get("fx_next_norm_node")
            next_norm_fx = fx_map.get(str(next_name)) if next_name is not None else None
            req_nodes = (ar1_fx, ar2_fx, n1_fx, n2_fx, sum_fx, norm_post_fx, res_add_fx, final_fx)
            if any(x is None or x not in order for x in req_nodes):
                continue
            assert (
                ar1_fx is not None
                and ar2_fx is not None
                and n1_fx is not None
                and n2_fx is not None
                and sum_fx is not None
                and norm_post_fx is not None
                and res_add_fx is not None
                and final_fx is not None
            )
            if (
                list(ar1_fx.users.keys()) != [n1_fx]
                or list(ar2_fx.users.keys()) != [n2_fx]
                or list(n1_fx.users.keys()) != [sum_fx]
                or list(n2_fx.users.keys()) != [sum_fx]
                or list(sum_fx.users.keys()) != [norm_post_fx]
                or list(norm_post_fx.users.keys()) != [res_add_fx]
            ):
                continue
            if mul_fx is not None and list(res_add_fx.users.keys()) != [mul_fx]:
                continue

            is_explicit_p2p = bool(ir_node.attrs.get("explicit_tp2_p2p"))
            h1_fx = live_fx[str(ir_node.inputs[0])]
            h2_fx = live_fx[str(ir_node.inputs[2])]
            res_fx = live_fx[str(ir_node.inputs[4])]
            w1_fx = live_fx[str(ir_node.inputs[5])]
            w2_fx = live_fx[str(ir_node.inputs[6])]
            w_post_fx = live_fx[str(ir_node.inputs[7])]
            scalar_fx = (
                live_fx[str(ir_node.inputs[8])]
                if len(ir_node.inputs) > 8 and ir_node.inputs[8] is not None
                else None
            )
            w_next_fx = (
                live_fx[str(ir_node.inputs[9])]
                if len(ir_node.inputs) > 9 and ir_node.inputs[9] is not None
                else None
            )
            base_inputs_list = [h1_fx, h2_fx, res_fx, w1_fx, w2_fx, w_post_fx]
            if is_explicit_p2p:
                h1_peer_fx = live_fx[str(ir_node.inputs[1])]
                h2_peer_fx = live_fx[str(ir_node.inputs[3])]
                p1_val = h1_peer_fx.meta.get("val")
                p2_val = h2_peer_fx.meta.get("val")
                if (
                    isinstance(p1_val, torch.Tensor)
                    and isinstance(p2_val, torch.Tensor)
                    and p1_val.device != p2_val.device
                ):
                    continue
                base_inputs_list.extend([h1_peer_fx, h2_peer_fx])
            if scalar_fx is not None:
                base_inputs_list.append(scalar_fx)

            earliest = ar1_fx if order[ar1_fx] < order[ar2_fx] else ar2_fx
            chain_nodes = [
                ar1_fx,
                ar2_fx,
                n1_fx,
                n2_fx,
                sum_fx,
                norm_post_fx,
                res_add_fx,
            ]
            if mul_fx is not None:
                chain_nodes.append(mul_fx)
            if next_norm_fx is not None and next_norm_fx in order:
                chain_nodes.append(next_norm_fx)
            else:
                next_norm_fx = None

            insert_at, use_next = _choose_post_ffn_insertion_point(
                graph_nodes,
                order,
                earliest_src=earliest,
                replaced_chain=tuple(chain_nodes),
                final_fx=final_fx,
                next_norm_fx=next_norm_fx,
                base_inputs=tuple(base_inputs_list),
                w_next_fx=w_next_fx,
            )
            if insert_at is None:
                continue

            eps = float(ir_node.f[0])
            final_val = final_fx.meta.get("val")
            next_val = next_norm_fx.meta.get("val") if (use_next and next_norm_fx is not None) else None
            with graph.inserting_before(insert_at):
                eff_scalar = (
                    scalar_fx
                    if scalar_fx is not None
                    else _make_empty_bf16_node(
                        graph, res_fx, final_val if isinstance(final_val, torch.Tensor) else None
                    )
                )
                eff_w_next = (
                    w_next_fx
                    if (use_next and w_next_fx is not None)
                    else _make_empty_bf16_node(
                        graph, res_fx, final_val if isinstance(final_val, torch.Tensor) else None
                    )
                )
                if is_explicit_p2p:
                    fused_call = graph.call_function(
                        torch.ops.vllm_sasser.dual_p2p_ar_norm_post_ffn_bf16.default,
                        args=(
                            h1_fx,
                            h1_peer_fx,
                            h2_fx,
                            h2_peer_fx,
                            res_fx,
                            w1_fx,
                            w2_fx,
                            w_post_fx,
                            eff_scalar,
                            eff_w_next,
                            eps,
                        ),
                    )
                else:
                    group_name = str(ir_node.attrs.get("group_name", ""))
                    fused_call = graph.call_function(
                        torch.ops.vllm_sasser.tp2_group_dual_p2p_ar_norm_post_ffn_bf16.default,
                        args=(
                            h1_fx,
                            h2_fx,
                            res_fx,
                            w1_fx,
                            w2_fx,
                            w_post_fx,
                            eff_scalar,
                            eff_w_next,
                            eps,
                            group_name,
                        ),
                    )
                out_hidden = graph.call_function(operator.getitem, args=(fused_call, 0))
                out_next = (
                    graph.call_function(operator.getitem, args=(fused_call, 1))
                    if use_next and next_norm_fx is not None
                    else None
                )
                if isinstance(final_val, torch.Tensor):
                    empty_next_val = final_val.new_empty((0,))
                    fused_call.meta["val"] = (
                        final_val,
                        next_val if isinstance(next_val, torch.Tensor) else empty_next_val,
                    )
                    out_hidden.meta["val"] = final_val
                    if out_next is not None and isinstance(next_val, torch.Tensor):
                        out_next.meta["val"] = next_val
            final_fx.replace_all_uses_with(out_hidden)
            live_fx[final_fx.name] = out_hidden
            if use_next and next_norm_fx is not None and out_next is not None:
                next_norm_fx.replace_all_uses_with(out_next)
                live_fx[next_norm_fx.name] = out_next
                replaced_nodes.append(next_norm_fx)
            if mul_fx is not None:
                replaced_nodes.append(mul_fx)
            replaced_nodes.extend([res_add_fx, norm_post_fx, sum_fx, n2_fx, n1_fx, ar2_fx, ar1_fx])
            matched_dual_p2p += 1

        elif ir_node.kind == SM120_OP_POST_FFN_CHAIN:
            sum_fx = fx_map.get(str(ir_node.attrs.get("fx_sum_node")))
            norm_post_fx = fx_map.get(str(ir_node.attrs.get("fx_norm_post_node")))
            res_add_fx = fx_map.get(str(ir_node.attrs.get("fx_res_add_node")))
            mul_name = ir_node.attrs.get("fx_mul_node")
            mul_fx = fx_map.get(str(mul_name)) if mul_name is not None else None
            final_fx = mul_fx if mul_fx is not None else res_add_fx
            next_name = ir_node.attrs.get("fx_next_norm_node")
            next_norm_fx = fx_map.get(str(next_name)) if next_name is not None else None
            if (
                sum_fx is None
                or norm_post_fx is None
                or res_add_fx is None
                or final_fx is None
                or any(x not in order for x in (sum_fx, norm_post_fx, res_add_fx, final_fx))
            ):
                continue
            if (
                list(sum_fx.users.keys()) != [norm_post_fx]
                or list(norm_post_fx.users.keys()) != [res_add_fx]
            ):
                continue
            if mul_fx is not None and list(res_add_fx.users.keys()) != [mul_fx]:
                continue
            h1_fx = live_fx[str(ir_node.inputs[0])]
            h2_fx = live_fx[str(ir_node.inputs[1])]
            res_fx = live_fx[str(ir_node.inputs[2])]
            w_post_fx = live_fx[str(ir_node.inputs[3])]
            scalar_fx = (
                live_fx[str(ir_node.inputs[4])]
                if len(ir_node.inputs) > 4 and ir_node.inputs[4] is not None
                else None
            )
            w_next_fx = (
                live_fx[str(ir_node.inputs[5])]
                if len(ir_node.inputs) > 5 and ir_node.inputs[5] is not None
                else None
            )
            base_inputs = [h1_fx, h2_fx, res_fx, w_post_fx]
            if scalar_fx is not None:
                base_inputs.append(scalar_fx)
            chain_nodes = [sum_fx, norm_post_fx, res_add_fx]
            if mul_fx is not None:
                chain_nodes.append(mul_fx)
            if next_norm_fx is not None and next_norm_fx in order:
                chain_nodes.append(next_norm_fx)
            else:
                next_norm_fx = None

            insert_at, use_next = _choose_post_ffn_insertion_point(
                graph_nodes,
                order,
                earliest_src=sum_fx,
                replaced_chain=tuple(chain_nodes),
                final_fx=final_fx,
                next_norm_fx=next_norm_fx,
                base_inputs=tuple(base_inputs),
                w_next_fx=w_next_fx,
            )
            if insert_at is None:
                continue

            eps = float(ir_node.f[0])
            final_val = final_fx.meta.get("val")
            next_val = next_norm_fx.meta.get("val") if (use_next and next_norm_fx is not None) else None
            with graph.inserting_before(insert_at):
                eff_scalar = (
                    scalar_fx
                    if scalar_fx is not None
                    else _make_empty_bf16_node(
                        graph, res_fx, final_val if isinstance(final_val, torch.Tensor) else None
                    )
                )
                eff_w_next = (
                    w_next_fx
                    if (use_next and w_next_fx is not None)
                    else _make_empty_bf16_node(
                        graph, res_fx, final_val if isinstance(final_val, torch.Tensor) else None
                    )
                )
                fused_call = graph.call_function(
                    torch.ops.vllm_sasser.post_ffn_fused_chain_bf16.default,
                    args=(
                        h1_fx,
                        h2_fx,
                        res_fx,
                        w_post_fx,
                        eff_scalar,
                        eff_w_next,
                        eps,
                    ),
                )
                out_hidden = graph.call_function(operator.getitem, args=(fused_call, 0))
                out_next = (
                    graph.call_function(operator.getitem, args=(fused_call, 1))
                    if use_next and next_norm_fx is not None
                    else None
                )
                if isinstance(final_val, torch.Tensor):
                    empty_next_val = final_val.new_empty((0,))
                    fused_call.meta["val"] = (
                        final_val,
                        next_val if isinstance(next_val, torch.Tensor) else empty_next_val,
                    )
                    out_hidden.meta["val"] = final_val
                    if out_next is not None and isinstance(next_val, torch.Tensor):
                        out_next.meta["val"] = next_val
            final_fx.replace_all_uses_with(out_hidden)
            live_fx[final_fx.name] = out_hidden
            if use_next and next_norm_fx is not None and out_next is not None:
                next_norm_fx.replace_all_uses_with(out_next)
                live_fx[next_norm_fx.name] = out_next
                replaced_nodes.append(next_norm_fx)
            if mul_fx is not None:
                replaced_nodes.append(mul_fx)
            replaced_nodes.extend([res_add_fx, norm_post_fx, sum_fx])
            matched_post_ffn += 1

        elif ir_node.kind == SM120_OP_P2P_AR_ADD_RMS_NORM:
            ar_name = str(ir_node.attrs.get("fx_ar_node"))
            add_name = str(ir_node.attrs.get("fx_add_node"))
            norm_name = str(ir_node.attrs.get("fx_norm_node"))
            ar_fx = fx_map.get(ar_name)
            add_fx = fx_map.get(add_name)
            norm_fx = fx_map.get(norm_name)
            if ar_fx is None or add_fx is None or norm_fx is None:
                continue
            # Real FX graph check: ar_fx must ONLY feed add_fx!
            if list(ar_fx.users.keys()) != [add_fx]:
                continue
            local_fx = live_fx[str(ir_node.inputs[0])]
            peer_fx = live_fx[str(ir_node.inputs[1])]
            res_fx = live_fx[str(ir_node.inputs[2])]
            w_fx = live_fx[str(ir_node.inputs[3])]
            if not _can_safely_fuse_at_norm(
                graph_nodes,
                order,
                earliest_src=ar_fx,
                add_fx=add_fx,
                norm_fx=norm_fx,
                fused_inputs=(local_fx, peer_fx, res_fx, w_fx),
            ):
                continue
            eps = float(ir_node.f[0])

            with graph.inserting_before(norm_fx):
                fused_call = graph.call_function(
                    torch.ops.vllm_sasser.tp2_p2p_ar_rmsnorm_bf16.default,
                    args=(local_fx, peer_fx, res_fx, w_fx, eps),
                )
                y_node = graph.call_function(operator.getitem, args=(fused_call, 0))
                res_out_node = graph.call_function(operator.getitem, args=(fused_call, 1))
                y_val = norm_fx.meta.get("val")
                r_val = add_fx.meta.get("val")
                if isinstance(y_val, torch.Tensor) and isinstance(r_val, torch.Tensor):
                    fused_call.meta["val"] = (y_val, r_val)
                    y_node.meta["val"] = y_val
                    res_out_node.meta["val"] = r_val
            norm_fx.replace_all_uses_with(y_node)
            add_fx.replace_all_uses_with(res_out_node)
            live_fx[norm_name] = y_node
            live_fx[add_name] = res_out_node
            replaced_nodes.extend([norm_fx, add_fx, ar_fx])
            matched_p2p += 1

        elif ir_node.kind == SM120_OP_FUSED_ADD_RMS_NORM:
            if ir_node.attrs.get("already_fused_ir"):
                fused_name = str(ir_node.attrs.get("fx_node"))
                fused_ir_fx = fx_map.get(fused_name)
                if fused_ir_fx is None:
                    continue
                x_fx = live_fx[str(ir_node.inputs[0])]
                res_fx = live_fx[str(ir_node.inputs[1])]
                w_fx = live_fx[str(ir_node.inputs[2])]
                eps = float(ir_node.f[0])
                with graph.inserting_before(fused_ir_fx):
                    new_call = graph.call_function(
                        torch.ops.vllm_sasser.fused_add_rmsnorm_bf16.default,
                        args=(x_fx, res_fx, w_fx, eps),
                    )
                    if "val" in fused_ir_fx.meta:
                        new_call.meta["val"] = fused_ir_fx.meta["val"]
                fused_ir_fx.replace_all_uses_with(new_call)
                live_fx[fused_name] = new_call
                replaced_nodes.append(fused_ir_fx)
                matched_add_rms += 1
            else:
                add_name = str(ir_node.attrs.get("fx_add_node"))
                norm_name = str(ir_node.attrs.get("fx_norm_node"))
                add_fx = fx_map.get(add_name)
                norm_fx = fx_map.get(norm_name)
                if add_fx is None or norm_fx is None:
                    continue
                x_fx = live_fx[str(ir_node.inputs[0])]
                res_fx = live_fx[str(ir_node.inputs[1])]
                w_fx = live_fx[str(ir_node.inputs[2])]
                if not _can_safely_fuse_at_norm(
                    graph_nodes,
                    order,
                    earliest_src=add_fx,
                    add_fx=add_fx,
                    norm_fx=norm_fx,
                    fused_inputs=(x_fx, res_fx, w_fx),
                ):
                    continue
                eps = float(ir_node.f[0])
                with graph.inserting_before(norm_fx):
                    fused_call = graph.call_function(
                        torch.ops.vllm_sasser.fused_add_rmsnorm_bf16.default,
                        args=(x_fx, res_fx, w_fx, eps),
                    )
                    y_node = graph.call_function(operator.getitem, args=(fused_call, 0))
                    res_out_node = graph.call_function(operator.getitem, args=(fused_call, 1))
                    y_val = norm_fx.meta.get("val")
                    r_val = add_fx.meta.get("val")
                    if isinstance(y_val, torch.Tensor) and isinstance(r_val, torch.Tensor):
                        fused_call.meta["val"] = (y_val, r_val)
                        y_node.meta["val"] = y_val
                        res_out_node.meta["val"] = r_val
                norm_fx.replace_all_uses_with(y_node)
                add_fx.replace_all_uses_with(res_out_node)
                live_fx[norm_name] = y_node
                live_fx[add_name] = res_out_node
                replaced_nodes.extend([norm_fx, add_fx])
                matched_add_rms += 1

        elif ir_node.kind == SM120_OP_SKINNY_GEMV_BF16:
            lin_name = str(ir_node.attrs.get("fx_node"))
            lin_fx = fx_map.get(lin_name)
            if lin_fx is None:
                continue
            x_fx = live_fx[str(ir_node.inputs[0])]
            w_fx = live_fx[str(ir_node.inputs[1])]
            orig_t_fx = (
                lin_fx.args[1]
                if ir_node.attrs.get("via_mm_t") and isinstance(lin_fx.args[1], fx.Node)
                else None
            )
            with graph.inserting_before(lin_fx):
                gemv_call = graph.call_function(
                    torch.ops.vllm_sasser.skinny_gemv_bf16.default,
                    args=(x_fx, w_fx),
                )
                if "val" in lin_fx.meta:
                    gemv_call.meta["val"] = lin_fx.meta["val"]
            lin_fx.replace_all_uses_with(gemv_call)
            live_fx[lin_name] = gemv_call
            replaced_nodes.append(lin_fx)
            if orig_t_fx is not None:
                replaced_nodes.append(orig_t_fx)
            matched_gemv += 1

        elif ir_node.kind in (SM120_OP_BLOCK_SPLIT_GEMV, SM120_OP_BLOCK_SPLIT_TILED):
            bs_name = str(ir_node.attrs.get("fx_node"))
            bs_fx = fx_map.get(bs_name)
            if bs_fx is None:
                continue
            new_args = tuple(
                live_fx.get(arg.name, arg) if isinstance(arg, fx.Node) else arg
                for arg in bs_fx.args[:16]
            )
            tiled = ir_node.kind == SM120_OP_BLOCK_SPLIT_TILED
            target = torch.ops.vllm_sasser.block_split_gemv_bf16.default
            kwargs = {}
            if "dynamic_max_tiled_m" in ir_node.attrs:
                kwargs["dynamic_max_tiled_m"] = ir_node.attrs["dynamic_max_tiled_m"]
            elif tiled:
                target = torch.ops.vllm_sasser.block_split_tiled_bf16.default
                new_args += (ir_node.f[0],)
                wire = ir_node.attrs["wire"]
                if wire is not None:
                    new_args += (
                        live_fx.get(wire.packet.name, wire.packet),
                        wire.codec_id,
                    )
            with graph.inserting_before(bs_fx):
                sass_call = graph.call_function(target, args=new_args, kwargs=kwargs)
                sass_call.meta = bs_fx.meta.copy()
                sass_call.meta["lowering_certificate"] = ir_node.cert
                if "implementation_profile" in ir_node.attrs:
                    sass_call.meta["implementation_profile"] = ir_node.attrs[
                        "implementation_profile"
                    ]
            bs_fx.replace_all_uses_with(sass_call)
            live_fx[bs_name] = sass_call
            replaced_nodes.append(bs_fx)
            matched_block_split_tiled += int(tiled)
            matched_block_split += int(not tiled)

    # Strip pure mesh::parallel_fork identity markers once IR lowering finishes
    for fx_n in list(graph.nodes):
        if (
            fx_n.op == "call_function"
            and _target_name(fx_n.target) in ("mesh::parallel_fork.default", "mesh::parallel_fork")
            and len(fx_n.args) == 1
            and isinstance(fx_n.args[0], fx.Node)
        ):
            fx_n.replace_all_uses_with(fx_n.args[0])
            replaced_nodes.append(fx_n)

    # Selectively erase ONLY our replaced nodes that now have zero users (iterate to fixpoint for chains).
    if replaced_nodes:
        erased: set[fx.Node] = set()
        for _ in range(3):
            progressed = False
            for old_node in replaced_nodes:
                if old_node not in erased and not old_node.users and old_node.graph is graph:
                    graph.erase_node(old_node)
                    erased.add(old_node)
                    progressed = True
            if not progressed:
                break
        graph.lint()

    total_matched = (
        matched_add_rms
        + matched_gemv
        + matched_p2p
        + matched_block_split
        + matched_block_split_tiled
        + matched_dual_p2p
        + matched_post_ffn
        + matched_parallel_overlap
        + matched_recurrent_carry
        + matched_fwht_pack
        + matched_wcodec_blk64
    )
    if cfg.preload_kernels and total_matched > 0 and is_sm120_cuda_device():
        preload_sm120_kernels()

    rejected_reasons: list[str] = []
    for ir_node in ir_graph.nodes:
        if (
            ir_node.kind in _SM120_LOWERABLE_CANDIDATE_KINDS
            and ir_node.attrs.get("lowering_target") == LoweringTarget.REJECTED
        ):
            fx_label = (
                ir_node.attrs.get("fx_node")
                or ir_node.attrs.get("fx_norm_node")
                or ir_node.attrs.get("fx_sum_node")
                or f"kind={int(ir_node.kind)}"
            )
            reason = str(ir_node.attrs.get("rejection_reason", "rejected_by_sm120_selector"))
            rejected_reasons.append(f"{fx_label}(kind={int(ir_node.kind)}): {reason}")

    return SasserLoweringReport(
        fx_nodes_before=fx_before,
        fx_nodes_after=len(list(graph.nodes)),
        ir_nodes=len(ir_graph.nodes),
        matched_add_rmsnorm=matched_add_rms,
        matched_skinny_gemv=matched_gemv,
        matched_p2p_ar_rmsnorm=matched_p2p,
        matched_block_split_gemv=matched_block_split,
        matched_block_split_tiled=matched_block_split_tiled,
        matched_dual_p2p_post_ffn=matched_dual_p2p,
        matched_post_ffn_chain=matched_post_ffn,
        matched_parallel_branch_overlap=matched_parallel_overlap,
        matched_recurrent_carry=matched_recurrent_carry,
        matched_fwht_pack=matched_fwht_pack,
        matched_wcodec_blk64=matched_wcodec_blk64,
        matched_kv_ops=matched_kv_ops,
        matched_moe_ops=matched_moe_ops,
        matched_wire_ops=matched_wire_ops,
        matched_draft_ops=matched_draft_ops,
        rejected_ops=len(rejected_reasons),
        rejected_reasons=tuple(rejected_reasons),
        pass_log=tuple(ir_graph.pass_log),
        arena_plan=arena_plan,
        workspace_scope_id=(
            arena_plan.workspace_plan.scope_id
            if arena_plan.workspace_plan is not None
            else None
        ),
        certificates=tuple(n.cert for n in ir_graph.nodes if n.cert is not None),
        tile_algebra_summary=dict(ir_graph.metadata.get("tile_algebra_stats", {})),
        collective_stream_summary=dict(
            ir_graph.metadata.get("collective_stream_plan", {})
        ),
        recurrent_codec_certificate=dict(
            ir_graph.metadata.get("recurrent_codec_certificate", {})
        ),
        hoisted_fwht_ops=sum(
            1 for n in ir_graph.nodes if n.attrs.get("hoisted_fwht64")
        ),
    )


def emit_sm120_recurrent_carry_ptx() -> str:
    """Emit SM120 (sm_120a / PTX 8.7) decay-aware ΣΔ carry kernel mirroring Metal 4.

    Computes `s = a * (h_base + h_carry) + u_in`, quantizes `h_base_out = bf16(s)`,
    and packs the block-64 signed `int8` remainder + `fp16` scale via warp butterfly
    `shfl.sync.bfly.b32` + 2-float shared-memory reduction (zero dense FP32 state).
    """
    return """.version 8.7
.target sm_120a
.address_size 64

.visible .entry sm120_recurrent_carry_step_bf16_i8(
    .param .u64 p_h_base,
    .param .u64 p_h_carry_q,
    .param .u64 p_h_carry_sc,
    .param .u64 p_u_in,
    .param .u64 p_decay,
    .param .u64 p_out_base,
    .param .u64 p_out_carry_q,
    .param .u64 p_out_carry_sc,
    .param .u32 p_M,
    .param .u32 p_D,
    .param .u32 p_flags
) {
    .shared .align 4 .f32 sm_max[2];
    .reg .pred %p<8>;
    .reg .b16 %h<6>;
    .reg .b32 %r<16>;
    .reg .f32 %f<18>;
    .reg .b64 %rd<16>;

    mov.u32 %r0, %tid.x;          // 0..63
    mov.u32 %r1, %ctaid.x;        // blk
    mov.u32 %r2, %ctaid.y;        // row
    ld.param.u32 %r3, [p_M];
    ld.param.u32 %r4, [p_D];
    ld.param.u32 %r5, [p_flags];
    setp.ge.u32 %p0, %r2, %r3;
    @%p0 bra DONE;

    add.u32 %r6, %r4, 63;
    shr.u32 %r6, %r6, 6;          // n_blk
    shl.b32 %r7, %r1, 6;
    add.u32 %r7, %r7, %r0;        // col
    setp.lt.u32 %p1, %r7, %r4;    // valid

    mov.f32 %f0, 0f00000000;      // rem = 0.0
    @!%p1 bra REDUCE;

    mul.wide.u32 %rd0, %r2, %r4;
    cvt.u64.u32 %rd1, %r7;
    add.u64 %rd0, %rd0, %rd1;     // idx
    mul.wide.u32 %rd2, %r2, %r6;
    cvt.u64.u32 %rd3, %r1;
    add.u64 %rd2, %rd2, %rd3;     // bidx

    // Load h_base (bf16 -> f32)
    ld.param.u64 %rd4, [p_h_base];
    shl.b64 %rd5, %rd0, 1;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.u16 %h0, [%rd4];
    cvt.u32.u16 %r8, %h0;
    shl.b32 %r8, %r8, 16;
    mov.b32 %f1, %r8;             // hb

    // Load h_carry = zero ? 0 : float(i8) * float(f16_sc)
    and.b32 %r9, %r5, 2;
    setp.ne.u32 %p2, %r9, 0;
    mov.f32 %f2, 0f00000000;
    @%p2 bra LOAD_U;
    ld.param.u64 %rd6, [p_h_carry_q];
    add.u64 %rd6, %rd6, %rd0;
    ld.global.s8 %r10, [%rd6];
    cvt.rn.f32.s32 %f2, %r10;
    ld.param.u64 %rd7, [p_h_carry_sc];
    shl.b64 %rd8, %rd2, 1;
    add.u64 %rd7, %rd7, %rd8;
    ld.global.b16 %h1, [%rd7];
    cvt.f32.f16 %f3, %h1;
    mul.f32 %f2, %f2, %f3;        // hc

LOAD_U:
    ld.param.u64 %rd9, [p_u_in];
    add.u64 %rd9, %rd9, %rd5;
    ld.global.u16 %h2, [%rd9];
    cvt.u32.u16 %r11, %h2;
    shl.b32 %r11, %r11, 16;
    mov.b32 %f4, %r11;            // u

    // Decay a = has_decay ? (one_minus_z ? 1 - d : d) : 1.0
    mov.f32 %f5, 0f3F800000;      // 1.0
    and.b32 %r12, %r5, 1;
    setp.eq.u32 %p3, %r12, 0;
    @%p3 bra FMA_STEP;
    ld.param.u64 %rd10, [p_decay];
    add.u64 %rd10, %rd10, %rd5;
    ld.global.u16 %h3, [%rd10];
    cvt.u32.u16 %r13, %h3;
    shl.b32 %r13, %r13, 16;
    mov.b32 %f5, %r13;
    and.b32 %r14, %r5, 4;
    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra FMA_STEP;
    mov.f32 %f6, 0f3F800000;
    sub.f32 %f5, %f6, %f5;        // 1.0 - z

FMA_STEP:
    add.f32 %f7, %f1, %f2;        // hb + hc
    fma.rn.f32 %f8, %f5, %f7, %f4;// s = a*(hb+hc) + u
    cvt.rn.bf16.f32 %h4, %f8;     // qb
    ld.param.u64 %rd11, [p_out_base];
    add.u64 %rd11, %rd11, %rd5;
    st.global.u16 [%rd11], %h4;
    cvt.u32.u16 %r15, %h4;
    shl.b32 %r15, %r15, 16;
    mov.b32 %f9, %r15;
    sub.f32 %f0, %f8, %f9;        // rem = s - float(qb)

REDUCE:
    abs.f32 %f10, %f0;
    shfl.sync.bfly.b32 %f11, %f10, 16, 31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 8,  31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 4,  31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 2,  31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 1,  31, 0xffffffff; max.f32 %f10, %f10, %f11;
    and.b32 %r8, %r0, 31;
    setp.eq.u32 %p5, %r8, 0;
    shr.u32 %r9, %r0, 5;          // warp 0 or 1
    @%p5 st.shared.f32 [sm_max + %r9*4], %f10;
    bar.sync 0;
    ld.shared.f32 %f12, [sm_max];
    ld.shared.f32 %f13, [sm_max + 4];
    max.f32 %f12, %f12, %f13;
    mul.f32 %f12, %f12, 0f3C010204; // / 127.0
    max.f32 %f12, %f12, 0f2B8CBCCC; // max(sc, 1e-12)
    @!%p1 bra WRITE_SC;
    div.approx.f32 %f14, %f0, %f12;
    max.f32 %f14, %f14, 0fC2FE0000; // -127.0
    min.f32 %f14, %f14, 0f42FE0000; // +127.0
    cvt.rni.s32.f32 %r10, %f14;
    ld.param.u64 %rd12, [p_out_carry_q];
    add.u64 %rd12, %rd12, %rd0;
    st.global.s8 [%rd12], %r10;

WRITE_SC:
    setp.eq.u32 %p6, %r0, 0;
    @!%p6 bra DONE;
    cvt.rn.f16.f32 %h5, %f12;
    ld.param.u64 %rd13, [p_out_carry_sc];
    shl.b64 %rd8, %rd2, 1;
    add.u64 %rd13, %rd13, %rd8;
    st.global.b16 [%rd13], %h5;

DONE:
    ret;
}
"""


def compile_fx_cuda_sass(
    gm: fx.GraphModule,
    config: SasserCompileConfig | None = None,
) -> tuple[fx.GraphModule, SasserLoweringReport]:
    """Direct FX GraphModule -> SM120 literal SASS compiler (strict fail-closed, zero fallbacks)."""
    cfg = config or SasserCompileConfig()
    report = lower_fx_graph_to_sm120_sass(gm.graph, config=cfg)
    if cfg.strict_fail_closed and report.rejected_ops > 0:
        reasons = "; ".join(report.rejected_reasons)
        raise UnsupportedSm120OpError(
            f"SM120 fail-closed compilation rejected {report.rejected_ops} candidate op(s) "
            f"(zero fallbacks): {reasons}"
        )
    gm.recompile()
    return gm, report


def compile_exported_program_sm120(exported_program: Any, *, min_snr_db: float = 28.0) -> Any:
    """Compile ANY general ``torch.fx.GraphModule`` / ``torch.export.ExportedProgram``
    via the canonical FX -> ``MeshIRGraph`` frontend (``PassFuseEinsumAndStreamingChains``
    + unconditional ``PassSolveOptimalBlockSplitDtypes``) into a single native SM120
    C++/CUDA-Graph schedule (``CompiledSM120MeshGraph``) with ZERO fallbacks."""
    from .sm120_einsum_backend import CompiledSM120MeshGraph

    return CompiledSM120MeshGraph(exported_program, min_snr_db=min_snr_db)


__all__ = [
    "MG_OP_DRAFT_GATHER_GQA_BWD",
    "MG_OP_DRAFT_GATHER_GQA_BWD_CTX",
    "MG_OP_DRAFT_GATHER_GQA_FWD",
    "MG_OP_DUAL_CROSSING_NORM",
    "MG_OP_LINEAR_DW",
    "MG_OP_LM_HEAD_TOPK_CE_BWD",
    "MG_OP_OPT_ADAMW",
    "MG_OP_OPT_MUON_NS",
    "MG_OP_ZERO_F32",
    "SM120_OP_BLOCK_SPLIT_GEMV",
    "SM120_OP_BLOCK_SPLIT_TILED",
    "SM120_OP_DUAL_P2P_AR_NORM_POST_FFN",
    "SM120_OP_FUSED_ADD_RMS_NORM",
    "SM120_OP_P2P_AR_ADD_RMS_NORM",
    "SM120_OP_POST_FFN_CHAIN",
    "SM120_OP_SKINNY_GEMV_BF16",
    "TILED_BLOCK_SPLIT",
    "ArenaSlotPlan",
    "BlockSplitWireInput",
    "LoweringTarget",
    "PassBuildPartialOrderAndEffects",
    "PassCancelRedundantCastsAndFills",
    "PassCoalesceCollectivesAndScheduleStreams",
    "PassCoalesceParallelCollectivesAndNorms",
    "PassMatchStereotypicalPatterns",
    "PassPlanTransientArena",
    "PassSelectSm120Lowering",
    "SasserCompileConfig",
    "SasserLoweringReport",
    "ScopedWorkspacePlan",
    "UnsupportedSm120OpError",
    "WorkspaceSlotSpec",
    "block_split_gemv_bf16",
    "block_split_tiled_bf16",
    "compile_exported_program_sm120",
    "compile_fx_cuda_sass",
    "dual_p2p_ar_norm_post_ffn_bf16",
    "dual_p2p_ar_norm_post_ffn_spin_bf16",
    "fused_add_rmsnorm_bf16",
    "lift_fx_to_mesh_ir",
    "lower_disjoint_parallel_branches",
    "lower_fx_graph_to_sm120_sass",
    "moe_nvfp4_geglu_bf16",
    "p2p_peer_reduce",
    "plan_and_mark_parallel_collectives",
    "post_ffn_fused_chain_bf16",
    "run_sm120_ir_pipeline",
    "skinny_gemv_bf16",
    "tp2_group_dual_p2p_ar_norm_post_ffn_bf16",
    "tp2_p2p_ar_rmsnorm_bf16",
    "tp2_p2p_ar_rmsnorm_monotonic_spin_bf16",
    "tp2_p2p_ar_rmsnorm_spin_bf16",
    "verify_block_split_wire_basis",
]
