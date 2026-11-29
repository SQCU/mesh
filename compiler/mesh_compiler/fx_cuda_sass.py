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

import math
import operator
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import torch
import torch.fx as fx

from .compiled_plan import ScopedWorkspacePlan, WorkspaceSlotSpec
from .numerics_ir import (
    AS5KernelSpec,
    DataDomain,
    EquivalenceWitness,
    ExecCodomain,
    IRNode,
    IRValue,
    LoweringCertificate,
    MG_BUF_ARENA,
    MG_BUF_TRANSIENT,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_DTYPE_F16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_DTYPE_U32,
    MG_EW_ADD,
    MG_EW_COPY,
    MG_OP_ALLREDUCE,
    MG_OP_ELEMENTWISE,
    MG_OP_LINEAR,
    MG_OP_PARALLEL_FORK,
    MG_OP_PARALLEL_JOIN,
    MG_OP_RMS_NORM,
    MemScope,
    MeshIRGraph,
    NumericsContract,
    PassBuildPartialOrderAndEffects,
    PassCancelOrthogonalTransforms,
    PassHoistTransientBuffers,
    PassSelectExecCodomain,
    SM120_RTX5090_REGISTRY,
    StorageCodec,
)
from .sm120_block_split_sass import BLOCK_SPLIT_SASS_MAX_K
from .sm120_runtime import (
    block_split_gemv_bf16,
    fused_add_rmsnorm_bf16,
    is_sm120_cuda_device,
    moe_nvfp4_geglu_bf16,
    p2p_peer_reduce,
    post_ffn_fused_chain_bf16,
    preload_sm120_kernels,
    skinny_gemv_bf16,
    tp2_p2p_ar_rmsnorm_bf16,
    tp2_p2p_ar_rmsnorm_spin_bf16,
)

# SM120-private IR op kinds (non-colliding with native mesh-graph.h opcodes 1..999)
SM120_OP_FUSED_ADD_RMS_NORM = 1001
SM120_OP_SKINNY_GEMV_BF16 = 1002
SM120_OP_P2P_AR_ADD_RMS_NORM = 1003
SM120_OP_OPAQUE_USE = 1004
SM120_OP_BLOCK_SPLIT_GEMV = 1005


class LoweringTarget(str, Enum):
    """Roofline/shape-driven lowering target selected per MeshIRGraph node."""

    SM120_LITERAL_SASS = "sm120_literal_sass"
    CUSTOM_CUDA = "custom_cuda"
    PYTORCH_FALLBACK = "pytorch_fallback"


@dataclass(frozen=True)
class SasserCompileConfig:
    """Explicit, immutable compile configuration (zero os.environ side channels)."""

    enable_fused_add_rmsnorm: bool = True
    enable_skinny_gemv: bool = True
    enable_tp2_p2p_ar_rmsnorm: bool = True
    enable_block_split_gemv: bool = True
    max_skinny_gemv_m: int = 4
    min_skinny_gemv_k: int = 64
    max_skinny_gemv_n: int = 16384
    allow_symbolic_batch: bool = True
    require_sm120_device: bool = False
    preload_kernels: bool = False
    registry: tuple[AS5KernelSpec, ...] = SM120_RTX5090_REGISTRY

    def __post_init__(self) -> None:
        if not self.registry:
            raise ValueError("SasserCompileConfig.registry must be non-empty")
        if not any(s.codec == StorageCodec.BF16 for s in self.registry):
            raise ValueError("SasserCompileConfig.registry must include a StorageCodec.BF16 entry")


@dataclass
class ArenaSlotPlan:
    """Static partial-order interference arena coloring result for transient IRValues."""

    value_to_slot: dict[str, int] = field(default_factory=dict)
    slot_sizes: list[int] = field(default_factory=list)
    raw_transient_bytes: int = 0
    aliased_arena_bytes: int = 0
    escaped_values: tuple[str, ...] = ()
    workspace_plan: ScopedWorkspacePlan | None = None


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
    cancelled_redundant_ops: int = 0
    pass_log: tuple[str, ...] = ()
    arena_plan: ArenaSlotPlan = field(default_factory=ArenaSlotPlan)
    workspace_scope_id: str | None = None
    certificates: tuple[LoweringCertificate, ...] = ()

    @property
    def total_matches(self) -> int:
        return (
            self.matched_add_rmsnorm
            + self.matched_skinny_gemv
            + self.matched_p2p_ar_rmsnorm
            + self.matched_block_split_gemv
        )


# Exact functional overload whitelists (NEVER match .out / .maybe_inplace / in-place ops!)
_FUNCTIONAL_ADD_TARGETS = frozenset({
    "aten::add.Tensor",
    "aten::add",
    "torch.add",
    "operator.add",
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


def _torch_to_mg_dtype(dt: torch.dtype | None) -> int:
    if dt == torch.bfloat16:
        return MG_DTYPE_BF16
    if dt == torch.float16:
        return MG_DTYPE_F16
    if dt == torch.float32:
        return MG_DTYPE_F32
    if dt in (torch.int32, torch.int64):
        return MG_DTYPE_I32
    return MG_DTYPE_U32


def _target_name(target: Any) -> str:
    if target is operator.add:
        return "operator.add"
    if target is torch.add:
        return "torch.add"
    if target is torch.nn.functional.linear:
        return "aten::linear.default"
    if isinstance(target, str):
        return target
    if hasattr(target, "name"):
        try:
            return str(target.name())
        except TypeError:
            pass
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


# ---- Direct FX Graph -> MeshIRGraph Lifter ----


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
                            u=[0, MG_EW_ADD, 0, 0, 0, 0, 0, 0],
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

        # 5. Explicit 2-buffer TP2 P2P peer reduce contract ONLY (never generic vllm::all_reduce)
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
                    nodes.append(
                        IRNode(
                            kind=MG_OP_ALLREDUCE,
                            mg_dtype=_torch_to_mg_dtype(l_dt),
                            inputs=[l_arg.name, p_arg.name],
                            outputs=[fx_node.name],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={
                                "fx_node": fx_node.name,
                                "torch_dtype": l_dt,
                                "device": l_dev,
                                "shape": l_sh,
                                "explicit_tp2_p2p": True,
                            },
                        )
                    )
                    matched = True

        # 6. Multi-precision BlockSplit linear (sm120::block_split_linear -> literal-SASS GEMV M=1..4)
        elif _is_exact_target(fx_node, _BLOCK_SPLIT_LINEAR_TARGETS):
            if (
                len(fx_node.args) == 16
                and not fx_node.kwargs
                and isinstance(fx_node.args[0], fx.Node)
                and all(isinstance(fx_node.args[i], int) for i in range(11, 16))
            ):
                x_arg = fx_node.args[0]
                x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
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
                ):
                    k_total = int(x_sh[-1])
                    m = _leading_m_from_dims(x_sh)
                    bs_inps: list[str] = []
                    _collect_fx_node_inputs(fx_node.args[:11], bs_inps)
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

    return MeshIRGraph(nodes=nodes, values=values), fx_map


# ---- Composable SM120 IR Passes ----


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
                replacements[norm_idx] = fused
                removed.add(i)
                removed.add(add_idx)
                rewrites += 1

        # Pass B: Residual ADD + earliest RMSNorm (supports fan-out like Gemma-4 pre_ffn_1 + pre_ffn_2)
        if self.config.enable_fused_add_rmsnorm:
            for i, node in enumerate(graph.nodes):
                if i in removed or node.kind != MG_OP_ELEMENTWISE or int(node.u[1]) != MG_EW_ADD:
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
                    and (k_in % 8) == 0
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


class PassSelectSm120Lowering:
    """Roofline/shape-driven lowering target selector for SM120 literal SASS vs fallback."""

    def __init__(self, config: SasserCompileConfig) -> None:
        self.config = config

    def run(self, graph: MeshIRGraph) -> int:
        selected = 0
        bf16_spec = next(s for s in self.config.registry if s.codec == StorageCodec.BF16)
        for node in graph.nodes:
            dev = node.attrs.get("device")
            if self.config.require_sm120_device and not is_sm120_cuda_device(dev):
                node.attrs["lowering_target"] = LoweringTarget.PYTORCH_FALLBACK
                continue

            if node.kind == SM120_OP_FUSED_ADD_RMS_NORM:
                h = int(node.u[1])
                if (
                    self.config.enable_fused_add_rmsnorm
                    and node.mg_dtype == MG_DTYPE_BF16
                    and h > 0
                    and (h % 8) == 0
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.PYTORCH_FALLBACK
            elif node.kind == SM120_OP_P2P_AR_ADD_RMS_NORM:
                h = int(node.u[1])
                if (
                    self.config.enable_tp2_p2p_ar_rmsnorm
                    and node.mg_dtype == MG_DTYPE_BF16
                    and h > 0
                    and (h % 8) == 0
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.PYTORCH_FALLBACK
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
                    and (k_in % 8) == 0
                    and k_in >= self.config.min_skinny_gemv_k
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.PYTORCH_FALLBACK
            elif node.kind == SM120_OP_BLOCK_SPLIT_GEMV:
                m = int(node.u[0])
                k_total, k_fp4, k_fp8, k_hp, mid_codec_id = (
                    int(node.u[2]),
                    int(node.u[3]),
                    int(node.u[4]),
                    int(node.u[5]),
                    int(node.u[6]),
                )
                m_ok = (1 <= m <= 4) or (m == -1 and self.config.allow_symbolic_batch)
                if (
                    self.config.enable_block_split_gemv
                    and m_ok
                    and mid_codec_id == -1
                    and k_total <= BLOCK_SPLIT_SASS_MAX_K
                    and (k_fp4 % 64) == 0
                    and (k_fp8 % 16) == 0
                    and (k_hp % 8) == 0
                    and (k_fp4 + k_fp8 + k_hp) == k_total
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.PYTORCH_FALLBACK
            else:
                node.attrs.setdefault("lowering_target", LoweringTarget.PYTORCH_FALLBACK)

        graph.pass_log.append(f"PassSelectSm120Lowering(selected={selected})")
        return selected


class PassPlanTransientArena:
    """Partial-order co-reachability interference coloring over ``MG_BUF_TRANSIENT`` values."""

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

        candidates: list[tuple[int, int, str]] = []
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
            b_idx = first_birth.get(name)
            if b_idx is not None:
                candidates.append((b_idx, val.nbytes, name))
        candidates.sort(key=lambda item: (item[0], -item[1], item[2]))

        slot_members: list[list[str]] = []
        slot_sizes: list[int] = []
        val_to_slot: dict[str, int] = {}
        raw_bytes = 0

        for _b_idx, nbytes, name in candidates:
            raw_bytes += nbytes
            assigned = -1
            for s_idx, members in enumerate(slot_members):
                if not any(graph.is_co_reachable(name, other) for other in members):
                    assigned = s_idx
                    members.append(name)
                    slot_sizes[s_idx] = max(slot_sizes[s_idx], nbytes)
                    break
            if assigned < 0:
                assigned = len(slot_members)
                slot_members.append([name])
                slot_sizes.append(nbytes)
            val_to_slot[name] = assigned
            graph.values[name].buf_id = assigned

        offset = 0
        slot_specs: list[WorkspaceSlotSpec] = []
        eff_align = max(1, int(align))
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
                    workspace_scope_id=scope_id,
                )

        plan = ArenaSlotPlan(
            value_to_slot=val_to_slot,
            slot_sizes=slot_sizes,
            raw_transient_bytes=raw_bytes,
            aliased_arena_bytes=sum(slot_sizes),
            escaped_values=tuple(sorted(escaped)),
            workspace_plan=workspace_plan,
        )
        graph.pass_log.append(
            f"PassPlanTransientArena(slots={len(slot_sizes)}, "
            f"raw={raw_bytes}, aliased={plan.aliased_arena_bytes}, "
            f"scope={scope_id})"
        )
        return plan


def run_sm120_ir_pipeline(
    graph: MeshIRGraph,
    config: SasserCompileConfig | None = None,
) -> tuple[MeshIRGraph, ArenaSlotPlan]:
    """Execute the complete feed-forward SM120 IR pass pipeline."""
    cfg = config or SasserCompileConfig()
    PassMatchStereotypicalPatterns(cfg).run(graph)
    PassCancelOrthogonalTransforms().run(graph)
    PassCancelRedundantCastsAndFills().run(graph)
    PassSelectExecCodomain().run(graph)
    PassSelectSm120Lowering(cfg).run(graph)
    PassHoistTransientBuffers().run(graph)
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


def lower_fx_graph_to_sm120_sass(
    graph: fx.Graph,
    config: SasserCompileConfig | None = None,
) -> SasserLoweringReport:
    """Lift ``fx.Graph`` -> ``MeshIRGraph``, run SM120 passes, and rewrite matched subgraphs safely."""
    cfg = config or SasserCompileConfig()
    fx_before = len(list(graph.nodes))

    ir_graph, fx_map = lift_fx_to_mesh_ir(graph)
    ir_graph, arena_plan = run_sm120_ir_pipeline(ir_graph, cfg)

    # Track live replacement FX node per original value name so chained matches
    # (e.g. linear1 -> linear2 or add+rmsnorm -> linear) NEVER resurrect replaced producers!
    live_fx: dict[str, fx.Node] = dict(fx_map)

    matched_add_rms = 0
    matched_gemv = 0
    matched_p2p = 0
    matched_block_split = 0
    replaced_nodes: list[fx.Node] = []

    for ir_node in ir_graph.nodes:
        if ir_node.attrs.get("lowering_target") != LoweringTarget.SM120_LITERAL_SASS:
            continue

        graph_nodes = list(graph.nodes)
        order = _fx_node_order(graph)

        if ir_node.kind == SM120_OP_P2P_AR_ADD_RMS_NORM:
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

        elif ir_node.kind == SM120_OP_BLOCK_SPLIT_GEMV:
            bs_name = str(ir_node.attrs.get("fx_node"))
            bs_fx = fx_map.get(bs_name)
            if bs_fx is None:
                continue
            new_args = tuple(
                live_fx.get(arg.name, arg) if isinstance(arg, fx.Node) else arg
                for arg in bs_fx.args
            )
            with graph.inserting_before(bs_fx):
                sass_call = graph.call_function(
                    torch.ops.vllm_sasser.block_split_gemv_bf16.default,
                    args=new_args,
                )
                if "val" in bs_fx.meta:
                    sass_call.meta["val"] = bs_fx.meta["val"]
            bs_fx.replace_all_uses_with(sass_call)
            live_fx[bs_name] = sass_call
            replaced_nodes.append(bs_fx)
            matched_block_split += 1

    # Selectively erase ONLY our replaced nodes that now have zero users (never touch unrelated ops!)
    if replaced_nodes:
        for old_node in replaced_nodes:
            if not old_node.users and old_node.graph is graph:
                graph.erase_node(old_node)
        graph.lint()

    if (
        cfg.preload_kernels
        and (matched_add_rms + matched_gemv + matched_p2p + matched_block_split) > 0
        and is_sm120_cuda_device()
    ):
        preload_sm120_kernels()

    return SasserLoweringReport(
        fx_nodes_before=fx_before,
        fx_nodes_after=len(list(graph.nodes)),
        ir_nodes=len(ir_graph.nodes),
        matched_add_rmsnorm=matched_add_rms,
        matched_skinny_gemv=matched_gemv,
        matched_p2p_ar_rmsnorm=matched_p2p,
        matched_block_split_gemv=matched_block_split,
        pass_log=tuple(ir_graph.pass_log),
        arena_plan=arena_plan,
        workspace_scope_id=(
            arena_plan.workspace_plan.scope_id
            if arena_plan.workspace_plan is not None
            else None
        ),
        certificates=tuple(n.cert for n in ir_graph.nodes if n.cert is not None),
    )


def compile_fx_cuda_sass(
    gm: fx.GraphModule,
    config: SasserCompileConfig | None = None,
) -> tuple[fx.GraphModule, SasserLoweringReport]:
    """Direct FX GraphModule -> SM120 literal SASS compiler (bypasses PyTorch Inductor)."""
    report = lower_fx_graph_to_sm120_sass(gm.graph, config=config)
    gm.recompile()
    return gm, report


__all__ = [
    "ArenaSlotPlan",
    "LoweringTarget",
    "PassBuildPartialOrderAndEffects",
    "PassCancelRedundantCastsAndFills",
    "PassMatchStereotypicalPatterns",
    "PassPlanTransientArena",
    "PassSelectSm120Lowering",
    "SM120_OP_BLOCK_SPLIT_GEMV",
    "SM120_OP_FUSED_ADD_RMS_NORM",
    "SM120_OP_P2P_AR_ADD_RMS_NORM",
    "SM120_OP_SKINNY_GEMV_BF16",
    "SasserCompileConfig",
    "SasserLoweringReport",
    "ScopedWorkspacePlan",
    "WorkspaceSlotSpec",
    "block_split_gemv_bf16",
    "compile_fx_cuda_sass",
    "fused_add_rmsnorm_bf16",
    "lift_fx_to_mesh_ir",
    "lower_fx_graph_to_sm120_sass",
    "moe_nvfp4_geglu_bf16",
    "p2p_peer_reduce",
    "post_ffn_fused_chain_bf16",
    "run_sm120_ir_pipeline",
    "skinny_gemv_bf16",
    "tp2_p2p_ar_rmsnorm_bf16",
    "tp2_p2p_ar_rmsnorm_spin_bf16",
]
