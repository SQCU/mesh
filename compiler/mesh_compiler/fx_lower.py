# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical Backend-Agnostic PyTorch FX -> MeshIRGraph Frontend Lifter.

Single source of truth for FX graph inspection, shape/dtype metadata extraction,
pattern matching (RMSNorm, SwiGLU/GeGLU, RoPE, linear/matmul, attention,
decomposed softmax, elementwise, residual add), and FX -> ``MeshIRGraph``
lifting shared by ``mesh_compiler.fx_metal`` and ``mesh_compiler.fx_cuda_sass``.

Strictly backend-agnostic: imports ONLY ``numerics_ir``, ``codec_registry``,
``hardware_model`` (and lazy ``codec_algebra``), ``torch.fx``, and stdlib.
Zero imports of ``air_emitter``, ``sm120_*``, ``fx_metal``, or ``numpy``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import math
import operator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .codec_algebra import CodecDescriptor

import torch
import torch.fx as fx
from torch.export.graph_signature import InputKind

from . import numerics_ir as _numerics_ir
from .algebra import RED_SUM_F32, REGISTRY as ALGEBRA_REGISTRY
from .codec_registry import DataDomain, ExecCodomain, StorageCodec
from .contract_ir import (
    EpilogueSpec,
    MixedTensorDomain,
    StreamingSoftmaxContract,
    TensorAtom,
    TensorContract,
    row_major_strides,
)
from .fx_einsum_desugar import (
    decompose_multi_einsum,
    desugar_binary_einsum,
    desugar_unary_einsum_permute,
)
from .hardware_model import M5_ULTRA_NODE, NodeArch, TilePlan, get_node_arch, solve_tile_plan
from .numerics_ir import (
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
    MG_EW_ADD_SCALE,
    MG_EW_COPY,
    MG_EW_GELU,
    MG_EW_MUL,
    MG_EW_MUL_SLICE,
    MG_EW_RELU,
    MG_EW_RES_SCALE,
    MG_EW_RSUB_CONST,
    MG_EW_SCALE,
    MG_EW_SIGMOID,
    MG_EW_SILU,
    MG_EW_SOFTCAP,
    MG_EW_SUB,
    MG_EW_TANH,
    MG_OP_ACT_WIRE_CODEC,
    MG_OP_ALLREDUCE,
    MG_OP_CROSSING_SUM_NORM,
    MG_OP_ELEMENTWISE,
    MG_OP_EP_RDMA_COMBINE,
    MG_OP_EP_RDMA_DISPATCH,
    MG_OP_GATE_UP_ACT,
    MG_OP_HEAD_NORM_ROPE,
    MG_OP_INKLING2_DENSE_ATTN_FWD,
    MG_OP_INKLING2_SPLIT_ATTN_FWD,
    MG_OP_KV_SDPA_DECODE,
    MG_OP_LINEAR,
    MG_OP_LINEAR_PUBLISH,
    MG_OP_PAGED_MIXED_ATTENTION,
    MG_OP_QUANT_MATERIALIZE,
    MG_OP_RECURRENT_CARRY_STEP,
    MG_OP_RMS_NORM,
    MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
    MG_OP_WCODEC_LINEAR,
    MG_OP_WCODEC_LINEAR_PUBLISH,
    MG_OP_WIRE_TO_WCODEC_ACT,
    MG_WIRE_AUTO,
    MG_WIRE_BF16,
    MG_WIRE_F32,
    MG_WIRE_GATHER,
    MG_WIRE_HAD6_PK,
    MG_WIRE_HAD8,
    MG_WIRE_HAD8_GATHER,
    IRNode,
    IRValue,
    MeshIRGraph,
    build_node_kernel_specs,
    run_numerics_ir_pipeline,
)
from .tile_monoid_ir import (
    AffineGuard,
    EpilogueNode,
    LayoutMorphism,
    MapCoordNode,
    MonoidFoldNode,
    MonoidSpec,
    TensorType,
    TileMonoidProgram,
    lift_affine_scan_to_tile_ir,
    lift_contract_to_tile_ir,
    lift_matrix_scan_to_tile_ir,
    lift_paged_attention_to_tile_ir,
    lift_pointwise_to_tile_ir,
    lift_repr_convert_to_tile_ir,
    lift_rms_norm_to_tile_ir,
    lift_rope_to_tile_ir,
    lift_streaming_softmax_to_tile_ir,
    sum_monoid,
)

FX_OP_OPAQUE_USE: int = 1004
MG_OP_DRAFT_GATHER_GQA_FWD: int = int(getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_FWD", 115))
MG_OP_DRAFT_GATHER_GQA_BWD: int = int(getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD", 116))
MG_OP_LM_HEAD_TOPK_CE_BWD: int = int(getattr(_numerics_ir, "MG_OP_LM_HEAD_TOPK_CE_BWD", 117))
MG_OP_DRAFT_GATHER_GQA_BWD_CTX: int = int(getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", 118))
MG_OP_OPT_ADAMW: int = int(getattr(_numerics_ir, "MG_OP_OPT_ADAMW", 119))
MG_OP_OPT_MUON_NS: int = int(getattr(_numerics_ir, "MG_OP_OPT_MUON_NS", 125))
MG_OP_AIR_KERNEL: int = int(getattr(_numerics_ir, "MG_OP_AIR_KERNEL", 128))

# Exact functional overload whitelists (NEVER match .out / .maybe_inplace / in-place ops!)
FUNCTIONAL_ADD_TARGETS = frozenset({"aten::add.Tensor", "aten::add", "torch.add", "operator.add"})
FUNCTIONAL_MUL_TARGETS = frozenset({"aten::mul.Tensor", "aten::mul", "torch.mul", "operator.mul"})
FUNCTIONAL_RMS_NORM_TARGETS = frozenset({
    "vllm_ir::rms_norm.default", "vllm_ir::rms_norm", "mesh::rms_norm.default", "mesh::rms_norm",
})
FUNCTIONAL_LINEAR_TARGETS = frozenset({
    "aten::linear.default", "aten::linear", "torch._C._nn.linear", "linear",
})
FUNCTIONAL_MM_TARGETS = frozenset({"aten::mm.default", "aten::mm", "aten::matmul.default", "aten::matmul"})
DRAFT_GATHER_GQA_FWD_TARGETS = frozenset({
    "mesh::draft_gather_gqa_fwd.default", "mesh::draft_gather_gqa_fwd",
    "vllm_sasser::draft_gather_gqa_fwd.default", "vllm_sasser::draft_gather_gqa_fwd",
})
DRAFT_GATHER_GQA_BWD_TARGETS = frozenset({
    "mesh::draft_gather_gqa_bwd.default", "mesh::draft_gather_gqa_bwd",
    "vllm_sasser::draft_gather_gqa_bwd.default", "vllm_sasser::draft_gather_gqa_bwd",
})
DRAFT_GATHER_GQA_BWD_CTX_TARGETS = frozenset({
    "mesh::draft_gather_gqa_bwd_ctx.default", "mesh::draft_gather_gqa_bwd_ctx",
    "vllm_sasser::draft_gather_gqa_bwd_ctx.default", "vllm_sasser::draft_gather_gqa_bwd_ctx",
})
LM_HEAD_TOPK_CE_BWD_TARGETS = frozenset({
    "mesh::lm_head_topk_ce_bwd.default", "mesh::lm_head_topk_ce_bwd",
    "vllm_sasser::lm_head_topk_ce_bwd.default", "vllm_sasser::lm_head_topk_ce_bwd",
})
OPT_ADAMW_TARGETS = frozenset({
    "mesh::opt_adamw_step.default", "mesh::opt_adamw_step",
    "vllm_sasser::opt_adamw_step.default", "vllm_sasser::opt_adamw_step",
})
OPT_MUON_NS_TARGETS = frozenset({
    "mesh::opt_muon_ns_step.default", "mesh::opt_muon_ns_step",
    "vllm_sasser::opt_muon_ns_step.default", "vllm_sasser::opt_muon_ns_step",
})

_DRAFT_MASK_MODE_MAP: dict[str, int] = {"parallel": 0, "causal": 1, "block_recurrent": 2}
_ARENA_ALIGN_BYTES: int = 256


# ---- Pure Arithmetic Draft Scratch & Mask-Mode Helpers (zero backend deps) ----


def parse_draft_mask_mode(mask_mode: int | str | None = None, *, causal_draft: bool = False) -> int:
    if mask_mode is None:
        return 1 if causal_draft else 0
    if isinstance(mask_mode, int) and not isinstance(mask_mode, bool):
        if mask_mode not in (0, 1, 2):
            raise ValueError(f"Unsupported draft mask_mode int: {mask_mode}")
        return 1 if (mask_mode == 0 and causal_draft) else mask_mode
    key = str(mask_mode).strip().lower()
    if key not in _DRAFT_MASK_MODE_MAP:
        raise ValueError(f"Unsupported draft mask_mode={mask_mode!r}; expected {sorted(_DRAFT_MASK_MODE_MAP)}")
    mode = _DRAFT_MASK_MODE_MAP[key]
    return 1 if (mode == 0 and causal_draft) else mode


def _align_up(value: int, align: int = _ARENA_ALIGN_BYTES) -> int:
    return 0 if value <= 0 else ((value + align - 1) // align) * align


def estimate_draft_gqa_fwd_scratch_bytes(nb: int, h_kv: int, g: int, blk: int, k_ctx: int, d: int) -> int:
    _ = (nb, h_kv, g, blk, k_ctx, d)
    return _ARENA_ALIGN_BYTES


def estimate_draft_gqa_bwd_scratch_bytes(nb: int, h_kv: int, g: int, blk: int, k_ctx: int, d: int) -> int:
    _ = (g, k_ctx)
    if nb <= 0 or h_kv <= 0 or blk <= 0 or d <= 0:
        return _ARENA_ALIGN_BYTES
    return 2 * _align_up(int(nb) * int(h_kv) * int(blk) * int(d) * 4) + _ARENA_ALIGN_BYTES


def estimate_lm_head_topk_ce_scratch_bytes(n: int, d: int, v: int) -> int:
    if n <= 0 or d <= 0 or v <= 0:
        return _ARENA_ALIGN_BYTES
    vc = 2048 if n > 1024 else (4096 if n > 512 else (8192 if n > 256 else 16384))
    if vc > v:
        vc = ((v + 63) // 64) * 64
    vc = max(64, vc)
    nbn = (vc + 63) // 64
    return _align_up(n * vc * 2) + _align_up(n * d * 4) + 2 * _align_up(n * nbn * 4) + _align_up(n * 3 * 4)


def estimate_muon_ns_scratch_bytes(rows: int, cols: int) -> int:
    if rows <= 0 or cols <= 0:
        return _ARENA_ALIGN_BYTES
    m, n = min(int(rows), int(cols)), max(int(rows), int(cols))
    mp, np_ = ((m + 63) // 64) * 64, ((n + 63) // 64) * 64
    return (
        2 * _align_up(mp * np_ * 2) + 2 * _align_up(mp * mp * 2)
        + _align_up(mp * np_) + _align_up(mp * mp) + _ARENA_ALIGN_BYTES
    )


# ---- Canonical Dtype, Shape, and FX Node Inspection Helpers ----


def torch_to_mg_dtype(dt: torch.dtype | None, *, strict: bool = False) -> int:
    """Map ``torch.dtype`` to canonical MeshIR ``MG_DTYPE_*`` tag."""
    if dt == torch.bfloat16:
        return MG_DTYPE_BF16
    if dt == torch.float16:  # mesh-dtype-allow: metadata classifier & C ABI dtype tag mapping
        return MG_DTYPE_F16
    if dt == torch.float32:
        return MG_DTYPE_F32
    if dt in (torch.int32, torch.int64):
        return MG_DTYPE_I32
    if dt in (
        torch.uint8, torch.int8, torch.bool,
        getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None),
    ):
        return MG_DTYPE_U32
    if strict:
        raise ValueError(f"Unsupported dtype for mesh-graph lowering: {dt}")
    return MG_DTYPE_U32


def torch_nbytes(shape: tuple[int, ...], dt: torch.dtype) -> int:
    itemsize = 4 if dt == torch.int64 else dt.itemsize
    return math.prod(shape) * itemsize


def dtype_itemsize(mg_dt: int) -> int:
    return 2 if mg_dt in (MG_DTYPE_BF16, MG_DTYPE_F16) else 4


def shape_nbytes(shape: tuple[int, ...] | None, dt: torch.dtype | None) -> int:
    if not shape or any(s < 0 for s in shape):
        return 0
    return math.prod(shape) * (dt.itemsize if dt is not None else 2)


def node_shape_dtype(node: fx.Node) -> tuple[tuple[int, ...], int]:
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return tuple(int(s) for s in val.shape), torch_to_mg_dtype(val.dtype, strict=True)
    raise RuntimeError(f"FX node {node.name} ({node.target}) missing FakeTensor metadata")


def node_nbytes(node: fx.Node) -> int:
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return torch_nbytes(tuple(int(s) for s in val.shape), val.dtype)
    sh, dt = node_shape_dtype(node)
    return math.prod(sh) * dtype_itemsize(dt)


def target_name(target: Any) -> str:
    """Return canonical qualified op name for an FX node target."""
    if target is operator.add:
        return "operator.add"
    if target is operator.mul:
        return "operator.mul"
    if target is operator.getitem:
        return "operator.getitem"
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


def is_op(node: fx.Node, *suffixes: str) -> bool:
    if node.op != "call_function":
        return False
    tn = target_name(node.target)
    return any(tn == s or tn.startswith(s + ".") for s in suffixes)


def is_exact_target(node: fx.Node, allowed: frozenset[str]) -> bool:
    return node.op == "call_function" and target_name(node.target) in allowed


def is_potentially_mutating(node: fx.Node) -> bool:
    """Conservatively detect FX ops that mutate inputs or alias storage."""
    if node.op == "call_method":
        return str(node.target).endswith("_")
    if node.op != "call_function":
        return False
    schema = getattr(node.target, "_schema", None)
    if schema is not None:
        return bool(schema.is_mutable)
    tn = target_name(node.target)
    return tn.split(".")[0].endswith("_") or ".out" in tn or "inplace" in tn


def node_meta_info_sym(
    node: fx.Node,
) -> tuple[tuple[int | None, ...] | None, torch.dtype | None, torch.device | None, tuple[Any, ...] | None]:
    """Extract shape preserving concrete ints while marking SymInts as None."""
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        raw = tuple(val.shape)
        dims = tuple(int(s) if (isinstance(s, int) and not isinstance(s, bool)) else None for s in raw)
        return dims, val.dtype, val.device, raw
    tm = node.meta.get("tensor_meta")
    if tm is not None and hasattr(tm, "shape"):
        raw = tuple(tm.shape)
        dims = tuple(int(s) if (isinstance(s, int) and not isinstance(s, bool)) else None for s in raw)
        return dims, getattr(tm, "dtype", None), getattr(tm, "device", None), raw
    return None, None, None, None


def node_meta_info(
    node: fx.Node,
) -> tuple[tuple[int, ...] | None, torch.dtype | None, torch.device | None]:
    """Extract concrete integer shape, dtype, and device safely without specializing SymInts."""
    dims_sym, dt, dev, _ = node_meta_info_sym(node)
    if dims_sym is None or any(d is None for d in dims_sym):
        return None, dt, dev
    return tuple(int(d) for d in dims_sym if d is not None), dt, dev


def leading_m_from_dims(dims: tuple[int | None, ...]) -> int:
    if len(dims) <= 1:
        return 1
    lead = dims[:-1]
    return -1 if any(d is None for d in lead) else math.prod(int(d) for d in lead if d is not None)


def shapes_structurally_equal(raw_a: tuple[Any, ...] | None, raw_b: tuple[Any, ...] | None) -> bool:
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


def extract_2d_transpose_source(node: fx.Node) -> fx.Node | None:
    """Return underlying 2D matrix W iff ``node`` is an exact 2D transpose of W."""
    if node.op != "call_function":
        return None
    tn = target_name(node.target)
    if tn in ("aten::t.default", "aten::t") and len(node.args) == 1:
        src = node.args[0]
        if isinstance(src, fx.Node):
            sh, _, _ = node_meta_info(src)
            if sh is not None and len(sh) == 2:
                return src
        return None
    if tn in ("aten::transpose.int", "aten::transpose") and len(node.args) >= 3:
        src, d0, d1 = node.args[0], node.args[1], node.args[2]
        if isinstance(src, fx.Node) and isinstance(d0, int) and isinstance(d1, int):
            sh, _, _ = node_meta_info(src)
            if sh is not None and len(sh) == 2 and {d0 if d0 >= 0 else d0 + 2, d1 if d1 >= 0 else d1 + 2} == {0, 1}:
                return src
    if tn in ("aten::permute.default", "aten::permute") and len(node.args) >= 2:
        src, pdims = node.args[0], node.args[1]
        if isinstance(src, fx.Node) and isinstance(pdims, (list, tuple)) and len(pdims) == 2:
            d_a, d_b = pdims[0], pdims[1]
            if isinstance(d_a, int) and isinstance(d_b, int):
                sh, _, _ = node_meta_info(src)
                if sh is not None and len(sh) == 2 and (d_a if d_a >= 0 else d_a + 2, d_b if d_b >= 0 else d_b + 2) == (1, 0):
                    return src
    return None


def extract_const_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def collect_fx_node_inputs(obj: Any, out: list[str]) -> None:
    if isinstance(obj, fx.Node):
        out.append(obj.name)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            collect_fx_node_inputs(x, out)
    elif isinstance(obj, dict):
        for x in obj.values():
            collect_fx_node_inputs(x, out)


# ---- Shared FX Op Classifiers & Pattern Matchers ----


def is_einsum_op(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    return node.target is torch.einsum or is_op(node, "aten::einsum")


def is_linear_op(node: fx.Node) -> bool:
    if is_op(node, "aten::linear"):
        return True
    if (
        is_op(node, "aten::mm", "aten::matmul")
        and len(node.args) >= 2
        and isinstance(node.args[1], fx.Node)
        and is_op(node.args[1], "aten::t", "aten::transpose")
    ):
        w_orig = node.args[1].args[0]
        w_val = w_orig.meta.get("val") if isinstance(w_orig, fx.Node) else None
        return not (w_val is not None and len(w_val.shape) > 2)
    return False


def linear_args(node: fx.Node) -> tuple[fx.Node, fx.Node]:
    x_arg = node.args[0]
    w_raw = node.args[1]
    if is_op(node, "aten::linear"):
        w_arg = w_raw
    else:
        if not isinstance(w_raw, fx.Node):
            raise TypeError(f"Expected fx.Node weight transpose in {node.name}, got {type(w_raw).__name__}")
        w_arg = w_raw.args[0]
    if not (isinstance(x_arg, fx.Node) and isinstance(w_arg, fx.Node)):
        raise TypeError(
            f"Expected fx.Node linear arguments in {node.name}, got ({type(x_arg).__name__}, {type(w_arg).__name__})"
        )
    return x_arg, w_arg


def linear_bias(node: fx.Node) -> fx.Node | None:
    if is_op(node, "aten::linear") and len(node.args) > 2 and isinstance(node.args[2], fx.Node):
        return node.args[2]
    bias_kw = node.kwargs.get("bias")
    return bias_kw if (is_op(node, "aten::linear") and isinstance(bias_kw, fx.Node)) else None


def is_view_op(node: fx.Node) -> bool:
    return is_op(
        node, "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::squeeze",
        "aten::unsqueeze", "aten::flatten", "aten::unflatten", "aten::alias", "aten::contiguous",
    )


def single_user_chain(node: fx.Node) -> fx.Node | None:
    users = [u for u in node.users if u.op != "output"]
    return users[0] if len(users) == 1 else None


def is_gelu_op(node: fx.Node) -> bool:
    return is_op(node, "aten::gelu")


def is_silu_op(node: fx.Node) -> bool:
    return is_op(node, "aten::silu")


def is_cast_op(node: fx.Node) -> bool:
    return is_op(node, "aten::_to_copy", "aten::to", "prims::convert_element_type")


def unwrap_cast(node: Any) -> Any:
    while isinstance(node, fx.Node) and is_cast_op(node):
        node = node.args[0]
    return node


def resolve_rms_norm_weight(node: fx.Node) -> tuple[fx.Node, fx.Node | None, float] | None:
    """Resolve ``(x, weight, eps)`` for ``mesh::rms_norm``, ``vllm_ir::rms_norm``, or ``aten::rms_norm``."""
    if is_op(node, "mesh::rms_norm", "vllm_ir::rms_norm"):
        if len(node.args) < 2:
            return None
        x, w = node.args[0], node.args[1]
        eps_raw = node.args[2] if len(node.args) >= 3 else node.kwargs.get("epsilon", node.kwargs.get("eps", 1e-6))
        eps = extract_const_float(eps_raw)
        if isinstance(x, fx.Node) and (w is None or isinstance(w, fx.Node)) and eps is not None:
            return (x, w, eps)
        return None
    if is_op(node, "aten::rms_norm"):
        if not node.args:
            return None
        x = node.args[0]
        w = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight")
        eps_raw = node.args[3] if len(node.args) > 3 else node.kwargs.get("eps", 1e-6)
        eps = 1e-6 if eps_raw is None else extract_const_float(eps_raw)
        if isinstance(x, fx.Node) and (w is None or isinstance(w, fx.Node)) and eps is not None:
            return (x, w, eps)
        return None
    return None


def match_gated_ffn_pattern(
    node: fx.Node,
) -> tuple[fx.Node, fx.Node, fx.Node, int, fx.Node, fx.Node, fx.Node] | None:
    """Match SwiGLU/GeGLU ``mul(act(linear(x, W_gate)), linear(x, W_up))`` at the ``mul`` node."""
    if not is_exact_target(node, FUNCTIONAL_MUL_TARGETS) or len(node.args) != 2:
        return None
    a0, a1 = node.args[0], node.args[1]
    if not (isinstance(a0, fx.Node) and isinstance(a1, fx.Node)):
        return None
    for act_cand, up_cand in ((unwrap_cast(a0), unwrap_cast(a1)), (unwrap_cast(a1), unwrap_cast(a0))):
        if not (isinstance(act_cand, fx.Node) and isinstance(up_cand, fx.Node)):
            continue
        if not (is_silu_op(act_cand) or is_gelu_op(act_cand)):
            continue
        gate_cand = unwrap_cast(act_cand.args[0]) if act_cand.args else None
        if not (
            isinstance(gate_cand, fx.Node) and is_linear_op(gate_cand) and linear_bias(gate_cand) is None
            and is_linear_op(up_cand) and linear_bias(up_cand) is None
        ):
            continue
        gx, gw = linear_args(gate_cand)
        ux, uw = linear_args(up_cand)
        if gx is ux and isinstance(gx, fx.Node) and isinstance(gw, fx.Node) and isinstance(uw, fx.Node):
            return gx, gw, uw, (1 if is_silu_op(act_cand) else 0), gate_cand, act_cand, up_cand
    return None


def match_residual_add_rmsnorm(
    node: fx.Node,
) -> tuple[fx.Node, fx.Node, fx.Node, float, fx.Node] | None:
    """Match ``rms_norm(add(x, residual), w, eps)`` at the RMSNorm node."""
    rms = resolve_rms_norm_weight(node)
    if rms is None:
        return None
    x_node, w_node, eps = rms
    if isinstance(x_node, fx.Node) and isinstance(w_node, fx.Node):
        if is_exact_target(x_node, FUNCTIONAL_ADD_TARGETS) and len(x_node.args) == 2:
            a0, a1 = x_node.args[0], x_node.args[1]
            if isinstance(a0, fx.Node) and isinstance(a1, fx.Node):
                return a0, a1, w_node, eps, x_node
    return None


def match_rope_pattern(node: fx.Node) -> dict[str, Any] | None:
    """Match fused ``mesh::head_norm_rope_kv`` or decomposed ``x * cos + rot(x) * sin``."""
    if is_op(node, "mesh::head_norm_rope_kv"):
        return {"kind": "mesh_head_norm_rope_kv", "node": node, "qkv": node.args[0] if node.args else None}
    if is_exact_target(node, FUNCTIONAL_ADD_TARGETS) and len(node.args) == 2:
        lhs, rhs = node.args[0], node.args[1]
        if (
            isinstance(lhs, fx.Node) and isinstance(rhs, fx.Node)
            and is_exact_target(lhs, FUNCTIONAL_MUL_TARGETS) and is_exact_target(rhs, FUNCTIONAL_MUL_TARGETS)
            and len(lhs.args) == 2 and len(rhs.args) == 2
        ):
            for side_a, side_b in ((lhs, rhs), (rhs, lhs)):
                for arg in side_b.args:
                    if isinstance(arg, fx.Node) and is_op(arg, "aten::cat"):
                        return {"kind": "decomposed_rope", "node": node, "cos_term": side_a, "sin_term": side_b, "rotate_node": arg}
    return None


def match_attention_pattern(node: fx.Node) -> dict[str, Any] | None:
    """Match fused attention ops (SDPA, KV decode, paged mixed, draft GQA, Inkling2)."""
    if is_op(node, "aten::scaled_dot_product_attention"):
        return {
            "kind": "sdpa", "node": node,
            "q": node.args[0] if len(node.args) > 0 else None,
            "k": node.args[1] if len(node.args) > 1 else None,
            "v": node.args[2] if len(node.args) > 2 else None,
            "is_causal": bool(node.args[5] if len(node.args) > 5 else node.kwargs.get("is_causal", False)),
            "scale": node.args[6] if len(node.args) > 6 else node.kwargs.get("scale"),
        }
    for kind, op_s in (
        ("kv_sdpa_decode", "mesh::kv_sdpa_decode"),
        ("paged_mixed_attention", "mesh::paged_mixed_attention"),
        ("inkling2_dense_attn_fwd", "mesh::inkling2_dense_attn_fwd"),
    ):
        if is_op(node, op_s):
            return {"kind": kind, "node": node}
    if is_exact_target(node, DRAFT_GATHER_GQA_FWD_TARGETS):
        return {"kind": "draft_gather_gqa_fwd", "node": node}
    return None


def match_decomposed_softmax(
    node: fx.Node,
) -> tuple[fx.Node, int, fx.Node, tuple[fx.Node, ...]] | None:
    """Match ``m = amax(x, [dim]) -> sub(x, m) -> exp -> div(e, sum(e))`` at ``amax``."""
    if not is_op(node, "aten::amax") or not node.args:
        return None
    x_n = node.args[0]
    if not isinstance(x_n, fx.Node):
        return None
    dims_a = node.args[1] if len(node.args) > 1 else [-1]
    dim_raw = dims_a[0] if isinstance(dims_a, (list, tuple)) and len(dims_a) == 1 else None
    dim_i = int(dim_raw) if isinstance(dim_raw, int) else None
    if dim_i is None:
        return None
    sub_u = single_user_chain(node)
    if not (sub_u is not None and is_op(sub_u, "aten::sub") and len(sub_u.args) >= 2 and sub_u.args[0] is x_n and sub_u.args[1] is node):
        return None
    exp_u = single_user_chain(sub_u)
    if exp_u is None or not is_op(exp_u, "aten::exp"):
        return None
    exp_users = list(exp_u.users)
    sum_u = next((u for u in exp_users if is_op(u, "aten::sum")), None)
    div_u = next((u for u in exp_users if is_op(u, "aten::div")), None)
    if sum_u is not None and div_u is not None and div_u.args[0] is exp_u and div_u.args[1] is sum_u:
        return x_n, dim_i, div_u, (sub_u, exp_u, sum_u, div_u)
    return None


# ---- Shared Architecture & Codec Helpers ----


def resolve_node_arch_safe(node_arch: Any, hardware: str = "m5_ultra") -> NodeArch:
    if isinstance(node_arch, NodeArch):
        return node_arch
    try:
        return get_node_arch(node_arch if node_arch is not None else hardware)
    except KeyError:
        return M5_ULTRA_NODE


def resolve_ir_edge_codec(
    edge_name: str, domain: DataDomain, coded_ir: Any = None, *, target_name: str | None = None,
) -> tuple[StorageCodec, Any]:
    from .codec_algebra import (
        DEFAULT_MINIMAL_ACT_CODEC, DEFAULT_MINIMAL_WEIGHT_CODEC,
        lower_atom_to_storage_codec,
    )

    if coded_ir is not None and isinstance(reps := getattr(coded_ir, "representations", None), dict):
        cand_keys = [edge_name]
        if target_name:
            cand_keys.extend((target_name, f"w_{target_name.replace('.', '_')}"))
            if target_name.endswith(".weight"):
                mod_stem = target_name[:-7].replace(".", "_")
                cand_keys.extend((mod_stem, f"w_{mod_stem}"))
        for k in cand_keys:
            if (rep := reps.get(k)) is not None:
                expr = rep.codec
                sc = lower_atom_to_storage_codec(expr)
                return (sc if sc is not None else StorageCodec.STREAM_LUT_I8), expr
    return StorageCodec.STREAM_LUT_I8, (
        DEFAULT_MINIMAL_WEIGHT_CODEC if domain == DataDomain.WEIGHT else DEFAULT_MINIMAL_ACT_CODEC
    )


def pack_stream_lut_tile_plan_u6(
    u6: int, codec_id: int, node_arch: NodeArch, M: int, N: int, K: int,
    *, depth_idx: int = 0, existing_plan: Any = None,
) -> tuple[int, TilePlan | None]:
    """Pack AOT-solved ``tile_plan.tile_plan_id`` into ``op.u[6]`` bits 16..18."""
    from .codec_algebra import AtomId, CodecDescriptor

    cdesc = CodecDescriptor.from_u32(int(codec_id), depth_idx=depth_idx)
    if cdesc.atom not in (AtomId.STREAM_LUT_I8, AtomId.ZERO):
        return int(u6), None
    b_bits = 0.0 if cdesc.atom == AtomId.ZERO else float(((int(u6) >> 22) & 0x7) or 2)
    tp = existing_plan if isinstance(existing_plan, TilePlan) else solve_tile_plan(node_arch, M, N, K, bpe=b_bits)
    return (int(u6) & ~(0x7 << 16)) | ((int(tp.tile_plan_id) & 0x7) << 16), tp


def decode_codec_descriptor(codec_id: int, depth_idx: int = 0) -> CodecDescriptor:
    from .codec_algebra import CodecDescriptor

    return CodecDescriptor.from_u32(int(codec_id), depth_idx=int(depth_idx) & 63)


# ---- Canonical Direct FX Graph -> MeshIRGraph Lifter ----


def _extract_fx_graph_and_weight_names(graph_or_program: Any) -> tuple[fx.Graph, set[str]]:
    weight_phs: set[str] = set()
    if isinstance(graph_or_program, fx.Graph):
        return graph_or_program, weight_phs
    if isinstance(graph_or_program, fx.GraphModule):
        return graph_or_program.graph, set(dict(graph_or_program.named_parameters()).keys())
    if hasattr(graph_or_program, "graph_module"):
        sig = getattr(graph_or_program, "graph_signature", None)
        if sig is not None and hasattr(sig, "input_specs"):
            for spec in sig.input_specs:
                if spec.kind in (InputKind.PARAMETER, InputKind.CONSTANT_TENSOR):
                    weight_phs.add(spec.arg.name)
        return graph_or_program.graph_module.graph, weight_phs
    raise TypeError(f"Expected fx.Graph, fx.GraphModule, or ExportedProgram; got {type(graph_or_program).__name__}")


def _lift_draft_gqa_node(
    fx_node: fx.Node, kind: int, mg_dt: int, dev: torch.device | None, cur_region: int, cur_branch: int,
) -> IRNode:
    inps: list[str] = []
    collect_fx_node_inputs(fx_node.args, inps)
    collect_fx_node_inputs(fx_node.kwargs, inps)
    if kind == MG_OP_DRAFT_GATHER_GQA_FWD:
        q_i, k_i, ci_i, sc_i, blk_i_arg, mm_i_arg, sb_i_arg = 0, 3, 5, 8, 9, 10, 11
    elif kind == MG_OP_DRAFT_GATHER_GQA_BWD:
        q_i, k_i, ci_i, sc_i, blk_i_arg, mm_i_arg, sb_i_arg = 1, 6, 8, 11, 12, 13, 14
    else:
        q_i, k_i, ci_i, sc_i, blk_i_arg, mm_i_arg, sb_i_arg = 1, 4, 6, 9, 10, 11, 12

    def _arg_node(idx: int) -> fx.Node | None:
        if len(fx_node.args) > idx:
            val = fx_node.args[idx]
            if isinstance(val, fx.Node):
                return val
        return None

    q_nd, k_nd, ci_nd = _arg_node(q_i), _arg_node(k_i), _arg_node(ci_i)
    q_sh, q_dt, q_dev = node_meta_info(q_nd) if q_nd is not None else (None, None, None)
    k_sh, _, _ = node_meta_info(k_nd) if k_nd is not None else (None, None, None)
    ci_sh, _, _ = node_meta_info(ci_nd) if ci_nd is not None else (None, None, None)

    nb_i = int(ci_sh[0]) if ci_sh and len(ci_sh) >= 2 else 1
    k_ctx_i = int(ci_sh[1]) if ci_sh and len(ci_sh) >= 2 else 0
    h_q_i = int(q_sh[1]) if q_sh and len(q_sh) >= 3 else 0
    d_i = int(q_sh[2]) if q_sh and len(q_sh) >= 3 else 0
    h_kv_i = int(k_sh[1]) if k_sh and len(k_sh) >= 3 else h_q_i
    default_scale = (d_i**-0.5) if d_i > 0 else 1.0
    sc_pos = fx_node.args[sc_i] if len(fx_node.args) > sc_i else None
    sc_kw = fx_node.kwargs.get("scale", default_scale)
    scale_f = (
        float(sc_pos)
        if isinstance(sc_pos, (int, float))
        else (float(sc_kw) if isinstance(sc_kw, (int, float)) else default_scale)
    )
    blk_arg = fx_node.args[blk_i_arg] if len(fx_node.args) > blk_i_arg else fx_node.kwargs.get("block_size")
    blk_i = int(blk_arg) if isinstance(blk_arg, int) and blk_arg > 0 else ((int(q_sh[0]) // nb_i) if (q_sh and len(q_sh) >= 3 and nb_i > 0) else 1)
    g_i = (h_q_i // h_kv_i) if (h_q_i > 0 and h_kv_i > 0) else 1
    mm_raw = fx_node.args[mm_i_arg] if len(fx_node.args) > mm_i_arg else fx_node.kwargs.get("mask_mode", 0)
    mm_i = parse_draft_mask_mode(mm_raw if isinstance(mm_raw, (int, str)) or mm_raw is None else str(mm_raw))
    sb_pos = fx_node.args[sb_i_arg] if len(fx_node.args) > sb_i_arg else None
    sb_kw = fx_node.kwargs.get("sub_block_size", 1)
    sb_i = int(sb_pos) if isinstance(sb_pos, int) else (int(sb_kw) if isinstance(sb_kw, int) else 1)
    est_fn = estimate_draft_gqa_fwd_scratch_bytes if kind == MG_OP_DRAFT_GATHER_GQA_FWD else estimate_draft_gqa_bwd_scratch_bytes
    scratch_b = est_fn(nb_i, h_kv_i, g_i, blk_i, k_ctx_i, d_i) if (d_i > 0 and h_kv_i > 0) else 256
    attrs: dict[str, Any] = {
        "fx_node": fx_node.name, "device": q_dev or dev, "scratch_bytes": scratch_b,
        "mask_mode": mm_i, "sub_block_size": sb_i,
    }
    if kind in (MG_OP_DRAFT_GATHER_GQA_BWD, MG_OP_DRAFT_GATHER_GQA_BWD_CTX):
        attrs["need_ctx_grad"] = kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX
    return IRNode(
        kind=kind, mg_dtype=torch_to_mg_dtype(q_dt) if q_dt is not None else mg_dt,
        inputs=list(inps), outputs=[fx_node.name],
        u=[nb_i, blk_i, h_q_i, h_kv_i, d_i, k_ctx_i, mm_i, sb_i],
        f=[scale_f, 0.0, 1.0 if kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX else 0.0, 0.0],
        region_id=cur_region, branch_id=cur_branch, attrs=attrs,
    )


def _extract_einsum_args(fx_node: fx.Node) -> tuple[str, list[fx.Node]] | None:
    if len(fx_node.args) < 2 or not isinstance(fx_node.args[0], str):
        return None
    eq = fx_node.args[0]
    raw_ops = fx_node.args[1]
    if isinstance(raw_ops, (list, tuple)):
        if not raw_ops or not all(isinstance(n, fx.Node) for n in raw_ops):
            return None
        return eq, [n for n in raw_ops if isinstance(n, fx.Node)]
    tail_ops = fx_node.args[1:]
    if not tail_ops or not all(isinstance(n, fx.Node) for n in tail_ops):
        return None
    return eq, [n for n in tail_ops if isinstance(n, fx.Node)]


def _lift_einsum_node(
    fx_node: fx.Node,
    *,
    mg_dt: int,
    dt: torch.dtype | None,
    dev: torch.device | None,
    cur_region: int,
    cur_branch: int,
    strided_views: dict[str, tuple[str, tuple[int, ...], tuple[int, ...] | None]],
    values: dict[str, IRValue],
    nodes: list[IRNode],
) -> bool:
    parsed = _extract_einsum_args(fx_node)
    if parsed is None:
        return False
    eq, op_nodes = parsed

    resolved_ops: list[tuple[str, tuple[int, ...], tuple[int, ...] | None]] = []
    for op_n in op_nodes:
        if op_n.name in strided_views:
            resolved_ops.append(strided_views[op_n.name])
            continue
        sh_n, _, _ = node_meta_info(op_n)
        if sh_n is None:
            return False
        resolved_ops.append((op_n.name, sh_n, None))

    if len(resolved_ops) == 1:
        b0, sh0, st0 = resolved_ops[0]
        try:
            perm = desugar_unary_einsum_permute(eq, sh0)
        except ValueError:
            return False
        if perm is None:
            return False
        base_st = st0 if st0 is not None else row_major_strides(sh0)
        perm_sh = tuple(sh0[p] for p in perm)
        perm_st = tuple(base_st[p] for p in perm)
        strided_views[fx_node.name] = (b0, perm_sh, perm_st)
        if fx_node.users and all(is_einsum_op(u) for u in fx_node.users):
            return True
        nodes.append(IRNode(
            kind=int(getattr(_numerics_ir, "MG_OP_TRANSPOSE", 100)),
            mg_dtype=mg_dt,
            inputs=[b0],
            outputs=[fx_node.name],
            region_id=cur_region,
            branch_id=cur_branch,
            attrs={
                "fx_node": fx_node.name,
                "torch_dtype": dt,
                "device": dev,
                "permute": perm,
                "strided_view_strides": perm_st,
            },
        ))
        return True

    if len(resolved_ops) == 2:
        (b0, sh0, st0), (b1, sh1, st1) = resolved_ops
        try:
            contract = desugar_binary_einsum(eq, sh0, sh1, a_strides=st0, b_strides=st1)
        except ValueError:
            return False
        if contract is None:
            return False
        nodes.append(IRNode(
            kind=MG_OP_AIR_KERNEL,
            mg_dtype=mg_dt,
            inputs=[b0, b1],
            outputs=[fx_node.name],
            u=[contract.M, contract.N, contract.K, 0, 0, 0, 0, 0],
            region_id=cur_region,
            branch_id=cur_branch,
            attrs={
                "fx_node": fx_node.name,
                "torch_dtype": dt,
                "device": dev,
                "contract": contract,
            },
        ))
        return True

    try:
        steps = decompose_multi_einsum(eq, [x[1] for x in resolved_ops])
    except ValueError:
        return False

    pool: list[tuple[str, tuple[int, ...], tuple[int, ...] | None]] = list(resolved_ops)
    eb = dtype_itemsize(mg_dt)
    step_values: dict[str, IRValue] = {}
    step_nodes: list[IRNode] = []
    for si, (bin_eq, ia, ib) in enumerate(steps):
        ba, sha, sta = pool[ia]
        bb, shb, stb = pool[ib]
        try:
            c_step = desugar_binary_einsum(bin_eq, sha, shb, a_strides=sta, b_strides=stb)
        except ValueError:
            return False
        if c_step is None:
            return False
        is_last = si == (len(steps) - 1)
        out_nm = fx_node.name if is_last else f"{fx_node.name}__ein{si}"
        if not is_last:
            step_values[out_nm] = IRValue(
                name=out_nm,
                shape=c_step.out_shape,
                mg_dtype=mg_dt,
                nbytes=math.prod(c_step.out_shape) * eb,
                buf_kind=MG_BUF_TRANSIENT,
                is_persistent=False,
                domain=DataDomain.RESIDUAL_ACT,
                storage_codec=StorageCodec.BF16,
            )
        step_nodes.append(IRNode(
            kind=MG_OP_AIR_KERNEL,
            mg_dtype=mg_dt,
            inputs=[ba, bb],
            outputs=[out_nm],
            u=[c_step.M, c_step.N, c_step.K, 0, 0, 0, 0, 0],
            region_id=cur_region,
            branch_id=cur_branch,
            attrs={
                "fx_node": fx_node.name,
                "torch_dtype": dt,
                "device": dev,
                "contract": c_step,
            },
        ))
        pool.append((out_nm, c_step.out_shape, None))

    values.update(step_values)
    nodes.extend(step_nodes)
    return True


def lift_fx_to_mesh_ir(
    graph: fx.Graph | fx.GraphModule | Any,
    *,
    opaque_op_kind: int = FX_OP_OPAQUE_USE,
    fuse_gated_ffn: bool = False,
    desugar_einsum: bool = True,
) -> tuple[MeshIRGraph, dict[str, fx.Node]]:
    """Lift a PyTorch FX Graph / GraphModule / ExportedProgram directly into ``MeshIRGraph``."""
    fx_graph, sig_weight_phs = _extract_fx_graph_and_weight_names(graph)
    values: dict[str, IRValue] = {}
    nodes: list[IRNode] = []
    fx_map: dict[str, fx.Node] = {}
    strided_views: dict[str, tuple[str, tuple[int, ...], tuple[int, ...] | None]] = {}

    consumed_nodes: set[fx.Node] = set()
    gated_ffn_by_mul: dict[fx.Node, tuple[fx.Node, fx.Node, fx.Node, int]] = {}
    if fuse_gated_ffn:
        for fx_n in fx_graph.nodes:
            if (m_ffn := match_gated_ffn_pattern(fx_n)) is not None:
                gx, gw, uw, act_kind, gate_lin, act_node, up_lin = m_ffn
                if len(gate_lin.users) == 1 and len(act_node.users) == 1 and len(up_lin.users) == 1:
                    gated_ffn_by_mul[fx_n] = (gx, gw, uw, act_kind)
                    consumed_nodes.update((gate_lin, act_node, up_lin))

    for fx_node in fx_graph.nodes:
        fx_map[fx_node.name] = fx_node
        if fx_node in consumed_nodes:
            continue

        shape, dt, dev = node_meta_info(fx_node)
        mg_dt = torch_to_mg_dtype(dt)
        nbytes = shape_nbytes(shape, dt)
        cur_region, cur_branch = 0, int(fx_node.meta.get("branch_id", 0))

        if fx_node.op in ("placeholder", "get_attr"):
            is_weight = fx_node.op == "get_attr" or fx_node.name in sig_weight_phs or "weight" in fx_node.name
            values[fx_node.name] = IRValue(
                name=fx_node.name, shape=shape or (), mg_dtype=mg_dt, nbytes=nbytes,
                buf_kind=MG_BUF_WEIGHT if is_weight else MG_BUF_ARENA, is_persistent=True,
                domain=DataDomain.WEIGHT if is_weight else DataDomain.RESIDUAL_ACT, storage_codec=StorageCodec.BF16,
            )
            continue

        if fx_node.op == "output":
            esc: list[str] = []
            collect_fx_node_inputs(fx_node.args, esc)
            for nm in esc:
                if nm in values:
                    values[nm].is_persistent = True
            nodes.append(IRNode(
                kind=opaque_op_kind, mg_dtype=MG_DTYPE_U32, inputs=list(esc), outputs=[],
                region_id=cur_region, branch_id=cur_branch,
                attrs={"fx_node": fx_node.name, "is_graph_output": True},
            ))
            continue

        values[fx_node.name] = IRValue(
            name=fx_node.name, shape=shape or (), mg_dtype=mg_dt, nbytes=nbytes,
            buf_kind=MG_BUF_TRANSIENT, is_persistent=False,
            domain=DataDomain.RESIDUAL_ACT, storage_codec=StorageCodec.BF16,
        )

        if fx_node.op != "call_function":
            raw_inps: list[str] = []
            collect_fx_node_inputs(fx_node.args, raw_inps)
            collect_fx_node_inputs(fx_node.kwargs, raw_inps)
            nodes.append(IRNode(
                kind=opaque_op_kind, mg_dtype=mg_dt, inputs=list(raw_inps), outputs=[fx_node.name],
                region_id=cur_region, branch_id=cur_branch, attrs={"fx_node": fx_node.name},
            ))
            continue

        if fx_node in gated_ffn_by_mul:
            gx, gw, uw, act_kind = gated_ffn_by_mul[fx_node]
            x_sh, x_dt, x_dev, _ = node_meta_info_sym(gx)
            w_sh, _, _ = node_meta_info(gw)
            m_dim = leading_m_from_dims(x_sh) if x_sh else 1
            n_out = int(w_sh[0]) if (w_sh and len(w_sh) == 2) else (int(shape[-1]) if shape else 0)
            k_in = int(w_sh[1]) if (w_sh and len(w_sh) == 2) else (int(x_sh[-1]) if (x_sh and x_sh[-1] is not None) else 0)
            scr_name = f"{fx_node.name}__up_scr"
            values[scr_name] = IRValue(
                name=scr_name, shape=shape or (), mg_dtype=mg_dt, nbytes=nbytes,
                buf_kind=MG_BUF_TRANSIENT, is_persistent=False,
                domain=DataDomain.RESIDUAL_ACT, storage_codec=StorageCodec.BF16,
            )
            nodes.append(IRNode(
                kind=MG_OP_GATE_UP_ACT, mg_dtype=torch_to_mg_dtype(x_dt) if x_dt is not None else mg_dt,
                inputs=[gx.name, gw.name, uw.name], outputs=[fx_node.name, scr_name],
                u=[m_dim, n_out, k_in, act_kind, 0, 0, 0, 0], region_id=cur_region, branch_id=cur_branch,
                attrs={"fx_node": fx_node.name, "torch_dtype": dt or x_dt, "device": x_dev or dev, "act_kind": "silu" if act_kind == 1 else "gelu"},
            ))
            continue

        matched = False
        tname = target_name(fx_node.target)
        numel = math.prod(shape) if shape else 0

        # 1. Elementwise add
        if is_exact_target(fx_node, FUNCTIONAL_ADD_TARGETS):
            if (
                fx_node.kwargs.get("alpha", 1) == 1 and len(fx_node.args) == 2
                and isinstance(fx_node.args[0], fx.Node) and isinstance(fx_node.args[1], fx.Node)
            ):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                s0, dt0, dev0, r0 = node_meta_info_sym(a0)
                s1, dt1, dev1, r1 = node_meta_info_sym(a1)
                if s0 is not None and shapes_structurally_equal(r0, r1) and dt0 == dt1 and dev0 == dev1:
                    nodes.append(IRNode(
                        kind=MG_OP_ELEMENTWISE, mg_dtype=torch_to_mg_dtype(dt0),
                        inputs=[a0.name, a1.name], outputs=[fx_node.name],
                        u=[numel, MG_EW_ADD, 0, 0, 0, 0, 0, 0], region_id=cur_region, branch_id=cur_branch,
                        attrs={"fx_node": fx_node.name, "torch_dtype": dt0, "device": dev0, "shape": s0},
                    ))
                    matched = True

        # 1b. Elementwise mul / scalar mul
        elif is_exact_target(fx_node, FUNCTIONAL_MUL_TARGETS):
            if len(fx_node.args) == 2 and not fx_node.kwargs:
                raw0, raw1 = fx_node.args[0], fx_node.args[1]
                const0, const1 = extract_const_float(raw0), extract_const_float(raw1)
                if isinstance(raw0, fx.Node) and isinstance(raw1, fx.Node):
                    s0, dt0, dev0, r0 = node_meta_info_sym(raw0)
                    s1, dt1, dev1, r1 = node_meta_info_sym(raw1)
                    if s0 is not None and s1 is not None and dev0 == dev1:
                        same_shape = shapes_structurally_equal(r0, r1) and dt0 == dt1
                        s1_sc = all(d == 1 for d in s1) and dt1 in (torch.bfloat16, torch.float32)
                        s0_sc = all(d == 1 for d in s0) and dt0 in (torch.bfloat16, torch.float32)
                        if same_shape or s1_sc or s0_sc:
                            x_nd, sc_nd = (raw1, raw0) if (s0_sc and not s1_sc) else (raw0, raw1)
                            out_dt = dt or (dt1 if (s0_sc and not s1_sc) else dt0)
                            nodes.append(IRNode(
                                kind=MG_OP_ELEMENTWISE, mg_dtype=torch_to_mg_dtype(out_dt),
                                inputs=[x_nd.name, sc_nd.name], outputs=[fx_node.name],
                                u=[numel, MG_EW_MUL, 0, 0, 0, 0, 0, 0], region_id=cur_region, branch_id=cur_branch,
                                attrs={
                                    "fx_node": fx_node.name, "torch_dtype": out_dt, "device": dev0,
                                    "shape": shape or s0, "is_scalar_broadcast": bool((s1_sc or s0_sc) and not same_shape),
                                },
                            ))
                            matched = True
                elif (isinstance(raw0, fx.Node) and const1 is not None) or (isinstance(raw1, fx.Node) and const0 is not None):
                    t_nd, c_f = (raw0, const1) if isinstance(raw0, fx.Node) else (raw1, const0)
                    s_t, dt_t, dev_t, _ = node_meta_info_sym(t_nd)
                    if s_t is not None and c_f is not None:
                        nodes.append(IRNode(
                            kind=MG_OP_ELEMENTWISE, mg_dtype=torch_to_mg_dtype(dt or dt_t),
                            inputs=[t_nd.name], outputs=[fx_node.name],
                            u=[0, MG_EW_SCALE, 0, 0, 0, 0, 0, 0], f=[c_f, 0.0, 0.0, 0.0],
                            region_id=cur_region, branch_id=cur_branch,
                            attrs={"fx_node": fx_node.name, "torch_dtype": dt or dt_t, "device": dev_t, "shape": s_t},
                        ))
                        matched = True

        # 2. Functional RMSNorm (vllm_ir::rms_norm, mesh::rms_norm, aten::rms_norm)
        elif is_exact_target(fx_node, FUNCTIONAL_RMS_NORM_TARGETS) or is_op(fx_node, "aten::rms_norm"):
            var_sz = fx_node.kwargs.get("variance_size")
            if is_exact_target(fx_node, FUNCTIONAL_RMS_NORM_TARGETS) and len(fx_node.args) >= 4:
                var_sz = fx_node.args[3]
            rms_parts = resolve_rms_norm_weight(fx_node) if var_sz is None else None
            if rms_parts is not None:
                x_arg, w_arg, eps = rms_parts
                if w_arg is not None:
                    x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_arg)
                    w_sh, w_dt, w_dev = node_meta_info(w_arg)
                    if (
                        x_sh is not None and w_sh is not None and len(x_sh) >= 1 and x_sh[-1] is not None
                        and len(w_sh) == 1 and w_sh[0] == x_sh[-1] and x_dt == w_dt and x_dev == w_dev
                    ):
                        nodes.append(IRNode(
                            kind=MG_OP_RMS_NORM, mg_dtype=torch_to_mg_dtype(x_dt),
                            inputs=[x_arg.name, None, w_arg.name], outputs=[fx_node.name],
                            u=[leading_m_from_dims(x_sh), int(x_sh[-1]), 0, 0, 0, 0, 0, 0],
                            f=[eps, 0.0, 0.0, 0.0], region_id=cur_region, branch_id=cur_branch,
                            attrs={"fx_node": fx_node.name, "torch_dtype": x_dt, "device": x_dev, "shape": x_sh},
                        ))
                        matched = True

        # 3. Bias-free functional linear or mm/matmul(x, transpose_2d(w))
        elif is_exact_target(fx_node, FUNCTIONAL_LINEAR_TARGETS | FUNCTIONAL_MM_TARGETS):
            x_raw = fx_node.args[0] if len(fx_node.args) >= 1 else None
            w_raw = fx_node.args[1] if len(fx_node.args) >= 2 else None
            has_bias = (len(fx_node.args) >= 3 and fx_node.args[2] is not None) or (fx_node.kwargs.get("bias") is not None)
            w_arg_lin: fx.Node | None = None
            via_mm_t = False
            if not has_bias and isinstance(x_raw, fx.Node) and isinstance(w_raw, fx.Node):
                if is_exact_target(fx_node, FUNCTIONAL_LINEAR_TARGETS):
                    w_arg_lin = w_raw
                else:
                    w_arg_lin = extract_2d_transpose_source(w_raw)
                    via_mm_t = w_arg_lin is not None
            if w_arg_lin is not None and isinstance(x_raw, fx.Node):
                x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_raw)
                w_sh, w_dt, w_dev = node_meta_info(w_arg_lin)
                if (
                    x_sh is not None and w_sh is not None and len(x_sh) >= 1 and x_sh[-1] is not None
                    and len(w_sh) == 2 and x_sh[-1] == w_sh[1] and x_dt == w_dt and x_dev == w_dev
                ):
                    nodes.append(IRNode(
                        kind=MG_OP_LINEAR, mg_dtype=torch_to_mg_dtype(x_dt),
                        inputs=[x_raw.name, w_arg_lin.name], outputs=[fx_node.name],
                        u=[leading_m_from_dims(x_sh), w_sh[0], w_sh[1], int(StorageCodec.BF16), int(ExecCodomain.AUTO), 0, 0, 0],
                        region_id=cur_region, branch_id=cur_branch,
                        attrs={"fx_node": fx_node.name, "torch_dtype": x_dt, "weight_dtype": w_dt, "device": x_dev, "via_mm_t": via_mm_t},
                    ))
                    matched = True

        # 3b. Einstein summation desugaring -> canonical TensorContract IR
        elif desugar_einsum and is_einsum_op(fx_node):
            matched = _lift_einsum_node(
                fx_node,
                mg_dt=mg_dt,
                dt=dt,
                dev=dev,
                cur_region=cur_region,
                cur_branch=cur_branch,
                strided_views=strided_views,
                values=values,
                nodes=nodes,
            )

        # 4. Unary activations (silu, gelu, relu, tanh)
        elif is_op(fx_node, "aten::silu", "aten::gelu", "aten::relu", "aten::tanh"):
            if fx_node.args and isinstance(fx_node.args[0], fx.Node):
                ew_code = MG_EW_SILU if is_silu_op(fx_node) else (MG_EW_GELU if is_gelu_op(fx_node) else (MG_EW_RELU if is_op(fx_node, "aten::relu") else MG_EW_TANH))
                nodes.append(IRNode(
                    kind=MG_OP_ELEMENTWISE, mg_dtype=mg_dt, inputs=[fx_node.args[0].name, None], outputs=[fx_node.name],
                    u=[numel, ew_code, 0, 0, 0, 0, 0, 0], region_id=cur_region, branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "torch_dtype": dt, "device": dev},
                ))
                matched = True

        # 5. Attention & RoPE canonical ops
        elif is_op(fx_node, "mesh::head_norm_rope_kv", "mesh::kv_sdpa_decode"):
            inps: list[str] = []
            collect_fx_node_inputs(fx_node.args, inps)
            op_k = MG_OP_HEAD_NORM_ROPE if is_op(fx_node, "mesh::head_norm_rope_kv") else MG_OP_KV_SDPA_DECODE
            nodes.append(IRNode(
                kind=op_k, mg_dtype=mg_dt, inputs=list(inps), outputs=[fx_node.name],
                region_id=cur_region, branch_id=cur_branch, attrs={"fx_node": fx_node.name, "device": dev},
            ))
            matched = True

        elif is_op(fx_node, "aten::scaled_dot_product_attention"):
            attn_m = match_attention_pattern(fx_node)
            if attn_m is not None and isinstance(attn_m["q"], fx.Node) and isinstance(attn_m["k"], fx.Node) and isinstance(attn_m["v"], fx.Node):
                q_sh, q_dt, q_dev, _ = node_meta_info_sym(attn_m["q"])
                k_sh, _, _, _ = node_meta_info_sym(attn_m["k"])
                h_q = int(q_sh[-3]) if (q_sh and len(q_sh) >= 3 and q_sh[-3] is not None) else 1
                h_kv = int(k_sh[-3]) if (k_sh and len(k_sh) >= 3 and k_sh[-3] is not None) else h_q
                sq = int(q_sh[-2]) if (q_sh and len(q_sh) >= 2 and q_sh[-2] is not None) else 0
                sk = int(k_sh[-2]) if (k_sh and len(k_sh) >= 2 and k_sh[-2] is not None) else 0
                dh = int(q_sh[-1]) if (q_sh and len(q_sh) >= 1 and q_sh[-1] is not None) else 0
                sc_val = extract_const_float(attn_m["scale"])
                sc_f = sc_val if sc_val is not None else ((dh**-0.5) if dh > 0 else 1.0)
                nodes.append(IRNode(
                    kind=MG_OP_AIR_KERNEL, mg_dtype=torch_to_mg_dtype(q_dt) if q_dt is not None else mg_dt,
                    inputs=[attn_m["q"].name, attn_m["k"].name, attn_m["v"].name], outputs=[fx_node.name],
                    u=[h_q, h_kv, sq, sk, dh, 1 if attn_m["is_causal"] else 0, 0, 0], f=[sc_f, 0.0, 0.0, 0.0],
                    region_id=cur_region, branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "device": q_dev or dev, "attention_kind": "sdpa", "is_causal": bool(attn_m["is_causal"]), "scale": sc_f},
                ))
                matched = True

        # 6. Decay-aware ΣΔ recurrent carry step
        elif tname in ("mesh::recurrent_carry_step.default", "mesh::recurrent_carry_step"):
            hb_arg, u_arg = fx_node.args[0], fx_node.args[3]
            hcq_arg = fx_node.args[1] if len(fx_node.args) > 1 else None
            hcs_arg = fx_node.args[2] if len(fx_node.args) > 2 else None
            dec_arg = fx_node.args[4] if len(fx_node.args) > 4 else fx_node.kwargs.get("decay")
            omd = bool(fx_node.args[5]) if len(fx_node.args) > 5 else bool(fx_node.kwargs.get("one_minus_decay", False))
            if isinstance(hb_arg, fx.Node) and isinstance(u_arg, fx.Node):
                hb_sh, _, hb_dev, _ = node_meta_info_sym(hb_arg)
                nodes.append(IRNode(
                    kind=MG_OP_RECURRENT_CARRY_STEP, mg_dtype=MG_DTYPE_BF16,
                    inputs=[
                        hb_arg.name, hcq_arg.name if isinstance(hcq_arg, fx.Node) else None,
                        hcs_arg.name if isinstance(hcs_arg, fx.Node) else None, u_arg.name,
                        dec_arg.name if isinstance(dec_arg, fx.Node) else None,
                    ],
                    outputs=[fx_node.name],
                    u=[leading_m_from_dims(hb_sh) if hb_sh else 1, int(hb_sh[-1]) if (hb_sh and hb_sh[-1] is not None) else 0, 4 if omd else 0, 0, 0, 0, 0, 0],
                    region_id=cur_region, branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "device": hb_dev, "one_minus_decay": omd},
                ))
                matched = True

        # 7. ResidualCode(Base ⊕ LowRank(r)) linear & generic mesh::wcodec_linear
        elif tname in ("mesh::residual_codec_linear.default", "mesh::residual_codec_linear"):
            x_arg, wp_arg, ws_arg, wm_arg, ur_arg, vr_arg = fx_node.args[:6]
            codec_id, n_out, k_in = int(fx_node.args[6]), int(fx_node.args[7]), int(fx_node.args[8])
            softcap = float(fx_node.args[9]) if len(fx_node.args) > 9 else 0.0
            depth_idx = int(fx_node.args[10]) if len(fx_node.args) > 10 else int(fx_node.kwargs.get("depth_idx", 0))
            if isinstance(x_arg, fx.Node) and isinstance(wp_arg, fx.Node) and isinstance(vr_arg, fx.Node):
                from .codec_algebra import ATOM_INT8, CodecExpr, ResidualCode

                x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_arg)
                vr_sh, _, _ = node_meta_info(vr_arg)
                cdesc = decode_codec_descriptor(codec_id, depth_idx)
                res_rank = int(vr_sh[0]) if (vr_sh and len(vr_sh) >= 1) else 0
                base_expr = cdesc.to_codec_expr()
                cexpr: CodecExpr = (
                    ResidualCode(
                        base=base_expr,
                        residual=ATOM_INT8,
                        rank_r=res_rank,
                        n_total=n_out,
                        k_total=k_in,
                        mmse_gauge=True,
                    )
                    if res_rank > 0
                    else base_expr
                )
                nodes.append(IRNode(
                    kind=MG_OP_WCODEC_LINEAR, mg_dtype=torch_to_mg_dtype(x_dt),
                    inputs=[
                        x_arg.name, wp_arg.name, ws_arg.name if isinstance(ws_arg, fx.Node) else None,
                        wm_arg.name if isinstance(wm_arg, fx.Node) else None, None, None,
                        ur_arg.name if isinstance(ur_arg, fx.Node) else None, vr_arg.name,
                    ],
                    outputs=[fx_node.name],
                    u=[leading_m_from_dims(x_sh) if x_sh else 1, n_out, k_in, cdesc.pack_u32(), int(ExecCodomain.AUTO), 0, 0, 0],
                    f=[softcap, 0.0, 0.0, 0.0], region_id=cur_region, branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name, "codec_desc": cdesc, "codec_descriptor": cdesc,
                        "codec_expr": cexpr, "codec": cdesc.label(),
                        "residual_rank": res_rank,
                        "antithetic_depth_idx": depth_idx & 63, "device": x_dev,
                    },
                ))
                matched = True

        elif tname in ("mesh::wcodec_linear.default", "mesh::wcodec_linear"):
            x_arg, wp_arg, ws_arg, wm_arg = fx_node.args[:4]
            codec_id, exec_cd, n_out, k_in = int(fx_node.args[4]), int(fx_node.args[5]), int(fx_node.args[6]), int(fx_node.args[7])
            acc_arg = fx_node.args[8] if len(fx_node.args) > 8 else None
            softcap = float(fx_node.args[9]) if len(fx_node.args) > 9 else 0.0
            depth_idx = int(fx_node.args[10]) if len(fx_node.args) > 10 else int(fx_node.kwargs.get("depth_idx", 0))
            if isinstance(x_arg, fx.Node) and isinstance(wp_arg, fx.Node):
                x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_arg)
                cdesc = decode_codec_descriptor(codec_id, depth_idx)
                nodes.append(IRNode(
                    kind=MG_OP_WCODEC_LINEAR, mg_dtype=torch_to_mg_dtype(x_dt),
                    inputs=[
                        x_arg.name, wp_arg.name, ws_arg.name if isinstance(ws_arg, fx.Node) else None,
                        wm_arg.name if isinstance(wm_arg, fx.Node) else None,
                        acc_arg.name if isinstance(acc_arg, fx.Node) else None,
                    ],
                    outputs=[fx_node.name],
                    u=[leading_m_from_dims(x_sh) if x_sh else 1, n_out, k_in, cdesc.pack_u32(), exec_cd, 1 if isinstance(acc_arg, fx.Node) else 0, 0, 0],
                    f=[softcap, 0.0, 0.0, 0.0], region_id=cur_region, branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name, "codec_desc": cdesc, "codec_descriptor": cdesc,
                        "codec_expr": cdesc.to_codec_expr(), "codec": cdesc.label(),
                        "antithetic_depth_idx": depth_idx & 63, "device": x_dev,
                    },
                ))
                matched = True

        # 8. Elementwise sigmoid / sub / rsub
        elif tname in ("aten::sigmoid.default", "aten::sigmoid", "aten::sub.Tensor", "aten::sub.Scalar", "aten::rsub.Scalar"):
            a_arg = fx_node.args[0]
            if tname.startswith("aten::sigmoid") and isinstance(a_arg, fx.Node):
                nodes.append(IRNode(
                    kind=MG_OP_ELEMENTWISE, mg_dtype=mg_dt, inputs=[a_arg.name, None], outputs=[fx_node.name],
                    u=[numel, MG_EW_SIGMOID, 0, 0, 0, 0, 0, 0], region_id=cur_region, branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name},
                ))
                matched = True
            elif len(fx_node.args) >= 2 and isinstance(a_arg, fx.Node):
                b_arg, is_rsub = fx_node.args[1], tname.startswith("aten::rsub")
                if isinstance(b_arg, fx.Node):
                    nodes.append(IRNode(
                        kind=MG_OP_ELEMENTWISE, mg_dtype=mg_dt,
                        inputs=[b_arg.name if is_rsub else a_arg.name, a_arg.name if is_rsub else b_arg.name],
                        outputs=[fx_node.name], u=[numel, MG_EW_SUB, 0, 0, 0, 0, 0, 0],
                        region_id=cur_region, branch_id=cur_branch, attrs={"fx_node": fx_node.name},
                    ))
                    matched = True
                elif isinstance(b_arg, (int, float)):
                    nodes.append(IRNode(
                        kind=MG_OP_ELEMENTWISE, mg_dtype=mg_dt, inputs=[a_arg.name, None], outputs=[fx_node.name],
                        u=[numel, MG_EW_RSUB_CONST if is_rsub else MG_EW_ADD_CONST, 0, 0, 0, 0, 0, 0],
                        f=[float(b_arg) if is_rsub else -float(b_arg), 0.0, 0.0, 0.0],
                        region_id=cur_region, branch_id=cur_branch, attrs={"fx_node": fx_node.name},
                    ))
                    matched = True

        # 9. Factorized draft & optimizer ops
        elif is_exact_target(fx_node, DRAFT_GATHER_GQA_FWD_TARGETS):
            nodes.append(_lift_draft_gqa_node(fx_node, MG_OP_DRAFT_GATHER_GQA_FWD, mg_dt, dev, cur_region, cur_branch))
            matched = True
        elif is_exact_target(fx_node, DRAFT_GATHER_GQA_BWD_TARGETS):
            nodes.append(_lift_draft_gqa_node(fx_node, MG_OP_DRAFT_GATHER_GQA_BWD, mg_dt, dev, cur_region, cur_branch))
            matched = True
        elif is_exact_target(fx_node, DRAFT_GATHER_GQA_BWD_CTX_TARGETS):
            nodes.append(_lift_draft_gqa_node(fx_node, MG_OP_DRAFT_GATHER_GQA_BWD_CTX, mg_dt, dev, cur_region, cur_branch))
            matched = True
        elif is_exact_target(fx_node, LM_HEAD_TOPK_CE_BWD_TARGETS):
            inps = []
            collect_fx_node_inputs(fx_node.args, inps)
            collect_fx_node_inputs(fx_node.kwargs, inps)
            h_nd = fx_node.args[0] if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node) else None
            w_nd = fx_node.args[1] if len(fx_node.args) > 1 and isinstance(fx_node.args[1], fx.Node) else None
            t_nd = fx_node.args[2] if len(fx_node.args) > 2 and isinstance(fx_node.args[2], fx.Node) else None
            h_sh, h_dt, h_dev = node_meta_info(h_nd) if h_nd is not None else (None, None, None)
            w_sh, _, _ = node_meta_info(w_nd) if w_nd is not None else (None, None, None)
            t_sh, _, _ = node_meta_info(t_nd) if t_nd is not None else (None, None, None)
            d_i = int(h_sh[-1]) if h_sh and len(h_sh) >= 1 else 0
            n_i = (math.prod(h_sh[:-1]) if len(h_sh) > 1 else 1) if h_sh else 0
            v_i = int(w_sh[0]) if w_sh and len(w_sh) >= 2 else 0
            k_i = int(t_sh[-1]) if t_sh and len(t_sh) >= 1 else 0
            sc_f = float(fx_node.args[5]) if len(fx_node.args) > 5 and isinstance(fx_node.args[5], (int, float)) else float(fx_node.kwargs.get("softcap", 30.0))
            scratch_b = estimate_lm_head_topk_ce_scratch_bytes(n_i, d_i, v_i) if (n_i > 0 and d_i > 0 and v_i > 0) else 256
            nodes.append(IRNode(
                kind=MG_OP_LM_HEAD_TOPK_CE_BWD, mg_dtype=torch_to_mg_dtype(h_dt) if h_dt is not None else mg_dt,
                inputs=list(inps), outputs=[fx_node.name], u=[n_i, d_i, v_i, k_i, 0, 0, 0, 0], f=[sc_f, 0.0, 0.0, 0.0],
                region_id=cur_region, branch_id=cur_branch,
                attrs={"fx_node": fx_node.name, "device": h_dev or dev, "scratch_bytes": scratch_b, "softcap": sc_f},
            ))
            matched = True
        elif is_exact_target(fx_node, OPT_ADAMW_TARGETS):
            inps = []
            collect_fx_node_inputs(fx_node.args, inps)
            collect_fx_node_inputs(fx_node.kwargs, inps)
            p_nd = fx_node.args[0] if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node) else None
            p_sh, p_dt, p_dev = node_meta_info(p_nd) if p_nd is not None else (None, None, None)
            lr_f = float(fx_node.args[6]) if len(fx_node.args) > 6 and isinstance(fx_node.args[6], (int, float)) else float(fx_node.kwargs.get("lr", 1e-4))
            nodes.append(IRNode(
                kind=MG_OP_OPT_ADAMW, mg_dtype=torch_to_mg_dtype(p_dt) if p_dt is not None else mg_dt,
                inputs=list(inps), outputs=[fx_node.name], u=[int(math.prod(p_sh)) if p_sh else 0, 0, 0, 0, 0, 0, 0, 0],
                f=[lr_f, 0.0, 0.0, 0.0], region_id=cur_region, branch_id=cur_branch,
                attrs={"fx_node": fx_node.name, "device": p_dev or dev, "scratch_bytes": 0, "lr": lr_f},
            ))
            matched = True
        elif is_exact_target(fx_node, OPT_MUON_NS_TARGETS):
            inps = []
            collect_fx_node_inputs(fx_node.args, inps)
            collect_fx_node_inputs(fx_node.kwargs, inps)
            p_nd = fx_node.args[0] if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node) else None
            p_sh, p_dt, p_dev = node_meta_info(p_nd) if p_nd is not None else (None, None, None)
            rows_i = int(p_sh[0]) if (p_sh and len(p_sh) >= 2) else 0
            cols_i = int(p_sh[1]) if (p_sh and len(p_sh) >= 2) else 0
            sb_est = estimate_muon_ns_scratch_bytes(rows_i, cols_i) if (rows_i > 0 and cols_i > 0) else 0
            lr_f = float(fx_node.args[4]) if len(fx_node.args) > 4 and isinstance(fx_node.args[4], (int, float)) else float(fx_node.kwargs.get("lr", 0.02))
            steps_i = int(fx_node.args[7]) if len(fx_node.args) > 7 and isinstance(fx_node.args[7], int) else int(fx_node.kwargs.get("steps", 3))
            nodes.append(IRNode(
                kind=MG_OP_OPT_MUON_NS, mg_dtype=torch_to_mg_dtype(p_dt) if p_dt is not None else mg_dt,
                inputs=list(inps), outputs=[fx_node.name], u=[rows_i, cols_i, steps_i, 0, 0, 0, 0, 0],
                f=[lr_f, 0.0, 0.0, 0.0], region_id=cur_region, branch_id=cur_branch,
                attrs={"fx_node": fx_node.name, "device": p_dev or dev, "scratch_bytes": sb_est, "lr": lr_f, "steps": steps_i},
            ))
            matched = True

        if not matched:
            opaque_inps: list[str] = []
            collect_fx_node_inputs(fx_node.args, opaque_inps)
            collect_fx_node_inputs(fx_node.kwargs, opaque_inps)
            nodes.append(IRNode(
                kind=opaque_op_kind, mg_dtype=mg_dt, inputs=list(opaque_inps), outputs=[fx_node.name],
                region_id=cur_region, branch_id=cur_branch, attrs={"fx_node": fx_node.name, "op_name": tname},
            ))

    return MeshIRGraph(nodes=nodes, values=values), fx_map


def lower_fx_to_mesh_ir(
    program_or_graph: fx.Graph | fx.GraphModule | Any,
    *,
    world_size: int = 1,
    rank: int = 0,
    hardware: str = "m5_ultra",
    node_arch: Any = None,
    enable_ir_passes: bool = True,
    enable_auto_residual_carry: bool = False,
    min_snr_db: float = 28.0,
    fuse_gated_ffn: bool = True,
    desugar_einsum: bool = True,
    opaque_op_kind: int = FX_OP_OPAQUE_USE,
) -> MeshIRGraph:
    """Backend-agnostic FX -> optimized ``MeshIRGraph`` bridge (zero Metal/SM120 runtime deps)."""
    ir_graph, _ = lift_fx_to_mesh_ir(
        program_or_graph,
        opaque_op_kind=opaque_op_kind,
        fuse_gated_ffn=fuse_gated_ffn,
        desugar_einsum=desugar_einsum,
    )
    resolved_arch = resolve_node_arch_safe(node_arch, hardware)
    ir_graph.metadata["node_arch"] = resolved_arch
    if enable_ir_passes:
        run_numerics_ir_pipeline(
            ir_graph, min_snr_db=min_snr_db, tp_size=max(1, int(world_size)), tp_rank=int(rank),
            registry=build_node_kernel_specs(resolved_arch), node_arch=resolved_arch,
            enable_auto_residual_carry=enable_auto_residual_carry,
        )
    return ir_graph


# ---- Hardware-Free TileGraph / TileGraphNode & MeshIRGraph -> TileGraph Lifter ----


@dataclass(frozen=True)
class TileGraphNode:
    """One tile-in/tile-out node inside a hardware-free ``TileGraph``."""

    node_id: str
    op_family: str
    tile_program: TileMonoidProgram | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    orig_ir_node: Any = None
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TileGraph:
    """Hardware-free typed tile-program graph lifted from a ``MeshIRGraph``."""

    nodes: tuple[TileGraphNode, ...]
    value_shapes: dict[str, tuple[int, ...]]
    value_dtypes: dict[str, int]
    weights: frozenset[str]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    lifted_count: int
    fallback_count: int


_EW_SUB_TO_OP: dict[int, str] = {
    MG_EW_ADD: "add",
    MG_EW_MUL: "mul",
    MG_EW_SCALE: "scale",
    MG_EW_ADD_SCALE: "add_scale",
    MG_EW_GELU: "gelu",
    MG_EW_SILU: "silu",
    MG_EW_RELU: "relu",
    MG_EW_COPY: "cast",
    MG_EW_MUL_SLICE: "mul",
    MG_EW_RES_SCALE: "scale",
    MG_EW_TANH: "tanh",
    MG_EW_SOFTCAP: "softcap",
    MG_EW_SIGMOID: "sigmoid",
    MG_EW_SUB: "sub",
    MG_EW_ADD_CONST: "add",
    MG_EW_RSUB_CONST: "sub",
    16: "cast",
    17: "cast",
}

_POINTWISE_ATTR_OPS: frozenset[str] = frozenset(
    {
        "add", "sub", "mul", "silu", "gelu", "swiglu", "geglu", "relu",
        "scale", "cast", "sigmoid", "tanh", "softcap", "add_scale", "res_scale",
    }
)


def _node_u(node: Any, idx: int, default: int = 0) -> int:
    u = getattr(node, "u", ())
    return int(u[idx]) if idx < len(u) else default


def _node_f(node: Any, idx: int, default: float = 0.0) -> float:
    f = getattr(node, "f", ())
    return float(f[idx]) if idx < len(f) else default


def _mg_dtype_to_atom(mg_dt: int) -> TensorAtom:
    return TensorAtom.FP32 if int(mg_dt) == MG_DTYPE_F32 else TensorAtom.BF16


def _val_shape(name: str | None, values: Mapping[str, Any]) -> tuple[int, ...]:
    if not name or name not in values:
        return ()
    sh = getattr(values[name], "shape", ())
    return tuple(int(d) for d in sh) if sh else ()


def _val_atom(name: str | None, values: Mapping[str, Any], default_dt: int) -> TensorAtom:
    if name and name in values:
        v = values[name]
        md = getattr(v, "mixed_domain", None)
        if md is not None and getattr(md, "primary_atom", None) is not None:
            pa = md.primary_atom
            if isinstance(pa, TensorAtom):
                return pa
        return _mg_dtype_to_atom(int(getattr(v, "mg_dtype", default_dt)))
    return _mg_dtype_to_atom(default_dt)


def _make_tensor_contract(
    m: int,
    n: int,
    k: int,
    *,
    batch: int = 1,
    in_atom: TensorAtom = TensorAtom.BF16,
    w_atom: TensorAtom = TensorAtom.BF16,
    act: str = "",
    softcap: float = 0.0,
) -> TensorContract:
    B, M, N, K = max(1, int(batch)), max(1, int(m)), max(1, int(n)), max(1, int(k))
    b_dims = (B,) if B > 1 else ()
    return TensorContract(
        a_shape=(B, M, K) if B > 1 else (M, K),
        b_shape=(B, N, K) if B > 1 else (N, K),
        out_shape=(B, M, N) if B > 1 else (M, N),
        batch_dims=b_dims,
        batch_strides_a=(M * K,) if B > 1 else (),
        batch_strides_b=(N * K,) if B > 1 else (),
        batch_strides_o=(M * N,) if B > 1 else (),
        M=M,
        N=N,
        K=K,
        stride_a_m=K,
        stride_a_k=1,
        stride_b_k=1,
        stride_b_n=K,
        stride_o_m=N,
        stride_o_n=1,
        trans_a=False,
        trans_b=True,
        epilogue=EpilogueSpec(act=act, softcap=float(softcap)),
        a_domain=MixedTensorDomain.uniform(K, in_atom),
        b_domain=MixedTensorDomain.uniform(K, w_atom),
        compute_atom=TensorAtom.BF16 if in_atom == TensorAtom.FP32 else in_atom,
    )


def _make_streaming_softmax_contract(
    total_batch: int,
    q_len: int,
    kv_len: int,
    d_k: int,
    d_v: int,
    *,
    scale: float = 0.0,
    causal: bool = True,
    softcap: float = 0.0,
    window_size: int = 0,
    save_lse: bool = False,
) -> StreamingSoftmaxContract:
    B = max(1, int(total_batch))
    Q, KV = max(1, int(q_len)), max(1, int(kv_len))
    Dk, Dv = max(1, int(d_k)), max(1, int(d_v))
    eff_scale = float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(float(Dk)))
    return StreamingSoftmaxContract(
        batch_dims=(B,),
        batch_strides_q=(Q * Dk,),
        batch_strides_k=(KV * Dk,),
        batch_strides_v=(KV * Dv,),
        batch_strides_o=(Q * Dv,),
        Q_len=Q,
        KV_len=KV,
        D_k=Dk,
        D_v=Dv,
        stride_q_m=Dk,
        stride_q_d=1,
        stride_k_l=Dk,
        stride_k_d=1,
        stride_v_l=Dv,
        stride_v_d=1,
        stride_o_m=Dv,
        stride_o_d=1,
        scale=eff_scale,
        softcap=float(softcap),
        causal=bool(causal),
        window_size=max(0, int(window_size)),
        save_lse=bool(save_lse),
    )


_TRANSFER_KIND_ALIASES: dict[str, str] = {
    "all_reduce": "all_reduce", "allreduce": "all_reduce", "allreduce_sum": "all_reduce",
    "reduce_scatter": "reduce_scatter", "reducescatter": "reduce_scatter", "reducescatter_sum": "reduce_scatter",
    "all_gather": "all_gather", "allgather": "all_gather",
    "all_to_all": "all_to_all", "alltoall": "all_to_all", "all2all": "all_to_all", "ep_dispatch": "all_to_all",
    "ep_combine": "reduce_scatter", "p2p": "p2p", "send": "p2p", "recv": "p2p",
}
_MG_WIRE_CODEC_NAMES: dict[int, str] = {
    MG_WIRE_BF16: "bf16", MG_WIRE_F32: "bf16", MG_WIRE_GATHER: "bf16",
    MG_WIRE_HAD8: "had6_pk", MG_WIRE_HAD8_GATHER: "had6_pk", MG_WIRE_AUTO: "had6_pk", MG_WIRE_HAD6_PK: "had6_pk",
}
_WIRE_CODEC_ALIASES: dict[str, str] = {
    "had6_pk": "had6_pk", "had_int6_pk": "had6_pk", "had6": "had6_pk", "had_int8": "had6_pk", "had8": "had6_pk",
    "nvfp4_pk": "nvfp4_pk", "nvfp4": "nvfp4_pk", "fp4": "nvfp4_pk", "bf16": "bf16", "fp16": "bf16", "f16": "bf16",
}


def _lift_transfer_node_to_tile_ir(
    node: Any, attrs: Mapping[str, Any], values: Mapping[str, Any],
    kind: int, mg_dt: int, in0: str | None, out0: str | None, op_kind_attr: str,
) -> TileMonoidProgram:
    raw_ck = (
        attrs.get("collective_kind")
        or (attrs.get("collective") if isinstance(attrs.get("collective"), str) else None)
        or (attrs.get("transfer_edge") if isinstance(attrs.get("transfer_edge"), str) else None)
        or op_kind_attr
    )
    collective_kind = _TRANSFER_KIND_ALIASES.get(str(raw_ck or "").strip().lower(), "")
    if not collective_kind:
        if kind in (MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_ROUTER_SUBSPACE_ALLREDUCE):
            collective_kind = "all_reduce"
        elif kind == MG_OP_EP_RDMA_DISPATCH:
            collective_kind = "all_to_all"
        elif kind == MG_OP_EP_RDMA_COMBINE:
            collective_kind = "reduce_scatter"
        else:
            collective_kind = "p2p"

    raw_wc = attrs.get("wire_codec", attrs.get("wire_mode"))
    if isinstance(raw_wc, int) and not isinstance(raw_wc, bool):
        wire_codec = _MG_WIRE_CODEC_NAMES.get(raw_wc, "bf16")
    elif isinstance(raw_wc, str) and raw_wc.strip():
        wire_codec = _WIRE_CODEC_ALIASES.get(raw_wc.strip().lower(), raw_wc.strip().lower())
    else:
        wire_codec = "had6_pk" if attrs.get("egraph_wire_hadamard_legal") is True else "bf16"

    default_ws = 2 if kind in (MG_OP_ALLREDUCE, MG_OP_ROUTER_SUBSPACE_ALLREDUCE, MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE) else 1
    world_size = max(1, int(attrs.get("world_size", attrs.get("tp_size", default_ws)) or default_ws))
    monoid_kind = str(attrs.get("monoid_kind", attrs.get("monoid", "c0_add"))).strip().lower()
    is_reduce = collective_kind in ("all_reduce", "reduce_scatter")
    is_linear_homomorphic = (monoid_kind in ("c0_add", "sum", "add", "c0_sum")) if is_reduce else True

    sh = _val_shape(in0, values) or _val_shape(out0, values)
    R = max(1, (math.prod(sh[:-1]) if len(sh) >= 2 else (_node_u(node, 1) or _node_u(node, 0) or 1)))
    C = max(1, (sh[-1] if sh else (_node_u(node, 2) or _node_u(node, 1) or 1)))
    in_a, out_a = _val_atom(in0, values, mg_dt), _mg_dtype_to_atom(mg_dt)
    basis_tag = "fwht64" if "had" in wire_codec else "id"
    tX = TensorType("X", (1, R, C), MixedTensorDomain.uniform(C, in_a, basis=basis_tag), LayoutMorphism((1, R, C), (R * C, C, 1), 4 if in_a == TensorAtom.FP32 else 2))
    tOut = TensorType("Y", (1, R, C), MixedTensorDomain.uniform(C, out_a, basis=basis_tag), LayoutMorphism((1, R, C), (R * C, C, 1), 4 if out_a == TensorAtom.FP32 else 2))
    meta = (("op_family", "transfer"), ("collective_kind", collective_kind), ("wire_codec", wire_codec), ("world_size", world_size), ("is_linear_homomorphic", is_linear_homomorphic))
    monoid = sum_monoid(R, C) if is_reduce else MonoidSpec(ALGEBRA_REGISTRY[RED_SUM_F32], "overwrite", ("out",), ((R, C),), 0, True, False)
    xfer_map = MapCoordNode(f"transfer_{collective_kind}", "X", ("row_idx", "col_idx"), "transfer", meta, AffineGuard.bounds(C))
    fold = MonoidFoldNode(f"transfer_{collective_kind}_fold", "rank_blk", world_size if is_reduce else 1, 1, monoid, (xfer_map,))
    ep = EpilogueNode(f"transfer_{collective_kind}_ep", ("acc",) if is_reduce else ("out",), "transfer_epilogue", meta, tOut)
    return TileMonoidProgram(
        name=f"transfer_{collective_kind}_w{world_size}_r{R}_c{C}", kind="transfer", batch=1,
        m=R, n=C, k=world_size if is_reduce else 1, inputs=(tX,), fold=fold, epilogue=ep, metadata=meta,
    )


def lift_ir_node_to_tile_program(
    node: Any,
    values: Mapping[str, Any],
) -> tuple[str, TileMonoidProgram | None]:
    """Deterministically lift one ``MeshIRGraph`` ``IRNode`` into a typed ``TileMonoidProgram``."""
    raw_attrs = getattr(node, "attrs", None)
    attrs: dict[str, Any] = raw_attrs if isinstance(raw_attrs, dict) else {}
    existing = attrs.get("tile_program")
    if isinstance(existing, TileMonoidProgram):
        fam = attrs.get("tile_op_family") or dict(existing.metadata).get("op_family") or existing.kind or "tile_program"
        return (str(fam), existing)

    kind = int(getattr(node, "kind", -1))
    mg_dt = int(getattr(node, "mg_dtype", MG_DTYPE_BF16))
    inps: tuple[Any, ...] = tuple(getattr(node, "inputs", None) or ())
    outs: tuple[Any, ...] = tuple(getattr(node, "outputs", None) or ())
    in0 = inps[0] if len(inps) > 0 else None
    in1 = inps[1] if len(inps) > 1 else None
    in2 = inps[2] if len(inps) > 2 else None
    out0 = outs[0] if len(outs) > 0 else None
    op_kind_attr = str(attrs.get("op_kind", "")).strip().lower()
    contract_op_id = int(getattr(_numerics_ir, "MG_OP_CONTRACT", -1))

    # 1. Explicit TensorContract or MG_OP_CONTRACT / LINEAR / WCODEC_LINEAR
    if isinstance(attrs.get("contract"), TensorContract):
        ec = attrs["contract"]
        prog = lift_contract_to_tile_ir(ec)
        wc = attrs.get("weight_codec", attrs.get("codec_expr"))
        if wc is not None and prog.weight_codec is None:
            prog = replace(prog, weight_codec=wc)
        return ("gemm", prog)

    if kind in (
        MG_OP_LINEAR,
        MG_OP_LINEAR_PUBLISH,
        MG_OP_WCODEC_LINEAR,
        MG_OP_WCODEC_LINEAR_PUBLISH,
    ) or (contract_op_id >= 0 and kind == contract_op_id):
        x_sh, w_sh, o_sh = _val_shape(in0, values), _val_shape(in1, values), _val_shape(out0, values)
        M = _node_u(node, 0) or (math.prod(x_sh[:-1]) if len(x_sh) >= 2 else 1)
        K = _node_u(node, 2) or (x_sh[-1] if x_sh else (w_sh[1] if len(w_sh) >= 2 else 1))
        N = _node_u(node, 1) or (w_sh[0] if len(w_sh) >= 2 else (o_sh[-1] if o_sh else 1))
        B = max(1, int(attrs.get("batch", attrs.get("B", 1))))
        act_raw = attrs.get("act_kind", "")
        act_str = act_raw.strip().lower() if isinstance(act_raw, str) else ""
        softcap = float(attrs.get("softcap", _node_f(node, 0, 0.0)))
        in_a = _val_atom(in0, values, mg_dt)
        out_a = _mg_dtype_to_atom(mg_dt)
        ec = _make_tensor_contract(M, N, K, batch=B, in_atom=in_a, act=act_str, softcap=softcap)
        prog = lift_contract_to_tile_ir(ec, out_domain=MixedTensorDomain.uniform(max(1, N), out_a))
        wc = attrs.get("weight_codec", attrs.get("codec_expr"))
        if wc is not None:
            prog = replace(prog, weight_codec=wc)
        if kind in (MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR_PUBLISH):
            prog = replace(prog, metadata=prog.metadata + (("publish", True),))
        return ("gemm", prog)

    # 2. Dual contraction + gated activation (MG_OP_GATE_UP_ACT)
    if "dual_contract_act" in attrs or kind == MG_OP_GATE_UP_ACT:
        du = attrs.get("dual_contract_act")
        x_sh, w_sh = _val_shape(in0, values), _val_shape(in1, values)
        if du is not None:
            M, N, K = int(du.M), int(du.N), int(du.K)
            act_code = int(du.act_kind)
        else:
            M = _node_u(node, 0) or (math.prod(x_sh[:-1]) if len(x_sh) >= 2 else 1)
            N = _node_u(node, 1) or (w_sh[0] if len(w_sh) >= 2 else 1)
            K = _node_u(node, 2) or (x_sh[-1] if x_sh else (w_sh[1] if len(w_sh) >= 2 else 1))
            act_code = _node_u(node, 3, 1)
        act_raw = str(attrs.get("act_kind", "swiglu" if act_code == 1 else "geglu")).strip().lower()
        act_name = "swiglu" if act_raw in ("silu", "swiglu") else ("geglu" if act_raw in ("gelu", "geglu") else act_raw)
        ec = _make_tensor_contract(M, max(1, 2 * N), K, in_atom=_val_atom(in0, values, mg_dt), act=act_name)
        prog = lift_contract_to_tile_ir(ec, out_domain=MixedTensorDomain.uniform(max(1, N), _mg_dtype_to_atom(mg_dt)))
        prog = replace(
            prog,
            name=f"gate_up_{act_name}_m{M}_n{N}_k{K}",
            metadata=prog.metadata + (("dual_contract_act", True), ("gate_up_n", N), ("act_kind", act_name)),
        )
        return ("gate_up_act", prog)

    # 2b. Collective / Transfer ops (MG_OP_ALLREDUCE, transfer_edge, collective, multi-rank CROSSING_SUM_NORM)
    coll_world = int(attrs.get("world_size", attrs.get("tp_size", 1)) or 1)
    has_coll_attrs = bool(attrs.get("transfer_edge") or attrs.get("collective") or attrs.get("collective_kind"))
    if (
        kind in (MG_OP_ALLREDUCE, MG_OP_ROUTER_SUBSPACE_ALLREDUCE, MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE)
        or has_coll_attrs
        or op_kind_attr in _TRANSFER_KIND_ALIASES
        or op_kind_attr == "transfer"
        or (kind == MG_OP_CROSSING_SUM_NORM and (coll_world > 1 or has_coll_attrs or getattr(node, "crossing_spec", None) is not None))
    ):
        prog = _lift_transfer_node_to_tile_ir(node, attrs, values, kind, mg_dt, in0, out0, op_kind_attr)
        return ("transfer", prog)

    # 3. RMSNorm (MG_OP_RMS_NORM / MG_OP_CROSSING_SUM_NORM)
    if kind in (MG_OP_RMS_NORM, MG_OP_CROSSING_SUM_NORM) or op_kind_attr == "rms_norm":
        x_sh = _val_shape(in0, values)
        if kind == MG_OP_CROSSING_SUM_NORM:
            rows = _node_u(node, 1) or (math.prod(x_sh[:-1]) if len(x_sh) >= 2 else 1)
            dim = _node_u(node, 2) or (x_sh[-1] if x_sh else 1)
        else:
            rows = _node_u(node, 0) or (math.prod(x_sh[:-1]) if len(x_sh) >= 2 else 1)
            dim = _node_u(node, 1) or (x_sh[-1] if x_sh else 1)
        eps = _node_f(node, 0, 0.0) or float(attrs.get("eps", 1e-6))
        raw_ep = attrs.get("epilogue_ops", ())
        ep_ops = tuple(e for e in raw_ep if isinstance(e, EpilogueNode)) if isinstance(raw_ep, (tuple, list)) else ()
        prog = lift_rms_norm_to_tile_ir(
            rows,
            dim,
            eps=eps,
            gemma_offset=bool(attrs.get("gemma_offset", False)),
            in_atom=_val_atom(in0, values, mg_dt),
            out_atom=_mg_dtype_to_atom(mg_dt),
            epilogue_ops=ep_ops,
        )
        return ("rms_norm", prog)

    # 4. RoPE (MG_OP_HEAD_NORM_ROPE)
    if kind == MG_OP_HEAD_NORM_ROPE or op_kind_attr == "rope":
        x_sh = _val_shape(in0, values)
        rows = int(attrs.get("rows", 0))
        num_heads = int(attrs.get("num_heads", attrs.get("num_q_heads", 0)))
        head_dim = int(attrs.get("head_dim", 0))
        if len(x_sh) >= 3:
            rows = rows or math.prod(x_sh[:-2])
            num_heads = num_heads or x_sh[-2]
            head_dim = head_dim or x_sh[-1]
        elif len(x_sh) == 2:
            rows = rows or x_sh[0]
            head_dim = head_dim or _node_u(node, 2) or 128
            num_heads = num_heads or max(1, x_sh[1] // max(1, head_dim))
        rows = rows or _node_u(node, 0) or 1
        num_heads = num_heads or _node_u(node, 1) or 1
        head_dim = head_dim or _node_u(node, 2) or 64
        prog = lift_rope_to_tile_ir(
            rows,
            num_heads,
            head_dim,
            inverse=bool(attrs.get("inverse", attrs.get("rope_inverse", False))),
            atom=_val_atom(in0, values, mg_dt),
        )
        return ("rope", prog)

    # 5. Attention (StreamingSoftmaxContract, Paged, KV-SDPA, Inkling2 Dense/Split, AIR SDPA)
    if isinstance(attrs.get("streaming_softmax"), StreamingSoftmaxContract):
        prog = lift_streaming_softmax_to_tile_ir(attrs["streaming_softmax"])
        if attrs.get("kv_codec") is not None and prog.kv_codec is None:
            prog = replace(prog, kv_codec=attrs["kv_codec"])
        return ("attention", prog)

    if kind == MG_OP_PAGED_MIXED_ATTENTION:
        q_sh = _val_shape(in0, values)
        B = max(1, int(attrs.get("batch", _node_u(node, 0) or (q_sh[0] if len(q_sh) >= 4 else 1))))
        Hq = max(1, int(attrs.get("num_q_heads", _node_u(node, 1) or (q_sh[-3] if len(q_sh) >= 3 else 1))))
        Hkv = max(1, int(attrs.get("num_kv_heads", _node_u(node, 2) or Hq)))
        D = max(1, int(attrs.get("head_dim", _node_u(node, 3) or (q_sh[-1] if q_sh else 128))))
        S = max(1, int(attrs.get("max_seq_len", attrs.get("kv_len", _node_u(node, 4) or 128))))
        ps = max(1, int(attrs.get("page_size", _node_u(node, 5) or 16)))
        q_len = max(1, int(attrs.get("q_len", q_sh[-2] if len(q_sh) >= 2 else 1)))
        sc_val = float(attrs.get("scale", _node_f(node, 0, 0.0)))
        prog = lift_paged_attention_to_tile_ir(
            B,
            Hq,
            Hkv,
            D,
            S,
            page_size=ps,
            causal=bool(attrs.get("causal", attrs.get("is_causal", True))),
            softcap=float(attrs.get("softcap", _node_f(node, 1, 0.0))),
            q_len=q_len,
            scale=sc_val if sc_val > 0.0 else None,
        )
        return ("attention", prog)

    if (
        kind in (MG_OP_KV_SDPA_DECODE, MG_OP_INKLING2_DENSE_ATTN_FWD, MG_OP_INKLING2_SPLIT_ATTN_FWD)
        or (kind == MG_OP_AIR_KERNEL and str(attrs.get("attention_kind", "")).lower() == "sdpa")
    ):
        q_sh, k_sh, v_sh = _val_shape(in0, values), _val_shape(in1, values), _val_shape(in2, values)
        if kind == MG_OP_INKLING2_DENSE_ATTN_FWD:
            T = _node_u(node, 0) or (q_sh[0] if q_sh else 1)
            Hq = _node_u(node, 1) or (q_sh[1] if len(q_sh) >= 2 else 1)
            D = _node_u(node, 3) or (q_sh[-1] if q_sh else 64)
            sw = _node_u(node, 5) if _node_u(node, 6) else 0
            sc = _make_streaming_softmax_contract(
                Hq, T, T, D, D, scale=_node_f(node, 0, 0.0), causal=True, window_size=sw,
            )
        elif kind == MG_OP_INKLING2_SPLIT_ATTN_FWD:
            P_len = _node_u(node, 0) or (k_sh[0] if k_sh else 0)
            S_len = _node_u(node, 1) or (q_sh[0] if q_sh else 1)
            Hq = _node_u(node, 2) or (q_sh[1] if len(q_sh) >= 2 else 1)
            D = _node_u(node, 4) or (q_sh[-1] if q_sh else 64)
            u6 = _node_u(node, 6)
            sw = (u6 & 0xFFFF) if (u6 >> 16) else 0
            sc = _make_streaming_softmax_contract(
                Hq, S_len, max(1, P_len + S_len), D, D, scale=_node_f(node, 0, 0.0), causal=True, window_size=sw,
            )
        elif kind == MG_OP_AIR_KERNEL:
            Hq = _node_u(node, 0) or (q_sh[-3] if len(q_sh) >= 3 else 1)
            B = max(1, int(q_sh[0])) if len(q_sh) >= 4 else 1
            sq = _node_u(node, 2) or (q_sh[-2] if len(q_sh) >= 2 else 1)
            sk = _node_u(node, 3) or (k_sh[-2] if len(k_sh) >= 2 else sq)
            dh = _node_u(node, 4) or (q_sh[-1] if q_sh else 64)
            dv = v_sh[-1] if v_sh else dh
            sc = _make_streaming_softmax_contract(
                B * Hq, sq, sk, dh, dv,
                scale=float(attrs.get("scale", _node_f(node, 0, 0.0))),
                causal=bool(attrs.get("is_causal", _node_u(node, 5) != 0)),
            )
        else:  # MG_OP_KV_SDPA_DECODE
            B = _node_u(node, 0) or (q_sh[0] if len(q_sh) >= 4 else 1)
            Hq = _node_u(node, 1) or (q_sh[-3] if len(q_sh) >= 3 else 1)
            D = _node_u(node, 3) or (q_sh[-1] if q_sh else 128)
            kv_len = _node_u(node, 4) or (k_sh[-2] if len(k_sh) >= 2 else 128)
            q_len = int(attrs.get("q_len", q_sh[-2] if len(q_sh) >= 2 else 1))
            sc = _make_streaming_softmax_contract(
                B * Hq, q_len, kv_len, D, D,
                scale=float(attrs.get("scale", _node_f(node, 0, 0.0))),
                causal=bool(attrs.get("causal", True)),
                softcap=float(attrs.get("softcap", _node_f(node, 1, 0.0))),
            )
        return ("attention", lift_streaming_softmax_to_tile_ir(sc))

    # 6. C2 Associative Scans (matrix_scan / affine_scan / MG_OP_RECURRENT_CARRY_STEP)
    if "matrix_scan" in attrs or op_kind_attr in ("matrix_scan", "c2_matrix_scan"):
        x_sh = _val_shape(in0, values)
        B = max(1, int(attrs.get("batch", attrs.get("B", x_sh[0] if len(x_sh) >= 3 else 1))))
        L = max(1, int(attrs.get("seq_len", attrs.get("L", _node_u(node, 0) or 64))))
        Dk = max(1, int(attrs.get("d_k", attrs.get("D_k", _node_u(node, 1) or 64))))
        Dv = max(1, int(attrs.get("d_v", attrs.get("D_v", Dk))))
        wy_rank = attrs.get("wy_rank")
        prog = lift_matrix_scan_to_tile_ir(
            B, L, Dk, Dv,
            wy_rank=int(wy_rank) if wy_rank is not None else None,
            direction=str(attrs.get("scan_direction", attrs.get("direction", "forward"))),
            atom=_val_atom(in0, values, mg_dt),
        )
        return ("matrix_scan", prog)

    if (
        kind == MG_OP_RECURRENT_CARRY_STEP
        or "affine_scan" in attrs
        or "scan_gain_mode" in attrs
        or op_kind_attr in ("affine_scan", "c2_affine_scan", "c2_scalar", "c2_diag")
    ):
        x_sh = _val_shape(in0, values)
        B = max(1, int(attrs.get("batch", attrs.get("B", x_sh[0] if len(x_sh) >= 3 else 1))))
        L = max(1, int(attrs.get("seq_len", attrs.get("L", _node_u(node, 0) or (x_sh[-2] if len(x_sh) >= 2 else 1)))))
        D = max(1, int(attrs.get("d_state", attrs.get("D", _node_u(node, 1) or (x_sh[-1] if x_sh else 64)))))
        gm = str(attrs.get("scan_gain_mode", attrs.get("gain_mode", ""))).strip().lower()
        is_scalar = bool(
            attrs.get(
                "is_block_scalar_gain",
                op_kind_attr != "c2_diag" and gm not in ("diag", "diagonal", "vector", "per_channel"),
            )
        )
        direction = str(attrs.get("scan_direction", attrs.get("direction", "forward")))
        prog = lift_affine_scan_to_tile_ir(
            B, L, D,
            is_block_scalar_gain=is_scalar,
            direction=direction,
            atom=_val_atom(in0, values, mg_dt),
        )
        return ("affine_scan", prog)

    # 7. Explicit representation conversions
    if (
        kind in (MG_OP_ACT_WIRE_CODEC, MG_OP_WIRE_TO_WCODEC_ACT, MG_OP_QUANT_MATERIALIZE)
        or op_kind_attr == "repr_convert"
    ):
        x_sh = _val_shape(in0, values)
        rows = int(attrs.get("rows", _node_u(node, 0) or (math.prod(x_sh[:-1]) if len(x_sh) >= 2 else 1)))
        cols = int(attrs.get("cols", _node_u(node, 1) or (x_sh[-1] if x_sh else 1)))
        prog = lift_repr_convert_to_tile_ir(
            rows,
            cols,
            src_basis=str(attrs.get("src_basis", "identity")),
            dst_basis=str(attrs.get("dst_basis", "identity")),
            src_codomain=str(attrs.get("src_codomain", "bf16")),
            dst_codomain=str(attrs.get("dst_codomain", "bf16")),
            src_gauge=str(attrs.get("src_gauge", "unit")),
            dst_gauge=str(attrs.get("dst_gauge", "unit")),
        )
        return ("repr_convert", prog)

    # 8. Elementwise / pointwise ops (MG_OP_ELEMENTWISE)
    if kind == MG_OP_ELEMENTWISE or op_kind_attr in _POINTWISE_ATTR_OPS:
        sh = _val_shape(out0, values) or _val_shape(in0, values)
        numel = _node_u(node, 0) or (math.prod(sh) if sh else 1)
        sub = _node_u(node, 1)
        ew_op = op_kind_attr if op_kind_attr in _POINTWISE_ATTR_OPS else _EW_SUB_TO_OP.get(sub, "add")
        if len(sh) >= 2:
            cols = max(1, int(sh[-1]))
            rows = max(1, int(math.prod(sh[:-1])))
        else:
            rows, cols = 1, max(1, numel)
        alpha = _node_f(node, 0, 1.0)
        if alpha == 0.0 and ew_op not in ("scale", "add_scale", "res_scale"):
            alpha = 1.0
        beta = _node_f(node, 1, 0.0)
        prog = lift_pointwise_to_tile_ir(
            numel,
            ew_op,
            rows=rows,
            cols=cols,
            in_atom=_val_atom(in0, values, mg_dt),
            out_atom=_mg_dtype_to_atom(mg_dt),
            alpha=alpha,
            beta=beta,
        )
        return ("pointwise", prog)

    return (f"op_{kind}", None)


_INDIRECT_GRID_ATTR_KEYS: tuple[str, ...] = (
    "indirect_grid_edge",
    "indirect_offset_bytes",
    "indirect_max_grid",
    "predicate_edge",
    "ragged_offsets_edge",
)


def _propagate_indirect_grid_attrs(
    node_attrs: dict[str, Any],
    raw_attrs: Any,
    prog: TileMonoidProgram | None,
) -> None:
    """Propagate ``IndirectGridSpec``-compatible edge/offset metadata onto ``TileGraphNode``."""
    spec_obj = node_attrs.get("indirect_grid_spec")
    if spec_obj is not None:
        ind_e = getattr(spec_obj, "indirect_edge", None)
        if isinstance(ind_e, str) and ind_e.strip():
            node_attrs.setdefault("indirect_grid_edge", ind_e.strip())
        rag_e = getattr(spec_obj, "ragged_offsets_edge", None)
        if isinstance(rag_e, str) and rag_e.strip():
            node_attrs.setdefault("ragged_offsets_edge", rag_e.strip())
        pred_e = getattr(spec_obj, "predicate_edge", None)
        if isinstance(pred_e, str) and pred_e.strip():
            node_attrs.setdefault("predicate_edge", pred_e.strip())
        off_b = getattr(spec_obj, "offset_bytes", None)
        if isinstance(off_b, int) and not isinstance(off_b, bool):
            node_attrs.setdefault("indirect_offset_bytes", off_b)
        max_g = getattr(spec_obj, "max_grid", None)
        if isinstance(max_g, (tuple, list)) and len(max_g) == 3:
            node_attrs.setdefault("indirect_max_grid", tuple(int(d) for d in max_g))

    raw_alias = node_attrs.get("indirect_edge")
    if isinstance(raw_alias, str) and raw_alias.strip():
        node_attrs.setdefault("indirect_grid_edge", raw_alias.strip())

    if prog is not None:
        tp_meta = dict(prog.metadata) if prog.metadata else {}
        meta_alias = tp_meta.get("indirect_edge")
        if isinstance(meta_alias, str) and meta_alias.strip():
            node_attrs.setdefault("indirect_grid_edge", meta_alias.strip())
        for mk in _INDIRECT_GRID_ATTR_KEYS:
            val = tp_meta.get(mk)
            if val is not None and (not isinstance(val, str) or val.strip()):
                node_attrs.setdefault(mk, val)
        ind_dom = prog.indirect_domain
        if ind_dom is not None and ind_dom.ragged_extent.offsets_buf:
            node_attrs.setdefault(
                "ragged_offsets_edge", str(ind_dom.ragged_extent.offsets_buf)
            )

    if isinstance(raw_attrs, dict):
        for mk in _INDIRECT_GRID_ATTR_KEYS:
            if mk in node_attrs:
                raw_attrs.setdefault(mk, node_attrs[mk])


def lift_mesh_ir_to_tile_graph(ir_graph: Any) -> TileGraph:
    """Lift a full ``MeshIRGraph`` into a hardware-free ``TileGraph``.

    For every lifted node, attaches ``node.attrs.setdefault("tile_program", prog)``
    so downstream solvers and thin lowerers consume the lifted ``TileMonoidProgram``
    directly without re-parsing ``u[8]`` / ``f[4]``.
    """
    raw_values: Mapping[str, Any] = getattr(ir_graph, "values", {}) or {}
    raw_nodes = getattr(ir_graph, "nodes", ()) or ()

    value_shapes: dict[str, tuple[int, ...]] = {}
    value_dtypes: dict[str, int] = {}
    weights_set: set[str] = set()
    for nm, val in raw_values.items():
        sh = getattr(val, "shape", ())
        value_shapes[nm] = tuple(int(d) for d in sh) if sh else ()
        value_dtypes[nm] = int(getattr(val, "mg_dtype", MG_DTYPE_BF16))
        if (
            int(getattr(val, "buf_kind", MG_BUF_ARENA)) == MG_BUF_WEIGHT
            or getattr(val, "domain", None) == DataDomain.WEIGHT
        ):
            weights_set.add(nm)

    tile_nodes: list[TileGraphNode] = []
    produced: set[str] = set()
    consumed: set[str] = set()
    explicit_outputs: list[str] = []
    lifted_count = 0
    fallback_count = 0

    for idx, ir_node in enumerate(raw_nodes):
        raw_attrs = getattr(ir_node, "attrs", None)
        attrs: dict[str, Any] = raw_attrs if isinstance(raw_attrs, dict) else {}
        inps = tuple(nm for nm in (getattr(ir_node, "inputs", ()) or ()) if nm is not None)
        outs = tuple(nm for nm in (getattr(ir_node, "outputs", ()) or ()) if nm is not None)
        if attrs.get("is_graph_output") and not outs:
            for nm in inps:
                if nm not in explicit_outputs:
                    explicit_outputs.append(nm)
            continue

        existing_tp = attrs.get("tile_program")
        if isinstance(existing_tp, TileMonoidProgram):
            prog: TileMonoidProgram | None = existing_tp
            tp_meta = dict(existing_tp.metadata)
            op_family = str(attrs.get("tile_op_family") or tp_meta.get("op_family") or existing_tp.kind or "tile_program")
            lifted_count += 1
        else:
            op_family, prog = lift_ir_node_to_tile_program(ir_node, raw_values)
            if prog is not None:
                lifted_count += 1
                if isinstance(raw_attrs, dict):
                    raw_attrs["tile_program"] = prog
                    raw_attrs.setdefault("tile_op_family", op_family)
            else:
                fallback_count += 1

        node_attrs = dict(attrs)
        if prog is not None:
            node_attrs["tile_program"] = prog
            if op_family == "transfer":
                tp_meta = dict(prog.metadata)
                for mk in ("collective_kind", "wire_codec", "world_size", "is_linear_homomorphic"):
                    if mk in tp_meta:
                        node_attrs.setdefault(mk, tp_meta[mk])
        _propagate_indirect_grid_attrs(node_attrs, raw_attrs, prog)

        raw_id = attrs.get("node_id") or attrs.get("fx_node") or attrs.get("name")
        node_id = str(raw_id) if raw_id else f"n{idx}_{op_family}"
        tile_nodes.append(
            TileGraphNode(
                node_id=node_id,
                op_family=op_family,
                tile_program=prog,
                inputs=inps,
                outputs=outs,
                orig_ir_node=ir_node,
                attrs=node_attrs,
            )
        )
        produced.update(outs)
        consumed.update(inps)

    graph_inputs = tuple(nm for nm in raw_values if nm not in produced and nm not in weights_set)
    if explicit_outputs:
        graph_outputs = tuple(explicit_outputs)
    else:
        term = [
            nm
            for nm in raw_values
            if nm in produced and (nm not in consumed or bool(getattr(raw_values[nm], "is_persistent", False)))
        ]
        if not term and tile_nodes:
            term = list(tile_nodes[-1].outputs)
        graph_outputs = tuple(term)

    return TileGraph(
        nodes=tuple(tile_nodes),
        value_shapes=value_shapes,
        value_dtypes=value_dtypes,
        weights=frozenset(weights_set),
        inputs=graph_inputs,
        outputs=graph_outputs,
        lifted_count=lifted_count,
        fallback_count=fallback_count,
    )


__all__ = [
    "DRAFT_GATHER_GQA_BWD_CTX_TARGETS", "DRAFT_GATHER_GQA_BWD_TARGETS", "DRAFT_GATHER_GQA_FWD_TARGETS",
    "FUNCTIONAL_ADD_TARGETS", "FUNCTIONAL_LINEAR_TARGETS", "FUNCTIONAL_MM_TARGETS",
    "FUNCTIONAL_MUL_TARGETS", "FUNCTIONAL_RMS_NORM_TARGETS", "FX_OP_OPAQUE_USE",
    "LM_HEAD_TOPK_CE_BWD_TARGETS", "MG_OP_AIR_KERNEL", "MG_OP_DRAFT_GATHER_GQA_BWD",
    "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", "MG_OP_DRAFT_GATHER_GQA_FWD", "MG_OP_LM_HEAD_TOPK_CE_BWD",
    "MG_OP_OPT_ADAMW", "MG_OP_OPT_MUON_NS", "OPT_ADAMW_TARGETS", "OPT_MUON_NS_TARGETS",
    "collect_fx_node_inputs", "decode_codec_descriptor", "dtype_itemsize",
    "estimate_draft_gqa_bwd_scratch_bytes", "estimate_draft_gqa_fwd_scratch_bytes",
    "estimate_lm_head_topk_ce_scratch_bytes", "estimate_muon_ns_scratch_bytes",
    "extract_2d_transpose_source", "extract_const_float", "is_cast_op", "is_einsum_op",
    "is_exact_target", "is_gelu_op", "is_linear_op", "is_op", "is_potentially_mutating",
    "is_silu_op", "is_view_op",
    "leading_m_from_dims", "lift_fx_to_mesh_ir", "lift_ir_node_to_tile_program",
    "lift_mesh_ir_to_tile_graph", "linear_args", "linear_bias", "lower_fx_to_mesh_ir",
    "TileGraph", "TileGraphNode",
    "match_attention_pattern", "match_decomposed_softmax", "match_gated_ffn_pattern",
    "match_residual_add_rmsnorm", "match_rope_pattern", "node_meta_info", "node_meta_info_sym",
    "node_nbytes", "node_shape_dtype", "pack_stream_lut_tile_plan_u6", "parse_draft_mask_mode",
    "resolve_ir_edge_codec", "resolve_node_arch_safe", "resolve_rms_norm_weight", "shape_nbytes",
    "shapes_structurally_equal", "single_user_chain", "target_name", "torch_nbytes",
    "torch_to_mg_dtype", "unwrap_cast",
]
