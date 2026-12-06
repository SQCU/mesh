# SPDX-License-Identifier: Apache-2.0
"""Backend-Agnostic Table-Driven PyTorch FX / Einsum -> Factored MeshIRGraph Lifter.

Inlines canonical Einstein summation desugaring and lifts PyTorch FX / ATen graphs
directly into factored ``MeshIRGraph`` and hardware-free ``TileGraph`` with zero
flat legacy codec enum cross-products and zero combinatorial ``op x codec x dtype`` branches.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
import operator
from typing import Any

import torch
import torch.fx as fx
from torch.export.graph_signature import InputKind

from . import abi_schema as _a
from .abi_schema import (
    AtomId,
    CodecDescriptor,
    MG_OP_AIR_KERNEL,
    MG_OP_DRAFT_GATHER_GQA_BWD,
    MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_LM_HEAD_TOPK_CE_BWD,
    MG_OP_OPT_ADAMW,
    MG_OP_OPT_MUON_NS,
    ScaleFmt,
)
from .algebra import RED_SUM_F32, REGISTRY as ALGEBRA_REGISTRY
from .basis_gauge_types import IDENTITY_BASIS, RAD_FWHT64_BASIS, OrthoBasis
from .codec_algebra import (
    ATOM_FP32,
    ATOM_FP8_E4M3,
    ATOM_INT8,
    ATOM_WIRE_BF16,
    DEFAULT_MINIMAL_ACT_CODEC,
    DEFAULT_MINIMAL_WEIGHT_CODEC,
    AtomKind,
    BlockSplitSum,
    CodecAtom,
    CodecExpr,
    DataDomain,
    KVCacheCodec,
    ResidualCode,
    SparseOutlierSplit,
    SubspaceSplitSum,
    WireCodecExpr,
    infer_wire_codec_expr,
    lower_expr_to_descriptor,
    project_wire_codec_expr,
)
from .contract_ir import (
    EpilogueSpec,
    MixedTensorDomain,
    StreamingSoftmaxContract,
    TensorAtom,
    TensorContract,
    row_major_strides,
)
from .fabric_flow_ir import ClusterCollectiveSpec, WireCodecSpec
from .hardware_model import M5_ULTRA_NODE, NodeArch, TilePlan, get_node_arch
from .numerics_ir import IRNode, IRValue, MeshIRGraph, run_numerics_ir_pipeline
from .tile_monoid_ir import (
    AffineGuard,
    DualViewPayloadMorphism,
    EpilogueNode,
    IndirectTileDomain,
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
    lift_recurrent_carry_to_tile_ir,
    lift_repr_convert_to_tile_ir,
    lift_rms_norm_to_tile_ir,
    lift_rope_to_tile_ir,
    lift_streaming_softmax_to_tile_ir,
    sum_monoid,
)

FX_OP_OPAQUE_USE: int = 1004
_BF16_DESC = CodecDescriptor(AtomId.BF16, ScaleFmt.NONE)
_ARENA_ALIGN_BYTES: int = 256


def _op_set(prefixes: tuple[str, ...], stem: str) -> frozenset[str]:
    return frozenset(f"{p}::{stem}{suf}" for p in prefixes for suf in ("", ".default"))


FUNCTIONAL_ADD_TARGETS = frozenset({"aten::add.Tensor", "aten::add", "torch.add", "operator.add"})
FUNCTIONAL_MUL_TARGETS = frozenset({"aten::mul.Tensor", "aten::mul", "torch.mul", "operator.mul"})
FUNCTIONAL_RMS_NORM_TARGETS = _op_set(("vllm_ir", "mesh"), "rms_norm")
FUNCTIONAL_LINEAR_TARGETS = frozenset({"aten::linear.default", "aten::linear", "torch._C._nn.linear", "linear"})
FUNCTIONAL_MM_TARGETS = _op_set(("aten",), "mm") | _op_set(("aten",), "matmul")
DRAFT_GATHER_GQA_FWD_TARGETS = _op_set(("mesh", "vllm_sasser"), "draft_gather_gqa_fwd")
DRAFT_GATHER_GQA_BWD_TARGETS = _op_set(("mesh", "vllm_sasser"), "draft_gather_gqa_bwd")
DRAFT_GATHER_GQA_BWD_CTX_TARGETS = _op_set(("mesh", "vllm_sasser"), "draft_gather_gqa_bwd_ctx")
LM_HEAD_TOPK_CE_BWD_TARGETS = _op_set(("mesh", "vllm_sasser"), "lm_head_topk_ce_bwd")
OPT_ADAMW_TARGETS = _op_set(("mesh", "vllm_sasser"), "opt_adamw_step")
OPT_MUON_NS_TARGETS = _op_set(("mesh", "vllm_sasser"), "opt_muon_ns_step")
_DRAFT_MASK_MODE_MAP = {"parallel": 0, "causal": 1, "block_recurrent": 2}

# ============================================================================
# 1. Scratch, Dtype, Shape, Pattern & Codec Helpers
# ============================================================================


def parse_draft_mask_mode(mask_mode: int | str | None = None, *, causal_draft: bool = False) -> int:
    if mask_mode is None:
        return 1 if causal_draft else 0
    if isinstance(mask_mode, int) and not isinstance(mask_mode, bool):
        if mask_mode not in (0, 1, 2):
            raise ValueError(f"Unsupported draft mask_mode int: {mask_mode}")
        return 1 if (mask_mode == 0 and causal_draft) else mask_mode
    key = str(mask_mode).strip().lower()
    if key not in _DRAFT_MASK_MODE_MAP:
        raise ValueError(f"Unsupported draft mask_mode={mask_mode!r}")
    m = _DRAFT_MASK_MODE_MAP[key]
    return 1 if (m == 0 and causal_draft) else m


def _align_up(value: int, align: int = _ARENA_ALIGN_BYTES) -> int:
    return 0 if value <= 0 else ((value + align - 1) // align) * align


def estimate_draft_gqa_fwd_scratch_bytes(nb: int, h_kv: int, g: int, blk: int, k_ctx: int, d: int) -> int:
    if min(nb, h_kv, g, blk, d) <= 0 or k_ctx < 0:
        return _ARENA_ALIGN_BYTES
    q_rows = int(nb) * int(h_kv) * int(g) * int(blk)
    kv_cols = max(1, int(k_ctx) + int(blk))
    scores_b = _align_up(q_rows * min(kv_cols, 128) * 4)
    lse_b = _align_up(q_rows * 8)
    out_stage_b = _align_up(q_rows * int(d) * 2)
    return scores_b + lse_b + out_stage_b + _ARENA_ALIGN_BYTES


def estimate_draft_gqa_bwd_scratch_bytes(nb: int, h_kv: int, g: int, blk: int, k_ctx: int, d: int) -> int:
    if min(nb, h_kv, g, blk, d) <= 0 or k_ctx < 0:
        return _ARENA_ALIGN_BYTES
    kv_grad_b = 2 * _align_up(int(nb) * int(h_kv) * int(blk) * int(d) * 4)
    d_stat_b = _align_up(int(nb) * int(h_kv) * int(g) * int(blk) * 4)
    ctx_b = _align_up(int(nb) * int(h_kv) * int(k_ctx) * 4) if int(k_ctx) > 0 else 0
    return kv_grad_b + d_stat_b + ctx_b + _ARENA_ALIGN_BYTES


def estimate_lm_head_topk_ce_scratch_bytes(n: int, d: int, v: int) -> int:
    if min(n, d, v) <= 0:
        return _ARENA_ALIGN_BYTES
    vc = max(64, min(2048 if n > 1024 else (4096 if n > 512 else (8192 if n > 256 else 16384)), ((v + 63) // 64) * 64))
    return _align_up(n * vc * 2) + _align_up(n * d * 4) + 2 * _align_up(n * ((vc + 63) // 64) * 4) + _align_up(n * 12)


def estimate_muon_ns_scratch_bytes(rows: int, cols: int) -> int:
    if min(rows, cols) <= 0:
        return _ARENA_ALIGN_BYTES
    mp, np_ = ((min(rows, cols) + 63) // 64) * 64, ((max(rows, cols) + 63) // 64) * 64
    return 2 * _align_up(mp * np_ * 2) + 2 * _align_up(mp * mp * 2) + _align_up(mp * np_) + _align_up(mp * mp) + _ARENA_ALIGN_BYTES


_TORCH_DT_MAP: dict[Any, int] = {
    torch.bfloat16: _a.MG_DTYPE_BF16, torch.float16: _a.MG_DTYPE_F16, torch.float32: _a.MG_DTYPE_F32,
    torch.int32: _a.MG_DTYPE_I32, torch.int64: _a.MG_DTYPE_I32,
    torch.uint8: _a.MG_DTYPE_U32, torch.int8: _a.MG_DTYPE_U32, torch.bool: _a.MG_DTYPE_U32,
}


def torch_to_mg_dtype(dt: torch.dtype | None, *, strict: bool = False) -> int:
    if dt in _TORCH_DT_MAP:
        return _TORCH_DT_MAP[dt]
    if dt is not None and dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)):
        return _a.MG_DTYPE_U32
    if strict:
        raise ValueError(f"Unsupported dtype for mesh-graph lowering: {dt}")
    return _a.MG_DTYPE_U32


def torch_nbytes(shape: tuple[int, ...], dt: torch.dtype) -> int:
    return math.prod(shape) * (4 if dt == torch.int64 else dt.itemsize)


def dtype_itemsize(mg_dt: int) -> int:
    return 2 if mg_dt in (_a.MG_DTYPE_BF16, _a.MG_DTYPE_F16) else 4


def shape_nbytes(shape: tuple[int, ...] | None, dt: torch.dtype | None) -> int:
    return 0 if (not shape or any(s < 0 for s in shape)) else math.prod(shape) * (dt.itemsize if dt is not None else 2)


def node_shape_dtype(node: fx.Node) -> tuple[tuple[int, ...], int]:
    if isinstance(val := node.meta.get("val"), torch.Tensor):
        return tuple(int(s) for s in val.shape), torch_to_mg_dtype(val.dtype, strict=True)
    raise RuntimeError(f"FX node {node.name} ({node.target}) missing FakeTensor metadata")


def node_nbytes(node: fx.Node) -> int:
    if isinstance(val := node.meta.get("val"), torch.Tensor):
        return torch_nbytes(tuple(int(s) for s in val.shape), val.dtype)
    sh, dt = node_shape_dtype(node)
    return math.prod(sh) * dtype_itemsize(dt)


_CANON_TARGETS: dict[Any, str] = {
    operator.add: "operator.add", operator.mul: "operator.mul", operator.getitem: "operator.getitem",
    torch.add: "torch.add", torch.mul: "torch.mul", torch.nn.functional.linear: "aten::linear.default",
}


def target_name(target: Any) -> str:
    if target in _CANON_TARGETS:
        return _CANON_TARGETS[target]
    if isinstance(target, str):
        return target
    if hasattr(target, "name"):
        try:
            return str(target.name())
        except TypeError:
            pass
    return str(getattr(target, "_qualified_op_name", getattr(target, "__qualname__", target)))


def is_op(node: fx.Node, *suffixes: str) -> bool:
    if node.op != "call_function":
        return False
    tn = target_name(node.target)
    return any(tn == s or tn.startswith(s + ".") for s in suffixes)


def is_exact_target(node: fx.Node, allowed: frozenset[str]) -> bool:
    return node.op == "call_function" and target_name(node.target) in allowed


def is_potentially_mutating(node: fx.Node) -> bool:
    if node.op == "call_method":
        return str(node.target).endswith("_")
    if node.op != "call_function":
        return False
    if (schema := getattr(node.target, "_schema", None)) is not None:
        return bool(schema.is_mutable)
    tn = target_name(node.target)
    return tn.split(".")[0].endswith("_") or ".out" in tn or "inplace" in tn


def node_meta_info_sym(node: fx.Node) -> tuple[tuple[int | None, ...] | None, torch.dtype | None, torch.device | None, tuple[Any, ...] | None]:
    src = node.meta.get("val") if isinstance(node.meta.get("val"), torch.Tensor) else node.meta.get("tensor_meta")
    if src is not None and hasattr(src, "shape"):
        raw = tuple(src.shape)
        return tuple(int(s) if (isinstance(s, int) and not isinstance(s, bool)) else None for s in raw), getattr(src, "dtype", None), getattr(src, "device", None), raw
    return None, None, None, None


def node_meta_info(node: fx.Node) -> tuple[tuple[int, ...] | None, torch.dtype | None, torch.device | None]:
    dims, dt, dev, _ = node_meta_info_sym(node)
    return (None, dt, dev) if (dims is None or any(d is None for d in dims)) else (tuple(int(d) for d in dims if d is not None), dt, dev)


def leading_m_from_dims(dims: tuple[int | None, ...]) -> int:
    return 1 if len(dims) <= 1 else (-1 if any(d is None for d in dims[:-1]) else math.prod(int(d) for d in dims[:-1] if d is not None))


def shapes_structurally_equal(raw_a: tuple[Any, ...] | None, raw_b: tuple[Any, ...] | None) -> bool:
    return raw_a is not None and raw_b is not None and len(raw_a) == len(raw_b) and all(
        (a is b) or (a == b if isinstance(a, int) and isinstance(b, int) else str(a) == str(b)) for a, b in zip(raw_a, raw_b)
    )


def extract_2d_transpose_source(node: fx.Node) -> fx.Node | None:
    if node.op != "call_function" or not node.args or not isinstance(node.args[0], fx.Node):
        return None
    src, tn = node.args[0], target_name(node.target)
    sh, _, _ = node_meta_info(src)
    if sh is None or len(sh) != 2:
        return None
    if tn in ("aten::t.default", "aten::t") and len(node.args) == 1:
        return src
    if tn in ("aten::transpose.int", "aten::transpose") and len(node.args) >= 3 and isinstance(node.args[1], int) and isinstance(node.args[2], int):
        d0, d1 = node.args[1], node.args[2]
        return src if {d0 if d0 >= 0 else d0 + 2, d1 if d1 >= 0 else d1 + 2} == {0, 1} else None
    if tn in ("aten::permute.default", "aten::permute") and len(node.args) >= 2 and isinstance(node.args[1], (list, tuple)) and len(node.args[1]) == 2:
        da, db = node.args[1]
        if isinstance(da, int) and isinstance(db, int) and (da if da >= 0 else da + 2, db if db >= 0 else db + 2) == (1, 0):
            return src
    return None


def extract_const_float(val: Any) -> float | None:
    return float(val) if (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))) else None


def _arg_int(val: Any) -> int:
    return int(val)


def _arg_float(val: Any) -> float:
    return float(val)


def collect_fx_node_inputs(obj: Any, out: list[str] | list[str | None]) -> None:
    if isinstance(obj, fx.Node):
        out.append(obj.name)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            collect_fx_node_inputs(x, out)
    elif isinstance(obj, dict):
        for x in obj.values():
            collect_fx_node_inputs(x, out)


def is_einsum_op(node: fx.Node) -> bool:
    return node.op == "call_function" and (node.target is torch.einsum or is_op(node, "aten::einsum"))


def is_linear_op(node: fx.Node) -> bool:
    if is_op(node, "aten::linear"):
        return True
    if is_op(node, "aten::mm", "aten::matmul") and len(node.args) >= 2 and isinstance(node.args[1], fx.Node) and is_op(node.args[1], "aten::t", "aten::transpose"):
        w_val = node.args[1].args[0].meta.get("val") if isinstance(node.args[1].args[0], fx.Node) else None
        return not (w_val is not None and len(w_val.shape) > 2)
    return False


def linear_args(node: fx.Node) -> tuple[fx.Node, fx.Node]:
    x_a, w_r = node.args[0], node.args[1]
    w_a = w_r if is_op(node, "aten::linear") else (w_r.args[0] if isinstance(w_r, fx.Node) else None)
    if not (isinstance(x_a, fx.Node) and isinstance(w_a, fx.Node)):
        raise TypeError(f"Expected fx.Node linear args in {node.name}")
    return x_a, w_a


def linear_bias(node: fx.Node) -> fx.Node | None:
    if not is_op(node, "aten::linear"):
        return None
    b = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
    return b if isinstance(b, fx.Node) else None


def is_view_op(node: fx.Node) -> bool:
    return is_op(node, "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::squeeze", "aten::unsqueeze", "aten::flatten", "aten::unflatten", "aten::alias", "aten::contiguous")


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
    if is_op(node, "mesh::rms_norm", "vllm_ir::rms_norm") and len(node.args) >= 2:
        x, w, eps = node.args[0], node.args[1], extract_const_float(node.args[2] if len(node.args) >= 3 else node.kwargs.get("epsilon", node.kwargs.get("eps", 1e-6)))
        return (x, w, eps) if (isinstance(x, fx.Node) and (w is None or isinstance(w, fx.Node)) and eps is not None) else None
    if is_op(node, "aten::rms_norm") and node.args:
        x, w = node.args[0], node.args[2] if len(node.args) > 2 else node.kwargs.get("weight")
        er = node.args[3] if len(node.args) > 3 else node.kwargs.get("eps", 1e-6)
        eps = 1e-6 if er is None else extract_const_float(er)
        return (x, w, eps) if (isinstance(x, fx.Node) and (w is None or isinstance(w, fx.Node)) and eps is not None) else None
    return None


def match_gated_ffn_pattern(node: fx.Node) -> tuple[fx.Node, fx.Node, fx.Node, int, fx.Node, fx.Node, fx.Node] | None:
    if not is_exact_target(node, FUNCTIONAL_MUL_TARGETS) or len(node.args) != 2 or not all(isinstance(a, fx.Node) for a in node.args):
        return None
    for act_c, up_c in ((unwrap_cast(node.args[0]), unwrap_cast(node.args[1])), (unwrap_cast(node.args[1]), unwrap_cast(node.args[0]))):
        if isinstance(act_c, fx.Node) and isinstance(up_c, fx.Node) and (is_silu_op(act_c) or is_gelu_op(act_c)):
            gc = unwrap_cast(act_c.args[0]) if act_c.args else None
            if isinstance(gc, fx.Node) and is_linear_op(gc) and linear_bias(gc) is None and is_linear_op(up_c) and linear_bias(up_c) is None:
                gx, gw = linear_args(gc)
                ux, uw = linear_args(up_c)
                if gx is ux:
                    return gx, gw, uw, int(is_silu_op(act_c)), gc, act_c, up_c
    return None


def match_residual_add_rmsnorm(node: fx.Node) -> tuple[fx.Node, fx.Node, fx.Node, float, fx.Node] | None:
    if (rms := resolve_rms_norm_weight(node)) is not None:
        add_n, w_n, eps = rms
        if isinstance(w_n, fx.Node) and is_exact_target(add_n, FUNCTIONAL_ADD_TARGETS) and len(add_n.args) == 2:
            a0, a1 = add_n.args
            if isinstance(a0, fx.Node) and isinstance(a1, fx.Node):
                return a0, a1, w_n, eps, add_n
    return None


def match_rope_pattern(node: fx.Node) -> dict[str, Any] | None:
    if is_op(node, "mesh::head_norm_rope_kv"):
        return {"kind": "mesh_head_norm_rope_kv", "node": node, "qkv": node.args[0] if node.args else None}
    if is_exact_target(node, FUNCTIONAL_ADD_TARGETS) and len(node.args) == 2:
        lhs, rhs = node.args
        if isinstance(lhs, fx.Node) and isinstance(rhs, fx.Node) and is_exact_target(lhs, FUNCTIONAL_MUL_TARGETS) and is_exact_target(rhs, FUNCTIONAL_MUL_TARGETS) and len(lhs.args) == 2 and len(rhs.args) == 2:
            for sa, sb in ((lhs, rhs), (rhs, lhs)):
                if (rot := next((a for a in sb.args if isinstance(a, fx.Node) and is_op(a, "aten::cat")), None)) is not None:
                    return {"kind": "decomposed_rope", "node": node, "cos_term": sa, "sin_term": sb, "rotate_node": rot}
    return None


def match_attention_pattern(node: fx.Node) -> dict[str, Any] | None:
    if is_op(node, "aten::scaled_dot_product_attention"):
        return {
            "kind": "sdpa", "node": node,
            "q": node.args[0] if len(node.args) > 0 else None, "k": node.args[1] if len(node.args) > 1 else None, "v": node.args[2] if len(node.args) > 2 else None,
            "is_causal": bool(node.args[5] if len(node.args) > 5 else node.kwargs.get("is_causal", False)),
            "scale": node.args[6] if len(node.args) > 6 else node.kwargs.get("scale"),
        }
    for kind, op_s in (("kv_sdpa_decode", "mesh::kv_sdpa_decode"), ("paged_mixed_attention", "mesh::paged_mixed_attention"), ("inkling2_dense_attn_fwd", "mesh::inkling2_dense_attn_fwd")):
        if is_op(node, op_s):
            return {"kind": kind, "node": node}
    return {"kind": "draft_gather_gqa_fwd", "node": node} if is_exact_target(node, DRAFT_GATHER_GQA_FWD_TARGETS) else None


def match_decomposed_softmax(node: fx.Node) -> tuple[fx.Node, int, fx.Node, tuple[fx.Node, ...]] | None:
    if not is_op(node, "aten::amax") or not node.args or not isinstance(node.args[0], fx.Node):
        return None
    dims_a = node.args[1] if len(node.args) > 1 else [-1]
    if not (isinstance(dims_a, (list, tuple)) and len(dims_a) == 1 and isinstance(dims_a[0], int)):
        return None
    sub_u = single_user_chain(node)
    if not (sub_u and is_op(sub_u, "aten::sub") and len(sub_u.args) >= 2 and sub_u.args[0] is node.args[0] and sub_u.args[1] is node):
        return None
    exp_u = single_user_chain(sub_u)
    if not (exp_u and is_op(exp_u, "aten::exp")):
        return None
    sum_u = next((u for u in exp_u.users if is_op(u, "aten::sum")), None)
    div_u = next((u for u in exp_u.users if is_op(u, "aten::div")), None)
    return (node.args[0], int(dims_a[0]), div_u, (sub_u, exp_u, sum_u, div_u)) if (sum_u and div_u and div_u.args[0] is exp_u and div_u.args[1] is sum_u) else None


def resolve_node_arch_safe(node_arch: Any, hardware: str = "m5_ultra") -> NodeArch:
    if isinstance(node_arch, NodeArch):
        return node_arch
    try:
        return get_node_arch(node_arch if node_arch is not None else hardware)
    except KeyError:
        return M5_ULTRA_NODE


def resolve_ir_edge_codec(edge_name: str, domain: DataDomain, coded_ir: Any = None, *, target_name: str | None = None) -> tuple[CodecDescriptor | None, CodecExpr]:
    if coded_ir is not None and isinstance(reps := getattr(coded_ir, "representations", None), dict):
        keys = [edge_name] + ([target_name, f"w_{target_name.replace('.', '_')}"] if target_name else [])
        if target_name and target_name.endswith(".weight"):
            stem = target_name[:-7].replace(".", "_")
            keys.extend((stem, f"w_{stem}"))
        for k in keys:
            if (rep := reps.get(k)) is not None:
                return lower_expr_to_descriptor(rep.codec), rep.codec
    ex = DEFAULT_MINIMAL_WEIGHT_CODEC if domain == DataDomain.WEIGHT else DEFAULT_MINIMAL_ACT_CODEC
    return lower_expr_to_descriptor(ex), ex


def pack_stream_lut_tile_plan_u6(u6: int, codec_id: int, node_arch: NodeArch, M: int, N: int, K: int, *, depth_idx: int = 0, existing_plan: Any = None) -> tuple[int, TilePlan | None]:
    cd = CodecDescriptor.from_u32(int(codec_id), depth_idx=depth_idx)
    if cd.atom not in (AtomId.STREAM_LUT_I8, AtomId.ZERO):
        return int(u6), None
    if not isinstance(existing_plan, TilePlan):
        raise ValueError("pack_stream_lut_tile_plan_u6 requires an upstream solved TilePlan; refusing narrow-case local re-solve")
    return (int(u6) & ~(0x7 << 16)) | ((int(existing_plan.tile_plan_id) & 0x7) << 16), existing_plan


def decode_codec_descriptor(codec_id: int, depth_idx: int = 0) -> CodecDescriptor:
    return CodecDescriptor.from_u32(int(codec_id), depth_idx=int(depth_idx) & 63)


# ============================================================================
# 2. Inlined Einsum Desugaring (replaces deleted fx_einsum_desugar.py)
# ============================================================================


def normalize_einsum_equation(equation: str, shapes: Sequence[tuple[int, ...]]) -> tuple[list[str], str]:
    eq = equation.replace(" ", "")
    if "->" in eq:
        lhs, rhs = eq.split("->", 1)
        explicit = True
    else:
        lhs, rhs, explicit = eq, "", False
    in_subs = lhs.split(",")
    if len(in_subs) != len(shapes):
        raise ValueError(f"Einsum {equation!r} expects {len(in_subs)} operands, got {len(shapes)}")
    avail = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in set(eq)]
    max_ell = max((len(sh) - len(s.split("...", 1)[0]) - len(s.split("...", 1)[1]) for s, sh in zip(in_subs, shapes) if "..." in s), default=0)
    ell = avail[:max_ell]
    norm_in: list[str] = []
    for s, sh in zip(in_subs, shapes):
        if "..." in s:
            bef, aft = s.split("...", 1)
            n_ell = len(sh) - len(bef) - len(aft)
            if n_ell < 0:
                raise ValueError(f"Einsum subscript {s!r} exceeds rank {len(sh)}")
            norm_in.append(bef + "".join(ell[max_ell - n_ell :]) + aft)
        elif len(s) != len(sh):
            raise ValueError(f"Einsum subscript {s!r} rank mismatch vs {sh}")
        else:
            norm_in.append(s)
    if explicit:
        return norm_in, rhs.replace("...", "".join(ell)) if "..." in rhs else rhs
    counts: dict[str, int] = {}
    for s in norm_in:
        for ch in s:
            counts[ch] = counts.get(ch, 0) + 1
    return norm_in, "".join(ell) + "".join(sorted(c for c, n in counts.items() if n == 1 and c not in set(ell)))


def _contiguous_group_stride(axes: str, sub: str, shape: tuple[int, ...], strides: tuple[int, ...]) -> tuple[int, int] | None:
    if not axes:
        return (1, 0)
    pos = [sub.index(c) for c in axes]
    dims, sts = [int(shape[p]) for p in pos], [int(strides[p]) for p in pos]
    if len(pos) == 1:
        return (dims[0], sts[0])
    expected = sts[-1]
    for d, st in zip(reversed(dims), reversed(sts)):
        if d > 1 and st != expected:
            return None
        expected *= d
    return (math.prod(dims), sts[-1])


def desugar_unary_einsum_permute(equation: str, a_shape: tuple[int, ...]) -> tuple[int, ...] | None:
    norm_in, out_sub = normalize_einsum_equation(equation, [a_shape])
    a_sub = norm_in[0]
    return tuple(a_sub.index(c) for c in out_sub) if (len(a_sub) == len(out_sub) and set(a_sub) == set(out_sub) and len(set(a_sub)) == len(a_sub)) else None


def desugar_binary_einsum(
    equation: str, a_shape: tuple[int, ...], b_shape: tuple[int, ...],
    *, a_strides: tuple[int, ...] | None = None, b_strides: tuple[int, ...] | None = None,
    epilogue: EpilogueSpec | None = None,
) -> TensorContract | None:
    (a_sub, b_sub), out_sub = normalize_einsum_equation(equation, [a_shape, b_shape])
    if any(len(set(s)) != len(s) for s in (a_sub, b_sub, out_sub)):
        return None
    a_st, b_st = a_strides or row_major_strides(a_shape), b_strides or row_major_strides(b_shape)
    dm: dict[str, int] = {c: int(d) for c, d in zip(a_sub, a_shape)}
    for c, d in zip(b_sub, b_shape):
        di = int(d)
        if c in dm and dm[c] != di:
            if dm[c] == 1:
                dm[c] = di
            elif di != 1:
                return None
        else:
            dm[c] = di
    out_sh = tuple(dm[c] for c in out_sub)
    out_st = row_major_strides(out_sh)
    sa, sb, so = set(a_sub), set(b_sub), set(out_sub)
    ks = (sa & sb) - so
    if not ks or (sa - sb - so) or (sb - sa - so):
        return None
    b_ax, m_ax, n_ax, k_ax = [c for c in out_sub if c in sa and c in sb], [c for c in out_sub if c in sa and c not in sb], [c for c in out_sub if c in sb and c not in sa], [c for c in a_sub if c in ks]

    def _try(ba: list[str], ma: list[str], na: list[str], ka: list[str]) -> TensorContract | None:
        ms, ns, kstr = "".join(ma), "".join(na), "".join(ka)
        gm_a = _contiguous_group_stride(ms, a_sub, a_shape, a_st)
        gk_a = _contiguous_group_stride(kstr, a_sub, a_shape, a_st)
        gk_b = _contiguous_group_stride(kstr, b_sub, b_shape, b_st)
        gn_b = _contiguous_group_stride(ns, b_sub, b_shape, b_st)
        gm_o = _contiguous_group_stride(ms, out_sub, out_sh, out_st)
        gn_o = _contiguous_group_stride(ns, out_sub, out_sh, out_st)
        if gm_a is None or gk_a is None or gk_b is None or gn_b is None or gm_o is None or gn_o is None:
            return None
        (M, sam), (Ka, sak), (Kb, sbk), (N, sbn), (Mo, som), (No, son) = gm_a, gk_a, gk_b, gn_b, gm_o, gn_o
        if Ka != Kb or M != Mo or N != No or (son != 1 and N > 1):
            return None
        ep = epilogue or EpilogueSpec()
        return TensorContract(
            a_shape=tuple(int(x) for x in a_shape), b_shape=tuple(int(x) for x in b_shape), out_shape=out_sh,
            batch_dims=tuple(dm[c] for c in ba),
            batch_strides_a=tuple(a_st[a_sub.index(c)] if (c in a_sub and a_shape[a_sub.index(c)] > 1) else 0 for c in ba),
            batch_strides_b=tuple(b_st[b_sub.index(c)] if (c in b_sub and b_shape[b_sub.index(c)] > 1) else 0 for c in ba),
            batch_strides_o=tuple(out_st[out_sub.index(c)] for c in ba),
            M=M, N=N, K=Ka, stride_a_m=sam if M > 1 else Ka, stride_a_k=sak if Ka > 1 else 1,
            stride_b_k=sbk if Kb > 1 else 1, stride_b_n=sbn if N > 1 else Kb, stride_o_m=som if M > 1 else N, stride_o_n=son if N > 1 else 1,
            trans_a=(sam == 1 and sak != 1) if (M > 1 and Ka > 1) else False, trans_b=(sbk == 1 and sbn != 1) if (N > 1 and Kb > 1) else (sbk <= sbn),
            m_dims=tuple(dm[c] for c in ma) if ma else (1,), m_strides_a=tuple(a_st[a_sub.index(c)] for c in ma) if ma else (Ka,), m_strides_o=tuple(out_st[out_sub.index(c)] for c in ma) if ma else (N,),
            epilogue=ep, sym_upper_mirror=ep.sym_upper_mirror, accum_src=ep.accum_src, scale_a=ep.scale_a, scale_b=ep.scale_b, debias_scheme=ep.debias_scheme,
        )

    cands = [(b_ax, m_ax, n_ax, k_ax)] + [(b_ax + m_ax[:s], m_ax[s:], n_ax, k_ax) for s in range(1, len(m_ax))] + [(b_ax + n_ax[:s], m_ax, n_ax[s:], k_ax) for s in range(1, len(n_ax))]
    return next((r for args in cands if (r := _try(*args)) is not None), None)


def decompose_multi_einsum(equation: str, shapes: Sequence[tuple[int, ...]]) -> list[tuple[str, int, int]]:
    norm_in, out_sub = normalize_einsum_equation(equation, shapes)
    if len(norm_in) == 2:
        return [(f"{norm_in[0]},{norm_in[1]}->{out_sub}", 0, 1)]
    dm: dict[str, int] = {}
    for sub, sh in zip(norm_in, shapes):
        for c, d in zip(sub, sh):
            dm[c] = max(dm.get(c, 1), int(d))
    active, steps, next_id = list(enumerate(norm_in)), [], len(norm_in)
    while len(active) > 2:
        best = min(
            (
                (math.prod(dm[c] for c in all_ij), i, j, "".join(c for c in all_ij if c in (set(out_sub) | {x for k in range(len(active)) if k not in (i, j) for x in active[k][1]})))
                for i in range(len(active)) for j in range(i + 1, len(active))
                for all_ij in (list(dict.fromkeys(active[i][1] + active[j][1])),)
            ),
            key=lambda t: t[0],
        )
        _, i, j, inter = best
        (ia, sa), (ib, sb) = active[i], active[j]
        if inter and inter[-1] in sa and inter[-1] not in sb:
            ia, sa, ib, sb = ib, sb, ia, sa
        steps.append((f"{sa},{sb}->{inter}", ia, ib))
        active.pop(j)
        active.pop(i)
        active.append((next_id, inter))
        next_id += 1
    (ia, sa), (ib, sb) = active
    if out_sub and out_sub[-1] in sa and out_sub[-1] not in sb:
        ia, sa, ib, sb = ib, sb, ia, sa
    steps.append((f"{sa},{sb}->{out_sub}", ia, ib))
    return steps


# ============================================================================
# 3. Table-Driven FX Graph -> Factored MeshIRGraph Lifter
# ============================================================================


_FP32_DESC = CodecDescriptor(AtomId.FP32, ScaleFmt.NONE)
_FP16_DESC = CodecDescriptor(AtomId.FP16, ScaleFmt.NONE)
_FP8_DESC = CodecDescriptor(AtomId.FP8_E4M3, ScaleFmt.NONE)
_INT8_DESC = CodecDescriptor(AtomId.INT8_SYM, ScaleFmt.NONE)


def _default_codec_for_torch_dtype(dt: torch.dtype | None) -> tuple[CodecExpr, CodecDescriptor]:
    if dt == torch.float32:
        return ATOM_FP32, _FP32_DESC
    if dt == torch.float16:
        return ATOM_WIRE_BF16, _FP16_DESC
    if dt is not None and dt == getattr(torch, "float8_e4m3fn", None):
        return ATOM_FP8_E4M3, _FP8_DESC
    if dt == torch.int8:
        return ATOM_INT8, _INT8_DESC
    return ATOM_WIRE_BF16, _BF16_DESC


def _extract_codec_ortho_basis(cexpr: CodecExpr) -> OrthoBasis:
    cur: CodecExpr = cexpr.payload if isinstance(cexpr, WireCodecExpr) else cexpr
    unw = cur.unwrap_transforms()
    bases = list(unw.ortho_bases)
    core = unw.core
    if isinstance(core, BlockSplitSum):
        for st in core.strata:
            bases.extend(st.codec.unwrap_transforms().ortho_bases)
    elif isinstance(core, ResidualCode):
        bases.extend(core.base.unwrap_transforms().ortho_bases)
    elif isinstance(core, SubspaceSplitSum):
        bases.extend(core.complement.unwrap_transforms().ortho_bases)
    elif isinstance(core, SparseOutlierSplit):
        bases.extend(core.bulk.unwrap_transforms().ortho_bases)
    elif isinstance(core, KVCacheCodec):
        bases.extend(core.hot.unwrap_transforms().ortho_bases)
        bases.extend(core.cold.unwrap_transforms().ortho_bases)
    return next((b for b in bases if b == RAD_FWHT64_BASIS or b.is_hadamard), IDENTITY_BASIS)


def _sync_weight_value_codec(
    wv: Any,
    cexpr: CodecExpr,
    *,
    desc: CodecDescriptor | None = None,
    mixed_dom: MixedTensorDomain | None = None,
) -> None:
    wv.codec_expr = cexpr
    eff_desc = desc if desc is not None else lower_expr_to_descriptor(cexpr)
    if eff_desc is not None:
        wv.codec_descriptor = eff_desc
    basis = _extract_codec_ortho_basis(cexpr)
    wv.basis = basis
    wv.in_hadamard_basis = bool(basis.is_hadamard)
    if mixed_dom is not None:
        wv.mixed_domain = mixed_dom


@dataclass
class _LiftCtx:
    mg_dt: int
    dt: torch.dtype | None
    dev: torch.device | None
    shape: tuple[int, ...] | None
    numel: int
    region: int
    branch: int
    strided_views: dict[str, tuple[str, tuple[int, ...], tuple[int, ...] | None]]
    values: dict[str, IRValue]
    nodes: list[IRNode]


def _extract_fx_graph_and_weight_names(obj: Any) -> tuple[fx.Graph, set[str]]:
    if isinstance(obj, fx.Graph):
        return obj, set()
    if isinstance(obj, fx.GraphModule):
        return obj.graph, set(dict(obj.named_parameters()))
    if hasattr(obj, "graph_module"):
        sig = getattr(obj, "graph_signature", None)
        return obj.graph_module.graph, {s.arg.name for s in getattr(sig, "input_specs", ()) if s.kind in (InputKind.PARAMETER, InputKind.CONSTANT_TENSOR)}
    raise TypeError(f"Expected fx.Graph, fx.GraphModule, or ExportedProgram; got {type(obj).__name__}")


def _lift_add(n: fx.Node, c: _LiftCtx) -> bool:
    if n.kwargs.get("alpha", 1) != 1 or len(n.args) != 2:
        return False
    a0, a1 = n.args
    if not (isinstance(a0, fx.Node) and isinstance(a1, fx.Node)):
        return False
    s0, dt0, dev0, r0 = node_meta_info_sym(a0)
    _, dt1, dev1, r1 = node_meta_info_sym(a1)
    if s0 is None or not shapes_structurally_equal(r0, r1) or dt0 != dt1 or dev0 != dev1:
        return False
    c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, torch_to_mg_dtype(dt0), [a0.name, a1.name], [n.name], [c.numel, _a.MG_EW_ADD, 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "torch_dtype": dt0, "device": dev0, "shape": s0}))
    return True


def _lift_mul(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) != 2 or n.kwargs:
        return False
    r0, r1 = n.args
    c0, c1 = extract_const_float(r0), extract_const_float(r1)
    if isinstance(r0, fx.Node) and isinstance(r1, fx.Node):
        s0, dt0, dev0, raw0 = node_meta_info_sym(r0)
        s1, dt1, dev1, raw1 = node_meta_info_sym(r1)
        if s0 is None or s1 is None or dev0 != dev1:
            return False
        same, s1_sc, s0_sc = (shapes_structurally_equal(raw0, raw1) and dt0 == dt1), (all(d == 1 for d in s1) and dt1 in (torch.bfloat16, torch.float32)), (all(d == 1 for d in s0) and dt0 in (torch.bfloat16, torch.float32))
        if not (same or s1_sc or s0_sc):
            return False
        xn, sn = (r1, r0) if (s0_sc and not s1_sc) else (r0, r1)
        odt = c.dt or (dt1 if (s0_sc and not s1_sc) else dt0)
        c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, torch_to_mg_dtype(odt), [xn.name, sn.name], [n.name], [c.numel, _a.MG_EW_MUL, 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "torch_dtype": odt, "device": dev0, "shape": c.shape or s0, "is_scalar_broadcast": bool((s1_sc or s0_sc) and not same)}))
        return True
    tn: fx.Node | None = None
    cf: float | None = None
    if isinstance(r0, fx.Node) and c1 is not None:
        tn, cf = r0, c1
    elif isinstance(r1, fx.Node) and c0 is not None:
        tn, cf = r1, c0
    if tn is not None and cf is not None:
        st, dtt, devt, _ = node_meta_info_sym(tn)
        if st is None:
            return False
        c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, torch_to_mg_dtype(c.dt or dtt), [tn.name], [n.name], [0, _a.MG_EW_SCALE, 0, 0, 0, 0, 0, 0], [cf, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "torch_dtype": c.dt or dtt, "device": devt, "shape": st}))
        return True
    return False


def _lift_sub_or_rsub(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) < 2 or not isinstance(n.args[0], fx.Node):
        return False
    a, b, is_rsub = n.args[0], n.args[1], target_name(n.target).startswith("aten::rsub")
    if isinstance(b, fx.Node):
        c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, c.mg_dt, [b.name, a.name] if is_rsub else [a.name, b.name], [n.name], [c.numel, _a.MG_EW_SUB, 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name}))
        return True
    if (cf := extract_const_float(b)) is not None:
        c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, c.mg_dt, [a.name, None], [n.name], [c.numel, _a.MG_EW_RSUB_CONST if is_rsub else _a.MG_EW_ADD_CONST, 0, 0, 0, 0, 0, 0], [cf if is_rsub else -cf, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name}))
        return True
    return False


def _lift_unary_ew(ew_code: int) -> Callable[[fx.Node, _LiftCtx], bool]:
    def _fn(n: fx.Node, c: _LiftCtx) -> bool:
        if not n.args or not isinstance(n.args[0], fx.Node):
            return False
        c.nodes.append(IRNode(_a.MG_OP_ELEMENTWISE, c.mg_dt, [n.args[0].name, None], [n.name], [c.numel, ew_code, 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "torch_dtype": c.dt, "device": c.dev}))
        return True
    return _fn


def _lift_rms_norm(n: fx.Node, c: _LiftCtx) -> bool:
    if n.kwargs.get("variance_size") is not None or (is_exact_target(n, FUNCTIONAL_RMS_NORM_TARGETS) and len(n.args) >= 4 and n.args[3] is not None):
        return False
    if (parts := resolve_rms_norm_weight(n)) is None:
        return False
    x_a, w_a, eps = parts
    if w_a is None:
        return False
    x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_a)
    w_sh, w_dt, w_dev = node_meta_info(w_a)
    if x_sh is None or w_sh is None or not x_sh or x_sh[-1] is None or len(w_sh) != 1 or w_sh[0] != x_sh[-1] or x_dt != w_dt or x_dev != w_dev:
        return False
    c.nodes.append(IRNode(_a.MG_OP_RMS_NORM, torch_to_mg_dtype(x_dt), [x_a.name, None, w_a.name], [n.name], [leading_m_from_dims(x_sh), int(x_sh[-1]), 0, 0, 0, 0, 0, 0], [eps, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "torch_dtype": x_dt, "device": x_dev, "shape": x_sh}))
    return True


def _lift_linear(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) < 2 or not (isinstance(n.args[0], fx.Node) and isinstance(n.args[1], fx.Node)):
        return False
    if (len(n.args) >= 3 and n.args[2] is not None) or n.kwargs.get("bias") is not None:
        return False
    via_mm = not is_exact_target(n, FUNCTIONAL_LINEAR_TARGETS)
    w_a = extract_2d_transpose_source(n.args[1]) if via_mm else n.args[1]
    if w_a is None:
        return False
    x_sh, x_dt, x_dev, _ = node_meta_info_sym(n.args[0])
    w_sh, w_dt, w_dev = node_meta_info(w_a)
    if x_sh is None or w_sh is None or not x_sh or x_sh[-1] is None or len(w_sh) != 2 or x_sh[-1] != w_sh[1] or x_dt != w_dt or x_dev != w_dev:
        return False
    _, w_desc = _default_codec_for_torch_dtype(w_dt)
    c.nodes.append(IRNode(_a.MG_OP_LINEAR, torch_to_mg_dtype(x_dt), [n.args[0].name, w_a.name], [n.name], [leading_m_from_dims(x_sh), w_sh[0], w_sh[1], w_desc.pack_u32(), 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "torch_dtype": x_dt, "weight_dtype": w_dt, "device": x_dev, "via_mm_t": via_mm}))
    return True


def _lift_einsum(n: fx.Node, c: _LiftCtx) -> bool:
    if len(n.args) < 2 or not isinstance(n.args[0], str):
        return False
    eq, raw = n.args[0], n.args[1]
    raw_ops = list(raw) if isinstance(raw, (list, tuple)) else list(n.args[1:])
    op_nodes: list[fx.Node] = [x for x in raw_ops if isinstance(x, fx.Node)]
    if not op_nodes or len(op_nodes) != len(raw_ops):
        return False
    res: list[tuple[str, tuple[int, ...], tuple[int, ...] | None]] = []
    for on in op_nodes:
        if on.name in c.strided_views:
            res.append(c.strided_views[on.name])
        else:
            sh, _, _ = node_meta_info(on)
            if sh is None:
                return False
            res.append((on.name, sh, None))
    try:
        if len(res) == 1:
            b0, sh0, st0 = res[0]
            if (perm := desugar_unary_einsum_permute(eq, sh0)) is None:
                return False
            bst = st0 or row_major_strides(sh0)
            psh, pst = tuple(sh0[p] for p in perm), tuple(bst[p] for p in perm)
            c.strided_views[n.name] = (b0, psh, pst)
            if n.users and all(is_einsum_op(u) for u in n.users):
                return True
            c.nodes.append(IRNode(_a.MG_OP_TRANSPOSE, c.mg_dt, [b0], [n.name], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "torch_dtype": c.dt, "device": c.dev, "permute": perm, "strided_view_strides": pst}))
            return True
        steps = [(eq, 0, 1)] if len(res) == 2 else decompose_multi_einsum(eq, [x[1] for x in res])
    except ValueError:
        return False
    pool, eb = list(res), dtype_itemsize(c.mg_dt)
    new_vals: dict[str, IRValue] = {}
    new_nds: list[IRNode] = []
    def_expr, def_desc = _default_codec_for_torch_dtype(c.dt)
    for si, (beq, ia, ib) in enumerate(steps):
        try:
            cs = desugar_binary_einsum(beq, pool[ia][1], pool[ib][1], a_strides=pool[ia][2], b_strides=pool[ib][2])
        except ValueError:
            return False
        if cs is None:
            return False
        in_a_nm, in_b_nm = pool[ia][0], pool[ib][0]
        all_vals = {**c.values, **new_vals}
        eff_a_dom = cs.a_domain if cs.a_domain is not None else _vdomain(in_a_nm, all_vals, max(1, int(cs.K)), _vatom(in_a_nm, all_vals, c.mg_dt))
        eff_b_dom = cs.b_domain if cs.b_domain is not None else _vdomain(in_b_nm, all_vals, max(1, int(cs.K)), _vatom(in_b_nm, all_vals, c.mg_dt))
        cs = replace(cs, a_domain=eff_a_dom, b_domain=eff_b_dom)
        out_nm = n.name if si == len(steps) - 1 else f"{n.name}__ein{si}"
        if si < len(steps) - 1:
            new_vals[out_nm] = IRValue(out_nm, cs.out_shape, c.mg_dt, math.prod(cs.out_shape) * eb, buf_kind=_a.MG_BUF_TRANSIENT, domain=DataDomain.RESIDUAL_ACT, codec_expr=def_expr, codec_descriptor=def_desc)
        new_nds.append(IRNode(MG_OP_AIR_KERNEL, c.mg_dt, [in_a_nm, in_b_nm], [out_nm], [cs.M, cs.N, cs.K, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "torch_dtype": c.dt, "device": c.dev, "contract": cs}))
        pool.append((out_nm, cs.out_shape, None))
    c.values.update(new_vals)
    c.nodes.extend(new_nds)
    return True


def _lift_sdpa(n: fx.Node, c: _LiftCtx) -> bool:
    m = match_attention_pattern(n)
    if not (m and isinstance(m["q"], fx.Node) and isinstance(m["k"], fx.Node) and isinstance(m["v"], fx.Node)):
        return False
    q_sh, q_dt, q_dev, _ = node_meta_info_sym(m["q"])
    k_sh, _, _, _ = node_meta_info_sym(m["k"])
    hq = int(q_sh[-3]) if (q_sh and len(q_sh) >= 3 and q_sh[-3] is not None) else 1
    hkv = int(k_sh[-3]) if (k_sh and len(k_sh) >= 3 and k_sh[-3] is not None) else hq
    sq, sk, dh = (int(q_sh[-2]) if (q_sh and len(q_sh) >= 2 and q_sh[-2] is not None) else 0), (int(k_sh[-2]) if (k_sh and len(k_sh) >= 2 and k_sh[-2] is not None) else 0), (int(q_sh[-1]) if (q_sh and q_sh[-1] is not None) else 0)
    sc = extract_const_float(m["scale"]) or ((dh ** -0.5) if dh > 0 else 1.0)
    c.nodes.append(IRNode(MG_OP_AIR_KERNEL, torch_to_mg_dtype(q_dt) if q_dt is not None else c.mg_dt, [m["q"].name, m["k"].name, m["v"].name], [n.name], [hq, hkv, sq, sk, dh, int(bool(m["is_causal"])), 0, 0], [sc, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "device": q_dev or c.dev, "attention_kind": "sdpa", "is_causal": bool(m["is_causal"]), "scale": sc}))
    return True


def _lift_structural(kind: int, extra: Callable[[fx.Node], dict[str, Any]] | None = None) -> Callable[[fx.Node, _LiftCtx], bool]:
    def _fn(n: fx.Node, c: _LiftCtx) -> bool:
        inps: list[str | None] = []
        collect_fx_node_inputs(n.args, inps)
        collect_fx_node_inputs(n.kwargs, inps)
        c.nodes.append(IRNode(kind, c.mg_dt, inps, [n.name], [c.numel, 0, 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "torch_dtype": c.dt, "device": c.dev, **(extra(n) if extra else {})}))
        return True
    return _fn


def _lift_wcodec_linear(n: fx.Node, c: _LiftCtx, *, residual: bool = False) -> bool:
    if residual:
        x_a, wp, ws, wm, ur, vr = n.args[:6]
        cid, no, ki = _arg_int(n.args[6]), _arg_int(n.args[7]), _arg_int(n.args[8])
        softcap, dep = _arg_float(n.args[9]) if len(n.args) > 9 else 0.0, _arg_int(n.args[10]) if len(n.args) > 10 else _arg_int(n.kwargs.get("depth_idx", 0))
        if not (isinstance(x_a, fx.Node) and isinstance(wp, fx.Node) and isinstance(vr, fx.Node)):
            return False
        x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_a)
        vr_sh = node_meta_info(vr)[0]
        cd, rank = decode_codec_descriptor(cid, dep), (int(vr_sh[0]) if vr_sh else 0)
        be = cd.to_codec_expr()
        ce: CodecExpr = ResidualCode(be, ATOM_INT8, rank, no, ki, True) if rank > 0 else be
        inps = [x_a.name, wp.name, ws.name if isinstance(ws, fx.Node) else None, wm.name if isinstance(wm, fx.Node) else None, None, None, ur.name if isinstance(ur, fx.Node) else None, vr.name]
        b_dom = MixedTensorDomain.from_codec_expr(ce, max(1, ki))
        u, extra = [leading_m_from_dims(x_sh) if x_sh else 1, no, ki, cd.pack_u32(), 0, 0, 0, 0], {"codec_expr": ce, "weight_codec": ce, "b_domain": b_dom, "residual_rank": rank}
        if wp.name in c.values:
            _sync_weight_value_codec(c.values[wp.name], ce, desc=cd, mixed_dom=b_dom)
    else:
        x_a, wp, ws, wm = n.args[:4]
        cid, ecd, no, ki = _arg_int(n.args[4]), _arg_int(n.args[5]), _arg_int(n.args[6]), _arg_int(n.args[7])
        acc, softcap, dep = (n.args[8] if len(n.args) > 8 else None), (_arg_float(n.args[9]) if len(n.args) > 9 else 0.0), (_arg_int(n.args[10]) if len(n.args) > 10 else _arg_int(n.kwargs.get("depth_idx", 0)))
        if not (isinstance(x_a, fx.Node) and isinstance(wp, fx.Node)):
            return False
        x_sh, x_dt, x_dev, _ = node_meta_info_sym(x_a)
        cd = decode_codec_descriptor(cid, dep)
        ce_w = cd.to_codec_expr()
        b_dom = MixedTensorDomain.from_codec_expr(ce_w, max(1, ki))
        inps = [x_a.name, wp.name, ws.name if isinstance(ws, fx.Node) else None, wm.name if isinstance(wm, fx.Node) else None, acc.name if isinstance(acc, fx.Node) else None]
        u, extra = [leading_m_from_dims(x_sh) if x_sh else 1, no, ki, cd.pack_u32(), ecd, int(isinstance(acc, fx.Node)), 0, 0], {"codec_expr": ce_w, "weight_codec": ce_w, "b_domain": b_dom}
        if wp.name in c.values:
            _sync_weight_value_codec(c.values[wp.name], ce_w, desc=cd, mixed_dom=b_dom)
    c.nodes.append(IRNode(_a.MG_OP_WCODEC_LINEAR, torch_to_mg_dtype(x_dt), inps, [n.name], u, [softcap, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "codec_desc": cd, "codec_descriptor": cd, "codec": cd.label(), "antithetic_depth_idx": dep & 63, "device": x_dev, **extra}))
    return True


def _lift_recurrent_carry(n: fx.Node, c: _LiftCtx) -> bool:
    hb, u_a = n.args[0], n.args[3]
    if not (isinstance(hb, fx.Node) and isinstance(u_a, fx.Node)):
        return False
    dec, omd = (n.args[4] if len(n.args) > 4 else n.kwargs.get("decay")), (bool(n.args[5]) if len(n.args) > 5 else bool(n.kwargs.get("one_minus_decay", False)))
    hb_sh, _, hb_dev, _ = node_meta_info_sym(hb)
    inps = [hb.name, n.args[1].name if len(n.args) > 1 and isinstance(n.args[1], fx.Node) else None, n.args[2].name if len(n.args) > 2 and isinstance(n.args[2], fx.Node) else None, u_a.name, dec.name if isinstance(dec, fx.Node) else None]
    c.nodes.append(IRNode(_a.MG_OP_RECURRENT_CARRY_STEP, _a.MG_DTYPE_BF16, inps, [n.name], [leading_m_from_dims(hb_sh) if hb_sh else 1, int(hb_sh[-1]) if (hb_sh and hb_sh[-1] is not None) else 0, 4 if omd else 0, 0, 0, 0, 0, 0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "device": hb_dev, "one_minus_decay": omd}))
    return True


def _lift_draft_gqa(kind: int) -> Callable[[fx.Node, _LiftCtx], bool]:
    qi, ki, cii, sci, blki, mmi, sbi = {MG_OP_DRAFT_GATHER_GQA_FWD: (0, 3, 5, 8, 9, 10, 11), MG_OP_DRAFT_GATHER_GQA_BWD: (1, 6, 8, 11, 12, 13, 14), MG_OP_DRAFT_GATHER_GQA_BWD_CTX: (1, 4, 6, 9, 10, 11, 12)}[kind]

    def _fn(n: fx.Node, c: _LiftCtx) -> bool:
        inps: list[str | None] = []
        collect_fx_node_inputs(n.args, inps)
        collect_fx_node_inputs(n.kwargs, inps)

        def _an(i: int) -> fx.Node | None:
            arg = n.args[i] if len(n.args) > i else None
            return arg if isinstance(arg, fx.Node) else None

        qn, kn, cin = _an(qi), _an(ki), _an(cii)
        q_sh, q_dt, q_dev = node_meta_info(qn) if qn is not None else (None, None, None)
        k_sh = node_meta_info(kn)[0] if kn is not None else None
        ci_sh = node_meta_info(cin)[0] if cin is not None else None
        nb, kctx = (int(ci_sh[0]), int(ci_sh[1])) if (ci_sh and len(ci_sh) >= 2) else (1, 0)
        hq, d = (int(q_sh[1]), int(q_sh[2])) if (q_sh and len(q_sh) >= 3) else (0, 0)
        hkv = int(k_sh[1]) if (k_sh and len(k_sh) >= 3) else hq
        sc = extract_const_float(n.args[sci] if len(n.args) > sci else n.kwargs.get("scale")) or ((d ** -0.5) if d > 0 else 1.0)
        blk_r = n.args[blki] if len(n.args) > blki else n.kwargs.get("block_size")
        blk = int(blk_r) if isinstance(blk_r, int) and blk_r > 0 else ((int(q_sh[0]) // nb) if (q_sh and len(q_sh) >= 3 and nb > 0) else 1)
        mm_raw = n.args[mmi] if len(n.args) > mmi else n.kwargs.get("mask_mode", 0)
        mm = parse_draft_mask_mode(mm_raw if isinstance(mm_raw, (int, str)) or mm_raw is None else str(mm_raw))
        sb = int(sb_r) if isinstance(sb_r := (n.args[sbi] if len(n.args) > sbi else n.kwargs.get("sub_block_size", 1)), int) else 1
        est = estimate_draft_gqa_fwd_scratch_bytes if kind == MG_OP_DRAFT_GATHER_GQA_FWD else estimate_draft_gqa_bwd_scratch_bytes
        scr = est(nb, hkv, (hq // hkv) if (hq > 0 and hkv > 0) else 1, blk, kctx, d) if (d > 0 and hkv > 0) else 256
        attrs = {"fx_node": n.name, "device": q_dev or c.dev, "scratch_bytes": scr, "mask_mode": mm, "sub_block_size": sb, **({"need_ctx_grad": kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX} if kind != MG_OP_DRAFT_GATHER_GQA_FWD else {})}
        c.nodes.append(IRNode(kind, torch_to_mg_dtype(q_dt) if q_dt is not None else c.mg_dt, inps, [n.name], [nb, blk, hq, hkv, d, kctx, mm, sb], [sc, 0.0, float(kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX), 0.0], region_id=c.region, branch_id=c.branch, attrs=attrs))
        return True
    return _fn


def _lift_opt_or_ce(kind: int) -> Callable[[fx.Node, _LiftCtx], bool]:
    def _fn(n: fx.Node, c: _LiftCtx) -> bool:
        inps: list[str | None] = []
        collect_fx_node_inputs(n.args, inps)
        collect_fx_node_inputs(n.kwargs, inps)
        p_sh, p_dt, p_dev = node_meta_info(n.args[0]) if (n.args and isinstance(n.args[0], fx.Node)) else (None, None, None)
        dtm = torch_to_mg_dtype(p_dt) if p_dt is not None else c.mg_dt
        if kind == MG_OP_LM_HEAD_TOPK_CE_BWD:
            w_sh = node_meta_info(n.args[1])[0] if len(n.args) > 1 and isinstance(n.args[1], fx.Node) else None
            t_sh = node_meta_info(n.args[2])[0] if len(n.args) > 2 and isinstance(n.args[2], fx.Node) else None
            ni, di = ((math.prod(p_sh[:-1]) if len(p_sh) > 1 else 1), int(p_sh[-1])) if p_sh else (0, 0)
            vi, ki = (int(w_sh[0]) if w_sh and len(w_sh) >= 2 else 0), (int(t_sh[-1]) if t_sh else 0)
            sc = extract_const_float(n.args[5] if len(n.args) > 5 else n.kwargs.get("softcap", 30.0)) or 30.0
            c.nodes.append(IRNode(kind, dtm, inps, [n.name], [ni, di, vi, ki, 0, 0, 0, 0], [sc, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "device": p_dev or c.dev, "scratch_bytes": estimate_lm_head_topk_ce_scratch_bytes(ni, di, vi) if min(ni, di, vi) > 0 else 256, "softcap": sc}))
        elif kind == MG_OP_OPT_ADAMW:
            lr = extract_const_float(n.args[6] if len(n.args) > 6 else n.kwargs.get("lr", 1e-4)) or 1e-4
            c.nodes.append(IRNode(kind, dtm, inps, [n.name], [int(math.prod(p_sh)) if p_sh else 0, 0, 0, 0, 0, 0, 0, 0], [lr, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "device": p_dev or c.dev, "scratch_bytes": 0, "lr": lr}))
        else:
            r, cl = (int(p_sh[0]), int(p_sh[1])) if p_sh and len(p_sh) >= 2 else (0, 0)
            lr = extract_const_float(n.args[4] if len(n.args) > 4 else n.kwargs.get("lr", 0.02)) or 0.02
            st = int(n.args[7]) if len(n.args) > 7 and isinstance(n.args[7], int) else _arg_int(n.kwargs.get("steps", 3))
            c.nodes.append(IRNode(kind, dtm, inps, [n.name], [r, cl, st, 0, 0, 0, 0, 0], [lr, 0.0, 0.0, 0.0], region_id=c.region, branch_id=c.branch, attrs={"fx_node": n.name, "device": p_dev or c.dev, "scratch_bytes": estimate_muon_ns_scratch_bytes(r, cl) if min(r, cl) > 0 else 0, "lr": lr, "steps": st}))
        return True
    return _fn


_EXACT_LIFTERS: dict[str, Callable[[fx.Node, _LiftCtx], bool]] = {
    **{k: _lift_add for k in FUNCTIONAL_ADD_TARGETS},
    **{k: _lift_mul for k in FUNCTIONAL_MUL_TARGETS},
    **{k: _lift_rms_norm for k in FUNCTIONAL_RMS_NORM_TARGETS},
    **{k: _lift_linear for k in (FUNCTIONAL_LINEAR_TARGETS | FUNCTIONAL_MM_TARGETS)},
    **{k: _lift_draft_gqa(MG_OP_DRAFT_GATHER_GQA_FWD) for k in DRAFT_GATHER_GQA_FWD_TARGETS},
    **{k: _lift_draft_gqa(MG_OP_DRAFT_GATHER_GQA_BWD) for k in DRAFT_GATHER_GQA_BWD_TARGETS},
    **{k: _lift_draft_gqa(MG_OP_DRAFT_GATHER_GQA_BWD_CTX) for k in DRAFT_GATHER_GQA_BWD_CTX_TARGETS},
    **{k: _lift_opt_or_ce(MG_OP_LM_HEAD_TOPK_CE_BWD) for k in LM_HEAD_TOPK_CE_BWD_TARGETS},
    **{k: _lift_opt_or_ce(MG_OP_OPT_ADAMW) for k in OPT_ADAMW_TARGETS},
    **{k: _lift_opt_or_ce(MG_OP_OPT_MUON_NS) for k in OPT_MUON_NS_TARGETS},
    "mesh::recurrent_carry_step": _lift_recurrent_carry, "mesh::recurrent_carry_step.default": _lift_recurrent_carry,
    "mesh::residual_codec_linear": lambda n, c: _lift_wcodec_linear(n, c, residual=True),
    "mesh::residual_codec_linear.default": lambda n, c: _lift_wcodec_linear(n, c, residual=True),
    "mesh::wcodec_linear": _lift_wcodec_linear, "mesh::wcodec_linear.default": _lift_wcodec_linear,
}

_PREFIX_LIFTERS: tuple[tuple[str, Callable[[fx.Node, _LiftCtx], bool]], ...] = (
    ("aten::rms_norm", _lift_rms_norm), ("aten::sub", _lift_sub_or_rsub), ("aten::rsub", _lift_sub_or_rsub),
    ("aten::silu", _lift_unary_ew(_a.MG_EW_SILU)), ("aten::gelu", _lift_unary_ew(_a.MG_EW_GELU)),
    ("aten::relu", _lift_unary_ew(_a.MG_EW_RELU)), ("aten::tanh", _lift_unary_ew(_a.MG_EW_TANH)),
    ("aten::sigmoid", _lift_unary_ew(_a.MG_EW_SIGMOID)), ("aten::scaled_dot_product_attention", _lift_sdpa),
    ("mesh::head_norm_rope_kv", _lift_structural(_a.MG_OP_HEAD_NORM_ROPE)),
    ("mesh::kv_sdpa_decode", _lift_structural(_a.MG_OP_KV_SDPA_DECODE)),
    ("mesh::allreduce", _lift_structural(_a.MG_OP_ALLREDUCE, lambda _: {"collective": True})),
    ("aten::embedding", _lift_structural(_a.MG_OP_EMBEDDING)),
    ("aten::index_select", _lift_structural(_a.MG_OP_GATHER_ROWS)),
    ("aten::cat", _lift_structural(_a.MG_OP_CONCAT, lambda n: {"dim": int(n.args[1]) if len(n.args) > 1 and isinstance(n.args[1], int) else 0})),
    ("aten::transpose", _lift_structural(_a.MG_OP_TRANSPOSE)),
    ("aten::permute", _lift_structural(_a.MG_OP_TRANSPOSE, lambda n: {"permute": tuple(n.args[1]) if len(n.args) > 1 and isinstance(n.args[1], (list, tuple)) else ()})),
    ("aten::zeros", _lift_structural(_a.MG_OP_ZERO_F32)), ("aten::zeros_like", _lift_structural(_a.MG_OP_ZERO_F32)),
)


def lift_fx_to_mesh_ir(
    graph: fx.Graph | fx.GraphModule | Any, *, opaque_op_kind: int = FX_OP_OPAQUE_USE,
    fuse_gated_ffn: bool = False, desugar_einsum: bool = True,
) -> tuple[MeshIRGraph, dict[str, fx.Node]]:
    """Pure table-driven FX/ATen/einsum -> factored ``MeshIRGraph`` lifter."""
    fx_graph, sig_weights = _extract_fx_graph_and_weight_names(graph)
    values: dict[str, IRValue] = {}
    nodes: list[IRNode] = []
    fx_map: dict[str, fx.Node] = {}
    strided_views: dict[str, tuple[str, tuple[int, ...], tuple[int, ...] | None]] = {}
    consumed: set[fx.Node] = set()
    gated_by_mul: dict[fx.Node, tuple[fx.Node, fx.Node, fx.Node, int]] = {}
    if fuse_gated_ffn:
        for fn in fx_graph.nodes:
            if (m := match_gated_ffn_pattern(fn)) is not None and all(len(x.users) == 1 for x in m[4:]):
                gated_by_mul[fn] = m[:4]
                consumed.update(m[4:])
    for fn in fx_graph.nodes:
        fx_map[fn.name] = fn
        if fn in consumed:
            continue
        shape, dt, dev = node_meta_info(fn)
        mg_dt, nbytes, reg, br = torch_to_mg_dtype(dt), shape_nbytes(shape, dt), int(fn.meta.get("region_id", 0)), int(fn.meta.get("branch_id", 0))
        def_expr, def_desc = _default_codec_for_torch_dtype(dt)
        if fn.op in ("placeholder", "get_attr"):
            is_w = fn.op == "get_attr" or fn.name in sig_weights or "weight" in fn.name
            values[fn.name] = IRValue(fn.name, shape or (), mg_dt, nbytes, buf_kind=_a.MG_BUF_WEIGHT if is_w else _a.MG_BUF_ARENA, is_persistent=True, domain=DataDomain.WEIGHT if is_w else DataDomain.RESIDUAL_ACT, codec_expr=def_expr, codec_descriptor=def_desc)
            continue
        if fn.op == "output":
            esc: list[str | None] = []
            collect_fx_node_inputs(fn.args, esc)
            for nm in esc:
                if nm is not None and nm in values:
                    values[nm].is_persistent = True
            nodes.append(IRNode(opaque_op_kind, _a.MG_DTYPE_U32, esc, [], region_id=reg, branch_id=br, attrs={"fx_node": fn.name, "is_graph_output": True}))
            continue
        values[fn.name] = IRValue(fn.name, shape or (), mg_dt, nbytes, buf_kind=_a.MG_BUF_TRANSIENT, domain=DataDomain.RESIDUAL_ACT, codec_expr=def_expr, codec_descriptor=def_desc)
        if fn in gated_by_mul:
            gx, gw, uw, ak = gated_by_mul[fn]
            x_sh, x_dt, x_dev, _ = node_meta_info_sym(gx)
            w_sh = node_meta_info(gw)[0]
            scr = f"{fn.name}__up_scr"
            values[scr] = IRValue(scr, shape or (), mg_dt, nbytes, buf_kind=_a.MG_BUF_TRANSIENT, domain=DataDomain.RESIDUAL_ACT, codec_expr=def_expr, codec_descriptor=def_desc)
            nodes.append(IRNode(_a.MG_OP_GATE_UP_ACT, torch_to_mg_dtype(x_dt) if x_dt is not None else mg_dt, [gx.name, gw.name, uw.name], [fn.name, scr], [leading_m_from_dims(x_sh) if x_sh else 1, int(w_sh[0]) if (w_sh and len(w_sh) == 2) else (int(shape[-1]) if shape else 0), int(w_sh[1]) if (w_sh and len(w_sh) == 2) else (int(x_sh[-1]) if (x_sh and x_sh[-1] is not None) else 0), ak, 0, 0, 0, 0], region_id=reg, branch_id=br, attrs={"fx_node": fn.name, "torch_dtype": dt or x_dt, "device": x_dev or dev, "act_kind": "silu" if ak == 1 else "gelu"}))
            continue
        ctx = _LiftCtx(mg_dt, dt, dev, shape, math.prod(shape) if shape else 0, reg, br, strided_views, values, nodes)
        tname = target_name(fn.target) if fn.op == "call_function" else ""
        matched = False
        if fn.op == "call_function":
            if desugar_einsum and is_einsum_op(fn):
                matched = _lift_einsum(fn, ctx)
            elif (handler := _EXACT_LIFTERS.get(tname)) is not None:
                matched = handler(fn, ctx)
            else:
                for pfx, ph in _PREFIX_LIFTERS:
                    if tname == pfx or tname.startswith(pfx + "."):
                        matched = ph(fn, ctx)
                        break
        if not matched:
            inps: list[str | None] = []
            collect_fx_node_inputs(fn.args, inps)
            collect_fx_node_inputs(fn.kwargs, inps)
            nodes.append(IRNode(opaque_op_kind, mg_dt, inps, [fn.name], region_id=reg, branch_id=br, attrs={"fx_node": fn.name, **({"op_name": tname} if tname else {})}))
    return MeshIRGraph(nodes=nodes, values=values), fx_map


def lower_fx_to_mesh_ir(
    program_or_graph: fx.Graph | fx.GraphModule | Any, *, world_size: int = 1, rank: int = 0,
    hardware: str = "m5_ultra", node_arch: Any = None, enable_ir_passes: bool = True,
    enable_auto_residual_carry: bool = False, min_snr_db: float = 28.0,
    fuse_gated_ffn: bool = False, desugar_einsum: bool = True, opaque_op_kind: int = FX_OP_OPAQUE_USE,
) -> MeshIRGraph:
    ir_graph, _ = lift_fx_to_mesh_ir(program_or_graph, opaque_op_kind=opaque_op_kind, fuse_gated_ffn=fuse_gated_ffn, desugar_einsum=desugar_einsum)
    ir_graph.metadata["node_arch"] = resolve_node_arch_safe(node_arch, hardware)
    if enable_ir_passes:
        ir_graph = run_numerics_ir_pipeline(ir_graph, tp_size=max(1, int(world_size)), tp_rank=int(rank), min_snr_db=min_snr_db, enable_auto_residual_carry=enable_auto_residual_carry)
    return ir_graph


# ============================================================================
# 4. Hardware-Free TileGraph & MeshIRGraph -> TileGraph Lifter
# ============================================================================


@dataclass(frozen=True)
class TileGraphNode:
    node_id: str
    op_family: str
    tile_program: TileMonoidProgram | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    orig_ir_node: Any = None
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TileGraph:
    nodes: tuple[TileGraphNode, ...]
    value_shapes: dict[str, tuple[int, ...]]
    value_dtypes: dict[str, int]
    weights: frozenset[str]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    lifted_count: int
    fallback_count: int
    solver_ledger: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


_EW_SUB_TO_OP = {
    _a.MG_EW_ADD: "add", _a.MG_EW_MUL: "mul", _a.MG_EW_SCALE: "scale", _a.MG_EW_ADD_SCALE: "add_scale",
    _a.MG_EW_GELU: "gelu", _a.MG_EW_SILU: "silu", _a.MG_EW_RELU: "relu", _a.MG_EW_COPY: "cast",
    _a.MG_EW_MUL_SLICE: "mul", _a.MG_EW_RES_SCALE: "scale", _a.MG_EW_TANH: "tanh", _a.MG_EW_SOFTCAP: "softcap",
    _a.MG_EW_SIGMOID: "sigmoid", _a.MG_EW_SUB: "sub", _a.MG_EW_ADD_CONST: "add", _a.MG_EW_RSUB_CONST: "sub",
    16: "cast", 17: "cast",
}
_POINTWISE_OPS = frozenset({"add", "sub", "mul", "silu", "gelu", "swiglu", "geglu", "relu", "scale", "cast", "sigmoid", "tanh", "softcap", "add_scale", "res_scale"})
_TRANSFER_ALIASES = {"all_reduce": "all_reduce", "allreduce": "all_reduce", "reduce_scatter": "reduce_scatter", "ep_combine": "reduce_scatter", "all_gather": "all_gather", "all_to_all": "all_to_all", "ep_dispatch": "all_to_all", "p2p": "p2p", "send": "p2p", "recv": "p2p"}
_MG_WIRE_NAMES = {_a.MG_WIRE_BF16: "bf16", _a.MG_WIRE_F32: "bf16", _a.MG_WIRE_GATHER: "bf16", _a.MG_WIRE_HAD8: "had8", _a.MG_WIRE_HAD8_GATHER: "had8", _a.MG_WIRE_AUTO: "had6_pk", _a.MG_WIRE_HAD6_PK: "had6_pk"}
_WIRE_ALIASES = {"had6_pk": "had6_pk", "had_int6_pk": "had6_pk", "had6": "had6_pk", "had_int6_wire_v1": "had6_pk", "had_int8": "had8", "had8": "had8", "had8_gather": "had8", "had_int8_wire_v1": "had8", "nvfp4_pk": "nvfp4_pk", "nvfp4": "nvfp4_pk", "fp4": "nvfp4_pk", "bf16": "bf16", "fp16": "bf16", "f16": "bf16"}
_INDIRECT_KEYS = ("indirect_grid_edge", "indirect_offset_bytes", "indirect_max_grid", "predicate_edge", "ragged_offsets_edge")
_CODEC_SOLVER_TAG_KEYS = ("weight_codec", "kv_codec", "wire_codec_expr", "wire_codec", "codec_expr", "b_domain", "direct_ring_publish", "skip_fwht", "act_codomain", "solver_plan", "selected_plan")


def _nu(node: Any, i: int, d: int = 0) -> int:
    u = getattr(node, "u", ())
    return int(u[i]) if i < len(u) else d


def _nf(node: Any, i: int, d: float = 0.0) -> float:
    f = getattr(node, "f", ())
    return float(f[i]) if i < len(f) else d


def _vsh(nm: str | None, vals: Mapping[str, Any]) -> tuple[int, ...]:
    sh = getattr(vals.get(nm), "shape", ()) if nm else ()
    return tuple(int(x) for x in sh) if sh else ()


def _vatom(nm: str | None, vals: Mapping[str, Any], dt: int) -> TensorAtom:
    if nm and nm in vals:
        if isinstance(pa := getattr(getattr(vals[nm], "mixed_domain", None), "primary_atom", None), TensorAtom):
            return pa
        dt = int(getattr(vals[nm], "mg_dtype", dt))
    return TensorAtom.FP32 if int(dt) == _a.MG_DTYPE_F32 else TensorAtom.BF16


def _is_non_trivial_codec_expr(expr: Any) -> bool:
    if not isinstance(expr, CodecExpr):
        return False
    return not (isinstance(expr, CodecAtom) and expr.kind in (AtomKind.BF16, AtomKind.FP32))


def _vdomain(nm: str | None, vals: Mapping[str, Any], k_extent: int, fallback_atom: TensorAtom) -> MixedTensorDomain:
    k_eff = max(1, int(k_extent))
    if nm and nm in vals:
        v = vals[nm]
        if isinstance(md := getattr(v, "mixed_domain", None), MixedTensorDomain):
            return md
        if _is_non_trivial_codec_expr(ce := getattr(v, "codec_expr", None)):
            return MixedTensorDomain.from_codec_expr(ce, k_eff)
        basis = "fwht64" if bool(getattr(v, "in_hadamard_basis", False)) else "id"
        return MixedTensorDomain.uniform(k_eff, _vatom(nm, vals, _a.MG_DTYPE_F32 if fallback_atom == TensorAtom.FP32 else _a.MG_DTYPE_BF16), basis=basis)
    return MixedTensorDomain.uniform(k_eff, fallback_atom)


def _resolve_weight_codec(attrs: Mapping[str, Any], in1: str | None, vals: Mapping[str, Any]) -> Any:
    if (wc := attrs.get("weight_codec", attrs.get("codec_expr"))) is not None:
        return wc
    if in1 and in1 in vals and _is_non_trivial_codec_expr(ce := getattr(vals[in1], "codec_expr", None)):
        return ce
    return None


def _resolve_kv_codec(attrs: Mapping[str, Any], in1: str | None, in2: str | None, vals: Mapping[str, Any]) -> Any:
    if (kvc := attrs.get("kv_codec")) is not None:
        return kvc
    for nm in (in1, in2):
        if nm and nm in vals and _is_non_trivial_codec_expr(ce := getattr(vals[nm], "codec_expr", None)):
            return ce
    return None


def _resolve_b_domain(attrs: Mapping[str, Any], in1: str | None, vals: Mapping[str, Any], k_extent: int, weight_codec: Any) -> MixedTensorDomain:
    if isinstance(bd := attrs.get("b_domain"), MixedTensorDomain):
        return bd
    if in1 and in1 in vals and isinstance(md := getattr(vals[in1], "mixed_domain", None), MixedTensorDomain):
        return md
    if isinstance(weight_codec, CodecExpr):
        return MixedTensorDomain.from_codec_expr(weight_codec, max(1, int(k_extent)))
    return _vdomain(in1, vals, k_extent, TensorAtom.BF16)


def _mk_contract(
    m: int, n: int, k: int, *, batch: int = 1, in_a: TensorAtom = TensorAtom.BF16,
    act: str = "", softcap: float = 0.0,
    a_domain: MixedTensorDomain | None = None, b_domain: MixedTensorDomain | None = None,
) -> TensorContract:
    B, M, N, K = max(1, int(batch)), max(1, int(m)), max(1, int(n)), max(1, int(k))
    eff_a = a_domain if a_domain is not None else MixedTensorDomain.uniform(K, in_a)
    eff_b = b_domain if b_domain is not None else MixedTensorDomain.uniform(K, TensorAtom.BF16)
    return TensorContract(
        a_shape=(B, M, K) if B > 1 else (M, K), b_shape=(B, N, K) if B > 1 else (N, K), out_shape=(B, M, N) if B > 1 else (M, N),
        batch_dims=(B,) if B > 1 else (), batch_strides_a=(M * K,) if B > 1 else (), batch_strides_b=(N * K,) if B > 1 else (), batch_strides_o=(M * N,) if B > 1 else (),
        M=M, N=N, K=K, stride_a_m=K, stride_a_k=1, stride_b_k=1, stride_b_n=K, stride_o_m=N, stride_o_n=1,
        trans_a=False, trans_b=True, epilogue=EpilogueSpec(act=act, softcap=float(softcap)),
        a_domain=eff_a, b_domain=eff_b,
        compute_atom=TensorAtom.BF16 if in_a == TensorAtom.FP32 else in_a,
    )


def _mk_softmax(
    tb: int, ql: int, kvl: int, dk: int, dv: int, *,
    scale: float = 0.0, causal: bool = True, softcap: float = 0.0, win: int = 0,
    save_lse: bool = False,
    q_domain: MixedTensorDomain | None = None,
    k_domain: MixedTensorDomain | None = None,
    v_domain: MixedTensorDomain | None = None,
) -> StreamingSoftmaxContract:
    B, Q, KV, Dk, Dv = max(1, int(tb)), max(1, int(ql)), max(1, int(kvl)), max(1, int(dk)), max(1, int(dv))
    return StreamingSoftmaxContract(
        batch_dims=(B,), batch_strides_q=(Q * Dk,), batch_strides_k=(KV * Dk,), batch_strides_v=(KV * Dv,), batch_strides_o=(Q * Dv,),
        Q_len=Q, KV_len=KV, D_k=Dk, D_v=Dv, stride_q_m=Dk, stride_q_d=1, stride_k_l=Dk, stride_k_d=1, stride_v_l=Dv, stride_v_d=1, stride_o_m=Dv, stride_o_d=1,
        scale=float(scale) if float(scale) > 0.0 else (1.0 / math.sqrt(float(Dk))), softcap=float(softcap), causal=bool(causal), window_size=max(0, int(win)),
        save_lse=bool(save_lse), q_domain=q_domain, k_domain=k_domain, v_domain=v_domain,
    )


_PRESERVED_TILE_META_KEYS: tuple[str, ...] = (
    "tile_plan",
    "coded_in_rep",
    "coded_weight_rep",
    "coded_out_rep",
    "unfolded_diag",
    "residual_rank",
    "egraph_shared_gauge_group",
    "kv_view_mode",
    "crossing_plan",
    "comm_cut_left",
    "comm_cut_right",
)


def _preserve_node_annotations(prog: TileMonoidProgram, attrs: Mapping[str, Any]) -> TileMonoidProgram:
    upd: dict[str, Any] = {}
    if prog.indirect_domain is None and isinstance(ind := attrs.get("indirect_domain"), IndirectTileDomain):
        upd["indirect_domain"] = ind
    if prog.collective_spec is None and isinstance(cspec := attrs.get("collective_spec"), ClusterCollectiveSpec):
        upd["collective_spec"] = cspec
    if prog.dual_view_kv is None and isinstance(dv := attrs.get("dual_view_kv", attrs.get("dual_view_morphism")), DualViewPayloadMorphism):
        upd["dual_view_kv"] = dv
    existing_keys = {k for k, _ in prog.metadata}
    extra_meta: list[tuple[str, Any]] = []
    for k in _PRESERVED_TILE_META_KEYS:
        if k not in existing_keys and k in attrs and attrs[k] is not None:
            extra_meta.append((k, attrs[k]))
    if extra_meta:
        upd["metadata"] = prog.metadata + tuple(extra_meta)
    return replace(prog, **upd) if upd else prog


def _lift_transfer_tile(node: Any, attrs: Mapping[str, Any], vals: Mapping[str, Any], kind: int, dt: int, in0: str | None, out0: str | None, oka: str) -> TileMonoidProgram:
    raw_ck = attrs.get("collective_kind") or (attrs.get("collective") if isinstance(attrs.get("collective"), str) else None) or (attrs.get("transfer_edge") if isinstance(attrs.get("transfer_edge"), str) else None) or oka
    ck = _TRANSFER_ALIASES.get(str(raw_ck or "").strip().lower(), "") or ("all_reduce" if kind in (_a.MG_OP_ALLREDUCE, _a.MG_OP_CROSSING_SUM_NORM, _a.MG_OP_ROUTER_SUBSPACE_ALLREDUCE) else ("all_to_all" if kind == _a.MG_OP_EP_RDMA_DISPATCH else ("reduce_scatter" if kind == _a.MG_OP_EP_RDMA_COMBINE else "p2p")))
    rwc = attrs.get("wire_codec", attrs.get("wire_mode"))
    raw_wce = attrs.get("wire_codec_expr")
    if not isinstance(raw_wce, CodecExpr) and isinstance(rwc, CodecExpr):
        raw_wce = rwc
    explicit_wc = isinstance(raw_wce, CodecExpr) or (isinstance(rwc, int) and not isinstance(rwc, bool)) or (isinstance(rwc, str) and bool(rwc.strip()))
    if isinstance(raw_wce, CodecExpr):
        wc, bt, _, _ = project_wire_codec_expr(raw_wce)
        wce: CodecExpr = raw_wce
    elif explicit_wc:
        wc = _MG_WIRE_NAMES.get(rwc, "bf16") if (isinstance(rwc, int) and not isinstance(rwc, bool)) else _WIRE_ALIASES.get(rwc.strip().lower(), rwc.strip().lower())
        bt = "fwht64" if "had" in wc else "id"
        wce = infer_wire_codec_expr(wc, -1.0, bt)
    else:
        wc, bt, wce = "bf16", "id", ATOM_WIRE_BF16
    ws = max(1, int(attrs.get("world_size", attrs.get("tp_size", 2 if kind in (_a.MG_OP_ALLREDUCE, _a.MG_OP_ROUTER_SUBSPACE_ALLREDUCE, _a.MG_OP_EP_RDMA_DISPATCH, _a.MG_OP_EP_RDMA_COMBINE) else 1)) or 1))
    is_red = ck in ("all_reduce", "reduce_scatter")
    sh = _vsh(in0, vals) or _vsh(out0, vals)
    R, C = max(1, (math.prod(sh[:-1]) if len(sh) >= 2 else (_nu(node, 1) or _nu(node, 0) or 1))), max(1, (sh[-1] if sh else (_nu(node, 2) or _nu(node, 1) or 1)))
    ia, oa = _vatom(in0, vals, dt), (TensorAtom.FP32 if int(dt) == _a.MG_DTYPE_F32 else TensorAtom.BF16)
    tX = TensorType("X", (1, R, C), MixedTensorDomain.uniform(C, ia, basis=bt), LayoutMorphism((1, R, C), (R * C, C, 1), 4 if ia == TensorAtom.FP32 else 2))
    tO = TensorType("Y", (1, R, C), MixedTensorDomain.uniform(C, oa, basis=bt), LayoutMorphism((1, R, C), (R * C, C, 1), 4 if oa == TensorAtom.FP32 else 2))
    eff_coll = getattr(getattr(node, "effects", None), "collective", None)
    cspec_node = getattr(node, "crossing_spec", None)
    meta_list: list[tuple[str, Any]] = [
        ("op_family", "transfer"),
        ("collective_kind", ck),
        ("world_size", ws),
        ("is_linear_homomorphic", (str(attrs.get("monoid_kind", attrs.get("monoid", "c0_add"))).strip().lower() in ("c0_add", "sum", "add", "c0_sum")) if is_red else True),
    ]
    if explicit_wc:
        meta_list.extend((("wire_codec", wc), ("wire_codec_expr", wce)))
    if cspec_node is not None:
        meta_list.append(("crossing_spec", cspec_node))
    if eff_coll is not None:
        meta_list.append(("collective_effect", eff_coll))
    meta = tuple(meta_list)
    if isinstance(raw_cs := attrs.get("collective_spec"), ClusterCollectiveSpec):
        coll_spec = raw_cs
    else:
        gname = str(attrs.get("group_name") or (getattr(eff_coll, "group_name", "") if eff_coll is not None else "") or ck)
        rank_v = int(attrs.get("rank", attrs.get("tp_rank", 0)) or 0)
        transport_v = str(attrs.get("transport", "tb5_rdma") or "tb5_rdma")
        raw_red = getattr(eff_coll, "red_op", RED_SUM_F32) if eff_coll is not None else RED_SUM_F32
        red_id = int(raw_red) if (isinstance(raw_red, int) and not isinstance(raw_red, bool) and int(raw_red) in ALGEBRA_REGISTRY) else RED_SUM_F32
        coll_spec = ClusterCollectiveSpec(
            world_size=ws,
            rank=rank_v,
            group_name=gname,
            transport=transport_v,
            alg_op=ALGEBRA_REGISTRY[red_id],
            wire_codec=WireCodecSpec.from_codec_expr(wce, name=wc),
        )
    mon = sum_monoid(R, C) if is_red else MonoidSpec(ALGEBRA_REGISTRY[RED_SUM_F32], "overwrite", ("out",), ((R, C),), 0, True, False)
    fold = MonoidFoldNode(f"transfer_{ck}_fold", "rank_blk", ws if is_red else 1, 1, mon, (MapCoordNode(f"transfer_{ck}", "X", ("row_idx", "col_idx"), "transfer", meta, AffineGuard.bounds(C)),))
    prog = TileMonoidProgram(
        f"transfer_{ck}_w{ws}_r{R}_c{C}", "transfer", 1, R, C, ws if is_red else 1, (tX,), fold,
        EpilogueNode(f"transfer_{ck}_ep", ("acc",) if is_red else ("out",), "transfer_epilogue", meta, tO),
        collective_spec=coll_spec, metadata=meta,
    )
    return _preserve_node_annotations(prog, attrs)


def _attach_attention_codecs(prog: TileMonoidProgram, attrs: Mapping[str, Any], in1: str | None, in2: str | None, values: Mapping[str, Any]) -> TileMonoidProgram:
    kvc = _resolve_kv_codec(attrs, in1, in2, values)
    raw_dv = attrs.get("dual_view_kv", attrs.get("dual_view_morphism"))
    dv_kv = raw_dv if isinstance(raw_dv, DualViewPayloadMorphism) else None
    upd: dict[str, Any] = {}
    if kvc is not None and prog.kv_codec is None:
        upd["kv_codec"] = kvc
    if dv_kv is not None and prog.dual_view_kv is None:
        upd["dual_view_kv"] = dv_kv
    out_prog = replace(prog, **upd) if upd else prog
    return _preserve_node_annotations(out_prog, attrs)


def lift_ir_node_to_tile_program(node: Any, values: Mapping[str, Any]) -> tuple[str, TileMonoidProgram | None]:
    attrs: dict[str, Any] = raw if isinstance(raw := getattr(node, "attrs", None), dict) else {}
    inps, outs = tuple(getattr(node, "inputs", ()) or ()), tuple(getattr(node, "outputs", ()) or ())
    in0, in1, in2, out0 = (inps[0] if len(inps) > 0 else None), (inps[1] if len(inps) > 1 else None), (inps[2] if len(inps) > 2 else None), (outs[0] if outs else None)
    if isinstance(ex := attrs.get("tile_program"), TileMonoidProgram):
        upd: dict[str, Any] = {}
        if ex.weight_codec is None and (wc := _resolve_weight_codec(attrs, in1, values)) is not None:
            upd["weight_codec"] = wc
        if ex.kv_codec is None and (kvc := _resolve_kv_codec(attrs, in1, in2, values)) is not None:
            upd["kv_codec"] = kvc
        ex_eff = _preserve_node_annotations(replace(ex, **upd) if upd else ex, attrs)
        return str(attrs.get("tile_op_family") or dict(ex_eff.metadata).get("op_family") or ex_eff.kind or "tile_program"), ex_eff
    kind, dt = int(getattr(node, "kind", -1)), int(getattr(node, "mg_dtype", _a.MG_DTYPE_BF16))
    oka, out_a = str(attrs.get("op_kind", "")).strip().lower(), (TensorAtom.FP32 if int(dt) == _a.MG_DTYPE_F32 else TensorAtom.BF16)

    if isinstance(ec := attrs.get("contract"), TensorContract):
        wc = _resolve_weight_codec(attrs, in1, values)
        ec_upd: dict[str, Any] = {}
        if ec.a_domain is None:
            ec_upd["a_domain"] = attrs["a_domain"] if isinstance(attrs.get("a_domain"), MixedTensorDomain) else _vdomain(in0, values, int(ec.K), _vatom(in0, values, dt))
        if ec.b_domain is None:
            ec_upd["b_domain"] = _resolve_b_domain(attrs, in1, values, int(ec.K), wc)
        if ec_upd:
            ec = replace(ec, **ec_upd)
        out_dom = (
            attrs["out_domain"] if isinstance(attrs.get("out_domain"), MixedTensorDomain)
            else (values[out0].mixed_domain if (out0 and out0 in values and isinstance(getattr(values[out0], "mixed_domain", None), MixedTensorDomain)) else MixedTensorDomain.uniform(max(1, int(ec.N)), out_a))
        )
        prog = _preserve_node_annotations(lift_contract_to_tile_ir(ec, out_domain=out_dom, attrs=attrs), attrs)
        return ("gemm", replace(prog, weight_codec=wc) if (wc is not None and prog.weight_codec is None) else prog)
    if kind in (_a.MG_OP_LINEAR, _a.MG_OP_LINEAR_PUBLISH, _a.MG_OP_WCODEC_LINEAR, _a.MG_OP_WCODEC_LINEAR_PUBLISH):
        xs, ws, os_ = _vsh(in0, values), _vsh(in1, values), _vsh(out0, values)
        M, N, K = _nu(node, 0) or (math.prod(xs[:-1]) if len(xs) >= 2 else 1), _nu(node, 1) or (ws[0] if len(ws) >= 2 else (os_[-1] if os_ else 1)), _nu(node, 2) or (xs[-1] if xs else (ws[1] if len(ws) >= 2 else 1))
        wc = _resolve_weight_codec(attrs, in1, values)
        a_dom = attrs["a_domain"] if isinstance(attrs.get("a_domain"), MixedTensorDomain) else _vdomain(in0, values, K, _vatom(in0, values, dt))
        b_dom = _resolve_b_domain(attrs, in1, values, K, wc)
        out_dom = (
            attrs["out_domain"] if isinstance(attrs.get("out_domain"), MixedTensorDomain)
            else (values[out0].mixed_domain if (out0 and out0 in values and isinstance(getattr(values[out0], "mixed_domain", None), MixedTensorDomain)) else MixedTensorDomain.uniform(max(1, N), out_a))
        )
        prog = _preserve_node_annotations(
            lift_contract_to_tile_ir(_mk_contract(M, N, K, batch=max(1, int(attrs.get("batch", attrs.get("B", 1)))), in_a=_vatom(in0, values, dt), act=str(attrs.get("act", attrs.get("act_kind", ""))).strip().lower(), softcap=float(attrs.get("softcap", _nf(node, 0))), a_domain=a_dom, b_domain=b_dom), out_domain=out_dom, attrs=attrs),
            attrs,
        )
        if wc is not None and prog.weight_codec is None:
            prog = replace(prog, weight_codec=wc)
        return ("gemm", replace(prog, metadata=prog.metadata + (("publish", True),)) if kind in (_a.MG_OP_LINEAR_PUBLISH, _a.MG_OP_WCODEC_LINEAR_PUBLISH) else prog)
    if "dual_contract_act" in attrs or kind == _a.MG_OP_GATE_UP_ACT:
        du, xs, ws = attrs.get("dual_contract_act"), _vsh(in0, values), _vsh(in1, values)
        M, N, K, ac = (int(du.M), int(du.N), int(du.K), int(du.act_kind)) if du is not None else (_nu(node, 0) or (math.prod(xs[:-1]) if len(xs) >= 2 else 1), _nu(node, 1) or (ws[0] if len(ws) >= 2 else 1), _nu(node, 2) or (xs[-1] if xs else (ws[1] if len(ws) >= 2 else 1)), _nu(node, 3, 1))
        an = {"silu": "swiglu", "swiglu": "swiglu", "gelu": "geglu", "geglu": "geglu"}.get(str(attrs.get("act_kind", "swiglu" if ac == 1 else "geglu")).strip().lower(), "swiglu")
        wc = _resolve_weight_codec(attrs, in1, values)
        a_dom = attrs["a_domain"] if isinstance(attrs.get("a_domain"), MixedTensorDomain) else _vdomain(in0, values, K, _vatom(in0, values, dt))
        b_dom = _resolve_b_domain(attrs, in1, values, K, wc)
        out_dom = (
            attrs["out_domain"] if isinstance(attrs.get("out_domain"), MixedTensorDomain)
            else (values[out0].mixed_domain if (out0 and out0 in values and isinstance(getattr(values[out0], "mixed_domain", None), MixedTensorDomain)) else MixedTensorDomain.uniform(max(1, N), out_a))
        )
        prog = _preserve_node_annotations(
            lift_contract_to_tile_ir(_mk_contract(M, max(1, 2 * N), K, in_a=_vatom(in0, values, dt), act=an, a_domain=a_dom, b_domain=b_dom), out_domain=out_dom, attrs=attrs),
            attrs,
        )
        if wc is not None and prog.weight_codec is None:
            prog = replace(prog, weight_codec=wc)
        return ("gate_up_act", replace(prog, name=f"gate_up_{an}_m{M}_n{N}_k{K}", metadata=prog.metadata + (("dual_contract_act", True), ("gate_up_n", N), ("act_kind", an))))
    has_coll = bool(attrs.get("transfer_edge") or attrs.get("collective") or attrs.get("collective_kind"))
    if kind in (_a.MG_OP_ALLREDUCE, _a.MG_OP_ROUTER_SUBSPACE_ALLREDUCE, _a.MG_OP_EP_RDMA_DISPATCH, _a.MG_OP_EP_RDMA_COMBINE) or has_coll or oka in _TRANSFER_ALIASES or oka == "transfer" or (kind == _a.MG_OP_CROSSING_SUM_NORM and (int(attrs.get("world_size", attrs.get("tp_size", 1)) or 1) > 1 or getattr(node, "crossing_spec", None) is not None)):
        return ("transfer", _lift_transfer_tile(node, attrs, values, kind, dt, in0, out0, oka))
    if kind in (_a.MG_OP_RMS_NORM, _a.MG_OP_CROSSING_SUM_NORM) or oka == "rms_norm":
        xs, (ri, di) = _vsh(in0, values), ((1, 2) if kind == _a.MG_OP_CROSSING_SUM_NORM else (0, 1))
        ep_ops = tuple(e for e in attrs.get("epilogue_ops", ()) if isinstance(e, EpilogueNode)) if isinstance(attrs.get("epilogue_ops"), (tuple, list)) else ()
        return ("rms_norm", _preserve_node_annotations(lift_rms_norm_to_tile_ir(_nu(node, ri) or (math.prod(xs[:-1]) if len(xs) >= 2 else 1), _nu(node, di) or (xs[-1] if xs else 1), eps=_nf(node, 0) or float(attrs.get("eps", 1e-6)), gemma_offset=bool(attrs.get("gemma_offset", False)), in_atom=_vatom(in0, values, dt), out_atom=out_a, epilogue_ops=ep_ops), attrs))
    if kind == _a.MG_OP_HEAD_NORM_ROPE or oka == "rope":
        xs = _vsh(in0, values)
        rows = int(attrs.get("rows", 0)) or (math.prod(xs[:-2]) if len(xs) >= 3 else (xs[0] if len(xs) == 2 else (_nu(node, 0) or 1)))
        hd = int(attrs.get("head_dim", 0)) or (xs[-1] if len(xs) >= 3 else (_nu(node, 2) or 64))
        nh = int(attrs.get("num_heads", attrs.get("num_q_heads", 0))) or (xs[-2] if len(xs) >= 3 else (max(1, xs[1] // max(1, hd)) if len(xs) == 2 else (_nu(node, 1) or 1)))
        return ("rope", _preserve_node_annotations(lift_rope_to_tile_ir(rows, nh, hd, inverse=bool(attrs.get("inverse", attrs.get("rope_inverse", False))), atom=_vatom(in0, values, dt)), attrs))
    if isinstance(sc := attrs.get("streaming_softmax"), StreamingSoftmaxContract):
        sc_upd: dict[str, Any] = {}
        if sc.q_domain is None and (qd := (attrs["q_domain"] if isinstance(attrs.get("q_domain"), MixedTensorDomain) else (_vdomain(in0, values, max(1, int(sc.D_k)), _vatom(in0, values, dt)) if (in0 and in0 in values) else None))) is not None:
            sc_upd["q_domain"] = qd
        if sc.k_domain is None and (kd := (attrs["k_domain"] if isinstance(attrs.get("k_domain"), MixedTensorDomain) else (_vdomain(in1, values, max(1, int(sc.D_k)), _vatom(in1, values, dt)) if (in1 and in1 in values) else None))) is not None:
            sc_upd["k_domain"] = kd
        if sc.v_domain is None and (vd := (attrs["v_domain"] if isinstance(attrs.get("v_domain"), MixedTensorDomain) else (_vdomain(in2, values, max(1, int(sc.D_v)), _vatom(in2, values, dt)) if (in2 and in2 in values) else None))) is not None:
            sc_upd["v_domain"] = vd
        if sc_upd:
            sc = replace(sc, **sc_upd)
        return ("attention", _attach_attention_codecs(lift_streaming_softmax_to_tile_ir(sc), attrs, in1, in2, values))
    if kind == _a.MG_OP_PAGED_MIXED_ATTENTION:
        qs = _vsh(in0, values)
        B, Hq, scv = max(1, int(attrs.get("batch", _nu(node, 0) or (qs[0] if len(qs) >= 4 else 1)))), max(1, int(attrs.get("num_q_heads", _nu(node, 1) or (qs[-3] if len(qs) >= 3 else 1)))), float(attrs.get("scale", _nf(node, 0)))
        hd_v = max(1, int(attrs.get("head_dim", _nu(node, 3) or (qs[-1] if qs else 128))))
        win_v = max(0, int(attrs.get("window_size", attrs.get("sliding_window", _nu(node, 6) or 0)) or 0))
        save_lse_v = bool(attrs.get("save_lse", False))
        q_atom_v = attrs["atom"] if isinstance(attrs.get("atom"), TensorAtom) else _vatom(in0, values, dt)
        kv_atom_v: TensorAtom | None = attrs["kv_atom"] if isinstance(attrs.get("kv_atom"), TensorAtom) else (_vatom(in1, values, dt) if (in1 and in1 in values) else None)
        offsets_buf = str(attrs.get("offsets_buf", "kv_cu_seqlens") or "kv_cu_seqlens")
        counts_buf = str(attrs.get("counts_buf", "kv_seq_lens") or "kv_seq_lens")
        page_table_buf = str(attrs.get("page_table_buf", "block_tables") or "block_tables")
        prog = lift_paged_attention_to_tile_ir(
            B, Hq,
            max(1, int(attrs.get("num_kv_heads", _nu(node, 2) or Hq))),
            hd_v,
            max(1, int(attrs.get("max_seq_len", attrs.get("kv_len", _nu(node, 4) or 128)))),
            page_size=max(1, int(attrs.get("page_size", _nu(node, 5) or 16))),
            causal=bool(attrs.get("causal", attrs.get("is_causal", True))),
            softcap=float(attrs.get("softcap", _nf(node, 1))),
            q_len=max(1, int(attrs.get("q_len", qs[-2] if len(qs) >= 2 else 1))),
            window_size=win_v,
            save_lse=save_lse_v,
            scale=scv if scv > 0.0 else None,
            atom=q_atom_v,
            kv_atom=kv_atom_v,
            offsets_buf=offsets_buf,
            counts_buf=counts_buf,
            page_table_buf=page_table_buf,
        )
        q_dom = attrs["q_domain"] if isinstance(attrs.get("q_domain"), MixedTensorDomain) else (values[in0].mixed_domain if (in0 and in0 in values and isinstance(getattr(values[in0], "mixed_domain", None), MixedTensorDomain)) else None)
        k_dom = attrs["k_domain"] if isinstance(attrs.get("k_domain"), MixedTensorDomain) else (values[in1].mixed_domain if (in1 and in1 in values and isinstance(getattr(values[in1], "mixed_domain", None), MixedTensorDomain)) else None)
        v_dom = attrs["v_domain"] if isinstance(attrs.get("v_domain"), MixedTensorDomain) else (values[in2].mixed_domain if (in2 and in2 in values and isinstance(getattr(values[in2], "mixed_domain", None), MixedTensorDomain)) else None)
        if len(prog.inputs) >= 3 and (q_dom is not None or k_dom is not None or v_dom is not None):
            tQ, tK, tV = prog.inputs[0], prog.inputs[1], prog.inputs[2]
            if q_dom is not None:
                tQ = replace(tQ, domain=q_dom)
            if k_dom is not None:
                tK = replace(tK, domain=k_dom)
            if v_dom is not None:
                tV = replace(tV, domain=v_dom)
            prog = replace(prog, inputs=(tQ, tK, tV, *prog.inputs[3:]))
        return ("attention", _attach_attention_codecs(prog, attrs, in1, in2, values))
    if kind in (_a.MG_OP_KV_SDPA_DECODE, _a.MG_OP_INKLING2_DENSE_ATTN_FWD, _a.MG_OP_INKLING2_SPLIT_ATTN_FWD) or (kind == MG_OP_AIR_KERNEL and str(attrs.get("attention_kind", "")).lower() == "sdpa"):
        qs, ks, vs = _vsh(in0, values), _vsh(in1, values), _vsh(in2, values)
        attr_win = max(0, int(attrs.get("window_size", attrs.get("sliding_window", 0)) or 0))
        save_lse_v = bool(attrs.get("save_lse", False))
        if kind == _a.MG_OP_INKLING2_DENSE_ATTN_FWD:
            T, Hq, D = _nu(node, 0) or (qs[0] if qs else 1), _nu(node, 1) or (qs[1] if len(qs) >= 2 else 1), _nu(node, 3) or (qs[-1] if qs else 64)
            dk_v, dv_v = D, D
            q_dom = attrs["q_domain"] if isinstance(attrs.get("q_domain"), MixedTensorDomain) else (_vdomain(in0, values, dk_v, _vatom(in0, values, dt)) if (in0 and in0 in values) else None)
            k_dom = attrs["k_domain"] if isinstance(attrs.get("k_domain"), MixedTensorDomain) else (_vdomain(in1, values, dk_v, _vatom(in1, values, dt)) if (in1 and in1 in values) else None)
            v_dom = attrs["v_domain"] if isinstance(attrs.get("v_domain"), MixedTensorDomain) else (_vdomain(in2, values, dv_v, _vatom(in2, values, dt)) if (in2 and in2 in values) else None)
            sc = _mk_softmax(Hq, T, T, dk_v, dv_v, scale=_nf(node, 0), win=(_nu(node, 5) if _nu(node, 6) else attr_win), save_lse=save_lse_v, q_domain=q_dom, k_domain=k_dom, v_domain=v_dom)
        elif kind == _a.MG_OP_INKLING2_SPLIT_ATTN_FWD:
            P, S, Hq, D, u6 = _nu(node, 0) or (ks[0] if ks else 0), _nu(node, 1) or (qs[0] if qs else 1), _nu(node, 2) or (qs[1] if len(qs) >= 2 else 1), _nu(node, 4) or (qs[-1] if qs else 64), _nu(node, 6)
            dk_v, dv_v = D, D
            q_dom = attrs["q_domain"] if isinstance(attrs.get("q_domain"), MixedTensorDomain) else (_vdomain(in0, values, dk_v, _vatom(in0, values, dt)) if (in0 and in0 in values) else None)
            k_dom = attrs["k_domain"] if isinstance(attrs.get("k_domain"), MixedTensorDomain) else (_vdomain(in1, values, dk_v, _vatom(in1, values, dt)) if (in1 and in1 in values) else None)
            v_dom = attrs["v_domain"] if isinstance(attrs.get("v_domain"), MixedTensorDomain) else (_vdomain(in2, values, dv_v, _vatom(in2, values, dt)) if (in2 and in2 in values) else None)
            sc = _mk_softmax(Hq, S, max(1, P + S), dk_v, dv_v, scale=_nf(node, 0), win=((u6 & 0xFFFF) if (u6 >> 16) else attr_win), save_lse=save_lse_v, q_domain=q_dom, k_domain=k_dom, v_domain=v_dom)
        elif kind == MG_OP_AIR_KERNEL:
            Hq, B = _nu(node, 0) or (qs[-3] if len(qs) >= 3 else 1), max(1, qs[0]) if len(qs) >= 4 else 1
            sq, sk, dh = _nu(node, 2) or (qs[-2] if len(qs) >= 2 else 1), _nu(node, 3) or (ks[-2] if len(ks) >= 2 else 1), _nu(node, 4) or (qs[-1] if qs else 64)
            dv_v = vs[-1] if vs else dh
            q_dom = attrs["q_domain"] if isinstance(attrs.get("q_domain"), MixedTensorDomain) else (_vdomain(in0, values, dh, _vatom(in0, values, dt)) if (in0 and in0 in values) else None)
            k_dom = attrs["k_domain"] if isinstance(attrs.get("k_domain"), MixedTensorDomain) else (_vdomain(in1, values, dh, _vatom(in1, values, dt)) if (in1 and in1 in values) else None)
            v_dom = attrs["v_domain"] if isinstance(attrs.get("v_domain"), MixedTensorDomain) else (_vdomain(in2, values, dv_v, _vatom(in2, values, dt)) if (in2 and in2 in values) else None)
            sc = _mk_softmax(B * Hq, sq, sk, dh, dv_v, scale=float(attrs.get("scale", _nf(node, 0))), causal=bool(attrs.get("is_causal", _nu(node, 5) != 0)), softcap=float(attrs.get("softcap", _nf(node, 1))), win=attr_win, save_lse=save_lse_v, q_domain=q_dom, k_domain=k_dom, v_domain=v_dom)
        else:
            B, Hq, D = _nu(node, 0) or (qs[0] if len(qs) >= 4 else 1), _nu(node, 1) or (qs[-3] if len(qs) >= 3 else 1), _nu(node, 3) or (qs[-1] if qs else 128)
            q_dom = attrs["q_domain"] if isinstance(attrs.get("q_domain"), MixedTensorDomain) else (_vdomain(in0, values, D, _vatom(in0, values, dt)) if (in0 and in0 in values) else None)
            k_dom = attrs["k_domain"] if isinstance(attrs.get("k_domain"), MixedTensorDomain) else (_vdomain(in1, values, D, _vatom(in1, values, dt)) if (in1 and in1 in values) else None)
            v_dom = attrs["v_domain"] if isinstance(attrs.get("v_domain"), MixedTensorDomain) else (_vdomain(in2, values, D, _vatom(in2, values, dt)) if (in2 and in2 in values) else None)
            sc = _mk_softmax(B * Hq, int(attrs.get("q_len", qs[-2] if len(qs) >= 2 else 1)), _nu(node, 4) or (ks[-2] if len(ks) >= 2 else 128), D, D, scale=float(attrs.get("scale", _nf(node, 0))), causal=bool(attrs.get("causal", True)), softcap=float(attrs.get("softcap", _nf(node, 1))), win=attr_win, save_lse=save_lse_v, q_domain=q_dom, k_domain=k_dom, v_domain=v_dom)
        return ("attention", _attach_attention_codecs(lift_streaming_softmax_to_tile_ir(sc), attrs, in1, in2, values))
    if "matrix_scan" in attrs or oka in ("matrix_scan", "c2_matrix_scan"):
        xs, Dk = _vsh(in0, values), max(1, int(attrs.get("d_k", attrs.get("D_k", _nu(node, 1) or 64))))
        return ("matrix_scan", _preserve_node_annotations(lift_matrix_scan_to_tile_ir(max(1, int(attrs.get("batch", attrs.get("B", xs[0] if len(xs) >= 3 else 1)))), max(1, int(attrs.get("seq_len", attrs.get("L", _nu(node, 0) or 64)))), Dk, max(1, int(attrs.get("d_v", attrs.get("D_v", Dk)))), wy_rank=int(attrs["wy_rank"]) if attrs.get("wy_rank") is not None else None, direction=str(attrs.get("scan_direction", attrs.get("direction", "forward"))), atom=_vatom(in0, values, dt)), attrs))
    if attrs.get("affine_scan") or "scan_gain_mode" in attrs or oka in ("affine_scan", "c2_affine_scan", "c2_scalar", "c2_diag"):
        xs, gm = _vsh(in0, values), str(attrs.get("scan_gain_mode", attrs.get("gain_mode", ""))).strip().lower()
        return ("affine_scan", _preserve_node_annotations(lift_affine_scan_to_tile_ir(max(1, int(attrs.get("batch", attrs.get("B", xs[0] if len(xs) >= 3 else 1)))), max(1, int(attrs.get("seq_len", attrs.get("L", _nu(node, 0) or (xs[-2] if len(xs) >= 2 else 1))))), max(1, int(attrs.get("d_state", attrs.get("D", _nu(node, 1) or (xs[-1] if xs else 64))))), is_block_scalar_gain=bool(attrs.get("is_block_scalar_gain", oka != "c2_diag" and gm not in ("diag", "diagonal", "vector", "per_channel"))), direction=str(attrs.get("scan_direction", attrs.get("direction", "forward"))), atom=_vatom(in0, values, dt)), attrs))
    if kind == _a.MG_OP_RECURRENT_CARRY_STEP or oka == "recurrent_carry":
        xs = _vsh(in0, values)
        bsz = max(1, int(attrs.get("batch", attrs.get("B", xs[0] if len(xs) >= 3 else 1))))
        msz = max(1, int(attrs.get("m", attrs.get("M", _nu(node, 0) or (xs[-2] if len(xs) >= 2 else 1)))))
        dsz = max(1, int(attrs.get("d", attrs.get("D", attrs.get("d_state", _nu(node, 1) or (xs[-1] if xs else 64))))))
        dec_aware = bool(attrs.get("decay_aware", len(inps) >= 5 and inps[4] is not None))
        omd = bool(attrs.get("one_minus_decay", bool(_nu(node, 2) & 4)))
        blk = max(1, int(attrs.get("block_size", 64)))
        return ("recurrent_carry", _preserve_node_annotations(lift_recurrent_carry_to_tile_ir(bsz, msz, dsz, decay_aware=dec_aware, one_minus_decay=omd, atom=_vatom(in0, values, dt), block_size=blk), attrs))
    if kind in (_a.MG_OP_ACT_WIRE_CODEC, _a.MG_OP_WIRE_TO_WCODEC_ACT, _a.MG_OP_QUANT_MATERIALIZE) or oka == "repr_convert":
        xs = _vsh(in0, values)
        return ("repr_convert", _preserve_node_annotations(lift_repr_convert_to_tile_ir(int(attrs.get("rows", _nu(node, 0) or (math.prod(xs[:-1]) if len(xs) >= 2 else 1))), int(attrs.get("cols", _nu(node, 1) or (xs[-1] if xs else 1))), src_basis=str(attrs.get("src_basis", "identity")), dst_basis=str(attrs.get("dst_basis", "identity")), src_codomain=str(attrs.get("src_codomain", "bf16")), dst_codomain=str(attrs.get("dst_codomain", "bf16")), src_gauge=str(attrs.get("src_gauge", "unit")), dst_gauge=str(attrs.get("dst_gauge", "unit"))), attrs))
    if kind == _a.MG_OP_ELEMENTWISE or oka in _POINTWISE_OPS:
        sh = _vsh(out0, values) or _vsh(in0, values)
        numel, ew_op = _nu(node, 0) or (math.prod(sh) if sh else 1), (oka if oka in _POINTWISE_OPS else _EW_SUB_TO_OP.get(_nu(node, 1), "add"))
        rows, cols = (max(1, math.prod(sh[:-1])), max(1, sh[-1])) if len(sh) >= 2 else (1, max(1, numel))
        alpha = _nf(node, 0, 1.0)
        return ("pointwise", _preserve_node_annotations(lift_pointwise_to_tile_ir(numel, ew_op, rows=rows, cols=cols, in_atom=_vatom(in0, values, dt), out_atom=out_a, alpha=1.0 if (alpha == 0.0 and ew_op not in ("scale", "add_scale", "res_scale")) else alpha, beta=_nf(node, 1, 0.0)), attrs))
    return (f"op_{kind}", None)


def _propagate_indirect_grid_attrs(na: dict[str, Any], raw_a: Any, prog: TileMonoidProgram | None) -> None:
    if (sp := na.get("indirect_grid_spec")) is not None:
        for dst, attr in (("indirect_grid_edge", "indirect_edge"), ("ragged_offsets_edge", "ragged_offsets_edge"), ("predicate_edge", "predicate_edge")):
            if isinstance(v := getattr(sp, attr, None), str) and v.strip():
                na.setdefault(dst, v.strip())
        if isinstance(ob := getattr(sp, "offset_bytes", None), int) and not isinstance(ob, bool):
            na.setdefault("indirect_offset_bytes", ob)
        if isinstance(mg := getattr(sp, "max_grid", None), (tuple, list)) and len(mg) == 3:
            na.setdefault("indirect_max_grid", tuple(int(d) for d in mg))
    if isinstance(al := na.get("indirect_edge"), str) and al.strip():
        na.setdefault("indirect_grid_edge", al.strip())
    if prog is not None:
        tm = dict(prog.metadata) if prog.metadata else {}
        if isinstance(ma := tm.get("indirect_edge"), str) and ma.strip():
            na.setdefault("indirect_grid_edge", ma.strip())
        for mk in _INDIRECT_KEYS:
            if (v := tm.get(mk)) is not None and (not isinstance(v, str) or v.strip()):
                na.setdefault(mk, v)
        if prog.indirect_domain is not None and prog.indirect_domain.ragged_extent.offsets_buf:
            na.setdefault("ragged_offsets_edge", str(prog.indirect_domain.ragged_extent.offsets_buf))
    if isinstance(raw_a, dict):
        for mk in _INDIRECT_KEYS:
            if mk in na:
                raw_a.setdefault(mk, na[mk])


def lift_mesh_ir_to_tile_graph(ir_graph: Any, *, fail_closed_on_codec_fallback: bool = True) -> TileGraph:
    raw_vals: Mapping[str, Any] = getattr(ir_graph, "values", {}) or {}
    v_shapes = {nm: tuple(int(d) for d in getattr(v, "shape", ())) for nm, v in raw_vals.items()}
    v_dtypes = {nm: int(getattr(v, "mg_dtype", _a.MG_DTYPE_BF16)) for nm, v in raw_vals.items()}
    weights = frozenset(nm for nm, v in raw_vals.items() if int(getattr(v, "buf_kind", _a.MG_BUF_ARENA)) == _a.MG_BUF_WEIGHT or getattr(v, "domain", None) == DataDomain.WEIGHT)
    tile_nodes: list[TileGraphNode] = []
    produced: set[str] = set()
    consumed: set[str] = set()
    explicit_outs: list[str] = []
    lifted = fallback = 0
    for idx, nd in enumerate(getattr(ir_graph, "nodes", ()) or ()):
        raw_a = getattr(nd, "attrs", None)
        attrs: dict[str, Any] = raw_a if isinstance(raw_a, dict) else {}
        inps, outs = tuple(x for x in (getattr(nd, "inputs", ()) or ()) if x is not None), tuple(x for x in (getattr(nd, "outputs", ()) or ()) if x is not None)
        if attrs.get("is_graph_output") and not outs:
            explicit_outs.extend(nm for nm in inps if nm not in explicit_outs)
            continue
        fam, prog = lift_ir_node_to_tile_program(nd, raw_vals)
        nid = str(attrs.get("node_id") or attrs.get("fx_node") or attrs.get("name") or f"n{idx}_{fam}")
        na = dict(attrs)
        if prog is not None:
            lifted += 1
            na["tile_program"] = prog
            if prog.weight_codec is not None:
                na.setdefault("weight_codec", prog.weight_codec)
            if prog.kv_codec is not None:
                na.setdefault("kv_codec", prog.kv_codec)
            if fam in ("gemm", "gate_up_act") and len(prog.inputs) >= 2:
                na.setdefault("b_domain", prog.inputs[1].domain)
                if len(inps) >= 2 and (wv := raw_vals.get(inps[1])) is not None:
                    if getattr(wv, "mixed_domain", None) is None:
                        wv.mixed_domain = prog.inputs[1].domain
                    if prog.weight_codec is not None and not _is_non_trivial_codec_expr(getattr(wv, "codec_expr", None)) and isinstance(prog.weight_codec, CodecExpr):
                        _sync_weight_value_codec(wv, prog.weight_codec)
            if fam == "transfer":
                tm = dict(prog.metadata)
                for mk in ("collective_kind", "wire_codec", "wire_codec_expr", "world_size", "is_linear_homomorphic"):
                    if mk in tm:
                        na.setdefault(mk, tm[mk])
            if isinstance(raw_a, dict):
                raw_a["tile_program"] = prog
                raw_a.setdefault("tile_op_family", fam)
                for ck in ("weight_codec", "kv_codec", "b_domain"):
                    if ck in na:
                        raw_a.setdefault(ck, na[ck])
        else:
            tagged = tuple(
                k for k in _CODEC_SOLVER_TAG_KEYS
                if (v := attrs.get(k)) is not None and (not isinstance(v, bool) or v) and (not isinstance(v, str) or bool(v.strip()))
            )
            if tagged and fail_closed_on_codec_fallback:
                raise ValueError(f"Fail-closed: IRNode {nid!r} (kind={getattr(nd, 'kind', -1)}, op_family={fam!r}) carries codec/wire/solver annotations {tagged} but could not be lifted to a TileMonoidProgram")
            fallback += 1
            na["fallback_reason"] = f"unhandled_ir_op:{fam}"
            if tagged:
                na["preserved_codec_tags"] = tagged
            if isinstance(raw_a, dict):
                raw_a.setdefault("fallback_reason", na["fallback_reason"])
                if tagged:
                    raw_a.setdefault("preserved_codec_tags", tagged)
        _propagate_indirect_grid_attrs(na, raw_a, prog)
        tile_nodes.append(TileGraphNode(nid, fam, prog, inps, outs, nd, na))
        produced.update(outs)
        consumed.update(inps)
    g_in = tuple(nm for nm in raw_vals if nm not in produced and nm not in weights)
    g_out = tuple(explicit_outs) if explicit_outs else tuple([nm for nm in raw_vals if nm in produced and (nm not in consumed or bool(getattr(raw_vals[nm], "is_persistent", False)))] or (list(tile_nodes[-1].outputs) if tile_nodes else []))
    raw_meta = getattr(ir_graph, "metadata", None)
    tg_meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    tg_ledger = getattr(ir_graph, "solver_ledger", None)
    return TileGraph(tuple(tile_nodes), v_shapes, v_dtypes, weights, g_in, g_out, lifted, fallback, solver_ledger=tg_ledger, metadata=tg_meta)


__all__ = [
    "DRAFT_GATHER_GQA_BWD_CTX_TARGETS", "DRAFT_GATHER_GQA_BWD_TARGETS", "DRAFT_GATHER_GQA_FWD_TARGETS",
    "FUNCTIONAL_ADD_TARGETS", "FUNCTIONAL_LINEAR_TARGETS", "FUNCTIONAL_MM_TARGETS",
    "FUNCTIONAL_MUL_TARGETS", "FUNCTIONAL_RMS_NORM_TARGETS", "FX_OP_OPAQUE_USE",
    "LM_HEAD_TOPK_CE_BWD_TARGETS", "MG_OP_AIR_KERNEL", "MG_OP_DRAFT_GATHER_GQA_BWD",
    "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", "MG_OP_DRAFT_GATHER_GQA_FWD", "MG_OP_LM_HEAD_TOPK_CE_BWD",
    "MG_OP_OPT_ADAMW", "MG_OP_OPT_MUON_NS", "OPT_ADAMW_TARGETS", "OPT_MUON_NS_TARGETS",
    "TileGraph", "TileGraphNode", "collect_fx_node_inputs", "decode_codec_descriptor",
    "decompose_multi_einsum", "desugar_binary_einsum", "desugar_unary_einsum_permute",
    "dtype_itemsize", "estimate_draft_gqa_bwd_scratch_bytes", "estimate_draft_gqa_fwd_scratch_bytes",
    "estimate_lm_head_topk_ce_scratch_bytes", "estimate_muon_ns_scratch_bytes",
    "extract_2d_transpose_source", "extract_const_float", "is_cast_op", "is_einsum_op",
    "is_exact_target", "is_gelu_op", "is_linear_op", "is_op", "is_potentially_mutating",
    "is_silu_op", "is_view_op", "leading_m_from_dims", "lift_fx_to_mesh_ir",
    "lift_ir_node_to_tile_program", "lift_mesh_ir_to_tile_graph", "linear_args", "linear_bias",
    "lower_fx_to_mesh_ir", "match_attention_pattern", "match_decomposed_softmax",
    "match_gated_ffn_pattern", "match_residual_add_rmsnorm", "match_rope_pattern",
    "node_meta_info", "node_meta_info_sym", "node_nbytes", "node_shape_dtype",
    "normalize_einsum_equation", "pack_stream_lut_tile_plan_u6", "parse_draft_mask_mode",
    "resolve_ir_edge_codec", "resolve_node_arch_safe", "resolve_rms_norm_weight",
    "shape_nbytes", "shapes_structurally_equal", "single_user_chain", "target_name",
    "torch_nbytes", "torch_to_mg_dtype", "unwrap_cast",
]
