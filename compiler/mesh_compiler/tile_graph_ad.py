# SPDX-License-Identifier: Apache-2.0
"""Compile-Time Symbolic Reverse-Mode AD & WaveArenaIR Rematerialization for ``MeshIRGraph``.

Transforms a forward ``MeshIRGraph`` into a unified forward + backward ``MeshIRGraph``
whose nodes carry lifted ``TileMonoidProgram``s ready for ``compile_to_solved_tile_graph``
across all ``NodeArch`` targets (e.g., ``RTX_5090_NODE`` and ``M5_MAX_NODE``).

Architectural invariants:
  - 100% hardware-free pure Python stdlib + core IR (ZERO ``torch``, ``numpy``,
    ``subprocess``, or backend module imports).
  - Never mutates the caller's ``MeshIRGraph``.
  - Optional ``WaveArenaIR``-driven activation checkpoint eviction & pure-op
    rematerialization splicing under ``memory_budget_bytes``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace as dc_replace
import math
from typing import Any

from .algebra import RED_SUM_F32, REGISTRY as ALGEBRA_REGISTRY
from .codec_algebra import (
    CodecExpr,
    infer_wire_codec_expr,
)
from .codec_registry import DataDomain, StorageCodec
from .contract_ir import MixedTensorDomain, TensorAtom, TensorContract
from .fabric_flow_ir import (
    Placement,
    TileIndexMap,
    TileIndexMapKind,
    TileTransferEdge,
    TileTransferGraph,
    WIRE_CODEC_BF16,
    WIRE_CODEC_HAD6_PK,
    WIRE_CODEC_HAD8,
    WIRE_CODEC_HAD8_GATHER,
    WIRE_CODEC_RAW_U8,
    WireCodecSpec,
    adjoint_tile_transfer_edge,
    adjoint_tile_transfer_graph,
)
from .graph_lowering_dp import compile_to_solved_tile_graph
from .hardware_model import NodeArch
from . import numerics_ir as _numerics_ir
from .numerics_ir import (
    IRNode,
    IRValue,
    MG_BUF_ARENA,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_DTYPE_F16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_DTYPE_U32,
    MG_EW_ADD,
    MG_EW_ADD_SCALE,
    MG_EW_COPY,
    MG_EW_GELU,
    MG_EW_MUL,
    MG_EW_RELU,
    MG_EW_RES_SCALE,
    MG_EW_SCALE,
    MG_EW_SIGMOID,
    MG_EW_SILU,
    MG_EW_SOFTCAP,
    MG_EW_SUB,
    MG_EW_TANH,
    MG_OP_ACT_WIRE_CODEC,
    MG_OP_ALLREDUCE,
    MG_OP_CONCAT,
    MG_OP_CROSSING_SUM_NORM,
    MG_OP_ELEMENTWISE,
    MG_OP_EP_RDMA_COMBINE,
    MG_OP_EP_RDMA_DISPATCH,
    MG_OP_GATE_UP_ACT,
    MG_OP_HEAD_NORM_ROPE,
    MG_OP_LINEAR,
    MG_OP_LINEAR_DW,
    MG_OP_LINEAR_DX,
    MG_OP_LINEAR_PUBLISH,
    MG_OP_QUANT_MATERIALIZE,
    MG_OP_RECURRENT_CARRY_STEP,
    MG_OP_RMS_NORM,
    MG_OP_RMS_NORM_BWD,
    MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
    MG_OP_TRANSPOSE,
    MG_OP_WCODEC_LINEAR,
    MG_OP_WCODEC_LINEAR_PUBLISH,
    MG_OP_WIRE_TO_WCODEC_ACT,
    MeshIRGraph,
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
    lift_pointwise_to_tile_ir,
    lift_repr_convert_to_tile_ir,
    lift_rms_norm_to_tile_ir,
    lift_rope_to_tile_ir,
    sum_monoid,
)


# ============================================================================
# 1. Public Result Dataclass
# ============================================================================


@dataclass(frozen=True)
class DifferentiatedGraphResult:
    """Result of compile-time symbolic reverse-mode AD on a ``MeshIRGraph``."""

    fwd_bwd_graph: MeshIRGraph
    cotangent_inputs: tuple[str, ...]
    input_grads: dict[str, str]
    saved_activations: tuple[str, ...]
    remat_values: tuple[str, ...]
    fwd_node_count: int
    bwd_node_count: int
    remat_node_count: int

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the differentiated graph."""
        return {
            "fwd_node_count": int(self.fwd_node_count),
            "bwd_node_count": int(self.bwd_node_count),
            "remat_node_count": int(self.remat_node_count),
            "total_node_count": len(self.fwd_bwd_graph.nodes),
            "cotangent_inputs": list(self.cotangent_inputs),
            "input_grads": dict(self.input_grads),
            "saved_activations": list(self.saved_activations),
            "remat_values": list(self.remat_values),
        }


# ============================================================================
# 2. Pure-Python Metadata, Shape, Dtype & Lifting Helpers
# ============================================================================

_MG_DTYPE_BYTES: dict[int, int] = {
    MG_DTYPE_BF16: 2,
    MG_DTYPE_F16: 2,
    MG_DTYPE_F32: 4,
    MG_DTYPE_I32: 4,
    MG_DTYPE_U32: 4,
}

_EW_SUB_TO_NAME: dict[int, str] = {
    MG_EW_ADD: "add",
    MG_EW_MUL: "mul",
    MG_EW_SCALE: "scale",
    MG_EW_ADD_SCALE: "add_scale",
    MG_EW_GELU: "gelu",
    MG_EW_SILU: "silu",
    MG_EW_RELU: "relu",
    MG_EW_COPY: "copy",
    MG_EW_RES_SCALE: "res_scale",
    MG_EW_TANH: "tanh",
    MG_EW_SOFTCAP: "softcap",
    MG_EW_SIGMOID: "sigmoid",
    MG_EW_SUB: "sub",
}

_TRANSFER_KIND_ALIASES: dict[str, str] = {
    "all_reduce": "all_reduce",
    "allreduce": "all_reduce",
    "all_gather": "all_gather",
    "allgather": "all_gather",
    "reduce_scatter": "reduce_scatter",
    "reducescatter": "reduce_scatter",
    "all_to_all": "all_to_all",
    "alltoall": "all_to_all",
    "broadcast": "broadcast",
    "bcast": "broadcast",
    "p2p": "p2p",
    "send_recv": "p2p",
    "recv_send": "p2p",
}

_WIRE_CODEC_SPEC_BY_NAME: dict[str, WireCodecSpec] = {
    "bf16": WIRE_CODEC_BF16,
    "fp16": WIRE_CODEC_BF16,
    "f16": WIRE_CODEC_BF16,
    "had6_pk": WIRE_CODEC_HAD6_PK,
    "had_int6_pk": WIRE_CODEC_HAD6_PK,
    "had6": WIRE_CODEC_HAD6_PK,
    "had8": WIRE_CODEC_HAD8,
    "had_int8": WIRE_CODEC_HAD8,
    "had8_gather": WIRE_CODEC_HAD8_GATHER,
    "raw_u8": WIRE_CODEC_RAW_U8,
}

_PUBLISH_LINEAR_KINDS: frozenset[int] = frozenset(
    {
        MG_OP_LINEAR_PUBLISH,
        MG_OP_WCODEC_LINEAR_PUBLISH,
    }
)

_LINEAR_KINDS: frozenset[int] = frozenset(
    {
        MG_OP_LINEAR,
        MG_OP_LINEAR_PUBLISH,
        MG_OP_WCODEC_LINEAR,
        MG_OP_WCODEC_LINEAR_PUBLISH,
    }
)

_REPR_CONVERT_KINDS: frozenset[int] = frozenset(
    {
        MG_OP_ACT_WIRE_CODEC,
        MG_OP_WIRE_TO_WCODEC_ACT,
        MG_OP_QUANT_MATERIALIZE,
    }
)

_TRANSFER_KINDS: frozenset[int] = frozenset(
    {
        MG_OP_ALLREDUCE,
        MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
        MG_OP_EP_RDMA_DISPATCH,
        MG_OP_EP_RDMA_COMBINE,
    }
)

_RECOMPUTABLE_FAMILIES: frozenset[str] = frozenset(
    {"elementwise", "bias_add", "transpose", "concat", "gated_act", "rope", "rms_norm", "repr_convert"}
)


def _bias_add_op_id() -> int:
    raw = getattr(_numerics_ir, "MG_OP_BIAS_ADD", -1)
    return int(raw) if isinstance(raw, int) else -1


def _has_crossing_transfer(node: IRNode) -> bool:
    """True iff ``MG_OP_CROSSING_SUM_NORM`` carries an inter-rank collective sum."""
    if int(node.kind) != MG_OP_CROSSING_SUM_NORM:
        return False
    attrs = node.attrs
    if node.crossing_spec is not None:
        return True
    if bool(attrs.get("transfer_edge") or attrs.get("collective") or attrs.get("collective_kind")):
        return True
    if "world_size" in attrs or "tp_size" in attrs:
        return int(attrs.get("world_size", attrs.get("tp_size", 1)) or 1) > 1
    return True


def _has_publish_transfer(node: IRNode) -> bool:
    """True iff a linear node performs an inter-rank publish collective after projection."""
    attrs = node.attrs
    is_pub = int(node.kind) in _PUBLISH_LINEAR_KINDS or bool(attrs.get("publish"))
    if not is_pub:
        return False
    if node.crossing_spec is not None:
        return True
    if bool(attrs.get("transfer_edge") or attrs.get("collective") or attrs.get("collective_kind")):
        return True
    if "world_size" in attrs or "tp_size" in attrs:
        return int(attrs.get("world_size", attrs.get("tp_size", 1)) or 1) > 1
    return True


def _mg_dtype_to_atom(mg_dtype: int) -> TensorAtom:
    if int(mg_dtype) == MG_DTYPE_F32:
        return TensorAtom.FP32
    return TensorAtom.BF16


def _dtype_elem_bytes(mg_dtype: int) -> int:
    return _MG_DTYPE_BYTES.get(int(mg_dtype), 2)


def _shape_numel(shape: tuple[int, ...]) -> int:
    if not shape:
        return 0
    return int(math.prod(max(1, int(d)) for d in shape))


def _shape_rows_cols(shape: tuple[int, ...], fallback_numel: int = 1) -> tuple[int, int, int]:
    if len(shape) >= 2:
        cols = max(1, int(shape[-1]))
        rows = max(1, int(math.prod(max(1, int(d)) for d in shape[:-1])))
        return rows * cols, rows, cols
    if len(shape) == 1:
        cols = max(1, int(shape[0]))
        return cols, 1, cols
    numel = max(1, int(fallback_numel))
    return numel, 1, numel


def _node_u(node: IRNode, idx: int, default: int = 0) -> int:
    if idx < len(node.u):
        return int(node.u[idx])
    return default


def _node_f(node: IRNode, idx: int, default: float = 0.0) -> float:
    if idx < len(node.f):
        return float(node.f[idx])
    return default


def _is_weight_val(val: IRValue | None) -> bool:
    return val is not None and (
        int(val.buf_kind) == MG_BUF_WEIGHT or val.domain == DataDomain.WEIGHT
    )


def _make_grad_value(
    name: str,
    template: IRValue | None,
    *,
    fallback_shape: tuple[int, ...] = (),
    fallback_dtype: int = MG_DTYPE_BF16,
) -> IRValue:
    if template is not None:
        shape = tuple(int(d) for d in template.shape)
        mg_dt = int(template.mg_dtype)
        eb = _dtype_elem_bytes(mg_dt)
        nel = _shape_numel(shape)
        nbytes = nel * eb if nel > 0 else max(eb, int(template.nbytes))
    else:
        shape = tuple(int(d) for d in fallback_shape)
        mg_dt = int(fallback_dtype)
        eb = _dtype_elem_bytes(mg_dt)
        nbytes = max(eb, _shape_numel(shape) * eb)
    return IRValue(
        name=name,
        shape=shape,
        mg_dtype=mg_dt,
        nbytes=nbytes,
        buf_kind=MG_BUF_ARENA,
        is_persistent=False,
        domain=DataDomain.RESIDUAL_ACT,
        storage_codec=StorageCodec.BF16 if mg_dt != MG_DTYPE_F32 else StorageCodec.STREAM_LUT_I8,
    )


def _build_transfer_tile_program(
    collective_kind: str,
    rows: int,
    cols: int,
    *,
    world_size: int = 2,
    wire_codec: str = "bf16",
    is_linear_homomorphic: bool = True,
    in_atom: TensorAtom = TensorAtom.BF16,
    out_atom: TensorAtom = TensorAtom.BF16,
) -> TileMonoidProgram:
    """Build a pure-Python ``TileMonoidProgram(kind='transfer')`` for collective ops."""
    r = max(1, int(rows))
    c = max(1, int(cols))
    ws = max(1, int(world_size))
    ck = _TRANSFER_KIND_ALIASES.get(collective_kind.strip().lower(), "all_reduce")
    is_reduce = ck in ("all_reduce", "reduce_scatter")
    basis_tag = "fwht64" if "had" in wire_codec else "id"
    in_eb = 4 if in_atom is TensorAtom.FP32 else 2
    out_eb = 4 if out_atom is TensorAtom.FP32 else 2

    t_in = TensorType(
        "X",
        (1, r, c),
        MixedTensorDomain.uniform(c, in_atom, basis=basis_tag),
        LayoutMorphism((1, r, c), (r * c, c, 1), elem_bytes=in_eb),
    )
    t_out = TensorType(
        "Y",
        (1, r, c),
        MixedTensorDomain.uniform(c, out_atom, basis=basis_tag),
        LayoutMorphism((1, r, c), (r * c, c, 1), elem_bytes=out_eb),
    )
    meta: tuple[tuple[str, Any], ...] = (
        ("op_family", "transfer"),
        ("collective_kind", ck),
        ("wire_codec", wire_codec),
        ("world_size", ws),
        ("is_linear_homomorphic", bool(is_linear_homomorphic)),
    )
    monoid = (
        sum_monoid(r, c)
        if is_reduce
        else MonoidSpec(ALGEBRA_REGISTRY[RED_SUM_F32], "overwrite", ("out",), ((r, c),), 0, True, False)
    )
    xfer_map = MapCoordNode(
        f"transfer_{ck}",
        "X",
        ("row_idx", "col_idx"),
        "transfer",
        meta,
        AffineGuard.bounds(c),
    )
    fold = MonoidFoldNode(
        f"transfer_{ck}_fold",
        "rank_blk",
        ws if is_reduce else 1,
        1,
        monoid,
        (xfer_map,),
    )
    ep = EpilogueNode(
        f"transfer_{ck}_ep",
        ("acc",) if is_reduce else ("out",),
        "transfer_epilogue",
        meta,
        t_out,
    )
    return TileMonoidProgram(
        name=f"transfer_{ck}_w{ws}_r{r}_c{c}",
        kind="transfer",
        batch=1,
        m=r,
        n=c,
        k=ws if is_reduce else 1,
        inputs=(t_in,),
        fold=fold,
        epilogue=ep,
        metadata=meta,
    )


def _classify_node_family(node: IRNode) -> str:
    """Classify an ``IRNode`` into its canonical AD op family."""
    attrs = node.attrs
    op_kind = str(attrs.get("op_kind", "")).strip().lower()
    tp = attrs.get("tile_program")
    tp_kind = str(tp.kind).strip().lower() if isinstance(tp, TileMonoidProgram) else ""
    tp_meta = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) else {}
    kind = int(node.kind)

    # Double-backward linear contractions (MG_OP_LINEAR_DX / MG_OP_LINEAR_DW)
    if kind == MG_OP_LINEAR_DX or op_kind == "linear_dx":
        return "linear_dx"
    if kind == MG_OP_LINEAR_DW or op_kind == "linear_dw":
        return "linear_dw"

    # Fused dual-contraction gated MLP (MG_OP_GATE_UP_ACT)
    if kind == MG_OP_GATE_UP_ACT or "dual_contract_act" in attrs or op_kind == "gate_up_act":
        return "gate_up_act"

    # Linear / LinearPublish / TensorContract (checked before transfer so publish composes both!)
    if isinstance(attrs.get("contract"), TensorContract) or kind in _LINEAR_KINDS or op_kind in ("linear", "gemm", "wcodec_linear", "linear_publish"):
        return "linear"

    # CrossingSumNorm (composes RMSNorm + inter-rank transfer adjoint)
    if kind == MG_OP_CROSSING_SUM_NORM:
        return "rms_norm"

    # Collective / transfer
    if (
        kind in _TRANSFER_KINDS
        or bool(attrs.get("transfer_edge") or attrs.get("collective") or attrs.get("collective_kind"))
        or op_kind in _TRANSFER_KIND_ALIASES
        or op_kind == "transfer"
        or tp_kind == "transfer"
    ):
        return "transfer"

    # Bias add (MG_OP_BIAS_ADD / attrs['bias_add'] / op_kind == 'bias_add')
    bias_op_id = _bias_add_op_id()
    if (
        (bias_op_id >= 0 and kind == bias_op_id)
        or "bias_add" in attrs
        or op_kind == "bias_add"
        or (tp_kind == "pointwise" and str(tp_meta.get("op_kind", "")).strip().lower() == "bias_add")
    ):
        return "bias_add"

    # Transpose (MG_OP_TRANSPOSE)
    if kind == MG_OP_TRANSPOSE or op_kind == "transpose":
        return "transpose"

    # Concat (MG_OP_CONCAT)
    if kind == MG_OP_CONCAT or op_kind == "concat":
        return "concat"

    # Standalone 2-input gated activations (swiglu / geglu)
    if op_kind in ("swiglu", "geglu"):
        return "gated_act"

    # C2 affine scan
    if (
        kind == MG_OP_RECURRENT_CARRY_STEP
        or "affine_scan" in attrs
        or "scan_gain_mode" in attrs
        or op_kind in ("affine_scan", "c2_affine_scan", "c2_scalar", "c2_diag")
        or tp_kind == "affine_scan"
    ):
        return "affine_scan"

    # RoPE
    if kind == MG_OP_HEAD_NORM_ROPE or op_kind == "rope" or tp_kind == "rope" or bool(attrs.get("standalone_rope")):
        return "rope"

    # Repr convert / FWHT64
    if (
        kind in _REPR_CONVERT_KINDS
        or op_kind in ("repr_convert", "fwht64", "ifwht64", "fwht", "inv_fwht")
        or tp_kind == "repr_convert"
    ):
        return "repr_convert"

    # RMSNorm
    if kind == MG_OP_RMS_NORM or op_kind == "rms_norm" or tp_kind == "rms_norm":
        return "rms_norm"

    # Elementwise / pointwise
    if kind == MG_OP_ELEMENTWISE or tp_kind == "pointwise" or op_kind in _EW_SUB_TO_NAME.values():
        return "elementwise"

    return "other"


def _is_recomputable_pure_node(node: IRNode) -> bool:
    """True iff ``node`` is a pure cheap op eligible for WaveArenaIR rematerialization."""
    if (
        node.effects.mutates
        or node.effects.collective is not None
        or node.effects.fence_scope != "NONE"
        or _has_crossing_transfer(node)
    ):
        return False
    return _classify_node_family(node) in _RECOMPUTABLE_FAMILIES


def _clone_ir_node(node: IRNode, *, extra_attrs: Mapping[str, Any] | None = None) -> IRNode:
    new_attrs = dict(node.attrs)
    if extra_attrs:
        new_attrs.update(extra_attrs)
    return IRNode(
        kind=int(node.kind),
        mg_dtype=int(node.mg_dtype),
        inputs=list(node.inputs),
        outputs=list(node.outputs),
        u=list(node.u),
        f=list(node.f),
        crossing_spec=node.crossing_spec,
        attrs=new_attrs,
        region_id=int(node.region_id),
        branch_id=int(node.branch_id),
        effects=dc_replace(node.effects),
        numerics=node.numerics,
        cert=node.cert,
    )


def _clone_mesh_ir_graph(ir_graph: MeshIRGraph) -> MeshIRGraph:
    """Deep-clone ``ir_graph`` nodes/values and tag every forward node ``ad_phase='fwd'``."""
    cloned_values: dict[str, IRValue] = {
        name: dc_replace(val) for name, val in ir_graph.values.items()
    }
    used_ids: set[str] = set()
    cloned_nodes: list[IRNode] = []
    for idx, node in enumerate(ir_graph.nodes):
        raw_id = node.attrs.get("node_id") or node.attrs.get("name")
        base_id = str(raw_id) if raw_id else f"fwd_{idx}_{_classify_node_family(node)}"
        nid = base_id
        suffix = 1
        while nid in used_ids:
            nid = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(nid)
        cloned_nodes.append(
            _clone_ir_node(node, extra_attrs={"ad_phase": "fwd", "node_id": nid})
        )
    return MeshIRGraph(
        nodes=cloned_nodes,
        values=cloned_values,
        pass_log=list(ir_graph.pass_log),
        metadata=dict(ir_graph.metadata),
    )


def _lift_cloned_forward_graph(cloned: MeshIRGraph) -> None:
    """Lift cloned forward ``MeshIRGraph`` nodes to ``TileMonoidProgram``s."""
    from .fx_lower import lift_mesh_ir_to_tile_graph

    lift_mesh_ir_to_tile_graph(cloned)


def _topological_node_order(ir_graph: MeshIRGraph) -> list[int]:
    """Return a deterministic topological ordering of ``ir_graph.nodes``."""
    n = len(ir_graph.nodes)
    last_writer: dict[str, int] = {}
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    indeg: list[int] = [0] * n
    seen_edges: set[tuple[int, int]] = set()

    for idx, node in enumerate(ir_graph.nodes):
        for inp in node.inputs:
            if inp is None:
                continue
            src = last_writer.get(inp)
            if src is not None and src != idx and (src, idx) not in seen_edges:
                seen_edges.add((src, idx))
                adj[src].append(idx)
                indeg[idx] += 1
        for out in node.outputs:
            if out is not None:
                last_writer[out] = idx

    ready: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    topo: list[int] = []
    while ready:
        u = ready.popleft()
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)

    if len(topo) < n:
        in_topo = set(topo)
        topo.extend(i for i in range(n) if i not in in_topo)
    return topo


def _resolve_output_names(
    ir_graph: MeshIRGraph,
    output_names: Sequence[str] | None,
) -> tuple[str, ...]:
    if output_names is not None:
        return tuple(dict.fromkeys(str(nm) for nm in output_names))

    produced_order: list[str] = []
    produced_set: set[str] = set()
    consumed_set: set[str] = set()
    for node in ir_graph.nodes:
        for inp in node.inputs:
            if inp is not None:
                consumed_set.add(inp)
        for out in node.outputs:
            if out is not None and out not in produced_set:
                produced_set.add(out)
                produced_order.append(out)

    leaves = [
        nm
        for nm in produced_order
        if nm not in consumed_set
        and not _is_weight_val(ir_graph.values.get(nm))
    ]
    if not leaves and ir_graph.nodes:
        leaves = [nm for nm in ir_graph.nodes[-1].outputs if nm is not None]
    return tuple(leaves)


def _rope_aux_input_names(ir_graph: MeshIRGraph) -> set[str]:
    """Identify RoPE cos/sin lookup table inputs (non-differentiable constant embeddings)."""
    aux: set[str] = set()
    for node in ir_graph.nodes:
        if _classify_node_family(node) == "rope":
            for extra in node.inputs[1:]:
                if extra is not None:
                    aux.add(extra)
    return aux


def _resolve_wrt_inputs(
    ir_graph: MeshIRGraph,
    wrt_inputs: Sequence[str] | None,
) -> tuple[str, ...]:
    if wrt_inputs is not None:
        return tuple(dict.fromkeys(str(nm) for nm in wrt_inputs))

    produced: set[str] = {
        out for nd in ir_graph.nodes for out in nd.outputs if out is not None
    }
    rope_aux = _rope_aux_input_names(ir_graph)
    targets: list[str] = []
    seen: set[str] = set()
    for node in ir_graph.nodes:
        for inp in node.inputs:
            if inp is None or inp in seen or inp in produced or inp in rope_aux:
                continue
            val = ir_graph.values.get(inp)
            if val is not None and int(val.mg_dtype) in (MG_DTYPE_I32, MG_DTYPE_U32):
                continue
            seen.add(inp)
            targets.append(inp)
    return tuple(targets)


def _resolve_elementwise_op_name(node: IRNode) -> str:
    explicit = str(node.attrs.get("op_kind", "")).strip().lower()
    if explicit and explicit != "elementwise":
        return explicit
    tp = node.attrs.get("tile_program")
    if isinstance(tp, TileMonoidProgram) and tp.kind == "pointwise":
        tp_op = str(dict(tp.metadata).get("op_kind", "")).strip().lower()
        if tp_op:
            # Handle 2-input sub_op=2 convention if caller did not set op_kind.
            non_none_inps = [x for x in node.inputs if x is not None]
            if tp_op == "scale" and len(non_none_inps) >= 2 and _node_f(node, 0, 0.0) == 0.0:
                return "sub"
            return tp_op
    sub = _node_u(node, 1, MG_EW_ADD)
    non_none_inps = [x for x in node.inputs if x is not None]
    if sub == MG_EW_SCALE and len(non_none_inps) >= 2 and _node_f(node, 0, 0.0) == 0.0:
        return "sub"
    if sub == MG_EW_ADD_SCALE and len(non_none_inps) == 1:
        return "scale"
    return _EW_SUB_TO_NAME.get(sub, "add")


def _extract_rope_params(
    node: IRNode,
    values: Mapping[str, IRValue],
) -> tuple[int, int, int, bool]:
    attrs = node.attrs
    tp = attrs.get("tile_program")
    tp_meta = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "rope" else {}
    in0 = next((nm for nm in node.inputs if nm is not None), None)
    x_sh = values[in0].shape if (in0 is not None and in0 in values) else ()

    rows = int(attrs.get("rows", tp_meta.get("rows", 0)) or 0)
    num_heads = int(attrs.get("num_heads", attrs.get("num_q_heads", tp_meta.get("num_heads", 0))) or 0)
    head_dim = int(attrs.get("head_dim", tp_meta.get("head_dim", 0)) or 0)
    if len(x_sh) >= 3:
        rows = rows or int(math.prod(max(1, int(d)) for d in x_sh[:-2]))
        num_heads = num_heads or int(x_sh[-2])
        head_dim = head_dim or int(x_sh[-1])
    elif len(x_sh) == 2:
        rows = rows or int(x_sh[0])
        head_dim = head_dim or _node_u(node, 2) or 128
        num_heads = num_heads or max(1, int(x_sh[1]) // max(1, head_dim))
    rows = max(1, rows or _node_u(node, 0) or 1)
    num_heads = max(1, num_heads or _node_u(node, 1) or 1)
    head_dim = max(1, head_dim or _node_u(node, 2) or 64)
    inv = bool(attrs.get("inverse", attrs.get("rope_inverse", tp_meta.get("inverse", False))))
    return rows, num_heads, head_dim, inv


def _extract_repr_convert_params(
    node: IRNode,
    values: Mapping[str, IRValue],
) -> tuple[int, int, str, str, str, str, str, str]:
    attrs = node.attrs
    tp = attrs.get("tile_program")
    tp_meta = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "repr_convert" else {}
    in0 = next((nm for nm in node.inputs if nm is not None), None)
    x_sh = values[in0].shape if (in0 is not None and in0 in values) else ()
    _, sh_rows, sh_cols = _shape_rows_cols(x_sh, 1)

    rows = max(1, int(attrs.get("rows", _node_u(node, 0) or sh_rows) or sh_rows))
    cols = max(1, int(attrs.get("cols", _node_u(node, 1) or sh_cols) or sh_cols))
    op_kind = str(attrs.get("op_kind", "")).strip().lower()
    default_sb = "fwht64" if op_kind in ("ifwht64", "inv_fwht") else "identity"
    default_db = "fwht64" if op_kind in ("fwht64", "fwht") else "identity"

    sb = str(attrs.get("src_basis", tp_meta.get("src_basis", default_sb))).strip().lower()
    db = str(attrs.get("dst_basis", tp_meta.get("dst_basis", default_db))).strip().lower()
    sc = str(attrs.get("src_codomain", tp_meta.get("src_codomain", "bf16"))).strip().lower()
    dc = str(attrs.get("dst_codomain", tp_meta.get("dst_codomain", "bf16"))).strip().lower()
    sg = str(attrs.get("src_gauge", tp_meta.get("src_gauge", "unit"))).strip().lower()
    dg = str(attrs.get("dst_gauge", tp_meta.get("dst_gauge", "unit"))).strip().lower()
    return rows, cols, sb, db, sc, dc, sg, dg


def _extract_affine_scan_params(
    node: IRNode,
    values: Mapping[str, IRValue],
) -> tuple[int, int, int, bool, str]:
    attrs = node.attrs
    tp = attrs.get("tile_program")
    tp_meta = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "affine_scan" else {}

    non_none_inps = [nm for nm in node.inputs if nm is not None]
    out0 = next((nm for nm in node.outputs if nm is not None), None)
    data_nm = non_none_inps[1] if len(non_none_inps) >= 2 else (non_none_inps[0] if non_none_inps else None)
    ref_val = (values.get(out0) if out0 is not None else None) or (
        values.get(data_nm) if data_nm is not None else None
    )
    ref_sh = ref_val.shape if ref_val is not None else ()

    sh_b = int(math.prod(max(1, int(d)) for d in ref_sh[:-2])) if len(ref_sh) >= 3 else 1
    sh_l = int(ref_sh[-2]) if len(ref_sh) >= 2 else (int(ref_sh[0]) if ref_sh else 1)
    sh_d = int(ref_sh[-1]) if ref_sh else 64

    b_sz = max(1, int(attrs.get("batch", attrs.get("B", tp.batch if isinstance(tp, TileMonoidProgram) else sh_b)) or sh_b))
    l_sz = max(
        1,
        int(
            attrs.get(
                "seq_len",
                attrs.get("L", _node_u(node, 0) or (tp.m if isinstance(tp, TileMonoidProgram) else sh_l)),
            )
            or sh_l
        ),
    )
    d_sz = max(
        1,
        int(
            attrs.get(
                "d_state",
                attrs.get("D", _node_u(node, 1) or tp_meta.get("D_state", sh_d)),
            )
            or sh_d
        ),
    )

    op_kind = str(attrs.get("op_kind", "")).strip().lower()
    gm = str(attrs.get("scan_gain_mode", attrs.get("gain_mode", tp_meta.get("scan_gain_mode", "")))).strip().lower()
    if "is_block_scalar_gain" in attrs:
        is_scalar = bool(attrs["is_block_scalar_gain"])
    elif "is_block_scalar_gain" in tp_meta:
        is_scalar = bool(tp_meta["is_block_scalar_gain"])
    elif op_kind == "c2_diag" or gm in ("diag", "diagonal", "vector", "per_channel"):
        is_scalar = False
    elif len(non_none_inps) >= 2 and non_none_inps[0] in values:
        a_sh = values[non_none_inps[0]].shape
        is_scalar = bool(len(a_sh) == 0 or int(a_sh[-1]) == 1)
    else:
        is_scalar = True

    direction = str(
        attrs.get("scan_direction", attrs.get("direction", tp_meta.get("scan_direction", "forward")))
    ).strip().lower()
    if direction not in ("forward", "reverse"):
        direction = "forward"
    return b_sz, l_sz, d_sz, is_scalar, direction


def _extract_transfer_params(
    node: IRNode,
    values: Mapping[str, IRValue],
    *,
    default_ck: str = "",
) -> tuple[str, int, str, bool, int, int]:
    attrs = node.attrs
    tp = attrs.get("tile_program")
    tp_meta = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "transfer" else {}
    op_kind = str(attrs.get("op_kind", "")).strip().lower()
    raw_ck = (
        attrs.get("collective_kind")
        or (attrs.get("collective") if isinstance(attrs.get("collective"), str) else None)
        or (attrs.get("transfer_edge") if isinstance(attrs.get("transfer_edge"), str) else None)
        or tp_meta.get("collective_kind")
        or op_kind
    )
    ck = _TRANSFER_KIND_ALIASES.get(str(raw_ck or "").strip().lower(), "")
    if not ck:
        kind = int(node.kind)
        if default_ck:
            ck = _TRANSFER_KIND_ALIASES.get(default_ck.strip().lower(), default_ck)
        elif kind in (
            MG_OP_ALLREDUCE,
            MG_OP_CROSSING_SUM_NORM,
            MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
            MG_OP_LINEAR_PUBLISH,
            MG_OP_WCODEC_LINEAR_PUBLISH,
        ):
            ck = "all_reduce"
        elif kind == MG_OP_EP_RDMA_DISPATCH:
            ck = "all_to_all"
        elif kind == MG_OP_EP_RDMA_COMBINE:
            ck = "reduce_scatter"
        else:
            ck = "p2p"

    ws = max(1, int(attrs.get("world_size", attrs.get("tp_size", tp_meta.get("world_size", 2))) or 2))
    wc = str(attrs.get("wire_codec", tp_meta.get("wire_codec", "bf16"))).strip().lower() or "bf16"
    monoid_kind = str(attrs.get("monoid_kind", attrs.get("monoid", "c0_add"))).strip().lower()
    is_reduce = ck in ("all_reduce", "reduce_scatter")
    monoid_lin = (monoid_kind in ("c0_add", "c0_sum", "sum", "add", "overwrite")) if is_reduce else True
    is_lin = bool(tp_meta.get("is_linear_homomorphic", attrs.get("egraph_wire_hadamard_legal", monoid_lin))) and monoid_lin

    in0 = next((nm for nm in node.inputs if nm is not None), None)
    out0 = next((nm for nm in node.outputs if nm is not None), None)
    sh = (values[in0].shape if (in0 is not None and in0 in values) else ()) or (
        values[out0].shape if (out0 is not None and out0 in values) else ()
    )
    _, rows, cols = _shape_rows_cols(sh, _node_u(node, 0, 1))
    return ck, ws, wc, is_lin, rows, cols


def _derive_adjoint_transfer_edge(
    fwd_node: IRNode,
    ck: str,
    ws: int,
    wc: str,
    is_lin: bool,
    rows: int,
    cols: int,
) -> tuple[str, TileTransferEdge, CodecExpr, bool, TileTransferGraph | None]:
    """Compose ``fabric_flow_ir.adjoint_tile_transfer_edge`` to derive the exact transfer adjoint.

    Returns ``(adj_collective_kind, adj_edge, adj_wire_codec_expr, adj_hadamard_legal, adj_graph)``.
    """
    attrs = fwd_node.attrs
    raw_wc_expr = attrs.get("wire_codec_expr")
    explicit_edge = attrs.get("transfer_edge")

    if isinstance(explicit_edge, TileTransferEdge):
        fwd_edge = explicit_edge
        base_expr: CodecExpr = (
            raw_wc_expr
            if isinstance(raw_wc_expr, CodecExpr)
            else fwd_edge.wire_codec.to_codec_expr()
        )
    else:
        if isinstance(raw_wc_expr, CodecExpr):
            base_expr = raw_wc_expr
            wire_spec = WireCodecSpec.from_codec_expr(raw_wc_expr, name=wc)
        else:
            wire_spec = _WIRE_CODEC_SPEC_BY_NAME.get(wc, WIRE_CODEC_BF16)
            if wc not in _WIRE_CODEC_SPEC_BY_NAME:
                inferred = infer_wire_codec_expr(wc, -1.0, "fwht64" if "had" in wc else "identity")
                wire_spec = WireCodecSpec.from_codec_expr(inferred, name=wc)
            base_expr = wire_spec.to_codec_expr()

        if ck == "all_reduce":
            src_imap = TileIndexMap(TileIndexMapKind.CONTIGUOUS)
            dst_imap = TileIndexMap(TileIndexMapKind.CONTIGUOUS)
            monoid_kind = str(attrs.get("monoid_kind", "c0_add")).strip().lower()
        elif ck == "all_gather":
            src_imap = TileIndexMap(TileIndexMapKind.CONTIGUOUS)
            dst_imap = TileIndexMap(TileIndexMapKind.GATHER)
            monoid_kind = "overwrite"
        elif ck == "reduce_scatter":
            src_imap = TileIndexMap(TileIndexMapKind.SCATTER)
            dst_imap = TileIndexMap(TileIndexMapKind.CONTIGUOUS)
            monoid_kind = str(attrs.get("monoid_kind", "c0_add")).strip().lower()
        elif ck == "all_to_all":
            src_imap = TileIndexMap(TileIndexMapKind.GATHER)
            dst_imap = TileIndexMap(TileIndexMapKind.SCATTER)
            monoid_kind = "overwrite"
        else:  # broadcast or p2p
            src_imap = TileIndexMap(TileIndexMapKind.CONTIGUOUS)
            dst_imap = TileIndexMap(TileIndexMapKind.CONTIGUOUS)
            monoid_kind = "overwrite"

        is_had_wire = (
            ("had" in wc)
            or wire_spec.is_orthogonal
            or bool(attrs.get("egraph_wire_hadamard_legal", False))
        )
        src_basis = str(attrs.get("src_basis", "had64" if (is_had_wire and is_lin) else "id"))
        dst_basis = str(attrs.get("dst_basis", "had64" if (is_had_wire and is_lin) else "id"))
        skip_enc = bool(attrs.get("skip_encode_fwht", src_basis == "had64" and wire_spec.is_orthogonal and is_lin))
        skip_dec = bool(attrs.get("skip_decode_fwht", dst_basis == "had64" and wire_spec.is_orthogonal and is_lin))
        src_rank = int(attrs.get("src_rank", 0))
        dst_rank = int(attrs.get("dst_rank", 1 if ws > 1 else 0))
        edge_id = str(attrs.get("node_id", f"xfer_{ck}"))

        fwd_edge = TileTransferEdge(
            edge_id=f"{edge_id}_edge",
            src=Placement(0, src_rank),
            dst=Placement(0, dst_rank),
            num_rows=rows,
            row_elems=cols,
            wire_codec=wire_spec,
            monoid_kind=monoid_kind,
            src_index_map=src_imap,
            dst_index_map=dst_imap,
            src_basis=src_basis,
            dst_basis=dst_basis,
            skip_encode_fwht=skip_enc,
            skip_decode_fwht=skip_dec,
        )

    adj_raw = adjoint_tile_transfer_edge(fwd_edge)
    adj_edge: TileTransferEdge = adj_raw[0] if isinstance(adj_raw, tuple) else adj_raw

    si = adj_edge.src_index_map.kind
    di = adj_edge.dst_index_map.kind
    if si == TileIndexMapKind.SCATTER and di == TileIndexMapKind.CONTIGUOUS:
        adj_ck = "reduce_scatter"
    elif si == TileIndexMapKind.CONTIGUOUS and di == TileIndexMapKind.GATHER:
        adj_ck = "all_gather"
    elif si == TileIndexMapKind.GATHER and di == TileIndexMapKind.SCATTER:
        adj_ck = "all_to_all"
    elif ck in ("all_reduce", "broadcast") or adj_edge.monoid_kind.lower() in (
        "c0_add",
        "c0_sum",
        "sum",
        "add",
    ):
        adj_ck = "all_reduce"
    else:
        adj_ck = "p2p"

    adj_wc_expr = (
        base_expr
        if isinstance(raw_wc_expr, CodecExpr)
        else adj_edge.wire_codec.to_codec_expr()
    )
    adj_had_legal = bool(
        is_lin
        and (
            adj_edge.wire_codec.is_orthogonal
            or adj_edge.src_basis == "had64"
            or adj_edge.dst_basis == "had64"
            or bool(attrs.get("egraph_wire_hadamard_legal", False))
        )
    )

    raw_graph = attrs.get("transfer_graph")
    adj_graph = (
        adjoint_tile_transfer_graph(raw_graph)
        if isinstance(raw_graph, TileTransferGraph)
        else None
    )
    return adj_ck, adj_edge, adj_wc_expr, adj_had_legal, adj_graph


def _extract_rms_norm_params(
    node: IRNode,
    values: Mapping[str, IRValue],
) -> tuple[int, int, float, bool]:
    attrs = node.attrs
    tp = attrs.get("tile_program")
    tp_meta = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "rms_norm" else {}
    in0 = next((nm for nm in node.inputs if nm is not None), None)
    x_sh = values[in0].shape if (in0 is not None and in0 in values) else ()
    _, sh_rows, sh_cols = _shape_rows_cols(x_sh, 1)

    if int(node.kind) == MG_OP_CROSSING_SUM_NORM:
        rows = max(1, _node_u(node, 1) or sh_rows)
        dim = max(1, _node_u(node, 2) or sh_cols)
    else:
        rows = max(1, _node_u(node, 0) or sh_rows)
        dim = max(1, _node_u(node, 1) or sh_cols)
    eps = _node_f(node, 0, 0.0) or float(attrs.get("eps", tp_meta.get("eps", 1e-6)))
    gemma_offset = bool(attrs.get("gemma_offset", tp_meta.get("gemma_offset", False)))
    return rows, dim, eps, gemma_offset


# ============================================================================
# 3. Symbolic Reverse-Mode AD Emitter
# ============================================================================


class _ReverseModeEmitter:
    """Emits symbolic reverse-mode VJP ``IRNode``s directly into ``MeshIRGraph``."""

    def __init__(
        self,
        values: dict[str, IRValue],
        needs_grad: set[str],
        existing_node_ids: set[str],
    ) -> None:
        self.values: dict[str, IRValue] = values
        self.needs_grad: set[str] = needs_grad
        self.cot: dict[str, str] = {}
        self.bwd_nodes: list[IRNode] = []
        self._used_node_ids: set[str] = set(existing_node_ids)
        self._bwd_counter: int = 0

    def fresh_value_name(self, base: str) -> str:
        if base not in self.values:
            return base
        i = 1
        while f"{base}_{i}" in self.values:
            i += 1
        return f"{base}_{i}"

    def fresh_node_id(self, stem: str) -> str:
        idx = self._bwd_counter
        self._bwd_counter += 1
        cand = f"bwd_{idx}_{stem}"
        while cand in self._used_node_ids:
            idx += 1
            cand = f"bwd_{idx}_{stem}"
        self._used_node_ids.add(cand)
        return cand

    def register_grad_value(
        self,
        base_name: str,
        template_name: str | None,
        *,
        fallback_shape: tuple[int, ...] = (),
        fallback_dtype: int = MG_DTYPE_BF16,
    ) -> str:
        name = self.fresh_value_name(base_name)
        tmpl = self.values.get(template_name) if template_name is not None else None
        self.values[name] = _make_grad_value(
            name,
            tmpl,
            fallback_shape=fallback_shape,
            fallback_dtype=fallback_dtype,
        )
        return name

    def accum_cot(self, val_nm: str, grad_nm: str) -> None:
        """Accumulate cotangent ``grad_nm`` into ``cot[val_nm]`` (emits lifted add on fan-out)."""
        if val_nm not in self.cot:
            self.cot[val_nm] = grad_nm
            return

        prev_nm = self.cot[val_nm]
        sum_nm = self.register_grad_value(
            f"d_{val_nm}_acc",
            val_nm if val_nm in self.values else grad_nm,
        )
        sh = self.values[sum_nm].shape
        mg_dt = self.values[sum_nm].mg_dtype
        numel, rows, cols = _shape_rows_cols(sh, 1)
        atom = _mg_dtype_to_atom(mg_dt)
        prog = lift_pointwise_to_tile_ir(
            numel,
            "add",
            rows=rows,
            cols=cols,
            in_atom=atom,
            out_atom=atom,
        )
        nid = self.fresh_node_id(f"accum_{val_nm}")
        self.bwd_nodes.append(
            IRNode(
                kind=MG_OP_ELEMENTWISE,
                mg_dtype=mg_dt,
                inputs=[prev_nm, grad_nm],
                outputs=[sum_nm],
                u=[numel, MG_EW_ADD, 0, 0, 0, 0, 0, 0],
                attrs={
                    "ad_phase": "bwd",
                    "op_kind": "add",
                    "node_id": nid,
                    "ad_accum_for": val_nm,
                    "tile_program": prog,
                },
            )
        )
        self.cot[val_nm] = sum_nm

    def emit_vjp(self, fwd_node: IRNode) -> None:
        """Emit exact symbolic VJP nodes for one forward ``IRNode``."""
        non_none_outs = [o for o in fwd_node.outputs if o is not None]
        if not non_none_outs or not any(o in self.cot for o in non_none_outs):
            return

        fam = _classify_node_family(fwd_node)
        if fam == "linear":
            self._emit_linear_vjp(fwd_node)
        elif fam == "linear_dx":
            self._emit_linear_dx_vjp(fwd_node)
        elif fam == "linear_dw":
            self._emit_linear_dw_vjp(fwd_node)
        elif fam == "gate_up_act":
            self._emit_gate_up_act_vjp(fwd_node)
        elif fam == "gated_act":
            self._emit_gated_act_vjp(fwd_node)
        elif fam == "bias_add":
            self._emit_bias_add_vjp(fwd_node)
        elif fam == "transpose":
            self._emit_transpose_vjp(fwd_node)
        elif fam == "concat":
            self._emit_concat_vjp(fwd_node)
        elif fam == "elementwise":
            self._emit_elementwise_vjp(fwd_node)
        elif fam == "rope":
            self._emit_rope_vjp(fwd_node)
        elif fam == "repr_convert":
            self._emit_repr_convert_vjp(fwd_node)
        elif fam == "affine_scan":
            self._emit_affine_scan_vjp(fwd_node)
        elif fam == "transfer":
            self._emit_transfer_vjp(fwd_node)
        elif fam == "rms_norm":
            self._emit_rms_norm_vjp(fwd_node)

    def _emit_contract_bwd_node(
        self,
        *,
        kind: int,
        op_kind: str,
        lhs_nm: str,
        rhs_nm: str,
        out_base: str,
        template_nm: str | None,
        a_shape: tuple[int, int],
        b_shape: tuple[int, int],
        out_shape: tuple[int, int],
        u_dims: tuple[int, int, int],
        trans_a: bool,
        trans_b: bool,
        fallback_dtype: int,
        stem: str,
    ) -> str:
        """Emit a lifted backward contraction (``MG_OP_LINEAR`` / ``LINEAR_DX`` / ``LINEAR_DW``)."""
        out_nm = self.register_grad_value(
            out_base,
            template_nm,
            fallback_shape=out_shape,
            fallback_dtype=fallback_dtype,
        )
        lhs_val = self.values.get(lhs_nm)
        in_dt = lhs_val.mg_dtype if lhs_val is not None else fallback_dtype
        in_atom = _mg_dtype_to_atom(in_dt)
        out_dt = self.values[out_nm].mg_dtype
        out_atom = _mg_dtype_to_atom(out_dt)
        k_reduce = max(1, int(u_dims[2]))
        n_out = max(1, int(u_dims[1]))
        ec = TensorContract.from_matmul(
            a_shape,
            b_shape,
            trans_a=trans_a,
            trans_b=trans_b,
            a_domain=MixedTensorDomain.uniform(k_reduce, in_atom),
            b_domain=MixedTensorDomain.uniform(k_reduce, in_atom),
        )
        ec = dc_replace(ec, trans_a=trans_a, trans_b=trans_b)
        tp = lift_contract_to_tile_ir(
            ec,
            out_domain=MixedTensorDomain.uniform(n_out, out_atom),
        )
        nid = self.fresh_node_id(stem)
        self.bwd_nodes.append(
            IRNode(
                kind=kind,
                mg_dtype=out_dt,
                inputs=[lhs_nm, rhs_nm],
                outputs=[out_nm],
                u=[int(u_dims[0]), int(u_dims[1]), int(u_dims[2]), 0, 0, 0, 0, 0],
                attrs={
                    "ad_phase": "bwd",
                    "op_kind": op_kind,
                    "node_id": nid,
                    "contract": ec,
                    "tile_program": tp,
                },
            )
        )
        return out_nm

    def _emit_bias_reduce_bwd_node(
        self,
        *,
        dy_nm: str,
        b_nm: str,
        rows: int,
        cols: int,
        fallback_dtype: int,
    ) -> str:
        """Emit row-sum bias gradient ``db = sum_rows(dY)``."""
        db_nm = self.register_grad_value(
            f"d_{b_nm}",
            b_nm,
            fallback_shape=(cols,),
            fallback_dtype=fallback_dtype,
        )
        dy_val = self.values.get(dy_nm)
        dy_atom = _mg_dtype_to_atom(dy_val.mg_dtype if dy_val is not None else fallback_dtype)
        db_atom = _mg_dtype_to_atom(self.values[db_nm].mg_dtype)
        db_tp = lift_pointwise_to_tile_ir(
            cols,
            "bias_bwd",
            rows=1,
            cols=cols,
            in_atom=dy_atom,
            out_atom=db_atom,
        )
        nid_db = self.fresh_node_id(f"bias_bwd_{b_nm}")
        self.bwd_nodes.append(
            IRNode(
                kind=MG_OP_ELEMENTWISE,
                mg_dtype=self.values[db_nm].mg_dtype,
                inputs=[dy_nm],
                outputs=[db_nm],
                u=[cols, MG_EW_ADD, rows, 0, 0, 0, 0, 0],
                attrs={
                    "ad_phase": "bwd",
                    "op_kind": "bias_bwd",
                    "reduce_rows": rows,
                    "cols": cols,
                    "node_id": nid_db,
                    "tile_program": db_tp,
                },
            )
        )
        return db_nm

    # ---- 1. Linear & LinearPublish: Y = Publish?(X @ W^T + b?) (M, N, K) ----
    def _emit_linear_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        x_nm = fwd_node.inputs[0] if len(fwd_node.inputs) > 0 else None
        w_nm = fwd_node.inputs[1] if len(fwd_node.inputs) > 1 else None
        b_nm = fwd_node.inputs[2] if len(fwd_node.inputs) > 2 else None

        x_val = self.values.get(x_nm) if x_nm is not None else None
        w_val = self.values.get(w_nm) if w_nm is not None else None
        y_val = self.values.get(out_nm)
        dy_val = self.values.get(dy_nm)

        ec_fwd = fwd_node.attrs.get("contract")
        tp_fwd = fwd_node.attrs.get("tile_program")
        if isinstance(ec_fwd, TensorContract):
            m_dim = max(1, int(ec_fwd.total_batch) * int(ec_fwd.M))
            n_dim = max(1, int(ec_fwd.N))
            k_dim = max(1, int(ec_fwd.K))
        elif isinstance(tp_fwd, TileMonoidProgram) and tp_fwd.kind in ("gemm", "contract"):
            m_dim = max(1, int(tp_fwd.batch) * int(tp_fwd.m))
            n_dim = max(1, int(tp_fwd.n))
            k_dim = max(1, int(tp_fwd.k))
        else:
            x_sh = x_val.shape if x_val is not None else ()
            w_sh = w_val.shape if w_val is not None else ()
            y_sh = y_val.shape if y_val is not None else ()
            m_dim = max(1, _node_u(fwd_node, 0) or (int(math.prod(x_sh[:-1])) if len(x_sh) >= 2 else 1))
            n_dim = max(1, _node_u(fwd_node, 1) or (int(w_sh[0]) if len(w_sh) >= 2 else (int(y_sh[-1]) if y_sh else 1)))
            k_dim = max(1, _node_u(fwd_node, 2) or (int(x_sh[-1]) if x_sh else (int(w_sh[1]) if len(w_sh) >= 2 else 1)))

        dy_dt = dy_val.mg_dtype if dy_val is not None else int(fwd_node.mg_dtype)

        # Compose publish transfer adjoint BEFORE local dX / dW when op publishes across ranks
        eff_dy_nm = dy_nm
        if _has_publish_transfer(fwd_node):
            eff_dy_nm = self._emit_transfer_bwd_node(
                fwd_node=fwd_node,
                in_grad_nm=dy_nm,
                template_nm=out_nm,
                out_base=f"d_{out_nm}_pub",
                stem_suffix=f"publish_{out_nm}",
                default_ck="all_reduce",
                shape_override=(m_dim, n_dim),
            )

        # dX = dY @ W  ->  (M, N) @ (N, K) = (M, K), trans_a=False, trans_b=False
        if x_nm is not None and x_nm in self.needs_grad and w_nm is not None:
            dx_nm = self._emit_contract_bwd_node(
                kind=MG_OP_LINEAR_DX,
                op_kind="linear_dx",
                lhs_nm=eff_dy_nm,
                rhs_nm=w_nm,
                out_base=f"d_{x_nm}",
                template_nm=x_nm,
                a_shape=(m_dim, n_dim),
                b_shape=(n_dim, k_dim),
                out_shape=(m_dim, k_dim),
                u_dims=(m_dim, k_dim, n_dim),
                trans_a=False,
                trans_b=False,
                fallback_dtype=dy_dt,
                stem=f"linear_dx_{x_nm}",
            )
            self.accum_cot(x_nm, dx_nm)

        # dW = dY^T @ X  ->  (N, M) @ (M, K) = (N, K), trans_a=True, trans_b=False
        if w_nm is not None and w_nm in self.needs_grad and x_nm is not None:
            dw_nm = self._emit_contract_bwd_node(
                kind=MG_OP_LINEAR_DW,
                op_kind="linear_dw",
                lhs_nm=eff_dy_nm,
                rhs_nm=x_nm,
                out_base=f"d_{w_nm}",
                template_nm=w_nm,
                a_shape=(m_dim, n_dim),
                b_shape=(m_dim, k_dim),
                out_shape=(n_dim, k_dim),
                u_dims=(n_dim, k_dim, m_dim),
                trans_a=True,
                trans_b=False,
                fallback_dtype=dy_dt,
                stem=f"linear_dw_{w_nm}",
            )
            self.accum_cot(w_nm, dw_nm)

        # Optional bias gradient db = sum_m(dY)
        if b_nm is not None and b_nm in self.needs_grad:
            db_nm = self._emit_bias_reduce_bwd_node(
                dy_nm=eff_dy_nm,
                b_nm=b_nm,
                rows=m_dim,
                cols=n_dim,
                fallback_dtype=dy_dt,
            )
            self.accum_cot(b_nm, db_nm)

    # ---- 1b. Double-Backward (2nd-Order VJP) for MG_OP_LINEAR_DX: Z = A @ B ----
    def _emit_linear_dx_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dz_nm = self.cot[out_nm]
        a_nm = fwd_node.inputs[0] if len(fwd_node.inputs) > 0 else None
        b_nm = fwd_node.inputs[1] if len(fwd_node.inputs) > 1 else None
        if a_nm is None or b_nm is None:
            return

        a_val = self.values.get(a_nm)
        b_val = self.values.get(b_nm)
        z_val = self.values.get(out_nm)
        dz_val = self.values.get(dz_nm)
        a_sh = a_val.shape if a_val is not None else ()
        b_sh = b_val.shape if b_val is not None else ()
        z_sh = z_val.shape if z_val is not None else ()

        # Z:(M_o, N_o) = A:(M_o, K_r) @ B:(K_r, N_o), u = [M_o, N_o, K_r]
        m_o = max(1, _node_u(fwd_node, 0) or (int(math.prod(a_sh[:-1])) if len(a_sh) >= 2 else 1))
        n_o = max(1, _node_u(fwd_node, 1) or (int(b_sh[-1]) if len(b_sh) >= 2 else (int(z_sh[-1]) if z_sh else 1)))
        k_r = max(1, _node_u(fwd_node, 2) or (int(a_sh[-1]) if a_sh else (int(b_sh[0]) if len(b_sh) >= 2 else 1)))
        dz_dt = dz_val.mg_dtype if dz_val is not None else int(fwd_node.mg_dtype)

        # dA = dZ @ B^T  ->  (M_o, N_o) @ (K_r, N_o)^T = (M_o, K_r) via MG_OP_LINEAR
        if a_nm in self.needs_grad:
            da_nm = self._emit_contract_bwd_node(
                kind=MG_OP_LINEAR,
                op_kind="linear",
                lhs_nm=dz_nm,
                rhs_nm=b_nm,
                out_base=f"d_{a_nm}",
                template_nm=a_nm,
                a_shape=(m_o, n_o),
                b_shape=(k_r, n_o),
                out_shape=(m_o, k_r),
                u_dims=(m_o, k_r, n_o),
                trans_a=False,
                trans_b=True,
                fallback_dtype=dz_dt,
                stem=f"linear_dx_da_{a_nm}",
            )
            self.accum_cot(a_nm, da_nm)

        # dB = A^T @ dZ  ->  (M_o, K_r)^T @ (M_o, N_o) = (K_r, N_o) via MG_OP_LINEAR_DW
        if b_nm in self.needs_grad:
            db_nm = self._emit_contract_bwd_node(
                kind=MG_OP_LINEAR_DW,
                op_kind="linear_dw",
                lhs_nm=a_nm,
                rhs_nm=dz_nm,
                out_base=f"d_{b_nm}",
                template_nm=b_nm,
                a_shape=(m_o, k_r),
                b_shape=(m_o, n_o),
                out_shape=(k_r, n_o),
                u_dims=(k_r, n_o, m_o),
                trans_a=True,
                trans_b=False,
                fallback_dtype=dz_dt,
                stem=f"linear_dx_db_{b_nm}",
            )
            self.accum_cot(b_nm, db_nm)

    # ---- 1c. Double-Backward (2nd-Order VJP) for MG_OP_LINEAR_DW: Z = A^T @ B ----
    def _emit_linear_dw_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dz_nm = self.cot[out_nm]
        a_nm = fwd_node.inputs[0] if len(fwd_node.inputs) > 0 else None
        b_nm = fwd_node.inputs[1] if len(fwd_node.inputs) > 1 else None
        if a_nm is None or b_nm is None:
            return

        a_val = self.values.get(a_nm)
        b_val = self.values.get(b_nm)
        z_val = self.values.get(out_nm)
        dz_val = self.values.get(dz_nm)
        a_sh = a_val.shape if a_val is not None else ()
        b_sh = b_val.shape if b_val is not None else ()
        z_sh = z_val.shape if z_val is not None else ()

        # Z:(M_o, N_o) = A:(K_r, M_o)^T @ B:(K_r, N_o), u = [M_o, N_o, K_r]
        m_o = max(1, _node_u(fwd_node, 0) or (int(a_sh[-1]) if len(a_sh) >= 2 else (int(z_sh[0]) if z_sh else 1)))
        n_o = max(1, _node_u(fwd_node, 1) or (int(b_sh[-1]) if len(b_sh) >= 2 else (int(z_sh[-1]) if z_sh else 1)))
        k_r = max(1, _node_u(fwd_node, 2) or (int(math.prod(a_sh[:-1])) if len(a_sh) >= 2 else 1))
        dz_dt = dz_val.mg_dtype if dz_val is not None else int(fwd_node.mg_dtype)

        # dA = B @ dZ^T  ->  (K_r, N_o) @ (M_o, N_o)^T = (K_r, M_o) via MG_OP_LINEAR
        if a_nm in self.needs_grad:
            da_nm = self._emit_contract_bwd_node(
                kind=MG_OP_LINEAR,
                op_kind="linear",
                lhs_nm=b_nm,
                rhs_nm=dz_nm,
                out_base=f"d_{a_nm}",
                template_nm=a_nm,
                a_shape=(k_r, n_o),
                b_shape=(m_o, n_o),
                out_shape=(k_r, m_o),
                u_dims=(k_r, m_o, n_o),
                trans_a=False,
                trans_b=True,
                fallback_dtype=dz_dt,
                stem=f"linear_dw_da_{a_nm}",
            )
            self.accum_cot(a_nm, da_nm)

        # dB = A @ dZ  ->  (K_r, M_o) @ (M_o, N_o) = (K_r, N_o) via MG_OP_LINEAR_DX
        if b_nm in self.needs_grad:
            db_nm = self._emit_contract_bwd_node(
                kind=MG_OP_LINEAR_DX,
                op_kind="linear_dx",
                lhs_nm=a_nm,
                rhs_nm=dz_nm,
                out_base=f"d_{b_nm}",
                template_nm=b_nm,
                a_shape=(k_r, m_o),
                b_shape=(m_o, n_o),
                out_shape=(k_r, n_o),
                u_dims=(k_r, n_o, m_o),
                trans_a=False,
                trans_b=False,
                fallback_dtype=dz_dt,
                stem=f"linear_dw_db_{b_nm}",
            )
            self.accum_cot(b_nm, db_nm)

    # ---- 1d. Fused MG_OP_GATE_UP_ACT (SwiGLU / GeGLU) & Standalone Gated Activations ----
    def _emit_gated_act_pair_bwd(
        self,
        *,
        dy_nm: str,
        gate_nm: str,
        up_nm: str,
        act_name: str,
        need_gate: bool,
        need_up: bool,
    ) -> tuple[str | None, str | None]:
        """Decompose VJP of ``Y = act(G) * U`` into lifted pointwise ops ``(dG, dU)``."""
        is_gelu = act_name in ("gelu", "geglu")
        unary_name = "gelu" if is_gelu else "silu"
        unary_ew = MG_EW_GELU if is_gelu else MG_EW_SILU

        du_nm: str | None = None
        if need_up:
            act_g_nm = self._emit_pointwise_bwd_node(
                inputs=[gate_nm],
                out_base=f"{gate_nm}_{unary_name}",
                template_nm=gate_nm,
                ew_sub=unary_ew,
                op_name=unary_name,
            )
            du_nm = self._emit_pointwise_bwd_node(
                inputs=[dy_nm, act_g_nm],
                out_base=f"d_{up_nm}_glu",
                template_nm=up_nm,
                ew_sub=MG_EW_MUL,
                op_name="mul",
            )

        dg_nm: str | None = None
        if need_gate:
            d_act_g_nm = self._emit_pointwise_bwd_node(
                inputs=[dy_nm, up_nm],
                out_base=f"d_{gate_nm}_act",
                template_nm=gate_nm,
                ew_sub=MG_EW_MUL,
                op_name="mul",
            )
            dg_nm = self._emit_pointwise_bwd_node(
                inputs=[d_act_g_nm, gate_nm],
                out_base=f"d_{gate_nm}_{unary_name}",
                template_nm=gate_nm,
                ew_sub=MG_EW_MUL,
                op_name=f"{unary_name}_bwd",
                extra_attrs={"bwd_of": unary_name},
            )
        return dg_nm, du_nm

    def _emit_gated_act_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        inps = [x for x in fwd_node.inputs if x is not None]
        if len(inps) < 2:
            return
        gate_nm, up_nm = inps[0], inps[1]
        need_g = gate_nm in self.needs_grad
        need_u = up_nm in self.needs_grad
        if not need_g and not need_u:
            return
        act_raw = str(fwd_node.attrs.get("act_kind", fwd_node.attrs.get("op_kind", "swiglu"))).strip().lower()
        dg_nm, du_nm = self._emit_gated_act_pair_bwd(
            dy_nm=dy_nm,
            gate_nm=gate_nm,
            up_nm=up_nm,
            act_name=act_raw,
            need_gate=need_g,
            need_up=need_u,
        )
        if dg_nm is not None:
            self.accum_cot(gate_nm, dg_nm)
        if du_nm is not None:
            self.accum_cot(up_nm, du_nm)

    def _emit_gate_up_act_vjp(self, fwd_node: IRNode) -> None:
        """Exact VJP for fused ``MG_OP_GATE_UP_ACT``: ``Y = act(X @ W_g^T) * (X @ W_u^T)``."""
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        x_nm = fwd_node.inputs[0] if len(fwd_node.inputs) > 0 else None
        wg_nm = fwd_node.inputs[1] if len(fwd_node.inputs) > 1 else None
        wu_nm = fwd_node.inputs[2] if len(fwd_node.inputs) > 2 else None
        if x_nm is None or wg_nm is None or wu_nm is None:
            return

        need_x = x_nm in self.needs_grad
        need_wg = wg_nm in self.needs_grad
        need_wu = wu_nm in self.needs_grad
        if not (need_x or need_wg or need_wu):
            return

        x_val = self.values.get(x_nm)
        wg_val = self.values.get(wg_nm)
        y_val = self.values.get(out_nm)
        dy_val = self.values.get(dy_nm)
        x_sh = x_val.shape if x_val is not None else ()
        wg_sh = wg_val.shape if wg_val is not None else ()
        y_sh = y_val.shape if y_val is not None else ()

        m_dim = max(1, _node_u(fwd_node, 0) or (int(math.prod(x_sh[:-1])) if len(x_sh) >= 2 else 1))
        n_dim = max(1, _node_u(fwd_node, 1) or (int(wg_sh[0]) if len(wg_sh) >= 2 else (int(y_sh[-1]) if y_sh else 1)))
        k_dim = max(1, _node_u(fwd_node, 2) or (int(x_sh[-1]) if x_sh else (int(wg_sh[1]) if len(wg_sh) >= 2 else 1)))
        act_code = _node_u(fwd_node, 3, 1)
        act_raw = str(fwd_node.attrs.get("act_kind", "silu" if act_code == 1 else "gelu")).strip().lower()
        dy_dt = dy_val.mg_dtype if dy_val is not None else int(fwd_node.mg_dtype)

        # Recompute G = X @ W_g^T and U = X @ W_u^T in bwd so the fused op is self-contained
        gate_nm = self._emit_contract_bwd_node(
            kind=MG_OP_LINEAR,
            op_kind="linear",
            lhs_nm=x_nm,
            rhs_nm=wg_nm,
            out_base=f"{out_nm}_gate_recomp",
            template_nm=out_nm,
            a_shape=(m_dim, k_dim),
            b_shape=(n_dim, k_dim),
            out_shape=(m_dim, n_dim),
            u_dims=(m_dim, n_dim, k_dim),
            trans_a=False,
            trans_b=True,
            fallback_dtype=dy_dt,
            stem=f"gate_recomp_{out_nm}",
        )
        up_nm = self._emit_contract_bwd_node(
            kind=MG_OP_LINEAR,
            op_kind="linear",
            lhs_nm=x_nm,
            rhs_nm=wu_nm,
            out_base=f"{out_nm}_up_recomp",
            template_nm=out_nm,
            a_shape=(m_dim, k_dim),
            b_shape=(n_dim, k_dim),
            out_shape=(m_dim, n_dim),
            u_dims=(m_dim, n_dim, k_dim),
            trans_a=False,
            trans_b=True,
            fallback_dtype=dy_dt,
            stem=f"up_recomp_{out_nm}",
        )

        need_dg = need_x or need_wg
        need_du = need_x or need_wu
        dg_nm, du_nm = self._emit_gated_act_pair_bwd(
            dy_nm=dy_nm,
            gate_nm=gate_nm,
            up_nm=up_nm,
            act_name=act_raw,
            need_gate=need_dg,
            need_up=need_du,
        )

        if dg_nm is not None:
            if need_x:
                dxg_nm = self._emit_contract_bwd_node(
                    kind=MG_OP_LINEAR_DX,
                    op_kind="linear_dx",
                    lhs_nm=dg_nm,
                    rhs_nm=wg_nm,
                    out_base=f"d_{x_nm}_gate",
                    template_nm=x_nm,
                    a_shape=(m_dim, n_dim),
                    b_shape=(n_dim, k_dim),
                    out_shape=(m_dim, k_dim),
                    u_dims=(m_dim, k_dim, n_dim),
                    trans_a=False,
                    trans_b=False,
                    fallback_dtype=dy_dt,
                    stem=f"gate_dx_{x_nm}",
                )
                self.accum_cot(x_nm, dxg_nm)
            if need_wg:
                dwg_nm = self._emit_contract_bwd_node(
                    kind=MG_OP_LINEAR_DW,
                    op_kind="linear_dw",
                    lhs_nm=dg_nm,
                    rhs_nm=x_nm,
                    out_base=f"d_{wg_nm}",
                    template_nm=wg_nm,
                    a_shape=(m_dim, n_dim),
                    b_shape=(m_dim, k_dim),
                    out_shape=(n_dim, k_dim),
                    u_dims=(n_dim, k_dim, m_dim),
                    trans_a=True,
                    trans_b=False,
                    fallback_dtype=dy_dt,
                    stem=f"gate_dw_{wg_nm}",
                )
                self.accum_cot(wg_nm, dwg_nm)

        if du_nm is not None:
            if need_x:
                dxu_nm = self._emit_contract_bwd_node(
                    kind=MG_OP_LINEAR_DX,
                    op_kind="linear_dx",
                    lhs_nm=du_nm,
                    rhs_nm=wu_nm,
                    out_base=f"d_{x_nm}_up",
                    template_nm=x_nm,
                    a_shape=(m_dim, n_dim),
                    b_shape=(n_dim, k_dim),
                    out_shape=(m_dim, k_dim),
                    u_dims=(m_dim, k_dim, n_dim),
                    trans_a=False,
                    trans_b=False,
                    fallback_dtype=dy_dt,
                    stem=f"up_dx_{x_nm}",
                )
                self.accum_cot(x_nm, dxu_nm)
            if need_wu:
                dwu_nm = self._emit_contract_bwd_node(
                    kind=MG_OP_LINEAR_DW,
                    op_kind="linear_dw",
                    lhs_nm=du_nm,
                    rhs_nm=x_nm,
                    out_base=f"d_{wu_nm}",
                    template_nm=wu_nm,
                    a_shape=(m_dim, n_dim),
                    b_shape=(m_dim, k_dim),
                    out_shape=(n_dim, k_dim),
                    u_dims=(n_dim, k_dim, m_dim),
                    trans_a=True,
                    trans_b=False,
                    fallback_dtype=dy_dt,
                    stem=f"up_dw_{wu_nm}",
                )
                self.accum_cot(wu_nm, dwu_nm)

    # ---- 1e. Bias Add: Y[m, n] = X[m, n] + b[n] ----
    def _emit_bias_add_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        inps = [x for x in fwd_node.inputs if x is not None]
        if not inps:
            return
        x_nm = inps[0]
        b_nm = inps[1] if len(inps) > 1 else None

        if x_nm in self.needs_grad:
            self.accum_cot(x_nm, dy_nm)

        if b_nm is not None and b_nm in self.needs_grad:
            ba = fwd_node.attrs.get("bias_add")
            dy_val = self.values.get(dy_nm)
            y_val = self.values.get(out_nm)
            ref_sh = (dy_val.shape if dy_val is not None else ()) or (y_val.shape if y_val is not None else ())
            _, sh_rows, sh_cols = _shape_rows_cols(ref_sh, 1)
            if isinstance(ba, Mapping):
                rows = max(1, int(ba.get("rows", sh_rows) or sh_rows))
                cols = max(1, int(ba.get("cols", sh_cols) or sh_cols))
            else:
                rows = max(1, _node_u(fwd_node, 0) or sh_rows)
                cols = max(1, _node_u(fwd_node, 1) or sh_cols)
            dy_dt = dy_val.mg_dtype if dy_val is not None else int(fwd_node.mg_dtype)
            db_nm = self._emit_bias_reduce_bwd_node(
                dy_nm=dy_nm,
                b_nm=b_nm,
                rows=rows,
                cols=cols,
                fallback_dtype=dy_dt,
            )
            self.accum_cot(b_nm, db_nm)

    # ---- 1f. Transpose: Y = transpose(X) -> dX = transpose(dY) ----
    def _emit_transpose_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        x_nm = next((nm for nm in fwd_node.inputs if nm is not None), None)
        if x_nm is None or x_nm not in self.needs_grad:
            return

        x_val = self.values.get(x_nm)
        dy_val = self.values.get(dy_nm)
        x_sh = x_val.shape if x_val is not None else ()
        dy_sh = dy_val.shape if dy_val is not None else ()
        dx_nm = self.register_grad_value(
            f"d_{x_nm}",
            x_nm,
            fallback_shape=tuple(reversed(dy_sh)) if len(dy_sh) == 2 else x_sh,
            fallback_dtype=dy_val.mg_dtype if dy_val is not None else int(fwd_node.mg_dtype),
        )
        dx_val = self.values[dx_nm]
        a_dim = _node_u(fwd_node, 0) or (int(x_sh[0]) if len(x_sh) >= 2 else 1)
        b_dim = _node_u(fwd_node, 1) or (int(x_sh[1]) if len(x_sh) >= 2 else 1)
        c_tail = _node_u(fwd_node, 2, 1) or (int(math.prod(x_sh[2:])) if len(x_sh) > 2 else 1)
        eb = _node_u(fwd_node, 3) or _dtype_elem_bytes(dx_val.mg_dtype)
        u4 = _node_u(fwd_node, 4, 0)

        # Adjoint of [A, B, C_tail] -> [B, A, C_tail] is [B, A, C_tail] -> [A, B, C_tail]
        numel, rows, cols = _shape_rows_cols(dx_val.shape, max(1, a_dim * b_dim * c_tail))
        atom = _mg_dtype_to_atom(dx_val.mg_dtype)
        prog = lift_pointwise_to_tile_ir(
            numel,
            "transpose",
            rows=rows,
            cols=cols,
            in_atom=atom,
            out_atom=atom,
        )
        bwd_attrs: dict[str, Any] = {
            "ad_phase": "bwd",
            "op_kind": "transpose",
            "node_id": self.fresh_node_id(f"transpose_bwd_{x_nm}"),
            "tile_program": prog,
        }
        raw_perm = fwd_node.attrs.get("perm")
        if isinstance(raw_perm, (tuple, list)) and raw_perm:
            inv_perm = [0] * len(raw_perm)
            for i_p, p_idx in enumerate(raw_perm):
                inv_perm[int(p_idx)] = i_p
            bwd_attrs["perm"] = tuple(inv_perm)
        if "dim0" in fwd_node.attrs and "dim1" in fwd_node.attrs:
            bwd_attrs["dim0"] = int(fwd_node.attrs["dim0"])
            bwd_attrs["dim1"] = int(fwd_node.attrs["dim1"])

        self.bwd_nodes.append(
            IRNode(
                kind=MG_OP_TRANSPOSE,
                mg_dtype=dx_val.mg_dtype,
                inputs=[dy_nm],
                outputs=[dx_nm],
                u=[b_dim, a_dim, c_tail, eb, u4, 0, 0, 0],
                attrs=bwd_attrs,
            )
        )
        self.accum_cot(x_nm, dx_nm)

    # ---- 1g. Concat: Y = concat([X_0, ..., X_{k-1}], dim) -> slice cotangents ----
    def _emit_concat_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        inps = [nm for nm in fwd_node.inputs if nm is not None]
        if not inps:
            return

        out_val = self.values.get(out_nm)
        dy_val = self.values.get(dy_nm)
        out_sh = (out_val.shape if out_val is not None else ()) or (dy_val.shape if dy_val is not None else ())
        ndim = len(out_sh)

        if "dim" in fwd_node.attrs or "concat_dim" in fwd_node.attrs:
            raw_dim = int(fwd_node.attrs.get("dim", fwd_node.attrs.get("concat_dim", -1)))
            concat_dim = (raw_dim + ndim) if (raw_dim < 0 and ndim > 0) else max(0, raw_dim)
        elif ndim > 0 and all(nm in self.values and len(self.values[nm].shape) == ndim for nm in inps):
            inferred_dim = ndim - 1
            for ax in range(ndim):
                if (
                    sum(int(self.values[nm].shape[ax]) for nm in inps) == int(out_sh[ax])
                    and all(
                        all(int(self.values[nm].shape[j]) == int(out_sh[j]) for j in range(ndim) if j != ax)
                        for nm in inps
                    )
                ):
                    inferred_dim = ax
                    break
            concat_dim = inferred_dim
        else:
            concat_dim = max(0, ndim - 1)

        offset = 0
        for idx_inp, inp_nm in enumerate(inps):
            inp_val = self.values.get(inp_nm)
            if inp_val is not None and concat_dim < len(inp_val.shape):
                sz = int(inp_val.shape[concat_dim])
            elif idx_inp in (0, 1) and _node_u(fwd_node, 1 + idx_inp) > 0:
                sz = _node_u(fwd_node, 1 + idx_inp)
            else:
                sz = 1

            if inp_nm in self.needs_grad:
                dx_nm = self.register_grad_value(
                    f"d_{inp_nm}_slice",
                    inp_nm,
                    fallback_shape=inp_val.shape if inp_val is not None else out_sh,
                    fallback_dtype=dy_val.mg_dtype if dy_val is not None else int(fwd_node.mg_dtype),
                )
                dx_val = self.values[dx_nm]
                numel, rows, cols = _shape_rows_cols(dx_val.shape, max(1, sz))
                atom = _mg_dtype_to_atom(dx_val.mg_dtype)
                prog = lift_pointwise_to_tile_ir(
                    numel,
                    "slice",
                    rows=rows,
                    cols=cols,
                    in_atom=atom,
                    out_atom=atom,
                )
                nid = self.fresh_node_id(f"concat_slice_{inp_nm}")
                self.bwd_nodes.append(
                    IRNode(
                        kind=MG_OP_ELEMENTWISE,
                        mg_dtype=dx_val.mg_dtype,
                        inputs=[dy_nm],
                        outputs=[dx_nm],
                        u=[numel, MG_EW_COPY, offset, sz, concat_dim, 0, 0, 0],
                        attrs={
                            "ad_phase": "bwd",
                            "op_kind": "slice",
                            "bwd_of": "concat",
                            "concat_dim": concat_dim,
                            "slice_dim": concat_dim,
                            "slice_offset": offset,
                            "slice_size": sz,
                            "tile_slice_op": {
                                "dim": concat_dim,
                                "offset": offset,
                                "size": sz,
                            },
                            "node_id": nid,
                            "tile_program": prog,
                        },
                    )
                )
                self.accum_cot(inp_nm, dx_nm)

            offset += sz

    # ---- 2. Elementwise / Pointwise ----
    def _emit_pointwise_bwd_node(
        self,
        *,
        inputs: list[str | None],
        out_base: str,
        template_nm: str,
        ew_sub: int,
        op_name: str,
        alpha: float = 1.0,
        beta: float = 0.0,
        extra_attrs: Mapping[str, Any] | None = None,
    ) -> str:
        out_nm = self.register_grad_value(out_base, template_nm)
        out_val = self.values[out_nm]
        numel, rows, cols = _shape_rows_cols(out_val.shape, 1)
        atom = _mg_dtype_to_atom(out_val.mg_dtype)
        prog = lift_pointwise_to_tile_ir(
            numel,
            op_name,
            rows=rows,
            cols=cols,
            in_atom=atom,
            out_atom=atom,
            alpha=alpha,
            beta=beta,
        )
        nid = self.fresh_node_id(f"{op_name}_{out_nm}")
        attrs: dict[str, Any] = {
            "ad_phase": "bwd",
            "op_kind": op_name,
            "node_id": nid,
            "tile_program": prog,
        }
        if extra_attrs:
            attrs.update(extra_attrs)
        self.bwd_nodes.append(
            IRNode(
                kind=MG_OP_ELEMENTWISE,
                mg_dtype=out_val.mg_dtype,
                inputs=inputs,
                outputs=[out_nm],
                u=[numel, ew_sub, 0, 0, 0, 0, 0, 0],
                f=[float(alpha), float(beta), 0.0, 0.0],
                attrs=attrs,
            )
        )
        return out_nm

    def _emit_elementwise_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        ew_op = _resolve_elementwise_op_name(fwd_node)
        inps = [x for x in fwd_node.inputs if x is not None]
        if not inps:
            return

        if ew_op == "add":
            a_nm = inps[0]
            b_nm = inps[1] if len(inps) > 1 else None
            if a_nm in self.needs_grad:
                self.accum_cot(a_nm, dy_nm)
            if b_nm is not None and b_nm in self.needs_grad:
                self.accum_cot(b_nm, dy_nm)
            return

        if ew_op == "copy":
            if inps[0] in self.needs_grad:
                self.accum_cot(inps[0], dy_nm)
            return

        if ew_op == "sub":
            a_nm = inps[0]
            b_nm = inps[1] if len(inps) > 1 else None
            if a_nm in self.needs_grad:
                self.accum_cot(a_nm, dy_nm)
            if b_nm is not None and b_nm in self.needs_grad:
                neg_dy = self._emit_pointwise_bwd_node(
                    inputs=[dy_nm],
                    out_base=f"d_{b_nm}_neg",
                    template_nm=b_nm,
                    ew_sub=MG_EW_SCALE,
                    op_name="scale",
                    alpha=-1.0,
                )
                self.accum_cot(b_nm, neg_dy)
            return

        if ew_op == "mul":
            a_nm = inps[0]
            b_nm = inps[1] if len(inps) > 1 else None
            if a_nm in self.needs_grad and b_nm is not None:
                da_nm = self._emit_pointwise_bwd_node(
                    inputs=[dy_nm, b_nm],
                    out_base=f"d_{a_nm}_mul",
                    template_nm=a_nm,
                    ew_sub=MG_EW_MUL,
                    op_name="mul",
                )
                self.accum_cot(a_nm, da_nm)
            if b_nm is not None and b_nm in self.needs_grad:
                db_nm = self._emit_pointwise_bwd_node(
                    inputs=[dy_nm, a_nm],
                    out_base=f"d_{b_nm}_mul",
                    template_nm=b_nm,
                    ew_sub=MG_EW_MUL,
                    op_name="mul",
                )
                self.accum_cot(b_nm, db_nm)
            return

        if ew_op == "scale":
            x_nm = inps[0]
            alpha = _node_f(fwd_node, 0, float(fwd_node.attrs.get("alpha", 1.0)))
            if x_nm in self.needs_grad:
                dx_nm = self._emit_pointwise_bwd_node(
                    inputs=[dy_nm],
                    out_base=f"d_{x_nm}_scale",
                    template_nm=x_nm,
                    ew_sub=MG_EW_SCALE,
                    op_name="scale",
                    alpha=alpha,
                )
                self.accum_cot(x_nm, dx_nm)
            return

        if ew_op in ("add_scale", "res_scale"):
            a_nm = inps[0]
            b_nm = inps[1] if len(inps) > 1 else None
            alpha = _node_f(fwd_node, 0, float(fwd_node.attrs.get("alpha", 1.0)))
            if a_nm in self.needs_grad:
                self.accum_cot(a_nm, dy_nm)
            if b_nm is not None and b_nm in self.needs_grad:
                db_nm = self._emit_pointwise_bwd_node(
                    inputs=[dy_nm],
                    out_base=f"d_{b_nm}_scale",
                    template_nm=b_nm,
                    ew_sub=MG_EW_SCALE,
                    op_name="scale",
                    alpha=alpha,
                )
                self.accum_cot(b_nm, db_nm)
            return

        # Unary nonlinear activations: silu, gelu, relu, tanh, sigmoid, softcap
        x_nm = inps[0]
        if x_nm in self.needs_grad:
            bwd_op_name = f"{ew_op}_bwd"
            dx_nm = self._emit_pointwise_bwd_node(
                inputs=[dy_nm, x_nm],
                out_base=f"d_{x_nm}_{ew_op}",
                template_nm=x_nm,
                ew_sub=MG_EW_MUL,
                op_name=bwd_op_name,
                alpha=_node_f(fwd_node, 0, 1.0),
                extra_attrs={"bwd_of": ew_op},
            )
            self.accum_cot(x_nm, dx_nm)

    # ---- 3. RoPE: exact orthogonal adjoint RoPE_inv ----
    def _emit_rope_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        x_nm = fwd_node.inputs[0] if fwd_node.inputs else None
        if x_nm is None or x_nm not in self.needs_grad:
            return

        rows, num_heads, head_dim, fwd_inv = _extract_rope_params(fwd_node, self.values)
        bwd_inv = not fwd_inv
        dx_nm = self.register_grad_value(f"d_{x_nm}", x_nm)
        atom = _mg_dtype_to_atom(self.values[dx_nm].mg_dtype)
        prog = lift_rope_to_tile_ir(
            rows,
            num_heads,
            head_dim,
            inverse=bwd_inv,
            atom=atom,
        )
        bwd_inputs: list[str | None] = [dy_nm, *fwd_node.inputs[1:]]
        nid = self.fresh_node_id(f"rope_inv_{x_nm}")
        self.bwd_nodes.append(
            IRNode(
                kind=MG_OP_HEAD_NORM_ROPE,
                mg_dtype=self.values[dx_nm].mg_dtype,
                inputs=bwd_inputs,
                outputs=[dx_nm],
                u=list(fwd_node.u),
                f=list(fwd_node.f),
                attrs={
                    "ad_phase": "bwd",
                    "op_kind": "rope",
                    "standalone_rope": True,
                    "node_id": nid,
                    "rows": rows,
                    "num_heads": num_heads,
                    "head_dim": head_dim,
                    "inverse": bwd_inv,
                    "rope_inverse": bwd_inv,
                    "tile_program": prog,
                },
            )
        )
        self.accum_cot(x_nm, dx_nm)

    # ---- 4. ReprConvert / FWHT64: swap src <-> dst (H^T = H) ----
    def _emit_repr_convert_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        x_nm = next((nm for nm in fwd_node.inputs if nm is not None), None)
        if x_nm is None or x_nm not in self.needs_grad:
            return

        rows, cols, sb, db, sc, dc, sg, dg = _extract_repr_convert_params(fwd_node, self.values)
        dx_nm = self.register_grad_value(f"d_{x_nm}", x_nm)
        prog = lift_repr_convert_to_tile_ir(
            rows,
            cols,
            src_basis=db,
            dst_basis=sb,
            src_codomain=dc,
            dst_codomain=sc,
            src_gauge=dg,
            dst_gauge=sg,
        )
        nid = self.fresh_node_id(f"repr_convert_adj_{x_nm}")
        self.bwd_nodes.append(
            IRNode(
                kind=int(fwd_node.kind) if int(fwd_node.kind) in _REPR_CONVERT_KINDS else MG_OP_QUANT_MATERIALIZE,
                mg_dtype=self.values[dx_nm].mg_dtype,
                inputs=[dy_nm],
                outputs=[dx_nm],
                u=[rows, cols, 0, 0, 0, 0, 0, 0],
                attrs={
                    "ad_phase": "bwd",
                    "op_kind": "repr_convert",
                    "node_id": nid,
                    "rows": rows,
                    "cols": cols,
                    "src_basis": db,
                    "dst_basis": sb,
                    "src_codomain": dc,
                    "dst_codomain": sc,
                    "src_gauge": dg,
                    "dst_gauge": sg,
                    "tile_program": prog,
                },
            )
        )
        self.accum_cot(x_nm, dx_nm)

    # ---- 5. C2 Affine Scan: h_t = a_t * h_{t-1} + b_t ----
    def _emit_affine_scan_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        non_none = [nm for nm in fwd_node.inputs if nm is not None]
        if not non_none:
            return
        if len(non_none) >= 2:
            a_nm: str | None = non_none[0]
            b_nm: str = non_none[1]
        else:
            a_nm = None
            b_nm = non_none[0]

        need_b = b_nm in self.needs_grad
        need_a = a_nm is not None and a_nm in self.needs_grad
        if not need_b and not need_a:
            return

        b_sz, l_sz, d_sz, is_scalar, fwd_dir = _extract_affine_scan_params(fwd_node, self.values)
        rev_dir = "reverse" if fwd_dir == "forward" else "forward"

        # Reverse-direction C2 affine scan for db: db_t = a_{t+1} * db_{t+1} + dY_t
        db_nm = self.register_grad_value(
            f"d_{b_nm}",
            b_nm,
            fallback_shape=(b_sz, l_sz, d_sz) if b_sz > 1 else (l_sz, d_sz),
            fallback_dtype=int(fwd_node.mg_dtype),
        )
        db_atom = _mg_dtype_to_atom(self.values[db_nm].mg_dtype)
        rev_prog = lift_affine_scan_to_tile_ir(
            b_sz,
            l_sz,
            d_sz,
            is_block_scalar_gain=is_scalar,
            direction=rev_dir,
            atom=db_atom,
        )
        scan_inputs: list[str | None] = [a_nm, dy_nm] if a_nm is not None else [dy_nm]
        nid_db = self.fresh_node_id(f"affine_scan_rev_{b_nm}")
        self.bwd_nodes.append(
            IRNode(
                kind=MG_OP_RECURRENT_CARRY_STEP,
                mg_dtype=self.values[db_nm].mg_dtype,
                inputs=scan_inputs,
                outputs=[db_nm],
                u=[l_sz, d_sz, b_sz, 0, 0, 0, 0, 0],
                attrs={
                    "ad_phase": "bwd",
                    "op_kind": "c2_affine_scan",
                    "node_id": nid_db,
                    "affine_scan": True,
                    "batch": b_sz,
                    "seq_len": l_sz,
                    "d_state": d_sz,
                    "is_block_scalar_gain": is_scalar,
                    "scan_gain_mode": "scalar" if is_scalar else "diag",
                    "scan_direction": rev_dir,
                    "direction": rev_dir,
                    "tile_program": rev_prog,
                },
            )
        )
        if need_b:
            self.accum_cot(b_nm, db_nm)

        # da_t = db_t * h_{t-1} (elementwise multiply with shifted forward state)
        if need_a and a_nm is not None:
            a_val = self.values.get(a_nm)
            reduce_scalar = bool(
                is_scalar and a_val is not None and a_val.shape and int(a_val.shape[-1]) == 1
            )
            da_nm = self._emit_pointwise_bwd_node(
                inputs=[db_nm, out_nm],
                out_base=f"d_{a_nm}",
                template_nm=a_nm,
                ew_sub=MG_EW_MUL,
                op_name="mul",
                extra_attrs={
                    "scan_shift": -1,
                    "reduce_d_to_scalar": reduce_scalar,
                },
            )
            self.accum_cot(a_nm, da_nm)

    # ---- 6. Collective / Transfer Adjoints (via fabric_flow_ir.adjoint_tile_transfer_edge) ----
    def _emit_transfer_bwd_node(
        self,
        *,
        fwd_node: IRNode,
        in_grad_nm: str,
        template_nm: str,
        out_base: str,
        stem_suffix: str,
        default_ck: str = "",
        shape_override: tuple[int, int] | None = None,
    ) -> str:
        """Emit a first-class backward ``TransferNode`` derived via ``adjoint_tile_transfer_edge``."""
        ck, ws, wc, is_lin, rows, cols = _extract_transfer_params(
            fwd_node, self.values, default_ck=default_ck
        )
        if shape_override is not None:
            rows = max(1, int(shape_override[0]))
            cols = max(1, int(shape_override[1]))

        adj_ck, adj_edge, adj_wc_expr, adj_had_legal, adj_graph = _derive_adjoint_transfer_edge(
            fwd_node, ck, ws, wc, is_lin, rows, cols
        )
        dx_nm = self.register_grad_value(
            out_base,
            template_nm,
            fallback_shape=(rows, cols),
            fallback_dtype=int(fwd_node.mg_dtype),
        )
        dx_dt = self.values[dx_nm].mg_dtype
        atom = _mg_dtype_to_atom(dx_dt)
        prog = _build_transfer_tile_program(
            adj_ck,
            rows,
            cols,
            world_size=ws,
            wire_codec=wc,
            is_linear_homomorphic=is_lin,
            in_atom=atom,
            out_atom=atom,
        )
        bwd_kind = (
            MG_OP_ALLREDUCE
            if adj_ck == "all_reduce" or int(fwd_node.kind) not in _TRANSFER_KINDS
            else int(fwd_node.kind)
        )
        nid = self.fresh_node_id(f"transfer_{adj_ck}_{stem_suffix}")
        bwd_attrs: dict[str, Any] = {
            "ad_phase": "bwd",
            "op_kind": "transfer",
            "node_id": nid,
            "adjoint_of_transfer": True,
            "collective": True,
            "collective_kind": adj_ck,
            "fwd_collective_kind": ck,
            "world_size": ws,
            "wire_codec": wc,
            "wire_codec_expr": adj_wc_expr,
            "transfer_edge": adj_edge,
            "src_rank": int(adj_edge.src.device_id),
            "dst_rank": int(adj_edge.dst.device_id),
            "src_basis": adj_edge.src_basis,
            "dst_basis": adj_edge.dst_basis,
            "skip_encode_fwht": adj_edge.skip_encode_fwht,
            "skip_decode_fwht": adj_edge.skip_decode_fwht,
            "egraph_wire_hadamard_legal": adj_had_legal,
            "tile_program": prog,
        }
        if adj_graph is not None:
            bwd_attrs["transfer_graph"] = adj_graph
        self.bwd_nodes.append(
            IRNode(
                kind=bwd_kind,
                mg_dtype=dx_dt,
                inputs=[in_grad_nm],
                outputs=[dx_nm],
                u=[rows * cols, rows, cols, 0, 0, 0, 0, 0],
                attrs=bwd_attrs,
            )
        )
        return dx_nm

    def _emit_transfer_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]
        x_nm = next((nm for nm in fwd_node.inputs if nm is not None), None)
        if x_nm is None or x_nm not in self.needs_grad:
            return

        dx_nm = self._emit_transfer_bwd_node(
            fwd_node=fwd_node,
            in_grad_nm=dy_nm,
            template_nm=x_nm,
            out_base=f"d_{x_nm}",
            stem_suffix=x_nm,
        )
        self.accum_cot(x_nm, dx_nm)

    # ---- 7. RMSNorm & CrossingSumNorm: Y = RMSNorm(Transfer?(X), W) ----
    def _emit_rms_norm_vjp(self, fwd_node: IRNode) -> None:
        out_nm = next((o for o in fwd_node.outputs if o is not None and o in self.cot), None)
        if out_nm is None:
            return
        dy_nm = self.cot[out_nm]

        # MG_OP_RMS_NORM inputs may be [X, None, W] (optional residual at slot 1) or [X, W]
        x_nm = fwd_node.inputs[0] if len(fwd_node.inputs) > 0 else None
        res_nm: str | None = None
        w_nm: str | None = None
        if len(fwd_node.inputs) >= 3:
            res_nm = fwd_node.inputs[1]
            w_nm = fwd_node.inputs[2]
        elif len(fwd_node.inputs) == 2:
            w_nm = fwd_node.inputs[1]

        if x_nm is None:
            return
        need_x = x_nm in self.needs_grad or (res_nm is not None and res_nm in self.needs_grad)
        need_w = w_nm is not None and w_nm in self.needs_grad
        if not need_x and not need_w:
            return

        rows, dim, eps, gemma_offset = _extract_rms_norm_params(fwd_node, self.values)
        is_crossing = _has_crossing_transfer(fwd_node)
        dx_nm = self.register_grad_value(
            f"d_{x_nm}_norm" if is_crossing else f"d_{x_nm}",
            x_nm,
            fallback_shape=(rows, dim),
            fallback_dtype=int(fwd_node.mg_dtype),
        )
        dx_dt = self.values[dx_nm].mg_dtype
        in_atom = _mg_dtype_to_atom(self.values[dy_nm].mg_dtype if dy_nm in self.values else dx_dt)
        out_atom = _mg_dtype_to_atom(dx_dt)

        bwd_inputs: list[str | None] = [dy_nm, x_nm, w_nm] if w_nm is not None else [dy_nm, x_nm]
        bwd_outputs: list[str | None] = [dx_nm]
        dw_nm: str | None = None
        if w_nm is not None:
            dw_nm = self.register_grad_value(
                f"d_{w_nm}",
                w_nm,
                fallback_shape=(dim,),
                fallback_dtype=dx_dt,
            )
            bwd_outputs.append(dw_nm)

        bwd_tp = lift_rms_norm_to_tile_ir(
            rows,
            dim,
            eps=eps,
            gemma_offset=gemma_offset,
            in_atom=in_atom,
            out_atom=out_atom,
            name=f"rms_norm_bwd_r{rows}_d{dim}",
        )
        nid = self.fresh_node_id(f"rms_norm_bwd_{x_nm}")
        self.bwd_nodes.append(
            IRNode(
                kind=MG_OP_RMS_NORM_BWD,
                mg_dtype=dx_dt,
                inputs=bwd_inputs,
                outputs=bwd_outputs,
                u=[rows, dim, 0, 0, 0, 0, 0, 0],
                f=[float(eps), 0.0, 0.0, 0.0],
                attrs={
                    "ad_phase": "bwd",
                    "op_kind": "rms_norm_bwd",
                    "node_id": nid,
                    "eps": float(eps),
                    "gemma_offset": bool(gemma_offset),
                    "rms_norm_bwd": {
                        "rows": rows,
                        "dim": dim,
                        "eps": float(eps),
                        "gemma_offset": bool(gemma_offset),
                    },
                    "tile_program": bwd_tp,
                },
            )
        )

        # Compose inter-rank crossing transfer adjoint AFTER RMSNorm backward
        eff_dx_nm = dx_nm
        if is_crossing and need_x:
            eff_dx_nm = self._emit_transfer_bwd_node(
                fwd_node=fwd_node,
                in_grad_nm=dx_nm,
                template_nm=x_nm,
                out_base=f"d_{x_nm}",
                stem_suffix=f"crossing_{x_nm}",
                default_ck="all_reduce",
                shape_override=(rows, dim),
            )

        if x_nm in self.needs_grad:
            self.accum_cot(x_nm, eff_dx_nm)
        if res_nm is not None and res_nm in self.needs_grad:
            self.accum_cot(res_nm, eff_dx_nm)
        if need_w and w_nm is not None and dw_nm is not None:
            self.accum_cot(w_nm, dw_nm)


# ============================================================================
# 4. WaveArenaIR-Driven Activation Rematerialization Pass
# ============================================================================


def _collect_saved_activations(
    nodes: Sequence[IRNode],
    fwd_produced_order: Sequence[str],
) -> tuple[str, ...]:
    """Return forward intermediates consumed by any backward or remat node."""
    bwd_consumed: set[str] = set()
    for node in nodes:
        if node.attrs.get("ad_phase") in ("bwd", "remat"):
            for inp in node.inputs:
                if inp is not None:
                    bwd_consumed.add(inp)
    return tuple(nm for nm in fwd_produced_order if nm in bwd_consumed)


def _apply_wave_arena_rematerialization(
    fwd_bwd_graph: MeshIRGraph,
    node_arch: NodeArch,
    *,
    fwd_producer_by_val: Mapping[str, IRNode],
    fwd_produced_order: Sequence[str],
    external_inputs: Sequence[str],
    output_names: Sequence[str],
    memory_budget_bytes: int,
) -> tuple[tuple[str, ...], int]:
    """Run ``WaveArenaIR`` under ``memory_budget_bytes`` and splice remat clones for evicted pure ops."""
    solved = compile_to_solved_tile_graph(
        fwd_bwd_graph,
        node_arch,
        input_names=list(external_inputs),
        output_names=list(output_names),
        memory_budget_bytes=int(memory_budget_bytes),
    )
    evicted_ids = solved.arena_plan.checkpoint_ids
    if not evicted_ids:
        return (), 0

    evicted_set = set(evicted_ids)
    saved_set = set(_collect_saved_activations(fwd_bwd_graph.nodes, fwd_produced_order))
    used_node_ids = {
        str(nd.attrs["node_id"])
        for nd in fwd_bwd_graph.nodes
        if "node_id" in nd.attrs
    }

    remat_values: list[str] = []
    remat_name_map: dict[str, str] = {}
    remat_val_to_node_id: dict[str, str] = {}
    remat_node_count = 0

    def _find_node_idx_by_id(nid: str) -> int | None:
        for i, nd in enumerate(fwd_bwd_graph.nodes):
            if str(nd.attrs.get("node_id", "")) == nid:
                return i
        return None

    def _collect_remat_ancestors(root_remat_val: str) -> list[str]:
        """Collect remat ancestor node IDs in topological order (ancestors before root)."""
        visited: set[str] = set()
        ordered_nids: list[str] = []

        def _dfs(r_val: str) -> None:
            nid = remat_val_to_node_id.get(r_val)
            if nid is None or nid in visited:
                return
            visited.add(nid)
            idx_cur = _find_node_idx_by_id(nid)
            if idx_cur is None:
                return
            for inp in fwd_bwd_graph.nodes[idx_cur].inputs:
                if inp is not None and inp in remat_val_to_node_id:
                    _dfs(inp)
            ordered_nids.append(nid)

        _dfs(root_remat_val)
        return ordered_nids

    # Process evicted saved activations in forward production order so pure chains
    # (e.g. RMSNorm -> SiLU) rematerialize producers before consumers.
    evicted_ordered = [nm for nm in fwd_produced_order if nm in evicted_set]

    for evicted_val in evicted_ordered:
        if evicted_val not in saved_set or evicted_val in remat_name_map:
            continue
        prod_node = fwd_producer_by_val.get(evicted_val)
        if prod_node is None or not _is_recomputable_pure_node(prod_node):
            continue

        # Check that every non-None input of prod_node is live (not evicted without a remat copy)
        prod_inps = [inp for inp in prod_node.inputs if inp is not None]
        if any(inp in evicted_set and inp not in remat_name_map for inp in prod_inps):
            continue

        # Locate the first backward consumer of evicted_val
        first_bwd_idx: int | None = None
        for idx, nd in enumerate(fwd_bwd_graph.nodes):
            if nd.attrs.get("ad_phase") == "bwd" and evicted_val in nd.inputs:
                first_bwd_idx = idx
                break
        if first_bwd_idx is None:
            continue

        # Build recomputed inputs; hoist any remat dependency placed after first_bwd_idx
        remat_inputs: list[str | None] = [
            remat_name_map.get(inp, inp) if inp is not None else None
            for inp in prod_node.inputs
        ]
        hoist_nids: list[str] = []
        hoist_seen: set[str] = set()
        for inp in remat_inputs:
            if inp is not None and inp in remat_val_to_node_id:
                for anc_nid in _collect_remat_ancestors(inp):
                    anc_idx = _find_node_idx_by_id(anc_nid)
                    if anc_idx is not None and anc_idx >= first_bwd_idx and anc_nid not in hoist_seen:
                        hoist_seen.add(anc_nid)
                        hoist_nids.append(anc_nid)

        if hoist_nids:
            # Verify all non-remat inputs of hoisted nodes are defined before first_bwd_idx
            def_idx_by_val: dict[str, int] = {}
            for i_pos, nd in enumerate(fwd_bwd_graph.nodes):
                for o_nm in nd.outputs:
                    if o_nm is not None and o_nm not in def_idx_by_val:
                        def_idx_by_val[o_nm] = i_pos
            can_hoist = True
            for h_nid in hoist_nids:
                h_idx = _find_node_idx_by_id(h_nid)
                if h_idx is None:
                    can_hoist = False
                    break
                for h_inp in fwd_bwd_graph.nodes[h_idx].inputs:
                    if h_inp is None or h_inp in remat_val_to_node_id:
                        continue
                    d_pos = def_idx_by_val.get(h_inp)
                    if d_pos is not None and d_pos >= first_bwd_idx:
                        can_hoist = False
                        break
                if not can_hoist:
                    break
            if not can_hoist:
                continue

            hoisted_nodes: list[IRNode] = []
            for h_nid in hoist_nids:
                h_idx = _find_node_idx_by_id(h_nid)
                if h_idx is not None:
                    hoisted_nodes.append(fwd_bwd_graph.nodes.pop(h_idx))
            # Re-locate first_bwd_idx after pops
            first_bwd_idx = next(
                idx
                for idx, nd in enumerate(fwd_bwd_graph.nodes)
                if nd.attrs.get("ad_phase") == "bwd" and evicted_val in nd.inputs
            )
            for h_nd in hoisted_nodes:
                fwd_bwd_graph.nodes.insert(first_bwd_idx, h_nd)
                first_bwd_idx += 1

        # Allocate rematerialized value name f"{evicted_val}__remat"
        base_remat_nm = f"{evicted_val}__remat"
        remat_nm = base_remat_nm
        suffix = 1
        while remat_nm in fwd_bwd_graph.values:
            remat_nm = f"{base_remat_nm}_{suffix}"
            suffix += 1
        orig_val = fwd_bwd_graph.values.get(evicted_val)
        fwd_bwd_graph.values[remat_nm] = _make_grad_value(
            remat_nm,
            orig_val,
        )

        remat_outputs: list[str | None] = [
            remat_nm if out == evicted_val else out
            for out in prod_node.outputs
        ]
        remat_nid = f"remat_{remat_node_count}_{evicted_val}"
        while remat_nid in used_node_ids:
            remat_nid = f"{remat_nid}_r"
        used_node_ids.add(remat_nid)

        remat_node = _clone_ir_node(
            prod_node,
            extra_attrs={
                "ad_phase": "remat",
                "remat_of": evicted_val,
                "node_id": remat_nid,
            },
        )
        remat_node.inputs = remat_inputs
        remat_node.outputs = remat_outputs

        # Splice immediately before first backward consumer and rewire backward consumers
        fwd_bwd_graph.nodes.insert(first_bwd_idx, remat_node)
        for nd in fwd_bwd_graph.nodes[first_bwd_idx + 1 :]:
            if nd.attrs.get("ad_phase") == "bwd":
                nd.inputs = [
                    remat_nm if inp == evicted_val else inp
                    for inp in nd.inputs
                ]

        remat_name_map[evicted_val] = remat_nm
        remat_val_to_node_id[remat_nm] = remat_nid
        remat_values.append(evicted_val)
        remat_node_count += 1

    return tuple(remat_values), remat_node_count


# ============================================================================
# 5. Public Entrypoint
# ============================================================================


def differentiate_mesh_ir_graph(
    ir_graph: MeshIRGraph,
    *,
    wrt_inputs: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    node_arch: NodeArch | None = None,
    memory_budget_bytes: int | None = None,
) -> DifferentiatedGraphResult:
    """Symbolically differentiate a ``MeshIRGraph`` via reverse-mode AD.

    Args:
        ir_graph: Forward ``MeshIRGraph`` (never mutated).
        wrt_inputs: Optional subset of input / weight value names to differentiate
            with respect to. Defaults to all differentiable graph inputs and weights.
        output_names: Optional output value names to seed cotangents ``d_<out>``.
            Defaults to leaf outputs of ``ir_graph``.
        node_arch: Optional target ``NodeArch`` used together with
            ``memory_budget_bytes`` for ``WaveArenaIR``-driven rematerialization.
        memory_budget_bytes: Optional peak activation arena cap in bytes. When
            provided with ``node_arch``, triggers ``WaveArenaIR`` checkpoint eviction
            and splices recomputed clones for evicted pure forward ops before their
            first backward consumer.

    Returns:
        A frozen ``DifferentiatedGraphResult`` whose ``fwd_bwd_graph`` is directly
        compilable by ``compile_to_solved_tile_graph``.
    """
    # Step 1: Clone forward graph without mutating caller & lift to TileMonoidPrograms
    cloned = _clone_mesh_ir_graph(ir_graph)
    _lift_cloned_forward_graph(cloned)
    fwd_node_count = len(cloned.nodes)

    topo_order = _topological_node_order(cloned)
    resolved_outputs = _resolve_output_names(cloned, output_names)
    target_wrt = _resolve_wrt_inputs(cloned, wrt_inputs)

    # Track forward producers and propagate needs_grad forward through the DAG
    fwd_producer_by_val: dict[str, IRNode] = {}
    fwd_produced_order: list[str] = []
    needs_grad: set[str] = set(target_wrt)
    rope_aux = _rope_aux_input_names(cloned)
    for idx in topo_order:
        nd = cloned.nodes[idx]
        for out in nd.outputs:
            if out is not None:
                if out not in fwd_producer_by_val:
                    fwd_produced_order.append(out)
                fwd_producer_by_val[out] = nd
        if any(
            inp is not None and inp not in rope_aux and inp in needs_grad
            for inp in nd.inputs
        ):
            for out in nd.outputs:
                if out is not None:
                    needs_grad.add(out)

    # Step 2: Reverse-mode symbolic differentiation in reverse topological order
    existing_node_ids = {
        str(nd.attrs["node_id"]) for nd in cloned.nodes if "node_id" in nd.attrs
    }
    emitter = _ReverseModeEmitter(cloned.values, needs_grad, existing_node_ids)

    cotangent_inputs: list[str] = []
    for out_nm in resolved_outputs:
        cot_nm = emitter.register_grad_value(f"d_{out_nm}", out_nm)
        emitter.cot[out_nm] = cot_nm
        cotangent_inputs.append(cot_nm)

    for idx in reversed(topo_order):
        emitter.emit_vjp(cloned.nodes[idx])

    bwd_node_count = len(emitter.bwd_nodes)
    fwd_bwd_nodes = list(cloned.nodes) + list(emitter.bwd_nodes)
    fwd_bwd_graph = MeshIRGraph(
        nodes=fwd_bwd_nodes,
        values=cloned.values,
        pass_log=list(cloned.pass_log) + ["tile_graph_ad:reverse_mode_vjp"],
        metadata={
            **cloned.metadata,
            "ad_differentiated": True,
            "cotangent_inputs": tuple(cotangent_inputs),
        },
    )

    input_grads: dict[str, str] = {
        nm: emitter.cot[nm] for nm in target_wrt if nm in emitter.cot
    }

    # Step 3: Optional WaveArenaIR-driven activation rematerialization
    remat_values: tuple[str, ...] = ()
    remat_node_count = 0
    if memory_budget_bytes is not None and node_arch is not None and fwd_bwd_graph.nodes:
        fwd_produced_set = set(fwd_produced_order)
        ext_inputs = [
            nm
            for nm, val in fwd_bwd_graph.values.items()
            if nm not in fwd_produced_set
            and not _is_weight_val(val)
            and nm not in set(input_grads.values())
        ]
        for cot_nm in cotangent_inputs:
            if cot_nm not in ext_inputs:
                ext_inputs.append(cot_nm)
        all_outputs = list(dict.fromkeys([*resolved_outputs, *input_grads.values()]))

        remat_values, remat_node_count = _apply_wave_arena_rematerialization(
            fwd_bwd_graph,
            node_arch,
            fwd_producer_by_val=fwd_producer_by_val,
            fwd_produced_order=fwd_produced_order,
            external_inputs=ext_inputs,
            output_names=all_outputs,
            memory_budget_bytes=int(memory_budget_bytes),
        )
        if remat_node_count > 0:
            fwd_bwd_graph.pass_log.append(
                f"tile_graph_ad:wave_arena_remat({remat_node_count})"
            )

    saved_activations = _collect_saved_activations(fwd_bwd_graph.nodes, fwd_produced_order)

    return DifferentiatedGraphResult(
        fwd_bwd_graph=fwd_bwd_graph,
        cotangent_inputs=tuple(cotangent_inputs),
        input_grads=input_grads,
        saved_activations=saved_activations,
        remat_values=remat_values,
        fwd_node_count=fwd_node_count,
        bwd_node_count=bwd_node_count,
        remat_node_count=remat_node_count,
    )


__all__ = [
    "DifferentiatedGraphResult",
    "differentiate_mesh_ir_graph",
]
