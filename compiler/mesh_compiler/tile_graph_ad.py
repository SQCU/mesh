# SPDX-License-Identifier: Apache-2.0
"""Table-Driven Algebraic Reverse-Mode AD & WaveArenaIR Rematerialization for ``MeshIRGraph``."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace as dc_replace
from typing import Any

from . import fabric_flow_ir as ff, numerics_ir as nir, tile_monoid_ir as tmi
from .algebra import RED_SUM_F32, REGISTRY as ALGEBRA_REGISTRY
from .codec_algebra import CodecExpr, DataDomain, infer_wire_codec_expr
from .contract_ir import MixedTensorDomain, TensorAtom, TensorContract
from .graph_lowering_dp import compile_to_solved_tile_graph
from .hardware_model import NodeArch
from .numerics_ir import IRNode, IRValue, MeshIRGraph
from .tile_monoid_ir import TileMonoidProgram


@dataclass(frozen=True)
class DifferentiatedGraphResult:
    fwd_bwd_graph: MeshIRGraph
    cotangent_inputs: tuple[str, ...]
    input_grads: dict[str, str]
    saved_activations: tuple[str, ...]
    remat_values: tuple[str, ...]
    fwd_node_count: int
    bwd_node_count: int
    remat_node_count: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "fwd_node_count": int(self.fwd_node_count), "bwd_node_count": int(self.bwd_node_count),
            "remat_node_count": int(self.remat_node_count), "total_node_count": len(self.fwd_bwd_graph.nodes),
            "cotangent_inputs": list(self.cotangent_inputs), "input_grads": dict(self.input_grads),
            "saved_activations": list(self.saved_activations), "remat_values": list(self.remat_values),
        }


_DTYPE_BYTES = {nir.MG_DTYPE_BF16: 2, nir.MG_DTYPE_F16: 2, nir.MG_DTYPE_F32: 4, nir.MG_DTYPE_I32: 4, nir.MG_DTYPE_U32: 4}
_EW_NAMES = {
    nir.MG_EW_ADD: "add", nir.MG_EW_MUL: "mul", nir.MG_EW_SCALE: "scale", nir.MG_EW_ADD_SCALE: "add_scale",
    nir.MG_EW_GELU: "gelu", nir.MG_EW_SILU: "silu", nir.MG_EW_RELU: "relu", nir.MG_EW_COPY: "copy",
    nir.MG_EW_RES_SCALE: "res_scale", nir.MG_EW_TANH: "tanh", nir.MG_EW_SOFTCAP: "softcap",
    nir.MG_EW_SIGMOID: "sigmoid", nir.MG_EW_SUB: "sub",
}
_XFER_ALIASES = {
    "all_reduce": "all_reduce", "allreduce": "all_reduce", "all_gather": "all_gather", "allgather": "all_gather",
    "reduce_scatter": "reduce_scatter", "reducescatter": "reduce_scatter", "all_to_all": "all_to_all",
    "alltoall": "all_to_all", "broadcast": "broadcast", "bcast": "broadcast", "p2p": "p2p", "send_recv": "p2p", "recv_send": "p2p",
}
_WIRE_SPECS = {
    "bf16": ff.WIRE_CODEC_BF16, "fp16": ff.WIRE_CODEC_BF16, "f16": ff.WIRE_CODEC_BF16,
    "had6_pk": ff.WIRE_CODEC_HAD6_PK, "had_int6_pk": ff.WIRE_CODEC_HAD6_PK, "had6": ff.WIRE_CODEC_HAD6_PK,
    "had8": ff.WIRE_CODEC_HAD8, "had_int8": ff.WIRE_CODEC_HAD8, "had8_gather": ff.WIRE_CODEC_HAD8_GATHER, "raw_u8": ff.WIRE_CODEC_RAW_U8,
}
_XFER_IMAPS = {
    "all_reduce": (ff.TileIndexMapKind.CONTIGUOUS, ff.TileIndexMapKind.CONTIGUOUS, True),
    "all_gather": (ff.TileIndexMapKind.CONTIGUOUS, ff.TileIndexMapKind.GATHER, False),
    "reduce_scatter": (ff.TileIndexMapKind.SCATTER, ff.TileIndexMapKind.CONTIGUOUS, True),
    "all_to_all": (ff.TileIndexMapKind.GATHER, ff.TileIndexMapKind.SCATTER, False),
}
_PUB_KINDS = frozenset({nir.MG_OP_LINEAR_PUBLISH, nir.MG_OP_WCODEC_LINEAR_PUBLISH})
_LIN_KINDS = frozenset({nir.MG_OP_LINEAR, nir.MG_OP_LINEAR_PUBLISH, nir.MG_OP_WCODEC_LINEAR, nir.MG_OP_WCODEC_LINEAR_PUBLISH})
_REPR_KINDS = frozenset({nir.MG_OP_ACT_WIRE_CODEC, nir.MG_OP_WIRE_TO_WCODEC_ACT, nir.MG_OP_QUANT_MATERIALIZE})
_XFER_KINDS = frozenset({nir.MG_OP_ALLREDUCE, nir.MG_OP_ROUTER_SUBSPACE_ALLREDUCE, nir.MG_OP_EP_RDMA_DISPATCH, nir.MG_OP_EP_RDMA_COMBINE})
_REMAT_FAMS = frozenset({"elementwise", "bias_add", "transpose", "concat", "gated_act", "rope", "rms_norm", "repr_convert"})

_mg_atom = lambda dt: TensorAtom.FP32 if int(dt) == nir.MG_DTYPE_F32 else TensorAtom.BF16
_u = lambda n, i, d=0: int(n.u[i]) if i < len(n.u) else d
_f = lambda n, i, d=0.0: float(n.f[i]) if i < len(n.f) else d
_is_weight = lambda v: v is not None and (int(v.buf_kind) == nir.MG_BUF_WEIGHT or v.domain == DataDomain.WEIGHT)


def _shape_rc(sh: tuple[int, ...], fb: int = 1) -> tuple[int, int, int]:
    if len(sh) >= 2:
        c = max(1, int(sh[-1]))
        r = max(1, int(math.prod(max(1, int(d)) for d in sh[:-1])))
        return r * c, r, c
    c = max(1, int(sh[0])) if sh else max(1, int(fb))
    return c, 1, c


def _has_xfer(node: IRNode, elig: bool) -> bool:
    if not elig:
        return False
    a = node.attrs
    if node.crossing_spec is not None or bool(a.get("transfer_edge") or a.get("collective") or a.get("collective_kind")):
        return True
    return int(a.get("world_size", a.get("tp_size", 1)) or 1) > 1 if ("world_size" in a or "tp_size" in a) else True


def _make_grad_val(
    name: str,
    tmpl: IRValue | None,
    *,
    shape: tuple[int, ...] = (),
    dtype: int = nir.MG_DTYPE_BF16,
    is_remat: bool = False,
) -> IRValue:
    sh = tuple(int(d) for d in (tmpl.shape if (tmpl is not None and tmpl.shape) else shape))
    dt = int(tmpl.mg_dtype if tmpl is not None else dtype)
    eb = _DTYPE_BYTES.get(dt, 2)
    nel = int(math.prod(max(1, d) for d in sh)) if sh else 0
    if tmpl is not None:
        if is_remat and tmpl.nbytes > 0 and sh == tmpl.shape and dt == int(tmpl.mg_dtype):
            nbytes = int(tmpl.nbytes)
        else:
            nbytes = nel * eb if nel > 0 else max(eb, int(tmpl.nbytes))
        return dc_replace(
            tmpl,
            name=name,
            shape=sh,
            mg_dtype=dt,
            nbytes=nbytes,
            buf_id=-1,
            buf_kind=nir.MG_BUF_ARENA,
            is_persistent=False,
            alias_of=None,
            alias_byte_off=0,
            tied_param_id=None,
            domain=tmpl.domain if is_remat else DataDomain.RESIDUAL_ACT,
            mem_scope=tmpl.mem_scope if is_remat else nir.MemScope.LOCAL_HBM,
        )
    return IRValue(
        name=name,
        shape=sh,
        mg_dtype=dt,
        nbytes=nel * eb if nel > 0 else eb,
        buf_kind=nir.MG_BUF_ARENA,
        is_persistent=False,
        domain=DataDomain.RESIDUAL_ACT,
    )


def _classify(node: IRNode) -> str:
    a, k = node.attrs, int(node.kind)
    ok = str(a.get("op_kind", "")).strip().lower()
    tp = a.get("tile_program")
    tpk = str(tp.kind).strip().lower() if isinstance(tp, TileMonoidProgram) else ""
    tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) else {}
    bid = int(getattr(nir, "MG_OP_BIAS_ADD", -1))
    return next((f for f, hit in (
        ("linear_dx", k == nir.MG_OP_LINEAR_DX or ok == "linear_dx"),
        ("linear_dw", k == nir.MG_OP_LINEAR_DW or ok == "linear_dw"),
        ("gate_up_act", k == nir.MG_OP_GATE_UP_ACT or "dual_contract_act" in a or ok == "gate_up_act"),
        ("linear", isinstance(a.get("contract"), TensorContract) or k in _LIN_KINDS or ok in ("linear", "gemm", "wcodec_linear", "linear_publish")),
        ("rms_norm", k == nir.MG_OP_CROSSING_SUM_NORM),
        ("transfer", k in _XFER_KINDS or bool(a.get("transfer_edge") or a.get("collective") or a.get("collective_kind")) or ok in _XFER_ALIASES or ok == "transfer" or tpk == "transfer"),
        ("bias_add", (bid >= 0 and k == bid) or "bias_add" in a or ok == "bias_add" or (tpk == "pointwise" and str(tpm.get("op_kind", "")).strip().lower() == "bias_add")),
        ("transpose", k == nir.MG_OP_TRANSPOSE or ok == "transpose"),
        ("concat", k == nir.MG_OP_CONCAT or ok == "concat"),
        ("gated_act", ok in ("swiglu", "geglu")),
        ("affine_scan", bool(a.get("affine_scan")) or "scan_gain_mode" in a or ok in ("affine_scan", "c2_affine_scan", "c2_scalar", "c2_diag") or tpk == "affine_scan"),
        ("recurrent_carry", k == nir.MG_OP_RECURRENT_CARRY_STEP or ok == "recurrent_carry" or tpk == "recurrent_carry"),
        ("rope", k == nir.MG_OP_HEAD_NORM_ROPE or ok == "rope" or tpk == "rope" or bool(a.get("standalone_rope"))),
        ("repr_convert", k in _REPR_KINDS or ok in ("repr_convert", "fwht64", "ifwht64", "fwht", "inv_fwht") or tpk == "repr_convert"),
        ("rms_norm", k == nir.MG_OP_RMS_NORM or ok == "rms_norm" or tpk == "rms_norm"),
        ("elementwise", k == nir.MG_OP_ELEMENTWISE or tpk == "pointwise" or ok in _EW_NAMES.values()),
    ) if hit), "other")


def _clone_node(nd: IRNode, extra: Mapping[str, Any] | None = None) -> IRNode:
    return IRNode(int(nd.kind), int(nd.mg_dtype), list(nd.inputs), list(nd.outputs), list(nd.u), list(nd.f), nd.crossing_spec, {**nd.attrs, **(extra or {})}, int(nd.region_id), int(nd.branch_id), dc_replace(nd.effects), nd.numerics, nd.cert)


def _topo_order(g: MeshIRGraph) -> list[int]:
    n = len(g.nodes)
    last_w: dict[str, int] = {}
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    indeg = [0] * n
    seen: set[tuple[int, int]] = set()
    for i, nd in enumerate(g.nodes):
        for inp in nd.inputs:
            if inp is not None and (s := last_w.get(inp)) is not None and s != i and (s, i) not in seen:
                seen.add((s, i))
                adj[s].append(i)
                indeg[i] += 1
        for o in nd.outputs:
            if o is not None:
                last_w[o] = i
    q, order = deque(i for i in range(n) if indeg[i] == 0), []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order + [i for i in range(n) if i not in set(order)]


def _transfer_prog(ck: str, r: int, c: int, ws: int, wc: str, lin: bool, ia: TensorAtom, oa: TensorAtom) -> TileMonoidProgram:
    r, c, ws = max(1, r), max(1, c), max(1, ws)
    ck = _XFER_ALIASES.get(ck.strip().lower(), "all_reduce")
    red, bas = ck in ("all_reduce", "reduce_scatter"), ("fwht64" if "had" in wc else "id")
    tin = tmi.TensorType("X", (1, r, c), MixedTensorDomain.uniform(c, ia, basis=bas), tmi.LayoutMorphism((1, r, c), (r * c, c, 1), elem_bytes=4 if ia is TensorAtom.FP32 else 2))
    tout = tmi.TensorType("Y", (1, r, c), MixedTensorDomain.uniform(c, oa, basis=bas), tmi.LayoutMorphism((1, r, c), (r * c, c, 1), elem_bytes=4 if oa is TensorAtom.FP32 else 2))
    meta = (("op_family", "transfer"), ("collective_kind", ck), ("wire_codec", wc), ("world_size", ws), ("is_linear_homomorphic", bool(lin)))
    mon = tmi.sum_monoid(r, c) if red else tmi.MonoidSpec(ALGEBRA_REGISTRY[RED_SUM_F32], "overwrite", ("out",), ((r, c),), 0, True, False)
    fold = tmi.MonoidFoldNode(f"transfer_{ck}_fold", "rank_blk", ws if red else 1, 1, mon, (tmi.MapCoordNode(f"transfer_{ck}", "X", ("row_idx", "col_idx"), "transfer", meta, tmi.AffineGuard.bounds(c)),))
    return TileMonoidProgram(f"transfer_{ck}_w{ws}_r{r}_c{c}", "transfer", 1, r, c, ws if red else 1, (tin,), fold, tmi.EpilogueNode(f"transfer_{ck}_ep", ("acc",) if red else ("out",), "transfer_epilogue", meta, tout), metadata=meta)


def _adj_transfer(nd: IRNode, ck: str, ws: int, wc: str, lin: bool, r: int, c: int) -> tuple[str, ff.TileTransferEdge, CodecExpr, bool, ff.TileTransferGraph | None]:
    a, rex, eed = nd.attrs, nd.attrs.get("wire_codec_expr"), nd.attrs.get("transfer_edge")
    if isinstance(eed, ff.TileTransferEdge):
        fe, bex = eed, (rex if isinstance(rex, CodecExpr) else eed.wire_codec.to_codec_expr())
    else:
        wsp = ff.WireCodecSpec.from_codec_expr(rex, name=wc) if isinstance(rex, CodecExpr) else (_WIRE_SPECS.get(wc) or ff.WireCodecSpec.from_codec_expr(infer_wire_codec_expr(wc, -1.0, "fwht64" if "had" in wc else "identity"), name=wc))
        bex = rex if isinstance(rex, CodecExpr) else wsp.to_codec_expr()
        sk, dk, red = _XFER_IMAPS.get(ck, (ff.TileIndexMapKind.CONTIGUOUS, ff.TileIndexMapKind.CONTIGUOUS, False))
        ihad = ("had" in wc) or wsp.is_orthogonal or bool(a.get("egraph_wire_hadamard_legal", False))
        sb, db = str(a.get("src_basis", "had64" if (ihad and lin) else "id")), str(a.get("dst_basis", "had64" if (ihad and lin) else "id"))
        fe = ff.TileTransferEdge(f"{a.get('node_id', f'xfer_{ck}')}_edge", ff.Placement(0, int(a.get("src_rank", 0))), ff.Placement(0, int(a.get("dst_rank", 1 if ws > 1 else 0))), r, c, src_index_map=ff.TileIndexMap(sk), dst_index_map=ff.TileIndexMap(dk), wire_codec=wsp, monoid_kind=str(a.get("monoid_kind", "c0_add")).strip().lower() if red else "overwrite", src_basis=sb, dst_basis=db, skip_encode_fwht=bool(a.get("skip_encode_fwht", sb == "had64" and wsp.is_orthogonal and lin)), skip_decode_fwht=bool(a.get("skip_decode_fwht", db == "had64" and wsp.is_orthogonal and lin)))
    ar = ff.adjoint_tile_transfer_edge(fe)
    ae: ff.TileTransferEdge = ar[0] if isinstance(ar, tuple) else ar
    adj_c = ff.adjoint_collective_op(ck)
    ack = adj_c[0] if isinstance(adj_c, tuple) else adj_c
    rg = a.get("transfer_graph")
    return ack, ae, (bex if isinstance(rex, CodecExpr) else ae.wire_codec.to_codec_expr()), bool(lin and (ae.wire_codec.is_orthogonal or ae.src_basis == "had64" or ae.dst_basis == "had64" or bool(a.get("egraph_wire_hadamard_legal", False)))), (ff.adjoint_tile_transfer_graph(rg) if isinstance(rg, ff.TileTransferGraph) else None)


_CT_LAYER_ATTR_KEYS = ("layer_idx", "antithetic_depth_idx", "walsh_row", "rad_sign_mask", "debias_scheme")
_CT_DX_CODEC_ATTR_KEYS = ("weight_codec", "codec_expr", "in_hadamard_basis", "skip_fwht", "act_codomain", "b_domain")


class _ReverseModeEmitter:
    def __init__(self, values: dict[str, IRValue], needs_grad: set[str], existing_ids: set[str]) -> None:
        self.values = values
        self.needs_grad = needs_grad
        self.cot: dict[str, str] = {}
        self.bwd_nodes: list[IRNode] = []
        self._used = set(existing_ids)
        self._ctr = 0
        self._cur_fwd: IRNode | None = None

    def _emit_bwd(self, node: IRNode, fwd: IRNode | None = None) -> None:
        src = fwd if fwd is not None else self._cur_fwd
        if src is not None:
            node = dc_replace(
                node,
                region_id=int(src.region_id),
                branch_id=int(src.branch_id),
                numerics=src.numerics,
                cert=src.cert,
            )
        self.bwd_nodes.append(node)

    def _nid(self, stem: str) -> str:
        while (c := f"bwd_{self._ctr}_{stem}") in self._used:
            self._ctr += 1
        self._ctr += 1
        self._used.add(c)
        return c

    def reg(self, base: str, tmpl: str | None, *, shape: tuple[int, ...] = (), dtype: int = nir.MG_DTYPE_BF16) -> str:
        nm, i = base, 1
        while nm in self.values:
            nm, i = f"{base}_{i}", i + 1
        self.values[nm] = _make_grad_val(nm, self.values.get(tmpl) if tmpl else None, shape=shape, dtype=dtype)
        return nm

    def accum(self, v: str, g: str) -> None:
        self.cot[v] = g if v not in self.cot else self._pw([self.cot[v], g], f"d_{v}_acc", v if v in self.values else g, nir.MG_EW_ADD, "add", extra={"ad_accum_for": v}, stem=f"accum_{v}")

    def _od(self, nd: IRNode) -> tuple[str, str] | None:
        return (o, self.cot[o]) if (o := next((x for x in nd.outputs if x and x in self.cot), None)) else None

    def _pw(self, inps: list[str | None], base: str, tmpl: str, sub: int, op: str, *, alpha: float = 1.0, beta: float = 0.0, extra: Mapping[str, Any] | None = None, stem: str | None = None) -> str:
        out = self.reg(base, tmpl)
        v = self.values[out]
        nel, r, c = _shape_rc(v.shape, 1)
        at = _mg_atom(v.mg_dtype)
        self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, v.mg_dtype, inps, [out], [nel, sub, 0, 0, 0, 0, 0, 0], [float(alpha), float(beta), 0.0, 0.0], attrs={"ad_phase": "bwd", "op_kind": op, "node_id": self._nid(stem or f"{op}_{out}"), "tile_program": tmi.lift_pointwise_to_tile_ir(nel, op, rows=r, cols=c, in_atom=at, out_atom=at, alpha=alpha, beta=beta), **(extra or {})}))
        return out

    def _ct(
        self, kind: int, ok: str, lhs: str, rhs: str, base: str, tmpl: str | None,
        ash: tuple[int, ...], bsh: tuple[int, ...], osh: tuple[int, ...], ud: tuple[int, int, int],
        ta: bool, tb: bool, dt: int, stem: str, *,
        fwd_contract: TensorContract | None = None,
        fwd_attrs: Mapping[str, Any] | None = None,
    ) -> str:
        out = self.reg(base, tmpl, shape=osh, dtype=dt)
        ia, odt = _mg_atom(self.values[lhs].mg_dtype if lhs in self.values else dt), self.values[out].mg_dtype
        ad_dom = MixedTensorDomain.uniform(max(1, ud[2]), ia)
        bd_dom = MixedTensorDomain.uniform(max(1, ud[2]), ia)
        if fwd_contract is not None:
            if ok == "linear_dx":
                if fwd_contract.a_domain is not None:
                    a_bas = fwd_contract.a_domain.strata[0].basis if fwd_contract.a_domain.strata else "id"
                    ad_dom = fwd_contract.a_domain if int(fwd_contract.a_domain.effective_k_raw) == max(1, ud[2]) else MixedTensorDomain.uniform(max(1, ud[2]), fwd_contract.a_domain.primary_atom, basis=a_bas)
                if fwd_contract.b_domain is not None:
                    bd_dom = fwd_contract.b_domain
            elif ok == "linear_dw":
                if fwd_contract.a_domain is not None:
                    bd_dom = fwd_contract.a_domain
            else:
                if fwd_contract.a_domain is not None:
                    ad_dom = fwd_contract.a_domain
                if fwd_contract.b_domain is not None:
                    bd_dom = fwd_contract.b_domain
        base_ec = TensorContract.from_matmul(ash, bsh, trans_a=ta, trans_b=tb, a_domain=ad_dom, b_domain=bd_dom)
        if fwd_contract is not None:
            ep_up = dc_replace(
                base_ec.epilogue,
                scale_a=float(fwd_contract.scale_a),
                scale_b=float(fwd_contract.scale_b),
                debias_scheme=fwd_contract.debias_scheme,
                sym_upper_mirror=bool(fwd_contract.sym_upper_mirror),
            )
            eff_m_dims = fwd_contract.m_dims if (fwd_contract.m_dims and math.prod(fwd_contract.m_dims) == int(base_ec.M)) else base_ec.m_dims
            eff_b_dims = fwd_contract.batch_dims if (fwd_contract.batch_dims and math.prod(fwd_contract.batch_dims) == int(base_ec.total_batch)) else base_ec.batch_dims
            ec = dc_replace(
                base_ec,
                trans_a=ta,
                trans_b=tb,
                a_domain=ad_dom,
                b_domain=bd_dom,
                scale_a=float(fwd_contract.scale_a),
                scale_b=float(fwd_contract.scale_b),
                debias_scheme=fwd_contract.debias_scheme,
                compute_atom=fwd_contract.compute_atom,
                sym_upper_mirror=bool(fwd_contract.sym_upper_mirror),
                batch_dims=eff_b_dims,
                m_dims=eff_m_dims,
                epilogue=ep_up,
            )
        else:
            ec = dc_replace(base_ec, trans_a=ta, trans_b=tb)
        extra_attrs: dict[str, Any] = {}
        if fwd_attrs is not None:
            keys = _CT_LAYER_ATTR_KEYS + (_CT_DX_CODEC_ATTR_KEYS if ok == "linear_dx" else ())
            for k in keys:
                if k in fwd_attrs and fwd_attrs[k] is not None:
                    extra_attrs[k] = fwd_attrs[k]
        tp = tmi.lift_contract_to_tile_ir(
            ec,
            out_domain=MixedTensorDomain.uniform(max(1, ud[1]), _mg_atom(odt)),
            attrs=extra_attrs if extra_attrs else None,
        )
        self._emit_bwd(IRNode(kind, odt, [lhs, rhs], [out], [ud[0], ud[1], ud[2], 0, 0, 0, 0, 0], attrs={"ad_phase": "bwd", "op_kind": ok, "node_id": self._nid(stem), "contract": ec, "tile_program": tp, **extra_attrs}))
        return out

    def _bias(self, dy: str, b: str, r: int, c: int, dt: int) -> str:
        db = self.reg(f"d_{b}", b, shape=(c,), dtype=dt)
        tp = tmi.lift_pointwise_to_tile_ir(c, "bias_bwd", rows=1, cols=c, in_atom=_mg_atom(self.values[dy].mg_dtype if dy in self.values else dt), out_atom=_mg_atom(self.values[db].mg_dtype))
        self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, self.values[db].mg_dtype, [dy], [db], [c, nir.MG_EW_ADD, r, 0, 0, 0, 0, 0], attrs={"ad_phase": "bwd", "op_kind": "bias_bwd", "reduce_rows": r, "cols": c, "node_id": self._nid(f"bias_bwd_{b}"), "tile_program": tp}))
        return db

    def _xfer(self, fwd: IRNode, ig: str, tmpl: str, base: str, suf: str, *, dck: str = "", sov: tuple[int, int] | None = None) -> str:
        a, tp, k = fwd.attrs, fwd.attrs.get("tile_program"), int(fwd.kind)
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "transfer" else {}
        rck = a.get("collective_kind") or (a.get("collective") if isinstance(a.get("collective"), str) else None) or (a.get("transfer_edge") if isinstance(a.get("transfer_edge"), str) else None) or tpm.get("collective_kind") or str(a.get("op_kind", ""))
        ck = _XFER_ALIASES.get(str(rck or "").strip().lower(), "") or _XFER_ALIASES.get(dck, "") or ("all_reduce" if k in (nir.MG_OP_ALLREDUCE, nir.MG_OP_CROSSING_SUM_NORM, nir.MG_OP_ROUTER_SUBSPACE_ALLREDUCE, nir.MG_OP_LINEAR_PUBLISH, nir.MG_OP_WCODEC_LINEAR_PUBLISH) else ("all_to_all" if k == nir.MG_OP_EP_RDMA_DISPATCH else ("reduce_scatter" if k == nir.MG_OP_EP_RDMA_COMBINE else "p2p")))
        ws, wc = max(1, int(a.get("world_size", a.get("tp_size", tpm.get("world_size", 2))) or 2)), str(a.get("wire_codec", tpm.get("wire_codec", "bf16"))).strip().lower() or "bf16"
        ml = (str(a.get("monoid_kind", a.get("monoid", "c0_add"))).strip().lower() in ("c0_add", "c0_sum", "sum", "add", "overwrite")) if ck in ("all_reduce", "reduce_scatter") else True
        lin = bool(tpm.get("is_linear_homomorphic", a.get("egraph_wire_hadamard_legal", ml))) and ml
        ref = next((x for x in fwd.inputs if x), None) or next((x for x in fwd.outputs if x), None)
        _, r, c = _shape_rc(self.values[ref].shape if (ref and ref in self.values) else (), _u(fwd, 0, 1))
        if sov:
            r, c = max(1, int(sov[0])), max(1, int(sov[1]))
        ack, ae, aex, ahad, ag = _adj_transfer(fwd, ck, ws, wc, lin, r, c)
        dx = self.reg(base, tmpl, shape=(r, c), dtype=int(fwd.mg_dtype))
        dt = self.values[dx].mg_dtype
        at = _mg_atom(dt)
        ba: dict[str, Any] = {"ad_phase": "bwd", "op_kind": "transfer", "node_id": self._nid(f"transfer_{ack}_{suf}"), "adjoint_of_transfer": True, "collective": True, "collective_kind": ack, "fwd_collective_kind": ck, "world_size": ws, "wire_codec": wc, "wire_codec_expr": aex, "transfer_edge": ae, "src_rank": int(ae.src.device_id), "dst_rank": int(ae.dst.device_id), "src_basis": ae.src_basis, "dst_basis": ae.dst_basis, "skip_encode_fwht": ae.skip_encode_fwht, "skip_decode_fwht": ae.skip_decode_fwht, "egraph_wire_hadamard_legal": ahad, "tile_program": _transfer_prog(ack, r, c, ws, wc, lin, at, at)}
        if ag is not None:
            ba["transfer_graph"] = ag
        self._emit_bwd(IRNode(nir.MG_OP_ALLREDUCE if (ack == "all_reduce" or k not in _XFER_KINDS) else k, dt, [ig], [dx], [r * c, r, c, 0, 0, 0, 0, 0], attrs=ba), fwd=fwd)
        return dx

    def _vjp_linear(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None:
            return
        out, dy = od
        x, w, b = (nd.inputs[i] if i < len(nd.inputs) else None for i in range(3))
        ec, tp = nd.attrs.get("contract"), nd.attrs.get("tile_program")
        fwd_ec = ec if isinstance(ec, TensorContract) else None
        if fwd_ec is not None:
            m, n, k = max(1, int(fwd_ec.total_batch) * int(fwd_ec.M)), max(1, int(fwd_ec.N)), max(1, int(fwd_ec.K))
        elif isinstance(tp, TileMonoidProgram) and tp.kind in ("gemm", "contract"):
            m, n, k = max(1, int(tp.batch) * int(tp.m)), max(1, int(tp.n)), max(1, int(tp.k))
        else:
            xsh, wsh, ysh = (self.values[s].shape if (s and s in self.values) else () for s in (x, w, out))
            m = max(1, _u(nd, 0) or (int(math.prod(xsh[:-1])) if len(xsh) >= 2 else 1))
            n = max(1, _u(nd, 1) or (int(wsh[0]) if len(wsh) >= 2 else (int(ysh[-1]) if ysh else 1)))
            k = max(1, _u(nd, 2) or (int(xsh[-1]) if xsh else (int(wsh[1]) if len(wsh) >= 2 else 1)))
        dt = self.values[dy].mg_dtype if dy in self.values else int(nd.mg_dtype)
        edy = self._xfer(nd, dy, out, f"d_{out}_pub", f"publish_{out}", dck="all_reduce", sov=(m, n)) if _has_xfer(nd, int(nd.kind) in _PUB_KINDS or bool(nd.attrs.get("publish"))) else dy
        has_batched_ec = fwd_ec is not None and bool(fwd_ec.batch_dims) and int(fwd_ec.total_batch) > 1
        if x and w and x in self.needs_grad:
            if has_batched_ec and fwd_ec is not None:
                dx_ash: tuple[int, ...] = (*fwd_ec.batch_dims, int(fwd_ec.M), n)
                dx_bsh: tuple[int, ...] = (*fwd_ec.batch_dims, n, k) if len(fwd_ec.b_shape) >= 3 else (n, k)
                dx_osh: tuple[int, ...] = (*fwd_ec.batch_dims, int(fwd_ec.M), k)
            else:
                dx_ash, dx_bsh, dx_osh = (m, n), (n, k), (m, k)
            self.accum(x, self._ct(nir.MG_OP_LINEAR_DX, "linear_dx", edy, w, f"d_{x}", x, dx_ash, dx_bsh, dx_osh, (m, k, n), False, False, dt, f"linear_dx_{x}", fwd_contract=fwd_ec, fwd_attrs=nd.attrs))
        if x and w and w in self.needs_grad:
            if has_batched_ec and fwd_ec is not None and len(fwd_ec.b_shape) >= 3:
                dw_ash: tuple[int, ...] = (*fwd_ec.batch_dims, int(fwd_ec.M), n)
                dw_bsh: tuple[int, ...] = (*fwd_ec.batch_dims, int(fwd_ec.M), k)
                dw_osh: tuple[int, ...] = (*fwd_ec.batch_dims, n, k)
            else:
                dw_ash, dw_bsh, dw_osh = (m, n), (m, k), (n, k)
            self.accum(w, self._ct(nir.MG_OP_LINEAR_DW, "linear_dw", edy, x, f"d_{w}", w, dw_ash, dw_bsh, dw_osh, (n, k, m), True, False, dt, f"linear_dw_{w}", fwd_contract=fwd_ec, fwd_attrs=nd.attrs))
        if b and b in self.needs_grad:
            self.accum(b, self._bias(edy, b, m, n, dt))

    def _vjp_c2nd(self, nd: IRNode, *, is_dw: bool) -> None:
        if (od := self._od(nd)) is None or len(nd.inputs) < 2 or not (nd.inputs[0] and nd.inputs[1]):
            return
        out, dz = od
        a, b = nd.inputs[0], nd.inputs[1]
        ash, bsh, zsh = (self.values[s].shape if s in self.values else () for s in (a, b, out))
        dt = self.values[dz].mg_dtype if dz in self.values else int(nd.mg_dtype)
        if not is_dw:
            mo, no, kr = max(1, _u(nd, 0) or (int(math.prod(ash[:-1])) if len(ash) >= 2 else 1)), max(1, _u(nd, 1) or (int(bsh[-1]) if len(bsh) >= 2 else (int(zsh[-1]) if zsh else 1))), max(1, _u(nd, 2) or (int(ash[-1]) if ash else (int(bsh[0]) if len(bsh) >= 2 else 1)))
            if a in self.needs_grad:
                self.accum(a, self._ct(nir.MG_OP_LINEAR, "linear", dz, b, f"d_{a}", a, (mo, no), (kr, no), (mo, kr), (mo, kr, no), False, True, dt, f"linear_dx_da_{a}"))
            if b in self.needs_grad:
                self.accum(b, self._ct(nir.MG_OP_LINEAR_DW, "linear_dw", a, dz, f"d_{b}", b, (mo, kr), (mo, no), (kr, no), (kr, no, mo), True, False, dt, f"linear_dx_db_{b}"))
        else:
            mo, no, kr = max(1, _u(nd, 0) or (int(ash[-1]) if len(ash) >= 2 else (int(zsh[0]) if zsh else 1))), max(1, _u(nd, 1) or (int(bsh[-1]) if len(bsh) >= 2 else (int(zsh[-1]) if zsh else 1))), max(1, _u(nd, 2) or (int(math.prod(ash[:-1])) if len(ash) >= 2 else 1))
            if a in self.needs_grad:
                self.accum(a, self._ct(nir.MG_OP_LINEAR, "linear", b, dz, f"d_{a}", a, (kr, no), (mo, no), (kr, mo), (kr, mo, no), False, True, dt, f"linear_dw_da_{a}"))
            if b in self.needs_grad:
                self.accum(b, self._ct(nir.MG_OP_LINEAR_DX, "linear_dx", a, dz, f"d_{b}", b, (kr, mo), (mo, no), (kr, no), (kr, no, mo), False, False, dt, f"linear_dw_db_{b}"))

    def _glu_bwd(self, dy: str, g: str, u: str, act: str, ng: bool, nu: bool) -> tuple[str | None, str | None]:
        un, ue = ("gelu", nir.MG_EW_GELU) if act in ("gelu", "geglu") else ("silu", nir.MG_EW_SILU)
        du = self._pw([dy, self._pw([g], f"{g}_{un}", g, ue, un)], f"d_{u}_glu", u, nir.MG_EW_MUL, "mul") if nu else None
        dg = self._pw([self._pw([dy, u], f"d_{g}_act", g, nir.MG_EW_MUL, "mul"), g], f"d_{g}_{un}", g, nir.MG_EW_MUL, f"{un}_bwd", extra={"bwd_of": un}) if ng else None
        return dg, du

    def _vjp_gated_act(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or len(inps := [x for x in nd.inputs if x]) < 2:
            return
        dg, du = self._glu_bwd(od[1], inps[0], inps[1], str(nd.attrs.get("act_kind", nd.attrs.get("op_kind", "swiglu"))).strip().lower(), inps[0] in self.needs_grad, inps[1] in self.needs_grad)
        if dg:
            self.accum(inps[0], dg)
        if du:
            self.accum(inps[1], du)

    def _vjp_gate_up_act(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or len(nd.inputs) < 3 or not all(nd.inputs[:3]):
            return
        out, dy = od
        x, wg, wu = nd.inputs[0], nd.inputs[1], nd.inputs[2]
        assert x and wg and wu
        nx, nwg, nwu = x in self.needs_grad, wg in self.needs_grad, wu in self.needs_grad
        if not (nx or nwg or nwu):
            return
        xsh, wsh, ysh = (self.values[s].shape if s in self.values else () for s in (x, wg, out))
        m, n, k = max(1, _u(nd, 0) or (int(math.prod(xsh[:-1])) if len(xsh) >= 2 else 1)), max(1, _u(nd, 1) or (int(wsh[0]) if len(wsh) >= 2 else (int(ysh[-1]) if ysh else 1))), max(1, _u(nd, 2) or (int(xsh[-1]) if xsh else (int(wsh[1]) if len(wsh) >= 2 else 1)))
        dt = self.values[dy].mg_dtype if dy in self.values else int(nd.mg_dtype)
        gate = self._ct(nir.MG_OP_LINEAR, "linear", x, wg, f"{out}_gate_recomp", out, (m, k), (n, k), (m, n), (m, n, k), False, True, dt, f"gate_recomp_{out}")
        up = self._ct(nir.MG_OP_LINEAR, "linear", x, wu, f"{out}_up_recomp", out, (m, k), (n, k), (m, n), (m, n, k), False, True, dt, f"up_recomp_{out}")
        dg, du = self._glu_bwd(dy, gate, up, str(nd.attrs.get("act_kind", "silu" if _u(nd, 3, 1) == 1 else "gelu")).strip().lower(), nx or nwg, nx or nwu)
        for tag, gr, wn, nw in (("gate", dg, wg, nwg), ("up", du, wu, nwu)):
            if gr and nx:
                self.accum(x, self._ct(nir.MG_OP_LINEAR_DX, "linear_dx", gr, wn, f"d_{x}_{tag}", x, (m, n), (n, k), (m, k), (m, k, n), False, False, dt, f"{tag}_dx_{x}"))
            if gr and nw:
                self.accum(wn, self._ct(nir.MG_OP_LINEAR_DW, "linear_dw", gr, x, f"d_{wn}", wn, (m, n), (m, k), (n, k), (n, k, m), True, False, dt, f"{tag}_dw_{wn}"))

    def _vjp_bias_add(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or not (inps := [x for x in nd.inputs if x]):
            return
        if inps[0] in self.needs_grad:
            self.accum(inps[0], od[1])
        if len(inps) > 1 and inps[1] in self.needs_grad:
            _, sr, sc = _shape_rc((self.values[od[1]].shape if od[1] in self.values else ()) or (self.values[od[0]].shape if od[0] in self.values else ()), 1)
            ba = nd.attrs.get("bias_add")
            r = max(1, int(ba.get("rows", sr) or sr)) if isinstance(ba, Mapping) else max(1, _u(nd, 0) or sr)
            c = max(1, int(ba.get("cols", sc) or sc)) if isinstance(ba, Mapping) else max(1, _u(nd, 1) or sc)
            self.accum(inps[1], self._bias(od[1], inps[1], r, c, self.values[od[1]].mg_dtype if od[1] in self.values else int(nd.mg_dtype)))

    def _vjp_transpose(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or not (x := next((i for i in nd.inputs if i), None)) or x not in self.needs_grad:
            return
        dy, xsh, dysh = od[1], (self.values[x].shape if x in self.values else ()), (self.values[od[1]].shape if od[1] in self.values else ())
        dx = self.reg(f"d_{x}", x, shape=tuple(reversed(dysh)) if len(dysh) == 2 else xsh, dtype=self.values[dy].mg_dtype if dy in self.values else int(nd.mg_dtype))
        dxv = self.values[dx]
        ad, bd, ct = _u(nd, 0) or (int(xsh[0]) if len(xsh) >= 2 else 1), _u(nd, 1) or (int(xsh[1]) if len(xsh) >= 2 else 1), _u(nd, 2, 1) or (int(math.prod(xsh[2:])) if len(xsh) > 2 else 1)
        nel, r, c = _shape_rc(dxv.shape, max(1, ad * bd * ct))
        at = _mg_atom(dxv.mg_dtype)
        ba: dict[str, Any] = {"ad_phase": "bwd", "op_kind": "transpose", "node_id": self._nid(f"transpose_bwd_{x}"), "tile_program": tmi.lift_pointwise_to_tile_ir(nel, "transpose", rows=r, cols=c, in_atom=at, out_atom=at)}
        if isinstance(rp := nd.attrs.get("perm"), (tuple, list)) and rp:
            inv = [0] * len(rp)
            for i, p in enumerate(rp):
                inv[int(p)] = i
            ba["perm"] = tuple(inv)
        if "dim0" in nd.attrs and "dim1" in nd.attrs:
            ba["dim0"], ba["dim1"] = int(nd.attrs["dim0"]), int(nd.attrs["dim1"])
        self._emit_bwd(IRNode(nir.MG_OP_TRANSPOSE, dxv.mg_dtype, [dy], [dx], [bd, ad, ct, _u(nd, 3) or _DTYPE_BYTES.get(dxv.mg_dtype, 2), _u(nd, 4, 0), 0, 0, 0], attrs=ba), fwd=nd)
        self.accum(x, dx)

    def _vjp_concat(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or not (inps := [x for x in nd.inputs if x]):
            return
        osh = (self.values[od[0]].shape if od[0] in self.values else ()) or (self.values[od[1]].shape if od[1] in self.values else ())
        ndim = len(osh)
        if "dim" in nd.attrs or "concat_dim" in nd.attrs:
            rd = int(nd.attrs.get("dim", nd.attrs.get("concat_dim", -1)))
            cd = (rd + ndim) if (rd < 0 and ndim > 0) else max(0, rd)
        elif ndim > 0 and all(nm in self.values and len(self.values[nm].shape) == ndim for nm in inps):
            cd = next((ax for ax in range(ndim) if sum(int(self.values[nm].shape[ax]) for nm in inps) == int(osh[ax]) and all(all(int(self.values[nm].shape[j]) == int(osh[j]) for j in range(ndim) if j != ax) for nm in inps)), ndim - 1)
        else:
            cd = max(0, ndim - 1)
        off = 0
        for idx, nm in enumerate(inps):
            iv = self.values.get(nm)
            sz = int(iv.shape[cd]) if (iv and cd < len(iv.shape)) else (_u(nd, 1 + idx) if idx in (0, 1) and _u(nd, 1 + idx) > 0 else 1)
            if nm in self.needs_grad:
                dx = self.reg(f"d_{nm}_slice", nm, shape=iv.shape if iv else osh, dtype=self.values[od[1]].mg_dtype if od[1] in self.values else int(nd.mg_dtype))
                dxv = self.values[dx]
                nel, r, c = _shape_rc(dxv.shape, max(1, sz))
                at = _mg_atom(dxv.mg_dtype)
                self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, dxv.mg_dtype, [od[1]], [dx], [nel, nir.MG_EW_COPY, off, sz, cd, 0, 0, 0], attrs={"ad_phase": "bwd", "op_kind": "slice", "bwd_of": "concat", "concat_dim": cd, "slice_dim": cd, "slice_offset": off, "slice_size": sz, "tile_slice_op": {"dim": cd, "offset": off, "size": sz}, "node_id": self._nid(f"concat_slice_{nm}"), "tile_program": tmi.lift_pointwise_to_tile_ir(nel, "slice", rows=r, cols=c, in_atom=at, out_atom=at)}), fwd=nd)
                self.accum(nm, dx)
            off += sz

    def _vjp_elementwise(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or not (inps := [x for x in nd.inputs if x]):
            return
        dy, exp, tp, sub = od[1], str(nd.attrs.get("op_kind", "")).strip().lower(), nd.attrs.get("tile_program"), _u(nd, 1, nir.MG_EW_ADD)
        if exp and exp != "elementwise":
            op = exp
        elif isinstance(tp, TileMonoidProgram) and tp.kind == "pointwise" and (top := str(dict(tp.metadata).get("op_kind", "")).strip().lower()):
            op = "sub" if (top == "scale" and len(inps) >= 2 and _f(nd, 0) == 0.0) else top
        else:
            op = "sub" if (sub == nir.MG_EW_SCALE and len(inps) >= 2 and _f(nd, 0) == 0.0) else ("scale" if (sub == nir.MG_EW_ADD_SCALE and len(inps) == 1) else _EW_NAMES.get(sub, "add"))
        al = _f(nd, 0, float(nd.attrs.get("alpha", 1.0)))
        if op in ("add", "copy"):
            for x in inps:
                if x in self.needs_grad:
                    self.accum(x, dy)
        elif op == "sub":
            if inps[0] in self.needs_grad:
                self.accum(inps[0], dy)
            if len(inps) > 1 and inps[1] in self.needs_grad:
                self.accum(inps[1], self._pw([dy], f"d_{inps[1]}_neg", inps[1], nir.MG_EW_SCALE, "scale", alpha=-1.0))
        elif op == "mul" and len(inps) > 1:
            for a, b in ((inps[0], inps[1]), (inps[1], inps[0])):
                if a in self.needs_grad:
                    self.accum(a, self._pw([dy, b], f"d_{a}_mul", a, nir.MG_EW_MUL, "mul"))
        elif op == "scale":
            if inps[0] in self.needs_grad:
                self.accum(inps[0], self._pw([dy], f"d_{inps[0]}_scale", inps[0], nir.MG_EW_SCALE, "scale", alpha=al))
        elif op in ("add_scale", "res_scale"):
            if inps[0] in self.needs_grad:
                self.accum(inps[0], dy)
            if len(inps) > 1 and inps[1] in self.needs_grad:
                self.accum(inps[1], self._pw([dy], f"d_{inps[1]}_scale", inps[1], nir.MG_EW_SCALE, "scale", alpha=al))
        elif inps[0] in self.needs_grad:
            self.accum(inps[0], self._pw([dy, inps[0]], f"d_{inps[0]}_{op}", inps[0], nir.MG_EW_MUL, f"{op}_bwd", alpha=_f(nd, 0, 1.0), extra={"bwd_of": op}))

    def _vjp_rope(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or not nd.inputs or not nd.inputs[0] or nd.inputs[0] not in self.needs_grad:
            return
        dy, x, a, tp = od[1], nd.inputs[0], nd.attrs, nd.attrs.get("tile_program")
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "rope" else {}
        xsh = self.values[x].shape if x in self.values else ()
        r, nh, hd = int(a.get("rows", tpm.get("rows", 0)) or 0), int(a.get("num_heads", a.get("num_q_heads", tpm.get("num_heads", 0))) or 0), int(a.get("head_dim", tpm.get("head_dim", 0)) or 0)
        if len(xsh) >= 3:
            r, nh, hd = r or int(math.prod(max(1, int(d)) for d in xsh[:-2])), nh or int(xsh[-2]), hd or int(xsh[-1])
        elif len(xsh) == 2:
            r, hd = r or int(xsh[0]), hd or _u(nd, 2) or 128
            nh = nh or max(1, int(xsh[1]) // max(1, hd))
        r, nh, hd = max(1, r or _u(nd, 0) or 1), max(1, nh or _u(nd, 1) or 1), max(1, hd or _u(nd, 2) or 64)
        binv, dx = not bool(a.get("inverse", a.get("rope_inverse", tpm.get("inverse", False)))), self.reg(f"d_{x}", x)
        self._emit_bwd(IRNode(nir.MG_OP_HEAD_NORM_ROPE, self.values[dx].mg_dtype, [dy, *nd.inputs[1:]], [dx], list(nd.u), list(nd.f), attrs={"ad_phase": "bwd", "op_kind": "rope", "standalone_rope": True, "node_id": self._nid(f"rope_inv_{x}"), "rows": r, "num_heads": nh, "head_dim": hd, "inverse": binv, "rope_inverse": binv, "tile_program": tmi.lift_rope_to_tile_ir(r, nh, hd, inverse=binv, atom=_mg_atom(self.values[dx].mg_dtype))}), fwd=nd)
        self.accum(x, dx)

    def _vjp_repr_convert(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or not (x := next((i for i in nd.inputs if i), None)) or x not in self.needs_grad:
            return
        dy, a, tp = od[1], nd.attrs, nd.attrs.get("tile_program")
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "repr_convert" else {}
        _, sr, sc = _shape_rc(self.values[x].shape if x in self.values else (), 1)
        r, c, ok = max(1, int(a.get("rows", _u(nd, 0) or sr) or sr)), max(1, int(a.get("cols", _u(nd, 1) or sc) or sc)), str(a.get("op_kind", "")).strip().lower()
        sb, db = str(a.get("src_basis", tpm.get("src_basis", "fwht64" if ok in ("ifwht64", "inv_fwht") else "identity"))).strip().lower(), str(a.get("dst_basis", tpm.get("dst_basis", "fwht64" if ok in ("fwht64", "fwht") else "identity"))).strip().lower()
        sco, dco = str(a.get("src_codomain", tpm.get("src_codomain", "bf16"))).strip().lower(), str(a.get("dst_codomain", tpm.get("dst_codomain", "bf16"))).strip().lower()
        sg, dg = str(a.get("src_gauge", tpm.get("src_gauge", "unit"))).strip().lower(), str(a.get("dst_gauge", tpm.get("dst_gauge", "unit"))).strip().lower()
        dx = self.reg(f"d_{x}", x)
        self._emit_bwd(IRNode(int(nd.kind) if int(nd.kind) in _REPR_KINDS else nir.MG_OP_QUANT_MATERIALIZE, self.values[dx].mg_dtype, [dy], [dx], [r, c, 0, 0, 0, 0, 0, 0], attrs={"ad_phase": "bwd", "op_kind": "repr_convert", "node_id": self._nid(f"repr_convert_adj_{x}"), "rows": r, "cols": c, "src_basis": db, "dst_basis": sb, "src_codomain": dco, "dst_codomain": sco, "src_gauge": dg, "dst_gauge": sg, "tile_program": tmi.lift_repr_convert_to_tile_ir(r, c, src_basis=db, dst_basis=sb, src_codomain=dco, dst_codomain=sco, src_gauge=dg, dst_gauge=sg)}), fwd=nd)
        self.accum(x, dx)

    def _vjp_affine_scan(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or not (inps := [x for x in nd.inputs if x]):
            return
        out, dy = od
        anm, bnm = (inps[0], inps[1]) if len(inps) >= 2 else (None, inps[0])
        nb, na = bnm in self.needs_grad, bool(anm and anm in self.needs_grad)
        if not (nb or na):
            return
        at, tp = nd.attrs, nd.attrs.get("tile_program")
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "affine_scan" else {}
        rval = self.values.get(out) or self.values.get(bnm)
        rsh = rval.shape if rval is not None else ()
        sb, sl, sd = (int(math.prod(max(1, int(d)) for d in rsh[:-2])) if len(rsh) >= 3 else 1), (int(rsh[-2]) if len(rsh) >= 2 else (int(rsh[0]) if rsh else 1)), (int(rsh[-1]) if rsh else 64)
        bsz, lsz, dsz = max(1, int(at.get("batch", at.get("B", tp.batch if isinstance(tp, TileMonoidProgram) else sb)) or sb)), max(1, int(at.get("seq_len", at.get("L", _u(nd, 0) or (tp.m if isinstance(tp, TileMonoidProgram) else sl))) or sl)), max(1, int(at.get("d_state", at.get("D", _u(nd, 1) or tpm.get("D_state", sd))) or sd))
        gm = str(at.get("scan_gain_mode", at.get("gain_mode", tpm.get("scan_gain_mode", "")))).strip().lower()
        is_sc = bool(at.get("is_block_scalar_gain", tpm.get("is_block_scalar_gain"))) if ("is_block_scalar_gain" in at or "is_block_scalar_gain" in tpm) else (False if (str(at.get("op_kind", "")).strip().lower() == "c2_diag" or gm in ("diag", "diagonal", "vector", "per_channel")) else (len(self.values[anm].shape) == 0 or int(self.values[anm].shape[-1]) == 1 if (anm and anm in self.values) else True))
        rdir = "forward" if str(at.get("scan_direction", at.get("direction", tpm.get("scan_direction", "forward")))).strip().lower() == "reverse" else "reverse"
        db = self.reg(f"d_{bnm}", bnm, shape=(bsz, lsz, dsz) if bsz > 1 else (lsz, dsz), dtype=int(nd.mg_dtype))
        self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, self.values[db].mg_dtype, [anm, dy] if anm else [dy], [db], [lsz, dsz, bsz, 0, 0, 0, 0, 0], attrs={"ad_phase": "bwd", "op_kind": "c2_affine_scan", "node_id": self._nid(f"affine_scan_rev_{bnm}"), "affine_scan": True, "batch": bsz, "seq_len": lsz, "d_state": dsz, "is_block_scalar_gain": is_sc, "scan_gain_mode": "scalar" if is_sc else "diag", "scan_direction": rdir, "direction": rdir, "tile_program": tmi.lift_affine_scan_to_tile_ir(bsz, lsz, dsz, is_block_scalar_gain=is_sc, direction=rdir, atom=_mg_atom(self.values[db].mg_dtype))}), fwd=nd)
        if nb:
            self.accum(bnm, db)
        if na and anm:
            av = self.values.get(anm)
            self.accum(anm, self._pw([db, out], f"d_{anm}", anm, nir.MG_EW_MUL, "mul", extra={"scan_shift": -1, "reduce_d_to_scalar": bool(is_sc and av and av.shape and int(av.shape[-1]) == 1)}))

    def _vjp_recurrent_carry(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None:
            return
        dy = od[1]
        hb = nd.inputs[0] if len(nd.inputs) > 0 else None
        u_nm = nd.inputs[3] if len(nd.inputs) > 3 else None
        a_nm = nd.inputs[4] if len(nd.inputs) > 4 else None
        if u_nm and u_nm in self.needs_grad:
            self.accum(u_nm, dy)
        if hb and hb in self.needs_grad:
            self.accum(hb, self._pw([dy, a_nm], f"d_{hb}_carry", hb, nir.MG_EW_MUL, "mul") if a_nm else dy)
        if a_nm and a_nm in self.needs_grad and hb:
            self.accum(a_nm, self._pw([dy, hb], f"d_{a_nm}_carry", a_nm, nir.MG_EW_MUL, "mul"))

    def _vjp_transfer(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is not None and (x := next((i for i in nd.inputs if i), None)) and x in self.needs_grad:
            self.accum(x, self._xfer(nd, od[1], x, f"d_{x}", x))

    def _vjp_rms_norm(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or not nd.inputs or not (x := nd.inputs[0]):
            return
        dy, res, w = od[1], (nd.inputs[1] if len(nd.inputs) >= 3 else None), (nd.inputs[2] if len(nd.inputs) >= 3 else (nd.inputs[1] if len(nd.inputs) == 2 else None))
        nx, nw = (x in self.needs_grad or bool(res and res in self.needs_grad)), bool(w and w in self.needs_grad)
        if not (nx or nw):
            return
        a, tp = nd.attrs, nd.attrs.get("tile_program")
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) and tp.kind == "rms_norm" else {}
        _, sr, sc = _shape_rc(self.values[x].shape if x in self.values else (), 1)
        ic = _has_xfer(nd, int(nd.kind) == nir.MG_OP_CROSSING_SUM_NORM)
        r, d = max(1, (_u(nd, 1) if int(nd.kind) == nir.MG_OP_CROSSING_SUM_NORM else _u(nd, 0)) or sr), max(1, (_u(nd, 2) if int(nd.kind) == nir.MG_OP_CROSSING_SUM_NORM else _u(nd, 1)) or sc)
        eps, goff = _f(nd, 0, 0.0) or float(a.get("eps", tpm.get("eps", 1e-6))), bool(a.get("gemma_offset", tpm.get("gemma_offset", False)))
        dx = self.reg(f"d_{x}_norm" if ic else f"d_{x}", x, shape=(r, d), dtype=int(nd.mg_dtype))
        dxdt = self.values[dx].mg_dtype
        dw = self.reg(f"d_{w}", w, shape=(d,), dtype=dxdt) if w else None
        self._emit_bwd(IRNode(nir.MG_OP_RMS_NORM_BWD, dxdt, [dy, x, w] if w else [dy, x], [dx, dw] if dw else [dx], [r, d, 0, 0, 0, 0, 0, 0], [float(eps), 0.0, 0.0, 0.0], attrs={"ad_phase": "bwd", "op_kind": "rms_norm_bwd", "node_id": self._nid(f"rms_norm_bwd_{x}"), "eps": float(eps), "gemma_offset": goff, "rms_norm_bwd": {"rows": r, "dim": d, "eps": float(eps), "gemma_offset": goff}, "tile_program": dc_replace(tmi.lift_rms_norm_to_tile_ir(r, d, eps=eps, gemma_offset=goff, in_atom=_mg_atom(self.values[dy].mg_dtype if dy in self.values else dxdt), out_atom=_mg_atom(dxdt), name=f"rms_norm_bwd_r{r}_d{d}"), kind="rms_norm_bwd")}), fwd=nd)
        edx = self._xfer(nd, dx, x, f"d_{x}", f"crossing_{x}", dck="all_reduce", sov=(r, d)) if (ic and nx) else dx
        if x in self.needs_grad:
            self.accum(x, edx)
        if res and res in self.needs_grad:
            self.accum(res, edx)
        if nw and w and dw:
            self.accum(w, dw)

    def emit_vjp(self, nd: IRNode) -> None:
        prev = self._cur_fwd
        self._cur_fwd = nd
        try:
            if not any(o in self.cot for o in nd.outputs if o is not None):
                return
            fam = _classify(nd)
            fn = _VJP_TABLE.get(fam)
            if fn is not None:
                fn(self, nd)
            elif any(i in self.needs_grad for i in nd.inputs if i is not None):
                raise NotImplementedError(
                    f"Missing VJP rule for active op kind={nd.kind} family={fam!r} "
                    f"op_kind={nd.attrs.get('op_kind')!r} node_id={nd.attrs.get('node_id')!r}"
                )
        finally:
            self._cur_fwd = prev


_VJP_TABLE: dict[str, Callable[[_ReverseModeEmitter, IRNode], None]] = {
    "linear": _ReverseModeEmitter._vjp_linear, "linear_dx": lambda e, n: e._vjp_c2nd(n, is_dw=False),
    "linear_dw": lambda e, n: e._vjp_c2nd(n, is_dw=True), "gate_up_act": _ReverseModeEmitter._vjp_gate_up_act,
    "gated_act": _ReverseModeEmitter._vjp_gated_act, "bias_add": _ReverseModeEmitter._vjp_bias_add,
    "transpose": _ReverseModeEmitter._vjp_transpose, "concat": _ReverseModeEmitter._vjp_concat,
    "elementwise": _ReverseModeEmitter._vjp_elementwise, "rope": _ReverseModeEmitter._vjp_rope,
    "repr_convert": _ReverseModeEmitter._vjp_repr_convert, "affine_scan": _ReverseModeEmitter._vjp_affine_scan,
    "recurrent_carry": _ReverseModeEmitter._vjp_recurrent_carry,
    "transfer": _ReverseModeEmitter._vjp_transfer, "rms_norm": _ReverseModeEmitter._vjp_rms_norm,
}


def _saved_acts(nodes: Sequence[IRNode], fwd_order: Sequence[str]) -> tuple[str, ...]:
    bin_ = {i for nd in nodes if nd.attrs.get("ad_phase") in ("bwd", "remat") for i in nd.inputs if i is not None}
    return tuple(nm for nm in fwd_order if nm in bin_)


def _apply_remat(g: MeshIRGraph, arch: NodeArch, fwd_prod: Mapping[str, IRNode], fwd_order: Sequence[str], ext_in: Sequence[str], out_nms: Sequence[str], budget: int) -> tuple[MeshIRGraph, tuple[str, ...], int]:
    evicted = set(compile_to_solved_tile_graph(g, arch, input_names=list(ext_in), output_names=list(out_nms), memory_budget_bytes=int(budget)).arena_plan.checkpoint_ids)
    if not evicted:
        return g, (), 0
    nodes = [_clone_node(nd) for nd in g.nodes]
    values = {k: dc_replace(v) for k, v in g.values.items()}
    saved, used = set(_saved_acts(nodes, fwd_order)), {str(nd.attrs["node_id"]) for nd in nodes if "node_id" in nd.attrs}
    rmap: dict[str, str] = {}
    rval_nid: dict[str, str] = {}
    rvals: list[str] = []
    idx_of = lambda nid: next((i for i, nd in enumerate(nodes) if str(nd.attrs.get("node_id", "")) == nid), None)

    def _anc(rv: str, seen: set[str], out: list[str]) -> None:
        if not (nid := rval_nid.get(rv)) or nid in seen or (i := idx_of(nid)) is None:
            return
        seen.add(nid)
        for inp in nodes[i].inputs:
            if inp and inp in rval_nid:
                _anc(inp, seen, out)
        out.append(nid)

    for ev in (nm for nm in fwd_order if nm in evicted):
        pnd = fwd_prod.get(ev)
        if ev not in saved or ev in rmap or pnd is None or pnd.effects.mutates or pnd.effects.collective is not None or pnd.effects.fence_scope != "NONE" or _has_xfer(pnd, int(pnd.kind) == nir.MG_OP_CROSSING_SUM_NORM) or _classify(pnd) not in _REMAT_FAMS:
            continue
        if any(i in evicted and i not in rmap for i in pnd.inputs if i is not None) or (fb := next((i for i, nd in enumerate(nodes) if nd.attrs.get("ad_phase") == "bwd" and ev in nd.inputs), None)) is None:
            continue
        rinps = [rmap.get(i, i) if i is not None else None for i in pnd.inputs]
        hoist, hseen = [], set()
        for inp in rinps:
            if inp and inp in rval_nid:
                ancs: list[str] = []
                _anc(inp, set(), ancs)
                for an in ancs:
                    if (ai := idx_of(an)) is not None and ai >= fb and an not in hseen:
                        hseen.add(an)
                        hoist.append(an)
        if hoist:
            dpos = {o: i for i, nd in reversed(list(enumerate(nodes))) for o in nd.outputs if o}
            if any((hi := idx_of(hn)) is None or any(i and i not in rval_nid and dpos.get(i, -1) >= fb for i in nodes[hi].inputs) for hn in hoist):
                continue
            pulled = [nodes.pop(hi) for hn in hoist if (hi := idx_of(hn)) is not None]
            fb = next(i for i, nd in enumerate(nodes) if nd.attrs.get("ad_phase") == "bwd" and ev in nd.inputs)
            for hnd in pulled:
                nodes.insert(fb, hnd)
                fb += 1
        rnm, suf = f"{ev}__remat", 1
        while rnm in values:
            rnm, suf = f"{ev}__remat_{suf}", suf + 1
        values[rnm] = _make_grad_val(rnm, values.get(ev), is_remat=True)
        rnid = f"remat_{len(rvals)}_{ev}"
        while rnid in used:
            rnid += "_r"
        used.add(rnid)
        rnd = _clone_node(pnd, {"ad_phase": "remat", "remat_of": ev, "node_id": rnid})
        rnd.inputs, rnd.outputs = rinps, [rnm if o == ev else o for o in pnd.outputs]
        nodes.insert(fb, rnd)
        for nd in nodes[fb + 1 :]:
            if nd.attrs.get("ad_phase") == "bwd":
                nd.inputs = [rnm if i == ev else i for i in nd.inputs]
        rmap[ev], rval_nid[rnm] = rnm, rnid
        rvals.append(ev)
    if not rvals:
        return g, (), 0
    derived = g.derive(
        nodes=nodes,
        values=values,
        pass_log=list(g.pass_log) + [f"tile_graph_ad:wave_arena_remat({len(rvals)})"],
        pass_name="tile_graph_ad.wave_arena_remat",
    )
    return derived, tuple(rvals), len(rvals)


def differentiate_mesh_ir_graph(
    ir_graph: MeshIRGraph, *, wrt_inputs: Sequence[str] | None = None, output_names: Sequence[str] | None = None,
    node_arch: NodeArch | None = None, memory_budget_bytes: int | None = None,
) -> DifferentiatedGraphResult:
    from .fx_lower import lift_mesh_ir_to_tile_graph

    if memory_budget_bytes is not None and node_arch is None:
        raise ValueError("differentiate_mesh_ir_graph requires node_arch when memory_budget_bytes is specified")

    used: set[str] = set()
    cnodes = []
    for i, nd in enumerate(ir_graph.nodes):
        base = str(nd.attrs.get("node_id") or nd.attrs.get("name") or f"fwd_{i}_{_classify(nd)}")
        nid, suf = base, 1
        while nid in used:
            nid, suf = f"{base}_{suf}", suf + 1
        used.add(nid)
        cnodes.append(_clone_node(nd, {"ad_phase": "fwd", "node_id": nid}))
    cloned = ir_graph.derive(nodes=cnodes, values={k: dc_replace(v) for k, v in ir_graph.values.items()}, pass_log=list(ir_graph.pass_log), metadata=dict(ir_graph.metadata), pass_name="tile_graph_ad.clone")
    lift_mesh_ir_to_tile_graph(cloned)
    fwd_cnt, topo = len(cloned.nodes), _topo_order(cloned)
    if output_names is not None:
        outs = tuple(dict.fromkeys(str(nm) for nm in output_names))
    else:
        cons = {i for nd in cloned.nodes for i in nd.inputs if i is not None}
        prod = list(dict.fromkeys(o for nd in cloned.nodes for o in nd.outputs if o is not None))
        outs = tuple([nm for nm in prod if nm not in cons and not _is_weight(cloned.values.get(nm))] or ([o for o in cloned.nodes[-1].outputs if o is not None] if cloned.nodes else ()))
    rope_aux = {x for nd in cloned.nodes if _classify(nd) == "rope" for x in nd.inputs[1:] if x is not None}
    prod_set = {o for nd in cloned.nodes for o in nd.outputs if o is not None}
    wrts = tuple(dict.fromkeys(str(nm) for nm in wrt_inputs)) if wrt_inputs is not None else tuple(dict.fromkeys(i for nd in cloned.nodes for i in nd.inputs if i is not None and i not in prod_set and i not in rope_aux and not (i in cloned.values and int(cloned.values[i].mg_dtype) in (nir.MG_DTYPE_I32, nir.MG_DTYPE_U32))))
    fwd_prod, fwd_order, needs_grad = {}, [], set(wrts)
    for idx in topo:
        nd = cloned.nodes[idx]
        for o in nd.outputs:
            if o is not None:
                if o not in fwd_prod:
                    fwd_order.append(o)
                fwd_prod[o] = nd
        if any(i is not None and i not in rope_aux and i in needs_grad for i in nd.inputs):
            needs_grad.update(o for o in nd.outputs if o is not None)
    em = _ReverseModeEmitter(cloned.values, needs_grad, used)
    cots = [em.cot.setdefault(o, em.reg(f"d_{o}", o)) for o in outs]
    for idx in reversed(topo):
        em.emit_vjp(cloned.nodes[idx])
    g = cloned.derive(nodes=list(cloned.nodes) + list(em.bwd_nodes), values=cloned.values, pass_log=list(cloned.pass_log) + ["tile_graph_ad:reverse_mode_vjp"], metadata={**cloned.metadata, "ad_differentiated": True, "cotangent_inputs": tuple(cots)}, pass_name="tile_graph_ad.reverse_mode_vjp")
    in_grads = {nm: em.cot[nm] for nm in wrts if nm in em.cot}
    rvals: tuple[str, ...] = ()
    rcnt = 0
    if memory_budget_bytes is not None and node_arch is not None and g.nodes:
        fset, gset = set(fwd_order), set(in_grads.values())
        g, rvals, rcnt = _apply_remat(g, node_arch, fwd_prod, fwd_order, list(dict.fromkeys([nm for nm, v in g.values.items() if nm not in fset and not _is_weight(v) and nm not in gset] + cots)), list(dict.fromkeys([*outs, *in_grads.values()])), int(memory_budget_bytes))
    return DifferentiatedGraphResult(g, tuple(cots), in_grads, _saved_acts(g.nodes, fwd_order), rvals, fwd_cnt, len(em.bwd_nodes), rcnt)


__all__ = ["DifferentiatedGraphResult", "differentiate_mesh_ir_graph"]
