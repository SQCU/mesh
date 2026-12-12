# SPDX-License-Identifier: Apache-2.0
"""Table-Driven Algebraic Reverse-Mode AD & Cooperative Page-Table Rematerialization for ``MeshIRGraph``."""

from __future__ import annotations

from .node_annotations import ADPhase, NodeAnnotations

from .operation_types import IndexMapKind, IndirectDirection, PointwiseKind, ScalarBinaryOp, ScalarUnaryOp

from .operation_types import CollectiveAlgebra, MonoidKind, GainMode, ScanDirection, ActivationKind

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace as dc_replace
import math
from typing import Any, Literal

from . import fabric_flow_ir as ff, numerics_ir as nir, tile_monoid_ir as tmi
from .algebra import (
    AFFINE_SCAN_COMBINE_IR, BUILTIN_COMBINE_IRS, ContractOp, FrameCastOp, IndexMapOp,
    MATRIX_SCAN_COMBINE_IR, MonoidCombineIR, ONLINE_LSE_COMBINE_IR, ONLINE_SOFTMAX_COMBINE_IR,
    PointwiseOp, RowFoldOp, SUM_COMBINE_IR, ScanOp, Stream2COp,
    ScalarBinary, ScalarConst, ScalarExpr, ScalarUnary, ScalarVar,
    TransferOp, classify_monoid_algebra, monoid_of_combine, scalar_expr_diff, tile_op_is_rematerializable, tile_op_label,
)
from .codec_algebra import CodecExpr, DataDomain, adjoint_codec_expr, is_homomorphic_for_monoid, ATOM_WIRE_BF16, unwrap_codec_transforms
from .contract_ir import MixedTensorDomain, StratumSpec, TensorAtom, TensorContract
from .graph_lowering_dp import compile_to_solved_tile_graph
from .hardware_model import NodeArch
from .numerics_ir import IRNode, IRValue, MeshIRGraph
from .tile_monoid_ir import TileMonoidProgram
from .tile_morphism_ir import (
    Locus, MonoidSpecLaw, RoutingHypergraph, adjoint_routing_hypergraph,
    build_collective_routing_hypergraph,
)


@dataclass(frozen=True)
class DifferentiatedGraphResult:
    fwd_bwd_graph: MeshIRGraph; cotangent_inputs: tuple[str, ...]; input_grads: dict[str, str]
    saved_activations: tuple[str, ...]; remat_values: tuple[str, ...]
    fwd_node_count: int; bwd_node_count: int; remat_node_count: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "fwd_node_count": int(self.fwd_node_count), "bwd_node_count": int(self.bwd_node_count),
            "remat_node_count": int(self.remat_node_count), "total_node_count": len(self.fwd_bwd_graph.nodes),
            "cotangent_inputs": list(self.cotangent_inputs), "input_grads": dict(self.input_grads),
            "saved_activations": list(self.saved_activations), "remat_values": list(self.remat_values),
        }


_DTYPE_BYTES = {nir.MG_DTYPE_BF16: 2, nir.MG_DTYPE_F16: 2, nir.MG_DTYPE_F32: 4, nir.MG_DTYPE_I32: 4, nir.MG_DTYPE_U32: 4}
_XFER_ALIASES = {k: nir.COLLECTIVE_ALIASES.get(k, (k, k))[0] for k in CollectiveAlgebra}
_XFER_IMAPS = {
    CollectiveAlgebra.ALL_REDUCE: (ff.TileIndexMapKind.CONTIGUOUS, ff.TileIndexMapKind.CONTIGUOUS, True),
    CollectiveAlgebra.ALL_GATHER: (ff.TileIndexMapKind.CONTIGUOUS, ff.TileIndexMapKind.GATHER, False),
    CollectiveAlgebra.REDUCE_SCATTER: (ff.TileIndexMapKind.SCATTER, ff.TileIndexMapKind.CONTIGUOUS, True),
    CollectiveAlgebra.ALL_TO_ALL: (ff.TileIndexMapKind.GATHER, ff.TileIndexMapKind.SCATTER, False),
}

def _mg_atom(dt: int) -> TensorAtom: return TensorAtom.FP32 if int(dt) == nir.MG_DTYPE_F32 else TensorAtom.BF16
def _u(n: IRNode, i: int, d: int = 0) -> int: return int(n.u[i]) if i < len(n.u) else d
def _f(n: IRNode, i: int, d: float = 0.0) -> float: return float(n.f[i]) if i < len(n.f) else d
def _is_weight(v: IRValue | None) -> bool: return v is not None and v.is_weight

def _uniq(base: str, taken: Any) -> str:
    nm, i = base, 1
    while nm in taken: nm, i = f"{base}_{i}", i + 1
    return nm

def _shape_rc(sh: tuple[int, ...], fb: int = 1) -> tuple[int, int, int]:
    if len(sh) >= 2:
        c, r = max(1, int(sh[-1])), max(1, int(math.prod(max(1, int(d)) for d in sh[:-1])))
        return r * c, r, c
    c = max(1, int(sh[0])) if sh else max(1, int(fb))
    return c, 1, c

def _has_xfer(node: IRNode, elig: bool) -> bool:
    if not elig: return False
    a = node.attrs
    if node.crossing_spec is not None or bool(a.transfer_edge or a.collective or a.collective_kind): return True
    return int((a.world_size if a.world_size is not None else a.tp_size if a.tp_size is not None else 1) or 1) > 1 if (a.world_size is not None or a.tp_size is not None) else True

def _make_grad_val(name: str, tmpl: IRValue | None, *, shape: tuple[int, ...] = (), dtype: int = nir.MG_DTYPE_BF16, is_remat: bool = False) -> IRValue:
    sh = tuple(int(d) for d in (tmpl.shape if (tmpl is not None and tmpl.shape) else shape))
    dt = int(tmpl.mg_dtype if tmpl is not None else dtype); eb = _DTYPE_BYTES.get(dt, 2)
    nel = int(math.prod(max(1, d) for d in sh)) if sh else 0
    if tmpl is not None:
        nb = int(tmpl.nbytes) if (is_remat and tmpl.nbytes > 0 and sh == tmpl.shape and dt == int(tmpl.mg_dtype)) else (nel * eb if nel > 0 else max(eb, int(tmpl.nbytes)))
        return dc_replace(tmpl, name=name, shape=sh, mg_dtype=dt, nbytes=nb, buf_id=-1, buf_kind=nir.MG_BUF_ARENA, is_persistent=False, alias_of=None, alias_byte_off=0, tied_param_id=None, domain=tmpl.domain if is_remat else DataDomain.RESIDUAL_ACT, mem_scope=tmpl.mem_scope if is_remat else nir.MemScope.LOCAL_HBM)
    return IRValue(name=name, shape=sh, mg_dtype=dt, nbytes=nel * eb if nel > 0 else eb, buf_kind=nir.MG_BUF_ARENA, is_persistent=False, domain=DataDomain.RESIDUAL_ACT)

def _topo_order(g: MeshIRGraph) -> list[int]:
    return g.dataflow_index()[2]

def _transfer_prog(
    ck: str, r: int, c: int, ws: int, wc: CodecExpr, lin: bool, ia: TensorAtom, oa: TensorAtom,
    *, monoid_kind: MonoidKind | None = None, combine_ir: MonoidCombineIR | None = None,
    wire_codec_expr: CodecExpr | None = None, is_block_scalar_gain: bool = True,
    extra_meta: tuple[tuple[str, Any], ...] = (),
) -> TileMonoidProgram:
    ck = _XFER_ALIASES[CollectiveAlgebra(ck)]
    bas = "fwht64" if any(b.is_hadamard for b in unwrap_codec_transforms(wire_codec_expr or wc).ortho_bases) else "id"
    return tmi.lift_transfer_to_tile_ir(
        ck, r, c, ws, in_atom=ia, out_atom=oa, in_basis=bas, out_basis=bas,
        wire_codec=wc, wire_codec_expr=wire_codec_expr, is_linear_homomorphic=lin,
        monoid_kind=monoid_kind, combine_ir=combine_ir,
        is_block_scalar_gain=is_block_scalar_gain, extra_meta=extra_meta,
    )


def _resolve_participant_loci(a: NodeAnnotations, ws: int) -> tuple[Locus, ...]:
    raw = a.participants
    if isinstance(raw, (tuple, list)) and raw:
        loci: list[Locus] = []
        for idx, p in enumerate(raw):
            if isinstance(p, Locus):
                loci.append(p)
            elif isinstance(p, ff.Placement):
                loci.append(Locus(int(p.node_id), int(p.device_id)))
            elif isinstance(p, int) and not isinstance(p, bool):
                loci.append(Locus(int(p), 0))
            else:
                loci.append(Locus(idx, 0))
        return tuple(loci)
    return tuple(Locus(r, 0) for r in range(max(1, int(ws))))


def _adj_transfer_stages(
    nd: IRNode, ck: str, ws: int, wc: CodecExpr, lin: bool, r: int, c: int,
) -> tuple[tuple[str, ff.TileTransferEdge, tuple[ff.TileTransferEdge, ...], RoutingHypergraph, CodecExpr, MonoidCombineIR | None, bool], ...]:
    a, rex, eed = nd.attrs, nd.attrs.wire_codec_expr, nd.attrs.transfer_edge
    fwd_op = nd.op if isinstance(nd.op, TransferOp) else None
    bex = (
        rex if isinstance(rex, CodecExpr)
        else (eed.codec if isinstance(eed, ff.TileTransferEdge) else wc)
    )
    sk, dk, red = _XFER_IMAPS.get(ck, (ff.TileIndexMapKind.CONTIGUOUS, ff.TileIndexMapKind.CONTIGUOUS, False))
    is_ortho = any(b.is_hadamard for b in unwrap_codec_transforms(bex).ortho_bases)
    ihad = is_ortho or bool((a.egraph_wire_hadamard_legal if a.egraph_wire_hadamard_legal is not None else False))
    sb = str((a.src_basis if a.src_basis is not None else eed.src_basis if isinstance(eed, ff.TileTransferEdge) else 'had64' if ihad and lin else 'id'))
    db = str((a.dst_basis if a.dst_basis is not None else eed.dst_basis if isinstance(eed, ff.TileTransferEdge) else 'had64' if ihad and lin else 'id'))
    raw_mk = (a.monoid_kind if a.monoid_kind is not None else a.monoid if a.monoid is not None else eed.monoid_kind if isinstance(eed, ff.TileTransferEdge) else None)
    mk = (fwd_op or TransferOp(ck)).reduction(raw_mk)
    if mk is MonoidKind.OVERWRITE and red:
        mk = ck.default_monoid
    fwd_cir: MonoidCombineIR | None = (
        fwd_op.combine if (fwd_op is not None and fwd_op.combine is not None)
        else (a.combine_ir if isinstance(a.combine_ir, MonoidCombineIR) else BUILTIN_COMBINE_IRS.get(mk))
    )
    direction = ScanDirection.REVERSE if ck in (CollectiveAlgebra.AFFINE_SCAN_REV, CollectiveAlgebra.MATRIX_SCAN_REV, CollectiveAlgebra.SUFFIX_SCAN) else ScanDirection.FORWARD
    gain = GainMode.MATRIX_WY if mk is MonoidKind.MATRIX_SCAN else GainMode.SCALAR
    fwd_scan_dir = ScanDirection((a.scan_direction if a.scan_direction is not None else a.direction if a.direction is not None else getattr(eed, 'scan_direction', direction)))
    fwd_gain_mode = GainMode((a.scan_gain_mode if a.scan_gain_mode is not None else getattr(eed, 'scan_gain_mode', gain)))
    fwd_block_sc = bool((a.is_block_scalar_gain if a.is_block_scalar_gain is not None else eed.is_block_scalar_gain if isinstance(eed, ff.TileTransferEdge) else fwd_gain_mode == GainMode.SCALAR))
    fwd_trans_t = bool((a.transition_transpose if a.transition_transpose is not None else eed.transition_transpose if isinstance(eed, ff.TileTransferEdge) else False))
    fwd_root = a.root_rank
    fwd_root_i = int(fwd_root) if (fwd_root is not None and not isinstance(fwd_root, bool)) else None
    loci = _resolve_participant_loci(a, ws)
    mon_law = MonoidSpecLaw.from_combine_ir(fwd_cir) if fwd_cir is not None else None
    raw_rhg = a.routing_hypergraph
    if isinstance(raw_rhg, RoutingHypergraph):
        fwd_rhg = raw_rhg
    else:
        fwd_rhg = build_collective_routing_hypergraph(
            ck,
            loci,
            wire_codec=bex,
            monoid=mon_law,
            root_rank=fwd_root_i,
            scan_direction=fwd_scan_dir,
            src_rank=int((a.src_rank if a.src_rank is not None else 0)),
            dst_rank=int((a.dst_rank if a.dst_rank is not None else 1 if ws > 1 else 0)),
            port_name=str((a.node_id if a.node_id is not None else f'xfer_{ck}')),
        )
    adj_rhg = adjoint_routing_hypergraph(fwd_rhg, wire_codec_adjoint=adjoint_codec_expr)
    adj_codec = adjoint_codec_expr(bex)
    raw_fwd_edges = a.transfer_edges
    if isinstance(raw_fwd_edges, (tuple, list)) and raw_fwd_edges and all(isinstance(e, ff.TileTransferEdge) for e in raw_fwd_edges):
        fwd_edges: tuple[ff.TileTransferEdge, ...] = tuple(raw_fwd_edges)
    elif isinstance(eed, ff.TileTransferEdge):
        fwd_edges = (eed,)
    elif fwd_rhg.hops:
        fwd_edges = tuple(
            ff.TileTransferEdge(
                f"{(a.node_id if a.node_id is not None else f'xfer_{ck}')}_h{hi}",
                ff.Placement(int(h.src.node_id), int(h.src.device_id)),
                ff.Placement(int(h.dst.node_id), int(h.dst.device_id)),
                r,
                c,
                src_index_map=ff.TileIndexMap(sk),
                dst_index_map=ff.TileIndexMap(dk),
                codec=h.wire_codec,
                monoid_kind=mk,
                alg_class=int(fwd_cir.alg_class) if fwd_cir is not None else 0,
                link_id=h.link_id,
                src_basis=sb,
                dst_basis=db,
                skip_encode_fwht=bool((a.skip_encode_fwht if a.skip_encode_fwht is not None else sb == 'had64' and is_ortho and lin)),
                skip_decode_fwht=bool((a.skip_decode_fwht if a.skip_decode_fwht is not None else db == 'had64' and is_ortho and lin)),
                is_block_scalar_gain=fwd_block_sc,
                scan_direction=fwd_scan_dir,
                scan_gain_mode=fwd_gain_mode,
                transition_transpose=fwd_trans_t,
            )
            for hi, h in enumerate(fwd_rhg.hops)
        )
    else:
        p0 = ff.Placement(int(loci[0].node_id), int(loci[0].device_id))
        fwd_edges = (
            ff.TileTransferEdge(
                f"{(a.node_id if a.node_id is not None else f'xfer_{ck}')}_self",
                p0, p0, r, c,
                src_index_map=ff.TileIndexMap(sk), dst_index_map=ff.TileIndexMap(dk),
                codec=bex, monoid_kind=mk,
                alg_class=int(fwd_cir.alg_class) if fwd_cir is not None else 0,
                src_basis=sb, dst_basis=db,
                skip_encode_fwht=bool((a.skip_encode_fwht if a.skip_encode_fwht is not None else sb == 'had64' and is_ortho and lin)),
                skip_decode_fwht=bool((a.skip_decode_fwht if a.skip_decode_fwht is not None else db == 'had64' and is_ortho and lin)),
                is_block_scalar_gain=fwd_block_sc, scan_direction=fwd_scan_dir,
                scan_gain_mode=fwd_gain_mode, transition_transpose=fwd_trans_t,
            ),
        )
    adj_c = ff.adjoint_collective_op(
        ck,
        root_rank=(fwd_root_i if ck in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.ALLREDUCE, CollectiveAlgebra.ALLREDUCE_SUM) else None),
        scan_direction=fwd_scan_dir,
    )
    ack_tuple: tuple[CollectiveAlgebra, ...] = adj_c if isinstance(adj_c, tuple) else (adj_c,)
    per_branch_edges: list[list[ff.TileTransferEdge]] = [[] for _ in range(len(ack_tuple))]
    for fe in reversed(fwd_edges):
        ar = ff.adjoint_tile_transfer_edge(fe)
        ar_t: tuple[ff.TileTransferEdge, ...] = ar if isinstance(ar, tuple) else (ar,)
        for b_idx in range(len(ack_tuple)):
            ae_i = ar_t[min(b_idx, len(ar_t) - 1)]
            per_branch_edges[b_idx].append(dc_replace(ae_i, codec=adjoint_codec_expr(ae_i.codec)))
    out_stages: list[tuple[str, ff.TileTransferEdge, tuple[ff.TileTransferEdge, ...], RoutingHypergraph, CodecExpr, MonoidCombineIR | None, bool]] = []
    for idx, ack in enumerate(ack_tuple):
        b_edges = tuple(per_branch_edges[idx])
        if ack.canonical in (CollectiveAlgebra.ALLGATHER, CollectiveAlgebra.BROADCAST):
            st_mk = MonoidKind.OVERWRITE
        elif ck in (CollectiveAlgebra.ALL_GATHER, CollectiveAlgebra.BROADCAST, CollectiveAlgebra.ONLINE_SOFTMAX):
            st_mk = MonoidKind.SUM
        else:
            st_mk = mk
        st_cir = BUILTIN_COMBINE_IRS.get(st_mk, fwd_cir)
        b_edges = tuple(dc_replace(e, monoid_kind=st_mk, alg_class=st_cir.alg_class) for e in b_edges)
        rep_ae = b_edges[0]
        stage_rhg = adj_rhg
        if ck == CollectiveAlgebra.ONLINE_SOFTMAX and adj_rhg.fold_vertices:
            sum_law = MonoidSpecLaw.from_combine_ir(SUM_COMBINE_IR)
            stage_rhg = dc_replace(
                adj_rhg,
                fold_vertices=tuple(dc_replace(fv, monoid=sum_law) for fv in adj_rhg.fold_vertices),
            )
        hom_ok = is_homomorphic_for_monoid(adj_codec, st_cir if st_cir is not None else st_mk, block_scalar_gain=rep_ae.effective_scalar_gain)
        ae_ortho = any(b.is_hadamard for b in unwrap_codec_transforms(adj_codec).ortho_bases)
        ahad = bool(lin and hom_ok and (ae_ortho or rep_ae.src_basis == "had64" or rep_ae.dst_basis == "had64" or bool((a.egraph_wire_hadamard_legal if a.egraph_wire_hadamard_legal is not None else False))))
        out_stages.append((ack, rep_ae, b_edges, stage_rhg, adj_codec, st_cir, ahad))
    return tuple(out_stages)


class _ReverseModeEmitter:
    def __init__(self, values: dict[str, IRValue], needs_grad: set[str], existing_ids: set[str]) -> None:
        self.values, self.needs_grad, self._used, self._ctr = values, needs_grad, set(existing_ids), 0
        self.cot: dict[str, str] = {}
        self.bwd_nodes: list[IRNode] = []
        self._cur_fwd: IRNode | None = None

    def _emit_bwd(self, node: IRNode, fwd: IRNode | None = None) -> None:
        if (src := fwd if fwd is not None else self._cur_fwd) is not None:
            node = dc_replace(node, region_id=int(src.region_id), branch_id=int(src.branch_id), numerics=src.numerics, cert=src.cert)
        self.bwd_nodes.append(node)

    def _nid(self, stem: str) -> str:
        while (c := f"bwd_{self._ctr}_{stem}") in self._used: self._ctr += 1
        self._ctr += 1; self._used.add(c); return c

    def reg(self, base: str, tmpl: str | None, *, shape: tuple[int, ...] = (), dtype: int = nir.MG_DTYPE_BF16) -> str:
        nm = _uniq(base, self.values)
        self.values[nm] = _make_grad_val(nm, self.values.get(tmpl) if tmpl else None, shape=shape, dtype=dtype)
        return nm

    def accum(self, v: str, g: str) -> None:
        self.cot[v] = g if v not in self.cot else self._pw([self.cot[v], g], f"d_{v}_acc", v if v in self.values else g, nir.MG_EW_ADD, PointwiseKind.ADD, extra=NodeAnnotations(ad_accum_for=v), stem=f"accum_{v}")

    def _od(self, nd: IRNode) -> tuple[str, str] | None:
        return (o, self.cot[o]) if (o := next((x for x in nd.outputs if x and x in self.cot), None)) else None

    def _infer_mnk(self, nd: IRNode, x: str | None, w: str | None, out: str) -> tuple[int, int, int]:
        xsh, wsh, ysh = (self.values[s].shape if (s and s in self.values) else () for s in (x, w, out))
        return (
            max(1, _u(nd, 0) or (int(math.prod(xsh[:-1])) if len(xsh) >= 2 else 1)),
            max(1, _u(nd, 1) or (int(wsh[0]) if len(wsh) >= 2 else (int(ysh[-1]) if ysh else 1))),
            max(1, _u(nd, 2) or (int(xsh[-1]) if xsh else (int(wsh[1]) if len(wsh) >= 2 else 1))),
        )

    def _pw(self, inps: list[str | None], base: str, tmpl: str, sub: int, op: PointwiseKind, *, alpha: float = 1.0, beta: float = 0.0, expr: ScalarExpr | None = None, is_bwd: bool = False, bwd_of: str = "", extra: NodeAnnotations = NodeAnnotations(), stem: str | None = None) -> str:
        out = self.reg(base, tmpl); v = self.values[out]; nel, r, c = _shape_rc(v.shape, 1); at = _mg_atom(v.mg_dtype)
        self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, v.mg_dtype, inps, [out], [nel, sub, 0, 0, 0, 0, 0, 0], [float(alpha), float(beta), 0.0, 0.0], attrs=extra.updated(ad_phase=ADPhase.BACKWARD, op_kind=op, node_id=self._nid(stem or f"{op}_{out}"), tile_program=tmi.lift_pointwise_to_tile_ir(nel, op, rows=r, cols=c, in_atom=at, out_atom=at, alpha=alpha, beta=beta, expr=expr, is_bwd=is_bwd, bwd_of=bwd_of))))
        return out

    def _ct(
        self, kind: int, ok: str, lhs: str, rhs: str, base: str, tmpl: str | None, ash: tuple[int, ...], bsh: tuple[int, ...], osh: tuple[int, ...], ud: tuple[int, int, int],
        ta: bool, tb: bool, dt: int, stem: str, *, fwd_contract: TensorContract | None = None, fwd_attrs: NodeAnnotations | None = None, adjoint_codec: bool = False,
    ) -> str:
        out = self.reg(base, tmpl, shape=osh, dtype=dt)
        ia, odt = _mg_atom(self.values[lhs].mg_dtype if lhs in self.values else dt), self.values[out].mg_dtype
        ad_dom = bd_dom = MixedTensorDomain.uniform(max(1, ud[2]), ia)
        tp_fwd_in = fwd_attrs.tile_program if fwd_attrs is not None else None
        src_a_dom = (
            fwd_contract.a_domain if (fwd_contract is not None and fwd_contract.a_domain is not None)
            else (tp_fwd_in.inputs[0].domain if (isinstance(tp_fwd_in, TileMonoidProgram) and len(tp_fwd_in.inputs) >= 1) else None)
        )
        src_b_dom = (
            fwd_contract.b_domain if (fwd_contract is not None and fwd_contract.b_domain is not None)
            else (tp_fwd_in.inputs[1].domain if (isinstance(tp_fwd_in, TileMonoidProgram) and len(tp_fwd_in.inputs) >= 2) else None)
        )
        def _resize_dom(dom: MixedTensorDomain, nk: int) -> MixedTensorDomain:
            ext = max(1, int(nk))
            if (
                int(dom.k_raw) == ext
                and bool(dom.strata)
                and all(int(s.col_extent) >= 1 for s in dom.strata)
                and sum(int(s.col_extent) for s in dom.strata) == ext
            ):
                return dom
            if not dom.strata:
                return MixedTensorDomain.uniform(ext, dom.primary_atom)
            if len(dom.strata) == 1:
                st0 = dom.strata[0]
                return MixedTensorDomain.uniform(
                    ext,
                    st0.atom,
                    scale_group=int(st0.scale_group),
                    basis=st0.basis,
                    buf_slot=int(st0.buf_slot),
                    scale_slot=int(st0.scale_slot),
                    codec_expr=st0.codec_expr,
                )
            if ext < len(dom.strata):
                kept = tuple(dc_replace(st, col_start=idx, col_extent=1) for idx, st in enumerate(dom.strata[:ext]))
                return MixedTensorDomain(strata=kept, perm_indices=(), k_raw=ext)
            tot = max(1, sum(max(1, int(s.col_extent)) for s in dom.strata))
            n_st = len(dom.strata)
            new_strata: list[StratumSpec] = []
            col = 0
            rem = ext
            for idx, st in enumerate(dom.strata):
                if idx == n_st - 1:
                    w = max(1, rem)
                else:
                    min_rest = n_st - 1 - idx
                    prop = max(1, int(round(ext * (max(1, int(st.col_extent)) / tot))))
                    w = min(prop, max(1, rem - min_rest))
                new_strata.append(dc_replace(st, col_start=col, col_extent=w))
                col += w
                rem = max(0, rem - w)
            return MixedTensorDomain(strata=tuple(new_strata), perm_indices=(), k_raw=col)
        if src_a_dom is not None or src_b_dom is not None:
            if ok == "linear_dx":
                if src_a_dom is not None:
                    ad_dom = _resize_dom(src_a_dom, ud[2])
                if src_b_dom is not None:
                    bd_dom = _resize_dom(src_b_dom, ud[2])
            elif ok == "linear_dw":
                if src_a_dom is not None:
                    bd_dom = _resize_dom(src_a_dom, ud[2])
                if src_b_dom is not None:
                    ad_dom = _resize_dom(src_b_dom, ud[2])
            else:
                if src_a_dom is not None: ad_dom = src_a_dom
                if src_b_dom is not None: bd_dom = src_b_dom
        base_ec = TensorContract.from_matmul(ash, bsh, trans_a=ta, trans_b=tb, a_domain=ad_dom, b_domain=bd_dom)
        if fwd_contract is not None:
            ep_up = dc_replace(base_ec.epilogue, scale_a=float(fwd_contract.scale_a), scale_b=float(fwd_contract.scale_b), debias_scheme=fwd_contract.debias_scheme, sym_upper_mirror=bool(fwd_contract.sym_upper_mirror))
            eff_m = fwd_contract.m_dims if (fwd_contract.m_dims and math.prod(fwd_contract.m_dims) == int(base_ec.M)) else base_ec.m_dims
            eff_b = fwd_contract.batch_dims if (fwd_contract.batch_dims and math.prod(fwd_contract.batch_dims) == int(base_ec.total_batch)) else base_ec.batch_dims
            ec = dc_replace(base_ec, trans_a=ta, trans_b=tb, a_domain=ad_dom, b_domain=bd_dom, compute_atom=fwd_contract.compute_atom, batch_dims=eff_b, m_dims=eff_m, epilogue=ep_up)
        else: ec = dc_replace(base_ec, trans_a=ta, trans_b=tb)
        extra_attrs = NodeAnnotations()
        if fwd_attrs is not None:
            tp_fwd = fwd_attrs.tile_program
            meta = dict(tp_fwd.metadata) if isinstance(tp_fwd, TileMonoidProgram) else {}
            def inherit(value, fallback):
                return fallback if value is None else value
            def adj_codec(value):
                return adjoint_codec_expr(value) if adjoint_codec and isinstance(value, CodecExpr) else value
            extra_attrs = NodeAnnotations(
                layer_idx=inherit(fwd_attrs.layer_idx, meta.get("layer_idx")),
                antithetic_depth_idx=inherit(fwd_attrs.antithetic_depth_idx, meta.get("antithetic_depth_idx")),
                walsh_row=inherit(fwd_attrs.walsh_row, meta.get("walsh_row")),
                rad_sign_mask=inherit(fwd_attrs.rad_sign_mask, meta.get("rad_sign_mask")),
                debias_scheme=inherit(fwd_attrs.debias_scheme, meta.get("debias_scheme")),
                indirect_domain=fwd_attrs.indirect_domain,
            )
            if ok in ("linear", "linear_dx", "linear_dw", "contract"):
                extra_attrs = extra_attrs.updated(
                    weight_codec=adj_codec(inherit(fwd_attrs.weight_codec, getattr(tp_fwd, "weight_codec", None))),
                    codec_expr=adj_codec(inherit(fwd_attrs.codec_expr, meta.get("codec_expr"))),
                    in_hadamard_basis=inherit(fwd_attrs.in_hadamard_basis, meta.get("in_hadamard_basis")),
                    skip_fwht=inherit(fwd_attrs.skip_fwht, meta.get("skip_fwht")),
                    act_codomain=inherit(fwd_attrs.act_codomain, meta.get("act_codomain")),
                    b_domain=inherit(fwd_attrs.b_domain, meta.get("b_domain")),
                )
        tp = tmi.lift_contract_to_tile_ir(ec, out_domain=MixedTensorDomain.uniform(max(1, ud[1]), _mg_atom(odt)), attrs=extra_attrs)
        self._emit_bwd(IRNode(kind, odt, [lhs, rhs], [out], [ud[0], ud[1], ud[2], 0, 0, 0, 0, 0], attrs=extra_attrs.updated(ad_phase=ADPhase.BACKWARD, op_kind=ok, node_id=self._nid(stem), contract=ec, tile_program=tp)))
        return out

    def _bias(self, dy: str, b: str, r: int, c: int, dt: int) -> str:
        db = self.reg(f"d_{b}", b, shape=(c,), dtype=dt)
        tp = tmi.lift_pointwise_to_tile_ir(c, PointwiseKind.BIAS_BWD, rows=1, cols=c, in_atom=_mg_atom(self.values[dy].mg_dtype if dy in self.values else dt), out_atom=_mg_atom(self.values[db].mg_dtype))
        self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, self.values[db].mg_dtype, [dy], [db], [c, nir.MG_EW_ADD, r, 0, 0, 0, 0, 0], attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="bias_bwd", reduce_rows=r, cols=c, node_id=self._nid(f"bias_bwd_{b}"), tile_program=tp)))
        return db

    def _xfer_all(self, fwd: IRNode, ig: str, tmpl: str, base: str, suf: str, *, dck: str = "", sov: tuple[int, int] | None = None) -> tuple[str, ...]:
        a, tp, op = fwd.attrs, fwd.attrs.tile_program, fwd.op
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) else {}
        op_ck = op.collective_kind if isinstance(op, (ContractOp, TransferOp)) else ""
        ck = _XFER_ALIASES[CollectiveAlgebra(op_ck or tpm.get("collective_kind") or dck or CollectiveAlgebra.P2P)]
        ws, wc = max(1, int((a.world_size if a.world_size is not None else a.tp_size if a.tp_size is not None else tpm.get('world_size', 2)) or 2)), a.wire_codec_expr or tpm.get("wire_codec_expr") or a.wire_codec or ATOM_WIRE_BF16
        ml = ck not in (CollectiveAlgebra.ALL_REDUCE, CollectiveAlgebra.REDUCE_SCATTER) or (op if isinstance(op, TransferOp) else TransferOp(ck)).reduction((a.monoid_kind if a.monoid_kind is not None else a.monoid)) in (MonoidKind.SUM, MonoidKind.OVERWRITE)
        lin = bool(tpm.get("is_linear_homomorphic", (a.egraph_wire_hadamard_legal if a.egraph_wire_hadamard_legal is not None else ml))) and ml
        ref = next((x for x in fwd.inputs if x), None) or next((x for x in fwd.outputs if x), None)
        _, r, c = _shape_rc(self.values[ref].shape if (ref and ref in self.values) else (), _u(fwd, 0, 1))
        if sov: r, c = max(1, int(sov[0])), max(1, int(sov[1]))
        stages = _adj_transfer_stages(fwd, ck, ws, wc, lin, r, c)
        outs: list[str] = []
        for st_i, (ack, ae, adj_edges, adj_rhg, aex, st_cir, ahad) in enumerate(stages):
            st_base = base if len(stages) == 1 else f"{base}_p{st_i}"
            dx = self.reg(st_base, tmpl, shape=(r, c), dtype=int(fwd.mg_dtype)); dt = self.values[dx].mg_dtype; at = _mg_atom(dt)
            ex_meta: tuple[tuple[str, Any], ...] = (
                ("scan_direction", ae.scan_direction),
                ("scan_gain_mode", ae.scan_gain_mode),
                ("operand_order", ae.operand_order),
                ("transition_transpose", ae.transition_transpose),
            )
            ba = NodeAnnotations(
                ad_phase=ADPhase.BACKWARD, op_kind="transfer",
                node_id=self._nid(f"transfer_{ack}_{suf}_p{st_i}" if len(stages) > 1 else f"transfer_{ack}_{suf}"),
                adjoint_of_transfer=True, adjoint_product_idx=st_i, adjoint_product_arity=len(stages),
                collective=True, collective_kind=ack, fwd_collective_kind=ck, world_size=ws,
                wire_codec=aex, wire_codec_expr=aex,
                transfer_edge=ae, transfer_edges=adj_edges, routing_hypergraph=adj_rhg,
                monoid_kind=ae.monoid_kind, scan_gain_mode=ae.scan_gain_mode,
                is_block_scalar_gain=ae.is_block_scalar_gain, scan_direction=ae.scan_direction,
                operand_order=ae.operand_order, transition_transpose=ae.transition_transpose,
                src_rank=int(ae.src.node_id if (ae.src.node_id != ae.dst.node_id) else ae.src.device_id),
                dst_rank=int(ae.dst.node_id if (ae.src.node_id != ae.dst.node_id) else ae.dst.device_id),
                src_basis=ae.src_basis, dst_basis=ae.dst_basis,
                skip_encode_fwht=ae.skip_encode_fwht, skip_decode_fwht=ae.skip_decode_fwht,
                egraph_wire_hadamard_legal=ahad,
                tile_program=_transfer_prog(
                    ack, r, c, ws, aex, ahad or lin, at, at,
                    monoid_kind=ae.monoid_kind, combine_ir=st_cir, wire_codec_expr=aex,
                    is_block_scalar_gain=ae.is_block_scalar_gain, extra_meta=ex_meta,
                ),
                combine_ir=st_cir, root_rank=a.root_rank, participants=a.participants,
            )
            # Each product adjoint branch (e.g. bwd_dq, bwd_dkv) consumes the same upstream cotangent ig independently.
            self._emit_bwd(
                IRNode(
                    nir.MG_OP_ALLREDUCE if (ack == CollectiveAlgebra.ALL_REDUCE or not isinstance(op, TransferOp)) else int(fwd.kind),
                    dt, [ig], [dx], [r * c, r, c, 0, 0, 0, 0, 0],
                    op=TransferOp(collective_kind=ack, combine=st_cir),
                    attrs=ba,
                ),
                fwd=fwd,
            )
            outs.append(dx)
        return tuple(outs)

    def _xfer(self, fwd: IRNode, ig: str, tmpl: str, base: str, suf: str, *, dck: str = "", sov: tuple[int, int] | None = None) -> str:
        return self._xfer_all(fwd, ig, tmpl, base, suf, dck=dck, sov=sov)[0]

    def _vjp_contraction(self, nd: IRNode, op: ContractOp) -> None:
        if (od := self._od(nd)) is None: return
        out, dy = od
        tp = nd.attrs.tile_program
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) else {}
        if op.is_dual:
            self._vjp_gate_up_act(nd); return
        if op.is_grouped:
            self._vjp_grouped_contraction(nd, op); return
        x, w, b = (nd.inputs[i] if i < len(nd.inputs) else None for i in range(3))
        ec = nd.attrs.contract; fwd_ec = ec if isinstance(ec, TensorContract) else None
        ta = bool(fwd_ec.trans_a) if fwd_ec is not None else (bool(tpm["trans_a"]) if "trans_a" in tpm else op.trans_a)
        tb = bool(fwd_ec.trans_b) if fwd_ec is not None else (bool(tpm["trans_b"]) if "trans_b" in tpm else op.trans_b)
        if fwd_ec is not None:
            m, n, k = max(1, int(fwd_ec.total_batch) * int(fwd_ec.M)), max(1, int(fwd_ec.N)), max(1, int(fwd_ec.K))
        elif isinstance(tp, TileMonoidProgram) and tp.has_contraction:
            m, n, k = max(1, int(tp.batch) * int(tp.m)), max(1, int(tp.n)), max(1, int(tp.k))
        else:
            xsh, wsh, ysh = (self.values[s].shape if (s and s in self.values) else () for s in (x, w, out))
            if not ta and tb: m, n, k = self._infer_mnk(nd, x, w, out)
            elif not ta and not tb:
                m = max(1, _u(nd, 0) or (int(math.prod(xsh[:-1])) if len(xsh) >= 2 else 1))
                n = max(1, _u(nd, 1) or (int(wsh[-1]) if len(wsh) >= 2 else (int(ysh[-1]) if ysh else 1)))
                k = max(1, _u(nd, 2) or (int(xsh[-1]) if xsh else (int(wsh[0]) if len(wsh) >= 2 else 1)))
            else:
                m = max(1, _u(nd, 0) or (int(xsh[-1]) if len(xsh) >= 2 else (int(ysh[0]) if ysh else 1)))
                n = max(1, _u(nd, 1) or (int(wsh[0] if tb else wsh[-1]) if len(wsh) >= 2 else (int(ysh[-1]) if ysh else 1)))
                k = max(1, _u(nd, 2) or (int(math.prod(xsh[:-1])) if len(xsh) >= 2 else 1))
        dt = self.values[dy].mg_dtype if dy in self.values else int(nd.mg_dtype)
        edy = self._xfer(nd, dy, out, f"d_{out}_pub", f"publish_{out}", dck="all_reduce", sov=(m, n)) if _has_xfer(nd, op.is_publish) else dy
        batched = fwd_ec is not None and bool(fwd_ec.batch_dims) and int(fwd_ec.total_batch) > 1
        bd = fwd_ec.batch_dims if (batched and fwd_ec is not None) else ()
        m_loc = int(fwd_ec.M) if (batched and fwd_ec is not None) else m
        b_batched = batched and fwd_ec is not None and len(fwd_ec.b_shape) >= 3
        dy_sh = (*bd, m_loc, n)
        a_sh = (*bd, k, m_loc) if ta else (*bd, m_loc, k)
        b_sh = ((*bd, n, k) if tb else (*bd, k, n)) if b_batched else ((n, k) if tb else (k, n))
        ct_map = {(False, True): (nir.MG_OP_LINEAR, "linear"), (False, False): (nir.MG_OP_LINEAR_DX, "linear_dx"), (True, False): (nir.MG_OP_LINEAR_DW, "linear_dw"), (True, True): (nir.MG_OP_AIR_KERNEL, "contract")}
        prop_fwd = fwd_ec
        prop_attrs = nd.attrs
        if x and w and x in self.needs_grad:
            lhs, rhs, t1, t2, lsh, rsh, ud = (edy, w, False, not tb, dy_sh, b_sh, (m, k, n)) if not ta else (w, edy, tb, True, b_sh, dy_sh, (k, m, n))
            ck, ok = ct_map[(t1, t2)]
            self.accum(x, self._ct(ck, ok, lhs, rhs, f"d_{x}", x, lsh, rsh, a_sh, ud, t1, t2, dt, f"{ok}_{x}", fwd_contract=prop_fwd, fwd_attrs=prop_attrs, adjoint_codec=True))
        if x and w and w in self.needs_grad:
            dy_b, a_b = (dy_sh, a_sh) if b_batched else ((m, n), (k, m) if ta else (m, k))
            lhs, rhs, t1, t2, lsh, rsh, ud = (x, edy, not ta, False, a_b, dy_b, (k, n, m)) if not tb else (edy, x, True, ta, dy_b, a_b, (n, k, m))
            ck, ok = ct_map[(t1, t2)]
            self.accum(w, self._ct(ck, ok, lhs, rhs, f"d_{w}", w, lsh, rsh, b_sh, ud, t1, t2, dt, f"{ok}_{w}", fwd_contract=prop_fwd, fwd_attrs=prop_attrs, adjoint_codec=True))
        if b and not ta and tb and b in self.needs_grad:
            self.accum(b, self._bias(edy, b, m, n, dt))

    def _vjp_scalar_expr(
        self, e: ScalarExpr, dy: str, var_to_edge: Mapping[str, str], *,
        label: str, alpha_v: float = 1.0, active_vars: Mapping[str, bool] | None = None,
    ) -> dict[str, str]:
        grads: dict[str, str] = {}
        full_env = {"dy": dy, **var_to_edge}
        for vname, inm in var_to_edge.items():
            if not (active_vars[vname] if active_vars is not None else (inm in self.needs_grad)):
                continue
            d_expr = scalar_expr_diff(e, vname)
            if isinstance(d_expr, ScalarConst):
                if d_expr.value == 0.0: continue
                grads[vname] = dy if d_expr.value == 1.0 else self._pw([dy], f"d_{inm}_scale", inm, nir.MG_EW_SCALE, PointwiseKind.SCALE, alpha=float(d_expr.value))
                continue
            if isinstance(d_expr, ScalarVar) and d_expr.name in var_to_edge:
                grads[vname] = self._pw([dy, var_to_edge[d_expr.name]], f"d_{inm}_mul", inm, nir.MG_EW_MUL, PointwiseKind.MUL)
                continue
            bwd_expr = ScalarBinary(ScalarBinaryOp.MUL, ScalarVar("dy"), d_expr)
            bwd_op = PointwiseOp(expr=bwd_expr, is_bwd=True, bwd_of=label)
            bwd_inps: list[str | None] = [full_env[v] for v in bwd_op.input_vars]
            grads[vname] = self._pw(
                bwd_inps, f"d_{inm}_{label}", inm, nir.MG_EW_MUL, PointwiseKind.POINTWISE_BWD,
                alpha=alpha_v, expr=bwd_expr, is_bwd=True, bwd_of=label,
                extra=NodeAnnotations(bwd_of=label, bwd_scalar_expr=bwd_expr),
            )
        return grads

    def _vjp_gate_up_act(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or len(nd.inputs) < 3 or not all(nd.inputs[:3]): return
        out, dy = od; x, wg, wu = nd.inputs[0], nd.inputs[1], nd.inputs[2]; assert x and wg and wu
        nx, nwg, nwu = x in self.needs_grad, wg in self.needs_grad, wu in self.needs_grad
        if not (nx or nwg or nwu): return
        m, n, k = self._infer_mnk(nd, x, wg, out); dt = self.values[dy].mg_dtype if dy in self.values else int(nd.mg_dtype)
        fwd_ec = nd.attrs.contract if isinstance(nd.attrs.contract, TensorContract) else None
        def _branch_attrs(tag: str, wnm: str) -> NodeAnnotations:
            ba = nd.attrs
            w_val = self.values.get(wnm)
            wc = (nd.attrs.gate_weight_codec if tag == "gate" else nd.attrs.up_weight_codec) or (getattr(w_val, "codec_expr", None) if w_val is not None else None) or nd.attrs.weight_codec
            if wc is not None:
                ba = ba.updated(weight_codec=wc)
                if isinstance(wc, CodecExpr):
                    ba = ba.updated(codec_expr=wc)
            if (bd := (nd.attrs.gate_b_domain if tag == "gate" else nd.attrs.up_b_domain)) is not None:
                ba = ba.updated(b_domain=bd)
            return ba
        g_attrs, u_attrs = _branch_attrs("gate", wg), _branch_attrs("up", wu)
        saved_g, saved_u = nd.attrs.saved_gate, nd.attrs.saved_up
        if isinstance(saved_g, str) and saved_g in self.values and isinstance(saved_u, str) and saved_u in self.values:
            gate, up = saved_g, saved_u
        else:
            gate = self._ct(nir.MG_OP_LINEAR, "linear", x, wg, f"{out}_gate_recomp", out, (m, k), (n, k), (m, n), (m, n, k), False, True, dt, f"gate_recomp_{out}", fwd_contract=fwd_ec, fwd_attrs=g_attrs)
            up = self._ct(nir.MG_OP_LINEAR, "linear", x, wu, f"{out}_up_recomp", out, (m, k), (n, k), (m, n), (m, n, k), False, True, dt, f"up_recomp_{out}", fwd_contract=fwd_ec, fwd_attrs=u_attrs)
        act_k = ActivationKind((nd.attrs.act_kind if nd.attrs.act_kind is not None else ActivationKind.SILU if _u(nd, 3, 1) == 1 else ActivationKind.GELU))
        glu_expr = ScalarBinary(ScalarBinaryOp.MUL, ScalarUnary(ScalarUnaryOp.GELU if act_k in (ActivationKind.GELU, ActivationKind.GEGLU) else ScalarUnaryOp.SILU, ScalarVar("x")), ScalarVar("y"))
        act_u = ActivationKind.GELU if act_k in (ActivationKind.GELU, ActivationKind.GEGLU) else ActivationKind.SILU
        grads = self._vjp_scalar_expr(glu_expr, dy, {"x": gate, "y": up}, label=f"{act_u}_glu", active_vars={"x": nx or nwg, "y": nx or nwu})
        for tag, gr, wn, nw, br_a in (("gate", grads.get("x"), wg, nwg, g_attrs), ("up", grads.get("y"), wu, nwu, u_attrs)):
            if gr and nx: self.accum(x, self._ct(nir.MG_OP_LINEAR_DX, "linear_dx", gr, wn, f"d_{x}_{tag}", x, (m, n), (n, k), (m, k), (m, k, n), False, False, dt, f"{tag}_dx_{x}", fwd_contract=fwd_ec, fwd_attrs=br_a, adjoint_codec=True))
            if gr and nw: self.accum(wn, self._ct(nir.MG_OP_LINEAR_DW, "linear_dw", gr, x, f"d_{wn}", wn, (m, n), (m, k), (n, k), (n, k, m), True, False, dt, f"{tag}_dw_{wn}", fwd_contract=fwd_ec, fwd_attrs=br_a, adjoint_codec=True))

    def _vjp_bias_add(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or not (inps := [x for x in nd.inputs if x]): return
        if inps[0] in self.needs_grad: self.accum(inps[0], od[1])
        if len(inps) > 1 and inps[1] in self.needs_grad:
            _, sr, sc = _shape_rc((self.values[od[1]].shape if od[1] in self.values else ()) or (self.values[od[0]].shape if od[0] in self.values else ()), 1)
            ba = nd.attrs.bias_add
            r = max(1, int(ba.get("rows", sr) or sr)) if isinstance(ba, Mapping) else max(1, _u(nd, 0) or sr)
            c = max(1, int(ba.get("cols", sc) or sc)) if isinstance(ba, Mapping) else max(1, _u(nd, 1) or sc)
            self.accum(inps[1], self._bias(od[1], inps[1], r, c, self.values[od[1]].mg_dtype if od[1] in self.values else int(nd.mg_dtype)))

    def _vjp_transpose(self, nd: IRNode, op: IndexMapOp) -> None:
        if (od := self._od(nd)) is None or not (x := next((i for i in nd.inputs if i), None)) or x not in self.needs_grad: return
        dy, xsh, dysh = od[1], (self.values[x].shape if x in self.values else ()), (self.values[od[1]].shape if od[1] in self.values else ())
        dx = self.reg(f"d_{x}", x, shape=tuple(reversed(dysh)) if len(dysh) == 2 else xsh, dtype=self.values[dy].mg_dtype if dy in self.values else int(nd.mg_dtype))
        dxv = self.values[dx]; ad, bd, ct = _u(nd, 0) or (int(xsh[0]) if len(xsh) >= 2 else 1), _u(nd, 1) or (int(xsh[1]) if len(xsh) >= 2 else 1), _u(nd, 2, 1) or (int(math.prod(xsh[2:])) if len(xsh) > 2 else 1)
        nel, r, c = _shape_rc(dxv.shape, max(1, ad * bd * ct)); at = _mg_atom(dxv.mg_dtype)
        rp = op.perm or (tuple(int(p) for p in nd.attrs.perm) if isinstance(nd.attrs.perm, (tuple, list)) and nd.attrs.perm else ())
        inv_perm: tuple[int, ...] = ()
        if rp:
            inv = [0] * len(rp)
            for i, p in enumerate(rp): inv[int(p)] = i
            inv_perm = tuple(inv)
        tp_t = dc_replace(tmi.lift_pointwise_to_tile_ir(nel, PointwiseKind.TRANSPOSE, rows=r, cols=c, in_atom=at, out_atom=at), op=IndexMapOp(kind=IndexMapKind.TRANSPOSE, perm=inv_perm))
        ba = NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="transpose", node_id=self._nid(f"transpose_bwd_{x}"),
                             tile_program=tp_t, perm=inv_perm or None, dim0=nd.attrs.dim0, dim1=nd.attrs.dim1)
        self._emit_bwd(IRNode(nir.MG_OP_TRANSPOSE, dxv.mg_dtype, [dy], [dx], [bd, ad, ct, _u(nd, 3) or _DTYPE_BYTES.get(dxv.mg_dtype, 2), _u(nd, 4, 0), 0, 0, 0], attrs=ba), fwd=nd)
        self.accum(x, dx)

    def _vjp_concat(self, nd: IRNode, op: IndexMapOp) -> None:
        if (od := self._od(nd)) is None or not (inps := [x for x in nd.inputs if x]): return
        osh = (self.values[od[0]].shape if od[0] in self.values else ()) or (self.values[od[1]].shape if od[1] in self.values else ())
        ndim = len(osh)
        if op.concat_dim >= 0 or nd.attrs.dim is not None or nd.attrs.concat_dim is not None:
            rd = op.concat_dim if op.concat_dim >= 0 else int((nd.attrs.dim if nd.attrs.dim is not None else nd.attrs.concat_dim if nd.attrs.concat_dim is not None else -1))
            cd = (rd + ndim) if (rd < 0 and ndim > 0) else max(0, rd)
        elif ndim > 0 and all(nm in self.values and len(self.values[nm].shape) == ndim for nm in inps):
            cd = next((ax for ax in range(ndim) if sum(int(self.values[nm].shape[ax]) for nm in inps) == int(osh[ax]) and all(all(int(self.values[nm].shape[j]) == int(osh[j]) for j in range(ndim) if j != ax) for nm in inps)), ndim - 1)
        else: cd = max(0, ndim - 1)
        off = 0
        for idx, nm in enumerate(inps):
            iv = self.values.get(nm); sz = int(iv.shape[cd]) if (iv and cd < len(iv.shape)) else (_u(nd, 1 + idx) if idx in (0, 1) and _u(nd, 1 + idx) > 0 else 1)
            if nm in self.needs_grad:
                dx = self.reg(f"d_{nm}_slice", nm, shape=iv.shape if iv else osh, dtype=self.values[od[1]].mg_dtype if od[1] in self.values else int(nd.mg_dtype))
                dxv = self.values[dx]; nel, r, c = _shape_rc(dxv.shape, max(1, sz)); at = _mg_atom(dxv.mg_dtype)
                tp_s = dc_replace(tmi.lift_pointwise_to_tile_ir(nel, PointwiseKind.SLICE, rows=r, cols=c, in_atom=at, out_atom=at), op=IndexMapOp(kind=IndexMapKind.SLICE, concat_dim=cd))
                self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, dxv.mg_dtype, [od[1]], [dx], [nel, nir.MG_EW_COPY, off, sz, cd, 0, 0, 0], attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="slice", bwd_of="concat", concat_dim=cd, slice_dim=cd, slice_offset=off, slice_size=sz, node_id=self._nid(f"concat_slice_{nm}"), tile_program=tp_s)), fwd=nd)
                self.accum(nm, dx)
            off += sz

    def _vjp_pointwise(self, nd: IRNode, op: PointwiseOp) -> None:
        if op.broadcast_mod > 0:
            self._vjp_bias_add(nd); return
        if (od := self._od(nd)) is None or not (inps := [x for x in nd.inputs if x]): return
        dy = od[1]
        in_vars = op.input_vars
        var_to_edge = {in_vars[i]: inps[i] for i in range(min(len(in_vars), len(inps)))}
        bwd_name = op.kind
        alpha_v = _f(nd, 0, float((nd.attrs.alpha if nd.attrs.alpha is not None else 1.0)))
        if bwd_name is PointwiseKind.SOFTCAP:
            cap = float((nd.attrs.softcap if nd.attrs.softcap is not None else nd.attrs.cap if nd.attrs.cap is not None else alpha_v))
            alpha_v = cap if cap > 0.0 else alpha_v
        for vname, gr in self._vjp_scalar_expr(op.expr, dy, var_to_edge, label=bwd_name, alpha_v=alpha_v).items():
            self.accum(var_to_edge[vname], gr)

    def _vjp_frame_cast(self, nd: IRNode, op: FrameCastOp) -> None:
        if (od := self._od(nd)) is None or not (x := next((i for i in nd.inputs if i), None)) or x not in self.needs_grad: return
        dy, a, tp, adj = od[1], nd.attrs, nd.attrs.tile_program, op.adjoint()
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) else {}
        dx = self.reg(f"d_{x}", x)
        if op.is_rope:
            xsh = self.values[x].shape if x in self.values else ()
            r, nh, hd = int((a.rows if a.rows is not None else tpm.get('rows', 0)) or 0), int((a.num_heads if a.num_heads is not None else a.num_q_heads if a.num_q_heads is not None else tpm.get('num_heads', 0)) or 0), int((a.head_dim if a.head_dim is not None else tpm.get('head_dim', 0)) or 0)
            if len(xsh) >= 3: r, nh, hd = r or int(math.prod(max(1, int(d)) for d in xsh[:-2])), nh or int(xsh[-2]), hd or int(xsh[-1])
            elif len(xsh) == 2: r, hd = r or int(xsh[0]), hd or _u(nd, 2) or 128; nh = nh or max(1, int(xsh[1]) // max(1, hd))
            r, nh, hd = max(1, r or _u(nd, 0) or 1), max(1, nh or _u(nd, 1) or 1), max(1, hd or _u(nd, 2) or 64)
            self._emit_bwd(IRNode(nir.MG_OP_HEAD_NORM_ROPE, self.values[dx].mg_dtype, [dy, *nd.inputs[1:]], [dx], list(nd.u), list(nd.f), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="rope", standalone_rope=True, node_id=self._nid(f"rope_inv_{x}"), rows=r, num_heads=nh, head_dim=hd, inverse=adj.rope_inverse, rope_inverse=adj.rope_inverse, tile_program=tmi.lift_rope_to_tile_ir(r, nh, hd, inverse=adj.rope_inverse, atom=_mg_atom(self.values[dx].mg_dtype)))), fwd=nd)
        else:
            _, sr, sc = _shape_rc(self.values[x].shape if x in self.values else (), 1)
            r, c = max(1, int((a.rows if a.rows is not None else _u(nd, 0) or sr) or sr)), max(1, int((a.cols if a.cols is not None else _u(nd, 1) or sc) or sc))
            self._emit_bwd(IRNode(nir.MG_OP_QUANT_MATERIALIZE, self.values[dx].mg_dtype, [dy], [dx], [r, c, 0, 0, 0, 0, 0, 0], attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="repr_convert", node_id=self._nid(f"repr_convert_adj_{x}"), rows=r, cols=c, src_basis=adj.src_basis, dst_basis=adj.dst_basis, src_codomain=adj.src_codomain, dst_codomain=adj.dst_codomain, src_gauge=adj.src_gauge, dst_gauge=adj.dst_gauge, tile_program=tmi.lift_repr_convert_to_tile_ir(r, c, src_basis=adj.src_basis, dst_basis=adj.dst_basis, src_codomain=adj.src_codomain, dst_codomain=adj.dst_codomain, src_gauge=adj.src_gauge, dst_gauge=adj.dst_gauge))), fwd=nd)
        self.accum(x, dx)

    def _vjp_affine_scan(self, nd: IRNode, op: ScanOp) -> None:
        if (od := self._od(nd)) is None or not (inps := [x for x in nd.inputs if x]): return
        out, dy = od; anm, bnm = (inps[0], inps[1]) if len(inps) >= 2 else (None, inps[0])
        nb, na = bnm in self.needs_grad, bool(anm and anm in self.needs_grad)
        if not (nb or na): return
        at, tp = nd.attrs, nd.attrs.tile_program
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) else {}
        rval = self.values.get(out) or self.values.get(bnm); rsh = rval.shape if rval is not None else ()
        sb, sl, sd = (int(math.prod(max(1, int(d)) for d in rsh[:-2])) if len(rsh) >= 3 else 1), (int(rsh[-2]) if len(rsh) >= 2 else (int(rsh[0]) if rsh else 1)), (int(rsh[-1]) if rsh else 64)
        bsz, lsz, dsz = max(1, int((at.batch if at.batch is not None else at.B if at.B is not None else tp.batch if isinstance(tp, TileMonoidProgram) else sb) or sb)), max(1, int((at.seq_len if at.seq_len is not None else at.L if at.L is not None else _u(nd, 0) or (tp.m if isinstance(tp, TileMonoidProgram) else sl)) or sl)), max(1, int((at.d_state if at.d_state is not None else at.D if at.D is not None else _u(nd, 1) or tpm.get('D_state', sd)) or sd))
        is_sc = (op.gain_rank == 0)
        rdir = ScanDirection.FORWARD if op.direction == ScanDirection.REVERSE else ScanDirection.REVERSE
        db = self.reg(f"d_{bnm}", bnm, shape=(bsz, lsz, dsz) if bsz > 1 else (lsz, dsz), dtype=int(nd.mg_dtype))
        self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, self.values[db].mg_dtype, [anm, dy] if anm else [dy], [db], [lsz, dsz, bsz, 0, 0, 0, 0, 0], attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="c2_affine_scan", node_id=self._nid(f"affine_scan_rev_{bnm}"), affine_scan=True, batch=bsz, seq_len=lsz, d_state=dsz, is_block_scalar_gain=is_sc, scan_gain_mode=GainMode.SCALAR if is_sc else GainMode.DIAG, scan_direction=rdir, direction=rdir, tile_program=tmi.lift_affine_scan_to_tile_ir(bsz, lsz, dsz, is_block_scalar_gain=is_sc, direction=rdir, atom=_mg_atom(self.values[db].mg_dtype)))), fwd=nd)
        if nb: self.accum(bnm, db)
        if na and anm:
            av = self.values.get(anm)
            # Forward scan y[t] = a[t]*y[t-1] + b[t] => d_a[t] = db[t] * y[t-1] = db[t] * shift_prev(y)[t].
            # Reverse scan y[t] = a[t+1]*y[t+1] + b[t] (AIR & SM120 adjoint convention) => d_a[t] = db[t-1] * y[t] = shift_prev(db)[t] * y[t].
            is_fwd_rev = (op.direction == ScanDirection.REVERSE)
            shift_src = db if is_fwd_rev else out
            other_src = out if is_fwd_rev else db
            sh_val = self.reg(f"{shift_src}_shift_prev", shift_src, shape=(bsz, lsz, dsz) if bsz > 1 else (lsz, dsz), dtype=int(nd.mg_dtype))
            yp_v = self.values[sh_val]; nel_p, rp, cp = _shape_rc(yp_v.shape, max(1, lsz * dsz)); at_p = _mg_atom(yp_v.mg_dtype)
            _tp_sh_base = tmi.lift_pointwise_to_tile_ir(nel_p, PointwiseKind.SHIFT_PREV, rows=rp, cols=cp, in_atom=at_p, out_atom=at_p)
            tp_sh = dc_replace(
                _tp_sh_base,
                op=IndexMapOp(kind=IndexMapKind.SHIFT_PREV, concat_dim=-2),
                metadata=(*_tp_sh_base.metadata, ("batch", bsz), ("seq_len", lsz), ("d_state", dsz), ("numel", nel_p), ("scan_shift", -1)),
            )
            self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, yp_v.mg_dtype, [shift_src], [sh_val], [nel_p, nir.MG_EW_COPY, lsz, dsz, bsz, 1, 0, 0], op=IndexMapOp(kind=IndexMapKind.SHIFT_PREV, concat_dim=-2), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="shift_prev", scan_shift=-1, seq_len=lsz, d_state=dsz, batch=bsz, node_id=self._nid(f"scan_shift_prev_{shift_src}"), tile_program=tp_sh)), fwd=nd)
            mul_pair: list[str | None] = [sh_val, other_src] if is_fwd_rev else [other_src, sh_val]
            need_scalar_red = bool(is_sc and dsz > 1 and av is not None and av.shape and int(av.shape[-1]) == 1)
            if need_scalar_red:
                da_prod = self._pw(mul_pair, f"d_{anm}_prod", out, nir.MG_EW_MUL, PointwiseKind.MUL, extra=NodeAnnotations(scan_shift=-1))
                da_red = self.reg(f"d_{anm}", anm, shape=av.shape if av is not None else ((bsz, lsz, 1) if bsz > 1 else (lsz, 1)), dtype=int(nd.mg_dtype))
                tp_red = tmi.lift_streaming_fold_to_tile_ir(SUM_COMBINE_IR, batch=bsz, m=lsz, k=dsz, atom=_mg_atom(self.values[da_red].mg_dtype), name=f"scan_gain_sum_b{bsz}_l{lsz}_d{dsz}")
                self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, self.values[da_red].mg_dtype, [da_prod], [da_red], [bsz * lsz, dsz, 0, 0, 0, 0, 0, 0], op=RowFoldOp(combine=SUM_COMBINE_IR, is_bwd=True), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="row_fold_sum", monoid_kind=MonoidKind.SUM, batch=bsz, seq_len=lsz, d_state=dsz, node_id=self._nid(f"scan_gain_sum_{anm}"), tile_program=tp_red)), fwd=nd)
                self.accum(anm, da_red)
            else:
                self.accum(anm, self._pw(mul_pair, f"d_{anm}", anm, nir.MG_EW_MUL, PointwiseKind.MUL, extra=NodeAnnotations(scan_shift=-1)))

    def _vjp_grouped_contraction(self, nd: IRNode, op: ContractOp) -> None:
        """Grouped MoE ragged contraction VJP preserving indirect_domain & expert boundaries."""
        if (od := self._od(nd)) is None: return
        out, dy = od
        x = nd.inputs[0] if len(nd.inputs) >= 1 else None
        w = nd.inputs[1] if len(nd.inputs) >= 2 else None
        nx, nw = bool(x and x in self.needs_grad), bool(w and w in self.needs_grad)
        if not (nx or nw): return
        tp = nd.attrs.tile_program
        adj_tp = tmi.adjoint_tile_monoid_program(tp) if isinstance(tp, TileMonoidProgram) else None
        dt = self.values[dy].mg_dtype if dy in self.values else int(nd.mg_dtype)
        extra_in = [i for i in nd.inputs[2:] if i is not None]
        fwd_ind = (tp.indirect_domain if isinstance(tp, TileMonoidProgram) else None) or nd.attrs.indirect_domain
        bwd_ind = (
            adj_tp.indirect_domain if (adj_tp is not None and adj_tp.indirect_domain is not None)
            else (dc_replace(fwd_ind, direction=IndirectDirection.BACKWARD if fwd_ind.direction is IndirectDirection.FORWARD else IndirectDirection.FORWARD) if isinstance(fwd_ind, tmi.IndirectTileDomain) else None)
        )
        if nx and x:
            dx = self.reg(f"d_{x}_moe", x, dtype=dt)
            dx_attrs = NodeAnnotations(
                ad_phase=ADPhase.BACKWARD, op_kind="grouped_moe_bwd_dx", node_id=self._nid(f"grouped_moe_dx_{x}"),
                is_grouped=True, adjoint_of="grouped_moe",
                tile_program=adj_tp,
                indirect_domain=bwd_ind,
            )
            if (wc := nd.attrs.weight_codec or (tp.weight_codec if isinstance(tp, TileMonoidProgram) else None)) is not None and isinstance(wc, CodecExpr):
                dx_attrs = dx_attrs.updated(weight_codec=adjoint_codec_expr(wc))
            self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, self.values[dx].mg_dtype, [dy, w, *extra_in], [dx], list(nd.u), list(nd.f), op=ContractOp(trans_a=False, trans_b=False, is_grouped=True), attrs=dx_attrs), fwd=nd)
            self.accum(x, dx)
        if nw and w and x:
            dw = self.reg(f"d_{w}_moe", w, dtype=dt)
            dw_attrs = NodeAnnotations(
                ad_phase=ADPhase.BACKWARD, op_kind="grouped_moe_bwd_dw", node_id=self._nid(f"grouped_moe_dw_{w}"),
                is_grouped=True, adjoint_of="grouped_moe",
                tile_program=adj_tp,
                indirect_domain=bwd_ind,
            )
            self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, self.values[dw].mg_dtype, [dy, x, *extra_in], [dw], list(nd.u), list(nd.f), op=ContractOp(trans_a=True, trans_b=False, is_grouped=True), attrs=dw_attrs), fwd=nd)
            self.accum(w, dw)

    def _vjp_index_map(self, nd: IRNode, op: IndexMapOp) -> None:
        """Exact contravariant adjoints for gather/scatter/slice/reshape/broadcast IndexMapOps."""
        if (od := self._od(nd)) is None or not nd.inputs or not any(i in self.needs_grad for i in nd.inputs if i is not None): return
        out, dy = od
        x = nd.inputs[0]
        kind = op.kind
        dt = self.values[x].mg_dtype if (x and x in self.values) else int(nd.mg_dtype)
        xsh = self.values[x].shape if (x and x in self.values) else ()
        nel, r, c = _shape_rc(xsh, max(1, _u(nd, 0, 1)))
        idx_in = nd.inputs[1] if len(nd.inputs) >= 2 else None
        if kind in (IndexMapKind.SCATTER, IndexMapKind.SCATTER_ADD):
            if len(nd.inputs) >= 3 and nd.inputs[2] is not None:
                base_in, src_in = nd.inputs[0], nd.inputs[2]
                if base_in and base_in in self.needs_grad:
                    self.accum(base_in, dy)
                if src_in in self.needs_grad:
                    ssh = self.values[src_in].shape if src_in in self.values else xsh
                    sdt = self.values[src_in].mg_dtype if src_in in self.values else dt
                    snel, sr, sc = _shape_rc(ssh, max(1, _u(nd, 0, 1)))
                    ds = self.reg(f"d_{src_in}_gather", src_in, shape=ssh, dtype=sdt)
                    b_in_s: list[str | None] = [dy, idx_in] if idx_in is not None else [dy]
                    self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, sdt, b_in_s, [ds], [snel, sr, sc, 0, 0, 0, 0, 0], op=IndexMapOp(kind=IndexMapKind.GATHER, concat_dim=op.concat_dim), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="gather", adjoint_of=kind, target_shape=ssh, node_id=self._nid(f"gather_{src_in}"))), fwd=nd)
                    self.accum(src_in, ds)
                return
            if not x or x not in self.needs_grad: return
            dx = self.reg(f"d_{x}_gather", x, shape=xsh, dtype=dt)
            b_in_g: list[str | None] = [dy, idx_in] if idx_in is not None else [dy]
            self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, dt, b_in_g, [dx], [nel, r, c, 0, 0, 0, 0, 0], op=IndexMapOp(kind=IndexMapKind.GATHER, concat_dim=op.concat_dim), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="gather", adjoint_of=kind, target_shape=xsh, node_id=self._nid(f"gather_{x}"))), fwd=nd)
            self.accum(x, dx)
            return
        if not x or x not in self.needs_grad: return
        if kind in (IndexMapKind.GATHER, IndexMapKind.GATHER_ROWS, IndexMapKind.EMBEDDING):
            dx = self.reg(f"d_{x}_scatter_add", x, shape=xsh, dtype=dt)
            b_in: list[str | None] = [dy, idx_in] if idx_in is not None else [dy]
            self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, dt, b_in, [dx], [nel, r, c, 0, 0, 0, 0, 0], op=IndexMapOp(kind=IndexMapKind.SCATTER_ADD, concat_dim=op.concat_dim), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="scatter_add", adjoint_of=kind, target_shape=xsh, node_id=self._nid(f"scatter_add_{x}"))), fwd=nd)
            self.accum(x, dx)
            return
        if kind in (IndexMapKind.RESHAPE, IndexMapKind.VIEW):
            dx = self.reg(f"d_{x}_reshape", x, shape=xsh, dtype=dt)
            self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, dt, [dy], [dx], [nel, nir.MG_EW_COPY, r, c, 0, 0, 0, 0], op=IndexMapOp(kind=IndexMapKind.RESHAPE), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="reshape", target_shape=xsh, node_id=self._nid(f"reshape_bwd_{x}"))), fwd=nd)
            self.accum(x, dx)
            return
        if kind == IndexMapKind.SLICE:
            dx = self.reg(f"d_{x}_pad_slice", x, shape=xsh, dtype=dt)
            self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, dt, [dy], [dx], [nel, r, c, 0, 0, 0, 0, 0], op=IndexMapOp(kind=IndexMapKind.PAD_SLICE, concat_dim=op.concat_dim), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="pad_slice", target_shape=xsh, slice_start=nd.attrs.slice_start if nd.attrs.slice_start is not None else 0, slice_end=nd.attrs.slice_end if nd.attrs.slice_end is not None else 0, node_id=self._nid(f"pad_slice_{x}"))), fwd=nd)
            self.accum(x, dx)
            return
        if kind == IndexMapKind.BROADCAST:
            dx = self.reg(f"d_{x}_bcast_sum", x, shape=xsh, dtype=dt)
            self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, dt, [dy], [dx], [nel, r, c, 0, 0, 0, 0, 0], op=RowFoldOp(combine=SUM_COMBINE_IR, is_bwd=True), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="broadcast_sum_bwd", target_shape=xsh, node_id=self._nid(f"bcast_sum_{x}"))), fwd=nd)
            self.accum(x, dx)
            return
        raise NotImplementedError(f"Unsupported IndexMapOp kind={kind!r} in VJP for node_id={nd.attrs.node_id!r}")

    def _vjp_row_fold(self, nd: IRNode, op: RowFoldOp) -> None:
        """General RowFoldOp VJP for online_lse, welford, max/min, sum, and custom MonoidCombineIR."""
        if (od := self._od(nd)) is None or not nd.inputs or not (x := nd.inputs[0]): return
        w_in = nd.inputs[1] if (op.is_welford and len(nd.inputs) >= 2) else None
        b_in_rf = nd.inputs[2] if (op.is_welford and len(nd.inputs) >= 3) else None
        nx = x in self.needs_grad
        nw = bool(w_in and w_in in self.needs_grad)
        nb = bool(b_in_rf and b_in_rf in self.needs_grad)
        if not (nx or nw or nb): return
        out, dy = od
        dt = self.values[x].mg_dtype if x in self.values else int(nd.mg_dtype)
        xsh = self.values[x].shape if x in self.values else ()
        nel, r, c = _shape_rc(xsh, max(1, _u(nd, 0, 1)))
        cir = op.combine
        mp = classify_monoid_algebra(cir)
        if cir == ONLINE_LSE_COMBINE_IR:
            # Exact d/dx logsumexp(x) = dy * exp(x - lse)
            diff_v = self._pw([x, out], f"{x}_minus_lse", x, nir.MG_EW_SUB, PointwiseKind.SUB)
            prob_v = self._pw([diff_v], f"{x}_lse_prob", x, nir.MG_EW_MUL, PointwiseKind.EXP, expr=ScalarUnary(ScalarUnaryOp.EXP, ScalarVar("x")))
            self.accum(x, self._pw([dy, prob_v], f"d_{x}_lse", x, nir.MG_EW_MUL, PointwiseKind.MUL))
            return
        if mp.is_sum_like and len(cir.lift_exprs) == 1:
            is_id_fin = (not cir.finalize_exprs) or (
                len(cir.finalize_exprs) == 1
                and bool(cir.scalar_carriers)
                and cir.finalize_exprs[0] == ScalarVar(cir.scalar_carriers[0])
            )
            if is_id_fin:
                bcast_dy = self.reg(f"d_{x}_sum_bcast", x, shape=xsh, dtype=dt)
                self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, dt, [dy], [bcast_dy], [nel, nir.MG_EW_COPY, r, c, 0, 0, 0, 0], op=IndexMapOp(kind=IndexMapKind.BROADCAST), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="row_sum_bwd_broadcast", target_shape=xsh, node_id=self._nid(f"row_sum_bwd_{x}"))), fwd=nd)
                lift_e = cir.lift_exprs[0]
                if lift_e == ScalarVar("x"):
                    self.accum(x, bcast_dy)
                else:
                    grads_rf = self._vjp_scalar_expr(lift_e, bcast_dy, {"x": x}, label=f"row_sum_lift_{mp.canonical_name}", active_vars={"x": True})
                    if "x" in grads_rf:
                        self.accum(x, grads_rf["x"])
                return
        tp = nd.attrs.tile_program
        adj_tp = tmi.adjoint_tile_monoid_program(tp) if isinstance(tp, TileMonoidProgram) else None
        lift_diffs = tuple(scalar_expr_diff(le, "x") for le in cir.lift_exprs)
        fin_diffs = tuple(scalar_expr_diff(fe, sc) for fe in cir.finalize_exprs for sc in cir.scalar_carriers)
        dx_rf: str | None = self.reg(f"d_{x}_{mp.canonical_name}", x, shape=xsh, dtype=dt) if nx else None
        dw_rf: str | None = self.reg(f"d_{w_in}_{mp.canonical_name}", w_in, shape=(c,), dtype=dt) if (nw and w_in) else None
        db_rf: str | None = self.reg(f"d_{b_in_rf}_{mp.canonical_name}", b_in_rf, shape=(c,), dtype=dt) if (nb and b_in_rf) else None
        rf_inps: list[str | None] = [dy, x, out]
        if w_in: rf_inps.append(w_in)
        rf_outs: list[str | None] = []
        for o_rf in (dx_rf, dw_rf, db_rf):
            if o_rf is not None: rf_outs.append(o_rf)
        self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, dt, rf_inps, rf_outs, [r, c, 0, 0, 0, 0, 0, 0], op=RowFoldOp(combine=cir, is_bwd=True), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind=f"row_fold_bwd_{mp.canonical_name}", monoid_kind=monoid_of_combine(cir), lift_diffs=lift_diffs, finalize_diffs=fin_diffs, node_id=self._nid(f"row_fold_bwd_{x}"), tile_program=adj_tp)), fwd=nd)
        if dx_rf: self.accum(x, dx_rf)
        if dw_rf and w_in: self.accum(w_in, dw_rf)
        if db_rf and b_in_rf: self.accum(b_in_rf, db_rf)

    def _vjp_matrix_scan(self, nd: IRNode, op: ScanOp) -> None:
        """Dedicated C2_MATRIX_SCAN / compact-WY backward pass (reverse transposed matrix scan + shifted transition grad)."""
        if (od := self._od(nd)) is None or not (inps := [x for x in nd.inputs if x]): return
        out, dy = od
        anm = inps[0] if len(inps) >= 2 else None
        unm = inps[1] if len(inps) >= 2 else inps[0]
        ynm = inps[2] if len(inps) >= 3 else None
        nu = unm in self.needs_grad
        na = bool(anm and anm in self.needs_grad)
        ny = bool(ynm and ynm in self.needs_grad)
        if not (nu or na or ny): return
        at, tp = nd.attrs, nd.attrs.tile_program
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) else {}
        ush = self.values[unm].shape if unm in self.values else ()
        rval = self.values.get(out) or self.values.get(unm); rsh = rval.shape if rval is not None else ()
        has_3d_batch = len(rsh) == 3 and (
            len(ush) >= 4
            or ("seq_len" in tpm)
            or (at.seq_len is not None)
            or (at.L is not None)
            or (isinstance(tp, TileMonoidProgram) and int(tp.batch) == int(rsh[0]) and int(tp.batch) > 1)
        )
        r_b = int(ush[0]) if len(ush) >= 4 else (int(rsh[0]) if (len(rsh) >= 4 or has_3d_batch) else None)
        r_l = int(ush[-3]) if len(ush) >= 3 else (int(rsh[-3]) if (len(rsh) >= 4 or (len(rsh) == 3 and not has_3d_batch)) else None)
        r_dk = int(rsh[-2]) if len(rsh) >= 2 else None
        r_dv = int(rsh[-1]) if len(rsh) >= 1 else None
        bsz = max(1, int((at.batch if at.batch is not None else at.B if at.B is not None else r_b if r_b is not None else tp.batch if isinstance(tp, TileMonoidProgram) else 1) or 1))
        lsz = max(1, int((at.seq_len if at.seq_len is not None else at.L if at.L is not None else r_l if r_l is not None else tpm.get('seq_len', 1)) or 1))
        dk = max(1, int((at.d_k if at.d_k is not None else at.D_k if at.D_k is not None else r_dk if r_dk is not None else tpm.get('D_k', tp.m if isinstance(tp, TileMonoidProgram) else 16)) or 16))
        dv = max(1, int((at.d_v if at.d_v is not None else at.D_v if at.D_v is not None else r_dv if r_dv is not None else tpm.get('D_v', tp.n if isinstance(tp, TileMonoidProgram) else 16)) or 16))
        wy_rk = int((at.wy_rank if at.wy_rank is not None else tp.wy_rank if tp else 0) or 0) or None
        if wy_rk is None and ynm is not None:
            ysh = self.values[ynm].shape if ynm in self.values else ()
            wy_rk = max(1, int(ysh[-1])) if ysh else 1
        rdir = ScanDirection.FORWARD if op.direction == ScanDirection.REVERSE else ScanDirection.REVERSE
        dt = int(nd.mg_dtype)
        ds_sh = (bsz, lsz, dk, dv) if (len(ush) >= 4 or len(rsh) >= 4 or has_3d_batch) else ((lsz, dk, dv) if (len(ush) == 3 or len(rsh) == 3) else (dk, dv))
        is_terminal = len(rsh) < len(ds_sh)
        rev_dy = dy
        if is_terminal:
            rev_dy = self.reg(f"{dy}_seq_seed", None, shape=ds_sh, dtype=dt)
            nel_d, rd, cd = _shape_rc(ds_sh, max(1, bsz * lsz * dk * dv))
            sl_start = 0 if op.direction == ScanDirection.REVERSE else max(0, lsz - 1)
            sl_end = 1 if op.direction == ScanDirection.REVERSE else max(1, lsz)
            self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, dt, [dy], [rev_dy], [nel_d, rd, cd, bsz, lsz, dk, dv, 0], op=IndexMapOp(kind=IndexMapKind.PAD_SLICE, concat_dim=-3), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="pad_slice", target_shape=ds_sh, slice_start=sl_start, slice_end=sl_end, node_id=self._nid(f"mscan_term_seed_{out}"))), fwd=nd)
        ds = self.reg(f"d_{unm}_mscan", unm if ush == ds_sh else None, shape=ds_sh, dtype=dt)
        bwd_tp = tmi.lift_matrix_scan_to_tile_ir(bsz, lsz, dk, dv, wy_rank=wy_rk, direction=rdir, atom=_mg_atom(self.values[ds].mg_dtype))
        rev_inps: list[str | None] = [anm, rev_dy, ynm] if (anm and ynm) else ([anm, rev_dy] if anm else [rev_dy])
        self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, self.values[ds].mg_dtype, rev_inps, [ds], [lsz, dk, dv, bsz, wy_rk or 0, 0, 0, 0], op=ScanOp(combine=MATRIX_SCAN_COMBINE_IR, gain_rank=max(2, int(op.gain_rank)), direction=rdir), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="c2_matrix_scan_bwd", matrix_scan=True, transition_transpose=True, batch=bsz, seq_len=lsz, d_k=dk, d_v=dv, wy_rank=wy_rk or 0, scan_direction=rdir, direction=rdir, node_id=self._nid(f"matrix_scan_rev_{unm}"), tile_program=bwd_tp)), fwd=nd)
        if nu: self.accum(unm, ds)
        if (na or ny) and anm:
            s_traj = out
            if is_terminal:
                s_traj = self.reg(f"{out}_traj_remat", None, shape=ds_sh, dtype=dt)
                fwd_tp_full = tmi.lift_matrix_scan_to_tile_ir(bsz, lsz, dk, dv, wy_rank=wy_rk, direction=op.direction, atom=_mg_atom(dt))
                fwd_inps_full: list[str | None] = [anm, unm, ynm] if ynm else [anm, unm]
                self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, dt, fwd_inps_full, [s_traj], [lsz, dk, dv, bsz, wy_rk or 0, 0, 0, 0], op=ScanOp(combine=MATRIX_SCAN_COMBINE_IR, gain_rank=max(2, int(op.gain_rank)), direction=op.direction), attrs=NodeAnnotations(ad_phase=ADPhase.REMATERIALIZE, op_kind="c2_matrix_scan_traj_remat", matrix_scan=True, batch=bsz, seq_len=lsz, d_k=dk, d_v=dv, wy_rank=wy_rk or 0, scan_direction=op.direction, direction=op.direction, node_id=self._nid(f"matrix_scan_traj_{out}"), tile_program=fwd_tp_full)), fwd=nd)
            s_prev = self.reg(f"{out}_shift_prev", None, shape=ds_sh, dtype=dt)
            sp_v = self.values[s_prev]; nel_p, rp, cp = _shape_rc(sp_v.shape, max(1, lsz * dk * dv)); at_p = _mg_atom(sp_v.mg_dtype)
            _tp_sh_base = tmi.lift_pointwise_to_tile_ir(nel_p, PointwiseKind.SHIFT_PREV, rows=rp, cols=cp, in_atom=at_p, out_atom=at_p)
            tp_sh = dc_replace(
                _tp_sh_base,
                op=IndexMapOp(kind=IndexMapKind.SHIFT_PREV, concat_dim=-3 if len(ds_sh) >= 3 else -2),
                metadata=(*_tp_sh_base.metadata, ("batch", bsz), ("seq_len", lsz), ("d_state", dk * dv), ("numel", nel_p)),
            )
            self._emit_bwd(IRNode(nir.MG_OP_ELEMENTWISE, sp_v.mg_dtype, [s_traj], [s_prev], [nel_p, nir.MG_EW_COPY, lsz, dk * dv, bsz, 1, 0, 0], op=IndexMapOp(kind=IndexMapKind.SHIFT_PREV, concat_dim=-3 if len(ds_sh) >= 3 else -2), attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="shift_prev", scan_shift=-1, seq_len=lsz, node_id=self._nid(f"mscan_shift_prev_{out}"), tile_program=tp_sh)), fwd=nd)
            da_mat_sh = (*ds_sh[:-2], dk, dk) if len(ds_sh) >= 2 else (dk, dk)
            if ynm is None:
                da_sh = self.values[anm].shape if anm in self.values else da_mat_sh
                da = self._ct(nir.MG_OP_LINEAR, "matrix_scan_da", ds, s_prev, f"d_{anm}", anm, ds_sh, ds_sh, da_sh, (bsz * lsz * dk, dk, dv), False, True, dt, f"mscan_da_{anm}")
                self.accum(anm, da)
            else:
                # Compact-WY: A = I - W Y^T => dW = -dA @ Y, dY = -dA^T @ W
                rk_v = max(1, int(wy_rk or 1))
                da_wy = self._ct(nir.MG_OP_LINEAR, "matrix_scan_da", ds, s_prev, f"d_{anm}_wy_da", None, ds_sh, ds_sh, da_mat_sh, (bsz * lsz * dk, dk, dv), False, True, dt, f"mscan_wy_da_{anm}")
                if na:
                    w_sh = self.values[anm].shape if anm in self.values else (*ds_sh[:-2], dk, rk_v)
                    y_sh = self.values[ynm].shape if ynm in self.values else (*ds_sh[:-2], dk, rk_v)
                    dw_pos = self._ct(nir.MG_OP_LINEAR, "matrix_scan_wy_dw", da_wy, ynm, f"d_{anm}_wy_pos", anm, da_mat_sh, y_sh, w_sh, (bsz * lsz * dk, rk_v, dk), False, False, dt, f"mscan_wy_dw_{anm}")
                    self.accum(anm, self._pw([dw_pos], f"d_{anm}_wy", anm, nir.MG_EW_SCALE, PointwiseKind.SCALE, alpha=-1.0))
                if ny:
                    w_sh = self.values[anm].shape if anm in self.values else (*ds_sh[:-2], dk, rk_v)
                    y_sh = self.values[ynm].shape if ynm in self.values else (*ds_sh[:-2], dk, rk_v)
                    dy_pos = self._ct(nir.MG_OP_LINEAR, "matrix_scan_wy_dy", da_wy, anm, f"d_{ynm}_wy_pos", ynm, da_mat_sh, w_sh, y_sh, (bsz * lsz * dk, rk_v, dk), True, False, dt, f"mscan_wy_dy_{ynm}")
                    self.accum(ynm, self._pw([dy_pos], f"d_{ynm}_wy", ynm, nir.MG_EW_SCALE, PointwiseKind.SCALE, alpha=-1.0))

    def _vjp_stream2c(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None or len(nd.inputs) < 3: return
        out, dy = od
        q_nm, k_nm, v_nm = nd.inputs[0], nd.inputs[1], nd.inputs[2]
        if not (q_nm and k_nm and v_nm): return
        nq, nk, nv = q_nm in self.needs_grad, k_nm in self.needs_grad, v_nm in self.needs_grad
        if not (nq or nk or nv): return
        tp = nd.attrs.tile_program
        tp_meta = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) else {}
        adj_tp = tmi.adjoint_tile_monoid_program(tp) if isinstance(tp, TileMonoidProgram) else None
        dt = self.values[dy].mg_dtype if dy in self.values else int(nd.mg_dtype)
        dq = self.reg(f"d_{q_nm}", q_nm, dtype=dt) if nq else None
        dk = self.reg(f"d_{k_nm}", k_nm, dtype=dt) if nk else None
        dv = self.reg(f"d_{v_nm}", v_nm, dtype=dt) if nv else None
        bwd_outs: list[str | None] = [o for o in (dq, dk, dv) if o is not None]
        s2c_attrs = NodeAnnotations(
            ad_phase=ADPhase.BACKWARD, op_kind="stream2c_bwd", node_id=self._nid(f"stream2c_bwd_{out}"),
            tile_program=adj_tp if adj_tp is not None else tp,
            causal=bool((nd.attrs.causal if nd.attrs.causal is not None else tp_meta.get('causal', getattr(nd.op, 'causal', False)))),
            window_size=int((nd.attrs.window_size if nd.attrs.window_size is not None else tp_meta.get('window_size', getattr(nd.op, 'window_size', 0))) or 0),
            softcap=float((nd.attrs.softcap if nd.attrs.softcap is not None else tp_meta.get('softcap', _f(nd, 0, 0.0))) or 0.0),
        )
        if isinstance(tp, TileMonoidProgram) and tp.dual_view_kv is not None:
            s2c_attrs = s2c_attrs.updated(dual_view_kv=tp.dual_view_kv)
        if adj_tp is not None and adj_tp.indirect_domain is not None:
            s2c_attrs = s2c_attrs.updated(indirect_domain=adj_tp.indirect_domain)
        self._emit_bwd(IRNode(nir.MG_OP_AIR_KERNEL, dt, [dy, out, q_nm, k_nm, v_nm], bwd_outs, list(nd.u), list(nd.f), op=adj_tp.op if adj_tp is not None else nd.op, attrs=s2c_attrs), fwd=nd)
        if dq: self.accum(q_nm, dq)
        if dk: self.accum(k_nm, dk)
        if dv: self.accum(v_nm, dv)

    def _vjp_recurrent_carry(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None: return
        dy = od[1]; hb, u_nm, a_nm = (nd.inputs[i] if i < len(nd.inputs) else None for i in (0, 3, 4))
        if u_nm and u_nm in self.needs_grad: self.accum(u_nm, dy)
        if hb and hb in self.needs_grad: self.accum(hb, self._pw([dy, a_nm], f"d_{hb}_carry", hb, nir.MG_EW_MUL, PointwiseKind.MUL) if a_nm else dy)
        if a_nm and a_nm in self.needs_grad and hb: self.accum(a_nm, self._pw([dy, hb], f"d_{a_nm}_carry", a_nm, nir.MG_EW_MUL, PointwiseKind.MUL))

    def _vjp_transfer(self, nd: IRNode) -> None:
        if (od := self._od(nd)) is None: return
        raw_slots = list(nd.inputs)
        active_inps = [i for i in raw_slots if i is not None and i in self.needs_grad]
        if not active_inps: return
        x0 = active_inps[0]
        d_outs = self._xfer_all(nd, od[1], x0, f"d_{x0}", x0)
        if len(d_outs) == 1:
            for inp in active_inps:
                self.accum(inp, d_outs[0])
        elif len(raw_slots) >= len(d_outs):
            # Preserve exact positional pairing including None slots (e.g. [None, "kv"])
            # between product adjoint branches (bwd_dq, bwd_dkv) and forward input slots.
            for slot_inp, g_out in zip(raw_slots, d_outs):
                if slot_inp is not None and slot_inp in self.needs_grad:
                    self.accum(slot_inp, g_out)
        else:
            for idx, g_out in enumerate(d_outs):
                tgt_s = raw_slots[min(idx, len(raw_slots) - 1)]
                if tgt_s is not None and tgt_s in self.needs_grad:
                    self.accum(tgt_s, g_out)

    def _vjp_rms_norm(self, nd: IRNode, op: RowFoldOp | TransferOp) -> None:
        if (od := self._od(nd)) is None or not nd.inputs or not (x := nd.inputs[0]): return
        dy, res, w = od[1], (nd.inputs[1] if len(nd.inputs) >= 3 else None), (nd.inputs[2] if len(nd.inputs) >= 3 else (nd.inputs[1] if len(nd.inputs) == 2 else None))
        nx, nw = (x in self.needs_grad or bool(res and res in self.needs_grad)), bool(w and w in self.needs_grad)
        if not (nx or nw): return
        a, tp = nd.attrs, nd.attrs.tile_program
        tpm = dict(tp.metadata) if isinstance(tp, TileMonoidProgram) else {}
        _, sr, sc = _shape_rc(self.values[x].shape if x in self.values else (), 1)
        is_cross_norm = isinstance(op, TransferOp) and op.is_fused_norm
        ic = _has_xfer(nd, is_cross_norm)
        r = max(1, (_u(nd, 1) if is_cross_norm else _u(nd, 0)) or sr)
        d = max(1, (_u(nd, 2) if is_cross_norm else _u(nd, 1)) or sc)
        eps, goff = _f(nd, 0, 0.0) or float((a.eps if a.eps is not None else tpm.get('eps', 1e-06))), bool((a.gemma_offset if a.gemma_offset is not None else tpm.get('gemma_offset', False)))
        dx = self.reg(f"d_{x}_norm" if ic else f"d_{x}", x, shape=(r, d), dtype=int(nd.mg_dtype)); dxdt = self.values[dx].mg_dtype
        dw = self.reg(f"d_{w}", w, shape=(d,), dtype=dxdt) if w else None
        rmsb_tp = tmi.lift_rms_norm_to_tile_ir(r, d, eps=eps, gemma_offset=goff, in_atom=_mg_atom(self.values[dy].mg_dtype if dy in self.values else dxdt), out_atom=_mg_atom(dxdt), is_bwd=True, name=f"rms_norm_bwd_r{r}_d{d}")
        self._emit_bwd(IRNode(nir.MG_OP_RMS_NORM_BWD, dxdt, [dy, x, w] if w else [dy, x], [dx, dw] if dw else [dx], [r, d, 0, 0, 0, 0, 0, 0], [float(eps), 0.0, 0.0, 0.0], attrs=NodeAnnotations(ad_phase=ADPhase.BACKWARD, op_kind="rms_norm_bwd", node_id=self._nid(f"rms_norm_bwd_{x}"), eps=float(eps), gemma_offset=goff, rms_norm_bwd={"rows": r, "dim": d, "eps": float(eps), "gemma_offset": goff}, tile_program=rmsb_tp)), fwd=nd)
        edx = self._xfer(nd, dx, x, f"d_{x}", f"crossing_{x}", dck="all_reduce", sov=(r, d)) if (ic and nx) else dx
        if x in self.needs_grad: self.accum(x, edx)
        if res and res in self.needs_grad: self.accum(res, edx)
        if nw and w and dw: self.accum(w, dw)

    def emit_vjp(self, nd: IRNode) -> None:
        prev, self._cur_fwd = self._cur_fwd, nd
        try:
            if not any(o in self.cot for o in nd.outputs if o is not None): return
            op_any: Any = nd.op
            if isinstance(op_any, ContractOp): self._vjp_contraction(nd, op_any); return
            if isinstance(op_any, Stream2COp): self._vjp_stream2c(nd); return
            is_rms_row_fold = False
            if isinstance(op_any, RowFoldOp) and op_any.is_euclidean_norm and not op_any.is_bwd:
                in0_nm = nd.inputs[0] if (nd.inputs and isinstance(nd.inputs[0], str)) else None
                out0_nm = nd.outputs[0] if (nd.outputs and isinstance(nd.outputs[0], str)) else None
                in0_sh = self.values[in0_nm].shape if (in0_nm and in0_nm in self.values) else ()
                out0_sh = self.values[out0_nm].shape if (out0_nm and out0_nm in self.values) else ()
                has_rms_shapes = bool(in0_sh and out0_sh)
                rms_shape_ok = (in0_sh == out0_sh and len(in0_sh) >= 2 and int(in0_sh[-1]) > 1) if has_rms_shapes else (op_any.has_affine_weight)
                is_rms_row_fold = bool(rms_shape_ok and (op_any.has_affine_weight or has_rms_shapes))
            if is_rms_row_fold or (isinstance(op_any, TransferOp) and op_any.is_fused_norm):
                self._vjp_rms_norm(nd, op_any); return
            if isinstance(op_any, RowFoldOp): self._vjp_row_fold(nd, op_any); return
            if isinstance(op_any, TransferOp): self._vjp_transfer(nd); return
            if isinstance(op_any, ScanOp):
                if op_any.is_single_step: self._vjp_recurrent_carry(nd)
                elif op_any.gain_rank >= 2: self._vjp_matrix_scan(nd, op_any)
                else: self._vjp_affine_scan(nd, op_any)
                return
            if isinstance(op_any, FrameCastOp): self._vjp_frame_cast(nd, op_any); return
            if isinstance(op_any, IndexMapOp):
                if op_any.kind == IndexMapKind.TRANSPOSE: self._vjp_transpose(nd, op_any); return
                if op_any.kind == IndexMapKind.CONCAT: self._vjp_concat(nd, op_any); return
                self._vjp_index_map(nd, op_any); return
            if isinstance(op_any, PointwiseOp): self._vjp_pointwise(nd, op_any); return
            if any(i in self.needs_grad for i in nd.inputs if i is not None):
                raise NotImplementedError(f"Missing VJP rule for active op kind={nd.kind} op={type(op_any).__name__}({tile_op_label(op_any)!r}) node_id={nd.attrs.node_id!r}")
        finally: self._cur_fwd = prev

def _saved_acts(nodes: Sequence[IRNode], fwd_order: Sequence[str]) -> tuple[str, ...]:
    bin_ = {i for nd in nodes if nd.attrs.ad_phase in (ADPhase.BACKWARD, ADPhase.REMATERIALIZE) for i in nd.inputs if i is not None}
    return tuple(nm for nm in fwd_order if nm in bin_)

def _apply_remat(g: MeshIRGraph, arch: NodeArch, fwd_prod: Mapping[str, IRNode], fwd_order: Sequence[str], ext_in: Sequence[str], out_nms: Sequence[str], budget: int) -> tuple[MeshIRGraph, tuple[str, ...], int]:
    def _rewrite_one_set(base_g: MeshIRGraph, evicted: set[str], r_offset: int) -> tuple[MeshIRGraph, list[str]]:
        nodes, values = [nd.clone() for nd in base_g.nodes], {k: dc_replace(v) for k, v in base_g.values.items()}
        saved, used = set(_saved_acts(nodes, fwd_order)), {str(nd.attrs.node_id) for nd in nodes if nd.attrs.node_id is not None}
        rmap: dict[str, str] = {}; rval_nid: dict[str, str] = {}; rvals: list[str] = []
        idx_of = lambda nid: next((i for i, nd in enumerate(nodes) if str((nd.attrs.node_id if nd.attrs.node_id is not None else '')) == nid), None)
        def _anc(rv: str, seen: set[str], out: list[str]) -> None:
            if not (nid := rval_nid.get(rv)) or nid in seen or (i := idx_of(nid)) is None: return
            seen.add(nid)
            for inp in nodes[i].inputs:
                if inp and inp in rval_nid: _anc(inp, seen, out)
            out.append(nid)
        for ev in (nm for nm in fwd_order if nm in evicted):
            pnd = fwd_prod.get(ev)
            if ev not in saved or ev in rmap or pnd is None or pnd.effects.mutates or pnd.effects.collective is not None or pnd.effects.fence_scope != "NONE": continue
            p_op = pnd.op
            if _has_xfer(pnd, isinstance(p_op, TransferOp) and p_op.is_fused_norm) or not tile_op_is_rematerializable(p_op): continue
            if any(i in evicted and i not in rmap for i in pnd.inputs if i is not None) or (fb := next((i for i, nd in enumerate(nodes) if nd.attrs.ad_phase == ADPhase.BACKWARD and ev in nd.inputs), None)) is None: continue
            rinps, hoist, hseen = [rmap.get(i, i) if i is not None else None for i in pnd.inputs], [], set()
            for inp in rinps:
                if inp and inp in rval_nid:
                    ancs: list[str] = []; _anc(inp, set(), ancs)
                    for an in ancs:
                        if (ai := idx_of(an)) is not None and ai >= fb and an not in hseen: hseen.add(an); hoist.append(an)
            if hoist:
                dpos = {o: i for i, nd in reversed(list(enumerate(nodes))) for o in nd.outputs if o}
                if any((hi := idx_of(hn)) is None or any(i and i not in rval_nid and dpos.get(i, -1) >= fb for i in nodes[hi].inputs) for hn in hoist): continue
                pulled = [nodes.pop(hi) for hn in hoist if (hi := idx_of(hn)) is not None]
                fb = next(i for i, nd in enumerate(nodes) if nd.attrs.ad_phase == ADPhase.BACKWARD and ev in nd.inputs)
                for hnd in pulled: nodes.insert(fb, hnd); fb += 1
            rnm = _uniq(f"{ev}__remat", values); values[rnm] = _make_grad_val(rnm, values.get(ev), is_remat=True)
            rnid = f"remat_{r_offset + len(rvals)}_{ev}"
            while rnid in used: rnid += "_r"
            used.add(rnid); rnd = pnd.clone(pnd.attrs.updated(ad_phase=ADPhase.REMATERIALIZE, remat_of=ev, node_id=rnid))
            rnd.inputs, rnd.outputs = rinps, [rnm if o == ev else o for o in pnd.outputs]; nodes.insert(fb, rnd)
            for nd in nodes[fb + 1 :]:
                if nd.attrs.ad_phase == ADPhase.BACKWARD: nd.inputs = [rnm if i == ev else i for i in nd.inputs]
            rmap[ev], rval_nid[rnm] = rnm, rnid; rvals.append(ev)
        if not rvals:
            return base_g, []
        return base_g.derive(nodes=nodes, values=values, pass_log=list(base_g.pass_log) + [f"tile_graph_ad:page_table_remat({len(rvals)})"], pass_name="tile_graph_ad.page_table_remat"), rvals

    def _measure_unbounded_peak(mg_p: MeshIRGraph) -> int:
        return int(compile_to_solved_tile_graph(mg_p, arch, input_names=list(ext_in), output_names=list(out_nms)).page_table_plan.total_page_table_bytes)

    cur_g = g
    cur_peak = _measure_unbounded_peak(cur_g)
    if cur_peak <= int(budget):
        return g, (), 0
    all_rvals: list[str] = []
    pinned_unhelpful: set[str] = set()
    for _round in range(max(1, 2 * len(fwd_order) + 2)):
        probe_g = cur_g.derive(metadata={**cur_g.metadata, "ad_remat_pinned": tuple(sorted(pinned_unhelpful))}, pass_name="tile_graph_ad.remat_probe") if pinned_unhelpful else cur_g
        pt_chk = compile_to_solved_tile_graph(probe_g, arch, input_names=list(ext_in), output_names=list(out_nms), memory_budget_bytes=int(budget)).page_table_plan
        evicted = list(pt_chk.remat_checkpoints)
        if not evicted:
            break
        # Try evicting one candidate at a time (longest-lived / earliest-defined first) and accept ONLY rewrites that strictly reduce actual compiled peak!
        accepted = False
        for cand in sorted(evicted, key=lambda nm: (fwd_order.index(nm) if nm in fwd_order else len(fwd_order))):
            cand_g, cand_rvals = _rewrite_one_set(cur_g, {cand}, len(all_rvals))
            if not cand_rvals:
                pinned_unhelpful.add(cand)
                continue
            cand_peak = _measure_unbounded_peak(cand_g)
            if cand_peak < cur_peak:
                cur_g, cur_peak = cand_g, cand_peak
                all_rvals.extend(cand_rvals)
                accepted = True
                break
            pinned_unhelpful.add(cand)
        if cur_peak <= int(budget):
            break
        if not accepted:
            # All suggested candidates were pinned as unhelpful; next iteration asks page table for fresh victims or raises fail-closed ValueError.
            continue
    # Final fail-closed verification: the returned graph MUST compile cleanly under memory_budget_bytes with zero leftover evictions!
    final_pt = compile_to_solved_tile_graph(cur_g, arch, input_names=list(ext_in), output_names=list(out_nms), memory_budget_bytes=int(budget)).page_table_plan
    if int(final_pt.total_page_table_bytes) > int(budget) or final_pt.remat_checkpoints:
        raise ValueError(
            f"SolvedTileGraph page table exceeded memory_budget_bytes "
            f"({final_pt.total_page_table_bytes} > {int(budget)}) after AD rematerialization"
        )
    if not all_rvals: return g, (), 0
    return cur_g, tuple(all_rvals), len(all_rvals)

def _decompose_dual_gate_up_act_fwd(nodes: list[IRNode], values: dict[str, IRValue], used_ids: set[str]) -> list[IRNode]:
    """Decompose differentiable dual ``gate_up_act`` forward nodes into saveable coded
    ``gate_pre`` / ``up_pre`` linear projections + pointwise ``act(gate_pre) * up_pre``.

    This eliminates unconditional backward recomputation (zero extra recompute FLOPs when
    budget permits saving) and delegates eviction + coded remat of ``gate_pre`` / ``up_pre``
    to ``CooperativePageTablePlan`` under ``memory_budget_bytes``.
    """
    out_nodes: list[IRNode] = []
    for nd in nodes:
        is_dual = isinstance(nd.op, ContractOp) and nd.op.is_dual
        if not (is_dual and len(nd.inputs) >= 3 and all(nd.inputs[:3]) and nd.outputs and nd.outputs[0]):
            out_nodes.append(nd)
            continue
        x, wg, wu = nd.inputs[0], nd.inputs[1], nd.inputs[2]
        out = nd.outputs[0]
        assert x is not None and wg is not None and wu is not None and out is not None
        xsh = values[x].shape if x in values else ()
        wsh = values[wg].shape if wg in values else ()
        ysh = values[out].shape if out in values else ()
        m = max(1, _u(nd, 0) or (int(math.prod(xsh[:-1])) if len(xsh) >= 2 else 1))
        n = max(1, _u(nd, 1) or (int(wsh[0]) if len(wsh) >= 2 else (int(ysh[-1]) if ysh else 1)))
        k = max(1, _u(nd, 2) or (int(xsh[-1]) if xsh else (int(wsh[1]) if len(wsh) >= 2 else 1)))
        out_val = values.get(out)
        dt = int(out_val.mg_dtype) if out_val is not None else int(nd.mg_dtype)
        pre_sh = tuple(int(d) for d in out_val.shape) if (out_val is not None and out_val.shape) else (m, n)
        fwd_ec = nd.attrs.contract if isinstance(nd.attrs.contract, TensorContract) else None
        base_attrs = nd.attrs.updated(tile_program=None, contract=None, dual_contract_act=None, gate_up_n=None,
                                      node_id=None, op_kind=None, act_kind=None)
        nid_base = str(nd.attrs.node_id or out)
        pre_names: list[str] = []
        for tag, wnm in (("gate", wg), ("up", wu)):
            pnm = _uniq(f"{out}_{tag}_pre", values)
            values[pnm] = _make_grad_val(pnm, out_val, shape=pre_sh, dtype=dt)
            br_attrs = base_attrs
            w_val = values.get(wnm)
            wc = (nd.attrs.gate_weight_codec if tag == "gate" else nd.attrs.up_weight_codec) or (getattr(w_val, "codec_expr", None) if w_val is not None else None) or nd.attrs.weight_codec
            if wc is not None:
                br_attrs = br_attrs.updated(weight_codec=wc)
                if isinstance(wc, CodecExpr):
                    br_attrs = br_attrs.updated(codec_expr=wc)
            if (bd := (nd.attrs.gate_b_domain if tag == "gate" else nd.attrs.up_b_domain)) is not None:
                br_attrs = br_attrs.updated(b_domain=bd)
            elif fwd_ec is not None and fwd_ec.b_domain is not None:
                br_attrs = br_attrs.updated(b_domain=fwd_ec.b_domain)
            a_dom = (fwd_ec.a_domain if (fwd_ec is not None and fwd_ec.a_domain is not None) else MixedTensorDomain.uniform(k, _mg_atom(values[x].mg_dtype if x in values else dt)))
            b_dom = (br_attrs.b_domain if isinstance(br_attrs.b_domain, MixedTensorDomain) else MixedTensorDomain.uniform(k, _mg_atom(values[wnm].mg_dtype if wnm in values else dt)))
            ec_br = TensorContract.from_matmul((m, k), (n, k), trans_a=False, trans_b=True, a_domain=a_dom, b_domain=b_dom)
            if fwd_ec is not None:
                ec_br = dc_replace(ec_br, compute_atom=fwd_ec.compute_atom)
            tp_br = tmi.lift_contract_to_tile_ir(ec_br, out_domain=MixedTensorDomain.uniform(n, _mg_atom(dt)), attrs=br_attrs or None)
            bnid = _uniq(f"{nid_base}_{tag}_pre", used_ids)
            used_ids.add(bnid)
            out_nodes.append(
                IRNode(
                    nir.MG_OP_LINEAR, dt, [x, wnm], [pnm], [m, n, k, 0, 0, 0, 0, 0],
                    op=ContractOp(trans_a=False, trans_b=True, is_dual=False),
                    region_id=int(nd.region_id), branch_id=int(nd.branch_id),
                    numerics=nd.numerics, cert=nd.cert,
                    attrs=br_attrs.updated(ad_phase=ADPhase.FORWARD, op_kind="linear", node_id=bnid, contract=ec_br, tile_program=tp_br),
                )
            )
            pre_names.append(pnm)
        act_k = ActivationKind((nd.attrs.act_kind if nd.attrs.act_kind is not None else ActivationKind.SILU if _u(nd, 3, 1) == 1 else ActivationKind.GELU))
        act_u: ActivationKind = ActivationKind.GELU if act_k in (ActivationKind.GELU, ActivationKind.GEGLU) else ActivationKind.SILU
        glu_expr = ScalarBinary(ScalarBinaryOp.MUL, ScalarUnary(act_u, ScalarVar("x")), ScalarVar("y"))
        nel_g, rg, cg = _shape_rc(pre_sh, m * n)
        at_g = _mg_atom(dt)
        tp_glu = tmi.lift_pointwise_to_tile_ir(nel_g, PointwiseKind.GEGLU if act_u == ActivationKind.GELU else PointwiseKind.SWIGLU, rows=rg, cols=cg, in_atom=at_g, out_atom=at_g, expr=glu_expr)
        gnid = _uniq(f"{nid_base}_glu", used_ids)
        used_ids.add(gnid)
        out_nodes.append(
            IRNode(
                nir.MG_OP_ELEMENTWISE, dt, [pre_names[0], pre_names[1]], [out], [nel_g, nir.MG_EW_MUL, 0, 0, 0, 0, 0, 0],
                op=PointwiseOp(expr=glu_expr),
                region_id=int(nd.region_id), branch_id=int(nd.branch_id),
                numerics=nd.numerics, cert=nd.cert,
                attrs=NodeAnnotations(ad_phase=ADPhase.FORWARD, op_kind=f"{act_u}_glu", node_id=gnid, tile_program=tp_glu),
            )
        )
    return out_nodes


def differentiate_mesh_ir_graph(
    ir_graph: MeshIRGraph, *, wrt_inputs: Sequence[str] | None = None, output_names: Sequence[str] | None = None,
    node_arch: NodeArch | None = None, memory_budget_bytes: int | None = None,
) -> DifferentiatedGraphResult:
    from .fx_lower import annotate_mesh_ir_with_tile_programs
    if memory_budget_bytes is not None and node_arch is None:
        raise ValueError("differentiate_mesh_ir_graph requires node_arch when memory_budget_bytes is specified")
    used: set[str] = set(); cnodes = []
    for i, nd in enumerate(ir_graph.nodes):
        nid = _uniq(str(nd.attrs.node_id or nd.attrs.name or f"fwd_{i}_{tile_op_label(nd.op)}"), used)
        used.add(nid); cnodes.append(nd.clone(nd.attrs.updated(ad_phase=ADPhase.FORWARD, node_id=nid)))
    cvalues = {k: dc_replace(v) for k, v in ir_graph.values.items()}
    cnodes = _decompose_dual_gate_up_act_fwd(cnodes, cvalues, used)
    cloned = ir_graph.derive(nodes=cnodes, values=cvalues, pass_log=list(ir_graph.pass_log), metadata=dict(ir_graph.metadata), pass_name="tile_graph_ad.clone")
    if any(not isinstance(nd.attrs.tile_program, TileMonoidProgram) for nd in cloned.nodes if not (nd.attrs.is_graph_output and not nd.outputs)):
        annotate_mesh_ir_with_tile_programs(cloned)
    fwd_cnt, topo = len(cloned.nodes), _topo_order(cloned)
    if output_names is not None: outs = tuple(dict.fromkeys(str(nm) for nm in output_names))
    else:
        sent_outs = tuple(dict.fromkeys(i for nd in cloned.nodes if nd.attrs.is_graph_output and not nd.outputs for i in nd.inputs if i is not None))
        cons = {i for nd in cloned.nodes for i in nd.inputs if i is not None}
        prod = list(dict.fromkeys(o for nd in cloned.nodes for o in nd.outputs if o is not None))
        outs = sent_outs or tuple([nm for nm in prod if nm not in cons and not _is_weight(cloned.values.get(nm))] or ([o for o in cloned.nodes[-1].outputs if o is not None] if cloned.nodes else ()))
    rope_aux = {x for nd in cloned.nodes if isinstance(op_i := nd.op, FrameCastOp) and op_i.is_rope for x in nd.inputs[1:] if x is not None}
    prod_set = {o for nd in cloned.nodes for o in nd.outputs if o is not None}
    wrts = tuple(dict.fromkeys(str(nm) for nm in wrt_inputs)) if wrt_inputs is not None else tuple(dict.fromkeys(i for nd in cloned.nodes for i in nd.inputs if i is not None and i not in prod_set and i not in rope_aux and not (i in cloned.values and int(cloned.values[i].mg_dtype) in (nir.MG_DTYPE_I32, nir.MG_DTYPE_U32))))
    fwd_prod, fwd_order, needs_grad = {}, [], set(wrts)
    for idx in topo:
        nd = cloned.nodes[idx]
        for o in nd.outputs:
            if o is not None:
                if o not in fwd_prod: fwd_order.append(o)
                fwd_prod[o] = nd
        if any(i is not None and i not in rope_aux and i in needs_grad for i in nd.inputs):
            needs_grad.update(o for o in nd.outputs if o is not None)
    em = _ReverseModeEmitter(cloned.values, needs_grad, used)
    cots = [em.cot.setdefault(o, em.reg(f"d_{o}", o)) for o in outs]
    for idx in reversed(topo): em.emit_vjp(cloned.nodes[idx])
    g = cloned.derive(nodes=list(cloned.nodes) + list(em.bwd_nodes), values=cloned.values, pass_log=list(cloned.pass_log) + ["tile_graph_ad:reverse_mode_vjp"], metadata={**cloned.metadata, "ad_differentiated": True, "cotangent_inputs": tuple(cots)}, pass_name="tile_graph_ad.reverse_mode_vjp")
    in_grads = {nm: em.cot[nm] for nm in wrts if nm in em.cot}; rvals: tuple[str, ...] = (); rcnt = 0
    if memory_budget_bytes is not None and node_arch is not None and g.nodes:
        all_prod = {o for nd in g.nodes for o in nd.outputs if o is not None}
        gset = set(in_grads.values())
        g, rvals, rcnt = _apply_remat(g, node_arch, fwd_prod, fwd_order, list(dict.fromkeys([nm for nm, v in g.values.items() if nm not in all_prod and not _is_weight(v) and nm not in gset] + cots)), list(dict.fromkeys([*outs, *in_grads.values()])), int(memory_budget_bytes))
    return DifferentiatedGraphResult(g, tuple(cots), in_grads, _saved_acts(g.nodes, fwd_order), rvals, fwd_cnt, len(em.bwd_nodes), rcnt)

__all__ = ["DifferentiatedGraphResult", "differentiate_mesh_ir_graph"]
