# SPDX-License-Identifier: Apache-2.0
"""Checklist 05 verification suite: Contravariant Adjoint / Dagger Functor & 4-Way Scalar Primitive Coherence.

Covers Checklist 05 items L18, L19, L26, L32, L33, L37, L39 with live GPU execution on
Apple M5 Max (Metal AIR) and NVIDIA SM120 (RTX 5090 CUDA), zero numpy, zero mocking.
"""

from __future__ import annotations

import ctypes
import math
import struct
import sys
from typing import Any, Literal

import pytest
import torch

from mesh_compiler import numerics_ir as nir
from mesh_compiler.algebra import (
    AFFINE_SCAN_COMBINE_IR,
    ContractOp,
    IndexMapOp,
    MATRIX_SCAN_COMBINE_IR,
    ONLINE_SOFTMAX_COMBINE_IR,
    PointwiseOp,
    SCALAR_EXP2_CLAMP,
    SCALAR_EXP_CLAMP,
    SCALAR_POS_EPS,
    SUM_COMBINE_IR,
    ScalarBinary,
    ScalarConst,
    ScalarExpr,
    ScalarSelect,
    ScalarUnary,
    ScalarVar,
    ScanOp,
    TransferOp,
    eval_scalar_expr,
    scalar_expr_diff,
    scalar_expr_from_op,
)
from mesh_compiler.basis_gauge_types import RAD_FWHT64_BASIS
from mesh_compiler.codec_algebra import (
    ATOM_FP32,
    ATOM_INT4,
    ATOM_INT8,
    ATOM_WIRE_BF16,
    DataDomain,
    MixedRadixPack,
    OrthoWrap,
    OzakiCrtCode,
    adjoint_codec_expr,
    parse_codec_expr,
)
from mesh_compiler.contract_ir import MixedTensorDomain, TensorAtom, TensorContract
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.fabric_flow_ir import Placement, TileTransferEdge, adjoint_collective_op
from mesh_compiler.graph_lowering_dp import compile_to_solved_tile_graph
from mesh_compiler.hardware_model import M5_MAX_NODE, air_capability_for_node, get_node_arch
from mesh_compiler.numerics_ir import IRNode, IRValue, MeshIRGraph
from mesh_compiler.tile_graph_ad import differentiate_mesh_ir_graph
from mesh_compiler.tile_monoid_ir import (
    LoweringISA,
    TileMonoidProgram,
    lift_affine_scan_to_tile_ir,
    lift_pointwise_to_tile_ir,
)
from mesh_compiler.tile_morphism_ir import (
    Hop,
    Locus,
    MonoidSpecLaw,
    RoutingHypergraph,
    adjoint_routing_hypergraph,
    build_collective_routing_hypergraph,
)

SM120_NODE = get_node_arch("sm120_rtx5090")


def _has_metal_gpu() -> bool:
    if sys.platform != "darwin":
        return False
    from mesh_compiler.metal_solved_exec import MetalDevice
    dev = MetalDevice.system_default()
    if dev is None:
        raise RuntimeError("MetalDevice.system_default() returned None on macOS Apple Silicon host")
    return True


def _has_cuda_gpu() -> bool:
    return bool(torch.cuda.is_available())


def _run_air_program_fp32(prog: TileMonoidProgram, *inputs: list[float], out_len: int) -> list[float]:
    from mesh_compiler.metal_solved_exec import MetalDevice
    from mesh_compiler.tile_air_lowering import compile_tile_monoid_air_metallib

    cap = air_capability_for_node(M5_MAX_NODE)
    blob, reps = compile_tile_monoid_air_metallib([prog], cap=cap)
    rep = reps[0]
    dev = MetalDevice.system_default()
    pipe = dev.compile_metallib_pipelines(blob, (rep.kernel_name,))[rep.kernel_name]
    in_bufs = []
    for arr in inputs:
        b = dev.alloc_buffer(max(16, len(arr) * 4))
        b.copy_from_bytes(struct.pack(f"<{len(arr)}f", *arr))
        in_bufs.append(b)
    out_buf = dev.alloc_buffer(max(16, out_len * 4))
    out_buf.copy_from_bytes(b"\x00" * max(16, out_len * 4))
    lc = rep.launch_contract
    assert lc is not None and lc.launch_grid is not None and lc.required_block_dim is not None
    enc = dev.new_command_encoder()
    enc.set_pipeline(pipe)
    for si, b in enumerate((*in_bufs, out_buf)):
        enc.set_buffer(b, 0, si)
    enc.dispatch(lc.launch_grid, lc.required_block_dim)
    enc.commit_and_wait()
    raw = ctypes.string_at(out_buf.contents_ptr, out_len * 4)
    return list(struct.unpack(f"<{out_len}f", raw))


def _run_sm120_program_fp32(prog: TileMonoidProgram, *inputs: list[float], out_shape: tuple[int, ...]) -> list[float]:
    from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

    in_vals = {
        f"x{i}": IRValue(f"x{i}", (1, len(arr)), nir.MG_DTYPE_F32, len(arr) * 4, buf_kind=1)
        for i, arr in enumerate(inputs)
    }
    out_nel = math.prod(out_shape)
    out_val = IRValue("y", out_shape, nir.MG_DTYPE_F32, out_nel * 4, buf_kind=1)
    attrs: dict[str, Any] = {"node_id": "op0", "tile_program": prog}
    for mk, mv in prog.metadata:
        attrs.setdefault(mk, mv)
    nd = IRNode(
        kind=nir.MG_OP_ELEMENTWISE,
        mg_dtype=nir.MG_DTYPE_F32,
        inputs=list(in_vals.keys()),
        outputs=["y"],
        u=[out_nel, 0, 0, 0, 0, 0, 0, 0],
        op=prog.op,
        attrs=attrs,
    )
    g = MeshIRGraph(values={**in_vals, "y": out_val}, nodes=[nd])
    solved = compile_to_solved_tile_graph(g, SM120_NODE, input_names=list(in_vals.keys()), output_names=["y"])
    cg = CompiledSM120MeshGraph(solved, node=SM120_NODE)
    try:
        dev = torch.device("cuda", 0)
        with allow_compiler_frontend("test_05_sm120_prep"):
            t_ins = [torch.tensor([arr], dtype=torch.float32, device=dev) for arr in inputs]
        y = cg(*t_ins)
        with allow_compiler_frontend("test_05_sm120_readback"):
            torch.cuda.synchronize(dev)
            return [float(v) for v in y.cpu().reshape(-1).tolist()]
    finally:
        cg.close()


# ---------------------------------------------------------------------------
# 1. L18 — True contravariant adjoint of multi-rank RoutingHypergraph / TileMorphism
# ---------------------------------------------------------------------------


def test_distributed_routing_hypergraph_adjoint_05_l18() -> None:
    """Replace synthetic 1-edge 0->1 synthesis with true contravariant RoutingHypergraph adjoint."""
    loci4 = tuple(Locus(r, 0) for r in range(4))
    had_codec = OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8)

    # Verify exact involution & hop reversal across ALL 4 participants
    for ck, mon, root, sdir in (
        ("all_reduce", MonoidSpecLaw.from_combine_ir(SUM_COMBINE_IR), None, "forward"),
        ("broadcast", None, 2, "forward"),
        ("reduce_scatter", MonoidSpecLaw.from_combine_ir(SUM_COMBINE_IR), None, "forward"),
        ("all_gather", None, None, "forward"),
        ("all_to_all", None, None, "forward"),
        ("affine_scan_fwd", MonoidSpecLaw.from_combine_ir(AFFINE_SCAN_COMBINE_IR), None, "forward"),
        ("matrix_scan_fwd", MonoidSpecLaw.from_combine_ir(MATRIX_SCAN_COMBINE_IR), None, "forward"),
        ("online_softmax", MonoidSpecLaw.from_combine_ir(ONLINE_SOFTMAX_COMBINE_IR), None, "forward"),
        ("p2p", None, None, "forward"),
    ):
        rhg = build_collective_routing_hypergraph(
            ck, loci4, wire_codec=had_codec, monoid=mon, root_rank=root, scan_direction=sdir, src_rank=1, dst_rank=3,
        )
        adj = adjoint_routing_hypergraph(rhg)
        adj2 = adjoint_routing_hypergraph(adj)
        assert adj.sources == rhg.sinks and adj.sinks == rhg.sources
        assert len(adj.hops) == len(rhg.hops) and len(adj.hops) >= 1
        for h_fwd, h_adj in zip(reversed(rhg.hops), adj.hops):
            assert h_adj.src == h_fwd.dst and h_adj.dst == h_fwd.src
            assert h_adj.wire_codec == adjoint_codec_expr(h_fwd.wire_codec)
        # Double dagger is exact involution on sources, sinks, hop endpoints, link_ids, codecs, and C2 intervals
        assert adj2.sources == rhg.sources and adj2.sinks == rhg.sinks
        assert adj2.hops == rhg.hops
        if mon is not None and mon.requires_contiguous_intervals:
            assert all(
                afv.input_intervals == tuple(reversed(ffv.input_intervals))
                for ffv, afv in zip(reversed(rhg.fold_vertices), adj.fold_vertices)
            )
            assert [fv.input_intervals for fv in adj2.fold_vertices] == [fv.input_intervals for fv in rhg.fold_vertices]

    # Explicit arbitrary/opaque link_ids (incl. "tb5", "rev_tb5", "rev_rev_tb5", repeated tokens, and Codex's "n1_to_n111_to_n1" counterexample)
    for src_l, dst_l, opaque_lid in (
        (loci4[0], loci4[1], "tb5"),
        (loci4[0], loci4[1], "rev_tb5"),
        (loci4[0], loci4[1], "rev_rev_tb5"),
        (loci4[0], loci4[1], "link_n0_to_n1_n1_to_n0"),
        (loci4[0], loci4[1], "foo_0_1_0_1"),
        (Locus(node_id=1, device_id=0), Locus(node_id=11, device_id=0), "n1_to_n111_to_n1"),
        (Locus(node_id=11, device_id=0), Locus(node_id=1, device_id=0), "n11_to_n11_to_n1"),
    ):
        tb5_rhg = RoutingHypergraph(
            sources=(((((0, "src", (0,)), 0, "hop_tx")), src_l),),
            sinks=(((((1, "dst", (0,)), 0, "hop_rx")), dst_l),),
            hops=(Hop(src=src_l, dst=dst_l, link_id=opaque_lid, wire_codec=had_codec),),
        )
        tb5_adj1 = adjoint_routing_hypergraph(tb5_rhg)
        tb5_adj2 = adjoint_routing_hypergraph(tb5_adj1)
        assert tb5_adj1.hops[0].is_reversed is True and tb5_adj1.hops[0].src == dst_l and tb5_adj1.hops[0].dst == src_l
        assert tb5_adj2.hops == tb5_rhg.hops and tb5_adj2.hops[0].link_id == opaque_lid and tb5_adj2.hops[0].is_reversed is False

    # Verify broadcast from root=2 has 3 hops (2->0, 2->1, 2->3) and adjoint reverses ALL 3 into root=2
    bc_rhg = build_collective_routing_hypergraph("broadcast", loci4, wire_codec=had_codec, root_rank=2)
    bc_adj = adjoint_routing_hypergraph(bc_rhg)
    assert {(h.src.node_id, h.dst.node_id) for h in bc_rhg.hops} == {(2, 0), (2, 1), (2, 3)}
    assert {(h.src.node_id, h.dst.node_id) for h in bc_adj.hops} == {(0, 2), (1, 2), (3, 2)}

    # Differentiate a 4-rank MeshIRGraph with diag-gain reverse affine_scan, matrix_scan, rooted all_reduce, and online_softmax
    parts4 = tuple(Placement(node_id=r, device_id=0) for r in range(4))
    g_xfer = MeshIRGraph(
        values={
            "x": IRValue("x", (8, 64), nir.MG_DTYPE_F32, 8 * 64 * 4, buf_kind=1),
            "y1": IRValue("y1", (8, 64), nir.MG_DTYPE_F32, 8 * 64 * 4, buf_kind=1),
            "y2": IRValue("y2", (8, 64), nir.MG_DTYPE_F32, 8 * 64 * 4, buf_kind=1),
            "y3": IRValue("y3", (8, 64), nir.MG_DTYPE_F32, 8 * 64 * 4, buf_kind=1),
        },
        nodes=[
            IRNode(
                nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_F32, ["x"], ["y1"], [8 * 64, 8, 64, 0, 0, 0, 0, 0],
                op=TransferOp(collective_kind="affine_scan", combine=AFFINE_SCAN_COMBINE_IR),
                attrs={
                    "node_id": "tx_scan_rev", "collective_kind": "affine_scan", "world_size": 4,
                    "participants": parts4, "scan_direction": "reverse", "scan_gain_mode": "diag",
                    "is_block_scalar_gain": False, "monoid_kind": "c2_affine_scan",
                    "wire_codec": "had8", "wire_codec_expr": had_codec,
                },
            ),
            IRNode(
                nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_F32, ["y1"], ["y2"], [8 * 64, 8, 64, 0, 0, 0, 0, 0],
                op=TransferOp(collective_kind="matrix_scan", combine=MATRIX_SCAN_COMBINE_IR),
                attrs={
                    "node_id": "tx_mscan", "collective_kind": "matrix_scan", "world_size": 4,
                    "participants": parts4, "scan_direction": "forward", "scan_gain_mode": "matrix_wy",
                    "is_block_scalar_gain": False, "monoid_kind": "c2_matrix_scan",
                    "wire_codec": "fp32", "wire_codec_expr": ATOM_FP32,
                },
            ),
            IRNode(
                nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_F32, ["y2"], ["y3"], [8 * 64, 8, 64, 0, 0, 0, 0, 0],
                op=TransferOp(collective_kind="all_reduce", combine=SUM_COMBINE_IR),
                attrs={
                    "node_id": "tx_rooted_red", "collective_kind": "all_reduce", "world_size": 4,
                    "participants": parts4, "root_rank": 2, "wire_codec": "had8", "wire_codec_expr": had_codec,
                },
            ),
        ],
    )
    res = differentiate_mesh_ir_graph(g_xfer, wrt_inputs=["x"], output_names=["y3"])
    bwd = [n for n in res.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd"]
    assert len(bwd) == 3

    # (a) Rooted all_reduce (root=2) -> broadcast preserving root=2 and full 4-rank hypergraph
    b_red = next(n for n in bwd if n.attrs.get("fwd_collective_kind") == "all_reduce")
    assert b_red.attrs["collective_kind"] == "broadcast" and b_red.attrs["root_rank"] == 2
    assert isinstance(b_red.attrs["routing_hypergraph"], RoutingHypergraph)
    assert len(b_red.attrs["transfer_edges"]) == 3
    assert {(e.src.node_id, e.dst.node_id) for e in b_red.attrs["transfer_edges"]} == {(2, 0), (2, 1), (2, 3)}
    assert b_red.attrs["wire_codec_expr"] == adjoint_codec_expr(had_codec)

    # (b) Forward matrix_scan -> reverse matrix_scan with transition_transpose=True and 4-rank hops
    b_ms = next(n for n in bwd if n.attrs.get("fwd_collective_kind") == "matrix_scan")
    assert b_ms.attrs["collective_kind"] == "matrix_scan_rev"
    assert b_ms.attrs["scan_direction"] == "reverse"
    assert b_ms.attrs["scan_gain_mode"] == "matrix_wy"
    assert b_ms.attrs["is_block_scalar_gain"] is False
    assert b_ms.attrs["transition_transpose"] is True
    assert b_ms.attrs["monoid_kind"] == "c2_matrix_scan"
    assert len(b_ms.attrs["transfer_edges"]) == 5  # Hillis-Steele W=4: 3 stride-1 + 2 stride-2 hops

    # (c) Reverse diag-gain affine_scan -> forward diag-gain affine_scan (preserving diag gain & rejecting illegal Hadamard)
    b_as = next(n for n in bwd if n.attrs.get("fwd_collective_kind") == "affine_scan")
    assert b_as.attrs["collective_kind"] == "affine_scan_fwd"
    assert b_as.attrs["scan_direction"] == "forward"
    assert b_as.attrs["scan_gain_mode"] == "diag"
    assert b_as.attrs["is_block_scalar_gain"] is False
    assert b_as.attrs["egraph_wire_hadamard_legal"] is False  # Hadamard not homomorphic for non-scalar diag gain!
    assert len(b_as.attrs["transfer_edges"]) == 5


# ---------------------------------------------------------------------------
# 2. L19 — Numerical inner-product duality <T(X), Ybar> == <X, T^dagger(Ybar)>
# ---------------------------------------------------------------------------


def _inner(a: list[list[float]], b: list[list[float]]) -> float:
    return sum(av * bv for ra, rb in zip(a, b) for av, bv in zip(ra, rb))


def _eval_collective_operator(
    ck: str,
    x_by_rank: list[list[float]],
    *,
    root_rank: int = 0,
    scan_gains: list[list[float]] | None = None,
) -> list[list[float]]:
    """Exact multi-rank linear collective operator semantics driven by ``collective_kind``."""
    ws = len(x_by_rank)
    d = len(x_by_rank[0])
    if ck == "all_reduce":
        s = [sum(x_by_rank[r][j] for r in range(ws)) for j in range(d)]
        return [list(s) for _ in range(ws)]
    if ck == "broadcast":
        return [list(x_by_rank[root_rank]) for _ in range(ws)]
    if ck == "reduce_scatter":
        assert d % ws == 0
        ch = d // ws
        s = [sum(x_by_rank[r][j] for r in range(ws)) for j in range(d)]
        return [s[r * ch : (r + 1) * ch] for r in range(ws)]
    if ck == "all_gather":
        cat = [v for r in range(ws) for v in x_by_rank[r]]
        return [list(cat) for _ in range(ws)]
    if ck == "all_to_all":
        assert d % ws == 0
        ch = d // ws
        return [[v for src in range(ws) for v in x_by_rank[src][dst * ch : (dst + 1) * ch]] for dst in range(ws)]
    if ck == "affine_scan_fwd":
        assert scan_gains is not None
        out = [[0.0] * d for _ in range(ws)]
        out[0] = list(x_by_rank[0])
        for r in range(1, ws):
            out[r] = [scan_gains[r][j] * out[r - 1][j] + x_by_rank[r][j] for j in range(d)]
        return out
    if ck == "affine_scan_rev":
        assert scan_gains is not None
        out = [[0.0] * d for _ in range(ws)]
        out[ws - 1] = list(x_by_rank[ws - 1])
        for r in range(ws - 2, -1, -1):
            out[r] = [scan_gains[r + 1][j] * out[r + 1][j] + x_by_rank[r][j] for j in range(d)]
        return out
    raise ValueError(f"Unsupported collective kind {ck!r}")


def test_transfer_inner_product_duality_all_6_families_05_l19() -> None:
    """Verify <T(X), Ybar> == <X, T^dagger(Ybar)> across all 6 collective families (W=2, W=4)."""
    for ws in (2, 4):
        d_full = 4 * ws
        d_shard = 4
        gen = torch.Generator().manual_seed(100 + ws)
        X_full = torch.randn(ws, d_full, generator=gen, dtype=torch.float64).tolist()
        Y_full = torch.randn(ws, d_full, generator=gen, dtype=torch.float64).tolist()
        X_sh = torch.randn(ws, d_shard, generator=gen, dtype=torch.float64).tolist()
        Y_sh = torch.randn(ws, d_shard, generator=gen, dtype=torch.float64).tolist()
        gains = (0.3 + 0.5 * torch.rand(ws, d_full, generator=gen, dtype=torch.float64)).tolist()
        parts = tuple(Placement(node_id=r, device_id=0) for r in range(ws))

        def _bwd_nodes(fwd_ck: str, **extra: Any) -> tuple[IRNode, ...]:
            g = MeshIRGraph(
                values={"x": IRValue("x", (1, d_full), nir.MG_DTYPE_F32, d_full * 4, buf_kind=1), "y": IRValue("y", (1, d_full), nir.MG_DTYPE_F32, d_full * 4, buf_kind=1)},
                nodes=[IRNode(nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_F32, ["x"], ["y"], [d_full, 1, d_full, 0, 0, 0, 0, 0], op=TransferOp(collective_kind=fwd_ck), attrs={"node_id": f"tx_{fwd_ck}", "collective_kind": fwd_ck, "world_size": ws, "participants": parts, **extra})],
            )
            r_ad = differentiate_mesh_ir_graph(g, wrt_inputs=["x"], output_names=["y"])
            return tuple(n for n in r_ad.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd")

        def _exec_emitted_bwd_rhg(
            bwd_node: IRNode, y_by_rank: list[list[float]], *, scan_gains: list[list[float]] | None = None,
        ) -> list[list[float]]:
            """Execute the ACTUAL emitted RoutingHypergraph (hops, fold_vertices, sinks) on per-rank tensors."""
            rhg = bwd_node.attrs["routing_hypergraph"]
            assert isinstance(rhg, RoutingHypergraph)
            ack = str(bwd_node.attrs["collective_kind"])
            d_in = len(y_by_rank[0])
            sink_ranks = {loc.node_id for _, loc in rhg.sinks}
            hop_pairs = {(h.src.node_id, h.dst.node_id) for h in rhg.hops}
            if ack == "all_reduce" and len(sink_ranks) == 1:
                # Rooted reduction: ONLY the unique sink rank receives the sum across all incoming hop sources + self!
                (rr_sink,) = tuple(sink_ranks)
                in_srcs = {s for s, d in hop_pairs if d == rr_sink} | {rr_sink}
                assert in_srcs == set(range(ws)), f"Rooted reduce missing sources: {in_srcs}"
                tot = [sum(y_by_rank[r][j] for r in sorted(in_srcs)) for j in range(d_in)]
                return [tot if r == rr_sink else [0.0] * d_in for r in range(ws)]
            if ack == "all_reduce":
                assert sink_ranks == set(range(ws))
                assert all(fv.monoid.combine_ir == SUM_COMBINE_IR for fv in rhg.fold_vertices)
                # Fold incoming hops + self at each fold vertex locus
                out_ar: list[list[float]] = []
                for r in range(ws):
                    peers = {s for s, d in hop_pairs if d == r} | {r}
                    assert peers == set(range(ws))
                    out_ar.append([sum(y_by_rank[p][j] for p in sorted(peers)) for j in range(d_in)])
                return out_ar
            if ack == "broadcast":
                src_ranks = {loc.node_id for _, loc in rhg.sources}
                assert len(src_ranks) == 1 and sink_ranks == set(range(ws))
                (rr_src,) = tuple(src_ranks)
                return [list(y_by_rank[rr_src]) for _ in range(ws)]
            if ack == "reduce_scatter":
                assert sink_ranks == set(range(ws))
                chunk = d_in // ws
                out_rs: list[list[float]] = []
                for r in range(ws):
                    peers = {s for s, d in hop_pairs if d == r} | {r}
                    assert peers == set(range(ws))
                    out_rs.append([sum(y_by_rank[p][r * chunk + j] for p in sorted(peers)) for j in range(chunk)])
                return out_rs
            if ack == "all_gather":
                assert sink_ranks == set(range(ws))
                out_ag: list[list[float]] = []
                for r in range(ws):
                    peers = {s for s, d in hop_pairs if d == r} | {r}
                    assert peers == set(range(ws))
                    cat: list[float] = []
                    for p in range(ws):
                        cat.extend(y_by_rank[p])
                    out_ag.append(cat)
                return out_ag
            if ack == "all_to_all":
                assert sink_ranks == set(range(ws))
                chunk = d_in // ws
                out_a2a: list[list[float]] = []
                for r in range(ws):
                    row: list[float] = []
                    for s in range(ws):
                        assert s == r or (s, r) in hop_pairs
                        row.extend(y_by_rank[s][r * chunk : (r + 1) * chunk])
                    out_a2a.append(row)
                return out_a2a
            if ack in ("affine_scan_rev", "affine_scan_fwd"):
                assert scan_gains is not None and sink_ranks == set(range(ws))
                is_rev = ack == "affine_scan_rev"
                # Drive Hillis-Steele rounds STRICTLY from emitted rhg.hops — EVERY hop in rhg.hops is executed,
                # so both missing hops AND injected spurious hops (e.g. 3->0 / 0->3) MUST alter execution or fail!
                assert len(rhg.hops) > 0 or ws == 1, f"Emitted {ack} RoutingHypergraph has no hops for ws={ws}"
                rounds_by_stride: dict[int, list[tuple[int, int]]] = {}
                for h in rhg.hops:
                    u, v = h.src.node_id, h.dst.node_id
                    assert (u > v) if is_rev else (u < v), f"Wrong scan hop direction ({u}->{v}) for {ack}"
                    st = abs(v - u)
                    rounds_by_stride.setdefault(st, []).append((u, v))
                eff_g = (
                    [[scan_gains[r + 1][j] if r + 1 < ws else 1.0 for j in range(d_in)] for r in range(ws)]
                    if is_rev
                    else [[scan_gains[r][j] if r > 0 else 1.0 for j in range(d_in)] for r in range(ws)]
                )
                cur_a = [list(eff_g[r]) for r in range(ws)]
                cur_b = [list(y_by_rank[r]) for r in range(ws)]
                for stride in sorted(rounds_by_stride):
                    nxt_a = [list(row) for row in cur_a]
                    nxt_b = [list(row) for row in cur_b]
                    for src_r, dst_r in rounds_by_stride[stride]:
                        # Execute EVERY emitted hop directly on the affine monoid carrier (never ignoring extra hops!)
                        nxt_a[dst_r] = [nxt_a[dst_r][j] * cur_a[src_r][j] for j in range(d_in)]
                        nxt_b[dst_r] = [cur_a[dst_r][j] * cur_b[src_r][j] + nxt_b[dst_r][j] for j in range(d_in)]
                    cur_a, cur_b = nxt_a, nxt_b
                return cur_b
            raise ValueError(f"Unsupported emitted adjoint collective {ack!r}")

        # 1. all_reduce (self-adjoint)
        (bn_ar,) = _bwd_nodes("all_reduce")
        assert bn_ar.attrs["collective_kind"] == "all_reduce"
        lhs = _inner(_eval_collective_operator("all_reduce", X_full), Y_full)
        rhs = _inner(X_full, _exec_emitted_bwd_rhg(bn_ar, Y_full))
        assert abs(lhs - rhs) < 1e-10

        # 2. reduce_scatter <-> all_gather (both directions)
        (bn_rs,) = _bwd_nodes("reduce_scatter")
        (bn_ag,) = _bwd_nodes("all_gather")
        assert (bn_rs.attrs["collective_kind"], bn_ag.attrs["collective_kind"]) == ("all_gather", "reduce_scatter")
        assert abs(_inner(_eval_collective_operator("reduce_scatter", X_full), Y_sh) - _inner(X_full, _exec_emitted_bwd_rhg(bn_rs, Y_sh))) < 1e-10
        assert abs(_inner(_eval_collective_operator("all_gather", X_sh), Y_full) - _inner(X_sh, _exec_emitted_bwd_rhg(bn_ag, Y_full))) < 1e-10

        # 3. all_to_all (self-adjoint)
        (bn_a2a,) = _bwd_nodes("all_to_all")
        assert bn_a2a.attrs["collective_kind"] == "all_to_all"
        assert abs(_inner(_eval_collective_operator("all_to_all", X_full), Y_full) - _inner(X_full, _exec_emitted_bwd_rhg(bn_a2a, Y_full))) < 1e-10

        # 4. broadcast(root=r) <-> rooted all_reduce onto root=r ONLY!
        # Use NON-ZERO arbitrary X_full on ALL ranks so an adjoint that mistakenly replicated sum to non-root ranks FAILS!
        rr = ws - 1
        (bn_bc,) = _bwd_nodes("broadcast", root_rank=rr)
        assert bn_bc.attrs["collective_kind"] == "all_reduce"
        bc_adj_rhg = bn_bc.attrs["routing_hypergraph"]
        assert {loc.node_id for _, loc in bc_adj_rhg.sinks} == {rr}, "Broadcast adjoint must sink ONLY at root_rank!"
        lhs_bc = _inner(_eval_collective_operator("broadcast", X_full, root_rank=rr), Y_full)
        rhs_bc = _inner(X_full, _exec_emitted_bwd_rhg(bn_bc, Y_full))
        assert abs(lhs_bc - rhs_bc) < 1e-10
        # Confirm an unrooted (replicated-to-all-ranks) all_reduce FAILS the inner-product identity on full non-zero X_full
        bad_rhs_bc = _inner(X_full, _eval_collective_operator("all_reduce", Y_full))
        assert abs(lhs_bc - bad_rhs_bc) > 1e-3

        # 5. c2_affine_scan_fwd <-> c2_affine_scan_rev
        (bn_sf,) = _bwd_nodes("affine_scan_fwd", scan_direction="forward", monoid_kind="c2_affine_scan")
        (bn_sr,) = _bwd_nodes("affine_scan_rev", scan_direction="reverse", monoid_kind="c2_affine_scan")
        # Negative controls: (a) stripping hops MUST fail; (b) injecting spurious 3->0 / 0->3 hop MUST break duality!
        from dataclasses import replace as _dc_rpl_rhg
        empty_rhg_node = _dc_rpl_rhg(bn_sf, attrs={**bn_sf.attrs, "routing_hypergraph": _dc_rpl_rhg(bn_sf.attrs["routing_hypergraph"], hops=())})
        with pytest.raises(AssertionError, match="has no hops"):
            _exec_emitted_bwd_rhg(empty_rhg_node, Y_full, scan_gains=gains)
        if ws == 4:
            sf_rhg = bn_sf.attrs["routing_hypergraph"]
            sr_rhg = bn_sr.attrs["routing_hypergraph"]
            extra_rev = _dc_rpl_rhg(bn_sf, attrs={**bn_sf.attrs, "routing_hypergraph": _dc_rpl_rhg(sf_rhg, hops=(*sf_rhg.hops, Hop(src=Locus(3, 0), dst=Locus(0, 0), link_id="spurious_3_0")))})
            extra_fwd = _dc_rpl_rhg(bn_sr, attrs={**bn_sr.attrs, "routing_hypergraph": _dc_rpl_rhg(sr_rhg, hops=(*sr_rhg.hops, Hop(src=Locus(0, 0), dst=Locus(3, 0), link_id="spurious_0_3")))})
            lhs_sf_chk = _inner(_eval_collective_operator("affine_scan_fwd", X_full, scan_gains=gains), Y_full)
            lhs_sr_chk = _inner(_eval_collective_operator("affine_scan_rev", X_full, scan_gains=gains), Y_full)
            assert abs(lhs_sf_chk - _inner(X_full, _exec_emitted_bwd_rhg(extra_rev, Y_full, scan_gains=gains))) > 1e-2
            assert abs(lhs_sr_chk - _inner(X_full, _exec_emitted_bwd_rhg(extra_fwd, Y_full, scan_gains=gains))) > 1e-2
        assert (bn_sf.attrs["collective_kind"], bn_sr.attrs["collective_kind"]) == ("affine_scan_rev", "affine_scan_fwd")
        assert abs(_inner(_eval_collective_operator("affine_scan_fwd", X_full, scan_gains=gains), Y_full) - _inner(X_full, _exec_emitted_bwd_rhg(bn_sf, Y_full, scan_gains=gains))) < 1e-10
        assert abs(_inner(_eval_collective_operator("affine_scan_rev", X_full, scan_gains=gains), Y_full) - _inner(X_full, _exec_emitted_bwd_rhg(bn_sr, Y_full, scan_gains=gains))) < 1e-10

        # 6. Context-parallel online_softmax -> product adjoint (all_reduce for dQ, reduce_scatter for dKV)
        g_cp = MeshIRGraph(
            values={
                "q": IRValue("q", (2, 4), nir.MG_DTYPE_F32, 32, buf_kind=1),
                "kv": IRValue("kv", (2, 4), nir.MG_DTYPE_F32, 32, buf_kind=1),
                "o": IRValue("o", (2, 4), nir.MG_DTYPE_F32, 32, buf_kind=1),
            },
            nodes=[
                IRNode(
                    nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_F32, ["q", "kv"], ["o"], [8, 2, 4, 0, 0, 0, 0, 0],
                    op=TransferOp(collective_kind="online_softmax", combine=ONLINE_SOFTMAX_COMBINE_IR),
                    attrs={"node_id": "cp_os", "collective_kind": "online_softmax", "world_size": ws, "participants": parts},
                )
            ],
        )
        r_cp = differentiate_mesh_ir_graph(g_cp, wrt_inputs=["q", "kv"], output_names=["o"])
        cp_bwd = [n for n in r_cp.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd"]
        assert tuple(n.attrs["collective_kind"] for n in cp_bwd) == ("all_reduce", "reduce_scatter")
        assert "q" in r_cp.input_grads and "kv" in r_cp.input_grads
        # Verify BOTH backward online_softmax branches emit consistent c0_add fold_vertices matching their transfer edges!
        for bn_cp in cp_bwd:
            rh_cp = bn_cp.attrs["routing_hypergraph"]
            assert isinstance(rh_cp, RoutingHypergraph) and rh_cp.fold_vertices
            assert all(fv.monoid.combine_ir == SUM_COMBINE_IR for fv in rh_cp.fold_vertices)
            assert all(te.monoid_kind == "c0_add" for te in bn_cp.attrs["transfer_edges"])
        bn_dq, bn_dkv = cp_bwd[0], cp_bwd[1]
        assert bn_dq.outputs[0] == r_cp.input_grads["q"] and bn_dkv.outputs[0] == r_cp.input_grads["kv"]

        # Numerical directional-derivative duality on W-rank CP online softmax executing BOTH emitted backward hypergraphs!
        seq_r, hd = 3, 4
        Q = torch.randn(2, hd, generator=gen, dtype=torch.float64, requires_grad=True)
        K_shards = [torch.randn(seq_r, hd, generator=gen, dtype=torch.float64, requires_grad=True) for _ in range(ws)]
        V_shards = [torch.randn(seq_r, hd, generator=gen, dtype=torch.float64, requires_grad=True) for _ in range(ws)]
        Ybar = torch.randn(2, hd, generator=gen, dtype=torch.float64)
        with allow_compiler_frontend("test_05_l19_cp_softmax_ref"):
            m_g = torch.full((2, 1), -1e30, dtype=torch.float64)
            l_g = torch.zeros((2, 1), dtype=torch.float64)
            o_g = torch.zeros((2, hd), dtype=torch.float64)
            for r in range(ws):
                sc = (Q @ K_shards[r].T) / math.sqrt(hd)
                m_r = sc.max(dim=-1, keepdim=True).values
                p_r = torch.exp(sc - m_r)
                l_r = p_r.sum(dim=-1, keepdim=True)
                o_r = p_r @ V_shards[r]
                m_new = torch.maximum(m_g, m_r)
                a_g, a_r = torch.exp(m_g - m_new), torch.exp(m_r - m_new)
                o_g = o_g * a_g + o_r * a_r
                l_g = l_g * a_g + l_r * a_r
                m_g = m_new
            O_cp = o_g / l_g
            lse_g = m_g + torch.log(l_g)
            D_row = (O_cp * Ybar).sum(dim=-1, keepdim=True)
            dQ_partials_flat: list[list[float]] = []
            # Each rank r contributes its local KV gradient into the global [ws * 2 * seq_r * hd] reduce_scatter buffer
            kv_shard_len = 2 * seq_r * hd
            dKV_full_by_rank: list[list[float]] = []
            for r in range(ws):
                P_r = torch.exp((Q @ K_shards[r].T) / math.sqrt(hd) - lse_g)
                dV_r = P_r.T @ Ybar
                dP_r = Ybar @ V_shards[r].T
                dS_r = P_r * (dP_r - D_row) / math.sqrt(hd)
                dQ_partials_flat.append([float(v) for v in (dS_r @ K_shards[r]).detach().reshape(-1).tolist()])
                dK_r = dS_r.T @ Q
                slot = [0.0] * (ws * kv_shard_len)
                slot[r * kv_shard_len : (r + 1) * kv_shard_len] = (
                    [float(v) for v in dK_r.detach().reshape(-1).tolist()]
                    + [float(v) for v in dV_r.detach().reshape(-1).tolist()]
                )
                dKV_full_by_rank.append(slot)
            # Execute the ACTUAL emitted bwd_dq (all_reduce) and bwd_dkv (reduce_scatter) RoutingHypergraphs!
            dQ_emitted_ranks = _exec_emitted_bwd_rhg(bn_dq, dQ_partials_flat)
            dKV_emitted_shards = _exec_emitted_bwd_rhg(bn_dkv, dKV_full_by_rank)
            (O_cp * Ybar).sum().backward()
            assert Q.grad is not None
            for r in range(ws):
                dQ_r_t = torch.tensor(dQ_emitted_ranks[r], dtype=torch.float64).reshape(2, hd)
                assert float((dQ_r_t - Q.grad).detach().abs().max()) < 1e-10
                dK_r_t = torch.tensor(dKV_emitted_shards[r][: seq_r * hd], dtype=torch.float64).reshape(seq_r, hd)
                dV_r_t = torch.tensor(dKV_emitted_shards[r][seq_r * hd :], dtype=torch.float64).reshape(seq_r, hd)
                kg, vg = K_shards[r].grad, V_shards[r].grad
                assert kg is not None and vg is not None
                assert float((dK_r_t - kg).detach().abs().max()) < 1e-10
                assert float((dV_r_t - vg).detach().abs().max()) < 1e-10


# ---------------------------------------------------------------------------
# 3. L26 — Lower shift_prev explicitly on Python ref, Apple AIR, and SM120 CUDA
# ---------------------------------------------------------------------------


def test_affine_scan_shift_prev_live_air_and_sm120_05_l26() -> None:
    """Verify shift_prev lowers to native AIR & SM120 kernels and yields exact d_a[t] == d_b[t] * y[t-1]."""
    B, L, D = 2, 6, 8
    nel = B * L * D
    sh = (B, L, D)
    tp_fwd = lift_affine_scan_to_tile_ir(B, L, D, is_block_scalar_gain=False, direction="forward", atom=TensorAtom.FP32)
    g_scan = MeshIRGraph(
        values={
            "a": IRValue("a", sh, nir.MG_DTYPE_F32, nel * 4, buf_kind=1),
            "b": IRValue("b", sh, nir.MG_DTYPE_F32, nel * 4, buf_kind=1),
            "y": IRValue("y", sh, nir.MG_DTYPE_F32, nel * 4, buf_kind=1),
        },
        nodes=[
            IRNode(
                nir.MG_OP_AIR_KERNEL, nir.MG_DTYPE_F32, ["a", "b"], ["y"], [L, D, B, 0, 0, 0, 0, 0],
                op=ScanOp(combine=AFFINE_SCAN_COMBINE_IR, gain_rank=1, direction="forward"),
                attrs={"node_id": "scan0", "op_kind": "c2_affine_scan", "batch": B, "seq_len": L, "d_state": D, "tile_program": tp_fwd},
            )
        ],
    )
    res = differentiate_mesh_ir_graph(g_scan, wrt_inputs=["a", "b"], output_names=["y"])
    sh_nodes = [n for n in res.fwd_bwd_graph.nodes if isinstance(n.op, IndexMapOp) and n.op.kind == "shift_prev"]
    assert len(sh_nodes) == 1
    tp_sh = sh_nodes[0].attrs["tile_program"]
    assert dict(tp_sh.metadata)["batch"] == B and dict(tp_sh.metadata)["seq_len"] == L and dict(tp_sh.metadata)["d_state"] == D

    # Deterministic input tensor y[b, t, d] = (b+1)*100 + (t+1)*10 + d + 0.5
    y_vals = [float((bi + 1) * 100 + (ti + 1) * 10 + di) + 0.5 for bi in range(B) for ti in range(L) for di in range(D)]
    exp_prev = [
        0.0 if ti == 0 else y_vals[((bi * L + (ti - 1)) * D) + di]
        for bi in range(B) for ti in range(L) for di in range(D)
    ]

    # 1. Verify Python ref universal bottom lowerer
    from mesh_compiler.solver_dispatch import _emit_python_ref
    from dataclasses import replace as _dc_rpl
    from mesh_compiler.tile_monoid_ir import pass_select_pareto_tile_plans
    sel_sh = pass_select_pareto_tile_plans(tp_sh, M5_MAX_NODE).selected_plan
    assert sel_sh is not None
    py_ref_plan = _dc_rpl(sel_sh, lowering_isa=LoweringISA.PYTHON_REF)
    py_art = _emit_python_ref(tp_sh, py_ref_plan, M5_MAX_NODE)
    assert py_art.python_ref_fn is not None
    y_3d = [[[y_vals[(bi * L + ti) * D + di] for di in range(D)] for ti in range(L)] for bi in range(B)]
    py_out = py_art.python_ref_fn(y_3d)
    py_flat = [py_out[bi][ti][di] for bi in range(B) for ti in range(L) for di in range(D)]
    assert py_flat == exp_prev, f"Python ref shift_prev mismatch: {py_flat[:16]} vs {exp_prev[:16]}"

    # 2. Verify live Apple M5 Max AIR kernel
    if _has_metal_gpu():
        air_out = _run_air_program_fp32(tp_sh, y_vals, out_len=nel)
        assert max(abs(a - b) for a, b in zip(air_out, exp_prev)) < 1e-6, f"AIR shift_prev mismatch"
        # Confirm t=0 is exact 0.0 on BOTH batch 0 and batch 1 (zero cross-batch leakage!)
        assert all(air_out[bi * L * D + di] == 0.0 for bi in range(B) for di in range(D))

    # 3. Verify SM120 CUDA codegen + live execution on RTX 5090
    from mesh_compiler.sm120_jit_codegen import lower_tile_monoid_to_sm120_cuda
    sm_plan = pass_select_pareto_tile_plans(tp_sh, SM120_NODE).selected_plan
    cu_src = lower_tile_monoid_to_sm120_cuda(tp_sh, plan=sm_plan)
    assert f"SEQ_LEN = {L}LL" in cu_src.cuda_source and f"D_STRIDE = {D}LL" in cu_src.cuda_source
    if _has_cuda_gpu():
        sm_out = _run_sm120_program_fp32(tp_sh, y_vals, out_shape=sh)
        assert max(abs(a - b) for a, b in zip(sm_out, exp_prev)) < 1e-6
        assert all(sm_out[bi * L * D + di] == 0.0 for bi in range(B) for di in range(D))

    # 4. Verify full compiled forward + backward affine scan gradient d_a[t] == d_b[t] * y[t-1] (y[-1]=0) against finite diffs
    gen = torch.Generator().manual_seed(5026)
    a_t = (0.2 + 0.6 * torch.rand(B, L, D, generator=gen, dtype=torch.float64)).requires_grad_(True)
    b_t = torch.randn(B, L, D, generator=gen, dtype=torch.float64, requires_grad=True)
    dy_t = torch.randn(B, L, D, generator=gen, dtype=torch.float64)
    # Reference forward scan y[t] = a[t]*y[t-1] + b[t]
    with allow_compiler_frontend("test_05_l26_scan_ref"):
        ys = []
        cur = torch.zeros(B, D, dtype=torch.float64)
        for t in range(L):
            cur = a_t[:, t, :] * cur + b_t[:, t, :]
            ys.append(cur)
        y_ref = torch.stack(ys, dim=1)
        (y_ref * dy_t).sum().backward()
        assert a_t.grad is not None and b_t.grad is not None
        # Execute reverse scan for d_b (with a_{t+1} gain shift per adjoint recurrence: db[t] = a[t+1]*db[t+1] + dy[t])
        dbs = [torch.zeros(B, D, dtype=torch.float64) for _ in range(L)]
        dbs[L - 1] = dy_t[:, L - 1, :]
        for t in range(L - 2, -1, -1):
            dbs[t] = a_t[:, t + 1, :] * dbs[t + 1] + dy_t[:, t, :]
        db_ref = torch.stack(dbs, dim=1)
        y_flat_ref = [float(v) for v in y_ref.detach().reshape(-1).tolist()]
    if _has_metal_gpu():
        y_prev_gpu = torch.tensor(_run_air_program_fp32(tp_sh, y_flat_ref, out_len=nel), dtype=torch.float64).reshape(B, L, D)
    elif _has_cuda_gpu():
        y_prev_gpu = torch.tensor(_run_sm120_program_fp32(tp_sh, y_flat_ref, out_shape=sh), dtype=torch.float64).reshape(B, L, D)
    else:
        y_prev_gpu = torch.tensor(py_art.python_ref_fn(y_ref.detach().tolist()), dtype=torch.float64).reshape(B, L, D)
    with allow_compiler_frontend("test_05_l26_scan_chk"):
        da_from_shift = db_ref * y_prev_gpu
        assert float((db_ref - b_t.grad).detach().abs().max()) < 1e-5
        assert float((da_from_shift - a_t.grad).detach().abs().max()) < 1e-5
        assert float(da_from_shift[:, 0, :].detach().abs().max()) == 0.0  # t=0 has exact y[-1] = 0!
        # Confirm unshifted db * y_ref would be WRONG (nonzero at t=0)
        assert float((db_ref * y_ref.detach() - a_t.grad).detach().abs().max()) > 0.1

    # 5. Scalar gain shared across D state coordinates (gain_rank=0, is_block_scalar_gain=True):
    # Codex counterexample: D=2, y_prev=(2, 3), d_b=(1, 1) => exact scalar d_a = 1*2 + 1*3 = 5.0!
    Bs, Ls, Ds = 1, 2, 2
    tp_sc = lift_affine_scan_to_tile_ir(Bs, Ls, Ds, is_block_scalar_gain=True, direction="forward", atom=TensorAtom.FP32)
    g_sc = MeshIRGraph(
        values={
            "a": IRValue("a", (Ls, 1), nir.MG_DTYPE_F32, Ls * 4, buf_kind=1),
            "b": IRValue("b", (Ls, Ds), nir.MG_DTYPE_F32, Ls * Ds * 4, buf_kind=1),
            "y": IRValue("y", (Ls, Ds), nir.MG_DTYPE_F32, Ls * Ds * 4, buf_kind=1),
        },
        nodes=[
            IRNode(
                nir.MG_OP_AIR_KERNEL, nir.MG_DTYPE_F32, ["a", "b"], ["y"], [Ls, Ds, Bs, 0, 0, 0, 0, 0],
                op=ScanOp(combine=AFFINE_SCAN_COMBINE_IR, gain_rank=0, direction="forward"),
                attrs={"node_id": "scan_sc", "op_kind": "c2_affine_scan", "batch": Bs, "seq_len": Ls, "d_state": Ds, "is_block_scalar_gain": True, "tile_program": tp_sc},
            )
        ],
    )
    res_sc = differentiate_mesh_ir_graph(g_sc, wrt_inputs=["a", "b"], output_names=["y"])
    # Verify NO dead reduce_d_to_scalar attr; instead an explicit RowFoldOp(SUM_COMBINE_IR) is emitted!
    assert not any("reduce_d_to_scalar" in n.attrs for n in res_sc.fwd_bwd_graph.nodes)
    sc_sh = next(n for n in res_sc.fwd_bwd_graph.nodes if isinstance(n.op, IndexMapOp) and n.op.kind == "shift_prev")
    sc_mul = next(n for n in res_sc.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd" and n.attrs.get("op_kind") == "mul")
    sc_red = next(n for n in res_sc.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd" and n.attrs.get("op_kind") == "row_fold_sum")
    assert sc_red.outputs[0] == res_sc.input_grads["a"]
    y_sc_in = [2.0, 3.0, 9.0, 11.0]  # t=0: (2, 3), t=1: (9, 11) -> shift_prev gives t=0: (0, 0), t=1: (2, 3)
    db_sc_in = [7.0, 8.0, 1.0, 1.0]  # t=0: (7, 8), t=1: (1, 1) -> mul gives (0, 0, 2, 3) -> sum_D gives [0.0, 5.0]
    tp_sc_sh, tp_sc_mul, tp_sc_red = sc_sh.attrs["tile_program"], sc_mul.attrs["tile_program"], sc_red.attrs["tile_program"]
    if _has_metal_gpu():
        yp_m = _run_air_program_fp32(tp_sc_sh, y_sc_in, out_len=Ls * Ds)
        pr_m = _run_air_program_fp32(tp_sc_mul, db_sc_in, yp_m, out_len=Ls * Ds)
        da_m = _run_air_program_fp32(tp_sc_red, pr_m, out_len=Ls)
        assert abs(da_m[0] - 0.0) < 1e-6 and abs(da_m[1] - 5.0) < 1e-5, f"AIR scalar gain d_a mismatch: {da_m}"
    if _has_cuda_gpu():
        yp_s = _run_sm120_program_fp32(tp_sc_sh, y_sc_in, out_shape=(Ls, Ds))
        pr_s = _run_sm120_program_fp32(tp_sc_mul, db_sc_in, yp_s, out_shape=(Ls, Ds))
        da_s = _run_sm120_program_fp32(tp_sc_red, pr_s, out_shape=(Ls, 1))
        assert abs(da_s[0] - 0.0) < 1e-6 and abs(da_s[1] - 5.0) < 1e-5, f"SM120 scalar gain d_a mismatch: {da_s}"

    # 6. Reverse forward scan (direction="reverse"): AIR & SM120 compute y[t] = a[t+1]*y[t+1] + b[t] (y[L]=0).
    # Therefore dL/da[k] = sum_d(db[k-1] * y[k]) = sum_d(shift_prev(db)[k] * y[k]) (with d_a[0] = 0)!
    # Execute the ACTUAL compiled forward-reverse-scan AND backward-forward-scan kernels LIVE on GPU (no hand-fed y/db!):
    # Codex counterexample: L=2, D=2, a=[0.3, 0.5], b=[(0, 0), (2, 3)], loss=sum(y[0]) => y[1]=(2,3), y[0]=(1.0,1.5),
    # db[0]=(1,1), db[1]=(0.5,0.5) => exact d_a = [0.0, 5.0]!
    tp_rev_sc = lift_affine_scan_to_tile_ir(Bs, Ls, Ds, is_block_scalar_gain=True, direction="reverse", atom=TensorAtom.FP32)
    g_rev_sc = MeshIRGraph(
        values={
            "a": IRValue("a", (Ls, 1), nir.MG_DTYPE_F32, Ls * 4, buf_kind=1),
            "b": IRValue("b", (Ls, Ds), nir.MG_DTYPE_F32, Ls * Ds * 4, buf_kind=1),
            "y": IRValue("y", (Ls, Ds), nir.MG_DTYPE_F32, Ls * Ds * 4, buf_kind=1),
        },
        nodes=[
            IRNode(
                nir.MG_OP_AIR_KERNEL, nir.MG_DTYPE_F32, ["a", "b"], ["y"], [Ls, Ds, Bs, 0, 0, 0, 0, 0],
                op=ScanOp(combine=AFFINE_SCAN_COMBINE_IR, gain_rank=0, direction="reverse"),
                attrs={"node_id": "scan_rev_sc", "op_kind": "c2_affine_scan", "direction": "reverse", "batch": Bs, "seq_len": Ls, "d_state": Ds, "is_block_scalar_gain": True, "tile_program": tp_rev_sc},
            )
        ],
    )
    res_rev = differentiate_mesh_ir_graph(g_rev_sc, wrt_inputs=["a", "b"], output_names=["y"])
    rev_db_nd = next(n for n in res_rev.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd" and n.attrs.get("op_kind") == "c2_affine_scan")
    assert rev_db_nd.attrs.get("direction") == "forward"
    rev_sh = next(n for n in res_rev.fwd_bwd_graph.nodes if isinstance(n.op, IndexMapOp) and n.op.kind == "shift_prev")
    assert rev_sh.inputs[0] == rev_db_nd.outputs[0], "Reverse scan VJP must shift db (not y)!"
    rev_mul = next(n for n in res_rev.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd" and n.attrs.get("op_kind") == "mul")
    rev_red = next(n for n in res_rev.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd" and n.attrs.get("op_kind") == "row_fold_sum")
    tp_rdb, tp_rsh, tp_rmul, tp_rred = rev_db_nd.attrs["tile_program"], rev_sh.attrs["tile_program"], rev_mul.attrs["tile_program"], rev_red.attrs["tile_program"]
    a_rev_in = [0.3, 0.5]
    b_rev_in = [0.0, 0.0, 2.0, 3.0]
    dy_rev_in = [1.0, 1.0, 0.0, 0.0]
    if _has_metal_gpu():
        y_rev_m = _run_air_program_fp32(tp_rev_sc, a_rev_in, b_rev_in, out_len=Ls * Ds)
        db_rev_m = _run_air_program_fp32(tp_rdb, a_rev_in, dy_rev_in, out_len=Ls * Ds)
        dbp_m = _run_air_program_fp32(tp_rsh, db_rev_m, out_len=Ls * Ds)
        pr_rm = _run_air_program_fp32(tp_rmul, dbp_m, y_rev_m, out_len=Ls * Ds)
        da_rm = _run_air_program_fp32(tp_rred, pr_rm, out_len=Ls)
        assert abs(y_rev_m[0] - 1.0) < 1e-5 and abs(y_rev_m[1] - 1.5) < 1e-5 and abs(y_rev_m[2] - 2.0) < 1e-5 and abs(y_rev_m[3] - 3.0) < 1e-5
        assert abs(da_rm[0] - 0.0) < 1e-6 and abs(da_rm[1] - 5.0) < 1e-5, f"AIR live reverse scan scalar d_a mismatch: {da_rm}"
    if _has_cuda_gpu():
        y_rev_s = _run_sm120_program_fp32(tp_rev_sc, a_rev_in, b_rev_in, out_shape=(Ls, Ds))
        db_rev_s = _run_sm120_program_fp32(tp_rdb, a_rev_in, dy_rev_in, out_shape=(Ls, Ds))
        dbp_s = _run_sm120_program_fp32(tp_rsh, db_rev_s, out_shape=(Ls, Ds))
        pr_rs = _run_sm120_program_fp32(tp_rmul, dbp_s, y_rev_s, out_shape=(Ls, Ds))
        da_rs = _run_sm120_program_fp32(tp_rred, pr_rs, out_shape=(Ls, 1))
        assert abs(y_rev_s[0] - 1.0) < 1e-5 and abs(y_rev_s[1] - 1.5) < 1e-5 and abs(y_rev_s[2] - 2.0) < 1e-5 and abs(y_rev_s[3] - 3.0) < 1e-5
        assert abs(da_rs[0] - 0.0) < 1e-6 and abs(da_rs[1] - 5.0) < 1e-5, f"SM120 live reverse scan scalar d_a mismatch: {da_rs}"


# ---------------------------------------------------------------------------
# 4. L32 — gate_up_act zero unconditional recompute + budget-driven coded remat
# ---------------------------------------------------------------------------


def test_gate_up_act_zero_recomp_and_budget_coded_remat_05_l32() -> None:
    """Decompose dual gate_up_act into saveable coded projections; remat only under tight budget and compile within budget."""
    M, N, K = 64, 128, 128
    mr_codec = MixedRadixPack(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4), row_pack=1, col_pack=2)
    oz_codec = OrthoWrap(RAD_FWHT64_BASIS, OzakiCrtCode(moduli=(251, 243, 241)))
    # Two chained coded gate_up_act layers so evicting layer-0 pre-activations genuinely reduces compiled peak memory!
    g_glu = MeshIRGraph(
        values={
            "x": IRValue("x", (M, K), nir.MG_DTYPE_BF16, M * K * 2, buf_kind=1),
            "wg0": IRValue("wg0", (N, K), nir.MG_DTYPE_BF16, N * K * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=DataDomain.WEIGHT),
            "wu0": IRValue("wu0", (N, K), nir.MG_DTYPE_BF16, N * K * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=DataDomain.WEIGHT),
            "h0": IRValue("h0", (M, N), nir.MG_DTYPE_BF16, M * N * 2, buf_kind=1),
            "wg1": IRValue("wg1", (N, N), nir.MG_DTYPE_BF16, N * N * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=DataDomain.WEIGHT),
            "wu1": IRValue("wu1", (N, N), nir.MG_DTYPE_BF16, N * N * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=DataDomain.WEIGHT),
            "y": IRValue("y", (M, N), nir.MG_DTYPE_BF16, M * N * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                nir.MG_OP_GATE_UP_ACT, nir.MG_DTYPE_BF16, ["x", "wg0", "wu0"], ["h0"], [M, N, K, 1, 0, 0, 0, 0],
                op=ContractOp(trans_a=False, trans_b=True, is_dual=True),
                attrs={
                    "node_id": "mlp_glu0", "dual_contract_act": True, "act_kind": "silu",
                    "gate_weight_codec": mr_codec, "up_weight_codec": oz_codec,
                    "in_hadamard_basis": True, "walsh_row": 7, "antithetic_depth_idx": 3,
                },
            ),
            IRNode(
                nir.MG_OP_GATE_UP_ACT, nir.MG_DTYPE_BF16, ["h0", "wg1", "wu1"], ["y"], [M, N, N, 1, 0, 0, 0, 0],
                op=ContractOp(trans_a=False, trans_b=True, is_dual=True),
                attrs={
                    "node_id": "mlp_glu1", "dual_contract_act": True, "act_kind": "silu",
                    "gate_weight_codec": mr_codec, "up_weight_codec": oz_codec,
                    "in_hadamard_basis": True, "walsh_row": 7, "antithetic_depth_idx": 3,
                },
            ),
        ],
    )

    # Case A: No memory budget -> ZERO recompute nodes, saved (gate_pre, up_pre), coded fwd & bwd!
    res_save = differentiate_mesh_ir_graph(g_glu, wrt_inputs=["x", "wg0", "wu0", "wg1", "wu1"], output_names=["y"])
    assert res_save.remat_node_count == 0
    assert not any("recomp" in str(n.attrs.get("node_id", "")) for n in res_save.fwd_bwd_graph.nodes)
    assert sum(1 for s in res_save.saved_activations if "gate_pre" in s) == 2
    assert sum(1 for s in res_save.saved_activations if "up_pre" in s) == 2
    fwd_lins = [n for n in res_save.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "fwd" and isinstance(n.op, ContractOp)]
    assert len(fwd_lins) == 4
    assert fwd_lins[0].attrs["weight_codec"] == mr_codec and fwd_lins[1].attrs["weight_codec"] == oz_codec
    assert fwd_lins[0].attrs["walsh_row"] == 7 and fwd_lins[1].attrs["antithetic_depth_idx"] == 3
    bwd_dx = [n for n in res_save.fwd_bwd_graph.nodes if n.attrs.get("op_kind") == "linear_dx"]
    assert {n.attrs.get("weight_codec") for n in bwd_dx} == {adjoint_codec_expr(mr_codec), adjoint_codec_expr(oz_codec)}

    # Case B: Tight memory_budget_bytes -> CooperativePageTablePlan evicts & remats CODED projections AND
    # the returned differentiated graph MUST ACTUALLY COMPILE under the exact same tight_budget with ZERO further evictions!
    solved_unbounded = compile_to_solved_tile_graph(
        res_save.fwd_bwd_graph, M5_MAX_NODE,
        input_names=["x", *res_save.cotangent_inputs],
        output_names=["y", *res_save.input_grads.values()],
    )
    peak_save = int(solved_unbounded.page_table_plan.total_page_table_bytes)
    tight_budget = max(4096, peak_save - M * N * 2)
    res_remat = differentiate_mesh_ir_graph(
        g_glu, wrt_inputs=["x", "wg0", "wu0", "wg1", "wu1"], output_names=["y"],
        node_arch=M5_MAX_NODE, memory_budget_bytes=tight_budget,
    )
    assert res_remat.remat_node_count >= 1, f"Expected budget-driven remat under tight_budget={tight_budget} < peak={peak_save}"
    solved_remat = compile_to_solved_tile_graph(
        res_remat.fwd_bwd_graph, M5_MAX_NODE,
        input_names=["x", *res_remat.cotangent_inputs],
        output_names=["y", *res_remat.input_grads.values()],
        memory_budget_bytes=tight_budget,
    )
    peak_remat = int(solved_remat.page_table_plan.total_page_table_bytes)
    assert peak_remat <= tight_budget < peak_save, f"Final compiled remat graph exceeded budget: {peak_remat} vs {tight_budget} (unbounded={peak_save})"
    assert solved_remat.page_table_plan.remat_checkpoints == (), f"Expected zero leftover evictions after AD remat, got {solved_remat.page_table_plan.remat_checkpoints}"
    remat_nodes = [n for n in res_remat.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "remat"]
    assert remat_nodes
    for rn in remat_nodes:
        wc_r = rn.attrs.get("weight_codec")
        assert wc_r in (mr_codec, oz_codec), f"Remat node lost coded weight_codec: {wc_r!r}"
        assert rn.attrs.get("in_hadamard_basis") is True
    # Case C: Impossibly small budget strictly below pinned backward floor must fail closed
    with pytest.raises(ValueError, match="exceeded memory_budget_bytes"):
        differentiate_mesh_ir_graph(
            g_glu, wrt_inputs=["x", "wg0", "wu0", "wg1", "wu1"], output_names=["y"],
            node_arch=M5_MAX_NODE, memory_budget_bytes=4096,
        )


# ---------------------------------------------------------------------------
# 5. L33 — End-to-end backward compilation on coded MixedRadixPack / OzakiCrtCode / FWHT64
# ---------------------------------------------------------------------------


def test_backward_coded_mixed_radix_ozaki_fwht64_no_superfluous_seams_05_l33() -> None:
    """Compile forward+backward coded linear blocks through compile_to_solved_tile_graph on M5 Max & SM120."""
    M, N, K = 64, 128, 128
    mr_codec = MixedRadixPack(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4), row_pack=1, col_pack=2)
    oz_codec = OrthoWrap(RAD_FWHT64_BASIS, OzakiCrtCode(moduli=(251, 243, 241)))
    fwht_codec = OrthoWrap(RAD_FWHT64_BASIS, ATOM_WIRE_BF16)

    for tag, codec in (("mr", mr_codec), ("ozaki", oz_codec), ("fwht64", fwht_codec)):
        g_lin = MeshIRGraph(
            values={
                "x": IRValue("x", (M, K), nir.MG_DTYPE_BF16, M * K * 2, buf_kind=1),
                "w": IRValue("w", (N, K), nir.MG_DTYPE_BF16, N * K * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=DataDomain.WEIGHT),
                "y": IRValue("y", (M, N), nir.MG_DTYPE_BF16, M * N * 2, buf_kind=1),
            },
            nodes=[
                IRNode(
                    nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w"], ["y"], [M, N, K, 0, 0, 0, 0, 0],
                    op=ContractOp(trans_a=False, trans_b=True),
                    attrs={"node_id": f"lin_{tag}", "weight_codec": codec, "in_hadamard_basis": True, "walsh_row": 5},
                )
            ],
        )
        res = differentiate_mesh_ir_graph(g_lin, wrt_inputs=["x", "w"], output_names=["y"])
        bwd_ct = [n for n in res.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd" and isinstance(n.op, ContractOp)]
        assert len(bwd_ct) == 2
        for bn in bwd_ct:
            assert bn.attrs.get("weight_codec") == adjoint_codec_expr(codec), f"{tag}: bwd {bn.attrs.get('op_kind')} lost adjoint codec"
            assert bn.attrs.get("in_hadamard_basis") is True and bn.attrs.get("walsh_row") == 5

        for arch, expected_isa in ((M5_MAX_NODE, LoweringISA.APPLE_NAX), (SM120_NODE, LoweringISA.SM120_TC)):
            solved = compile_to_solved_tile_graph(
                res.fwd_bwd_graph, arch,
                input_names=["x", *res.cotangent_inputs],
                output_names=["y", *res.input_grads.values()],
            )
            ct_ops = [op for op in solved.ops if op.tile_program is not None and op.tile_program.has_contraction]
            assert len(ct_ops) == 3, f"{tag} on {arch.sku_id}: expected 3 contractions (fwd+dx+dw), got {len(ct_ops)}"
            for cop in ct_ops:
                assert cop.lowering_isa == expected_isa, f"{tag} on {arch.sku_id}: op {cop.op_id} used {cop.lowering_isa}, expected {expected_isa}"
            # Verify backward linear_dw preserves the Hadamard weight frame (dW_had = dY^T @ X_had = dW @ H_K^T)
            # instead of dropping to Identity BF16!
            fwd_cop = next(cop for cop in ct_ops if "lin_" in cop.op_id)
            dw_cop = next(cop for cop in ct_ops if "dw" in cop.op_id)
            assert dw_cop.out_state.is_fwht64, f"{tag}/{arch.sku_id}: linear_dw lost Hadamard output frame ({dw_cop.out_state.pretty()})"
            assert dw_cop.tile_program is not None and isinstance(dw_cop.tile_program.weight_codec, OrthoWrap), (
                f"{tag}/{arch.sku_id}: linear_dw.tile_program.weight_codec lost OrthoWrap ({dw_cop.tile_program.weight_codec!r})"
            )
            assert solved.edges[dw_cop.in_edges[1]].state.is_fwht64, f"{tag}/{arch.sku_id}: linear_dw slot-1 X must stay in FWHT64"
            if tag == "fwht64":
                # On FWHT64 layers, linear_dw directly reuses the forward pass's x__seam_0_fwht64_u_bf16 with ZERO extra seam!
                assert dw_cop.in_edges[1] == fwd_cop.in_edges[0], f"fwht64/{arch.sku_id}: linear_dw failed to reuse forward x_had edge"
            # Verify ZERO superfluous repr_convert seams on ALL THREE codecs (mr, ozaki, fwht64):
            inserted_seams = [op for op in solved.ops if op.is_inserted_seam]
            for sm in inserted_seams:
                assert sm.in_state != sm.out_state, f"Identity/superfluous seam {sm.op_id} on {tag}/{arch.sku_id}"
            max_seams = 2 if tag == "fwht64" else 3
            assert len(inserted_seams) <= max_seams, f"Excess seams on {tag}/{arch.sku_id}: {[(o.op_id, o.in_state.pretty(), o.out_state.pretty()) for o in inserted_seams]}"

    # Explicit plain-FWHT (rad_sign_mask=0) fused ifwht64 pointwise AIR probe MUST emit ZERO Rademacher sign flips!
    from dataclasses import replace as _dc_rpl_pw
    from mesh_compiler.tile_monoid_ir import EpilogueNode as _EpNode, lift_pointwise_to_tile_ir as _lift_pw
    from mesh_compiler.tile_air_lowering import lower_tile_monoid_to_air as _lower_air_pw
    tp_plain_ifwht = _lift_pw(
        64, "add", rows=1, cols=64, in_atom=TensorAtom.FP32, out_atom=TensorAtom.FP32,
        epilogue_ops=(_EpNode("ep_0", ("Z",), "ifwht64"),), name="plain_ifwht_probe",
    )
    tp_plain_ifwht = _dc_rpl_pw(
        tp_plain_ifwht,
        metadata=(*tp_plain_ifwht.metadata, ("rad_sign_mask", 0), ("epilogue_op_kinds", ("ifwht64",)), ("skip_fwht", False)),
    )
    air_plain_ir = _lower_air_pw(tp_plain_ifwht, kernel_name="plain_ifwht_probe", node=M5_MAX_NODE)[0]
    assert "7612705795666122405" not in air_plain_ir and "10834038278043429210" not in air_plain_ir and "%rs0" not in air_plain_ir, (
        "Plain FWHT (rad_sign_mask=0) fused ifwht64 erroneously injected Rademacher sign flips!"
    )
    if _has_metal_gpu():
        # Plain FWHT64 is self-inverse (H_0 * H_0 = I): verify live GPU execution on (x_hat + 0) -> x!
        from mesh_compiler.codec_optimizer import _fwht64_core as _fwht_pl
        with allow_compiler_frontend("test_05_l33_plain_ifwht"):
            gen_pl = torch.Generator().manual_seed(5034)
            x_pl = torch.randn(1, 64, generator=gen_pl, dtype=torch.float32)
            x_pl_had = _fwht_pl(x_pl, mask=0).reshape(-1).tolist()
            z_pl = [0.0] * 64
        out_pl = _run_air_program_fp32(tp_plain_ifwht, x_pl_had, z_pl, out_len=64)
        assert max(abs(a - b) for a, b in zip(out_pl, x_pl.reshape(-1).tolist())) < 1e-4

    # Live GPU execution of full differentiated forward+backward linear block (dX = dY @ W, dW = dY^T @ X)
    # on BOTH plain BF16 AND coded FWHT64 (verifying BOTH native Hadamard-framed dW_had AND Identity-decoded dW)!
    M_live, N_live, K_live = 64, 64, 64
    gen = torch.Generator().manual_seed(5033)
    x_cpu = (torch.randn(M_live, K_live, generator=gen) * 0.25).to(torch.bfloat16)
    w_cpu = (torch.randn(N_live, K_live, generator=gen) * 0.25).to(torch.bfloat16)
    dy_cpu = (torch.randn(M_live, N_live, generator=gen) * 0.25).to(torch.bfloat16)
    from mesh_compiler.codec_optimizer import _fwht64_core
    with allow_compiler_frontend("test_05_l33_live_ref"):
        y_ref = (x_cpu.float() @ w_cpu.float().T)
        dx_ref = (dy_cpu.float() @ w_cpu.float())
        dw_ref = (dy_cpu.float().T @ x_cpu.float())
        dw_had_ref = _fwht64_core(dw_ref, mask=int(RAD_FWHT64_BASIS.rad_sign_mask))

    for live_tag, live_attrs in (
        ("bf16", {"node_id": "lin_live_bf16"}),
        ("fwht64", {"node_id": "lin_live_fwht64", "weight_codec": fwht_codec, "in_hadamard_basis": True, "walsh_row": 5}),
    ):
        g_live = MeshIRGraph(
            values={
                "x": IRValue("x", (M_live, K_live), nir.MG_DTYPE_BF16, M_live * K_live * 2, buf_kind=1),
                "w": IRValue("w", (N_live, K_live), nir.MG_DTYPE_BF16, N_live * K_live * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=DataDomain.WEIGHT),
                "y": IRValue("y", (M_live, N_live), nir.MG_DTYPE_BF16, M_live * N_live * 2, buf_kind=1),
            },
            nodes=[IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w"], ["y"], [M_live, N_live, K_live, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs=live_attrs)],
        )
        res_l = differentiate_mesh_ir_graph(g_live, wrt_inputs=["x", "w"], output_names=["y"])
        in_names = ["x", *res_l.cotangent_inputs]
        out_names = ["y", res_l.input_grads["x"], res_l.input_grads["w"]]
        exp_dw = dw_had_ref if live_tag == "fwht64" else dw_ref

        if _has_metal_gpu():
            from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph
            solved_m = compile_to_solved_tile_graph(res_l.fwd_bwd_graph, M5_MAX_NODE, input_names=in_names, output_names=out_names)
            assert solved_m.edges[res_l.input_grads["w"]].state.is_fwht64 == (live_tag == "fwht64")
            cm = CompiledMetalSolvedGraph(solved_m, param_tensors={"w": w_cpu})
            y_m, dx_m, dw_m = cm(x_cpu, dy_cpu)
            with allow_compiler_frontend(f"test_05_l33_live_m_chk_{live_tag}"):
                assert float((y_m.float() - y_ref).abs().max()) < 6e-2, f"M5 {live_tag} y err"
                assert float((dx_m.float() - dx_ref).abs().max()) < 6e-2, f"M5 {live_tag} dx err"
                assert float((dw_m.float() - exp_dw).abs().max()) < 6e-2, f"M5 {live_tag} dw err"

        if _has_cuda_gpu():
            from mesh_compiler.sm120_backend import CompiledSM120MeshGraph
            dev = torch.device("cuda", 0)
            solved_s = compile_to_solved_tile_graph(res_l.fwd_bwd_graph, SM120_NODE, input_names=in_names, output_names=out_names)
            assert solved_s.edges[res_l.input_grads["w"]].state.is_fwht64 == (live_tag == "fwht64")
            with allow_compiler_frontend(f"test_05_l33_live_s_prep_{live_tag}"):
                w_dev, x_dev, dy_dev = w_cpu.to(dev), x_cpu.to(dev), dy_cpu.to(dev)
            cs = CompiledSM120MeshGraph(solved_s, node=SM120_NODE, param_tensors={"w": w_dev})
            try:
                y_s, dx_s, dw_s = cs(x_dev, dy_dev)
                with allow_compiler_frontend(f"test_05_l33_live_s_chk_{live_tag}"):
                    torch.cuda.synchronize(dev)
                    assert float((y_s.cpu().float() - y_ref).abs().max()) < 6e-2, f"SM120 {live_tag} y err"
                    assert float((dx_s.cpu().float() - dx_ref).abs().max()) < 6e-2, f"SM120 {live_tag} dx err"
                    assert float((dw_s.cpu().float() - exp_dw).abs().max()) < 6e-2, f"SM120 {live_tag} dw err"
            finally:
                cs.close()


# ---------------------------------------------------------------------------
# 6. L37 & L39 — 4-way scalar primitive coherence (Python, AIR, SM120, AD) & finite-diff VJP
# ---------------------------------------------------------------------------


def test_scalar_primitives_4way_coherence_and_finite_diff_05_l37_l39() -> None:
    """Compare Python ref, solver_dispatch PYTHON_REF, live AIR, live SM120, symbolic AD & finite diffs."""
    import mesh_compiler.solver_dispatch as sd
    # Duplicate divergent evaluator must be deleted
    assert not hasattr(sd, "_eval_scalar_expr_py")

    # Include genuine FP32 subnormals (5e-42, 1e-40 < 1.17549435e-38), boundary, zero, negative, and clamped values!
    xs = [
        -150.0, -88.0, -3.5, -0.5, -1e-12, 0.0, 5e-42, 1e-40, 1e-36, SCALAR_POS_EPS * 0.5,
        SCALAR_POS_EPS, SCALAR_POS_EPS * 2.0, 1e-12, 0.25, 1.0, 2.5, 88.0, 150.0,
    ]
    ys = [
        -2.0, 0.0, 0.5, 2.0, -1.0, 0.0, 0.5, 2.0, 0.5, 2.0,
        0.0, 1.5, -0.5, 2.0, 0.0, 3.0, 0.5, -3.0,
    ]
    N_pts = len(xs)
    assert any(0.0 < abs(v) < 1.17549435e-38 for v in xs), "Must include genuine IEEE-754 binary32 subnormal inputs"

    unary_ops: tuple[Literal["exp", "exp2", "log", "log2", "sqrt", "rsqrt", "abs", "neg", "tanh", "relu", "sigmoid", "silu", "gelu", "recip"], ...] = (
        "exp", "exp2", "log", "log2", "sqrt", "rsqrt", "abs", "neg", "tanh", "relu", "sigmoid", "silu", "gelu", "recip",
    )
    binary_ops: tuple[Literal["add", "sub", "mul", "div", "max", "min", "pow"], ...] = (
        "add", "sub", "mul", "div", "max", "min", "pow",
    )

    from dataclasses import replace as _dc_rpl
    from mesh_compiler.solver_dispatch import _emit_python_ref
    from mesh_compiler.tile_monoid_ir import pass_select_pareto_tile_plans
    _probe_prog = lift_pointwise_to_tile_ir(N_pts, "probe", rows=1, cols=N_pts, in_atom=TensorAtom.FP32, out_atom=TensorAtom.FP32, expr=ScalarVar("x"))
    _probe_sel = pass_select_pareto_tile_plans(_probe_prog, M5_MAX_NODE).selected_plan
    assert _probe_sel is not None
    ref_plan = _dc_rpl(_probe_sel, lowering_isa=LoweringISA.PYTHON_REF)

    def _assert_close_vec(name: str, got: list[float], ref: list[float], *, rtol: float = 2e-4, atol: float = 1e-5) -> None:
        assert len(got) == len(ref)
        for i, (g_v, r_v) in enumerate(zip(got, ref)):
            assert math.isfinite(g_v) and math.isfinite(r_v), f"{name}[{i}] non-finite: got={g_v}, ref={r_v} (x={xs[i]}, y={ys[i]})"
            # Clamp expected float64 reference to float32 range for comparison with float32 GPU kernels
            r32 = struct.unpack("<f", struct.pack("<f", max(-3.4e38, min(3.4e38, r_v))))[0]
            tol = atol + rtol * abs(r32)
            assert abs(g_v - r32) <= tol, f"{name}[{i}] mismatch (x={xs[i]}, y={ys[i]}): got={g_v} vs ref32={r32} (tol={tol})"

    def _ftz32(v: float) -> float:
        """Apple GPU Metal shaders execute with hardware flush-to-zero (FTZ) on binary32 subnormals (|v| < 2^-126)."""
        return 0.0 if 0.0 < abs(v) < 1.1754943508222875e-38 else v

    # Audit every ScalarUnary + softcap + masked ScalarSelect (exact 4-way coherence including binary32 subnormals!)
    unary_exprs: list[tuple[str, ScalarExpr]] = [
        *((u, ScalarUnary(u, ScalarVar("x"))) for u in unary_ops),
        ("softcap", scalar_expr_from_op("softcap", alpha=30.0)),
        ("masked_select", ScalarSelect("gt", ScalarVar("x"), ScalarConst(0.0), ScalarUnary("log", ScalarVar("x")), ScalarConst(-1.0))),
    ]
    for name, expr in unary_exprs:
        ref_vals = [eval_scalar_expr(expr, {"x": xv}) for xv in xs]
        ref_vals_air = [eval_scalar_expr(expr, {"x": _ftz32(xv)}) for xv in xs]
        prog = lift_pointwise_to_tile_ir(N_pts, name, rows=1, cols=N_pts, in_atom=TensorAtom.FP32, out_atom=TensorAtom.FP32, expr=expr)
        py_art = _emit_python_ref(prog, ref_plan, M5_MAX_NODE)
        assert py_art.python_ref_fn is not None
        py_vals = py_art.python_ref_fn([xs])[0]
        assert py_vals == ref_vals, f"PYTHON_REF diverged from algebra.eval_scalar_expr on {name}"
        if _has_metal_gpu():
            air_vals = _run_air_program_fp32(prog, xs, out_len=N_pts)
            _assert_close_vec(f"AIR:{name}", air_vals, ref_vals_air)
        if _has_cuda_gpu():
            sm_vals = _run_sm120_program_fp32(prog, xs, out_shape=(1, N_pts))
            _assert_close_vec(f"SM120:{name}", sm_vals, ref_vals)

    # Audit every ScalarBinary (including pow with zero/negative/subnormal bases and zero/negative exponents)
    for bop in binary_ops:
        expr_b = ScalarBinary(bop, ScalarVar("x"), ScalarVar("y"))
        ref_b = [eval_scalar_expr(expr_b, {"x": xv, "y": yv}) for xv, yv in zip(xs, ys)]
        ref_b_air = [eval_scalar_expr(expr_b, {"x": _ftz32(xv), "y": _ftz32(yv)}) for xv, yv in zip(xs, ys)]
        prog_b = lift_pointwise_to_tile_ir(N_pts, bop, rows=1, cols=N_pts, in_atom=TensorAtom.FP32, out_atom=TensorAtom.FP32, expr=expr_b)
        py_art_b = _emit_python_ref(prog_b, ref_plan, M5_MAX_NODE)
        assert py_art_b.python_ref_fn is not None
        py_b = py_art_b.python_ref_fn([xs], [ys])[0]
        assert py_b == ref_b, f"PYTHON_REF diverged from algebra.eval_scalar_expr on {bop}"
        if _has_metal_gpu():
            air_b = _run_air_program_fp32(prog_b, xs, ys, out_len=N_pts)
            _assert_close_vec(f"AIR:{bop}", air_b, ref_b_air)
        if _has_cuda_gpu():
            sm_b = _run_sm120_program_fp32(prog_b, xs, ys, out_shape=(1, N_pts))
            _assert_close_vec(f"SM120:{bop}", sm_b, ref_b)

    # Symbolic AD vs central finite differences across smooth interiors + exact 0.0 on clamped/masked branches
    eps_fd = 1e-5
    smooth_pts = [0.35, 1.25, 2.75]
    for name, expr in unary_exprs:
        d_expr = scalar_expr_diff(expr, "x")
        for xv in smooth_pts:
            f_p = eval_scalar_expr(expr, {"x": xv + eps_fd})
            f_m = eval_scalar_expr(expr, {"x": xv - eps_fd})
            fd = (f_p - f_m) / (2.0 * eps_fd)
            sym = eval_scalar_expr(d_expr, {"x": xv})
            assert abs(sym - fd) <= 1e-3 * (1.0 + abs(fd)), f"Symbolic AD vs FD mismatch on {name} at x={xv}: sym={sym} vs fd={fd}"

    # Verify exact 0.0 derivative on clamped / masked branches (and compiled GPU VJP matches!)
    assert eval_scalar_expr(scalar_expr_diff(ScalarUnary("exp", ScalarVar("x")), "x"), {"x": 100.0}) == 0.0
    assert eval_scalar_expr(scalar_expr_diff(ScalarUnary("exp", ScalarVar("x")), "x"), {"x": -100.0}) == 0.0
    assert eval_scalar_expr(scalar_expr_diff(ScalarUnary("exp2", ScalarVar("x")), "x"), {"x": 150.0}) == 0.0
    assert eval_scalar_expr(scalar_expr_diff(ScalarUnary("sigmoid", ScalarVar("x")), "x"), {"x": -100.0}) == 0.0
    assert eval_scalar_expr(scalar_expr_diff(ScalarUnary("silu", ScalarVar("x")), "x"), {"x": 100.0}) == 1.0
    assert eval_scalar_expr(scalar_expr_diff(ScalarUnary("recip", ScalarVar("x")), "x"), {"x": 0.0}) == 0.0
    assert eval_scalar_expr(scalar_expr_diff(ScalarBinary("div", ScalarVar("x"), ScalarVar("y")), "x"), {"x": 3.0, "y": 0.0}) == 0.0
    assert eval_scalar_expr(scalar_expr_diff(ScalarBinary("div", ScalarVar("x"), ScalarVar("y")), "y"), {"x": 3.0, "y": 0.0}) == 0.0
    # Unsquared denominator in recip/div AD: at |denom|=1e-16 > SCALAR_POS_EPS=1e-30 (where denom^2=1e-32 < 1e-30!),
    # derivatives MUST NOT falsely collapse to 0.0!
    dr_small = eval_scalar_expr(scalar_expr_diff(ScalarUnary("recip", ScalarVar("x")), "x"), {"x": 1e-16})
    assert abs(dr_small - (-1e32)) <= 1e-10 * 1e32, f"recip'(1e-16) collapsed: {dr_small}"
    ddx_small = eval_scalar_expr(scalar_expr_diff(ScalarBinary("div", ScalarVar("x"), ScalarVar("y")), "x"), {"x": 2.0, "y": 1e-16})
    ddy_small = eval_scalar_expr(scalar_expr_diff(ScalarBinary("div", ScalarVar("x"), ScalarVar("y")), "y"), {"x": 2.0, "y": 1e-16})
    assert abs(ddx_small - 1e16) <= 1e-10 * 1e16, f"d/dx(x/1e-16) collapsed: {ddx_small}"
    assert abs(ddy_small - (-2e32)) <= 1e-10 * 2e32, f"d/dy(2/1e-16) collapsed: {ddy_small}"
    # General non-constant pow(x, y) symbolic AD wrt BOTH x and y (including smooth y == 0!)
    pow_xy = ScalarBinary("pow", ScalarVar("x"), ScalarVar("y"))
    dp_dx = scalar_expr_diff(pow_xy, "x")
    dp_dy = scalar_expr_diff(pow_xy, "y")
    for xv, yv in ((1.5, 2.3), (2.2, -0.7), (2.0, 0.0)):
        fd_x = (eval_scalar_expr(pow_xy, {"x": xv + eps_fd, "y": yv}) - eval_scalar_expr(pow_xy, {"x": xv - eps_fd, "y": yv})) / (2.0 * eps_fd)
        fd_y = (eval_scalar_expr(pow_xy, {"x": xv, "y": yv + eps_fd}) - eval_scalar_expr(pow_xy, {"x": xv, "y": yv - eps_fd})) / (2.0 * eps_fd)
        assert abs(eval_scalar_expr(dp_dx, {"x": xv, "y": yv}) - fd_x) < 1e-4
        assert abs(eval_scalar_expr(dp_dy, {"x": xv, "y": yv}) - fd_y) < 1e-4
    # At (2.0, 0.0): d/dx (x^0) == 0.0, while d/dy (2^y)|_{y=0} == ln(2) = 0.693147...
    assert eval_scalar_expr(dp_dx, {"x": 2.0, "y": 0.0}) == 0.0
    assert abs(eval_scalar_expr(dp_dy, {"x": 2.0, "y": 0.0}) - math.log(2.0)) < 1e-12
    # Negative base pow derivatives are clamped to exact 0.0
    assert eval_scalar_expr(dp_dx, {"x": -1.0, "y": 2.0}) == 0.0
    assert eval_scalar_expr(dp_dy, {"x": -1.0, "y": 2.0}) == 0.0

    # End-to-end compiled GPU VJP (differentiate_mesh_ir_graph -> compiled AIR / SM120 kernel)
    # compared DIRECTLY against central finite differences of the FORWARD function f(x) = silu(x) * log(x)!
    comp_expr = ScalarBinary("mul", ScalarUnary("silu", ScalarVar("x")), ScalarUnary("log", ScalarVar("x")))
    g_vjp = MeshIRGraph(
        values={
            "x": IRValue("x", (1, N_pts), nir.MG_DTYPE_F32, N_pts * 4, buf_kind=1),
            "y": IRValue("y", (1, N_pts), nir.MG_DTYPE_F32, N_pts * 4, buf_kind=1),
        },
        nodes=[
            IRNode(
                nir.MG_OP_ELEMENTWISE, nir.MG_DTYPE_F32, ["x"], ["y"], [N_pts, 0, 0, 0, 0, 0, 0, 0],
                op=PointwiseOp(expr=comp_expr),
                attrs={"node_id": "pw_comp"},
            )
        ],
    )
    r_vjp = differentiate_mesh_ir_graph(g_vjp, wrt_inputs=["x"], output_names=["y"])
    bwd_pw = [n for n in r_vjp.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd"]
    assert len(bwd_pw) == 1
    bwd_tp = bwd_pw[0].attrs["tile_program"]
    # Mix smooth interior points (checked directly vs forward central finite difference!) + clamped/subnormal boundary points
    vjp_xs = [-2.0, 0.0, 1e-40, SCALAR_POS_EPS * 0.5, 0.25, 0.75, 1.5, 3.0, 10.0, 95.0, -95.0, 0.1, 0.5, 2.0, 4.0, 8.0, 12.0, 0.35]
    vjp_dy = [1.0 + 0.1 * i for i in range(N_pts)]
    bwd_vars = bwd_tp.op.input_vars
    vjp_args = [vjp_dy if v == "dy" else vjp_xs for v in bwd_vars]
    # Independent forward finite-difference oracle (does NOT evaluate bwd_tp.op.expr!)
    fd_vjp_oracle = [
        dyv * (eval_scalar_expr(comp_expr, {"x": xv + eps_fd}) - eval_scalar_expr(comp_expr, {"x": xv - eps_fd})) / (2.0 * eps_fd)
        for xv, dyv in zip(vjp_xs, vjp_dy)
    ]
    # Indices where comp_expr is smooth (away from x == SCALAR_POS_EPS and x == +-88 clamp kinks)
    smooth_vjp_idxs = [i for i, xv in enumerate(vjp_xs) if (xv > 1e-3 and xv < 80.0) or (xv < -1e-3 and xv > -80.0) or xv > 90.0 or xv < -90.0]
    if _has_metal_gpu():
        vjp_air = _run_air_program_fp32(bwd_tp, *vjp_args, out_len=N_pts)
        for i in smooth_vjp_idxs:
            tol = 1e-3 * (1.0 + abs(fd_vjp_oracle[i]))
            assert abs(vjp_air[i] - fd_vjp_oracle[i]) <= tol, f"AIR compiled VJP vs forward FD mismatch at x={vjp_xs[i]}: got={vjp_air[i]} vs fd={fd_vjp_oracle[i]}"
        # Boundary subnormal / zero / negative-log-clamped point must be finite
        assert all(math.isfinite(v) for v in vjp_air)
    if _has_cuda_gpu():
        vjp_sm = _run_sm120_program_fp32(bwd_tp, *vjp_args, out_shape=(1, N_pts))
        for i in smooth_vjp_idxs:
            tol = 1e-3 * (1.0 + abs(fd_vjp_oracle[i]))
            assert abs(vjp_sm[i] - fd_vjp_oracle[i]) <= tol, f"SM120 compiled VJP vs forward FD mismatch at x={vjp_xs[i]}: got={vjp_sm[i]} vs fd={fd_vjp_oracle[i]}"
        assert all(math.isfinite(v) for v in vjp_sm)
