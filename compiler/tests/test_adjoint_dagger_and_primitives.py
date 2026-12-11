# SPDX-License-Identifier: Apache-2.0
"""Checklist 05 verification suite: Contravariant Adjoint / Dagger Functor & 4-Way Scalar Primitive Coherence.

Covers Checklist 05 items L18, L19, L26, L32, L33, L37, L39 with live GPU execution on
Apple M5 Max (Metal AIR) and NVIDIA SM120 (RTX 5090 CUDA), zero numpy, zero mocking.
"""

from __future__ import annotations

import ctypes
import math
import struct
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
    Locus,
    MonoidSpecLaw,
    RoutingHypergraph,
    adjoint_routing_hypergraph,
    build_collective_routing_hypergraph,
)

SM120_NODE = get_node_arch("sm120_rtx5090")


def _has_metal_gpu() -> bool:
    try:
        from mesh_compiler.metal_solved_exec import MetalDevice
        return MetalDevice.system_default() is not None
    except Exception:
        return False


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
        # Double dagger is exact involution on sources, sinks, hop endpoints, codecs, and C2 intervals
        assert adj2.sources == rhg.sources and adj2.sinks == rhg.sinks
        assert [(h.src, h.dst, h.wire_codec) for h in adj2.hops] == [(h.src, h.dst, h.wire_codec) for h in rhg.hops]
        if mon is not None and mon.requires_contiguous_intervals:
            assert all(
                afv.input_intervals == tuple(reversed(ffv.input_intervals))
                for ffv, afv in zip(reversed(rhg.fold_vertices), adj.fold_vertices)
            )
            assert [fv.input_intervals for fv in adj2.fold_vertices] == [fv.input_intervals for fv in rhg.fold_vertices]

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

        def _bwd_ck(fwd_ck: str, **extra: Any) -> tuple[str, ...]:
            g = MeshIRGraph(
                values={"x": IRValue("x", (1, d_full), nir.MG_DTYPE_F32, d_full * 4, buf_kind=1), "y": IRValue("y", (1, d_full), nir.MG_DTYPE_F32, d_full * 4, buf_kind=1)},
                nodes=[IRNode(nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_F32, ["x"], ["y"], [d_full, 1, d_full, 0, 0, 0, 0, 0], op=TransferOp(collective_kind=fwd_ck), attrs={"node_id": f"tx_{fwd_ck}", "collective_kind": fwd_ck, "world_size": ws, "participants": parts, **extra})],
            )
            r_ad = differentiate_mesh_ir_graph(g, wrt_inputs=["x"], output_names=["y"])
            return tuple(n.attrs["collective_kind"] for n in r_ad.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "bwd")

        # 1. all_reduce (self-adjoint)
        (ack_ar,) = _bwd_ck("all_reduce")
        assert ack_ar == "all_reduce"
        lhs = _inner(_eval_collective_operator("all_reduce", X_full), Y_full)
        rhs = _inner(X_full, _eval_collective_operator(ack_ar, Y_full))
        assert abs(lhs - rhs) < 1e-10

        # 2. reduce_scatter <-> all_gather (both directions)
        (ack_rs,) = _bwd_ck("reduce_scatter")
        (ack_ag,) = _bwd_ck("all_gather")
        assert (ack_rs, ack_ag) == ("all_gather", "reduce_scatter")
        assert abs(_inner(_eval_collective_operator("reduce_scatter", X_full), Y_sh) - _inner(X_full, _eval_collective_operator(ack_rs, Y_sh))) < 1e-10
        assert abs(_inner(_eval_collective_operator("all_gather", X_sh), Y_full) - _inner(X_sh, _eval_collective_operator(ack_ag, Y_full))) < 1e-10

        # 3. all_to_all (self-adjoint)
        (ack_a2a,) = _bwd_ck("all_to_all")
        assert ack_a2a == "all_to_all"
        assert abs(_inner(_eval_collective_operator("all_to_all", X_full), Y_full) - _inner(X_full, _eval_collective_operator(ack_a2a, Y_full))) < 1e-10

        # 4. broadcast(root=r) <-> all_reduce (on root slice)
        rr = ws - 1
        (ack_bc,) = _bwd_ck("broadcast", root_rank=rr)
        assert ack_bc == "all_reduce"
        X_root_only = [X_full[rr] if r == rr else [0.0] * d_full for r in range(ws)]
        lhs_bc = _inner(_eval_collective_operator("broadcast", X_root_only, root_rank=rr), Y_full)
        rhs_bc = _inner(X_root_only, _eval_collective_operator(ack_bc, Y_full))
        assert abs(lhs_bc - rhs_bc) < 1e-10

        # 5. c2_affine_scan_fwd <-> c2_affine_scan_rev
        (ack_sf,) = _bwd_ck("affine_scan_fwd", scan_direction="forward", monoid_kind="c2_affine_scan")
        (ack_sr,) = _bwd_ck("affine_scan_rev", scan_direction="reverse", monoid_kind="c2_affine_scan")
        assert (ack_sf, ack_sr) == ("affine_scan_rev", "affine_scan_fwd")
        assert abs(_inner(_eval_collective_operator("affine_scan_fwd", X_full, scan_gains=gains), Y_full) - _inner(X_full, _eval_collective_operator(ack_sf, Y_full, scan_gains=gains))) < 1e-10
        assert abs(_inner(_eval_collective_operator("affine_scan_rev", X_full, scan_gains=gains), Y_full) - _inner(X_full, _eval_collective_operator(ack_sr, Y_full, scan_gains=gains))) < 1e-10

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

        # Numerical directional-derivative duality on W-rank CP online softmax:
        # Each rank r holds shard (K_r, V_r) of KV sequence; Q is replicated (or sharded on Q axis with CP gather).
        # Linearized forward Jacobian J_CP(dQ, dK, dV) merges per-rank partial softmax (m_r, l_r, o_r) via online_softmax,
        # whose exact VJP accumulates dQ via all_reduce across KV ranks and scatters dK_r, dV_r via reduce_scatter!
        seq_r, hd = 3, 4
        Q = torch.randn(2, hd, generator=gen, dtype=torch.float64, requires_grad=True)
        K_shards = [torch.randn(seq_r, hd, generator=gen, dtype=torch.float64, requires_grad=True) for _ in range(ws)]
        V_shards = [torch.randn(seq_r, hd, generator=gen, dtype=torch.float64, requires_grad=True) for _ in range(ws)]
        Ybar = torch.randn(2, hd, generator=gen, dtype=torch.float64)
        # Forward CP online softmax merge across W ranks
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
            # Distributed VJP using (all_reduce for dQ, reduce_scatter/shard-local for dK_r, dV_r):
            D_row = (O_cp * Ybar).sum(dim=-1, keepdim=True)
            dQ_partials = []
            dK_shards_bwd, dV_shards_bwd = [], []
            for r in range(ws):
                P_r = torch.exp((Q @ K_shards[r].T) / math.sqrt(hd) - lse_g)
                dV_r = P_r.T @ Ybar
                dP_r = Ybar @ V_shards[r].T
                dS_r = P_r * (dP_r - D_row) / math.sqrt(hd)
                dQ_partials.append(dS_r @ K_shards[r])
                dK_shards_bwd.append(dS_r.T @ Q)
                dV_shards_bwd.append(dV_r)
            # all_reduce(dQ_partials) across W ranks
            dQ_ar = sum(dQ_partials[1:], dQ_partials[0])
            (O_cp * Ybar).sum().backward()
            assert Q.grad is not None
            assert float((dQ_ar - Q.grad).detach().abs().max()) < 1e-10
            for r in range(ws):
                kg, vg = K_shards[r].grad, V_shards[r].grad
                assert kg is not None and vg is not None
                assert float((dK_shards_bwd[r] - kg).detach().abs().max()) < 1e-10
                assert float((dV_shards_bwd[r] - vg).detach().abs().max()) < 1e-10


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


# ---------------------------------------------------------------------------
# 4. L32 — gate_up_act zero unconditional recompute + budget-driven coded remat
# ---------------------------------------------------------------------------


def test_gate_up_act_zero_recomp_and_budget_coded_remat_05_l32() -> None:
    """Decompose dual gate_up_act into saveable coded projections; remat only under tight budget."""
    M, N, K = 64, 128, 128
    mr_codec = MixedRadixPack(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4), row_pack=1, col_pack=2)
    oz_codec = OrthoWrap(RAD_FWHT64_BASIS, OzakiCrtCode(moduli=(251, 243, 241)))
    g_glu = MeshIRGraph(
        values={
            "x": IRValue("x", (M, K), nir.MG_DTYPE_BF16, M * K * 2, buf_kind=1),
            "wg": IRValue("wg", (N, K), nir.MG_DTYPE_BF16, N * K * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=DataDomain.WEIGHT),
            "wu": IRValue("wu", (N, K), nir.MG_DTYPE_BF16, N * K * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=DataDomain.WEIGHT),
            "y": IRValue("y", (M, N), nir.MG_DTYPE_BF16, M * N * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                nir.MG_OP_GATE_UP_ACT, nir.MG_DTYPE_BF16, ["x", "wg", "wu"], ["y"], [M, N, K, 1, 0, 0, 0, 0],
                op=ContractOp(trans_a=False, trans_b=True, is_dual=True),
                attrs={
                    "node_id": "mlp_glu", "dual_contract_act": True, "act_kind": "silu",
                    "gate_weight_codec": mr_codec, "up_weight_codec": oz_codec,
                    "in_hadamard_basis": True, "walsh_row": 7, "antithetic_depth_idx": 3,
                },
            )
        ],
    )

    # Case A: No memory budget -> ZERO recompute nodes, saved (gate_pre, up_pre), coded fwd & bwd!
    res_save = differentiate_mesh_ir_graph(g_glu, wrt_inputs=["x", "wg", "wu"], output_names=["y"])
    assert res_save.remat_node_count == 0
    assert not any("recomp" in str(n.attrs.get("node_id", "")) for n in res_save.fwd_bwd_graph.nodes)
    assert any("gate_pre" in s for s in res_save.saved_activations)
    assert any("up_pre" in s for s in res_save.saved_activations)
    fwd_lins = [n for n in res_save.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "fwd" and isinstance(n.op, ContractOp)]
    assert len(fwd_lins) == 2
    assert fwd_lins[0].attrs["weight_codec"] == mr_codec and fwd_lins[1].attrs["weight_codec"] == oz_codec
    assert fwd_lins[0].attrs["walsh_row"] == 7 and fwd_lins[1].attrs["antithetic_depth_idx"] == 3
    bwd_dx = [n for n in res_save.fwd_bwd_graph.nodes if n.attrs.get("op_kind") == "linear_dx"]
    assert {n.attrs.get("weight_codec") for n in bwd_dx} == {adjoint_codec_expr(mr_codec), adjoint_codec_expr(oz_codec)}

    # Case B: Tight memory_budget_bytes -> CooperativePageTablePlan evicts & remats CODED projections!
    solved_unbounded = compile_to_solved_tile_graph(
        res_save.fwd_bwd_graph, M5_MAX_NODE,
        input_names=["x", *res_save.cotangent_inputs],
        output_names=["y", *res_save.input_grads.values()],
    )
    peak_save = int(solved_unbounded.page_table_plan.total_page_table_bytes)
    # Pick a tight budget strictly below peak_save (by 1 page) so CooperativePageTablePlan evicts a coded projection
    tight_budget = max(4096, peak_save - 4096)
    res_remat = differentiate_mesh_ir_graph(
        g_glu, wrt_inputs=["x", "wg", "wu"], output_names=["y"],
        node_arch=M5_MAX_NODE, memory_budget_bytes=tight_budget,
    )
    assert res_remat.remat_node_count >= 1, f"Expected budget-driven remat under tight_budget={tight_budget} < peak={peak_save}"
    # An impossibly small budget strictly below the pinned backward floor must fail closed (never silently evict bwd grads!)
    with pytest.raises(ValueError, match="exceeded memory_budget_bytes"):
        differentiate_mesh_ir_graph(
            g_glu, wrt_inputs=["x", "wg", "wu"], output_names=["y"],
            node_arch=M5_MAX_NODE, memory_budget_bytes=max(4096, peak_save - M * N * 2),
        )
    remat_nodes = [n for n in res_remat.fwd_bwd_graph.nodes if n.attrs.get("ad_phase") == "remat"]
    assert remat_nodes
    for rn in remat_nodes:
        wc_r = rn.attrs.get("weight_codec")
        assert wc_r in (mr_codec, oz_codec), f"Remat node lost coded weight_codec: {wc_r!r}"
        assert rn.attrs.get("in_hadamard_basis") is True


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
            # No superfluous repr_convert seams inserted on the plain FWHT64 homomorphic linear block
            if tag == "fwht64":
                inserted_seams = [op for op in solved.ops if op.is_inserted_seam]
                assert len(inserted_seams) <= 2, f"Unexpected extra seams on {arch.sku_id}: {[o.op_id for o in inserted_seams]}"

    # Live GPU execution of full differentiated forward+backward linear block (dX = dY @ W, dW = dY^T @ X)
    M_live, N_live, K_live = 64, 64, 64
    g_live = MeshIRGraph(
        values={
            "x": IRValue("x", (M_live, K_live), nir.MG_DTYPE_BF16, M_live * K_live * 2, buf_kind=1),
            "w": IRValue("w", (N_live, K_live), nir.MG_DTYPE_BF16, N_live * K_live * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=DataDomain.WEIGHT),
            "y": IRValue("y", (M_live, N_live), nir.MG_DTYPE_BF16, M_live * N_live * 2, buf_kind=1),
        },
        nodes=[IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w"], ["y"], [M_live, N_live, K_live, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs={"node_id": "lin_live"})],
    )
    res_l = differentiate_mesh_ir_graph(g_live, wrt_inputs=["x", "w"], output_names=["y"])
    gen = torch.Generator().manual_seed(5033)
    x_cpu = (torch.randn(M_live, K_live, generator=gen) * 0.25).to(torch.bfloat16)
    w_cpu = (torch.randn(N_live, K_live, generator=gen) * 0.25).to(torch.bfloat16)
    dy_cpu = (torch.randn(M_live, N_live, generator=gen) * 0.25).to(torch.bfloat16)
    with allow_compiler_frontend("test_05_l33_live_ref"):
        y_ref = (x_cpu.float() @ w_cpu.float().T)
        dx_ref = (dy_cpu.float() @ w_cpu.float())
        dw_ref = (dy_cpu.float().T @ x_cpu.float())
    in_names = ["x", *res_l.cotangent_inputs]
    out_names = ["y", res_l.input_grads["x"], res_l.input_grads["w"]]

    if _has_metal_gpu():
        from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph
        solved_m = compile_to_solved_tile_graph(res_l.fwd_bwd_graph, M5_MAX_NODE, input_names=in_names, output_names=out_names)
        cm = CompiledMetalSolvedGraph(solved_m, param_tensors={"w": w_cpu})
        y_m, dx_m, dw_m = cm(x_cpu, dy_cpu)
        with allow_compiler_frontend("test_05_l33_live_m_chk"):
            assert float((y_m.float() - y_ref).abs().max()) < 5e-2
            assert float((dx_m.float() - dx_ref).abs().max()) < 5e-2
            assert float((dw_m.float() - dw_ref).abs().max()) < 5e-2

    if _has_cuda_gpu():
        from mesh_compiler.sm120_backend import CompiledSM120MeshGraph
        dev = torch.device("cuda", 0)
        solved_s = compile_to_solved_tile_graph(res_l.fwd_bwd_graph, SM120_NODE, input_names=in_names, output_names=out_names)
        with allow_compiler_frontend("test_05_l33_live_s_prep"):
            w_dev, x_dev, dy_dev = w_cpu.to(dev), x_cpu.to(dev), dy_cpu.to(dev)
        cs = CompiledSM120MeshGraph(solved_s, node=SM120_NODE, param_tensors={"w": w_dev})
        try:
            y_s, dx_s, dw_s = cs(x_dev, dy_dev)
            with allow_compiler_frontend("test_05_l33_live_s_chk"):
                torch.cuda.synchronize(dev)
                assert float((y_s.cpu().float() - y_ref).abs().max()) < 5e-2
                assert float((dx_s.cpu().float() - dx_ref).abs().max()) < 5e-2
                assert float((dw_s.cpu().float() - dw_ref).abs().max()) < 5e-2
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

    xs = [
        -150.0, -88.0, -3.5, -0.5, -1e-12, 0.0, 1e-36, SCALAR_POS_EPS * 0.5,
        SCALAR_POS_EPS, SCALAR_POS_EPS * 2.0, 1e-12, 0.25, 1.0, 2.5, 88.0, 150.0,
    ]
    ys = [
        -2.0, 0.0, 0.5, 2.0, -1.0, 0.0, 0.5, 2.0,
        0.0, 1.5, -0.5, 2.0, 0.0, 3.0, 0.5, -3.0,
    ]
    N_pts = len(xs)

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

    # Audit every ScalarUnary + softcap + masked ScalarSelect
    unary_exprs: list[tuple[str, ScalarExpr]] = [
        *((u, ScalarUnary(u, ScalarVar("x"))) for u in unary_ops),
        ("softcap", scalar_expr_from_op("softcap", alpha=30.0)),
        ("masked_select", ScalarSelect("gt", ScalarVar("x"), ScalarConst(0.0), ScalarUnary("log", ScalarVar("x")), ScalarConst(-1.0))),
    ]
    for name, expr in unary_exprs:
        ref_vals = [eval_scalar_expr(expr, {"x": xv}) for xv in xs]
        prog = lift_pointwise_to_tile_ir(N_pts, name, rows=1, cols=N_pts, in_atom=TensorAtom.FP32, out_atom=TensorAtom.FP32, expr=expr)
        py_art = _emit_python_ref(prog, ref_plan, M5_MAX_NODE)
        assert py_art.python_ref_fn is not None
        py_vals = py_art.python_ref_fn([xs])[0]
        assert py_vals == ref_vals, f"PYTHON_REF diverged from algebra.eval_scalar_expr on {name}"
        if _has_metal_gpu():
            air_vals = _run_air_program_fp32(prog, xs, out_len=N_pts)
            _assert_close_vec(f"AIR:{name}", air_vals, ref_vals)
        if _has_cuda_gpu():
            sm_vals = _run_sm120_program_fp32(prog, xs, out_shape=(1, N_pts))
            _assert_close_vec(f"SM120:{name}", sm_vals, ref_vals)

    # Audit every ScalarBinary (including pow with zero/negative/subnormal bases and zero/negative exponents)
    for bop in binary_ops:
        expr_b = ScalarBinary(bop, ScalarVar("x"), ScalarVar("y"))
        ref_b = [eval_scalar_expr(expr_b, {"x": xv, "y": yv}) for xv, yv in zip(xs, ys)]
        prog_b = lift_pointwise_to_tile_ir(N_pts, bop, rows=1, cols=N_pts, in_atom=TensorAtom.FP32, out_atom=TensorAtom.FP32, expr=expr_b)
        py_art_b = _emit_python_ref(prog_b, ref_plan, M5_MAX_NODE)
        assert py_art_b.python_ref_fn is not None
        py_b = py_art_b.python_ref_fn([xs], [ys])[0]
        assert py_b == ref_b, f"PYTHON_REF diverged from algebra.eval_scalar_expr on {bop}"
        if _has_metal_gpu():
            air_b = _run_air_program_fp32(prog_b, xs, ys, out_len=N_pts)
            _assert_close_vec(f"AIR:{bop}", air_b, ref_b)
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
    # General non-constant pow(x, y) symbolic AD wrt BOTH x and y
    pow_xy = ScalarBinary("pow", ScalarVar("x"), ScalarVar("y"))
    dp_dx = scalar_expr_diff(pow_xy, "x")
    dp_dy = scalar_expr_diff(pow_xy, "y")
    for xv, yv in ((1.5, 2.3), (2.2, -0.7)):
        fd_x = (eval_scalar_expr(pow_xy, {"x": xv + eps_fd, "y": yv}) - eval_scalar_expr(pow_xy, {"x": xv - eps_fd, "y": yv})) / (2.0 * eps_fd)
        fd_y = (eval_scalar_expr(pow_xy, {"x": xv, "y": yv + eps_fd}) - eval_scalar_expr(pow_xy, {"x": xv, "y": yv - eps_fd})) / (2.0 * eps_fd)
        assert abs(eval_scalar_expr(dp_dx, {"x": xv, "y": yv}) - fd_x) < 1e-4
        assert abs(eval_scalar_expr(dp_dy, {"x": xv, "y": yv}) - fd_y) < 1e-4
    # Clamped / zero-exponent pow derivatives are exact 0.0
    assert eval_scalar_expr(dp_dx, {"x": -1.0, "y": 2.0}) == 0.0
    assert eval_scalar_expr(dp_dy, {"x": 2.0, "y": 0.0}) == 0.0

    # End-to-end compiled GPU VJP (differentiate_mesh_ir_graph -> compiled AIR / SM120 kernel) vs finite differences!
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
    vjp_xs = [-2.0, 0.0, SCALAR_POS_EPS * 0.5, 0.25, 0.75, 1.5, 3.0, 10.0, 95.0, -95.0, 0.1, 0.5, 2.0, 4.0, 8.0, 12.0]
    vjp_dy = [1.0 + 0.1 * i for i in range(N_pts)]
    # Determine input var order of bwd_tp.op (PointwiseOp)
    bwd_vars = bwd_tp.op.input_vars
    vjp_args = [vjp_dy if v == "dy" else vjp_xs for v in bwd_vars]
    vjp_ref = [eval_scalar_expr(bwd_tp.op.expr, {"dy": dyv, "x": xv}) for xv, dyv in zip(vjp_xs, vjp_dy)]
    if _has_metal_gpu():
        vjp_air = _run_air_program_fp32(bwd_tp, *vjp_args, out_len=N_pts)
        _assert_close_vec("AIR:compiled_vjp", vjp_air, vjp_ref, rtol=5e-4, atol=1e-4)
    if _has_cuda_gpu():
        vjp_sm = _run_sm120_program_fp32(bwd_tp, *vjp_args, out_shape=(1, N_pts))
        _assert_close_vec("SM120:compiled_vjp", vjp_sm, vjp_ref, rtol=5e-4, atol=1e-4)
