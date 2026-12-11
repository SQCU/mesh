# SPDX-License-Identifier: Apache-2.0
"""Substantive tests for Checklist 03 Layer II codec morphisms (03 L17-L19, L24, L31-L32, L44)."""

from __future__ import annotations

import ctypes
import math
import struct
from typing import Any

import pytest
import torch

from mesh_compiler import air_emitter as ae
from mesh_compiler import codec_algebra as ca
from mesh_compiler import codec_optimizer as co
from mesh_compiler.abi_schema import MG_OP_LINEAR
from mesh_compiler.algebra import ContractOp
from mesh_compiler.codec_micro_ir import (
    QuantEncodeOp,
    codec_page_layout,
    emit_codec_air_ssa,
    emit_codec_cuda,
    lower_codec_expr,
)
from mesh_compiler.graph_lowering_dp import (
    PhysicalEdgeRepr,
    _codec_basis_and_gauge,
    _codec_leaf,
    _compute_edge_nbytes,
    _default_streams_for_codec,
    _is_zero_codec_expr,
    _iter_codec_leaves,
    compile_to_solved_tile_graph,
)
from mesh_compiler.hardware_model import M5_MAX_NODE, air_capability_for_node
from mesh_compiler.metal_solved_exec import MetalDevice
from mesh_compiler.numerics_ir import IRNode, IRValue, MeshIRGraph


class _SplitMix64:
    """Deterministic PRNG for replayable property-based codec tree generation."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def choice(self, seq: tuple[Any, ...]) -> Any:
        return seq[self.next_u64() % len(seq)]


def _run_air_codec_on_metal(
    expr: ca.CodecExpr,
    x64: torch.Tensor,
    *,
    coherent: bool = False,
    do_decode: bool = True,
    prefill_page: bytes | None = None,
    skip_fwht: bool = True,
    wire_page_mode: bool | None = None,
) -> tuple[bytes, Any, torch.Tensor | None]:
    """Compile and execute AIR64 codec encode/decode kernels on live Apple Silicon GPU."""
    cap = air_capability_for_node(M5_MAX_NODE)
    dev = MetalDevice.system_default()
    lay = codec_page_layout(expr)
    mb = ae.AirModuleBuilder(cap, module_name="test_codec_live_exec")

    def _add(kname: str, prog: Any, direction: str) -> str:
        bmap, bty = {}, {}
        lines = [f"define void @{kname}(i8 addrspace(1)* %page, float addrspace(1)* %io, i32 %lane) #0 {{", "entry:"]
        for nm, _dt, _bb, off, _al in lay.stream_specs:
            lines.append(f"  %sp_{nm} = getelementptr inbounds i8, i8 addrspace(1)* %page, i64 {off}")
            bmap[nm], bty[nm] = f"%sp_{nm}", "i8"
        lines.append(
            "  %l2 = shl nuw i32 %lane, 1\n  %l2_1 = or i32 %l2, 1\n"
            "  %l2_64 = zext i32 %l2 to i64\n  %l2_1_64 = zext i32 %l2_1 to i64\n"
            "  %p_a = getelementptr inbounds float, float addrspace(1)* %io, i64 %l2_64\n"
            "  %p_b = getelementptr inbounds float, float addrspace(1)* %io, i64 %l2_1_64"
        )
        if direction == "encode":
            lines.append("  %in_a = load float, float addrspace(1)* %p_a, align 4\n  %in_b = load float, float addrspace(1)* %p_b, align 4")
            ssa = emit_codec_air_ssa(prog, "c", coherent=coherent, lane_var="%lane", in_pair=("%in_a", "%in_b"), buf_map=bmap, buf_types=bty)
            lines.append(ssa)
        else:
            ssa = emit_codec_air_ssa(prog, "c", coherent=coherent, lane_var="%lane", buf_map=bmap, buf_types=bty)
            lines.append(ssa)
            lines.append("  store float %c_out_a, float addrspace(1)* %p_a, align 4\n  store float %c_out_b, float addrspace(1)* %p_b, align 4")
        lines.append("  ret void\n}")
        mb._specs.append(
            ae.AirKernelSpec(
                name=kname,
                kind="custom",
                max_wg_size=32,
                dyn_args=(("buf_rw", "u8", "page"), ("buf_rw", "float", "io"), ("gid_u1", "", "lane")),
            )
        )
        mb._bodies.append("\n".join(lines) + "\n")
        return ssa

    knames: list[str] = []
    if prefill_page is None:
        prog_e = lower_codec_expr(expr, direction="encode", skip_fwht=skip_fwht, wire_page_mode=True)
        ssa_e = _add("k_enc", prog_e, "encode")
        knames.append("k_enc")
        if coherent:
            assert "@air.store.system_coherent.volatile." in ssa_e
    if do_decode:
        eff_wpm = (prefill_page is None) if wire_page_mode is None else bool(wire_page_mode)
        prog_d = lower_codec_expr(expr, direction="decode", skip_fwht=skip_fwht, wire_page_mode=eff_wpm)
        ssa_d = _add("k_dec", prog_d, "decode")
        knames.append("k_dec")
        if coherent:
            assert "@air.load.system_coherent.volatile." in ssa_d

    mlib = ae.compile_air_metallib(mb.build_ir(), cap)
    pipes = dev.compile_metallib_pipelines(mlib, knames)
    lay_bytes = max((int(off) + int(bb) for _nm, _dt, bb, off, _al in lay.stream_specs), default=4096)
    page_sz = max(4096, lay_bytes, len(prefill_page) if prefill_page is not None else 0)
    b_page = dev.alloc_buffer(page_sz)
    b_page.copy_from_bytes(prefill_page if prefill_page is not None else (b"\x00" * page_sz), 0)
    b_in = dev.alloc_buffer(256)
    b_in.copy_from_bytes(struct.pack("<64f", *x64.to(torch.float32).tolist()), 0)
    try:
        if prefill_page is None:
            enc = dev.new_command_encoder()
            enc.set_pipeline(pipes["k_enc"])
            enc.set_buffer(b_page, 0, 0)
            enc.set_buffer(b_in, 0, 1)
            enc.dispatch((1, 1, 1), (32, 1, 1))
            enc.commit_async().wait()
        page_bytes = ctypes.string_at(b_page.ptr, page_sz)
        out_t: torch.Tensor | None = None
        if do_decode:
            b_out = dev.alloc_buffer(256)
            b_out.copy_from_bytes(b"\x00" * 256, 0)
            try:
                enc2 = dev.new_command_encoder()
                enc2.set_pipeline(pipes["k_dec"])
                enc2.set_buffer(b_page, 0, 0)
                enc2.set_buffer(b_out, 0, 1)
                enc2.dispatch((1, 1, 1), (32, 1, 1))
                enc2.commit_async().wait()
                out_t = torch.tensor(struct.unpack("<64f", ctypes.string_at(b_out.ptr, 256)), dtype=torch.float32)
            finally:
                b_out.close()
        return page_bytes, lay, out_t
    finally:
        b_page.close()
        b_in.close()
        for p in pipes.values():
            p.close()


def test_recursive_compositional_codec_traversal_03_l17() -> None:
    """Verify full structural traversal over all composite CodecExpr constructors, incl. RecurrentCarry.base."""
    deep = ca.KVCacheCodec(
        hot=ca.BlockSplitSum(
            (
                ca.BlockStratum(
                    "a",
                    32,
                    ca.ResidualCode(
                        ca.ATOM_INT4,
                        ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_INT8),
                    ),
                ),
                ca.BlockStratum(
                    "b",
                    32,
                    ca.SparseOutlierSplit(
                        bulk=ca.DiagonalGauge(ca.ATOM_FP4_E2M1, alpha=0.5, folded_into_norm=False),
                        outlier=ca.ATOM_WIRE_BF16,
                        k_outliers=2,
                        block_size=64,
                    ),
                ),
            )
        ),
        cold=ca.SubspaceSplitSum(
            rank_r=4,
            k_total=128,
            subspace=ca.ATOM_INT8,
            complement=ca.RecurrentCarryCodec(ca.ATOM_INT4, ca.ATOM_INT8),
        ),
    )
    leaves = _iter_codec_leaves(deep)
    assert len(leaves) == 7
    assert _codec_leaf(deep) == ca.ATOM_INT4

    # RecurrentCarryCodec with Hadamard + unfolded DiagonalGauge confined strictly to `base` must not lose them.
    rec_base_only = ca.RecurrentCarryCodec(
        base=ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.DiagonalGauge(ca.ATOM_INT4, alpha=0.5, folded_into_norm=False)),
        carry=ca.ATOM_INT4,
    )
    basis_r, is_had_r, unfolded_r = _codec_basis_and_gauge(rec_base_only)
    assert is_had_r and basis_r == ca.RAD_FWHT64_BASIS
    assert unfolded_r is True

    # _default_streams_for_codec must aggregate scale roles across ALL sibling leaves (not only the first leaf).
    sibling_scales = ca.BlockSplitSum(
        (
            ca.BlockStratum("hi", 32, ca.ATOM_WIRE_BF16),
            ca.BlockStratum("mid", 16, ca.ATOM_INT8),
            ca.BlockStratum("lo", 16, ca.ATOM_FP4_E2M1),
        )
    )
    s_roles = {s.role for s in _default_streams_for_codec(sibling_scales)}
    assert {"data", "row_scale", "blk64_scale"}.issubset(s_roles)

    all_zero = ca.BlockSplitSum(
        (
            ca.BlockStratum("z0", 32, ca.ResidualCode(ca.ATOM_ZERO, ca.ATOM_ZERO)),
            ca.BlockStratum("z1", 32, ca.ATOM_ZERO),
        )
    )
    mixed_zero = ca.BlockSplitSum(
        (
            ca.BlockStratum("z0", 32, ca.ATOM_ZERO),
            ca.BlockStratum("nz", 32, ca.ATOM_INT4),
        )
    )
    assert _is_zero_codec_expr(all_zero) is True
    assert _is_zero_codec_expr(mixed_zero) is False

    # Codex counterexample: ResidualCode(ATOM_ZERO, ATOM_INT8) must NOT yield is_zero=True or 0-byte allocation!
    res_zero_live = ca.ResidualCode(ca.ATOM_ZERO, ca.ATOM_INT8)
    assert _is_zero_codec_expr(res_zero_live) is False
    assert _codec_leaf(res_zero_live) == ca.ATOM_INT8
    st_rzl = PhysicalEdgeRepr.from_codec(res_zero_live)
    assert st_rzl.is_zero is False
    assert _compute_edge_nbytes(64, st_rzl) > 0

    # Cycle-safety check on malformed self-referential transform/composite graph.
    cyc_wrap = ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_INT8)
    object.__setattr__(cyc_wrap, "inner", cyc_wrap)
    assert ca.unwrap_codec_transforms(cyc_wrap).core is cyc_wrap
    assert _codec_leaf(cyc_wrap) is cyc_wrap
    assert _iter_codec_leaves(cyc_wrap) == ()
    assert _codec_basis_and_gauge(cyc_wrap)[1] is True

    # Codex counterexample: ResidualCode whose `base` cycles to itself and `residual=ATOM_INT8` must select INT8 (not BF16!).
    cyc_res = ca.ResidualCode(ca.ATOM_ZERO, ca.ATOM_INT8)
    object.__setattr__(cyc_res, "base", cyc_res)
    assert _codec_leaf(cyc_res) == ca.ATOM_INT8
    assert PhysicalEdgeRepr.from_codec(cyc_res).exec_codomain == "i8"


def test_multi_role_sideband_streams_no_collision_03_l18() -> None:
    """Verify row_scale, blk64_scale, and prefixed BufferSpec sidebands (incl. dual Ozaki rscale) never collide."""
    bs_expr = ca.BlockSplitSum(
        (
            ca.BlockStratum("hi", 32, ca.ATOM_INT8),
            ca.BlockStratum("lo", 32, ca.ATOM_FP4_E2M1),
        )
    )
    dual_scale_state = PhysicalEdgeRepr.from_codec(bs_expr, row_scaled=True, blk64_scaled=True)
    assert {"data", "row_scale", "blk64_scale"}.issubset({s.role for s in dual_scale_state.streams})

    def _compile_two_linear(pin_h: PhysicalEdgeRepr) -> Any:
        g = MeshIRGraph(
            values={
                "x": IRValue("x", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
                "w1": IRValue("w1", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
                "h": IRValue("h", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
                "w2": IRValue("w2", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
                "y": IRValue("y", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            },
            nodes=[
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w1"], outputs=["h"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin1"}, op=ContractOp()),
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["h", "w2"], outputs=["y"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin2"}, op=ContractOp()),
            ],
        )
        return compile_to_solved_tile_graph(g, M5_MAX_NODE, pinned_edge_states={"h": pin_h}, output_names=("y",))

    solved = _compile_two_linear(dual_scale_state)
    for ename in ("h__row_scale", "h__blk64_scale", "h__s0_scale", "h__s1_scale", "h__s1_gscale"):
        assert ename in solved.edges
    assert solved.edges["h__s1_gscale"].num_elems == 1
    cons_op = next(op for op in solved.ops if "h" in op.in_edges)
    sb_map = dict(dict(cons_op.attrs).get("act_sideband_edges", ()))
    assert sb_map["row_scale"] == "h__row_scale"
    assert sb_map["blk64_scale"] == "h__blk64_scale"
    assert sb_map["s0_scale"] == "h__s0_scale"
    assert sb_map["s1_scale"] == "h__s1_scale"
    assert sb_map["s1_gscale"] == "h__s1_gscale"

    # Prefixed child row_scale BufferSpecs (two Ozaki children in a ResidualCode) must both survive distinctly.
    dual_oz = ca.ResidualCode(
        ca.OzakiCrtCode(moduli=(251, 241), mantissa_bits=12),
        ca.OzakiCrtCode(moduli=(239, 233), mantissa_bits=12),
    )
    solved_oz = _compile_two_linear(PhysicalEdgeRepr.from_codec(dual_oz))
    assert "h__base_rscale" in solved_oz.edges
    assert "h__res_rscale" in solved_oz.edges
    cons_oz = next(op for op in solved_oz.ops if "h" in op.in_edges)
    sb_oz = dict(dict(cons_oz.attrs).get("act_sideband_edges", ()))
    assert sb_oz["base_rscale"] == "h__base_rscale"
    assert sb_oz["res_rscale"] == "h__res_rscale"

    # Codex counterexample: unsigned Ozaki child on a 128x32 edge must get exact row-based 128*1*3 = 384 floats (not ceil(4096/64)*3 = 192)!
    oz_u_child = ca.ResidualCode(
        ca.OzakiCrtCode(moduli=(251, 241), mantissa_bits=12, unsigned_intra_block=True, block_size=64),
        ca.ATOM_INT4,
    )
    g_128x32 = MeshIRGraph(
        values={
            "x": IRValue("x", (128, 32), 0, 128 * 32 * 2, buf_kind=1),
            "w1": IRValue("w1", (32, 32), 0, 32 * 32 * 2, buf_kind=0),
            "h": IRValue("h", (128, 32), 0, 128 * 32 * 2, buf_kind=1),
            "w2": IRValue("w2", (32, 32), 0, 32 * 32 * 2, buf_kind=0),
            "y": IRValue("y", (128, 32), 0, 128 * 32 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w1"], outputs=["h"], u=[128, 32, 32, 0, 0, 0, 0, 0], attrs={"node_id": "lin1"}, op=ContractOp()),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["h", "w2"], outputs=["y"], u=[128, 32, 32, 0, 0, 0, 0, 0], attrs={"node_id": "lin2"}, op=ContractOp()),
        ],
    )
    solved_128x32 = compile_to_solved_tile_graph(
        g_128x32, M5_MAX_NODE, pinned_edge_states={"h": PhysicalEdgeRepr.from_codec(oz_u_child)}, output_names=("y",)
    )
    assert solved_128x32.edges["h__base_rscale"].num_elems == 128 * 3

    # Verify Metal & SM120 named activation sideband lookup resolves child sideband edges (no positional fallthrough).
    from mesh_compiler.metal_solved_exec import _BufBinding, _DispatchContext
    from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

    fake_bufs = {e: _BufBinding(e, 0, 64) for e in solved_oz.edges}  # type: ignore[arg-type]
    mctx = _DispatchContext(
        solved=solved_oz,
        device=None,  # type: ignore[arg-type]
        edge_bindings=fake_bufs,
        scratch_bindings={},
        owned_extra_bufs=[],
        cleanup_fns=[],
        packed_weights={},
    )
    bound = mctx.bind_from_arg_schema(
        cons_oz,
        (("buf_r", "i8", "X"), ("buf_r", "f32", "base_rscale"), ("buf_r", "f32", "act_res_rscale"), ("buf_w", "bf16", "Y")),
    )
    assert [buf for _i, buf, _off in bound] == [cons_oz.in_edges[0], "h__base_rscale", "h__res_rscale", cons_oz.out_edges[0]]

    class _DummyKSrc:
        param_names = ("A", "SA_base", "SA_res", "O")
        param_ctypes = ("ptr", "ptr", "ptr", "ptr")
        ptr_bindings = (
            ("A", "in_edge", "0"),
            ("SA_base", "act_sideband", "base_rscale"),
            ("SA_res", "act_sideband", "res_rscale"),
            ("O", "out_edge", "0"),
        )

    sm_graph = object.__new__(CompiledSM120MeshGraph)
    sm_graph.packed_weights = {}
    slots_seen: dict[str, int] = {}
    slot_bytes_list: list[int] = [64, 64]

    def _ensure_slot(nm: str, **_kw: Any) -> int:
        if nm not in slots_seen:
            slots_seen[nm] = len(slot_bytes_list)
            slot_bytes_list.append(64)
        return slots_seen[nm]

    in_sp_b, out_sp_b = sm_graph._bind_stage_ptr_slots(_DummyKSrc(), cons_oz, [0], [1], [], _ensure_slot, slot_bytes_list)
    assert in_sp_b == [(0, 0), (slots_seen["h__base_rscale"], 1), (slots_seen["h__res_rscale"], 2)]
    assert out_sp_b == [(1, 3)]

    # Codex counterexample: SM120 emitter requests ("A_nv4_data", "act_sideband", "act_nv4_data") & ("A_nv4_scale", "act_sideband", "act_nv4_scale")!
    assert "h__s1_data" in solved.edges and "h__s1_scale" in solved.edges
    assert sb_map["act_nv4_data"] == "h__s1_data" and sb_map["act_nv4_scale"] == "h__s1_scale"

    class _Nv4KSrc:
        param_names = ("A", "SA", "A_nv4_data", "A_nv4_scale", "O")
        param_ctypes = ("ptr", "ptr", "ptr", "ptr", "ptr")
        ptr_bindings = (
            ("A", "in_edge", "0"),
            ("SA", "act_sideband", "row_scale"),
            ("A_nv4_data", "act_sideband", "act_nv4_data"),
            ("A_nv4_scale", "act_sideband", "act_nv4_scale"),
            ("O", "out_edge", "0"),
        )

    nv4_in, nv4_out = sm_graph._bind_stage_ptr_slots(_Nv4KSrc(), cons_op, [0], [1], [], _ensure_slot, slot_bytes_list)
    assert nv4_in == [(0, 0), (slots_seen["h__row_scale"], 1), (slots_seen["h__s1_data"], 2), (slots_seen["h__s1_scale"], 3)]
    assert nv4_out == [(1, 4)]

    # Fail-closed: requesting act_nv4_scale when no NVFP4 stratum exists must NOT misbind row_scale!
    from mesh_compiler.sm120_backend import UnsupportedMeshIROpError

    with pytest.raises(UnsupportedMeshIROpError, match="act_nv4_data|act_nv4_scale"):
        sm_graph._bind_stage_ptr_slots(_Nv4KSrc(), cons_oz, [0], [1], [], _ensure_slot, slot_bytes_list)


def test_compute_edge_nbytes_matches_page_offsets_and_unpacked_floor_03_l19() -> None:
    """Verify _compute_edge_nbytes covers every codec_page_layout (off + rem_blks*bb) AND unpacked codomain floor."""
    # Direct Codex counterexample: 64 INT8 elements -> page layout puts scale at offset 3840 (extent 3844).
    lay_i8 = codec_page_layout(ca.ATOM_INT8)
    sc_off = lay_i8.stream_map()["scale"][2]
    sc_bb = lay_i8.stream_map()["scale"][1]
    assert sc_off == 3840 and sc_bb == 4
    alloc_i8_64 = _compute_edge_nbytes(64, PhysicalEdgeRepr.from_codec(ca.ATOM_INT8))
    assert alloc_i8_64 >= sc_off + sc_bb
    assert alloc_i8_64 == 4096

    # Unpacked i8 execution codomain floor: ATOM_INT6 (6-bit packed) executed as unpacked i8 must allocate >= n bytes.
    st_i6_i8 = PhysicalEdgeRepr.from_codec(ca.ATOM_INT6, row_scaled=True)
    assert st_i6_i8.is_i8
    assert _compute_edge_nbytes(64 * 2048, st_i6_i8) >= 64 * 2048

    # Codex counterexample: ResidualCode(ATOM_FP32, ATOM_INT4) at 64 elements must NOT early-return 256 bytes!
    for mmse_flag, exp_min in ((False, 4036), (True, 3800)):
        fp32_res = ca.ResidualCode(ca.ATOM_FP32, ca.ATOM_INT4, mmse_gauge=mmse_flag)
        lay_fp32_res = codec_page_layout(fp32_res)
        if mmse_flag:
            assert "mmse_gain" in lay_fp32_res.stream_map()
        max_fp32_res = max(off + bb for _nm, _dt, bb, off, _al in lay_fp32_res.stream_specs)
        assert max_fp32_res >= exp_min
        assert _compute_edge_nbytes(64, PhysicalEdgeRepr.from_codec(fp32_res)) >= max_fp32_res

    # Codex counterexample #2: unfolded DiagonalGauge(ATOM_FP32) at 1 element must cover 256B dg_data (not return 4B)!
    dg_fp32 = ca.DiagonalGauge(ca.ATOM_FP32, alpha=0.5, folded_into_norm=False)
    lay_dg_fp32 = codec_page_layout(dg_fp32)
    max_dg_fp32 = max(off + bb for _nm, _dt, bb, off, _al in lay_dg_fp32.stream_specs)
    assert max_dg_fp32 >= 256
    assert _compute_edge_nbytes(1, PhysicalEdgeRepr.from_codec(dg_fp32)) >= max_dg_fp32

    # For every composite codec and block count, verify allocation covers the exact maximum addressed byte in wire paging.
    codecs = (
        ca.ATOM_INT8,
        ca.ATOM_INT6,
        ca.ATOM_INT4,
        ca.ATOM_FP4_E2M1,
        ca.ATOM_FP8_E4M3,
        ca.BlockSplitSum((ca.BlockStratum("a", 32, ca.ATOM_INT8), ca.BlockStratum("b", 32, ca.ATOM_INT4))),
        ca.BlockSplitSum((ca.BlockStratum("a", 16, ca.ATOM_WIRE_BF16), ca.BlockStratum("b", 48, ca.ATOM_FP4_E2M1))),
        ca.ResidualCode(ca.ATOM_INT4, ca.ATOM_INT4),
        ca.ResidualCode(ca.ATOM_FP32, ca.ATOM_INT4),
        ca.SparseOutlierSplit(bulk=ca.ATOM_INT4, outlier=ca.ATOM_WIRE_BF16, k_outliers=2, block_size=64),
        ca.StreamLutCode(bits_per_index=2, stages=2, codebook_codomain="int8"),
    )
    for n_elems in (64, 256, 4096):
        n_blks = max(1, (n_elems + 63) // 64)
        for expr in codecs:
            lay = codec_page_layout(expr)
            st = PhysicalEdgeRepr.from_codec(expr)
            alloc = _compute_edge_nbytes(n_elems, st)
            full_p, rem = divmod(n_blks, lay.blocks_per_page)
            max_addr = full_p * lay.page_bytes + (
                max(off + rem * bb for _nm, _dt, bb, off, _al in lay.stream_specs) if rem > 0 else 0
            )
            assert alloc >= max_addr, f"{expr.label()} n={n_elems}: alloc={alloc} < max_addr={max_addr}"


def test_ozaki_crt_forward_encode_live_gpu_real_and_complex_03_l24() -> None:
    """Execute real unsigned (asymmetric data) & complex phase_bits=2 Ozaki CRT encode on live M5 Max GPU."""
    torch.manual_seed(24)
    # Asymmetric distribution with large positive outlier so mean != (min + max) / 2.
    x_asym = torch.randn(64, dtype=torch.float32) * 0.5 + 3.0
    x_asym[0] = 12.0

    # 1. Real unsigned intra-block mode: GPU residues & 3-plane metadata must match pack_ozaki_iii_2d bit-for-bit.
    oz_u = ca.OzakiCrtCode(moduli=(251, 241, 239), mantissa_bits=16, unsigned_intra_block=True)
    prog_u = lower_codec_expr(oz_u, direction="encode", skip_fwht=True, wire_page_mode=True)
    assert len(prog_u.ops) == 1 and isinstance(prog_u.ops[0], QuantEncodeOp)
    assert all(not sp.read_only for sp in prog_u.outputs)
    cu_u = emit_codec_cuda(prog_u, "oz_u_enc")
    assert "% 251" in cu_u and "rscale[2]" in cu_u and "warp_reduce_min" not in cu_u  # uses block mean, not min/max

    pb_u, lay_u, _ = _run_air_codec_on_metal(oz_u, x_asym, coherent=True, do_decode=False)
    _, host_sl_u, host_sc_u = co.pack_ozaki_iii_2d(x_asym.reshape(1, 64), oz_u)
    sm_u = lay_u.stream_map()
    gpu_sl_u = torch.tensor(list(struct.unpack("<192b", pb_u[sm_u["data"][2] : sm_u["data"][2] + 192])), dtype=torch.int8).reshape(3, 1, 64)
    gpu_sc_u = torch.tensor(struct.unpack("<3f", pb_u[sm_u["rscale"][2] : sm_u["rscale"][2] + 12]), dtype=torch.float32)
    assert torch.allclose(gpu_sc_u, host_sc_u, rtol=1e-4, atol=1e-4)
    assert int((gpu_sl_u.int() - host_sl_u.int()).abs().max()) == 0

    # 2. Complex cyclotomic phase_bits=2 mode: GPU must write ALL 4 NTT residue slices matching pack_ozaki_iii_2d!
    oz_c = ca.OzakiCrtCode(moduli=(241, 233), mantissa_bits=12, phase_bits=2, is_complex=True, unsigned_intra_block=False)
    prog_c = lower_codec_expr(oz_c, direction="encode", skip_fwht=True, wire_page_mode=True)
    assert len(prog_c.ops) == 1 and isinstance(prog_c.ops[0], QuantEncodeOp)
    assert prog_c.ops[0].ozaki_is_complex is True
    cu_c = emit_codec_cuda(prog_c, "oz_c_enc")
    assert "% 241" in cu_c and "% 233" in cu_c and "__shfl_sync" in cu_c

    pb_c, lay_c, _ = _run_air_codec_on_metal(oz_c, x_asym, coherent=True, do_decode=False)
    _, host_sl_c, host_sc_c = co.pack_ozaki_iii_2d(x_asym.reshape(1, 64), oz_c)
    sm_c = lay_c.stream_map()
    gpu_sl_c = torch.tensor(list(struct.unpack("<128b", pb_c[sm_c["data"][2] : sm_c["data"][2] + 128])), dtype=torch.int8).reshape(4, 1, 32)
    gpu_sc_c = torch.tensor(struct.unpack("<1f", pb_c[sm_c["rscale"][2] : sm_c["rscale"][2] + 4]), dtype=torch.float32)
    assert torch.allclose(gpu_sc_c, host_sc_c, rtol=1e-4, atol=1e-4)
    assert int((gpu_sl_c.int() - host_sl_c.int()).abs().max()) == 0

    # 3. Codex counterexample: real unsigned Ozaki with block_size=32 on 64 elems -> 2 sub-blocks, 6 scale floats!
    oz_u32 = ca.OzakiCrtCode(moduli=(251, 241), mantissa_bits=12, unsigned_intra_block=True, block_size=32)
    x_2blk = x_asym.clone()
    x_2blk[32:] = x_2blk[32:] * 4.0 - 10.0  # distinct mean & scale across the two 32-elem sub-blocks
    for coh in (False, True):
        pb_u32, lay_u32, _ = _run_air_codec_on_metal(oz_u32, x_2blk, coherent=coh, do_decode=False)
        _, host_sl_u32, host_sc_u32 = co.pack_ozaki_iii_2d(x_2blk.reshape(1, 64), oz_u32)
        sm_u32 = lay_u32.stream_map()
        gpu_sl_u32 = torch.tensor(list(struct.unpack("<128b", pb_u32[sm_u32["data"][2] : sm_u32["data"][2] + 128])), dtype=torch.int8).reshape(2, 1, 64)
        gpu_sc_u32 = torch.tensor(struct.unpack("<6f", pb_u32[sm_u32["rscale"][2] : sm_u32["rscale"][2] + 24]), dtype=torch.float32)
        assert torch.allclose(gpu_sc_u32, host_sc_u32, rtol=1e-4, atol=1e-4)
        assert int((gpu_sl_u32.int() - host_sl_u32.int()).abs().max()) == 0

    # 4. Codex counterexample: coherent AIR complex Ozaki in a 6-real-lane stratum (k_eff=3, ODD!) must NOT overwrite slice 0 byte 2!
    oz_c_odd = ca.BlockSplitSum(
        (
            ca.BlockStratum("oz", 6, ca.OzakiCrtCode(moduli=(241, 233), mantissa_bits=12, phase_bits=2, is_complex=True, unsigned_intra_block=False)),
            ca.BlockStratum("rest", 58, ca.ATOM_INT8),
        )
    )
    pb_co, lay_co, _ = _run_air_codec_on_metal(oz_c_odd, x_asym, coherent=True, do_decode=False)
    _, host_sl_co, host_sc_co = co.pack_ozaki_iii_2d(x_asym[:6].reshape(1, 6), oz_c_odd.strata[0].codec)  # type: ignore[arg-type]
    sm_co = lay_co.stream_map()
    gpu_sl_co = torch.tensor(list(struct.unpack("<12b", pb_co[sm_co["s0_data"][2] : sm_co["s0_data"][2] + 12])), dtype=torch.int8).reshape(4, 1, 3)
    gpu_sc_co = torch.tensor(struct.unpack("<1f", pb_co[sm_co["s0_rscale"][2] : sm_co["s0_rscale"][2] + 4]), dtype=torch.float32)
    assert torch.allclose(gpu_sc_co, host_sc_co, rtol=1e-4, atol=1e-4)
    assert int((gpu_sl_co.int() - host_sl_co.int()).abs().max()) == 0

    # 5. Codex counterexample: 5-real-element complex phase_bits=2 Ozaki stratum (not divisible by active_cp=2) preserves 5th element!
    oz_c_5 = ca.BlockSplitSum(
        (
            ca.BlockStratum("oz", 5, ca.OzakiCrtCode(moduli=(241, 233), mantissa_bits=12, phase_bits=2, is_complex=True, unsigned_intra_block=False)),
            ca.BlockStratum("rest", 59, ca.ATOM_INT8),
        )
    )
    x_5 = x_asym.clone()
    x_5[4] = -7.5  # strong signal in the 5th element (index 4) so dropping it causes huge diff
    pb_c5, lay_c5, _ = _run_air_codec_on_metal(oz_c_5, x_5, coherent=True, do_decode=False)
    _, host_sl_c5, host_sc_c5 = co.pack_ozaki_iii_2d(x_5[:5].reshape(1, 5), oz_c_5.strata[0].codec)  # type: ignore[arg-type]
    sm_c5 = lay_c5.stream_map()
    assert sm_c5["s0_data"][1] == 12  # k_eff=3 * active_cp=2 * 2 moduli = 12 bytes
    gpu_sl_c5 = torch.tensor(list(struct.unpack("<12b", pb_c5[sm_c5["s0_data"][2] : sm_c5["s0_data"][2] + 12])), dtype=torch.int8).reshape(4, 1, 3)
    gpu_sc_c5 = torch.tensor(struct.unpack("<1f", pb_c5[sm_c5["s0_rscale"][2] : sm_c5["s0_rscale"][2] + 4]), dtype=torch.float32)
    assert torch.allclose(gpu_sc_c5, host_sc_c5, rtol=1e-4, atol=1e-4)
    assert int((gpu_sl_c5.int() - host_sl_c5.int()).abs().max()) == 0
    # Recursive host BlockSplitSum packer must ALSO match direct pack_ozaki_iii_2d and live GPU with 0 max diff!
    rec_streams_c5: dict[str, torch.Tensor] = {}
    co._pack_streams_recursive(x_5.reshape(1, 64), oz_c_5, "", rec_streams_c5, absorb_fwht64=True)
    assert int((rec_streams_c5["s0_data"].reshape(4, 1, 3).int() - host_sl_c5.int()).abs().max()) == 0
    assert torch.allclose(rec_streams_c5["s0_rscale"].reshape(1), host_sc_c5, rtol=1e-4, atol=1e-4)

    # Codex counterexample: unfolded DiagonalGauge wrapping compact 5-lane Ozaki stratum must emit s0_diag, s0_dg_data, s0_dg_rscale!
    oz_dg_5 = ca.BlockSplitSum(
        (
            ca.BlockStratum("oz", 5, ca.DiagonalGauge(ca.OzakiCrtCode(moduli=(241, 233), mantissa_bits=12, phase_bits=2, is_complex=True, unsigned_intra_block=False), alpha=0.5, folded_into_norm=False)),
            ca.BlockStratum("rest", 59, ca.ATOM_INT8),
        )
    )
    dg_streams_c5: dict[str, torch.Tensor] = {}
    co._pack_streams_recursive(x_5.reshape(1, 64), oz_dg_5, "", dg_streams_c5, absorb_fwht64=True)
    dec_dg_5 = lower_codec_expr(oz_dg_5, direction="decode", skip_fwht=True)
    enc_dg_5 = lower_codec_expr(oz_dg_5, direction="encode", skip_fwht=True)
    assert {"s0_diag", "s0_dg_data", "s0_dg_rscale"}.issubset(dg_streams_c5.keys())
    assert int(dg_streams_c5["s0_dg_data"].numel()) == 12
    assert int(dg_streams_c5["s0_diag"].numel()) == 64
    assert {sp.name for sp in dec_dg_5.inputs if sp.name.startswith("s0_")} == {"s0_diag", "s0_dg_data", "s0_dg_rscale"}
    assert {sp.name for sp in enc_dg_5.outputs if sp.name.startswith("s0_")} == {"s0_dg_data", "s0_dg_rscale"}


def test_block_split_sum_compact_packing_and_live_gpu_roundtrip_03_l31() -> None:
    """Verify BlockSplitSum compact packing, CUDA byte-pointer safety, odd/partial offsets, and live GPU execution."""
    torch.manual_seed(31)
    w_intra = torch.randn(16, 64, dtype=torch.float32)
    x64 = torch.randn(64, dtype=torch.float32) * 0.5 + 2.0

    # 1. Host compaction + exact stream size match + CUDA byte-cast safety (no uint32_t* byte indexing OOB).
    host_cases = (
        ("i8_i4", ca.BlockSplitSum((ca.BlockStratum("a", 32, ca.ATOM_INT8), ca.BlockStratum("b", 32, ca.ATOM_INT4))), 6.50),
        ("bf16_fp4", ca.BlockSplitSum((ca.BlockStratum("a", 16, ca.ATOM_WIRE_BF16), ca.BlockStratum("b", 48, ca.ATOM_FP4_E2M1))), 7.95),
        ("i8_i6_i4", ca.BlockSplitSum((ca.BlockStratum("a", 16, ca.ATOM_INT8), ca.BlockStratum("b", 16, ca.ATOM_INT6), ca.BlockStratum("c", 32, ca.ATOM_INT4))), 6.25),
        ("fp8_fp4", ca.BlockSplitSum((ca.BlockStratum("a", 32, ca.ATOM_FP8_E4M3), ca.BlockStratum("b", 32, ca.ATOM_FP4_E2M1))), 6.95),
    )
    for tag, expr, max_bpe in host_cases:
        assert ca.resolve_k_axis_block_split_strata(expr, 64) is None
        w_hat, pbytes = co.dequant_packed_codec_expr(w_intra, expr)
        assert (pbytes * 8.0) / float(w_intra.numel()) <= max_bpe
        assert torch.isfinite(w_hat).all()
        assert float((w_intra - w_hat).pow(2).mean()) < 0.05 * float(w_intra.pow(2).mean())

        _, offs = co.pack_codec_streams_for_micro_ir(w_intra, expr)
        sz_by_nm = {nm: sz for nm, _off, sz in offs}
        n_blocks = (w_intra.shape[0] * w_intra.shape[1]) // 64
        dec_prog = lower_codec_expr(expr, direction="decode", skip_fwht=False)
        for sp in dec_prog.inputs:
            if sp.is_scalar or sp.role == "global_scale":
                continue
            assert sz_by_nm[sp.name] == n_blocks * sp.block_bytes

        cu_dec = emit_codec_cuda(dec_prog, f"cu_dec_{tag}")
        if "i6" in tag:
            assert "reinterpret_cast<const uint8_t*>" in cu_dec

    # 2. Live M5 Max GPU encode -> decode roundtrip for aligned, ODD offsets, and Codex's (lo=4, w=1) INT6 edge case!
    gpu_cases = (
        ("odd_int6_nvfp4", ca.BlockSplitSum((ca.BlockStratum("a", 1, ca.ATOM_INT8), ca.BlockStratum("b", 19, ca.ATOM_INT6), ca.BlockStratum("c", 44, ca.ATOM_FP4_E2M1)))),
        ("tiny_int6_lo4_w1", ca.BlockSplitSum((ca.BlockStratum("a", 4, ca.ATOM_INT8), ca.BlockStratum("b", 1, ca.ATOM_INT6), ca.BlockStratum("c", 59, ca.ATOM_FP8_E4M3)))),
        ("i8_i6_i4", ca.BlockSplitSum((ca.BlockStratum("a", 16, ca.ATOM_INT8), ca.BlockStratum("b", 16, ca.ATOM_INT6), ca.BlockStratum("c", 32, ca.ATOM_INT4)))),
    )
    for tag, expr in gpu_cases:
        for coh in (False, True):
            _, _, dec_t = _run_air_codec_on_metal(expr, x64, coherent=coh, do_decode=True)
            assert dec_t is not None and torch.isfinite(dec_t).all()
            rel_err = float((dec_t - x64).pow(2).mean().sqrt() / x64.pow(2).mean().sqrt())
            assert rel_err < 0.12, f"{tag} coh={coh} rel_err={rel_err}"

    # 3. Host-packed -> Live GPU decode ABI parity: feed host-packed compact bytes into live Metal decoder kernel!
    expr_parity = ca.BlockSplitSum((ca.BlockStratum("a", 16, ca.ATOM_INT8), ca.BlockStratum("b", 16, ca.ATOM_INT6), ca.BlockStratum("c", 32, ca.ATOM_INT4)))
    w_1x64 = x64.reshape(1, 64)
    w_hat_host, _ = co.dequant_packed_codec_expr(w_1x64, expr_parity)
    streams_host: dict[str, torch.Tensor] = {}
    co._pack_streams_recursive(w_1x64, expr_parity, "", streams_host, absorb_fwht64=True)
    lay_p = codec_page_layout(expr_parity)
    page_buf = bytearray(4096)
    for nm, _dt, _bb, off, _al in lay_p.stream_specs:
        raw = bytes(streams_host[nm].contiguous().view(torch.uint8).reshape(-1).tolist())
        page_buf[off : off + len(raw)] = raw
    _, _, dec_from_host = _run_air_codec_on_metal(expr_parity, x64, coherent=False, do_decode=True, prefill_page=bytes(page_buf))
    assert dec_from_host is not None
    assert torch.allclose(dec_from_host, w_hat_host.reshape(64), rtol=1e-3, atol=1e-3)

    # 4. Codex counterexample: odd lo=1 NVFP4 with 100x scale jump across lane 8 (elem 16 in sub-block 0, elem 17 in sub-block 1)!
    x_jump = torch.ones(64, dtype=torch.float32) * 0.05
    x_jump[0] = 0.25
    x_jump[1:17] = torch.linspace(0.02, 0.08, 16)
    x_jump[17:33] = torch.linspace(2.0, 6.0, 16)  # 100x larger scale starting at global elem 17 (lane 8, b)!
    expr_odd_nv = ca.BlockSplitSum(
        (
            ca.BlockStratum("a", 1, ca.ATOM_INT8),
            ca.BlockStratum("b", 32, ca.ATOM_FP4_E2M1),
            ca.BlockStratum("c", 31, ca.ATOM_INT8),
        )
    )
    for coh in (False, True):
        _, _, dec_jump = _run_air_codec_on_metal(expr_odd_nv, x_jump, coherent=coh, do_decode=True)
        assert dec_jump is not None and torch.isfinite(dec_jump).all()
        # Global elem 16 (end of sub-block 0, ~0.08) and elem 17 (start of sub-block 1, 2.0) MUST both decode accurately!
        assert abs(float(dec_jump[16]) - float(x_jump[16])) < 0.03, f"elem 16 wrong: got {float(dec_jump[16])}, expected {float(x_jump[16])}"
        assert abs(float(dec_jump[17]) - float(x_jump[17])) < 0.35, f"elem 17 wrong: got {float(dec_jump[17])}, expected {float(x_jump[17])}"

    # 5. Codex counterexample: 32-wide inner-FWHT stratum host-packed -> live GPU decode parity (GPU must run 32-pt FWHT, not 64-pt)!
    expr_ifw32 = ca.BlockSplitSum(
        (
            ca.BlockStratum("a", 32, ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_INT8)),
            ca.BlockStratum("b", 32, ca.ATOM_INT4),
        )
    )
    w_hat_ifw32, _ = co.dequant_packed_codec_expr(w_1x64, expr_ifw32)
    streams_ifw32: dict[str, torch.Tensor] = {}
    co._pack_streams_recursive(w_1x64, expr_ifw32, "", streams_ifw32, absorb_fwht64=True)
    lay_ifw32 = codec_page_layout(expr_ifw32)
    pb_ifw32 = bytearray(4096)
    for nm, _dt, _bb, off, _al in lay_ifw32.stream_specs:
        raw = bytes(streams_ifw32[nm].contiguous().view(torch.uint8).reshape(-1).tolist())
        pb_ifw32[off : off + len(raw)] = raw
    _, _, dec_ifw32 = _run_air_codec_on_metal(expr_ifw32, x64, coherent=False, do_decode=True, prefill_page=bytes(pb_ifw32), skip_fwht=False)
    assert dec_ifw32 is not None
    assert torch.allclose(dec_ifw32, w_hat_ifw32.reshape(64), rtol=1e-3, atol=1e-3)

    # Non-power-of-two inner Hadamard OrthoWrap must raise ValueError instead of silently dropping the transform.
    bad_ifw = ca.BlockSplitSum((ca.BlockStratum("a", 20, ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_INT8)), ca.BlockStratum("b", 44, ca.ATOM_INT4)))
    with pytest.raises(ValueError, match="power-of-two"):
        co.dequant_packed_codec_expr(w_intra, bad_ifw)
    with pytest.raises(ValueError, match="power-of-two"):
        lower_codec_expr(bad_ifw, direction="decode", skip_fwht=False)

    # 6. Codex counterexample: 32-wide MixedRadixPack(col_pack=2) child on 16x64 must respect row_pack_stride=2!
    mr_child = ca.BlockSplitSum(
        (
            ca.BlockStratum("a", 32, ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=2, base_a=1, base_w=5, q_a_max=127, q_w_max=2, k_window=64)),
            ca.BlockStratum("b", 32, ca.ATOM_INT4),
        )
    )
    w_hat_mr, pb_mr = co.dequant_packed_codec_expr(w_intra, mr_child)
    assert torch.isfinite(w_hat_mr).all() and pb_mr > 0

    # 7. Codex counterexample: 6-wide phase-2 complex Ozaki child + 58-wide INT4 on 16x64 must reconstruct (16, 64) AND match encode/decode block_bytes!
    cplx_oz_child = ca.BlockSplitSum(
        (
            ca.BlockStratum("oz", 6, ca.OzakiCrtCode(moduli=(241, 233), mantissa_bits=12, phase_bits=2, is_complex=True, unsigned_intra_block=False)),
            ca.BlockStratum("lo", 58, ca.ATOM_INT4),
        )
    )
    w_hat_coz, pb_coz = co.dequant_packed_codec_expr(w_intra, cplx_oz_child)
    assert tuple(w_hat_coz.shape) == (16, 64) and torch.isfinite(w_hat_coz).all() and pb_coz > 0
    enc_coz = lower_codec_expr(cplx_oz_child, direction="encode", skip_fwht=True)
    dec_coz = lower_codec_expr(cplx_oz_child, direction="decode", skip_fwht=True)
    enc_bb_coz = {sp.name: sp.block_bytes for sp in enc_coz.outputs}
    dec_bb_coz = {sp.name: sp.block_bytes for sp in dec_coz.inputs}
    assert enc_bb_coz["s0_data"] == dec_bb_coz["s0_data"] == 12
    assert enc_bb_coz["s0_rscale"] == dec_bb_coz["s0_rscale"] == 4


def test_pbt_abi_rate_invariant_across_compositional_trees_03_l32() -> None:
    """Property-based ABI-rate invariant across K=64 (intra-block), K=128, K=256 & inner-OrthoWrap strata."""
    rng = _SplitMix64(0xC0DEC032)
    torch.manual_seed(32)

    # Codex's explicit counterexample: two 32-wide inner-FWHT INT8 strata at K=64 must NOT inflate to 16.5 bpe!
    inner_fwht_bs = ca.BlockSplitSum(
        (
            ca.BlockStratum("a", 32, ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_INT8)),
            ca.BlockStratum("b", 32, ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_INT8)),
        )
    )
    w64 = torch.randn(16, 64, dtype=torch.float32)
    w_hat_ifw, pbytes_ifw = co.dequant_packed_codec_expr(w64, inner_fwht_bs)
    actual_ifw_bpe = (pbytes_ifw * 8.0) / float(w64.numel())
    assert actual_ifw_bpe <= ca.effective_bpe(inner_fwht_bs) + 0.50, f"inner-FWHT bloat: {actual_ifw_bpe:.2f} bpe"
    assert float((w64 - w_hat_ifw).pow(2).mean()) < 0.01 * float(w64.pow(2).mean())

    # Codex's explicit counterexample #2: N=16, K=128 with 30/34 split between 12-modulus signed Ozaki and INT4!
    oz12_int4_30_34 = ca.BlockSplitSum(
        (
            ca.BlockStratum("oz", 30, ca.OzakiCrtCode(moduli=(251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191), mantissa_bits=16, unsigned_intra_block=False)),
            ca.BlockStratum("lo", 34, ca.ATOM_INT4),
        )
    )
    assert ca.resolve_k_axis_block_split_strata(oz12_int4_30_34, 128) is None  # rate-delta guard rejects 64/64 rounding!
    w128_oz = torch.randn(16, 128, dtype=torch.float32)
    _, pb_oz_split = co.dequant_packed_codec_expr(w128_oz, oz12_int4_30_34)
    assert (pb_oz_split * 8.0) / float(w128_oz.numel()) <= ca.effective_bpe(oz12_int4_30_34) + 1.5

    # Codex's explicit counterexample #3: sixteen 4-wide INT4 strata on 16x64 (each stratum pays its own 2B FP16 scale -> 8.0 bpe exact)!
    sixteen_i4 = ca.BlockSplitSum(tuple(ca.BlockStratum(f"s{j}", 4, ca.ATOM_INT4) for j in range(16)))
    _, pb_16i4 = co.dequant_packed_codec_expr(w64, sixteen_i4)
    assert math.isclose((pb_16i4 * 8.0) / float(w64.numel()), 8.0, abs_tol=1e-6)
    assert math.isclose(ca.effective_bpe(sixteen_i4), 8.0, abs_tol=1e-6)

    # Codex's explicit counterexample #4: sixteen 4-wide phase-2 two-modulus Ozaki strata on 16x64 (8B payload + 4B rscale per stratum -> 24.0 bpe exact)!
    oz2_cplx = ca.OzakiCrtCode(moduli=(241, 233), mantissa_bits=12, phase_bits=2, is_complex=True, unsigned_intra_block=False)
    sixteen_oz = ca.BlockSplitSum(tuple(ca.BlockStratum(f"s{j}", 4, oz2_cplx) for j in range(16)))
    _, pb_16oz = co.dequant_packed_codec_expr(w64, sixteen_oz)
    assert math.isclose((pb_16oz * 8.0) / float(w64.numel()), 24.0, abs_tol=1e-6)
    assert math.isclose(ca.effective_bpe(sixteen_oz), 24.0, abs_tol=1e-6)

    leaf_pool: tuple[ca.CodecExpr, ...] = (
        ca.ATOM_INT8,
        ca.ATOM_INT6,
        ca.ATOM_INT4,
        ca.ATOM_INT4_ASYM,
        ca.ATOM_FP4_E2M1,
        ca.ATOM_FP8_E4M3,
        ca.ATOM_WIRE_BF16,
        ca.StreamLutCode(bits_per_index=2, stages=1, codebook_codomain="int8"),
        ca.StreamLutCode(bits_per_index=4, stages=1, codebook_codomain="int8"),
        ca.OzakiCrtCode(moduli=(251, 241), mantissa_bits=12, unsigned_intra_block=False),
        ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=2, base_a=1, base_w=5, q_a_max=127, q_w_max=2, k_window=64),
    )
    splits_pool: tuple[tuple[int, ...], ...] = (
        (32, 32), (16, 48), (48, 16), (16, 16, 32), (12, 52), (20, 44), (30, 34), (1, 19, 44),
        (16, 16, 16, 16), (8,) * 8, (4,) * 16,
    )

    for k_dim in (64, 128, 256):
        w = torch.randn(16, k_dim, dtype=torch.float32)
        n_elems = int(w.numel())
        generated: list[ca.CodecExpr] = [
            ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=2, base_a=1, base_w=5, q_a_max=127, q_w_max=2, k_window=64),
            ca.MixedRadixPack(ca.ATOM_INT8, row_pack=2, col_pack=2, base_a=5, base_w=5, q_a_max=2, q_w_max=2, k_window=64),
            ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=3, base_a=1, base_w=3, q_a_max=127, q_w_max=1, k_window=64, unsigned_intra_block=True),
            ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=2, base_a=1, base_w=7, q_a_max=127, q_w_max=3, k_window=64, carry_free_mma=False, lane_radices=(7, 7), hw_w_bits=8),
            ca.OzakiCrtCode(moduli=(251, 241), mantissa_bits=12, unsigned_intra_block=False),
            ca.OzakiCrtCode(moduli=(251, 241, 239), mantissa_bits=16, unsigned_intra_block=True),
            ca.OzakiCrtCode(moduli=(241, 233), mantissa_bits=12, phase_bits=2, is_complex=True, unsigned_intra_block=False),
        ]
        for idx in range(20):
            kind = idx % 5
            if kind == 0:
                ws = rng.choice(splits_pool)
                expr: ca.CodecExpr = ca.BlockSplitSum(tuple(ca.BlockStratum(f"s{j}", width, rng.choice(leaf_pool)) for j, width in enumerate(ws)))
            elif kind == 1:
                expr = ca.ResidualCode(rng.choice((ca.ATOM_INT4, ca.ATOM_FP4_E2M1, ca.ATOM_INT6)), rng.choice((ca.ATOM_INT4, ca.ATOM_INT8, ca.ATOM_FP4_E2M1)))
            elif kind == 2:
                expr = ca.SparseOutlierSplit(
                    bulk=rng.choice((ca.ATOM_INT4, ca.ATOM_FP4_E2M1, ca.ATOM_INT6, ca.StreamLutCode(bits_per_index=2, stages=1, codebook_codomain="int8"))),
                    outlier=rng.choice((ca.ATOM_WIRE_BF16, ca.ATOM_FP8_E4M3, ca.ATOM_INT8)),
                    k_outliers=int(rng.choice((1, 2, 4))),
                    block_size=64,
                )
            elif kind == 3:
                expr = ca.BlockSplitSum(
                    (
                        ca.BlockStratum("h0", 32, ca.OrthoWrap(ca.RAD_FWHT64_BASIS, rng.choice((ca.ATOM_INT8, ca.ATOM_INT4, ca.ATOM_INT6)))),
                        ca.BlockStratum("h1", 32, rng.choice(leaf_pool)),
                    )
                )
            else:
                expr = ca.OrthoWrap(
                    ca.RAD_FWHT64_BASIS,
                    ca.BlockSplitSum(tuple(ca.BlockStratum(f"s{j}", width, rng.choice(leaf_pool)) for j, width in enumerate(rng.choice(((32, 32), (16, 48)))))),
                )
            generated.append(expr)

        for expr in generated:
            _w_hat, packed_bytes = co.dequant_packed_codec_expr(w, expr)
            model_bytes_per_elem = ca.effective_bpe(expr) / 8.0
            actual_bytes_per_elem = float(packed_bytes) / float(n_elems)
            # Bounded per-stratum scale header + row/global scalar slack (<= 0.19 B/elem at K=64; strictly rejects 2x bloat).
            alignment_slack = 0.19 + (64.0 / float(n_elems))
            assert actual_bytes_per_elem <= model_bytes_per_elem + alignment_slack, (
                f"ABI-rate violation at K={k_dim} for {expr.label()}: actual={actual_bytes_per_elem * 8:.3f} bpe "
                f"> model={model_bytes_per_elem * 8:.3f} bpe (+{alignment_slack * 8:.3f} slack)"
            )


def test_exact_discrete_pareto_non_convex_counterexample_03_l44(monkeypatch: pytest.MonkeyPatch) -> None:
    """Counterexample {(1,10), (2,6), (3,0)} with cap (bytes <= 2, KL <= 6) must select (2,6)."""
    c0 = co.LayerCodecCandidate(ca.ATOM_INT4, 4.0, 1.0, 20.0, 10.0, 1.0, 0.0, 1.0, "rtn")
    c1 = co.LayerCodecCandidate(ca.ATOM_INT6, 6.0, 2.0, 28.0, 6.0, 1.0, 0.0, 2.0, "rtn")
    c2 = co.LayerCodecCandidate(ca.ATOM_INT8, 8.0, 3.0, 40.0, 0.0, 1.0, 0.0, 3.0, "rtn")

    # 1. Exact discrete Pareto frontier retains non-convex point (2, 6).
    hull = co._layer_pareto_hull([c0, c1, c2], resource_fn=lambda x: x.total_bytes)
    assert [(c.total_bytes, c.weighted_kl) for c in hull] == [(1.0, 10.0), (2.0, 6.0), (3.0, 0.0)]

    # 2. Exact MCKP DP selects (2, 6) under tight cap (bytes <= 2, KL <= 6).
    dp_res = co._solve_mckp_exact_dp([hull], byte_cap=2.0, max_total_kl=6.0)
    assert dp_res is not None
    idxs, tot_bytes, tot_kl = dp_res
    assert idxs == [1]
    assert math.isclose(tot_bytes, 2.0, abs_tol=1e-9)
    assert math.isclose(tot_kl, 6.0, abs_tol=1e-9)

    # 3. End-to-end optimize_network_codecs selects (2, 6) rather than raising NoFeasiblePlanError.
    monkeypatch.setattr(co, "_build_layer_frontier", lambda *args, **kwargs: hull)
    spec = co.LayerCodecSpec(name="non_convex_layer", layer_idx=0, m=1, n=1, k=4)
    plan = co.optimize_network_codecs(
        [spec],
        target=M5_MAX_NODE,
        max_avg_bpe=None,
        max_total_bytes=2.0,
        max_total_kl=6.0,
    )
    assert plan.feasible is True
    assert len(plan.assignments) == 1
    assert plan.assignments[0].expr == ca.ATOM_INT6
    assert math.isclose(plan.total_weight_bytes, 2.0, abs_tol=1e-9)
    assert math.isclose(plan.total_weighted_kl, 6.0, abs_tol=1e-9)


def test_waterfilling_breakpoint_table_runtime_gpu_dispatch_03_l20() -> None:
    """Lower WaterfillingBreakpointTable into SCOPE_EXECUTION_BACKEND and execute live AIR64 dispatch on M5 Max GPU."""
    from mesh_compiler.codec_micro_ir import emit_waterfilling_dispatch_cuda, pack_waterfilling_breakpoint_table
    from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph
    from mesh_compiler.solver_ledger import SCOPE_EXECUTION_BACKEND

    g = MeshIRGraph(
        values={
            "x": IRValue("x", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            "w1": IRValue("w1", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
            "y": IRValue("y", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w1"], outputs=["y"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin1"}, op=ContractOp()),
        ],
    )
    solved = compile_to_solved_tile_graph(g, M5_MAX_NODE, output_names=("y",))
    # Verify promoted from SCOPE_VERIFICATION -> SCOPE_EXECUTION_BACKEND!
    prop = solved.solver_ledger.get_property("activation_breakpoint_table", "graph")
    assert prop is not None and prop.consumer_scope == SCOPE_EXECUTION_BACKEND
    table = prop.value
    assert len(table.breakpoints) >= 2
    packed = pack_waterfilling_breakpoint_table(table)
    assert len(packed) == 16 + 12 * len(table.breakpoints)

    # Verify CUDA emitter for SM120 includes fused switch + per-codec page encoder helpers.
    cu_wf = emit_waterfilling_dispatch_cuda(table)
    assert "__shfl_xor_sync" in cu_wf and "switch (sel)" in cu_wf and "sm120_waterfill_dispatch_enc_c" in cu_wf

    # Compile through CompiledMetalSolvedGraph (discharging SCOPE_EXECUTION_BACKEND receipt) and run fused live GPU select+encode!
    w1_t = torch.randn(128, 128, dtype=torch.bfloat16) * 0.05
    compiled = CompiledMetalSolvedGraph(solved, param_tensors={"w1": w1_t}, node_arch=M5_MAX_NODE)
    try:
        assert compiled.activation_breakpoint_table is table
        # Construct 4 blocks spanning the full breakpoint ladder (quiet -> low -> mid -> extreme outlier).
        finite_his = [float(bp.lam_hi) for bp in table.breakpoints if math.isfinite(float(bp.lam_hi)) and float(bp.lam_hi) > 0.0]
        lam_lo = finite_his[0] if finite_his else 0.01
        lam_hi_top = finite_his[-2] if len(finite_his) >= 2 else (finite_his[-1] if finite_his else 100.0)
        x_blk = torch.zeros(4, 64, dtype=torch.float32)
        x_blk[0] = torch.linspace(-1.0, 1.0, 64) * math.sqrt(max(1e-6, lam_lo * 0.25) / 21.33)
        x_blk[1] = torch.linspace(-1.0, 1.0, 64) * math.sqrt(max(1e-4, lam_lo * 2.0) / 21.33)
        x_blk[2] = torch.linspace(-1.0, 1.0, 64) * math.sqrt(max(1e-2, lam_lo * 50.0) / 21.33)
        x_blk[3] = torch.linspace(-1.0, 1.0, 64) * math.sqrt(max(1.0, lam_hi_top * 4.0) / 21.33)
        gpu_cids, gpu_e, gpu_pages = compiled.run_online_waterfilling(x_blk, lam_scale=1.0)
        host_e = x_blk.pow(2).sum(dim=-1)
        assert torch.allclose(gpu_e, host_e, rtol=1e-3, atol=1e-5)
        expected_cids = torch.tensor([table._select_bp(float(e)).codec_idx for e in host_e.tolist()], dtype=torch.int32)
        assert torch.equal(gpu_cids, expected_cids), f"GPU waterfill cids {gpu_cids.tolist()} != host {expected_cids.tolist()}"
        assert int(gpu_cids[0]) != int(gpu_cids[3])  # quiet vs heavy outlier block select distinct codecs!
        bp_by_cid = {int(bp.codec_idx): bp for bp in table.breakpoints}
        assert bp_by_cid[int(gpu_cids[3])].unit_distortion < bp_by_cid[int(gpu_cids[0])].unit_distortion
        # Decode each GPU-encoded page on live M5 Max GPU using its GPU-selected codec and verify EXACT parity with dedicated encode+decode!
        rel_errs: list[float] = []
        for bi in range(4):
            sel_codec = bp_by_cid[int(gpu_cids[bi])].codec
            blk_page = gpu_pages[bi * 4096 : (bi + 1) * 4096]
            _, _, dec_b = _run_air_codec_on_metal(sel_codec, x_blk[bi], coherent=False, do_decode=True, prefill_page=blk_page, wire_page_mode=True)
            _, _, ref_dec_b = _run_air_codec_on_metal(sel_codec, x_blk[bi], coherent=False, do_decode=True)
            assert dec_b is not None and ref_dec_b is not None and torch.isfinite(dec_b).all()
            assert torch.allclose(dec_b, ref_dec_b, rtol=1e-5, atol=1e-5), f"Waterfill block {bi} codec={sel_codec.label()} mismatch vs dedicated encoder"
            rel_errs.append(float((dec_b - x_blk[bi]).pow(2).mean().sqrt() / x_blk[bi].pow(2).mean().sqrt().clamp_min(1e-6)))
        assert rel_errs[3] < 1e-3, f"High-energy outlier block expected high-precision encoding, got rel_err={rel_errs[3]}"
        # Codex catch #1: custom page_bytes stride MUST re-emit kernel with matching stride (and reject too-small strides!).
        cids_2k, e_2k, pages_2k = compiled.run_online_waterfilling(x_blk, lam_scale=1.0, page_bytes=2048)
        assert torch.equal(cids_2k, gpu_cids) and torch.allclose(e_2k, gpu_e, rtol=1e-4, atol=1e-5)
        assert len(pages_2k) == 4 * 2048
        with pytest.raises(ValueError, match="smaller than largest breakpoint"):
            compiled.run_online_waterfilling(x_blk, lam_scale=1.0, page_bytes=16)
        # Codex catch #2: MixedRadixPack(carry_free_mma=False) unsigned dense encode/decode matches canonical ABI (no shifted-digit corruption!).
        mr_dense = ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=5, base_a=1, base_w=3, q_a_max=127, q_w_max=1, k_window=64, carry_free_mma=False, lane_radices=(3, 3, 3, 3, 3), hw_w_bits=8)
        x_tern = torch.tensor([-1.0, 0.0, 1.0, 0.0] * 16, dtype=torch.float32) * 0.75
        _pg_mr, _lay_mr, dec_mr = _run_air_codec_on_metal(mr_dense, x_tern, coherent=False, do_decode=True)
        assert dec_mr is not None
        assert torch.allclose(dec_mr, x_tern, rtol=1e-2, atol=1e-2), f"Unsigned dense MixedRadixPack roundtrip drifted: max_err={(dec_mr - x_tern).abs().max().item()}"
        # Codex catch #3: canonical bv<=5 least-squares scale fit matches dequant_packed_codec_expr on Gaussian inputs!
        from mesh_compiler.codec_optimizer import dequant_packed_codec_expr
        x_gauss = torch.linspace(-2.5, 2.5, 64, dtype=torch.float32)
        _pg_g, _lay_g, dec_g = _run_air_codec_on_metal(mr_dense, x_gauss, coherent=False, do_decode=True)
        ref_g, _ = dequant_packed_codec_expr(x_gauss.unsqueeze(0), mr_dense, absorb_fwht64=False)
        assert dec_g is not None and torch.allclose(dec_g, ref_g.squeeze(0), rtol=2e-2, atol=2e-2)
        # Codex catch #4: AIR radix_pack with row_var also emits canonical bv<=5 least-squares fit (not absmax)!
        from mesh_compiler.codec_micro_ir import emit_codec_air_ssa
        ssa_rv = emit_codec_air_ssa(lower_codec_expr(mr_dense, direction="encode"), "rv", row_var="%row")
        assert "@air.fast_rsqrt.f32" in ssa_rv and "_scls" in ssa_rv
    finally:
        compiled.close()


def test_jacobian_depth_allocation_and_operand_tuple_dp_03_l36() -> None:
    """Verify Jacobian-weighted depth allocation & solve_operand_tuple_dp wiring (no uniform 1/N or None moments)."""
    from mesh_compiler.basis_gauge_types import ErrorBudget, WitnessTier
    from mesh_compiler.graph_lowering_dp import (
        _compute_jacobian_contract_allocations,
        _infer_specs_for_graph,
        _weight_codec_candidates_for_node,
    )

    ch_e = [100.0] * 64 + [0.1] * 64  # strongly bimodal 1000:1 channel energy spectrum
    tm_w = ca.TensorMoments(raw_bulk_peak_to_rms2=(6.0, 3.0, 2.0, 1.5), is_measured=True)
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            "w1": IRValue("w1", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
            "h": IRValue("h", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            "w2": IRValue("w2", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
            "y": IRValue("y", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w1"], outputs=["h"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin1", "layer_idx": 0}, op=ContractOp()),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["h", "w2"], outputs=["y"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lm_head", "layer_idx": 1}, op=ContractOp()),
        ],
        metadata={
            "empirical_sensitivities": {"lin1": 1.0, "lm_head": 10.0},
            "channel_energies": {"w1": ch_e, "w2": ch_e},
            "weight_moments": {"w1": tm_w, "w2": tm_w},
        },
    )
    budget = ErrorBudget(max_total_kl=0.08, max_rel_rmse=0.10, min_witness_tier=WitnessTier.RATE_DISTORTION, temperature=0.7)
    specs = _infer_specs_for_graph(g)
    sens, rmse_caps, kl_caps, _seeds = _compute_jacobian_contract_allocations(
        specs, g, M5_MAX_NODE, error_budget=budget, edge_codec_constraints=None,
    )
    # High-sensitivity lm_head MUST receive strictly tighter RMSE & KL caps than lin1 (never uniform 1/2)!
    assert sens[1] > sens[0]
    assert rmse_caps[1] < rmse_caps[0]
    assert kl_caps[1] < kl_caps[0]
    assert math.isclose(rmse_caps[0] + rmse_caps[1], budget.max_rel_rmse, rel_tol=1e-6)

    w_cands, act_cands = _weight_codec_candidates_for_node(
        specs[0], g, M5_MAX_NODE, error_budget=budget, edge_codec_constraints=None, n_contracts=2,
        op_rmse_cap=rmse_caps[0], op_kl_cap=kl_caps[0],
    )
    assert len(w_cands) >= 2 and len(act_cands) >= 1
    # Verify the final option loop uses Jacobian rmse_caps[0] (NOT uniform max_rel_rmse/2):
    # a low-sensitivity layer can choose a codec whose RMSE lies strictly between max_rel_rmse/2 and rmse_caps[0]!
    from mesh_compiler.graph_lowering_dp import solve_graph_lowering_plan
    tight_budget = ErrorBudget(max_total_kl=0.05, max_rel_rmse=0.08, min_witness_tier=WitnessTier.RATE_DISTORTION, temperature=0.7)
    _s2, rc2, _kc2, _sd2 = _compute_jacobian_contract_allocations(specs, g, M5_MAX_NODE, error_budget=tight_budget, edge_codec_constraints=None)
    assert rc2[0] > tight_budget.max_rel_rmse / 2.0 > rc2[1]
    plan_jac = solve_graph_lowering_plan(
        g, M5_MAX_NODE, error_budget=tight_budget, output_names=("y",),
        edge_codec_constraints={"w1": (ca.ATOM_INT4, ca.ATOM_WIRE_BF16), "w2": (ca.ATOM_INT4, ca.ATOM_WIRE_BF16)},
    )
    assert "lin1" in plan_jac.choices and "lm_head" in plan_jac.choices
    # Codex catch: singleton weight constraint MUST still enforce error_budget on free activation candidates!
    plan_sing = solve_graph_lowering_plan(
        g, M5_MAX_NODE, error_budget=ErrorBudget(max_total_kl=1e-5, max_rel_rmse=1e-4, min_witness_tier=WitnessTier.RATE_DISTORTION, temperature=1.0),
        output_names=("y",),
        edge_codec_constraints={"w1": (ca.ATOM_WIRE_BF16,), "w2": (ca.ATOM_WIRE_BF16,)},
    )
    assert plan_sing.choices["lin1"].input_state.is_bf16 and plan_sing.choices["lm_head"].input_state.is_bf16
    # Codex catch: WitnessTier.EXACT + singleton INT4 + tight max_rel_rmse=1e-6 MUST reject even with singleton activation candidate!
    from mesh_compiler.graph_lowering_dp import STD_BF16_STATE as _STD_BF16_L36
    for cand_opt in (None, (_STD_BF16_L36,)):
        with pytest.raises(ValueError, match="No feasible lowering option"):
            solve_graph_lowering_plan(
                g, M5_MAX_NODE, candidate_states=cand_opt,
                error_budget=ErrorBudget(max_total_kl=1e-6, max_rel_rmse=1e-6, min_witness_tier=WitnessTier.EXACT, temperature=1.0),
                output_names=("y",),
                edge_codec_constraints={"w1": (ca.ATOM_INT4,), "w2": (ca.ATOM_INT4,)},
            )
    # End-to-end compilation under Jacobian budget succeeds cleanly.
    solved = compile_to_solved_tile_graph(g, M5_MAX_NODE, error_budget=budget, output_names=("y",))
    assert solved.error_certificate.is_within_budget(budget)


def test_dynamic_activation_candidates_blocksplit_and_mixed_radix_03_l37() -> None:
    """Verify solve_graph_lowering_plan dynamically introduces K-aligned BlockSplitSum & MixedRadixPack activation states."""
    from mesh_compiler.graph_lowering_dp import (
        _infer_specs_for_graph,
        _node_legal_input_states,
        _spec_with_weight_codec,
        default_candidate_states_for_node,
        solve_graph_lowering_plan,
    )

    bs_w = ca.BlockSplitSum((ca.BlockStratum("hi", 64, ca.ATOM_WIRE_BF16), ca.BlockStratum("lo", 64, ca.ATOM_INT6)))
    mr_w = ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=2, base_a=1, base_w=5, q_a_max=127, q_w_max=2, k_window=64, carry_free_mma=False, lane_radices=(5, 5), hw_w_bits=8)
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            "w1": IRValue("w1", (128, 128), 0, 128 * 128 * 2, buf_kind=0, codec_expr=bs_w),
            "h": IRValue("h", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            "w2": IRValue("w2", (128, 128), 0, 128 * 128 * 2, buf_kind=0, codec_expr=mr_w),
            "y": IRValue("y", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w1"], outputs=["h"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin_bs"}, op=ContractOp()),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["h", "w2"], outputs=["y"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin_mr"}, op=ContractOp()),
        ],
    )
    # Build aligned BlockSplitSum & MixedRadixPack activation states (absent from static default_candidate_states_for_node).
    static_cands = default_candidate_states_for_node(M5_MAX_NODE)
    bs_act_st = PhysicalEdgeRepr.from_codec(ca.BlockSplitSum((ca.BlockStratum("hi", 64, ca.ATOM_WIRE_BF16), ca.BlockStratum("lo", 64, ca.ATOM_INT6))))
    mr_act_st = PhysicalEdgeRepr.from_codec(mr_w, row_scaled=True)
    assert bs_act_st not in static_cands and mr_act_st not in static_cands

    specs = _infer_specs_for_graph(g)
    sp_bs = _spec_with_weight_codec(specs[0], bs_w, M5_MAX_NODE)
    sp_mr = _spec_with_weight_codec(specs[1], mr_w, M5_MAX_NODE)
    feas_bs = _node_legal_input_states(sp_bs, (*static_cands, bs_act_st), M5_MAX_NODE)
    feas_mr = _node_legal_input_states(sp_mr, (*static_cands, mr_act_st), M5_MAX_NODE)
    assert bs_act_st in feas_bs
    assert mr_act_st in feas_mr

    # Codex catches: opposite K-block perm_indices BlockSplitSum & mismatched MixedRadixPack MUST be rejected!
    bs_bad_perm = PhysicalEdgeRepr.from_codec(
        ca.BlockSplitSum((ca.BlockStratum("hi", 64, ca.ATOM_WIRE_BF16), ca.BlockStratum("lo", 64, ca.ATOM_INT6)), perm_indices=(1, 0))
    )
    mr_bad_pack = PhysicalEdgeRepr.from_codec(
        ca.MixedRadixPack(ca.ATOM_INT8, row_pack=2, col_pack=2, base_a=5, base_w=5, q_a_max=2, q_w_max=2, k_window=64),
        row_scaled=True,
    )
    assert bs_bad_perm not in _node_legal_input_states(sp_bs, (*static_cands, bs_bad_perm), M5_MAX_NODE)
    assert mr_bad_pack not in _node_legal_input_states(sp_mr, (*static_cands, mr_bad_pack), M5_MAX_NODE)
    # Codex catch: spoofed physical radix_pack=(2,5) / q_max=2 with matching embedded codec_expr MUST be rejected!
    mr_spoofed_phys = PhysicalEdgeRepr.from_codec(mr_w, row_scaled=True, radix_pack=(2, 5), q_max=2)
    assert mr_spoofed_phys not in _node_legal_input_states(sp_mr, (*static_cands, mr_spoofed_phys), M5_MAX_NODE)
    # Codex catch: BF16 physical stream with q_max=2 and embedded MixedRadixPack MUST be rejected (no non-i8 bypass)!
    from dataclasses import replace as _dc_replace
    from mesh_compiler.graph_lowering_dp import STD_BF16_STATE
    mr_spoofed_bf16 = _dc_replace(mr_act_st, streams=(_dc_replace(STD_BF16_STATE.data_stream, q_max=2),))
    assert mr_spoofed_bf16 not in _node_legal_input_states(sp_mr, (*static_cands, mr_spoofed_bf16), M5_MAX_NODE)
    # Codex catch: i8 physical stream with q_max=31 MUST NOT match q_a_max=127!
    mr_spoofed_q31 = PhysicalEdgeRepr.from_codec(mr_w, row_scaled=True, q_max=31)
    assert mr_spoofed_q31 not in _node_legal_input_states(sp_mr, (*static_cands, mr_spoofed_q31), M5_MAX_NODE)

    # Full Viterbi DP accepts pinned dynamic BlockSplitSum input end-to-end (proving it competes on the frontier!).
    plan = solve_graph_lowering_plan(g, M5_MAX_NODE, pinned_edge_states={"x": bs_act_st}, output_names=("y",))
    assert plan.choices["lin_bs"].input_state == bs_act_st
    assert "lin_mr" in plan.choices


def test_error_certificate_antithetic_quadrature_and_calibrated_kl_03_l38() -> None:
    """Verify ErrorCertificate l1 vs l2 antithetic Walsh quadrature and calibrated temperature/Hessian KL."""
    from mesh_compiler.basis_gauge_types import ErrorCertificate, WitnessTier
    from mesh_compiler.graph_lowering_dp import _aggregate_error_certificate

    # 1. Disjoint antithetic Walsh rows automatically compose in l2 quadrature (sqrt(0.03^2 + 0.04^2) = 0.05).
    c_w0 = ErrorCertificate(kl_divergence=0.01, rel_rmse_bound=0.03, witness_tier=WitnessTier.RATE_DISTORTION, sources=("l0",), walsh_rows=(0,))
    c_w1 = ErrorCertificate(kl_divergence=0.02, rel_rmse_bound=0.04, witness_tier=WitnessTier.RATE_DISTORTION, sources=("l1",), walsh_rows=(1,))
    c_indep = c_w0.compose(c_w1)
    assert math.isclose(c_indep.rel_rmse_bound, 0.05, abs_tol=1e-12)
    assert c_indep.walsh_rows == (0, 1)

    # 2. Same Walsh row or unrotated/empty Walsh rows compose in correlated worst-case l1 sum (0.03 + 0.04 = 0.07).
    c_w0b = ErrorCertificate(kl_divergence=0.02, rel_rmse_bound=0.04, witness_tier=WitnessTier.RATE_DISTORTION, sources=("l1",), walsh_rows=(0,))
    assert math.isclose(c_w0.compose(c_w0b).rel_rmse_bound, 0.07, abs_tol=1e-12)
    c_id0 = ErrorCertificate(kl_divergence=0.01, rel_rmse_bound=0.03, witness_tier=WitnessTier.RATE_DISTORTION, sources=("id0",))
    c_id1 = ErrorCertificate(kl_divergence=0.02, rel_rmse_bound=0.04, witness_tier=WitnessTier.RATE_DISTORTION, sources=("id1",))
    assert math.isclose(c_id0.compose(c_id1).rel_rmse_bound, 0.07, abs_tol=1e-12)
    assert math.isclose(c_id0.compose(c_id1, independent=True).rel_rmse_bound, 0.05, abs_tol=1e-12)

    # 2b. Codex associativity counterexample: unrotated U=1, Walsh row A=0 (1), Walsh row B=1 (1):
    # BOTH (U ∘ A) ∘ B and U ∘ (A ∘ B) MUST equal 1 + sqrt(2) = 2.41421356... (strict monoid associativity!).
    c_u = ErrorCertificate(0.1, 1.0, WitnessTier.RATE_DISTORTION, sources=("U",))
    c_a = ErrorCertificate(0.2, 1.0, WitnessTier.RATE_DISTORTION, sources=("A",), walsh_rows=(0,))
    c_b = ErrorCertificate(0.3, 1.0, WitnessTier.RATE_DISTORTION, sources=("B",), walsh_rows=(1,))
    lhs_assoc = c_u.compose(c_a).compose(c_b)
    rhs_assoc = c_u.compose(c_a.compose(c_b))
    assert lhs_assoc == rhs_assoc
    assert c_a.compose(c_b) == c_b.compose(c_a)
    assert math.isclose(lhs_assoc.rel_rmse_bound, 1.0 + math.sqrt(2.0), abs_tol=1e-12)
    # Codex catch: strict full-dataclass associativity & commutativity across ALL modes (None, False, True) & Walsh rows!
    from itertools import permutations as _perms
    for row_cfg in (((), (), ()), ((1,), (2,), (2,))):
        leaves_c = [ErrorCertificate(v, v, WitnessTier.RATE_DISTORTION, walsh_rows=r) for v, r in zip((0.1, 0.2, 0.3), row_cfg)]
        for indep_mode in (None, False, True):
            vals_c = {
                res for pa, pb, pc in _perms(leaves_c)
                for res in (
                    pa.compose(pb, independent=indep_mode).compose(pc, independent=indep_mode),
                    pa.compose(pb.compose(pc, independent=indep_mode), independent=indep_mode),
                )
            }
            assert len(vals_c) == 1, f"Non-associative/non-commutative compose for rows={row_cfg}, mode={indep_mode}: {vals_c}"

    # Unrecognized Rademacher sign mask must NOT fabricate a Walsh row ID (conservatively stays correlated).
    from mesh_compiler.graph_lowering_dp import _extract_walsh_rows_for_codec
    weird_basis = ca.OrthoBasis(kind=ca.OrthoKind.RADEMACHER_FWHT, axis=-1, block_size=64, rad_sign_mask=0x123456789ABCDEF1)
    assert _extract_walsh_rows_for_codec(ca.OrthoWrap(weird_basis, ca.ATOM_INT4)) == ()

    # 3. Calibrated temperature/Hessian KL strictly depends on T and H (not raw kl_divergence == mse).
    kl_t1 = ca.calibrate_kl_from_mse(0.01, temperature=1.0, hessian_trace=1.0)
    kl_t05 = ca.calibrate_kl_from_mse(0.01, temperature=0.5, hessian_trace=1.0)
    kl_h5 = ca.calibrate_kl_from_mse(0.01, temperature=1.0, hessian_trace=5.0)
    assert math.isclose(kl_t1, 0.005, abs_tol=1e-12)
    assert math.isclose(kl_t05, 4.0 * kl_t1, rel_tol=1e-9)
    assert math.isclose(kl_h5, 5.0 * kl_t1, rel_tol=1e-9)

    # 4. Graph-level _aggregate_error_certificate gives strictly smaller RMSE for distinct antithetic Walsh rows than same row!
    def _compile_pair(b0: ca.OrthoBasis, b1: ca.OrthoBasis) -> Any:
        g = MeshIRGraph(
            values={
                "x": IRValue("x", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
                "w1": IRValue("w1", (128, 128), 0, 128 * 128 * 2, buf_kind=0, codec_expr=ca.OrthoWrap(b0, ca.ATOM_INT4)),
                "h": IRValue("h", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
                "w2": IRValue("w2", (128, 128), 0, 128 * 128 * 2, buf_kind=0, codec_expr=ca.OrthoWrap(b1, ca.ATOM_INT4)),
                "y": IRValue("y", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            },
            nodes=[
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w1"], outputs=["h"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "l0"}, op=ContractOp()),
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["h", "w2"], outputs=["y"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "l1"}, op=ContractOp()),
            ],
        )
        return compile_to_solved_tile_graph(g, M5_MAX_NODE, output_names=("y",))

    s_same = _compile_pair(ca.antithetic_fwht64_basis(0), ca.antithetic_fwht64_basis(0))
    s_anti = _compile_pair(ca.antithetic_fwht64_basis(0), ca.antithetic_fwht64_basis(1))
    c_same = _aggregate_error_certificate(s_same.ops, s_same.edges, temperature=1.0)
    c_anti = _aggregate_error_certificate(s_anti.ops, s_anti.edges, temperature=1.0)
    assert c_anti.rel_rmse_bound < c_same.rel_rmse_bound * 0.80
    c_hot = _aggregate_error_certificate(s_anti.ops, s_anti.edges, temperature=0.5, hessian_traces={"w1": 3.0, "w2": 3.0})
    assert c_hot.kl_divergence > c_anti.kl_divergence * 4.0
    # Codex catch: lossy activation edge without explicit hessian_traces receives inferred J_l^2 curvature!
    def _compile_lossy_act(sens_pair: tuple[float, float]) -> Any:
        g_act = MeshIRGraph(
            values={
                "x": IRValue("x", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
                "w1": IRValue("w1", (128, 128), 0, 128 * 128 * 2, buf_kind=0, codec_expr=ca.ATOM_WIRE_BF16),
                "h": IRValue("h", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
                "w2": IRValue("w2", (128, 128), 0, 128 * 128 * 2, buf_kind=0, codec_expr=ca.ATOM_WIRE_BF16),
                "y": IRValue("y", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            },
            nodes=[
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w1"], outputs=["h"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin_a"}, op=ContractOp()),
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["h", "w2"], outputs=["y"], u=[16, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin_b"}, op=ContractOp()),
            ],
            metadata={"empirical_sensitivities": {"lin_a": sens_pair[0], "lin_b": sens_pair[1]}},
        )
        return compile_to_solved_tile_graph(
            g_act, M5_MAX_NODE, output_names=("y",),
            pinned_edge_states={"x": PhysicalEdgeRepr.from_codec(ca.ATOM_INT8, row_scaled=True)},
        )
    s_lo = _compile_lossy_act((1.0, 9.0))
    s_hi = _compile_lossy_act((9.0, 1.0))
    assert s_hi.error_certificate.kl_divergence > 10.0 * s_lo.error_certificate.kl_divergence


def test_factored_low_rank_subspace_and_residual_contraction_03_l25() -> None:
    """SubspaceSplitSum & ResidualCode(rank_r > 0) lower via to_bilinear_terms into two-stage factored contractions."""
    from mesh_compiler.eager_guard import allow_compiler_frontend
    from mesh_compiler.hardware_model import RTX_5090_NODE
    from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph
    from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

    with allow_compiler_frontend("test_03_l25_ref"):
        torch.manual_seed(2026)
        m_dim, n_dim, k_dim = 16, 128, 128
        # Construct a genuinely structured low-rank + dense weight matrix so rank-8 captures major signal energy.
        u_true = torch.randn(n_dim, 8, dtype=torch.float32) * 0.8
        v_true = torch.randn(8, k_dim, dtype=torch.float32) * 0.8
        w_dense = (u_true @ v_true + torch.randn(n_dim, k_dim, dtype=torch.float32) * 0.08).to(torch.bfloat16)
        x_in = torch.randn(m_dim, k_dim, dtype=torch.bfloat16) * 0.25
        y_ref = (x_in.float() @ w_dense.float().T)

    codecs_to_test = [
        ("subspace_fwht", ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.SubspaceSplitSum(rank_r=8, k_total=k_dim, subspace=ca.ATOM_INT8, complement=ca.ATOM_INT4)), ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_INT4)),
        ("residual_mmse", ca.ResidualCode(base=ca.ATOM_INT4, residual=ca.ATOM_INT8, rank_r=8, mmse_gauge=True), ca.ATOM_INT4),
    ]
    for tag, lr_codec, base_only_codec in codecs_to_test:
        g_lr = MeshIRGraph(
            values={
                "x": IRValue("x", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
                "w": IRValue("w", (n_dim, k_dim), 0, n_dim * k_dim * 2, buf_kind=0, codec_expr=lr_codec),
                "y": IRValue("y", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
            },
            nodes=[
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w"], outputs=["y"], u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0], attrs={"node_id": f"lin_{tag}"}, op=ContractOp()),
            ],
        )
        solved_lr = compile_to_solved_tile_graph(g_lr, M5_MAX_NODE, output_names=("y",))
        # Must emit 3 contractions (base + V + U) + 1 add, zero dense CombineStrataOp!
        contract_ops = [op for op in solved_lr.ops if op.tile_program is not None and isinstance(op.tile_program.op, ContractOp)]
        assert len(contract_ops) == 3, f"{tag}: expected 3 factored ContractOps, got {len(contract_ops)}"
        assert any(op.in_edges[1] == "w__lr_v" and int(op.tile_program.n) == 64 for op in contract_ops)
        assert any(op.in_edges[1] == "w__lr_u" and int(op.tile_program.k) == 64 for op in contract_ops)
        flr_prop = solved_lr.solver_ledger.get_property("factored_low_rank_weights", "graph")
        assert flr_prop is not None and "w" in flr_prop.value

        # Execute live on M5 Max GPU via CompiledMetalSolvedGraph (pack_weights_for_solved_graph auto-decomposes W!).
        packed_lr = co.pack_weights_for_solved_graph(solved_lr, {"w": w_dense})
        assert "w__lr_base" in packed_lr.packed_tensors and "w__lr_v" in packed_lr.packed_tensors and "w__lr_u" in packed_lr.packed_tensors
        exe_lr = CompiledMetalSolvedGraph(solved_lr, param_tensors={"w": w_dense}, packed_weights=packed_lr, node_arch=M5_MAX_NODE)
        try:
            y_lr = exe_lr(x_in).float()
        finally:
            exe_lr.close()
        assert torch.isfinite(y_lr).all()
        snr_lr = 10.0 * math.log10(float(y_ref.pow(2).mean()) / max(1e-12, float((y_lr - y_ref).pow(2).mean())))

        # Compare against base-only codec (no low-rank correction): factored rank-8 must deliver substantially higher SNR!
        g_base = MeshIRGraph(
            values={
                "x": IRValue("x", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
                "w": IRValue("w", (n_dim, k_dim), 0, n_dim * k_dim * 2, buf_kind=0, codec_expr=base_only_codec),
                "y": IRValue("y", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
            },
            nodes=[
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w"], outputs=["y"], u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0], attrs={"node_id": f"lin_base_{tag}"}, op=ContractOp()),
            ],
        )
        solved_base = compile_to_solved_tile_graph(g_base, M5_MAX_NODE, output_names=("y",))
        exe_base = CompiledMetalSolvedGraph(solved_base, param_tensors={"w": w_dense}, node_arch=M5_MAX_NODE)
        try:
            y_base = exe_base(x_in).float()
        finally:
            exe_base.close()
        snr_base = 10.0 * math.log10(float(y_ref.pow(2).mean()) / max(1e-12, float((y_base - y_ref).pow(2).mean())))
        min_gain = 10.0 if tag == "subspace_fwht" else 0.5
        assert snr_lr > snr_base + min_gain, f"{tag}: factored low-rank SNR ({snr_lr:.2f} dB) must beat base-only ({snr_base:.2f} dB) by >{min_gain} dB"
        assert snr_lr > (35.0 if tag == "subspace_fwht" else 21.0), f"{tag}: factored low-rank SNR too low ({snr_lr:.2f} dB)"

        # Verify SM120 lowering compiles cleanly with 3 factored contractions too.
        solved_sm = compile_to_solved_tile_graph(g_lr, RTX_5090_NODE, output_names=("y",))
        packed_sm = co.pack_weights_for_solved_graph(solved_sm, {"w": w_dense})
        sm_exe = CompiledSM120MeshGraph(solved_sm, param_tensors={"w": w_dense}, packed_weights=packed_sm, node=RTX_5090_NODE)
        assert len(sm_exe.op_descs) >= 4

    # Codex catch #1: non-commuting DiagonalGauge(OrthoWrap(...)) order MUST be preserved (never commuted to OrthoWrap(DiagonalGauge(...))).
    from mesh_compiler.graph_lowering_dp import _rewrite_factored_low_rank_contracts
    nc_codec = ca.DiagonalGauge(ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.SubspaceSplitSum(rank_r=8, k_total=k_dim, subspace=ca.ATOM_INT8, complement=ca.ATOM_INT4)), alpha=0.5, folded_into_norm=False)
    g_nc = MeshIRGraph(
        values={
            "x0": IRValue("x0", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
            "x1": IRValue("x1", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
            "w_sh": IRValue("w_sh", (n_dim, k_dim), 0, n_dim * k_dim * 2, buf_kind=0),
            "y0": IRValue("y0", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
            "y1": IRValue("y1", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x0", "w_sh"], outputs=["y0"], u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0], attrs={"node_id": "sh0"}, op=ContractOp()),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x1", "w_sh"], outputs=["y1"], u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0], attrs={"node_id": "sh1"}, op=ContractOp()),
        ],
    )
    mg_nc, ec_nc, fmap_nc = _rewrite_factored_low_rank_contracts(g_nc, edge_codec_constraints={"w_sh": (nc_codec,)})
    assert isinstance(fmap_nc["w_sh"]["base_codec"], ca.DiagonalGauge)
    assert isinstance(fmap_nc["w_sh"]["base_codec"].inner, ca.OrthoWrap)
    assert isinstance(fmap_nc["w_sh"]["v_codec"], ca.DiagonalGauge)
    assert isinstance(fmap_nc["w_sh"]["v_codec"].inner, ca.OrthoWrap)
    # Codex catch #2: BOTH consumers of shared weight w_sh via edge_codec_constraints are rewritten (6 ContractOps + 2 adds).
    assert sum(1 for nd in mg_nc.nodes if isinstance(nd.op, ContractOp)) == 6
    assert ec_nc is not None and "w_sh" not in ec_nc and "w_sh__lr_base" in ec_nc

    # Codex catch #3: solve_dag_execution_schedule WAR barrier catches qualified main::<slab_id> & persistent_port in/out edges!
    from dataclasses import replace as dc_replace_l25
    from mesh_compiler.graph_lowering_dp import solve_dag_execution_schedule
    from mesh_compiler.page_table_ir import PersistentStatePort, WaveSlabLifetime
    s_base_test = compile_to_solved_tile_graph(g_lr, M5_MAX_NODE, output_names=("y",))
    if len(s_base_test.ops) >= 2 and s_base_test.page_table_plan is not None:
        op0_t, op1_t = s_base_test.ops[0], s_base_test.ops[1]
        in0 = op0_t.in_edges[0]
        out1 = op1_t.out_edges[0]
        fake_port = PersistentStatePort("state_p0", in0, in0, 4096)
        fake_slab = WaveSlabLifetime("tx_slab0", 4096, publish_wave=0, max_peer_retire_wave=1)
        fake_pt = dc_replace_l25(
            s_base_test.page_table_plan,
            program_buffer_offsets={"main": {out1: 8192}},
            persistent_offsets={"state_p0": 8192},
            slab_offsets={"main::tx_slab0": 16384},
            total_page_table_bytes=32768,
        )
        sched_w = solve_dag_execution_schedule(
            (op0_t, op1_t), s_base_test.edges, (), s_base_test.solver_ledger, M5_MAX_NODE,
            page_table_plan=fake_pt, persistent_ports=(fake_port,), slabs=(fake_slab,),
        )
        assert sched_w.op_plans[op1_t.op_id].barrier_before is True

        # Cross-stream RAW hazard on differently named physically aliased edges:
        # stream 0 writes "alias_w", transfer op on stream 1 reads differently named "alias_r" at the SAME offset 8192!
        from mesh_compiler.tile_monoid_ir import TransferOp as _TxOp_L25
        op_w_s0 = dc_replace_l25(op0_t, op_id="op_write_s0", in_edges=("x",), out_edges=("alias_w",))
        tx_tp = dc_replace_l25(op0_t.tile_program, op=_TxOp_L25(collective_kind="p2p")) if op0_t.tile_program is not None else None
        op_r_s1 = dc_replace_l25(op1_t, op_id="op_read_s1", in_edges=("alias_r",), out_edges=("alias_out",), tile_program=tx_tp)
        e_tmpl = next(iter(s_base_test.edges.values()))
        raw_edges = {
            **s_base_test.edges,
            "alias_w": dc_replace_l25(e_tmpl, name="alias_w", nbytes=4096),
            "alias_r": dc_replace_l25(e_tmpl, name="alias_r", nbytes=4096),
            "alias_out": dc_replace_l25(e_tmpl, name="alias_out", nbytes=4096),
        }
        pt_raw = dc_replace_l25(
            s_base_test.page_table_plan,
            program_buffer_offsets={"main": {"alias_w": 8192, "alias_r": 8192, "alias_out": 16384}},
            persistent_offsets={},
            slab_offsets={},
            total_page_table_bytes=32768,
        )
        sched_raw = solve_dag_execution_schedule(
            (op_w_s0, op_r_s1), raw_edges, (), s_base_test.solver_ledger, M5_MAX_NODE,
            world_size=2, page_table_plan=pt_raw,
        )
        p_w = sched_raw.op_plans["op_write_s0"]
        p_r = sched_raw.op_plans["op_read_s1"]
        assert p_w.stream_id != p_r.stream_id, "Expected distinct streams for compute vs transfer op"
        assert p_w.stream_id in p_r.wait_streams, f"Cross-stream aliased RAW hazard missed: {p_r.wait_streams}"


def test_native_lowering_rans_lattice_sparse_cpasync_radix_pack_03_l26() -> None:
    """Verify native AIR+CUDA lowering for StreamLutCode(rans/mealy_rans/lattice), SM120 non-16B cp.async, AIR row_pack>=2 & q_a_max<127, and SM120 Mode D MR."""
    from dataclasses import replace as dc_replace
    from mesh_compiler.codec_micro_ir import emit_codec_cuda
    from mesh_compiler.hardware_model import RTX_5090_NODE
    from mesh_compiler.sm120_tc_jit import _emit_tc_raw_b_cp_async, lower_tc_gemm_to_sm120_cuda
    from mesh_compiler.tile_air_lowering import lower_tile_monoid_to_air
    from mesh_compiler.tile_monoid_ir import lift_repr_convert_to_tile_ir

    # (a) StreamLutCode: rans, mealy_rans, lattice_coset="e8", lattice_coset="d4" — live M5 Max GPU roundtrip + packing + CUDA emission.
    torch.manual_seed(42)
    x64 = torch.randn(64, dtype=torch.float32) * 0.5
    stream_codecs = [
        ca.StreamLutCode(bits_per_index=4, stages=1, codebook_codomain="int8", entropy_wrap="rans"),
        ca.StreamLutCode(bits_per_index=4, stages=1, codebook_codomain="int8", entropy_wrap="mealy_rans"),
        ca.StreamLutCode(bits_per_index=4, stages=2, codebook_codomain="int8", entropy_wrap="rans"),
        ca.StreamLutCode(bits_per_index=4, stages=2, codebook_codomain="int8", entropy_wrap="mealy_rans", dyadic_default=False),
        ca.StreamLutCode(bits_per_index=4, stages=1, codebook_codomain="int8", lattice_coset="e8"),
        ca.StreamLutCode(bits_per_index=4, stages=1, codebook_codomain="int8", lattice_coset="d4"),
    ]
    w_test = torch.randn(16, 128, dtype=torch.float32) * 0.4
    snr_by_ent_s1: dict[str, float] = {}
    for sc in stream_codecs:
        x_in = (x64 * 3.5) if sc.stages > 1 else x64
        _pg, _lay, dec = _run_air_codec_on_metal(sc, x_in, coherent=False, do_decode=True)
        assert dec is not None and torch.isfinite(dec).all()
        snr_db = 10.0 * math.log10(float(x_in.pow(2).mean()) / max(1e-12, float((dec - x_in).pow(2).mean())))
        assert snr_db > 12.0, f"{sc.label()}: live GPU AIR encode->decode SNR too low ({snr_db:.2f} dB)"
        if sc.entropy_wrap in ("rans", "mealy_rans"):
            if sc.stages == 1:
                snr_by_ent_s1[sc.entropy_wrap] = snr_db
            else:
                # Stage-2 RVQ must strictly refine the stage-1 residual on live GPU (> +10 dB gain over stages=1).
                assert snr_db > snr_by_ent_s1[sc.entropy_wrap] + 10.0, (
                    f"{sc.label()}: 2-stage rANS SNR ({snr_db:.2f} dB) did not beat 1-stage ({snr_by_ent_s1[sc.entropy_wrap]:.2f} dB) by >10 dB"
                )
            # Wire-page encode & decode buffer names MUST match identically for BOTH dyadic_default=True and False!
            for dy_flag in (True, False):
                sc_dy = dc_replace(sc, dyadic_default=dy_flag)
                w_enc = lower_codec_expr(sc_dy, direction="encode", wire_page_mode=True)
                w_dec = lower_codec_expr(sc_dy, direction="decode", wire_page_mode=True)
                assert [b.name for b in w_enc.outputs] == [b.name for b in w_dec.inputs], (
                    f"{sc_dy.label()} dyadic_default={dy_flag}: encode/decode wire-page buffer mismatch"
                )
                if sc.stages > 1:
                    assert "s0_scale" in [b.name for b in w_enc.outputs] and "s1_scale" in [b.name for b in w_enc.outputs]
                    assert "s0_rans_states" in [b.name for b in w_enc.outputs] and "s1_rans_states" in [b.name for b in w_enc.outputs]
        # Packing parity: all decode buffer specs exist in packed streams.
        dec_prog = lower_codec_expr(sc, direction="decode")
        enc_prog = lower_codec_expr(sc, direction="encode")
        packed_streams: dict[str, torch.Tensor] = {}
        co._pack_streams_recursive(w_test, sc, "", packed_streams, absorb_fwht64=False)
        for bsp in dec_prog.inputs:
            if not bsp.is_scalar:
                assert bsp.name in packed_streams, f"{sc.label()}: missing packed stream {bsp.name!r}"
        # CUDA emission for both encode & decode (f32 and i8) contains no AIR IR artifacts and writes coset when lattice_coset is set.
        cu_dec = emit_codec_cuda(dec_prog, "test_dec")
        cu_enc = emit_codec_cuda(enc_prog, "test_enc")
        assert "__device__" in cu_dec and "__device__" in cu_enc
        assert "@air." not in cu_dec and "addrspace(1)" not in cu_dec and "@air." not in cu_enc
        if sc.lattice_coset in ("e8", "d8", "d4"):
            assert "coset[" in cu_enc, f"{sc.label()}: CUDA encode must emit coset buffer writes (unreachable branch regression)"
        if sc.entropy_wrap in ("rans", "mealy_rans") and sc.stages == 1:
            # True Duda rANS state-bound renorm: verify BOTH cnt==0 (frequent pairs) and cnt==1 (rare pairs), AND host<->live-GPU bitstream parity!
            w_mix = torch.zeros(1, 64, dtype=torch.float32)
            # Pair 0: (0, 0) -> no renorm (cnt=0); Pair 1: (7, 7) -> state-bound renorm (cnt=1); Pair 2: (-7, -5) -> Mealy ctx 1 + renorm (cnt=1)
            w_mix[0, 0], w_mix[0, 1] = 0.0, 0.0
            w_mix[0, 2], w_mix[0, 3] = 7.0, 7.0
            w_mix[0, 4], w_mix[0, 5] = -7.0, -5.0
            w_mix[0, 6], w_mix[0, 7] = -1.0, 0.0
            mix_st: dict[str, torch.Tensor] = {}
            co._pack_streams_recursive(w_mix, sc, "", mix_st, absorb_fwht64=False)
            cnt_u = set(int(v) for v in mix_st["rans_counts"].reshape(-1).tolist())
            assert cnt_u == {0, 1}, f"{sc.label()}: expected state-bound renorm counts {{0, 1}}, got {cnt_u}"
            assert int(mix_st["rans_counts"][0, 0, 0].item()) == 0 and int(mix_st["rans_counts"][0, 0, 1].item()) == 1
            # Live M5 Max GPU encode must match host Duda rANS states/words/counts BIT-FOR-BIT and decode back exact!
            pg_m, lay_m, dec_m = _run_air_codec_on_metal(sc, w_mix[0], coherent=False, do_decode=True)
            assert dec_m is not None and torch.allclose(dec_m, w_mix[0], atol=1e-2)
            off_by = {nm: off for nm, _dt, _bb, off, _al in lay_m.stream_specs}
            gpu_st = list(struct.unpack("<32I", pg_m[off_by["rans_states"] : off_by["rans_states"] + 128]))
            gpu_wd = list(struct.unpack("<32H", pg_m[off_by["rans_words"] : off_by["rans_words"] + 64]))
            gpu_ct = list(struct.unpack("<32H", pg_m[off_by["rans_counts"] : off_by["rans_counts"] + 64]))
            assert gpu_st == [int(v) for v in mix_st["rans_states"].reshape(-1).tolist()]
            assert gpu_wd == [int(v) for v in mix_st["rans_words"].reshape(-1).tolist()]
            assert gpu_ct == [int(v) for v in mix_st["rans_counts"].reshape(-1).tolist()]

    # Verify ResidualCode wrapping a 2-stage rANS base accumulates q0 + q1 before computing outer residual x - (q0 + q1)!
    res_rans2 = ca.ResidualCode(
        base=ca.StreamLutCode(bits_per_index=4, stages=2, codebook_codomain="int8", entropy_wrap="rans"),
        residual=ca.ATOM_INT4,
    )
    from mesh_compiler.codec_micro_ir import CombineStrataOp as _CombOp_L26, ResidualSubOp as _ResSubOp_L26
    rr_enc = lower_codec_expr(res_rans2, direction="encode", wire_page_mode=True)
    comb_ops = [op for op in rr_enc.ops if isinstance(op, _CombOp_L26)]
    rsub_ops = [op for op in rr_enc.ops if isinstance(op, _ResSubOp_L26)]
    assert len(comb_ops) >= 1 and len(rsub_ops) >= 2 and rsub_ops[-1].rhs == comb_ops[0].out and len(comb_ops[0].sources) == 2
    _pg_rr, _lay_rr, dec_rr = _run_air_codec_on_metal(res_rans2, x64 * 3.5, coherent=False, do_decode=True)
    assert dec_rr is not None and torch.isfinite(dec_rr).all()
    snr_rr = 10.0 * math.log10(float((x64 * 3.5).pow(2).mean()) / max(1e-12, float((dec_rr - x64 * 3.5).pow(2).mean())))
    assert snr_rr > 45.0, f"ResidualCode(rans_s2 + int4) live GPU SNR too low ({snr_rr:.2f} dB; expected >45 dB with accumulated q0+q1)"

    # (b) SM120 non-16B block_bytes safe copy (no misaligned cp_async_16B).
    lines_24 = "\n".join(_emit_tc_raw_b_cp_async(smem_braw_v4=64, raw_v4=2, threads=128, raw_ptr="w_data", nkb_expr="num_k_blks", block_bytes=24, zfill_ptr="A"))
    assert "cp_async_16B(" not in lines_24 and "rem_b" in lines_24
    lines_16 = "\n".join(_emit_tc_raw_b_cp_async(smem_braw_v4=64, raw_v4=1, threads=128, raw_ptr="w_data", nkb_expr="num_k_blks", block_bytes=16, zfill_ptr="A"))
    assert "reinterpret_cast<uintptr_t>(src_p) & 15ULL" in lines_16
    sp_codec = ca.SparseOutlierSplit(k_outliers=2, block_size=64, outlier=ca.ATOM_WIRE_BF16, bulk=ca.ATOM_FP4_E2M1)
    g_sp = MeshIRGraph(
        values={"x": IRValue("x", (64, 128), 0, 64 * 128 * 2, buf_kind=1), "w": IRValue("w", (64, 128), 0, 64 * 128 * 2, buf_kind=0, codec_expr=sp_codec), "y": IRValue("y", (64, 64), 0, 64 * 64 * 2, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w"], outputs=["y"], u=[64, 64, 128, 0, 0, 0, 0, 0], attrs={"node_id": "sp_lin"}, op=ContractOp())],
    )
    sp_op = next(op for op in compile_to_solved_tile_graph(g_sp, RTX_5090_NODE, output_names=("y",)).ops if op.tile_program is not None and isinstance(op.tile_program.op, ContractOp))
    sp_k = lower_tc_gemm_to_sm120_cuda(sp_op.tile_program, plan=sp_op.plan, weight_codec=sp_codec, kernel_name="sp_align_test")
    assert "reinterpret_cast<uintptr_t>(sp_g) & 15ULL" in sp_k.cuda_source
    assert "cp_async_16B_zfill_u32(cvta_shared_u32(dst_p), sp_g" not in sp_k.cuda_source and "d16[_ki]" in sp_k.cuda_source

    # (c1) Apple AIR generalized row_pack == 3 (mr3x3 ternary), row_pack == 2 with q_a_max == 3, and row_pack == 1 with q_a_max == 3 on live M5 Max GPU!
    cap = air_capability_for_node(M5_MAX_NODE)
    dev = MetalDevice.system_default()
    x_rp = torch.randn(6, 128, dtype=torch.bfloat16) * 0.6

    def _run_air_rc(prog_rc: Any, kname: str, out_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        air_ir, rep = lower_tile_monoid_to_air(prog_rc, cap=cap, kernel_name=kname)
        mlib = ae.compile_air_metallib(air_ir, cap)
        pipe = dev.compile_metallib_pipelines(mlib, [kname])[kname]
        x_bytes = bytes(x_rp.view(torch.uint8).reshape(-1).tolist())
        b_x = dev.alloc_buffer(len(x_bytes))
        b_y = dev.alloc_buffer(out_rows * 128)
        b_s = dev.alloc_buffer(6 * 4)
        try:
            b_x.copy_from_bytes(x_bytes, 0)
            b_y.copy_from_bytes(b"\x00" * (out_rows * 128), 0)
            b_s.copy_from_bytes(b"\x00" * (6 * 4), 0)
            enc = dev.new_command_encoder()
            enc.set_pipeline(pipe)
            enc.set_buffer(b_x, 0, 0)
            enc.set_buffer(b_y, 0, 1)
            enc.set_buffer(b_s, 0, 2)
            assert rep.launch_contract is not None
            enc.dispatch(rep.launch_contract.launch_grid, rep.launch_contract.required_block_dim)
            enc.commit_async().wait()
            raw_y = ctypes.string_at(b_y.ptr, out_rows * 128)
            raw_s = ctypes.string_at(b_s.ptr, 6 * 4)
        finally:
            b_x.close(); b_y.close(); b_s.close()
        y_t = torch.tensor(list(struct.unpack(f"<{out_rows * 128}b", raw_y)), dtype=torch.int8).reshape(out_rows, 128)
        s_t = torch.tensor(list(struct.unpack("<6f", raw_s)), dtype=torch.float32)
        return y_t, s_t

    # Case 1: row_pack=3, base_a=4, q_a_max=1 -> 6 rows pack into 2 rows of int8 where y_pk = q0 + 4*q1 + 16*q2!
    _base_rc = lift_repr_convert_to_tile_ir(6, 128, src_codomain="bf16", dst_codomain="i8")
    prog_rp3 = dc_replace(_base_rc, metadata=_base_rc.metadata + (("radix_pack", (3, 4)), ("q_a_max", 1), ("scale_mode", "per_row")))
    y_pk3, sx3 = _run_air_rc(prog_rp3, "rc_mr3x3_test", 2)
    assert (sx3 > 0).all()
    xf3 = x_rp.float()
    for g_i in range(2):
        # Decode base-4 balanced ternary digits from packed int8 and verify cosine similarity > 0.75 on every packed row!
        pk_i = y_pk3[g_i].to(torch.int32)
        rem = pk_i.clone()
        for u in range(3):
            row_i = g_i * 3 + u
            q_u = ((rem + 1 + 64) % 4) - 1
            rem = (rem - q_u) // 4
            recon_u = q_u.float() * sx3[row_i]
            cos_u = float(torch.nn.functional.cosine_similarity(recon_u.unsqueeze(0), xf3[row_i].unsqueeze(0)).item())
            assert cos_u > 0.75, f"row_pack=3 row {row_i} cosine={cos_u:.3f} too low"

    # Case 2: row_pack=1, q_a_max=3 (default scale_mode omitted -> MUST force per_row and clamp to [-3, 3]!)
    prog_qa3 = dc_replace(_base_rc, metadata=_base_rc.metadata + (("radix_pack", (1, 1)), ("q_a_max", 3)))
    y_qa3, sx_qa3 = _run_air_rc(prog_qa3, "rc_qa3_test", 6)
    assert int(y_qa3.abs().max().item()) <= 3, f"q_a_max=3 must clamp output to [-3, 3], got max={int(y_qa3.abs().max().item())}"
    recon_qa3 = y_qa3.float() * sx_qa3.unsqueeze(1)
    cos_qa3 = float(torch.nn.functional.cosine_similarity(recon_qa3.reshape(1, -1), xf3.reshape(1, -1)).item())
    assert cos_qa3 > 0.96, f"row_pack=1 q_a_max=3 cosine={cos_qa3:.3f} too low"

    # (c2) SM120 Mode D MixedRadixPack(carry_free_mma=False): row_idx signature & call-site order match 100%.
    mr_dense = ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=5, base_a=1, base_w=3, q_a_max=127, q_w_max=1, k_window=64, carry_free_mma=False, lane_radices=(3, 3, 3, 3, 3), hw_w_bits=8)
    g_mr = MeshIRGraph(
        values={"x": IRValue("x", (64, 128), 0, 64 * 128 * 2, buf_kind=1), "w": IRValue("w", (64, 128), 0, 64 * 128 * 2, buf_kind=0, codec_expr=mr_dense), "y": IRValue("y", (64, 64), 0, 64 * 64 * 2, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w"], outputs=["y"], u=[64, 64, 128, 0, 0, 0, 0, 0], attrs={"node_id": "mr_lin"}, op=ContractOp())],
    )
    mr_op = next(op for op in compile_to_solved_tile_graph(g_mr, RTX_5090_NODE, output_names=("y",)).ops if op.tile_program is not None and isinstance(op.tile_program.op, ContractOp))
    mr_k = lower_tc_gemm_to_sm120_cuda(mr_op.tile_program, plan=mr_op.plan, weight_codec=mr_dense, kernel_name="mr_dense_d_test")
    assert "uint32_t row_idx,\n    uint32_t lane," in mr_k.cuda_source
    assert "static_cast<uint32_t>(n_row), lane, w0, w1" in mr_k.cuda_source
    assert "(n_row / 5)" in mr_k.cuda_source


def test_sm120_nvfp4_non_4096_output_view_03_l27() -> None:
    """SM120 nvfp4 non-4096 N output layout, sub-byte packed OutputEdgeLayout, and fail-closed page-table bounds."""
    from mesh_compiler.hardware_model import RTX_5090_NODE
    from mesh_compiler.sm120_backend import CompiledSM120MeshGraph
    from mesh_compiler.solved_graph_executor import prepare_graph_memory_layout

    # 1. Non-4096 N (M=4096, N=3840, K=4096 and M=128, N=3776, K=256) with NVFP4 weights: exact BF16 output view & bounds.
    for m_dim, n_dim, k_dim in ((128, 3776, 256), (4096, 3840, 4096)):
        g = MeshIRGraph(
            values={
                "x": IRValue("x", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
                "w": IRValue("w", (n_dim, k_dim), 0, n_dim * k_dim * 2, buf_kind=0, codec_expr=ca.ATOM_FP4_E2M1),
                "y": IRValue("y", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
            },
            nodes=[
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w"], outputs=["y"], u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0], attrs={"node_id": f"lin_{m_dim}_{n_dim}"}, op=ContractOp()),
            ],
        )
        solved = compile_to_solved_tile_graph(g, RTX_5090_NODE, output_names=("y",))
        mem = prepare_graph_memory_layout(solved, param_tensors={})
        assert len(mem.output_layouts) == 1
        ol = mem.output_layouts[0]
        assert ol.shape == (m_dim, n_dim) and ol.dtype == torch.bfloat16 and ol.nbytes == m_dim * n_dim * 2
        if "y" in mem.prog_offsets:
            off_y = mem.prog_offsets["y"]
            assert off_y >= 0 and off_y + ol.nbytes <= mem.total_bytes
        if m_dim == 128:
            w_t = torch.randn(n_dim, k_dim, dtype=torch.bfloat16) * 0.05
            sm_exe = CompiledSM120MeshGraph(solved, param_tensors={"w": w_t}, node=RTX_5090_NODE)
            out_sid, out_nm, out_sh, out_dt = sm_exe._io_output_specs[0]
            assert out_nm == "y" and out_sh == (m_dim, n_dim) and out_dt == torch.bfloat16
            if sm_exe.slot_alias_base[out_sid] >= 0:
                pt_bytes = sm_exe.slot_bytes[sm_exe.slot_alias_base[out_sid]]
                assert sm_exe.slot_alias_offset[out_sid] + m_dim * n_dim * 2 <= pt_bytes

    # 2. Sub-byte packed nvfp4 output edge must produce packed byte shape (e_nbytes,) with uint8 dtype, NOT logical (M, N)!
    g_pk = MeshIRGraph(
        values={
            "x": IRValue("x", (64, 256), 0, 64 * 256 * 2, buf_kind=1),
            "w": IRValue("w", (192, 256), 0, 192 * 256 * 2, buf_kind=0, codec_expr=ca.ATOM_FP4_E2M1),
            "y": IRValue("y", (64, 192), 0, 64 * 192 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w"], outputs=["y"], u=[64, 192, 256, 0, 0, 0, 0, 0], attrs={"node_id": "lin_pk"}, op=ContractOp()),
        ],
    )
    solved_pk = compile_to_solved_tile_graph(
        g_pk, RTX_5090_NODE, output_names=("y",),
        pinned_edge_states={"y": PhysicalEdgeRepr.from_codec(ca.ATOM_FP4_E2M1)},
    )
    mem_pk = prepare_graph_memory_layout(solved_pk, param_tensors={})
    ol_pk = mem_pk.output_layouts[0]
    assert ol_pk.dtype == torch.uint8
    assert ol_pk.shape == (ol_pk.nbytes,)
    assert ol_pk.nbytes < 64 * 192  # strictly sub-byte packed (4-bit payload + block16 scale tail < 1 byte/elem)
    if "y" in mem_pk.prog_offsets:
        assert mem_pk.prog_offsets["y"] + ol_pk.nbytes <= mem_pk.total_bytes
