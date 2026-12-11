# SPDX-License-Identifier: Apache-2.0
"""Substantive tests for Checklist 03 Layer II codec morphisms (03 L17-L19, L24, L31-L32, L44)."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from mesh_compiler import air_emitter as ae
from mesh_compiler import codec_algebra as ca
from mesh_compiler import codec_optimizer as co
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
    _is_zero_codec_expr,
    _iter_codec_leaves,
    compile_to_solved_tile_graph,
)
from mesh_compiler.abi_schema import MG_OP_LINEAR
from mesh_compiler.algebra import ContractOp
from mesh_compiler.hardware_model import M5_MAX_NODE, air_capability_for_node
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


def _expected_page_nbytes(num_elems: int, expr: ca.CodecExpr) -> int:
    lay = codec_page_layout(expr)
    n_blks = max(1, (num_elems + 63) // 64)
    total = 0
    for _nm, _dt, bb, _off, al in lay.stream_specs:
        a = max(1, int(al))
        total = ((total + a - 1) // a) * a + n_blks * max(1, int(bb))
    return ((total + 255) // 256) * 256


def test_recursive_compositional_codec_traversal_03_l17() -> None:
    """Verify full structural traversal over all composite CodecExpr constructors."""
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

    basis, is_had, unfolded_diag = _codec_basis_and_gauge(deep)
    assert is_had and basis == ca.RAD_FWHT64_BASIS
    assert unfolded_diag is True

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


def test_multi_role_sideband_streams_no_collision_03_l18() -> None:
    """Verify row_scale, blk64_scale, and composite BufferSpec sidebands never collide."""
    bs_expr = ca.BlockSplitSum(
        (
            ca.BlockStratum("hi", 32, ca.ATOM_INT8),
            ca.BlockStratum("lo", 32, ca.ATOM_FP4_E2M1),
        )
    )
    dual_scale_state = PhysicalEdgeRepr.from_codec(bs_expr, row_scaled=True, blk64_scaled=True)
    roles = {s.role for s in dual_scale_state.streams}
    assert {"data", "row_scale", "blk64_scale"}.issubset(roles)

    g = MeshIRGraph(
        values={
            "x": IRValue("x", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            "w1": IRValue("w1", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
            "h": IRValue("h", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            "w2": IRValue("w2", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
            "y": IRValue("y", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=0,
                inputs=["x", "w1"],
                outputs=["h"],
                u=[16, 128, 128, 0, 0, 0, 0, 0],
                attrs={"node_id": "lin1"},
                op=ContractOp(),
            ),
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=0,
                inputs=["h", "w2"],
                outputs=["y"],
                u=[16, 128, 128, 0, 0, 0, 0, 0],
                attrs={"node_id": "lin2"},
                op=ContractOp(),
            ),
        ],
    )
    solved = compile_to_solved_tile_graph(
        g,
        M5_MAX_NODE,
        pinned_edge_states={"h": dual_scale_state},
        output_names=("y",),
    )
    assert "h__row_scale" in solved.edges
    assert "h__blk64_scale" in solved.edges
    assert "h__row_scale" != "h__blk64_scale"
    # Composite CodecMicroProgram BufferSpec sideband streams must be derived distinctly.
    assert "h__s0_scale" in solved.edges
    assert "h__s1_scale" in solved.edges
    assert "h__s1_gscale" in solved.edges
    assert solved.edges["h__s1_gscale"].num_elems == 1

    # Consumer of `h` (seam or contract) must carry all distinct sideband edges without key collision.
    cons_op = next(op for op in solved.ops if "h" in op.in_edges)
    sb_map = dict(dict(cons_op.attrs).get("act_sideband_edges", ()))
    assert sb_map.get("row_scale") == "h__row_scale"
    assert sb_map.get("blk64_scale") == "h__blk64_scale"
    assert sb_map.get("s0_scale") == "h__s0_scale"
    assert sb_map.get("s1_scale") == "h__s1_scale"
    assert sb_map.get("s1_gscale") == "h__s1_gscale"


def test_compute_edge_nbytes_matches_codec_page_layout_03_l19() -> None:
    """Verify _compute_edge_nbytes matches codec_page_layout byte-for-byte."""
    codecs = (
        ca.ATOM_INT8,
        ca.ATOM_INT6,
        ca.ATOM_INT4,
        ca.ATOM_FP4_E2M1,
        ca.ATOM_FP8_E4M3,
        ca.BlockSplitSum((ca.BlockStratum("a", 32, ca.ATOM_INT8), ca.BlockStratum("b", 32, ca.ATOM_INT4))),
        ca.BlockSplitSum((ca.BlockStratum("a", 16, ca.ATOM_WIRE_BF16), ca.BlockStratum("b", 48, ca.ATOM_FP4_E2M1))),
        ca.ResidualCode(ca.ATOM_INT4, ca.ATOM_INT4),
        ca.SparseOutlierSplit(bulk=ca.ATOM_INT4, outlier=ca.ATOM_WIRE_BF16, k_outliers=2, block_size=64),
        ca.StreamLutCode(bits_per_index=2, stages=2, codebook_codomain="int8"),
    )
    for n_elems in (64, 256, 4096):
        for expr in codecs:
            st = PhysicalEdgeRepr.from_codec(expr)
            assert _compute_edge_nbytes(n_elems, st) == _expected_page_nbytes(n_elems, expr), expr.label()

    oz = ca.OzakiCrtCode(moduli=(251, 241, 239), mantissa_bits=16, unsigned_intra_block=True)
    # Slice-expanded Ozaki data edge carries total_slices * base_elems i8 elements directly.
    assert _compute_edge_nbytes(3 * 4096, PhysicalEdgeRepr.from_codec(oz)) == 3 * 4096


def test_ozaki_crt_forward_encode_air_and_cuda_03_l24() -> None:
    """Verify OzakiCrtCode.lower_encode emits forward CRT encode lowering to valid AIR64 & CUDA."""
    cap = air_capability_for_node(M5_MAX_NODE)
    mb = ae.AirModuleBuilder(cap, module_name="test_ozaki_crt_encode")

    for unsigned in (False, True):
        oz = ca.OzakiCrtCode(moduli=(251, 241, 239), mantissa_bits=16, unsigned_intra_block=unsigned)
        prog = lower_codec_expr(oz, direction="encode", skip_fwht=True, wire_page_mode=True)
        assert len(prog.ops) == 1 and isinstance(prog.ops[0], QuantEncodeOp)
        qop = prog.ops[0]
        assert qop.atom_kind == "OZAKI_CRT_I8"
        assert qop.ozaki_moduli == (251, 241, 239)
        assert qop.ozaki_unsigned is unsigned
        assert all(not sp.read_only for sp in prog.outputs)
        by_nm = {sp.name: sp for sp in prog.outputs}
        assert by_nm["data"].block_bytes == 64 * 3
        assert by_nm["rscale"].block_bytes == (12 if unsigned else 4)

        cu_src = emit_codec_cuda(prog, f"oz_enc_{int(unsigned)}")
        assert "% 251" in cu_src and "% 241" in cu_src and "% 239" in cu_src
        if unsigned:
            assert "warp_reduce_min" in cu_src and "rscale[2]" in cu_src

        lay = codec_page_layout(oz)
        for coh in (False, True):
            kname = f"k_oz_{int(unsigned)}_{int(coh)}"
            bmap, bty = {}, {}
            lines = [f"define void @{kname}(i8 addrspace(1)* %page, float addrspace(1)* %io, i32 %lane) #0 {{", "entry:"]
            for nm, _dt, _bb, off, _al in lay.stream_specs:
                lines.append(f"  %sp_{nm} = getelementptr inbounds i8, i8 addrspace(1)* %page, i64 {off}")
                bmap[nm], bty[nm] = f"%sp_{nm}", "i8"
            lines.append("  %in_a = load float, float addrspace(1)* %io, align 4")
            lines.append("  %in_b = load float, float addrspace(1)* %io, align 4")
            air_ssa = emit_codec_air_ssa(
                prog, "c", coherent=coh, lane_var="%lane", in_pair=("%in_a", "%in_b"), buf_map=bmap, buf_types=bty
            )
            assert "srem i32" in air_ssa
            if unsigned:
                assert "@air.simd_min.f32" in air_ssa
            lines.append(air_ssa)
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

    mlib = ae.compile_air_metallib(mb.build_ir(), cap)
    assert len(mlib) > 0


def test_block_split_sum_compact_packing_and_air_metallib_03_l31() -> None:
    """Verify BlockSplitSum eliminates 2x inflation in packer + micro-IR and validates through air-validate."""
    torch.manual_seed(0)
    # K=64 guarantees resolve_k_axis_block_split_strata(expr, 64) is None for every non-trivial split,
    # exercising the intra-block compact lane-slicing path directly (03 L31).
    w_intra = torch.randn(16, 64, dtype=torch.float32)
    cap = air_capability_for_node(M5_MAX_NODE)
    mb = ae.AirModuleBuilder(cap, module_name="test_block_split_compact")

    cases = (
        ("i8_i4", ca.BlockSplitSum((ca.BlockStratum("a", 32, ca.ATOM_INT8), ca.BlockStratum("b", 32, ca.ATOM_INT4))), 6.50),
        ("bf16_fp4", ca.BlockSplitSum((ca.BlockStratum("a", 16, ca.ATOM_WIRE_BF16), ca.BlockStratum("b", 48, ca.ATOM_FP4_E2M1))), 7.95),
        (
            "i8_i6_i4",
            ca.BlockSplitSum(
                (
                    ca.BlockStratum("a", 16, ca.ATOM_INT8),
                    ca.BlockStratum("b", 16, ca.ATOM_INT6),
                    ca.BlockStratum("c", 32, ca.ATOM_INT4),
                )
            ),
            6.25,
        ),
        ("fp8_fp4", ca.BlockSplitSum((ca.BlockStratum("a", 32, ca.ATOM_FP8_E4M3), ca.BlockStratum("b", 32, ca.ATOM_FP4_E2M1))), 6.95),
    )

    for tag, expr, max_bpe in cases:
        assert ca.resolve_k_axis_block_split_strata(expr, 64) is None
        w_hat, pbytes = co.dequant_packed_codec_expr(w_intra, expr)
        actual_bpe = (pbytes * 8.0) / float(w_intra.numel())
        assert actual_bpe <= max_bpe, f"{tag}: actual_bpe={actual_bpe:.3f} > {max_bpe}"
        # Reconstruction error must be finite and materially smaller than zeroing the tensor.
        assert torch.isfinite(w_hat).all()
        assert float((w_intra - w_hat).pow(2).mean()) < 0.05 * float(w_intra.pow(2).mean())

        # Packed micro-IR stream sizes must match lower_codec_expr(decode).inputs block_bytes exactly.
        _, offs = co.pack_codec_streams_for_micro_ir(w_intra, expr)
        sz_by_nm = {nm: sz for nm, _off, sz in offs}
        n_blocks = (w_intra.shape[0] * w_intra.shape[1]) // 64
        dec_prog = lower_codec_expr(expr, direction="decode", skip_fwht=False)
        for sp in dec_prog.inputs:
            if sp.is_scalar or sp.role == "global_scale":
                continue
            assert sp.name in sz_by_nm, f"{tag}: missing stream {sp.name}"
            assert sz_by_nm[sp.name] == n_blocks * sp.block_bytes, (
                f"{tag}.{sp.name}: packed={sz_by_nm[sp.name]} vs spec={n_blocks * sp.block_bytes}"
            )

        # Both decode and encode AIR64 (coherent=False & True) must assemble & pass air-validate.
        lay = codec_page_layout(expr)
        for direction in ("encode", "decode"):
            prog = lower_codec_expr(expr, direction=direction, skip_fwht=True, wire_page_mode=True)
            for coh in (False, True):
                kname = f"k_{tag}_{direction}_{int(coh)}"
                bmap, bty = {}, {}
                lines = [f"define void @{kname}(i8 addrspace(1)* %page, float addrspace(1)* %io, i32 %lane) #0 {{", "entry:"]
                for nm, _dt, _bb, off, _al in lay.stream_specs:
                    lines.append(f"  %sp_{nm} = getelementptr inbounds i8, i8 addrspace(1)* %page, i64 {off}")
                    bmap[nm], bty[nm] = f"%sp_{nm}", "i8"
                if direction == "encode":
                    lines.append("  %in_a = load float, float addrspace(1)* %io, align 4")
                    lines.append("  %in_b = load float, float addrspace(1)* %io, align 4")
                    lines.append(
                        emit_codec_air_ssa(
                            prog, "c", coherent=coh, lane_var="%lane", in_pair=("%in_a", "%in_b"), buf_map=bmap, buf_types=bty
                        )
                    )
                else:
                    lines.append(emit_codec_air_ssa(prog, "c", coherent=coh, lane_var="%lane", buf_map=bmap, buf_types=bty))
                    lines.append("  store float %c_out_a, float addrspace(1)* %io, align 4")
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

    mlib = ae.compile_air_metallib(mb.build_ir(), cap)
    assert len(mlib) > 0


def test_pbt_abi_rate_invariant_across_compositional_trees_03_l32() -> None:
    """Property-based ABI-rate invariant across randomized BlockSplitSum/Residual/MixedRadix/Ozaki trees."""
    rng = _SplitMix64(0xC0DEC032)
    torch.manual_seed(32)
    w = torch.randn(16, 256, dtype=torch.float32)
    n_elems = int(w.numel())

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
    )
    splits_pool: tuple[tuple[int, ...], ...] = ((32, 32), (16, 48), (48, 16), (16, 16, 32), (16, 24, 24), (8, 24, 32))
    mr_pool: tuple[ca.CodecExpr, ...] = (
        ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=2, base_a=1, base_w=5, q_a_max=127, q_w_max=2, k_window=64),
        ca.MixedRadixPack(ca.ATOM_INT8, row_pack=2, col_pack=2, base_a=5, base_w=5, q_a_max=2, q_w_max=2, k_window=64),
        ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=3, base_a=1, base_w=3, q_a_max=127, q_w_max=1, k_window=64, unsigned_intra_block=True),
        ca.MixedRadixPack(ca.ATOM_INT8, row_pack=1, col_pack=2, base_a=1, base_w=7, q_a_max=127, q_w_max=3, k_window=64, carry_free_mma=False, lane_radices=(7, 7), hw_w_bits=8),
    )
    oz_pool: tuple[ca.CodecExpr, ...] = (
        ca.OzakiCrtCode(moduli=(251, 241), mantissa_bits=12, unsigned_intra_block=False),
        ca.OzakiCrtCode(moduli=(251, 241, 239), mantissa_bits=16, unsigned_intra_block=False),
        ca.OzakiCrtCode(moduli=(251, 241, 239), mantissa_bits=16, unsigned_intra_block=True),
    )

    generated: list[ca.CodecExpr] = [*mr_pool, *oz_pool]
    for idx in range(36):
        kind = idx % 4
        if kind == 0:
            ws = rng.choice(splits_pool)
            strata = tuple(ca.BlockStratum(f"s{j}", width, rng.choice(leaf_pool)) for j, width in enumerate(ws))
            expr: ca.CodecExpr = ca.BlockSplitSum(strata)
        elif kind == 1:
            base = rng.choice((ca.ATOM_INT4, ca.ATOM_FP4_E2M1, ca.ATOM_INT6))
            res = rng.choice((ca.ATOM_INT4, ca.ATOM_INT8, ca.ATOM_FP4_E2M1))
            expr = ca.ResidualCode(base, res)
        elif kind == 2:
            bulk = rng.choice((ca.ATOM_INT4, ca.ATOM_FP4_E2M1, ca.ATOM_INT6, ca.StreamLutCode(bits_per_index=2, stages=1, codebook_codomain="int8")))
            out = rng.choice((ca.ATOM_WIRE_BF16, ca.ATOM_FP8_E4M3, ca.ATOM_INT8))
            expr = ca.SparseOutlierSplit(bulk=bulk, outlier=out, k_outliers=int(rng.choice((1, 2, 4))), block_size=64)
        else:
            ws = rng.choice(((32, 32), (16, 48)))
            expr = ca.OrthoWrap(
                ca.RAD_FWHT64_BASIS,
                ca.BlockSplitSum(tuple(ca.BlockStratum(f"s{j}", width, rng.choice(leaf_pool)) for j, width in enumerate(ws))),
            )
        generated.append(expr)

    for expr in generated:
        _w_hat, packed_bytes = co.dequant_packed_codec_expr(w, expr)
        model_bytes_per_elem = ca.effective_bpe(expr) / 8.0
        actual_bytes_per_elem = float(packed_bytes) / float(n_elems)
        # Allow bounded per-stratum/per-block scale header + global scalar slack (<= 0.125 B/elem = 1 bpe),
        # strictly rejecting any 2x full-64-lane stratum bloat or mispriced stream.
        alignment_slack = 0.125 + (64.0 / float(n_elems))
        assert actual_bytes_per_elem <= model_bytes_per_elem + alignment_slack, (
            f"ABI-rate violation for {expr.label()}: actual={actual_bytes_per_elem * 8:.3f} bpe "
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
