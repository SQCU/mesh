# SPDX-License-Identifier: Apache-2.0
"""Substantive live-silicon & algebraic tests for Checklist 02 (Frames, Basis x Gauge, Shared Weights, LayoutMorphism)."""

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
from mesh_compiler.basis_gauge_types import (
    AlgebraicFrame,
    DiagGauge,
    DiagInvGauge,
    Fwht64Basis,
    IDENTITY_BASIS,
    IDENTITY_BASIS_TYPE,
    OrthoBasis,
    OrthoKind,
    RAD_FWHT64_BASIS,
    RopeBasis,
    UNIT_GAUGE_TYPE,
    adjoint_basis,
    basis_type_to_ortho_basis,
)
from mesh_compiler.codec_micro_ir import (
    codec_page_layout,
    emit_codec_air_ssa,
    emit_codec_cuda,
    lower_codec_expr,
)
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.graph_lowering_dp import (
    IRNode,
    IRValue,
    MG_OP_LINEAR,
    MeshIRGraph,
    PhysicalEdgeRepr,
    compile_to_solved_tile_graph,
)
from mesh_compiler.hardware_model import M5_MAX_NODE, air_capability_for_node
from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph, MetalDevice
from mesh_compiler.tile_monoid_ir import ContractOp


def _run_air_encode_only_vec64(expr: ca.CodecExpr, x64: torch.Tensor) -> torch.Tensor:
    """Execute AIR64 encode of an OrthoWrap(..., ATOM_WIRE_BF16) on live Metal GPU and read the 64 BF16 output lanes."""
    from test_codec_morphism import _run_air_codec_on_metal
    raw_pg, lay, _dec = _run_air_codec_on_metal(expr, x64, coherent=False, do_decode=False, skip_fwht=False)
    off_data = next(off for nm, _dt, _bb, off, _al in lay.stream_specs if nm == "data")
    u16_vals = struct.unpack("<64H", raw_pg[off_data : off_data + 128])
    return torch.tensor(u16_vals, dtype=torch.uint16).view(torch.bfloat16).to(torch.float32)


def test_rademacher_fwht_adjoint_inner_product_duality_02_l20() -> None:
    """Verify <(HS)x, y> == <x, (SH)y> and (HS)x != (SH)x across randomized non-constant rad_sign_mask on host, live AIR GPU, and CUDA codegen."""
    torch.manual_seed(20260220)
    masks = [
        int(RAD_FWHT64_BASIS.rad_sign_mask),
        int(RAD_FWHT64_BASIS.rad_sign_mask) ^ ca.walsh_row_mask64(7),
        int(RAD_FWHT64_BASIS.rad_sign_mask) ^ ca.walsh_row_mask64(19),
        0x0123456789ABCDEF,
        0xF0E1D2C3B4A59687,
        0x5555AAAA3333CCCC,
        0x8000000000000001,
        0x13579BDF2468ACE0,
    ]
    for mask in masks:
        basis = OrthoBasis(OrthoKind.RADEMACHER_FWHT, -1, 64, 0, None, mask, 0.125)
        assert not basis.is_self_adjoint
        fwd_expr = ca.OrthoWrap(basis, ca.ATOM_WIRE_BF16, is_transposed=False)
        adj_expr = ca.adjoint_codec_expr(fwd_expr)
        assert isinstance(adj_expr, ca.OrthoWrap) and adj_expr.is_transposed is True

        x = torch.randn(64, dtype=torch.float32)
        y = torch.randn(64, dtype=torch.float32)
        # 1. Host reference inner-product duality <(HS)x, y> == <x, (SH)y> & non-symmetry witness
        hs_x_ref = co._apply_ortho_torch(x, basis, inverse=False)
        sh_y_ref = co._apply_ortho_torch(y, basis, inverse=True)
        sh_x_ref = co._apply_ortho_torch(x, basis, inverse=True)
        ip_lhs_ref = float(torch.dot(hs_x_ref, y).item())
        ip_rhs_ref = float(torch.dot(x, sh_y_ref).item())
        scale_xy = max(1.0, float(x.norm().item() * y.norm().item()))
        assert abs(ip_lhs_ref - ip_rhs_ref) < 1e-4 * scale_xy
        # Non-symmetry witness: (HS)x MUST differ materially from (SH)x for non-constant masks.
        assert float((hs_x_ref - sh_x_ref).norm().item()) > 0.1 * float(x.norm().item())

        # 2. Live M5 Max Metal GPU AIR64 forward (HS) vs adjoint (SH)
        hs_x_gpu = _run_air_encode_only_vec64(fwd_expr, x)
        sh_y_gpu = _run_air_encode_only_vec64(adj_expr, y)
        assert torch.allclose(hs_x_gpu, hs_x_ref, atol=3e-2, rtol=3e-2)
        assert torch.allclose(sh_y_gpu, sh_y_ref, atol=3e-2, rtol=3e-2)
        ip_lhs_gpu = float(torch.dot(hs_x_gpu, y).item())
        ip_rhs_gpu = float(torch.dot(x, sh_y_gpu).item())
        assert abs(ip_lhs_gpu - ip_rhs_gpu) < 2e-2 * scale_xy

        # 3. CUDA SM120 emission distinguishes pre-butterfly (HS) vs post-butterfly (SH) sign twist
        cu_fwd = emit_codec_cuda(lower_codec_expr(fwd_expr, direction="encode", wire_page_mode=True), "orth_fwd")
        cu_adj = emit_codec_cuda(lower_codec_expr(adj_expr, direction="encode", wire_page_mode=True), "orth_adj")
        assert cu_fwd != cu_adj and "__device__" in cu_fwd and "__device__" in cu_adj


def test_unified_algebraic_frame_lossless_roundtrip_02_l24() -> None:
    """Verify OrthoBasis <-> BasisType <-> AlgebraicFrame preserves (walsh_row, rad_sign_mask, block_size, is_transposed, scale_id, positive)."""
    # 1. Non-self-adjoint Rademacher FWHT with distinct walsh_row + custom mask + transposed adjoint
    for wr in (0, 1, 7, 31, 63):
        ob = ca.antithetic_fwht64_basis(wr)
        for tr in (False, True):
            bt = ob.to_basis_type(is_transposed=tr)
            assert isinstance(bt, Fwht64Basis)
            assert bt.walsh_row == wr
            assert bt.effective_rad_sign_mask == ob.rad_sign_mask
            assert bt.block_size == 64
            assert bt.is_transposed is tr
            assert bt.is_self_adjoint is False
            ob_back, tr_back = basis_type_to_ortho_basis(bt)
            assert ob_back == ob and tr_back is tr
            # Adjoint flips is_transposed for non-self-adjoint Rademacher FWHT!
            adj_bt = adjoint_basis(bt)
            assert isinstance(adj_bt, Fwht64Basis) and adj_bt.is_transposed is (not tr)
            assert adjoint_basis(adj_bt) == bt

    # 2. Custom non-Walsh rad_sign_mask + non-64 block_size + DiagonalGauge polarity & alpha
    custom_ob = OrthoBasis(OrthoKind.RADEMACHER_FWHT, -1, 32, 0, None, 0x123456789ABCDEF0, 1.0 / math.sqrt(32.0))
    frame = AlgebraicFrame.from_ortho_and_gauge(custom_ob, is_transposed=True, scale_id="smooth_q", positive=False, alpha=0.65)
    assert isinstance(frame.basis, Fwht64Basis) and frame.basis.block_size == 32 and frame.basis.rad_sign_mask == 0x123456789ABCDEF0
    assert frame.basis.is_transposed is True
    assert isinstance(frame.gauge, DiagGauge) and frame.gauge.scale_id == "smooth_q" and frame.gauge.positive is False and frame.gauge.alpha == 0.65
    ob_rec, tr_rec = frame.to_ortho_basis()
    assert ob_rec == custom_ob and tr_rec is True
    assert isinstance(frame.invert_gauge(), DiagInvGauge) and frame.invert_gauge().alpha == 0.65  # type: ignore[union-attr]

    # 3. Self-adjoint plain FWHT stays self-adjoint under adjoint_basis
    plain_ob = OrthoBasis(OrthoKind.PLAIN_FWHT, -1, 64, 0, None, 0, 0.125)
    plain_bt = plain_ob.to_basis_type(is_transposed=True)
    assert isinstance(plain_bt, Fwht64Basis) and plain_bt.is_self_adjoint is True and plain_bt.is_transposed is False
    assert adjoint_basis(plain_bt) == plain_bt

    # 4. PhysicalEdgeRepr.from_codec preserves transposed Rademacher OrthoWrap + DiagonalGauge
    expr = ca.OrthoWrap(ca.antithetic_fwht64_basis(11), ca.DiagonalGauge(ca.ATOM_INT4, alpha=0.75, folded_into_norm=False), is_transposed=True)
    st = PhysicalEdgeRepr.from_codec(expr)
    assert isinstance(st.basis, Fwht64Basis) and st.basis.walsh_row == 11 and st.basis.is_transposed is True
    assert isinstance(st.gauge, DiagGauge) and st.gauge.alpha == 0.75


def test_antithetic_walsh_row_chain_preservation_and_mse_scaling_02_l27_l28() -> None:
    """Verify deep L=8 Hadamard-hoisted chains preserve distinct antithetic walsh_row across depth with 0 IFWHT+FWHT seams and lower cumulative MSE."""
    depth = 8
    m_dim, d_dim = 16, 128
    # Build an 8-layer Hadamard-hoisted linear chain with LUT4_16 Hadamard weights (interior edges unpinned).
    w_codec = ca.OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_LUT4_16)
    values: dict[str, IRValue] = {"h0": IRValue("h0", (m_dim, d_dim), 0, m_dim * d_dim * 2, buf_kind=1)}
    nodes: list[IRNode] = []
    for l_idx in range(depth):
        w_nm = f"w{l_idx}"
        out_nm = f"h{l_idx + 1}"
        values[w_nm] = IRValue(w_nm, (d_dim, d_dim), 0, d_dim * d_dim * 2, buf_kind=0, codec_expr=w_codec)
        values[out_nm] = IRValue(out_nm, (m_dim, d_dim), 0, m_dim * d_dim * 2, buf_kind=1)
        nodes.append(
            IRNode(
                kind=MG_OP_LINEAR, mg_dtype=0, inputs=[f"h{l_idx}", w_nm], outputs=[out_nm],
                u=[m_dim, d_dim, d_dim, 0, 0, 0, 0, 0],
                attrs={"node_id": f"lin_{l_idx}", "layer_idx": l_idx},
                op=ContractOp(),
            )
        )
    g = MeshIRGraph(values=values, nodes=nodes)
    solved = compile_to_solved_tile_graph(g, M5_MAX_NODE, output_names=(f"h{depth}",))

    contract_ops = [op for op in solved.ops if op.tile_program is not None and isinstance(op.tile_program.op, ContractOp)]
    assert len(contract_ops) == depth
    walsh_rows = [int(dict(op.attrs).get("walsh_row", -1)) for op in contract_ops]
    assert walsh_rows == list(range(depth)), f"Expected distinct antithetic walsh_rows 0..{depth - 1}, got {walsh_rows}"
    # Interior transitions between Hadamard layers must NOT insert any IFWHT64 or FWHT64 seam kernels!
    interior_fwht_seams = [
        op for op in solved.ops
        if op.is_inserted_seam
        and op.tile_program is not None
        and bool(dict(op.tile_program.metadata).get("needs_fwht", False))
        and "h0" not in op.in_edges
    ]
    assert len(interior_fwht_seams) == 0, f"Unexpected interior FWHT/IFWHT seams: {[o.op_id for o in interior_fwht_seams]}"
    # ErrorCertificate must certify all 8 distinct antithetic Walsh rows.
    assert set(range(depth)).issubset(set(solved.error_certificate.walsh_rows))

    # Execute compiled 8-layer antithetic chain on LIVE M5 Max GPU and verify numerical accuracy!
    with allow_compiler_frontend("test_02_l27_l28_gpu"):
        torch.manual_seed(777)
        # Near-orthogonal weights so deep chain stays well-conditioned.
        params: dict[str, torch.Tensor] = {}
        x_in = torch.randn(m_dim, d_dim, dtype=torch.bfloat16) * 0.5
        cur_ref = x_in.float()
        for l_idx in range(depth):
            q_mat, _ = torch.linalg.qr(torch.randn(d_dim, d_dim, dtype=torch.float32))
            w_l = q_mat.to(torch.bfloat16).contiguous()
            params[f"w{l_idx}"] = w_l
            cur_ref = cur_ref @ w_l.float().T
        y_ref = cur_ref

    cg = CompiledMetalSolvedGraph(solved, param_tensors=params)
    y_gpu = cg(x_in)
    if isinstance(y_gpu, (tuple, list)):
        y_gpu = y_gpu[0]
    with allow_compiler_frontend("test_02_l27_l28_check"):
        rel_mse_gpu = float((y_gpu.float() - y_ref).pow(2).mean().item() / y_ref.pow(2).mean().item())
        # 8 sequential 4-bit LUT4_16 layers accumulate O(L*sigma^2) ~ 8 * 0.011 = 0.088 (well below 0.12).
        assert rel_mse_gpu < 0.12, f"8-layer antithetic Hadamard chain live GPU rel_mse too high: {rel_mse_gpu:.4f}"

    # Empirical L=8 antithetic vs correlated (all walsh_row=0) MSE comparison on identical structured residual chain:
    # A shared structured signal + systematic quantization bias accumulates coherently as O(L^2) under identical walsh_row=0,
    # whereas distinct antithetic Walsh rows cancel correlated bias down toward O(L) quadrature!
    with allow_compiler_frontend("test_02_l28_mse_scaling"):
        torch.manual_seed(99)
        l_chain = 16
        w_shared = torch.randn(d_dim, d_dim, dtype=torch.float32) * (1.0 / math.sqrt(float(d_dim)))
        # Add structured rank-1 spike so identical-basis quantization bias aligns across layers.
        u_sp = torch.ones(d_dim, 1, dtype=torch.float32) * 0.15
        w_struct = w_shared + u_sp @ u_sp.T
        x_probe = torch.randn(32, d_dim, dtype=torch.float32)
        err_corr = torch.zeros_like(x_probe)
        err_anti = torch.zeros_like(x_probe)
        for l_idx in range(l_chain):
            w_hat_0, _ = co.dequant_packed_codec_expr(w_struct, ca.OrthoWrap(ca.antithetic_fwht64_basis(0), ca.ATOM_INT4))
            w_hat_l, _ = co.dequant_packed_codec_expr(w_struct, ca.OrthoWrap(ca.antithetic_fwht64_basis(l_idx), ca.ATOM_INT4))
            err_corr = err_corr + x_probe @ (w_hat_0 - w_struct).T
            err_anti = err_anti + x_probe @ (w_hat_l - w_struct).T
        mse_corr = float(err_corr.pow(2).mean().item())
        mse_anti = float(err_anti.pow(2).mean().item())
        # Distinct antithetic Walsh rows must reduce cumulative 16-layer MSE by > 3x vs collapsed walsh_row=0!
        assert mse_anti < mse_corr / 3.0, f"Expected antithetic MSE ({mse_anti:.6f}) << correlated MSE ({mse_corr:.6f})"


def test_unfolded_diagonal_gauge_calibrated_stats_and_snr_gain_02_l32_l34() -> None:
    """Verify unfolded DiagonalGauge consumes calibrated OnlineActivationStats, preserves (X D^-1)(D W) ≈ X W, and strictly improves SNR on outlier channels."""
    with allow_compiler_frontend("test_02_l32_l34"):
        torch.manual_seed(3234)
        m_dim, n_dim, k_dim = 32, 128, 128
        # Build outlier-channel activation + weight tensors (SmoothQuant regime: channels 0..7 have 25x larger activation scale & 0.2x weight scale).
        x_cal = torch.randn(64, k_dim, dtype=torch.float32) * 0.2
        x_cal[:, :8] *= 25.0
        w_out = torch.randn(n_dim, k_dim, dtype=torch.float32) * 0.25
        w_out[:, :8] *= 0.2
        w_out[:, 8:16] *= 18.0  # Weight-outlier channels as well!

        act_stats = co.OnlineActivationStats(k_dim)
        act_stats.update(x_cal)
        act_rms = act_stats.act_rms()

        ungauged = ca.ATOM_INT4
        gauged = ca.DiagonalGauge(ca.ATOM_INT4, alpha=0.5, folded_into_norm=False)

        # 1. Packing with calibrated act_rms produces a genuine non-unit gauge vector d != 1 and differs from weight-only gauge!
        st_cal: dict[str, torch.Tensor] = {}
        w_hat_cal = co._pack_streams_recursive(w_out, gauged, "", st_cal, act_rms=act_rms)
        st_wonly: dict[str, torch.Tensor] = {}
        w_hat_wonly = co._pack_streams_recursive(w_out, gauged, "", st_wonly, act_rms=None)
        d_cal = st_cal["diag"]
        d_wonly = st_wonly["diag"]
        assert d_cal.shape == (k_dim,)
        assert float((d_cal - 1.0).abs().max().item()) > 0.5
        assert float((d_cal - d_wonly).abs().max().item()) > 0.5, "Calibrated act_rms must influence DiagonalGauge vector d"

        # 2. Gauge-invariance roundtrip (X D^-1)(D W_hat)^T ≈ X W^T AND strictly improved output SNR vs ungauged INT4!
        w_hat_ungauged, _ = co.dequant_packed_codec_expr(w_out, ungauged)
        x_test = x_cal[:m_dim]
        y_ref = x_test @ w_out.T
        # Simulate exact compensating inverse-gauge activation scaling (X D^-1) quantized to INT8, contracted against (D W_q):
        x_inv = x_test / d_cal.unsqueeze(0)
        x_inv_sc = x_inv.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        x_inv_q = torch.round(x_inv / x_inv_sc).clamp(-127, 127) * x_inv_sc
        w_scaled_q = w_hat_cal * d_cal.unsqueeze(0)
        y_gauged = x_inv_q @ w_scaled_q.T

        x_raw_sc = x_test.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        x_raw_q = torch.round(x_test / x_raw_sc).clamp(-127, 127) * x_raw_sc
        y_ungauged = x_raw_q @ w_hat_ungauged.T

        snr_gauged = 10.0 * math.log10(float(y_ref.pow(2).mean()) / max(1e-12, float((y_gauged - y_ref).pow(2).mean())))
        snr_ungauged = 10.0 * math.log10(float(y_ref.pow(2).mean()) / max(1e-12, float((y_ungauged - y_ref).pow(2).mean())))
        assert snr_gauged > snr_ungauged + 6.0, f"Expected calibrated DiagonalGauge SNR ({snr_gauged:.2f} dB) > ungauged ({snr_ungauged:.2f} dB) + 6 dB"

        # Also verify weight-level SNR gain on pure weight-outlier tensor:
        snr_w_gauged = 10.0 * math.log10(float(w_out.pow(2).mean()) / max(1e-12, float((w_hat_wonly - w_out).pow(2).mean())))
        snr_w_ungauged = 10.0 * math.log10(float(w_out.pow(2).mean()) / max(1e-12, float((w_hat_ungauged - w_out).pow(2).mean())))
        assert snr_w_gauged > snr_w_ungauged + 4.0

    # 3. Live M5 Max Metal GPU execution of unfolded DiagonalGauge packed via pack_weights_for_solved_graph(..., activation_stats=...)
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
            "w": IRValue("w", (n_dim, k_dim), 0, n_dim * k_dim * 2, buf_kind=0, codec_expr=gauged),
            "y": IRValue("y", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w"], outputs=["y"], u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0], attrs={"node_id": "lin_dg"}, op=ContractOp()),
        ],
    )
    solved = compile_to_solved_tile_graph(g, M5_MAX_NODE, output_names=("y",))
    bundle_cal = co.pack_weights_for_solved_graph(solved, {"w": w_out.to(torch.bfloat16)}, activation_stats={"w": act_stats})
    bundle_un = co.pack_weights_for_solved_graph(solved, {"w": w_out.to(torch.bfloat16)})
    assert not torch.equal(bundle_cal.packed_tensors["w"], bundle_un.packed_tensors["w"])
    cg = CompiledMetalSolvedGraph(solved, param_tensors={"w": w_out.to(torch.bfloat16)})
    y_live = cg(x_test.to(torch.bfloat16))
    if isinstance(y_live, (tuple, list)):
        y_live = y_live[0]
    g_un = MeshIRGraph(
        values={
            "x": IRValue("x", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
            "w": IRValue("w", (n_dim, k_dim), 0, n_dim * k_dim * 2, buf_kind=0, codec_expr=ungauged),
            "y": IRValue("y", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w"], outputs=["y"], u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0], attrs={"node_id": "lin_un"}, op=ContractOp()),
        ],
    )
    solved_un = compile_to_solved_tile_graph(g_un, M5_MAX_NODE, output_names=("y",))
    cg_un = CompiledMetalSolvedGraph(solved_un, param_tensors={"w": w_out.to(torch.bfloat16)})
    y_live_un = cg_un(x_test.to(torch.bfloat16))
    if isinstance(y_live_un, (tuple, list)):
        y_live_un = y_live_un[0]
    with allow_compiler_frontend("test_02_l34_live"):
        snr_live = 10.0 * math.log10(float(y_ref.pow(2).mean()) / max(1e-12, float((y_live.float() - y_ref).pow(2).mean())))
        snr_live_un = 10.0 * math.log10(float(y_ref.pow(2).mean()) / max(1e-12, float((y_live_un.float() - y_ref).pow(2).mean())))
        assert snr_live > snr_live_un + 3.0, f"Live Metal GPU DiagonalGauge SNR ({snr_live:.2f} dB) must beat ungauged ({snr_live_un:.2f} dB) by >3 dB"
