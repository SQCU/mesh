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


def _run_sm120_encode_only_vec64(cu_fn_src: str, fn_name: str, x64: torch.Tensor) -> torch.Tensor:
    """Compile and execute emitted SM120 CUDA codec device function on live CUDA GPU and read 64 BF16 output lanes."""
    from mesh_compiler.sm120_nvrtc_runtime import (
        CudaDriverBinding,
        NvrtcBinding,
        pack_kernel_args,
    )

    src = (
        '#include "sm120_monoid_common.cuh"\n\n'
        + cu_fn_src
        + f'\nextern "C" __global__ void run_{fn_name}(const float* __restrict__ x, uint16_t* __restrict__ out) {{\n'
        + "    unsigned int lane = threadIdx.x & 31U;\n"
        + "    float a = x[2U * lane], b = x[2U * lane + 1U];\n"
        + f"    {fn_name}(a, b, out, lane);\n"
        + "}\n"
    )
    nvrtc = NvrtcBinding()
    drv = CudaDriverBinding()
    drv.ensure_context()
    cubin = nvrtc.compile_to_cubin(src, arch="sm_120a")
    mod, fn = drv.load_module_data(cubin, f"run_{fn_name}")
    try:
        with allow_compiler_frontend("test_02_l20_cuda"):
            x_d = x64.to(device="cuda", dtype=torch.float32).contiguous()
            out_d = torch.zeros((64,), device="cuda", dtype=torch.uint16)
            drv.launch_kernel(fn, (1, 1, 1), (32, 1, 1), pack_kernel_args(("ptr", "ptr"), (x_d, out_d)), smem_bytes=0)
            torch.cuda.synchronize()
            return out_d.view(torch.bfloat16).to(torch.float32).cpu()
    finally:
        drv.unload_module(mod)


def test_rademacher_fwht_adjoint_inner_product_duality_02_l20() -> None:
    """Verify <(HS)x, y> == <x, (SH)y> and (HS)x != (SH)x across randomized non-constant rad_sign_mask on host, live AIR GPU, and live SM120 CUDA."""
    has_mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    has_cuda = bool(torch.cuda.is_available())
    with allow_compiler_frontend("test_02_l20_seed"):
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

        with allow_compiler_frontend("test_02_l20_host"):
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

        # 2. Live Apple Metal GPU AIR64 forward (HS) vs adjoint (SH)
        if has_mps:
            hs_x_gpu = _run_air_encode_only_vec64(fwd_expr, x)
            sh_y_gpu = _run_air_encode_only_vec64(adj_expr, y)
            with allow_compiler_frontend("test_02_l20_mps_check"):
                assert torch.allclose(hs_x_gpu, hs_x_ref, atol=3e-2, rtol=3e-2)
                assert torch.allclose(sh_y_gpu, sh_y_ref, atol=3e-2, rtol=3e-2)
                ip_lhs_gpu = float(torch.dot(hs_x_gpu, y).item())
                ip_rhs_gpu = float(torch.dot(x, sh_y_gpu).item())
                assert abs(ip_lhs_gpu - ip_rhs_gpu) < 2e-2 * scale_xy

        # 3. CUDA SM120 emission distinguishes pre-butterfly (HS) vs post-butterfly (SH) sign twist
        # Use identical function name so comparison checks emitted body ordering, not symbol name.
        cu_fwd = emit_codec_cuda(lower_codec_expr(fwd_expr, direction="encode", wire_page_mode=True), "orth_fn")
        cu_adj = emit_codec_cuda(lower_codec_expr(adj_expr, direction="encode", wire_page_mode=True), "orth_fn")
        assert cu_fwd != cu_adj and "__device__" in cu_fwd and "__device__" in cu_adj
        # Forward (HS): sign twist appears BEFORE butterfly; Adjoint (SH): sign twist appears AFTER butterfly.
        assert cu_fwd.index("sm120_rad_sign_flip_pair") < cu_fwd.index("fwht64_warp_pair")
        assert cu_adj.index("sm120_rad_sign_flip_pair") > cu_adj.index("fwht64_warp_pair")

        # 4. Live SM120 CUDA NVRTC execution of the exact emitted kernels verifies <(HS)x, y> == <x, (SH)y> and (HS)x != (SH)x
        if has_cuda:
            hs_x_cu = _run_sm120_encode_only_vec64(cu_fwd, "orth_fn", x)
            sh_y_cu = _run_sm120_encode_only_vec64(cu_adj, "orth_fn", y)
            sh_x_cu = _run_sm120_encode_only_vec64(cu_adj, "orth_fn", x)
            with allow_compiler_frontend("test_02_l20_cuda_check"):
                assert torch.allclose(hs_x_cu, hs_x_ref, atol=3e-2, rtol=3e-2)
                assert torch.allclose(sh_y_cu, sh_y_ref, atol=3e-2, rtol=3e-2)
                ip_lhs_cu = float(torch.dot(hs_x_cu, y).item())
                ip_rhs_cu = float(torch.dot(x, sh_y_cu).item())
                assert abs(ip_lhs_cu - ip_rhs_cu) < 2e-2 * scale_xy
                assert float((hs_x_cu - sh_x_cu).norm().item()) > 0.1 * float(x.norm().item())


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

    # 4. RoPE transposed adjoint (including non-default block_size=32) AND PERM / ROTATION round-trip losslessly
    for rope_bs in (2, 32):
        rope_ob = OrthoBasis(OrthoKind.ROPE, -1, rope_bs, 0, "theta_q", 0, 1.0)
        rope_fwd_bt = rope_ob.to_basis_type(is_transposed=False)
        rope_adj_bt = rope_ob.to_basis_type(is_transposed=True)
        assert isinstance(rope_fwd_bt, RopeBasis) and rope_fwd_bt.block_size == rope_bs
        assert isinstance(rope_adj_bt, RopeBasis) and rope_adj_bt.block_size == rope_bs
        assert basis_type_to_ortho_basis(rope_fwd_bt) == (rope_ob, False)
        assert basis_type_to_ortho_basis(rope_adj_bt) == (rope_ob, True)
        assert adjoint_basis(rope_fwd_bt) == rope_adj_bt and adjoint_basis(rope_adj_bt) == rope_fwd_bt
    for gen_ob in (
        OrthoBasis(OrthoKind.PERM, -1, 64, 7, "perm_0", 0, 1.0),
        OrthoBasis(OrthoKind.ROTATION, -1, 32, 13, "rot_0", 0, 1.0),
    ):
        for tr in (False, True):
            g_bt = gen_ob.to_basis_type(is_transposed=tr)
            assert g_bt != IDENTITY_BASIS_TYPE
            assert basis_type_to_ortho_basis(g_bt) == (gen_ob, tr)
            assert basis_type_to_ortho_basis(adjoint_basis(g_bt)) == (gen_ob, not tr)

    # 5. PhysicalEdgeRepr.from_codec preserves transposed Rademacher OrthoWrap + DiagonalGauge
    expr = ca.OrthoWrap(ca.antithetic_fwht64_basis(11), ca.DiagonalGauge(ca.ATOM_INT4, alpha=0.75, folded_into_norm=False), is_transposed=True)
    st = PhysicalEdgeRepr.from_codec(expr)
    assert isinstance(st.basis, Fwht64Basis) and st.basis.walsh_row == 11 and st.basis.is_transposed is True
    assert isinstance(st.gauge, DiagGauge) and st.gauge.alpha == 0.75


def test_antithetic_walsh_row_chain_preservation_and_mse_scaling_02_l27_l28() -> None:
    """Verify 6-var bent antithetic family, L=8 live GPU chain preservation with 0 seams, and true executed sequential MSE reduction vs row-0 control."""
    from mesh_compiler.abi_schema import walsh_row_mask64

    # 0. Exhaustive mathematical verification of 6-variable Maiorana-McFarland bent spectrum:
    # Every r in 1..63 has exact flat Walsh magnitude 8 everywhere, and every pair in 0..7 is bent.
    def _walsh_abs_set(mask: int) -> set[int]:
        v = [-1 if ((mask >> i) & 1) else 1 for i in range(64)]
        step = 1
        while step < 64:
            for i in range(0, 64, 2 * step):
                for j in range(step):
                    a, b = v[i + j], v[i + j + step]
                    v[i + j], v[i + j + step] = a + b, a - b
            step *= 2
        return {abs(x) for x in v}

    all_masks = [walsh_row_mask64(r) for r in range(64)]
    assert all_masks[0] == 0 and len(set(all_masks)) == 64
    for r in range(1, 64):
        assert _walsh_abs_set(all_masks[r]) == {8}, f"walsh_row_mask64({r}) is not a 6-var bent function"
    for r1 in range(8):
        for r2 in range(r1 + 1, 8):
            assert _walsh_abs_set(all_masks[r1] ^ all_masks[r2]) == {8}, f"pair ({r1},{r2}) XOR is not bent"

    depth = 8
    m_dim, d_dim = 16, 128
    # Build an 8-layer Hadamard-hoisted linear chain with LUT4_16 Hadamard weights (interior edges unpinned).
    w_codec = ca.OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_LUT4_16)
    def _build_chain(pin_all_row0: bool) -> MeshIRGraph:
        vals: dict[str, IRValue] = {"h0": IRValue("h0", (m_dim, d_dim), 0, m_dim * d_dim * 2, buf_kind=1)}
        nds: list[IRNode] = []
        for l_idx in range(depth):
            w_nm = f"w{l_idx}"
            out_nm = f"h{l_idx + 1}"
            vals[w_nm] = IRValue(w_nm, (d_dim, d_dim), 0, d_dim * d_dim * 2, buf_kind=0, codec_expr=w_codec)
            vals[out_nm] = IRValue(out_nm, (m_dim, d_dim), 0, m_dim * d_dim * 2, buf_kind=1)
            nds.append(
                IRNode(
                    kind=MG_OP_LINEAR, mg_dtype=0, inputs=[f"h{l_idx}", w_nm], outputs=[out_nm],
                    u=[m_dim, d_dim, d_dim, 0, 0, 0, 0, 0],
                    attrs={"node_id": f"lin_{l_idx}", "layer_idx": 0 if pin_all_row0 else l_idx},
                    op=ContractOp(),
                )
            )
        return MeshIRGraph(values=vals, nodes=nds)

    solved = compile_to_solved_tile_graph(_build_chain(pin_all_row0=False), M5_MAX_NODE, output_names=(f"h{depth}",))
    solved_r0 = compile_to_solved_tile_graph(_build_chain(pin_all_row0=True), M5_MAX_NODE, output_names=(f"h{depth}",))

    contract_ops = [op for op in solved.ops if op.tile_program is not None and isinstance(op.tile_program.op, ContractOp)]
    assert len(contract_ops) == depth
    walsh_rows = [int(dict(op.attrs).get("walsh_row", -1)) for op in contract_ops]
    assert walsh_rows == list(range(depth)), f"Expected distinct antithetic walsh_rows 0..{depth - 1}, got {walsh_rows}"
    r0_rows = [int(dict(op.attrs).get("walsh_row", -1)) for op in solved_r0.ops if op.tile_program is not None and isinstance(op.tile_program.op, ContractOp)]
    assert r0_rows == [0] * depth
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

    # Execute BOTH the antithetic 8-layer chain AND the all-row-0 control on LIVE M5 Max GPU with shared near-identity structured weights!
    with allow_compiler_frontend("test_02_l27_l28_gpu"):
        torch.manual_seed(777)
        # Shared near-identity structured weight across layers so identical-basis row-0 bias accumulates coherently across the executed chain.
        w_base = (torch.eye(d_dim, dtype=torch.float32) * 0.92 + torch.randn(d_dim, d_dim, dtype=torch.float32) * (0.25 / math.sqrt(float(d_dim)))).to(torch.bfloat16).contiguous()
        params: dict[str, torch.Tensor] = {f"w{l_idx}": w_base for l_idx in range(depth)}
        x_in = torch.randn(m_dim, d_dim, dtype=torch.bfloat16) * 0.5
        cur_ref = x_in.float()
        for l_idx in range(depth):
            cur_ref = cur_ref @ params[f"w{l_idx}"].float().T
        y_ref = cur_ref

    cg_anti = CompiledMetalSolvedGraph(solved, param_tensors=params)
    cg_r0 = CompiledMetalSolvedGraph(solved_r0, param_tensors=params)
    y_gpu_anti = cg_anti(x_in)
    y_gpu_r0 = cg_r0(x_in)
    if isinstance(y_gpu_anti, (tuple, list)): y_gpu_anti = y_gpu_anti[0]
    if isinstance(y_gpu_r0, (tuple, list)): y_gpu_r0 = y_gpu_r0[0]
    with allow_compiler_frontend("test_02_l27_l28_check"):
        rel_mse_anti_gpu = float((y_gpu_anti.float() - y_ref).pow(2).mean().item() / y_ref.pow(2).mean().item())
        rel_mse_r0_gpu = float((y_gpu_r0.float() - y_ref).pow(2).mean().item() / y_ref.pow(2).mean().item())
        assert rel_mse_anti_gpu < rel_mse_r0_gpu * 0.75, f"Live 8-layer GPU antithetic MSE ({rel_mse_anti_gpu:.4f}) must strictly beat all-row-0 control ({rel_mse_r0_gpu:.4f})"

    # True executed sequential 16-layer residual chain: h_{l+1} = h_l + alpha * (h_l @ W_l^T), feeding each layer's quantized output into the next!
    with allow_compiler_frontend("test_02_l28_mse_scaling"):
        torch.manual_seed(99)
        l_chain = 16
        w_shared = torch.randn(d_dim, d_dim, dtype=torch.float32) * (1.0 / math.sqrt(float(d_dim)))
        u_sp = torch.ones(d_dim, 1, dtype=torch.float32) * 0.15
        w_struct = w_shared + u_sp @ u_sp.T
        alpha_step = 0.08
        h_ref = torch.randn(32, d_dim, dtype=torch.float32)
        h_corr = h_ref.clone()
        h_anti = h_ref.clone()
        for l_idx in range(l_chain):
            w_hat_0, _ = co.dequant_packed_codec_expr(w_struct, ca.OrthoWrap(ca.antithetic_fwht64_basis(0), ca.ATOM_INT4))
            w_hat_l, _ = co.dequant_packed_codec_expr(w_struct, ca.OrthoWrap(ca.antithetic_fwht64_basis(l_idx), ca.ATOM_INT4))
            h_ref = h_ref + alpha_step * (h_ref @ w_struct.T)
            h_corr = h_corr + alpha_step * (h_corr @ w_hat_0.T)
            h_anti = h_anti + alpha_step * (h_anti @ w_hat_l.T)
        mse_corr = float((h_corr - h_ref).pow(2).mean().item())
        mse_anti = float((h_anti - h_ref).pow(2).mean().item())
        assert mse_anti < mse_corr / 3.0, f"Executed sequential 16-layer antithetic MSE ({mse_anti:.6f}) must be < 1/3 of correlated row-0 MSE ({mse_corr:.6f})"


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
    # Also exercise tensor-valued activation_stats map directly (must not trigger ambiguous Tensor bool error!)
    bundle_cal_tensor = co.pack_weights_for_solved_graph(solved, {"w": w_out.to(torch.bfloat16)}, activation_stats={"w": act_rms})
    bundle_un = co.pack_weights_for_solved_graph(solved, {"w": w_out.to(torch.bfloat16)})
    assert torch.equal(bundle_cal.packed_tensors["w"], bundle_cal_tensor.packed_tensors["w"])
    assert not torch.equal(bundle_cal.packed_tensors["w"], bundle_un.packed_tensors["w"])
    cg = CompiledMetalSolvedGraph(solved, param_tensors={"w": w_out.to(torch.bfloat16)}, packed_weights=bundle_cal)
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


def test_shared_weight_multi_consumer_frame_coherence_order_independent_02_l39_l40() -> None:
    """Shared weight W consumed by Identity-frame op and FWHT64-frame op (both orders) yields identical, numerically exact live GPU outputs."""
    from mesh_compiler.graph_lowering_dp import HAD64_BF16_STATE, STD_BF16_STATE

    with allow_compiler_frontend("test_02_l39_l40_setup"):
        torch.manual_seed(3940)
        m_dim, n_dim, k_dim = 32, 128, 128
        x_id = torch.randn(m_dim, k_dim, dtype=torch.bfloat16)
        x_had_raw = torch.randn(m_dim, k_dim, dtype=torch.bfloat16)
        w_shared = (torch.randn(n_dim, k_dim, dtype=torch.float32) * (1.0 / math.sqrt(k_dim))).to(torch.bfloat16)
        ref_id = x_id.float() @ w_shared.float().T
        ref_had = x_had_raw.float() @ w_shared.float().T

    def _build_and_run(reverse_order: bool) -> tuple[Any, Any, torch.Tensor, torch.Tensor]:
        n_id = IRNode(
            kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x_id", "w_shared"], outputs=["y_id"],
            u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0],
            attrs={"node_id": "lin_id", "weight_codec": ca.ATOM_WIRE_BF16},
            op=ContractOp(),
        )
        n_had = IRNode(
            kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x_had", "w_shared"], outputs=["y_had"],
            u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0],
            attrs={"node_id": "lin_had", "weight_codec": ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_WIRE_BF16)},
            op=ContractOp(),
        )
        nodes = [n_had, n_id] if reverse_order else [n_id, n_had]
        g = MeshIRGraph(
            values={
                "x_id": IRValue("x_id", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
                "x_had": IRValue("x_had", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
                "w_shared": IRValue("w_shared", (n_dim, k_dim), 0, n_dim * k_dim * 2, buf_kind=0),
                "y_id": IRValue("y_id", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
                "y_had": IRValue("y_had", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
            },
            nodes=nodes,
        )
        solved = compile_to_solved_tile_graph(
            g, M5_MAX_NODE, input_names=("x_id", "x_had"), output_names=("y_id", "y_had"),
        )
        bundle = co.pack_weights_for_solved_graph(solved, {"w_shared": w_shared})
        cg = CompiledMetalSolvedGraph(solved, param_tensors={"w_shared": w_shared}, packed_weights=bundle)
        outs = cg(x_id, x_had_raw)
        assert isinstance(outs, (tuple, list)) and len(outs) == 2
        return solved, bundle, outs[0].float(), outs[1].float()

    s_fwd, b_fwd, y_id_fwd, y_had_fwd = _build_and_run(reverse_order=False)
    s_rev, b_rev, y_id_rev, y_had_rev = _build_and_run(reverse_order=True)

    # Both orders must detect the shared-weight conflict, emit identical deterministic variant edge sets, and account VRAM.
    assert len(s_fwd.dp_plan.shared_weight_conflicts) == 1
    assert s_fwd.dp_plan.shared_weight_conflicts[0][0] == "w_shared"
    assert s_fwd.dp_plan.shared_weight_conflicts[0][1] == 2
    assert set(s_fwd.weight_edges) == set(s_rev.weight_edges)
    assert len(s_fwd.weight_edges) == 2
    assert len(b_fwd.frame_variants) == 2 and b_fwd.frame_variants == b_rev.frame_variants
    assert b_fwd.packed_bytes == 2 * (n_dim * k_dim * 2)

    with allow_compiler_frontend("test_02_l39_l40_check"):
        for tag, y_id, y_had in (("fwd", y_id_fwd, y_had_fwd), ("rev", y_id_rev, y_had_rev)):
            rel_id = float((y_id - ref_id).norm() / ref_id.norm().clamp_min(1e-6))
            rel_had = float((y_had - ref_had).norm() / ref_had.norm().clamp_min(1e-6))
            assert rel_id < 0.02, f"{tag} Identity consumer rel_err={rel_id:.4f}"
            assert rel_had < 0.02, f"{tag} FWHT64 consumer rel_err={rel_had:.4f}"
        # Strict order-independence on live GPU outputs
        assert torch.allclose(y_id_fwd, y_id_rev, atol=1e-4, rtol=1e-4)
        assert torch.allclose(y_had_fwd, y_had_rev, atol=1e-4, rtol=1e-4)

    # Also verify Option (a) under tight VRAM budget: same input frame, differing output frames -> shared image + epilogue seam.
    g_out_diff = MeshIRGraph(
        values={
            "x0": IRValue("x0", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
            "x1": IRValue("x1", (m_dim, k_dim), 0, m_dim * k_dim * 2, buf_kind=1),
            "w_s": IRValue("w_s", (n_dim, k_dim), 0, n_dim * k_dim * 2, buf_kind=0),
            "y0": IRValue("y0", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
            "y1": IRValue("y1", (m_dim, n_dim), 0, m_dim * n_dim * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x0", "w_s"], outputs=["y0"], u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0], attrs={"node_id": "c0", "weight_codec": ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_WIRE_BF16)}, op=ContractOp()),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x1", "w_s"], outputs=["y1"], u=[m_dim, n_dim, k_dim, 0, 0, 0, 0, 0], attrs={"node_id": "c1", "weight_codec": ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_WIRE_BF16)}, op=ContractOp()),
        ],
    )
    solved_a = compile_to_solved_tile_graph(
        g_out_diff, M5_MAX_NODE, input_names=("x0", "x1"), output_names=("y0", "y1"),
        pinned_edge_states={"y0": STD_BF16_STATE, "y1": HAD64_BF16_STATE},
        memory_budget_bytes=n_dim * k_dim * 2 + 8192,
    )
    sw_led = solved_a.solver_ledger.get("shared_weight_frame_variants", "graph")
    assert isinstance(sw_led, dict) and sw_led.get("w_s", {}).get("mode") == "shared_image_plus_epilogue_seam"
    assert solved_a.weight_edges == ("w_s",)
    assert any(op.is_inserted_seam and op.out_edges == ("y1",) for op in solved_a.ops)

    # Verify _consumer_weight_frame_key distinguishes FWHT orientation (is_transposed) and block_size!
    from mesh_compiler.graph_lowering_dp import _consumer_weight_frame_key
    from mesh_compiler.tile_monoid_ir import LoweringISA
    st_hs = PhysicalEdgeRepr(basis=Fwht64Basis(0, RAD_FWHT64_BASIS.rad_sign_mask, block_size=64, is_transposed=False))
    st_sh = PhysicalEdgeRepr(basis=Fwht64Basis(0, RAD_FWHT64_BASIS.rad_sign_mask, block_size=64, is_transposed=True))
    st_b32 = PhysicalEdgeRepr(basis=Fwht64Basis(0, RAD_FWHT64_BASIS.rad_sign_mask, block_size=32, is_transposed=False))
    fk_hs = _consumer_weight_frame_key(STD_BF16_STATE, st_hs, None, None, LoweringISA.APPLE_NAX)
    fk_sh = _consumer_weight_frame_key(STD_BF16_STATE, st_sh, None, None, LoweringISA.APPLE_NAX)
    fk_b32 = _consumer_weight_frame_key(STD_BF16_STATE, st_b32, None, None, LoweringISA.APPLE_NAX)
    assert len({fk_hs, fk_sh, fk_b32}) == 3, "Frame key must distinguish (is_transposed, block_size) on FWHT frames"

    # Verify quantized packing honors OrthoWrap.is_transposed (distinct packed images, both accurately dequantizing W)
    with allow_compiler_frontend("test_02_l39_orthowrap_transpose"):
        torch.manual_seed(3901)
        w_tr = torch.randn(64, 64, dtype=torch.float32)
        c_fwd = ca.OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4, is_transposed=False)
        c_adj = ca.OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4, is_transposed=True)
        buf_fwd, _ = co.pack_codec_streams_for_micro_ir(w_tr, c_fwd)
        buf_adj, _ = co.pack_codec_streams_for_micro_ir(w_tr, c_adj)
        assert not torch.equal(buf_fwd, buf_adj), "OrthoWrap(is_transposed=False) and (is_transposed=True) must pack distinct bytes"
        rec_fwd, _ = co.dequant_packed_codec_expr(w_tr, c_fwd)
        rec_adj, _ = co.dequant_packed_codec_expr(w_tr, c_adj)
        assert float((rec_fwd - w_tr).norm() / w_tr.norm()) < 0.15
        assert float((rec_adj - w_tr).norm() / w_tr.norm()) < 0.15
        # Also verify BlockSplitSum inner OrthoWrap respects is_transposed
        bs_fwd = ca.BlockSplitSum((ca.BlockStratum(0, 32, ca.OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4, is_transposed=False)), ca.BlockStratum(32, 32, ca.ATOM_INT4)))
        bs_adj = ca.BlockSplitSum((ca.BlockStratum(0, 32, ca.OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4, is_transposed=True)), ca.BlockStratum(32, 32, ca.ATOM_INT4)))
        b_bs_fwd, _ = co.pack_codec_streams_for_micro_ir(w_tr, bs_fwd)
        b_bs_adj, _ = co.pack_codec_streams_for_micro_ir(w_tr, bs_adj)
        assert not torch.equal(b_bs_fwd, b_bs_adj), "BlockSplitSum inner OrthoWrap must honor is_transposed"
        r_bs_fwd, _ = co.dequant_packed_codec_expr(w_tr, bs_fwd)
        r_bs_adj, _ = co.dequant_packed_codec_expr(w_tr, bs_adj)
        assert float((r_bs_fwd - w_tr).norm() / w_tr.norm()) < 0.15
        assert float((r_bs_adj - w_tr).norm() / w_tr.norm()) < 0.15


def test_layout_morphism_swizzle_and_strided_lowering_sm120_and_air_02_l45() -> None:
    """Verify multi-stage LayoutMorphism.emit_swizzle_expr and strided TensorType.layout lower in SM120 and AIR."""
    from dataclasses import replace as dc_replace
    from mesh_compiler.air_emitter import AirModuleBuilder, _emit_air_swizzle_offset
    from mesh_compiler.contract_ir import MixedTensorDomain, TensorAtom, TensorContract
    from mesh_compiler.hardware_model import RTX_5090_NODE, find_air_toolchain
    from mesh_compiler.sm120_nvrtc_runtime import emit_smem_swizzle_fn
    from mesh_compiler.sm120_tc_jit import lower_tc_gemm_to_sm120_cuda
    from mesh_compiler.tile_monoid_ir import (
        LayoutMorphism, lift_contract_to_tile_ir, pass_elaborate_multi_stratum_domains, pass_select_pareto_tile_plans,
    )

    # 1. Multi-stage GF(2)^k swizzle lowers via LayoutMorphism.emit_swizzle_expr in both CUDA & AIR64
    l_s1 = LayoutMorphism((64, 64), (64, 1), elem_bytes=2, swizzle_bits=3, swizzle_base=4, swizzle_shift=7)
    l_s2 = LayoutMorphism((64, 64), (64, 1), elem_bytes=2, swizzle_bits=2, swizzle_base=4, swizzle_shift=9)
    l_multi = l_s1.compose(l_s2)
    assert len(l_multi.effective_swizzle_stages) == 2
    cuda_swz, cuda_tag = emit_smem_swizzle_fn("tc_swz_multi", l_multi)
    assert cuda_tag == "swz_m2_xor" and ">> 9" in cuda_swz and ">> 7" in cuda_swz
    air_swz = _emit_air_swizzle_offset(l_multi, "%off_b", out_var="%off_swz")
    assert "lshr i32 %off_b, 9" in air_swz and "lshr i32 %off_b_swz_0, 7" in air_swz and "xor i32" in air_swz

    # 2. Custom strided/offset LayoutMorphism on A, B, O lowers cleanly into SM120 TC GEMM CUDA
    ec = TensorContract.from_matmul((64, 128), (128, 128), trans_a=False, trans_b=True, a_domain=MixedTensorDomain.uniform(128, TensorAtom.BF16), b_domain=MixedTensorDomain.uniform(128, TensorAtom.BF16))
    prog = lift_contract_to_tile_ir(ec)
    lay_a_slice = LayoutMorphism((64, 128), (256, 1), elem_bytes=2, offset_bytes=64 * 2)
    lay_o_stride = LayoutMorphism((64, 128), (192, 1), elem_bytes=2, offset_bytes=16 * 2)
    prog_strided = dc_replace(
        prog,
        inputs=(dc_replace(prog.inputs[0], layout=lay_a_slice), prog.inputs[1]),
        epilogue=dc_replace(prog.epilogue, out_type=dc_replace(prog.epilogue.out_type, layout=lay_o_stride)),
    )
    solved_p = pass_select_pareto_tile_plans(pass_elaborate_multi_stratum_domains(prog_strided, RTX_5090_NODE), RTX_5090_NODE)
    k_src = lower_tc_gemm_to_sm120_cuda(solved_p, plan=solved_p.selected_plan)
    assert "(int64_t)gr * 256 + gc" in k_src.cuda_source
    assert "+ 64" in k_src.cuda_source
    assert "(int64_t)r0 * 192" in k_src.cuda_source
    assert any(f.startswith("layout_a=") for f in k_src.features)
    assert any(f.startswith("layout_o=") for f in k_src.features)

    # 2b. Verify SM120 sparse-NVFP4 tail BF16 activation loader ALSO honors custom layout_a row stride (256, not K)
    sp_wc = ca.SparseOutlierSplit(2, 64, ca.ATOM_WIRE_BF16, ca.ATOM_FP4_E2M1)
    prog_sp = dc_replace(
        prog_strided,
        weight_codec=sp_wc,
        inputs=(dc_replace(prog.inputs[0], layout=lay_a_slice), dc_replace(prog.inputs[1], domain=MixedTensorDomain.from_codec_expr(sp_wc, 128))),
    )
    solved_sp = pass_select_pareto_tile_plans(pass_elaborate_multi_stratum_domains(prog_sp, RTX_5090_NODE), RTX_5090_NODE)
    k_sp = lower_tc_gemm_to_sm120_cuda(solved_sp, plan=solved_sp.selected_plan, weight_codec=sp_wc, act_codomain="bf16")
    assert "(int64_t)gr * (256) + gc" in k_sp.cuda_source
    assert "(int64_t)gr * K + gc" not in k_sp.cuda_source

    # 3. Custom strided/offset LayoutMorphism compiles to valid Apple AIR64 metallib
    from mesh_compiler.air_emitter import compile_air_metallib
    from mesh_compiler.solver_dispatch import _require_air_cap
    cap = _require_air_cap(M5_MAX_NODE)
    mb = AirModuleBuilder(cap, module_name="test_layout_air")
    mb.emit_nax_composed_gemm(
        "air_nax_strided_test", K=128, N=128, BM=32, BN=64, M_exact=64,
        layout_a=lay_a_slice, layout_o=lay_o_stride,
    )
    ir_txt = mb.build_ir()
    assert "mul nuw i64 %row0_64, 256" in ir_txt
    assert "add nuw i64 %x_off0, 64" in ir_txt
    assert "mul nuw i64 %row0_64, 192" in ir_txt
    assert "add nuw i64 %y_off0, 16" in ir_txt
    mlib = compile_air_metallib(ir_txt, cap)
    assert len(mlib) > 0


def test_zero_copy_index_map_pullbacks_and_basis_preservation_02_l46_l47() -> None:
    """Verify zero-copy LayoutMorphism pullbacks elide slice/transpose/broadcast/reshape on live GPU and orthogonal IndexMapOps preserve FWHT64 without seams."""
    from mesh_compiler.algebra import IndexMapOp
    from mesh_compiler.numerics_ir import MG_OP_ELEMENTWISE, MG_OP_TRANSPOSE

    with allow_compiler_frontend("test_02_l46_l47_setup"):
        torch.manual_seed(4647)
        w = (torch.randn(128, 128, dtype=torch.float32) * (1.0 / math.sqrt(128))).to(torch.bfloat16)

        # Case 1: Row slice X[32:96, :] @ W.T
        x_r = torch.randn(128, 128, dtype=torch.bfloat16)
        ref_r = x_r[32:96, :].float() @ w.float().T

        # Case 2: Col slice X[:, 64:192] @ W.T
        x_c = torch.randn(64, 256, dtype=torch.bfloat16)
        ref_c = x_c[:, 64:192].float() @ w.float().T

        # Case 3: 2D Transpose X.T @ W.T (X is [128, 64], X.T is [64, 128])
        x_t = torch.randn(128, 64, dtype=torch.bfloat16)
        ref_t = x_t.T.contiguous().float() @ w.float().T

        # Case 4: Row broadcast X_row[1, 128] -> [64, 128] @ W.T
        x_b = torch.randn(1, 128, dtype=torch.bfloat16)
        ref_b = x_b.expand(64, 128).float() @ w.float().T

        # Case 5: Reshape (2, 32, 128) -> (64, 128) @ W.T
        x_sh = torch.randn(2, 32, 128, dtype=torch.bfloat16)
        ref_sh = x_sh.reshape(64, 128).float() @ w.float().T

    def _run_pullback_case(name: str, x_in: torch.Tensor, dst_shape: tuple[int, ...], im_op: IndexMapOp, im_attrs: dict[str, Any], ref: torch.Tensor) -> None:
        src_sh = tuple(int(d) for d in x_in.shape)
        m_o, k_o = int(math.prod(dst_shape[:-1])), int(dst_shape[-1])
        g = MeshIRGraph(
            values={
                "x": IRValue("x", src_sh, 0, int(x_in.numel()) * 2, buf_kind=1),
                "x_v": IRValue("x_v", dst_shape, 0, int(math.prod(dst_shape)) * 2, buf_kind=1),
                "w": IRValue("w", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
                "y": IRValue("y", (m_o, 128), 0, m_o * 128 * 2, buf_kind=1),
            },
            nodes=[
                IRNode(kind=MG_OP_TRANSPOSE if im_op.kind == "transpose" else MG_OP_ELEMENTWISE, mg_dtype=0, inputs=["x"], outputs=["x_v"], u=[int(math.prod(dst_shape)), 0, 0, 0, 0, 0, 0, 0], attrs={"node_id": f"im_{name}", **im_attrs}, op=im_op),
                IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x_v", "w"], outputs=["y"], u=[m_o, 128, k_o, 0, 0, 0, 0, 0], attrs={"node_id": f"lin_{name}"}, op=ContractOp()),
            ],
        )
        solved = compile_to_solved_tile_graph(g, M5_MAX_NODE, input_names=("x",), output_names=("y",))
        # IndexMapOp MUST be elided -> 1 dispatch & 0 transient DRAM bytes!
        assert len(solved.ops) == 1, f"{name}: expected 1 op after pullback elision, got {[o.op_id for o in solved.ops]}"
        assert solved.page_table_plan.transient_peak_bytes == 0, f"{name}: expected 0 transient DRAM bytes, got {solved.page_table_plan.transient_peak_bytes}"
        assert solved.ops[0].in_edges[0] == "x"
        elided = solved.solver_ledger.get("elided_index_map_pullbacks", "graph")
        assert isinstance(elided, dict) and f"im_{name}" in elided
        cg = CompiledMetalSolvedGraph(solved, param_tensors={"w": w})
        y_gpu = cg(x_in)
        if isinstance(y_gpu, (tuple, list)):
            y_gpu = y_gpu[0]
        with allow_compiler_frontend(f"test_02_l46_chk_{name}"):
            rel_err = float((y_gpu.float() - ref).norm() / ref.norm().clamp_min(1e-6))
            assert rel_err < 0.02, f"{name}: live GPU rel_err={rel_err:.4f}"

    _run_pullback_case("row_slice", x_r, (64, 128), IndexMapOp(kind="slice", concat_dim=0), {"slice_dim": 0, "slice_start": 32}, ref_r)
    _run_pullback_case("row_slice_offset_attr", x_r, (64, 128), IndexMapOp(kind="slice", concat_dim=0), {"slice_dim": 0, "slice_offset": 32}, ref_r)
    _run_pullback_case("col_slice", x_c, (64, 128), IndexMapOp(kind="slice", concat_dim=1), {"slice_dim": 1, "slice_start": 64}, ref_c)
    _run_pullback_case("transpose", x_t, (64, 128), IndexMapOp(kind="transpose", perm=(1, 0)), {"perm": (1, 0)}, ref_t)
    _run_pullback_case("broadcast", x_b, (64, 128), IndexMapOp(kind="broadcast"), {}, ref_b)
    _run_pullback_case("reshape", x_sh, (64, 128), IndexMapOp(kind="reshape"), {}, ref_sh)

    # Unaligned last-axis slice with slice_offset=32 (as emitted by tile_graph_ad) MUST NOT preserve FWHT64!
    from mesh_compiler.graph_lowering_dp import _index_map_preserves_last_axis
    nd_unaligned = IRNode(kind=MG_OP_ELEMENTWISE, mg_dtype=0, inputs=["a"], outputs=["b"], attrs={"slice_dim": 1, "slice_offset": 32}, op=IndexMapOp(kind="slice", concat_dim=1))
    nd_aligned = IRNode(kind=MG_OP_ELEMENTWISE, mg_dtype=0, inputs=["a"], outputs=["b"], attrs={"slice_dim": 1, "slice_offset": 64}, op=IndexMapOp(kind="slice", concat_dim=1))
    v_src_sl = IRValue("a", (16, 128), 0, 16 * 128 * 2, buf_kind=1)
    v_dst_sl = IRValue("b", (16, 64), 0, 16 * 64 * 2, buf_kind=1)
    assert _index_map_preserves_last_axis(nd_unaligned.op, nd_unaligned, v_src_sl, v_dst_sl) is False
    assert _index_map_preserves_last_axis(nd_aligned.op, nd_aligned, v_src_sl, v_dst_sl) is True

    # 02 L47: Orthogonal 3D transpose (1, 0, 2) preserving the 64-element last axis MUST preserve FWHT64 with 0 IFWHT/FWHT seams!
    had_w = ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_LUT4_16)
    g_ortho = MeshIRGraph(
        values={
            "x": IRValue("x", (4, 16, 128), 0, 4 * 16 * 128 * 2, buf_kind=1),
            "w0": IRValue("w0", (128, 128), 0, 128 * 128 * 2, buf_kind=0, codec_expr=had_w),
            "h0": IRValue("h0", (4, 16, 128), 0, 4 * 16 * 128 * 2, buf_kind=1),
            "h0_t": IRValue("h0_t", (16, 4, 128), 0, 16 * 4 * 128 * 2, buf_kind=1),
            "w1": IRValue("w1", (128, 128), 0, 128 * 128 * 2, buf_kind=0, codec_expr=had_w),
            "y": IRValue("y", (16, 4, 128), 0, 16 * 4 * 128 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w0"], outputs=["h0"], u=[64, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin0", "layer_idx": 0}, op=ContractOp()),
            IRNode(kind=MG_OP_TRANSPOSE, mg_dtype=0, inputs=["h0"], outputs=["h0_t"], u=[64 * 128, 0, 0, 0, 0, 0, 0, 0], attrs={"node_id": "tr_ortho", "perm": (1, 0, 2)}, op=IndexMapOp(kind="transpose", perm=(1, 0, 2))),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["h0_t", "w1"], outputs=["y"], u=[64, 128, 128, 0, 0, 0, 0, 0], attrs={"node_id": "lin1", "layer_idx": 0}, op=ContractOp()),
        ],
    )
    solved_ortho = compile_to_solved_tile_graph(g_ortho, M5_MAX_NODE, input_names=("x",), output_names=("y",))
    tr_op = next(op for op in solved_ortho.ops if op.op_id == "tr_ortho")
    assert tr_op.in_state.is_fwht64 and tr_op.out_state.is_fwht64, f"Orthogonal transpose broke FWHT64: in={tr_op.in_state.pretty()}, out={tr_op.out_state.pretty()}"
    interior_seams = [op for op in solved_ortho.ops if op.is_inserted_seam and op.in_edges and op.in_edges[0] in ("h0", "h0_t")]
    assert not interior_seams, f"Orthogonal IndexMapOp must insert 0 interior IFWHT/FWHT seams, got {[s.op_id for s in interior_seams]}"

