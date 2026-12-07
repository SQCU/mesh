# SPDX-License-Identifier: Apache-2.0
"""SRAM-resident fused Apple AIR decode kernels for Gemma-4-E2B & AOT coded models.

Provides five zero-DRAM-roundtrip Metal AIR kernels compiled via AirModuleBuilder:
1. emit_decode_gemv_codec            - uint4/u32 coalesced AOT slut2b/slut4b/bf16 GEMV (B=1..8)
                                       with register-resident simd_shuffle LUT, optional fused
                                       pre-RMSNorm + FWHT64, and optional k_hi BF16 BlockSplitSum.
2. emit_sram_chained_geglu_ffn_decode - Single-kernel SRAM-chained FFN:
                                       pre-RMSNorm (+FWHT64) -> interleaved [W_gate, W_up] ->
                                       register GeGLU -> W_down strip partial y_part[tg, B, D].
3. emit_sram_fused_ple_and_postnorm  - Reduces y_part[0..n_tg] (+ optional RDMA peers) ->
                                       post_ffn_norm + residual + PLE(D->256->GeLU*e_l->D) +
                                       post_ple_norm + residual + layer_scalar.
4. emit_fused_lm_head_softcap_topk   - Final RMSNorm -> AOT coded lm_head (vocab_shard x D) ->
                                       softcap(30.0) -> per-TG top-K (no full-vocab logit write).
5. emit_fused_gemma4_mqa_had_kv_decode - MQA (8Q:1KV, D=256/512) decode attention with
                                         homomorphic FWHT64+INT4 or BF16 KV cache + split-K (m,l,O).
"""

from __future__ import annotations

import math
import struct
from typing import Any, Sequence

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _effective_rad_walsh_mask,
    _emit_fwht64_ssa,
    _emit_rad_sign_hoist,
    _f32_llvm_hex,
    _format_air_sig,
)

# Lloyd-Max optimal Gaussian quantizer codebooks (unit-variance)
LLOYD_MAX_2B: tuple[float, ...] = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
LLOYD_MAX_4B: tuple[float, ...] = (
    -2.7325930, -2.0690172, -1.6180499, -1.2562211,
    -0.9423364, -0.6567565, -0.3880470, -0.1284020,
     0.1284020,  0.3880470,  0.6567565,  0.9423364,
     1.2562211,  1.6180499,  2.0690172,  2.7325930,
)

_F32_ZERO = "0.000000e+00"
_F32_ONE = "1.000000e+00"


def _emit_gelu_tanh_ir(x: str, pfx: str) -> tuple[str, str]:
    c_sq = _f32_llvm_hex(math.sqrt(2.0 / math.pi))
    c_k = _f32_llvm_hex(0.044715)
    c_half = _f32_llvm_hex(0.5)
    c_n15 = _f32_llvm_hex(-15.0)
    c_p15 = _f32_llvm_hex(15.0)
    ir = (
        f"  %{pfx}_x2 = fmul fast float {x}, {x}\n"
        f"  %{pfx}_x3 = fmul fast float %{pfx}_x2, {x}\n"
        f"  %{pfx}_in = call fast float @air.fma.f32(float {c_k}, float %{pfx}_x3, float {x}) #11\n"
        f"  %{pfx}_sc0 = fmul fast float %{pfx}_in, {c_sq}\n"
        f"  %{pfx}_sc = call fast float @air.fast_clamp.f32(float %{pfx}_sc0, float {c_n15}, float {c_p15}) #11\n"
        f"  %{pfx}_th = call fast float @air.fast_tanh.f32(float %{pfx}_sc) #11\n"
        f"  %{pfx}_p1 = fadd fast float %{pfx}_th, {_F32_ONE}\n"
        f"  %{pfx}_hx = fmul fast float {x}, {c_half}\n"
        f"  %{pfx}_out = fmul fast float %{pfx}_hx, %{pfx}_p1\n"
    )
    return ir, f"%{pfx}_out"


def _emit_load_x_into_tg_sram(
    *,
    B: int,
    K: int,
    nsg: int,
    sm_x: str,
    sm_red: str,
    fuse_rms_norm: bool,
    fuse_fwht64: bool,
    eps: float = 1e-6,
    x_buf: str = "%X",
    gemma_norm: bool = False,
    apply_norm_weight: bool = False,
    w_norm_buf: str = "%NW",
    pfx: str = "ldx",
) -> str:
    """Load X[B, K] (bfloat) into TG SRAM [B * K x float] with optional RMSNorm + FWHT64.

    Requires K % 64 == 0 and nsg in (2, 4, 8). Leaves transformed floats in `sm_x`.
    """
    wg = nsg * 32
    lines: list[str] = []
    if fuse_fwht64:
        lines.append("  %lane2 = shl nuw i32 %lane, 1\n")
        lines.append(_emit_rad_sign_hoist((~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)))
    inv_k = _f32_llvm_hex(1.0 / float(K))
    eps_h = _f32_llvm_hex(eps)
    for bi in range(B):
        bp = f"{pfx}_b{bi}"
        row_off = bi * K
        if fuse_rms_norm:
            lines.append(
                f"  br label %{bp}_sq_hdr\n"
                f"{bp}_sq_hdr:\n"
                f"  %{bp}_k = phi i32 [ %tid, %{bp}_sq_pre ] , [ %{bp}_kn, %{bp}_sq_body ]\n"
            )
            # Rewrite cleanly with explicit pre-block
            lines.pop()
            lines.append(
                f"  br label %{bp}_sq_pre\n"
                f"{bp}_sq_pre:\n"
                f"  br label %{bp}_sq_hdr\n"
                f"{bp}_sq_hdr:\n"
                f"  %{bp}_k = phi i32 [ %tid, %{bp}_sq_pre ], [ %{bp}_kn, %{bp}_sq_body ]\n"
                f"  %{bp}_sq = phi float [ {_F32_ZERO}, %{bp}_sq_pre ], [ %{bp}_sqn, %{bp}_sq_body ]\n"
                f"  %{bp}_ok = icmp ult i32 %{bp}_k, {K}\n"
                f"  br i1 %{bp}_ok, label %{bp}_sq_body, label %{bp}_sq_done\n"
                f"{bp}_sq_body:\n"
                f"  %{bp}_k64 = zext i32 %{bp}_k to i64\n"
                f"  %{bp}_xi = add nuw i64 %{bp}_k64, {row_off}\n"
                f"  %{bp}_xp = getelementptr inbounds bfloat, bfloat addrspace(1)* {x_buf}, i64 %{bp}_xi\n"
                f"  %{bp}_xb = load bfloat, bfloat addrspace(1)* %{bp}_xp, align 2\n"
                f"  %{bp}_xf = fpext bfloat %{bp}_xb to float\n"
                f"  %{bp}_sp = getelementptr inbounds [{B * K} x float], [{B * K} x float] addrspace(3)* {sm_x}, i64 0, i64 %{bp}_xi\n"
                f"  store float %{bp}_xf, float addrspace(3)* %{bp}_sp, align 4\n"
                f"  %{bp}_sqn = call fast float @air.fma.f32(float %{bp}_xf, float %{bp}_xf, float %{bp}_sq) #11\n"
                f"  %{bp}_kn = add nuw i32 %{bp}_k, {wg}\n"
                f"  br label %{bp}_sq_hdr\n"
                f"{bp}_sq_done:\n"
                f"  %{bp}_sgsum = call fast float @air.simd_sum.f32(float %{bp}_sq) #15\n"
                f"  %{bp}_isl0 = icmp eq i32 %lane, 0\n"
                f"  br i1 %{bp}_isl0, label %{bp}_stsg, label %{bp}_stsg_dn\n"
                f"{bp}_stsg:\n"
                f"  %{bp}_sg64 = zext i32 %sg to i64\n"
                f"  %{bp}_rp = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_red}, i64 0, i64 %{bp}_sg64\n"
                f"  store float %{bp}_sgsum, float addrspace(3)* %{bp}_rp, align 4\n"
                f"  br label %{bp}_stsg_dn\n"
                f"{bp}_stsg_dn:\n"
                f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                f"  %{bp}_lt = icmp ult i32 %lane, {nsg}\n"
                f"  %{bp}_li = select i1 %{bp}_lt, i32 %lane, i32 0\n"
                f"  %{bp}_li64 = zext i32 %{bp}_li to i64\n"
                f"  %{bp}_rlp = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_red}, i64 0, i64 %{bp}_li64\n"
                f"  %{bp}_rv = load float, float addrspace(3)* %{bp}_rlp, align 4\n"
                f"  %{bp}_rm = select i1 %{bp}_lt, float %{bp}_rv, float {_F32_ZERO}\n"
                f"  %{bp}_tot = call fast float @air.simd_sum.f32(float %{bp}_rm) #15\n"
                f"  %{bp}_ms = fmul fast float %{bp}_tot, {inv_k}\n"
                f"  %{bp}_mse = fadd fast float %{bp}_ms, {eps_h}\n"
                f"  %{bp}_irms = call fast float @air.fast_rsqrt.f32(float %{bp}_mse) #11\n"
                f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            )
            inv_rms_v = f"%{bp}_irms"
        else:
            lines.append(
                f"  br label %{bp}_ld_pre\n"
                f"{bp}_ld_pre:\n"
                f"  br label %{bp}_ld_hdr\n"
                f"{bp}_ld_hdr:\n"
                f"  %{bp}_k = phi i32 [ %tid, %{bp}_ld_pre ], [ %{bp}_kn, %{bp}_ld_body ]\n"
                f"  %{bp}_ok = icmp ult i32 %{bp}_k, {K}\n"
                f"  br i1 %{bp}_ok, label %{bp}_ld_body, label %{bp}_ld_done\n"
                f"{bp}_ld_body:\n"
                f"  %{bp}_k64 = zext i32 %{bp}_k to i64\n"
                f"  %{bp}_xi = add nuw i64 %{bp}_k64, {row_off}\n"
                f"  %{bp}_xp = getelementptr inbounds bfloat, bfloat addrspace(1)* {x_buf}, i64 %{bp}_xi\n"
                f"  %{bp}_xb = load bfloat, bfloat addrspace(1)* %{bp}_xp, align 2\n"
                f"  %{bp}_xf = fpext bfloat %{bp}_xb to float\n"
                f"  %{bp}_sp = getelementptr inbounds [{B * K} x float], [{B * K} x float] addrspace(3)* {sm_x}, i64 0, i64 %{bp}_xi\n"
                f"  store float %{bp}_xf, float addrspace(3)* %{bp}_sp, align 4\n"
                f"  %{bp}_kn = add nuw i32 %{bp}_k, {wg}\n"
                f"  br label %{bp}_ld_hdr\n"
                f"{bp}_ld_done:\n"
                f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            )
            inv_rms_v = _F32_ONE

        if fuse_rms_norm or fuse_fwht64 or apply_norm_weight:
            # Normalize + optional FWHT64 in blocks of 64 (each simdgroup owns 64 elements = 2 per lane)
            step_blk = nsg * 64
            lines.append(
                f"  %{bp}_b0 = shl nuw i32 %sg, 6\n"
                f"  %{bp}_l2 = shl nuw i32 %lane, 1\n"
                f"  br label %{bp}_tr_pre\n"
                f"{bp}_tr_pre:\n"
                f"  br label %{bp}_tr_hdr\n"
                f"{bp}_tr_hdr:\n"
                f"  %{bp}_blk = phi i32 [ %{bp}_b0, %{bp}_tr_pre ], [ %{bp}_blkn, %{bp}_tr_body ]\n"
                f"  %{bp}_bok = icmp ult i32 %{bp}_blk, {K}\n"
                f"  br i1 %{bp}_bok, label %{bp}_tr_body, label %{bp}_tr_done\n"
                f"{bp}_tr_body:\n"
                f"  %{bp}_c0 = add nuw i32 %{bp}_blk, %{bp}_l2\n"
                f"  %{bp}_c1 = or i32 %{bp}_c0, 1\n"
                f"  %{bp}_c0_64 = zext i32 %{bp}_c0 to i64\n"
                f"  %{bp}_c1_64 = zext i32 %{bp}_c1 to i64\n"
                f"  %{bp}_s0i = add nuw i64 %{bp}_c0_64, {row_off}\n"
                f"  %{bp}_s1i = add nuw i64 %{bp}_c1_64, {row_off}\n"
                f"  %{bp}_p0 = getelementptr inbounds [{B * K} x float], [{B * K} x float] addrspace(3)* {sm_x}, i64 0, i64 %{bp}_s0i\n"
                f"  %{bp}_p1 = getelementptr inbounds [{B * K} x float], [{B * K} x float] addrspace(3)* {sm_x}, i64 0, i64 %{bp}_s1i\n"
                f"  %{bp}_v0 = load float, float addrspace(3)* %{bp}_p0, align 4\n"
                f"  %{bp}_v1 = load float, float addrspace(3)* %{bp}_p1, align 4\n"
            )
            v0, v1 = f"%{bp}_v0", f"%{bp}_v1"
            if fuse_rms_norm:
                lines.append(
                    f"  %{bp}_n0 = fmul fast float {v0}, {inv_rms_v}\n"
                    f"  %{bp}_n1 = fmul fast float {v1}, {inv_rms_v}\n"
                )
                v0, v1 = f"%{bp}_n0", f"%{bp}_n1"
            if apply_norm_weight:
                lines.append(
                    f"  %{bp}_wp0 = getelementptr inbounds bfloat, bfloat addrspace(1)* {w_norm_buf}, i64 %{bp}_c0_64\n"
                    f"  %{bp}_wp1 = getelementptr inbounds bfloat, bfloat addrspace(1)* {w_norm_buf}, i64 %{bp}_c1_64\n"
                    f"  %{bp}_wb0 = load bfloat, bfloat addrspace(1)* %{bp}_wp0, align 2\n"
                    f"  %{bp}_wb1 = load bfloat, bfloat addrspace(1)* %{bp}_wp1, align 2\n"
                    f"  %{bp}_wf0 = fpext bfloat %{bp}_wb0 to float\n"
                    f"  %{bp}_wf1 = fpext bfloat %{bp}_wb1 to float\n"
                )
                wf0, wf1 = f"%{bp}_wf0", f"%{bp}_wf1"
                if gemma_norm:
                    lines.append(
                        f"  %{bp}_wg0 = fadd fast float {wf0}, {_F32_ONE}\n"
                        f"  %{bp}_wg1 = fadd fast float {wf1}, {_F32_ONE}\n"
                    )
                    wf0, wf1 = f"%{bp}_wg0", f"%{bp}_wg1"
                lines.append(
                    f"  %{bp}_m0 = fmul fast float {v0}, {wf0}\n"
                    f"  %{bp}_m1 = fmul fast float {v1}, {wf1}\n"
                )
                v0, v1 = f"%{bp}_m0", f"%{bp}_m1"
            if fuse_fwht64:
                fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", f"{bp}_fw", apply_sign=True)
                lines.append(fw_ir + "\n")
            lines.append(
                f"  store float {v0}, float addrspace(3)* %{bp}_p0, align 4\n"
                f"  store float {v1}, float addrspace(3)* %{bp}_p1, align 4\n"
                f"  %{bp}_blkn = add nuw i32 %{bp}_blk, {step_blk}\n"
                f"  br label %{bp}_tr_hdr\n"
                f"{bp}_tr_done:\n"
                f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            )
    return "".join(lines)


def _emit_lut2_reg_init(pfx: str = "l2") -> tuple[str, str]:
    """Load the 4-entry Lloyd-Max 2-bit Gaussian LUT into lanes 0..3 of a single register."""
    lines: list[str] = []
    cur = _f32_llvm_hex(LLOYD_MAX_2B[0])
    for idx in range(1, 4):
        c_eq = f"%{pfx}_e{idx}"
        nxt = f"%{pfx}_v{idx}"
        lines.append(
            f"  {c_eq} = icmp eq i32 %lane, {idx}\n"
            f"  {nxt} = select i1 {c_eq}, float {_f32_llvm_hex(LLOYD_MAX_2B[idx])}, float {cur}\n"
        )
        cur = nxt
    return "".join(lines), cur


def _emit_lut4_reg_init(pfx: str = "l4") -> tuple[str, str]:
    """Load the 16-entry Lloyd-Max 4-bit Gaussian LUT into lanes 0..15 of a single register."""
    lines: list[str] = []
    cur = _f32_llvm_hex(LLOYD_MAX_4B[0])
    for idx in range(1, 16):
        c_eq = f"%{pfx}_e{idx}"
        nxt = f"%{pfx}_v{idx}"
        lines.append(
            f"  {c_eq} = icmp eq i32 %lane, {idx}\n"
            f"  {nxt} = select i1 {c_eq}, float {_f32_llvm_hex(LLOYD_MAX_4B[idx])}, float {cur}\n"
        )
        cur = nxt
    return "".join(lines), cur


def _emit_v4_unpack_dot_stream(
    pk_i32: str,
    bits: int,
    load_x_v4: Any,
    B: int,
    pfx: str,
) -> tuple[str, list[str]]:
    """Stream-unpack 32//bits unsigned codes from `pk_i32` one <4 x float> group at a time
    (minimizing live registers -> peak GPU occupancy + 350-500 GB/s DRAM saturation)."""
    n_groups = (32 // bits) // 4
    mask_v = (1 << bits) - 1
    bias_neg = _f32_llvm_hex(-1.5 if bits == 2 else -7.5)
    mask_vec = f"<i32 {mask_v}, i32 {mask_v}, i32 {mask_v}, i32 {mask_v}>"
    sh_vec = f"<i32 0, i32 {bits}, i32 {2 * bits}, i32 {3 * bits}>"
    lines: list[str] = [
        f"  %{pfx}_sp0 = insertelement <4 x i32> undef, i32 {pk_i32}, i64 0\n"
        f"  %{pfx}_sp = shufflevector <4 x i32> %{pfx}_sp0, <4 x i32> undef, <4 x i32> zeroinitializer\n"
    ]
    acc_v = ["" for _ in range(B)]
    xs_v = ["" for _ in range(B)]
    for g in range(n_groups):
        if g == 0:
            src_v = f"%{pfx}_sp"
        else:
            sh_g = g * 4 * bits
            lines.append(f"  %{pfx}_shg{g} = lshr <4 x i32> %{pfx}_sp, <i32 {sh_g}, i32 {sh_g}, i32 {sh_g}, i32 {sh_g}>\n")
            src_v = f"%{pfx}_shg{g}"
        lines.append(
            f"  %{pfx}_ls{g} = lshr <4 x i32> {src_v}, {sh_vec}\n"
            f"  %{pfx}_an{g} = and <4 x i32> %{pfx}_ls{g}, {mask_vec}\n"
            f"  %{pfx}_qf{g} = uitofp <4 x i32> %{pfx}_an{g} to <4 x float>\n"
        )
        qf = f"%{pfx}_qf{g}"
        for bi in range(B):
            x_ir, xv = load_x_v4(bi, g)
            lines.append(x_ir)
            if g == 0:
                acc_v[bi] = f"%{pfx}_av_{bi}_0"
                xs_v[bi] = xv
                lines.append(f"  {acc_v[bi]} = fmul fast <4 x float> {xv}, {qf}\n")
            else:
                nxt_a = f"%{pfx}_av_{bi}_{g}"
                nxt_x = f"%{pfx}_xs_{bi}_{g}"
                lines.append(
                    f"  {nxt_a} = call fast <4 x float> @air.fma.v4f32(<4 x float> {xv}, <4 x float> {qf}, <4 x float> {acc_v[bi]}) #11\n"
                    f"  {nxt_x} = fadd fast <4 x float> {xs_v[bi]}, {xv}\n"
                )
                acc_v[bi], xs_v[bi] = nxt_a, nxt_x
    outs: list[str] = []
    for bi in range(B):
        lines.append(
            f"  %{pfx}_adj_{bi} = call fast <4 x float> @air.fma.v4f32(<4 x float> {xs_v[bi]}, <4 x float> <float {bias_neg}, float {bias_neg}, float {bias_neg}, float {bias_neg}>, <4 x float> {acc_v[bi]}) #11\n"
            f"  %{pfx}_e0_{bi} = extractelement <4 x float> %{pfx}_adj_{bi}, i64 0\n"
            f"  %{pfx}_e1_{bi} = extractelement <4 x float> %{pfx}_adj_{bi}, i64 1\n"
            f"  %{pfx}_e2_{bi} = extractelement <4 x float> %{pfx}_adj_{bi}, i64 2\n"
            f"  %{pfx}_e3_{bi} = extractelement <4 x float> %{pfx}_adj_{bi}, i64 3\n"
            f"  %{pfx}_s01_{bi} = fadd fast float %{pfx}_e0_{bi}, %{pfx}_e1_{bi}\n"
            f"  %{pfx}_s23_{bi} = fadd fast float %{pfx}_e2_{bi}, %{pfx}_e3_{bi}\n"
            f"  %{pfx}_dot_{bi} = fadd fast float %{pfx}_s01_{bi}, %{pfx}_s23_{bi}\n"
        )
        outs.append(f"%{pfx}_dot_{bi}")
    return "".join(lines), outs


def _emit_codec_dot_row_ir(
    *,
    codec: str,
    B: int,
    K: int,
    sm_x: str,
    w_buf: str,
    sw_buf: str,
    row_idx_i32: str,
    lut4_reg: str,
    k_start: int = 0,
    k_end: int | None = None,
    direct_x_l1: bool = False,
    x_buf: str = "%X",
    pfx: str = "dot",
) -> tuple[str, list[str]]:
    """Emit a simdgroup-parallel (32-lane) dot product of X[B, k_start:k_end] in TG SRAM
    against row `row_idx_i32` of AOT-packed W[N, K].

    Supported codecs:
    - 'slut2b': 2-bit Lloyd-Max codes packed 16/u32 (512 weights/cacheline) + half block-64 scale.
    - 'slut4b': 4-bit Lloyd-Max codes packed 8/u32 (256 weights/cacheline) + half block-64 scale
                via register-resident simd_shuffle LUT (zero TG bank conflicts).
    - 'bf16'  : raw bfloat16 weights packed 2/u32 (64 weights/cacheline).
    """
    ke = K if k_end is None else k_end
    k_len = ke - k_start
    if (k_len % 64) != 0 or k_len <= 0:
        raise ValueError(f"decode codec dot requires (k_end - k_start) % 64 == 0, got {k_len}")
    lines: list[str] = []
    n_blks_row = K // 64
    lines.append(f"  %{pfx}_r64 = zext i32 {row_idx_i32} to i64\n")

    if codec == "slut2b":
        # 16 weights per i32 -> K//16 i32 words per row; 32 lanes read 32 i32 = 128B = 512 weights/step
        words_per_row = K // 16
        w_start = k_start // 16
        w_end = ke // 16
        c0, c1, c2, c3 = (_f32_llvm_hex(v) for v in LLOYD_MAX_2B)
        lines.append(
            f"  %{pfx}_wbase = mul nuw i64 %{pfx}_r64, {words_per_row}\n"
            f"  %{pfx}_sbase = mul nuw i64 %{pfx}_r64, {n_blks_row}\n"
            f"  %{pfx}_wi0 = add nuw i32 %lane, {w_start}\n"
            f"  br label %{pfx}_pre\n"
            f"{pfx}_pre:\n"
            f"  br label %{pfx}_hdr\n"
            f"{pfx}_hdr:\n"
            f"  %{pfx}_wi = phi i32 [ %{pfx}_wi0, %{pfx}_pre ], [ %{pfx}_win, %{pfx}_body ]\n"
        )
        for bi in range(B):
            lines.append(f"  %{pfx}_acc{bi} = phi float [ {_F32_ZERO}, %{pfx}_pre ], [ %{pfx}_accn{bi}, %{pfx}_body ]\n")
        lines.append(
            f"  %{pfx}_ok = icmp ult i32 %{pfx}_wi, {w_end}\n"
            f"  br i1 %{pfx}_ok, label %{pfx}_body, label %{pfx}_done\n"
            f"{pfx}_body:\n"
            f"  %{pfx}_wi64 = zext i32 %{pfx}_wi to i64\n"
            f"  %{pfx}_widx = add nuw i64 %{pfx}_wbase, %{pfx}_wi64\n"
            f"  %{pfx}_wp = getelementptr inbounds i32, i32 addrspace(1)* {w_buf}, i64 %{pfx}_widx\n"
            f"  %{pfx}_pk = load i32, i32 addrspace(1)* %{pfx}_wp, align 4\n"
            f"  %{pfx}_bi32 = lshr i32 %{pfx}_wi, 2\n"
            f"  %{pfx}_bi64 = zext i32 %{pfx}_bi32 to i64\n"
            f"  %{pfx}_sidx = add nuw i64 %{pfx}_sbase, %{pfx}_bi64\n"
            f"  %{pfx}_sp = getelementptr inbounds half, half addrspace(1)* {sw_buf}, i64 %{pfx}_sidx\n"
            f"  %{pfx}_sh = load half, half addrspace(1)* %{pfx}_sp, align 2\n"
            f"  %{pfx}_sf = fpext half %{pfx}_sh to float\n"
            f"  %{pfx}_wblk = and i32 %{pfx}_wi, -32\n"
            f"  %{pfx}_kblk = shl nuw i32 %{pfx}_wblk, 4\n"
            f"  %{pfx}_l4 = shl nuw i32 %lane, 2\n"
            f"  %{pfx}_k0 = add nuw i32 %{pfx}_kblk, %{pfx}_l4\n"
            f"  %{pfx}_k0_64 = zext i32 %{pfx}_k0 to i64\n"
        )
        def _ld_x2(bi: int, g: int) -> tuple[str, str]:
            off_g = bi * K + g * 128
            if direct_x_l1:
                return (
                    f"  %{pfx}_xi_{bi}_{g} = add nuw i64 %{pfx}_k0_64, {off_g}\n"
                    f"  %{pfx}_xp_{bi}_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* {x_buf}, i64 %{pfx}_xi_{bi}_{g}\n"
                    f"  %{pfx}_xvp_{bi}_{g} = bitcast bfloat addrspace(1)* %{pfx}_xp_{bi}_{g} to <4 x bfloat> addrspace(1)*\n"
                    f"  %{pfx}_xb_{bi}_{g} = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %{pfx}_xvp_{bi}_{g}, align 8\n"
                    f"  %{pfx}_xv_{bi}_{g} = fpext <4 x bfloat> %{pfx}_xb_{bi}_{g} to <4 x float>\n"
                ), f"%{pfx}_xv_{bi}_{g}"
            return (
                f"  %{pfx}_xi_{bi}_{g} = add nuw i64 %{pfx}_k0_64, {off_g}\n"
                f"  %{pfx}_xp_{bi}_{g} = getelementptr inbounds [{B * K} x float], [{B * K} x float] addrspace(3)* {sm_x}, i64 0, i64 %{pfx}_xi_{bi}_{g}\n"
                f"  %{pfx}_xvp_{bi}_{g} = bitcast float addrspace(3)* %{pfx}_xp_{bi}_{g} to <4 x float> addrspace(3)*\n"
                f"  %{pfx}_xv_{bi}_{g} = load <4 x float>, <4 x float> addrspace(3)* %{pfx}_xvp_{bi}_{g}, align 16\n"
            ), f"%{pfx}_xv_{bi}_{g}"
        v_ir, v_dots = _emit_v4_unpack_dot_stream(f"%{pfx}_pk", 2, _ld_x2, B, f"{pfx}_v2")
        lines.append(v_ir)
        for bi in range(B):
            lines.append(f"  %{pfx}_accn{bi} = call fast float @air.fma.f32(float {v_dots[bi]}, float %{pfx}_sf, float %{pfx}_acc{bi}) #11\n")
        lines.append(
            f"  %{pfx}_win = add nuw i32 %{pfx}_wi, 32\n"
            f"  br label %{pfx}_hdr\n"
            f"{pfx}_done:\n"
        )
    elif codec == "slut4b":
        # 8 weights per i32 -> K//8 i32 words per row; 32 lanes read 128B = 256 weights/step
        words_per_row = K // 8
        w_start = k_start // 8
        w_end = ke // 8
        lines.append(
            f"  %{pfx}_wbase = mul nuw i64 %{pfx}_r64, {words_per_row}\n"
            f"  %{pfx}_sbase = mul nuw i64 %{pfx}_r64, {n_blks_row}\n"
            f"  %{pfx}_wi0 = add nuw i32 %lane, {w_start}\n"
            f"  br label %{pfx}_pre\n"
            f"{pfx}_pre:\n"
            f"  br label %{pfx}_hdr\n"
            f"{pfx}_hdr:\n"
            f"  %{pfx}_wi = phi i32 [ %{pfx}_wi0, %{pfx}_pre ], [ %{pfx}_win, %{pfx}_body ]\n"
        )
        for bi in range(B):
            lines.append(f"  %{pfx}_acc{bi} = phi float [ {_F32_ZERO}, %{pfx}_pre ], [ %{pfx}_accn{bi}, %{pfx}_body ]\n")
        lines.append(
            f"  %{pfx}_ok = icmp ult i32 %{pfx}_wi, {w_end}\n"
            f"  br i1 %{pfx}_ok, label %{pfx}_body, label %{pfx}_done\n"
            f"{pfx}_body:\n"
            f"  %{pfx}_wi64 = zext i32 %{pfx}_wi to i64\n"
            f"  %{pfx}_widx = add nuw i64 %{pfx}_wbase, %{pfx}_wi64\n"
            f"  %{pfx}_wp = getelementptr inbounds i32, i32 addrspace(1)* {w_buf}, i64 %{pfx}_widx\n"
            f"  %{pfx}_pk = load i32, i32 addrspace(1)* %{pfx}_wp, align 4\n"
            f"  %{pfx}_bi32 = lshr i32 %{pfx}_wi, 3\n"
            f"  %{pfx}_bi64 = zext i32 %{pfx}_bi32 to i64\n"
            f"  %{pfx}_sidx = add nuw i64 %{pfx}_sbase, %{pfx}_bi64\n"
            f"  %{pfx}_sp = getelementptr inbounds half, half addrspace(1)* {sw_buf}, i64 %{pfx}_sidx\n"
            f"  %{pfx}_sh = load half, half addrspace(1)* %{pfx}_sp, align 2\n"
            f"  %{pfx}_sf = fpext half %{pfx}_sh to float\n"
            f"  %{pfx}_wblk = and i32 %{pfx}_wi, -32\n"
            f"  %{pfx}_kblk = shl nuw i32 %{pfx}_wblk, 3\n"
            f"  %{pfx}_l4 = shl nuw i32 %lane, 2\n"
            f"  %{pfx}_k0 = add nuw i32 %{pfx}_kblk, %{pfx}_l4\n"
            f"  %{pfx}_k0_64 = zext i32 %{pfx}_k0 to i64\n"
        )
        def _ld_x4(bi: int, g: int) -> tuple[str, str]:
            off_g = bi * K + g * 128
            if direct_x_l1:
                return (
                    f"  %{pfx}_xi_{bi}_{g} = add nuw i64 %{pfx}_k0_64, {off_g}\n"
                    f"  %{pfx}_xp_{bi}_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* {x_buf}, i64 %{pfx}_xi_{bi}_{g}\n"
                    f"  %{pfx}_xvp_{bi}_{g} = bitcast bfloat addrspace(1)* %{pfx}_xp_{bi}_{g} to <4 x bfloat> addrspace(1)*\n"
                    f"  %{pfx}_xb_{bi}_{g} = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %{pfx}_xvp_{bi}_{g}, align 8\n"
                    f"  %{pfx}_xv_{bi}_{g} = fpext <4 x bfloat> %{pfx}_xb_{bi}_{g} to <4 x float>\n"
                ), f"%{pfx}_xv_{bi}_{g}"
            return (
                f"  %{pfx}_xi_{bi}_{g} = add nuw i64 %{pfx}_k0_64, {off_g}\n"
                f"  %{pfx}_xp_{bi}_{g} = getelementptr inbounds [{B * K} x float], [{B * K} x float] addrspace(3)* {sm_x}, i64 0, i64 %{pfx}_xi_{bi}_{g}\n"
                f"  %{pfx}_xvp_{bi}_{g} = bitcast float addrspace(3)* %{pfx}_xp_{bi}_{g} to <4 x float> addrspace(3)*\n"
                f"  %{pfx}_xv_{bi}_{g} = load <4 x float>, <4 x float> addrspace(3)* %{pfx}_xvp_{bi}_{g}, align 16\n"
            ), f"%{pfx}_xv_{bi}_{g}"
        v_ir, v_dots = _emit_v4_unpack_dot_stream(f"%{pfx}_pk", 4, _ld_x4, B, f"{pfx}_v4")
        lines.append(v_ir)
        for bi in range(B):
            lines.append(f"  %{pfx}_accn{bi} = call fast float @air.fma.f32(float {v_dots[bi]}, float %{pfx}_sf, float %{pfx}_acc{bi}) #11\n")
        lines.append(
            f"  %{pfx}_win = add nuw i32 %{pfx}_wi, 32\n"
            f"  br label %{pfx}_hdr\n"
            f"{pfx}_done:\n"
        )
    elif codec == "bf16":
        # 4 bfloat weights per <4 x bfloat> (8 bytes) -> 32 lanes = 256B = 128 weights/step
        vec_per_row = K // 4
        v_start = k_start // 4
        v_end = ke // 4
        lines.append(
            f"  %{pfx}_wbase = mul nuw i64 %{pfx}_r64, {vec_per_row}\n"
            f"  %{pfx}_wi0 = add nuw i32 %lane, {v_start}\n"
            f"  br label %{pfx}_pre\n"
            f"{pfx}_pre:\n"
            f"  br label %{pfx}_hdr\n"
            f"{pfx}_hdr:\n"
            f"  %{pfx}_wi = phi i32 [ %{pfx}_wi0, %{pfx}_pre ], [ %{pfx}_win, %{pfx}_body ]\n"
        )
        for bi in range(B):
            lines.append(f"  %{pfx}_acc{bi} = phi float [ {_F32_ZERO}, %{pfx}_pre ], [ %{pfx}_accn{bi}, %{pfx}_body ]\n")
        lines.append(
            f"  %{pfx}_ok = icmp ult i32 %{pfx}_wi, {v_end}\n"
            f"  br i1 %{pfx}_ok, label %{pfx}_body, label %{pfx}_done\n"
            f"{pfx}_body:\n"
            f"  %{pfx}_wi64 = zext i32 %{pfx}_wi to i64\n"
            f"  %{pfx}_widx = add nuw i64 %{pfx}_wbase, %{pfx}_wi64\n"
            f"  %{pfx}_wp0 = bitcast bfloat addrspace(1)* {w_buf} to <4 x bfloat> addrspace(1)*\n"
            f"  %{pfx}_wp = getelementptr inbounds <4 x bfloat>, <4 x bfloat> addrspace(1)* %{pfx}_wp0, i64 %{pfx}_widx\n"
            f"  %{pfx}_wb = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %{pfx}_wp, align 8\n"
            f"  %{pfx}_wf = fpext <4 x bfloat> %{pfx}_wb to <4 x float>\n"
            f"  %{pfx}_k0 = shl nuw i32 %{pfx}_wi, 2\n"
            f"  %{pfx}_k0_64 = zext i32 %{pfx}_k0 to i64\n"
        )
        for bi in range(B):
            row_off = bi * K
            if direct_x_l1:
                lines.append(
                    f"  %{pfx}_xi_{bi} = add nuw i64 %{pfx}_k0_64, {row_off}\n"
                    f"  %{pfx}_xp_{bi} = getelementptr inbounds bfloat, bfloat addrspace(1)* {x_buf}, i64 %{pfx}_xi_{bi}\n"
                    f"  %{pfx}_xvp_{bi} = bitcast bfloat addrspace(1)* %{pfx}_xp_{bi} to <4 x bfloat> addrspace(1)*\n"
                    f"  %{pfx}_xb_{bi} = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %{pfx}_xvp_{bi}, align 8\n"
                    f"  %{pfx}_xv_{bi} = fpext <4 x bfloat> %{pfx}_xb_{bi} to <4 x float>\n"
                )
            else:
                lines.append(
                    f"  %{pfx}_xi_{bi} = add nuw i64 %{pfx}_k0_64, {row_off}\n"
                    f"  %{pfx}_xp_{bi} = getelementptr inbounds [{B * K} x float], [{B * K} x float] addrspace(3)* {sm_x}, i64 0, i64 %{pfx}_xi_{bi}\n"
                    f"  %{pfx}_xvp_{bi} = bitcast float addrspace(3)* %{pfx}_xp_{bi} to <4 x float> addrspace(3)*\n"
                    f"  %{pfx}_xv_{bi} = load <4 x float>, <4 x float> addrspace(3)* %{pfx}_xvp_{bi}, align 16\n"
                )
            lines.append(
                f"  %{pfx}_pr_{bi} = fmul fast <4 x float> %{pfx}_xv_{bi}, %{pfx}_wf\n"
                f"  %{pfx}_e0_{bi} = extractelement <4 x float> %{pfx}_pr_{bi}, i64 0\n"
                f"  %{pfx}_e1_{bi} = extractelement <4 x float> %{pfx}_pr_{bi}, i64 1\n"
                f"  %{pfx}_e2_{bi} = extractelement <4 x float> %{pfx}_pr_{bi}, i64 2\n"
                f"  %{pfx}_e3_{bi} = extractelement <4 x float> %{pfx}_pr_{bi}, i64 3\n"
                f"  %{pfx}_s01_{bi} = fadd fast float %{pfx}_e0_{bi}, %{pfx}_e1_{bi}\n"
                f"  %{pfx}_s23_{bi} = fadd fast float %{pfx}_e2_{bi}, %{pfx}_e3_{bi}\n"
                f"  %{pfx}_s03_{bi} = fadd fast float %{pfx}_s01_{bi}, %{pfx}_s23_{bi}\n"
                f"  %{pfx}_accn{bi} = fadd fast float %{pfx}_acc{bi}, %{pfx}_s03_{bi}\n"
            )
        lines.append(
            f"  %{pfx}_win = add nuw i32 %{pfx}_wi, 32\n"
            f"  br label %{pfx}_hdr\n"
            f"{pfx}_done:\n"
        )
    else:
        raise ValueError(f"Unsupported decode codec: {codec!r}")

    outs: list[str] = []
    for bi in range(B):
        lines.append(f"  %{pfx}_sum{bi} = call fast float @air.simd_sum.f32(float %{pfx}_acc{bi}) #15\n")
        outs.append(f"%{pfx}_sum{bi}")
    return "".join(lines), outs


def emit_decode_gemv_codec(
    builder: AirModuleBuilder,
    name: str,
    *,
    B: int,
    N: int,
    K: int,
    codec: str = "slut2b",
    nsg: int = 4,
    rows_per_sg: int = 1,
    fuse_rms_norm: bool = False,
    fuse_fwht64: bool = False,
    apply_norm_weight: bool = False,
    gemma_norm: bool = False,
    eps: float = 1e-6,
    k_hi: int = 0,
    add_residual: bool = False,
    direct_x_l1: bool = False,
) -> AirKernelSpec:
    """Emit warp-coalesced AOT-coded decode GEMV (B=1..8) with optional RMSNorm+FWHT64 & k_hi BF16."""
    if B < 1 or B > 8 or (K % 64) != 0:
        raise ValueError(f"emit_decode_gemv_codec requires 1<=B<=8 and K%64==0, got B={B}, K={K}")
    use_l1 = bool(direct_x_l1) or ((B * K * 4) > 30720 and not fuse_rms_norm and not fuse_fwht64 and not apply_norm_weight)
    if not use_l1 and (B * K * 4) > 30720:
        raise ValueError(f"X[B={B}, K={K}] exceeds 30 KiB TG SRAM budget")
    wg = nsg * 32
    rows_per_tg = nsg * rows_per_sg
    w_ty = "bfloat" if codec == "bf16" else "i32"
    dyn_args: list[tuple[str, str, str]] = [("buf_r", "bfloat", "X"), ("buf_r", w_ty, "W")]
    if codec != "bf16":
        dyn_args.append(("buf_r", "half", "SW"))
    if k_hi > 0:
        dyn_args.append(("buf_r", "bfloat", "W_hi"))
    if apply_norm_weight:
        dyn_args.append(("buf_r", "bfloat", "NW"))
    if add_residual:
        dyn_args.append(("buf_r", "bfloat", "RES"))
    dyn_args += [("buf_w", "bfloat", "O"), ("tid", "", "tid"), ("group_u1", "", "group")]

    sm_x = f"@tg_{name}_x"
    sm_red = f"@tg_{name}_r"
    tg_decls = "" if use_l1 else f"{sm_x} = internal unnamed_addr addrspace(3) global [{B * K} x float] undef, align 16\n"
    if fuse_rms_norm and not use_l1:
        tg_decls += f"{sm_red} = internal unnamed_addr addrspace(3) global [{nsg} x float] undef, align 16\n"

    l4_init, l4_reg = ("", _F32_ZERO)
    ld_x = "" if use_l1 else _emit_load_x_into_tg_sram(
        B=B, K=K, nsg=nsg, sm_x=sm_x, sm_red=sm_red,
        fuse_rms_norm=fuse_rms_norm, fuse_fwht64=fuse_fwht64, eps=eps,
        apply_norm_weight=apply_norm_weight, gemma_norm=gemma_norm, pfx="ldx",
    )

    row_blocks: list[str] = []
    for ri in range(rows_per_sg):
        rp = f"r{ri}"
        row_blocks.append(
            f"  %{rp}_tg_off = mul nuw i32 %group, {rows_per_tg}\n"
            f"  %{rp}_sg_off = mul nuw i32 %sg, {rows_per_sg}\n"
            f"  %{rp}_in_tg = add nuw i32 %{rp}_sg_off, {ri}\n"
            f"  %{rp}_row = add nuw i32 %{rp}_tg_off, %{rp}_in_tg\n"
            f"  %{rp}_rok = icmp ult i32 %{rp}_row, {N}\n"
            f"  br i1 %{rp}_rok, label %{rp}_go, label %{rp}_skip\n"
            f"{rp}_go:\n"
        )
        dot_ir, sums = _emit_codec_dot_row_ir(
            codec=codec, B=B, K=K, sm_x=sm_x, w_buf="%W", sw_buf="%SW",
            row_idx_i32=f"%{rp}_row", lut4_reg=l4_reg, k_start=k_hi, k_end=K, direct_x_l1=use_l1, pfx=f"{rp}_lo",
        )
        row_blocks.append(dot_ir)
        if k_hi > 0:
            hi_ir, hi_sums = _emit_codec_dot_row_ir(
                codec="bf16", B=B, K=K, sm_x=sm_x, w_buf="%W_hi", sw_buf="%SW",
                row_idx_i32=f"%{rp}_row", lut4_reg=_F32_ZERO, k_start=0, k_end=k_hi, direct_x_l1=use_l1, pfx=f"{rp}_hi",
            )
            row_blocks.append(hi_ir)
            for bi in range(B):
                row_blocks.append(f"  %{rp}_tot{bi} = fadd fast float {sums[bi]}, {hi_sums[bi]}\n")
                sums[bi] = f"%{rp}_tot{bi}"
        row_blocks.append(
            f"  %{rp}_l0 = icmp eq i32 %lane, 0\n"
            f"  br i1 %{rp}_l0, label %{rp}_st, label %{rp}_skip\n"
            f"{rp}_st:\n"
            f"  %{rp}_r64 = zext i32 %{rp}_row to i64\n"
        )
        for bi in range(B):
            val = sums[bi]
            row_blocks.append(f"  %{rp}_oi{bi} = add nuw i64 %{rp}_r64, {bi * N}\n")
            if add_residual:
                row_blocks.append(
                    f"  %{rp}_resp{bi} = getelementptr inbounds bfloat, bfloat addrspace(1)* %RES, i64 %{rp}_oi{bi}\n"
                    f"  %{rp}_resb{bi} = load bfloat, bfloat addrspace(1)* %{rp}_resp{bi}, align 2\n"
                    f"  %{rp}_resf{bi} = fpext bfloat %{rp}_resb{bi} to float\n"
                    f"  %{rp}_resv{bi} = fadd fast float {val}, %{rp}_resf{bi}\n"
                )
                val = f"%{rp}_resv{bi}"
            row_blocks.append(
                f"  %{rp}_ob{bi} = fptrunc float {val} to bfloat\n"
                f"  %{rp}_op{bi} = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %{rp}_oi{bi}\n"
                f"  store bfloat %{rp}_ob{bi}, bfloat addrspace(1)* %{rp}_op{bi}, align 2\n"
            )
        row_blocks.append(f"  br label %{rp}_skip\n{rp}_skip:\n")

    ir = (
        f"\n{tg_decls}"
        f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n"
        f"  %sg = lshr i32 %tid, 5\n"
        f"  %lane = and i32 %tid, 31\n"
        f"{l4_init}{ld_x}{''.join(row_blocks)}  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=tuple(dyn_args)), ir)


def emit_sram_chained_geglu_ffn_decode(
    builder: AirModuleBuilder,
    name: str,
    *,
    B: int,
    D: int,
    FF: int,
    codec: str = "slut2b",
    tile_ff: int = 64,
    nsg: int = 4,
    fuse_rms_norm: bool = True,
    fuse_fwht64: bool = False,
    apply_norm_weight: bool = False,
    gemma_norm: bool = False,
    eps: float = 1e-6,
) -> AirKernelSpec:
    """Single-kernel SRAM-chained GeGLU FFN decode (6 kernels -> 1, zero intermediate DRAM).

    Grid: (FF // tile_ff, 1, 1), TG: (nsg * 32, 1, 1).
    Each TG owns a contiguous strip [c0, c0 + tile_ff) of W_gate, W_up, and W_down:
      1. Loads X[B, D] into TG SRAM once + pre_ffn_rms_norm (+ optional FWHT64).
      2. Streams W_gate[c0:c0+tile_ff, D] and W_up[c0:c0+tile_ff, D] in AOT coded format.
      3. Computes h_act[B, tile_ff] = gelu_tanh(gate) * up in registers -> TG SRAM (256B for B=1!).
      4. Streams AOT strip-transposed W_down_strip[tg, D, tile_ff] (each row d is tile_ff contiguous
         coded weights = 16 bytes in slut2b!) and writes partial Y_part[tg, B, D] (bfloat16) to L2.
    """
    if (FF % tile_ff) != 0 or (tile_ff % 64) != 0 or (D % 64) != 0 or B < 1 or B > 4:
        raise ValueError(f"Chained FFN requires FF%tile_ff==0, tile_ff%64==0, D%64==0, 1<=B<=4; got B={B}, D={D}, FF={FF}, tile_ff={tile_ff}")
    wg = nsg * 32
    w_ty = "bfloat" if codec == "bf16" else "i32"
    dyn_args: list[tuple[str, str, str]] = [
        ("buf_r", "bfloat", "X"),
        ("buf_r", w_ty, "W_gate"),
        ("buf_r", w_ty, "W_up"),
        ("buf_r", w_ty, "W_down_s"),
    ]
    if codec != "bf16":
        dyn_args += [("buf_r", "half", "SW_gate"), ("buf_r", "half", "SW_up"), ("buf_r", "half", "SW_down_s")]
    if apply_norm_weight:
        dyn_args.append(("buf_r", "bfloat", "NW"))
    dyn_args += [("buf_w", "bfloat", "Y_part"), ("tid", "", "tid"), ("group_u1", "", "group")]

    sm_x = f"@tg_{name}_x"
    sm_h = f"@tg_{name}_h"
    sm_red = f"@tg_{name}_r"
    tg_decls = (
        f"{sm_x} = internal unnamed_addr addrspace(3) global [{B * D} x float] undef, align 16\n"
        f"{sm_h} = internal unnamed_addr addrspace(3) global [{B * tile_ff} x float] undef, align 16\n"
    )
    if fuse_rms_norm:
        tg_decls += f"{sm_red} = internal unnamed_addr addrspace(3) global [{nsg} x float] undef, align 16\n"

    l4_init, l4_reg = _emit_lut4_reg_init("l4") if codec == "slut4b" else (_emit_lut2_reg_init("l2") if codec == "slut2b" else ("", _F32_ZERO))
    ld_x = _emit_load_x_into_tg_sram(
        B=B, K=D, nsg=nsg, sm_x=sm_x, sm_red=sm_red,
        fuse_rms_norm=fuse_rms_norm, fuse_fwht64=fuse_fwht64, eps=eps,
        apply_norm_weight=apply_norm_weight, gemma_norm=gemma_norm, pfx="ldx",
    )

    # Phase 1: compute tile_ff columns of gate & up, apply GeGLU in registers, store h_act in TG SRAM
    c_iters = tile_ff // nsg
    p1: list[str] = [
        f"  %c0_tg = mul nuw i32 %group, {tile_ff}\n"
        f"  br label %p1_pre\n"
        f"p1_pre:\n"
        f"  br label %p1_hdr\n"
        f"p1_hdr:\n"
        f"  %ci = phi i32 [ %sg, %p1_pre ], [ %ci_n, %p1_latch ]\n"
        f"  %ci_ok = icmp ult i32 %ci, {tile_ff}\n"
        f"  br i1 %ci_ok, label %p1_body, label %p1_done\n"
        f"p1_body:\n"
        f"  %crow = add nuw i32 %c0_tg, %ci\n"
    ]
    g_ir, g_sums = _emit_codec_dot_row_ir(
        codec=codec, B=B, K=D, sm_x=sm_x, w_buf="%W_gate", sw_buf="%SW_gate",
        row_idx_i32="%crow", lut4_reg=l4_reg, pfx="gt",
    )
    u_ir, u_sums = _emit_codec_dot_row_ir(
        codec=codec, B=B, K=D, sm_x=sm_x, w_buf="%W_up", sw_buf="%SW_up",
        row_idx_i32="%crow", lut4_reg=l4_reg, pfx="up",
    )
    p1.append(g_ir)
    p1.append(u_ir)
    p1.append(
        "  %p1_l0 = icmp eq i32 %lane, 0\n"
        "  br i1 %p1_l0, label %p1_st, label %p1_latch\n"
        "p1_st:\n"
        "  %ci64 = zext i32 %ci to i64\n"
    )
    for bi in range(B):
        ge_ir, ge_v = _emit_gelu_tanh_ir(g_sums[bi], f"ge{bi}")
        p1.append(
            f"{ge_ir}"
            f"  %ha_{bi} = fmul fast float {ge_v}, {u_sums[bi]}\n"
            f"  %hi_{bi} = add nuw i64 %ci64, {bi * tile_ff}\n"
            f"  %hp_{bi} = getelementptr inbounds [{B * tile_ff} x float], [{B * tile_ff} x float] addrspace(3)* {sm_h}, i64 0, i64 %hi_{bi}\n"
            f"  store float %ha_{bi}, float addrspace(3)* %hp_{bi}, align 4\n"
        )
    p1.append(
        f"  br label %p1_latch\n"
        f"p1_latch:\n"
        f"  %ci_n = add nuw i32 %ci, {nsg}\n"
        f"  br label %p1_hdr\n"
        f"p1_done:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
    )

    # Phase 2: stream strip-major W_down_s[tg, D, tile_ff] and compute Y_part[tg, B, D]
    # Each thread handles d = tid, tid+wg, ... (each thread computes ONE complete output element d
    # over tile_ff=64 weights in 1..4 coalesced loads, ZERO inter-thread sync needed!).
    p2: list[str] = [
        f"  %tg64 = zext i32 %group to i64\n"
        f"  %yp_tg_base = mul nuw i64 %tg64, {B * D}\n"
        f"  br label %p2_pre\n"
        f"p2_pre:\n"
        f"  br label %p2_hdr\n"
        f"p2_hdr:\n"
        f"  %di = phi i32 [ %tid, %p2_pre ], [ %di_n, %p2_body ]\n"
        f"  %di_ok = icmp ult i32 %di, {D}\n"
        f"  br i1 %di_ok, label %p2_body, label %p2_done\n"
        f"p2_body:\n"
        f"  %di64 = zext i32 %di to i64\n"
        f"  %srow64 = mul nuw i64 %tg64, {D}\n"
        f"  %drow64 = add nuw i64 %srow64, %di64\n"
    ]
    n_blks_tile = tile_ff // 64
    if codec == "slut2b":
        # Each block of 64 weights in tile_ff is 4 x i32 (16 bytes = <4 x i32>) + 1 half scale!
        c0, c1, c2, c3 = (_f32_llvm_hex(v) for v in LLOYD_MAX_2B)
        words_tile = tile_ff // 16
        p2.append(
            f"  %dw_base = mul nuw i64 %drow64, {words_tile}\n"
            f"  %ds_base = mul nuw i64 %drow64, {n_blks_tile}\n"
        )
        accs = [_F32_ZERO for _ in range(B)]
        for blk_t in range(n_blks_tile):
            bp = f"db{blk_t}"
            p2.append(
                f"  %{bp}_si = add nuw i64 %ds_base, {blk_t}\n"
                f"  %{bp}_sp = getelementptr inbounds half, half addrspace(1)* %SW_down_s, i64 %{bp}_si\n"
                f"  %{bp}_sh = load half, half addrspace(1)* %{bp}_sp, align 2\n"
                f"  %{bp}_sf = fpext half %{bp}_sh to float\n"
                f"  %{bp}_wi = add nuw i64 %dw_base, {blk_t * 4}\n"
                f"  %{bp}_wp0 = getelementptr inbounds i32, i32 addrspace(1)* %W_down_s, i64 %{bp}_wi\n"
                f"  %{bp}_wvp = bitcast i32 addrspace(1)* %{bp}_wp0 to <4 x i32> addrspace(1)*\n"
                f"  %{bp}_wv4 = load <4 x i32>, <4 x i32> addrspace(1)* %{bp}_wvp, align 16\n"
            )
            b_sums = [_F32_ZERO for _ in range(B)]
            for w_i in range(4):
                p2.append(f"  %{bp}_pk{w_i} = extractelement <4 x i32> %{bp}_wv4, i64 {w_i}\n")
                def _ld_h2(bi: int, g: int, _wi: int = w_i) -> tuple[str, str]:
                    h_off = bi * tile_ff + blk_t * 64 + _wi * 16 + g * 4
                    return (
                        f"  %{bp}_hp_{bi}_{_wi}_{g} = getelementptr inbounds [{B * tile_ff} x float], [{B * tile_ff} x float] addrspace(3)* {sm_h}, i64 0, i64 {h_off}\n"
                        f"  %{bp}_hvp_{bi}_{_wi}_{g} = bitcast float addrspace(3)* %{bp}_hp_{bi}_{_wi}_{g} to <4 x float> addrspace(3)*\n"
                        f"  %{bp}_hv_{bi}_{_wi}_{g} = load <4 x float>, <4 x float> addrspace(3)* %{bp}_hvp_{bi}_{_wi}_{g}, align 16\n"
                    ), f"%{bp}_hv_{bi}_{_wi}_{g}"
                v_ir, v_dots = _emit_v4_unpack_dot_stream(f"%{bp}_pk{w_i}", 2, _ld_h2, B, f"{bp}_v2_{w_i}")
                p2.append(v_ir)
                for bi in range(B):
                    if b_sums[bi] == _F32_ZERO:
                        b_sums[bi] = v_dots[bi]
                    else:
                        nxt_bs = f"%{bp}_bs_{bi}_{w_i}"
                        p2.append(f"  {nxt_bs} = fadd fast float {b_sums[bi]}, {v_dots[bi]}\n")
                        b_sums[bi] = nxt_bs
            for bi in range(B):
                nxt_a = f"%{bp}_acc_{bi}"
                if accs[bi] == _F32_ZERO:
                    p2.append(f"  {nxt_a} = fmul fast float {b_sums[bi]}, %{bp}_sf\n")
                else:
                    p2.append(f"  {nxt_a} = call fast float @air.fma.f32(float {b_sums[bi]}, float %{bp}_sf, float {accs[bi]}) #11\n")
                accs[bi] = nxt_a
    elif codec == "slut4b":
        # Each block of 64 weights is 8 x i32 (32 bytes = two <4 x i32>) + 1 half scale
        words_tile = tile_ff // 8
        p2.append(
            f"  %dw_base = mul nuw i64 %drow64, {words_tile}\n"
            f"  %ds_base = mul nuw i64 %drow64, {n_blks_tile}\n"
        )
        accs = [_F32_ZERO for _ in range(B)]
        for blk_t in range(n_blks_tile):
            bp = f"db{blk_t}"
            p2.append(
                f"  %{bp}_si = add nuw i64 %ds_base, {blk_t}\n"
                f"  %{bp}_sp = getelementptr inbounds half, half addrspace(1)* %SW_down_s, i64 %{bp}_si\n"
                f"  %{bp}_sh = load half, half addrspace(1)* %{bp}_sp, align 2\n"
                f"  %{bp}_sf = fpext half %{bp}_sh to float\n"
            )
            b_sums = [_F32_ZERO for _ in range(B)]
            for w_i in range(8):
                p2.append(
                    f"  %{bp}_wi{w_i} = add nuw i64 %dw_base, {blk_t * 8 + w_i}\n"
                    f"  %{bp}_wp{w_i} = getelementptr inbounds i32, i32 addrspace(1)* %W_down_s, i64 %{bp}_wi{w_i}\n"
                    f"  %{bp}_pk{w_i} = load i32, i32 addrspace(1)* %{bp}_wp{w_i}, align 4\n"
                )
                def _ld_h4(bi: int, g: int, _wi: int = w_i) -> tuple[str, str]:
                    h_off = bi * tile_ff + blk_t * 64 + _wi * 8 + g * 4
                    return (
                        f"  %{bp}_hp_{bi}_{_wi}_{g} = getelementptr inbounds [{B * tile_ff} x float], [{B * tile_ff} x float] addrspace(3)* {sm_h}, i64 0, i64 {h_off}\n"
                        f"  %{bp}_hvp_{bi}_{_wi}_{g} = bitcast float addrspace(3)* %{bp}_hp_{bi}_{_wi}_{g} to <4 x float> addrspace(3)*\n"
                        f"  %{bp}_hv_{bi}_{_wi}_{g} = load <4 x float>, <4 x float> addrspace(3)* %{bp}_hvp_{bi}_{_wi}_{g}, align 16\n"
                    ), f"%{bp}_hv_{bi}_{_wi}_{g}"
                v_ir, v_dots = _emit_v4_unpack_dot_stream(f"%{bp}_pk{w_i}", 4, _ld_h4, B, f"{bp}_v4_{w_i}")
                p2.append(v_ir)
                for bi in range(B):
                    if b_sums[bi] == _F32_ZERO:
                        b_sums[bi] = v_dots[bi]
                    else:
                        nxt_bs = f"%{bp}_bs_{bi}_{w_i}"
                        p2.append(f"  {nxt_bs} = fadd fast float {b_sums[bi]}, {v_dots[bi]}\n")
                        b_sums[bi] = nxt_bs
            for bi in range(B):
                nxt_a = f"%{bp}_acc_{bi}"
                if accs[bi] == _F32_ZERO:
                    p2.append(f"  {nxt_a} = fmul fast float {b_sums[bi]}, %{bp}_sf\n")
                else:
                    p2.append(f"  {nxt_a} = call fast float @air.fma.f32(float {b_sums[bi]}, float %{bp}_sf, float {accs[bi]}) #11\n")
                accs[bi] = nxt_a
    elif codec == "bf16":
        p2.append(f"  %dw_base = mul nuw i64 %drow64, {tile_ff}\n")
        accs = [_F32_ZERO for _ in range(B)]
        for g in range(tile_ff // 4):
            gp = f"dg{g}"
            p2.append(
                f"  %{gp}_wi = add nuw i64 %dw_base, {g * 4}\n"
                f"  %{gp}_wp = getelementptr inbounds bfloat, bfloat addrspace(1)* %W_down_s, i64 %{gp}_wi\n"
                f"  %{gp}_wvp = bitcast bfloat addrspace(1)* %{gp}_wp to <4 x bfloat> addrspace(1)*\n"
                f"  %{gp}_wb = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %{gp}_wvp, align 8\n"
                f"  %{gp}_wf = fpext <4 x bfloat> %{gp}_wb to <4 x float>\n"
            )
            for bi in range(B):
                h_off = bi * tile_ff + g * 4
                p2.append(
                    f"  %{gp}_hp_{bi} = getelementptr inbounds [{B * tile_ff} x float], [{B * tile_ff} x float] addrspace(3)* {sm_h}, i64 0, i64 {h_off}\n"
                    f"  %{gp}_hvp_{bi} = bitcast float addrspace(3)* %{gp}_hp_{bi} to <4 x float> addrspace(3)*\n"
                    f"  %{gp}_hv_{bi} = load <4 x float>, <4 x float> addrspace(3)* %{gp}_hvp_{bi}, align 16\n"
                    f"  %{gp}_pr_{bi} = fmul fast <4 x float> %{gp}_hv_{bi}, %{gp}_wf\n"
                    f"  %{gp}_e0_{bi} = extractelement <4 x float> %{gp}_pr_{bi}, i64 0\n"
                    f"  %{gp}_e1_{bi} = extractelement <4 x float> %{gp}_pr_{bi}, i64 1\n"
                    f"  %{gp}_e2_{bi} = extractelement <4 x float> %{gp}_pr_{bi}, i64 2\n"
                    f"  %{gp}_e3_{bi} = extractelement <4 x float> %{gp}_pr_{bi}, i64 3\n"
                    f"  %{gp}_s01_{bi} = fadd fast float %{gp}_e0_{bi}, %{gp}_e1_{bi}\n"
                    f"  %{gp}_s23_{bi} = fadd fast float %{gp}_e2_{bi}, %{gp}_e3_{bi}\n"
                    f"  %{gp}_s03_{bi} = fadd fast float %{gp}_s01_{bi}, %{gp}_s23_{bi}\n"
                )
                nxt_a = f"%{gp}_acc_{bi}"
                if accs[bi] == _F32_ZERO:
                    p2.append(f"  {nxt_a} = fadd fast float %{gp}_s03_{bi}, {_F32_ZERO}\n")
                else:
                    p2.append(f"  {nxt_a} = fadd fast float {accs[bi]}, %{gp}_s03_{bi}\n")
                accs[bi] = nxt_a
    else:
        raise ValueError(f"Unsupported chained FFN codec: {codec!r}")

    for bi in range(B):
        p2.append(
            f"  %yp_bo{bi} = add nuw i64 %yp_tg_base, {bi * D}\n"
            f"  %yp_i{bi} = add nuw i64 %yp_bo{bi}, %di64\n"
            f"  %yp_p{bi} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y_part, i64 %yp_i{bi}\n"
            f"  %yp_b{bi} = fptrunc float {accs[bi]} to bfloat\n"
            f"  store bfloat %yp_b{bi}, bfloat addrspace(1)* %yp_p{bi}, align 2\n"
        )
    p2.append(
        f"  %di_n = add nuw i32 %di, {wg}\n"
        f"  br label %p2_hdr\n"
        f"p2_done:\n"
    )

    ir = (
        f"\n{tg_decls}"
        f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n"
        f"  %sg = lshr i32 %tid, 5\n"
        f"  %lane = and i32 %tid, 31\n"
        f"{l4_init}{ld_x}{''.join(p1)}{''.join(p2)}  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=tuple(dyn_args)), ir)


def emit_sram_fused_ple_and_postnorm(
    builder: AirModuleBuilder,
    name: str,
    *,
    B: int,
    D: int,
    n_strips: int,
    ple_dim: int = 256,
    ple_codec: str = "slut4b",
    nsg: int = 4,
    eps: float = 1e-6,
    gemma_norm: bool = False,
) -> AirKernelSpec:
    """Single-TG SRAM-resident post-FFN reduce + post_ffn_norm + residual + PLE + layer_scalar.

    Grid: (B, 1, 1), TG: (nsg * 32, 1, 1).
    Reduces Y_part[0..n_strips, b, D] from L2, applies post_ffn_norm + residual, runs
    PLE_gate(D->ple_dim) -> gelu_tanh * E_ple -> PLE_proj(ple_dim->D) -> post_ple_norm + residual
    * layer_scalar — all inside TG SRAM (< 8 KiB) in ONE dispatch.
    """
    if (D % 64) != 0 or (ple_dim % 64) != 0:
        raise ValueError(f"D ({D}) and ple_dim ({ple_dim}) must be multiples of 64")
    wg = nsg * 32
    w_ty = "bfloat" if ple_codec == "bf16" else "i32"
    dyn_args: list[tuple[str, str, str]] = [
        ("buf_r", "bfloat", "Y_part"),
        ("buf_r", "bfloat", "RES"),
        ("buf_r", "bfloat", "NW_ffn"),
        ("buf_r", w_ty, "W_pg"),
        ("buf_r", w_ty, "W_pp"),
    ]
    if ple_codec != "bf16":
        dyn_args += [("buf_r", "half", "SW_pg"), ("buf_r", "half", "SW_pp")]
    dyn_args += [
        ("buf_r", "bfloat", "E_ple"),
        ("buf_r", "bfloat", "NW_ple"),
        ("buf_r", "bfloat", "L_sc"),
        ("buf_w", "bfloat", "OUT"),
        ("tid", "", "tid"),
        ("group_u1", "", "group"),
    ]

    sm_y = f"@tg_{name}_y"
    sm_p = f"@tg_{name}_p"
    sm_r = f"@tg_{name}_r"
    tg_decls = (
        f"{sm_y} = internal unnamed_addr addrspace(3) global [{D} x float] undef, align 16\n"
        f"{sm_p} = internal unnamed_addr addrspace(3) global [{ple_dim} x float] undef, align 16\n"
        f"{sm_r} = internal unnamed_addr addrspace(3) global [{nsg} x float] undef, align 16\n"
    )
    l4_init, l4_reg = _emit_lut4_reg_init("l4") if ple_codec == "slut4b" else (_emit_lut2_reg_init("l2") if ple_codec == "slut2b" else ("", _F32_ZERO))
    inv_d = _f32_llvm_hex(1.0 / float(D))
    eps_h = _f32_llvm_hex(eps)

    def _wg_rms(sq_var: str, pfx: str) -> tuple[str, str]:
        ir_r = (
            f"  %{pfx}_sgs = call fast float @air.simd_sum.f32(float {sq_var}) #15\n"
            f"  %{pfx}_l0 = icmp eq i32 %lane, 0\n"
            f"  br i1 %{pfx}_l0, label %{pfx}_st, label %{pfx}_dn\n"
            f"{pfx}_st:\n"
            f"  %{pfx}_s64 = zext i32 %sg to i64\n"
            f"  %{pfx}_rp = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_r}, i64 0, i64 %{pfx}_s64\n"
            f"  store float %{pfx}_sgs, float addrspace(3)* %{pfx}_rp, align 4\n"
            f"  br label %{pfx}_dn\n"
            f"{pfx}_dn:\n"
            f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            f"  %{pfx}_lt = icmp ult i32 %lane, {nsg}\n"
            f"  %{pfx}_li = select i1 %{pfx}_lt, i32 %lane, i32 0\n"
            f"  %{pfx}_li64 = zext i32 %{pfx}_li to i64\n"
            f"  %{pfx}_lp = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_r}, i64 0, i64 %{pfx}_li64\n"
            f"  %{pfx}_lv = load float, float addrspace(3)* %{pfx}_lp, align 4\n"
            f"  %{pfx}_lm = select i1 %{pfx}_lt, float %{pfx}_lv, float {_F32_ZERO}\n"
            f"  %{pfx}_tot = call fast float @air.simd_sum.f32(float %{pfx}_lm) #15\n"
            f"  %{pfx}_ms = fmul fast float %{pfx}_tot, {inv_d}\n"
            f"  %{pfx}_me = fadd fast float %{pfx}_ms, {eps_h}\n"
            f"  %{pfx}_ir = call fast float @air.fast_rsqrt.f32(float %{pfx}_me) #11\n"
            f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        )
        return ir_r, f"%{pfx}_ir"

    # Step 1: reduce Y_part[0..n_strips, group, d] -> sm_y[d] and accumulate sum-of-squares
    s1 = (
        f"  %b64 = zext i32 %group to i64\n"
        f"  %b_d = mul nuw i64 %b64, {D}\n"
        f"  %b_p = mul nuw i64 %b64, {ple_dim}\n"
        f"  br label %r1_pre\n"
        f"r1_pre:\n"
        f"  br label %r1_hdr\n"
        f"r1_hdr:\n"
        f"  %d1 = phi i32 [ %tid, %r1_pre ], [ %d1_n, %r1_latch ]\n"
        f"  %sq1 = phi float [ {_F32_ZERO}, %r1_pre ], [ %sq1_n, %r1_latch ]\n"
        f"  %d1_ok = icmp ult i32 %d1, {D}\n"
        f"  br i1 %d1_ok, label %r1_body, label %r1_done\n"
        f"r1_body:\n"
        f"  %d1_64 = zext i32 %d1 to i64\n"
        f"  %bd1 = add nuw i64 %b_d, %d1_64\n"
        f"  br label %rs_hdr\n"
        f"rs_hdr:\n"
        f"  %st = phi i32 [ 0, %r1_body ], [ %st_n, %rs_body ]\n"
        f"  %sa = phi float [ {_F32_ZERO}, %r1_body ], [ %sa_n, %rs_body ]\n"
        f"  %st_ok = icmp ult i32 %st, {n_strips}\n"
        f"  br i1 %st_ok, label %rs_body, label %r1_latch\n"
        f"rs_body:\n"
        f"  %st64 = zext i32 %st to i64\n"
        f"  %st_off = mul nuw i64 %st64, {B * D}\n"
        f"  %yp_i = add nuw i64 %st_off, %bd1\n"
        f"  %yp_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y_part, i64 %yp_i\n"
        f"  %yp_b = load bfloat, bfloat addrspace(1)* %yp_p, align 2\n"
        f"  %yp_f = fpext bfloat %yp_b to float\n"
        f"  %sa_n = fadd fast float %sa, %yp_f\n"
        f"  %st_n = add nuw i32 %st, 1\n"
        f"  br label %rs_hdr\n"
        f"r1_latch:\n"
        f"  %smy_p = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* {sm_y}, i64 0, i64 %d1_64\n"
        f"  store float %sa, float addrspace(3)* %smy_p, align 4\n"
        f"  %sq1_n = call fast float @air.fma.f32(float %sa, float %sa, float %sq1) #11\n"
        f"  %d1_n = add nuw i32 %d1, {wg}\n"
        f"  br label %r1_hdr\n"
        f"r1_done:\n"
    )
    rms1_ir, irms1 = _wg_rms("%sq1", "rm1")
    gn1 = f"  %nw1_g = fadd fast float %nw1_f, {_F32_ONE}\n" if gemma_norm else ""
    nw1_v = "%nw1_g" if gemma_norm else "%nw1_f"
    s2 = (
        f"  br label %r2_pre\n"
        f"r2_pre:\n"
        f"  br label %r2_hdr\n"
        f"r2_hdr:\n"
        f"  %d2 = phi i32 [ %tid, %r2_pre ], [ %d2_n, %r2_body ]\n"
        f"  %d2_ok = icmp ult i32 %d2, {D}\n"
        f"  br i1 %d2_ok, label %r2_body, label %r2_done\n"
        f"r2_body:\n"
        f"  %d2_64 = zext i32 %d2 to i64\n"
        f"  %bd2 = add nuw i64 %b_d, %d2_64\n"
        f"  %smy2 = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* {sm_y}, i64 0, i64 %d2_64\n"
        f"  %yv2 = load float, float addrspace(3)* %smy2, align 4\n"
        f"  %nw1_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %NW_ffn, i64 %d2_64\n"
        f"  %nw1_b = load bfloat, bfloat addrspace(1)* %nw1_p, align 2\n"
        f"  %nw1_f = fpext bfloat %nw1_b to float\n"
        f"{gn1}"
        f"  %yn2 = fmul fast float %yv2, {irms1}\n"
        f"  %yw2 = fmul fast float %yn2, {nw1_v}\n"
        f"  %rsp2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %RES, i64 %bd2\n"
        f"  %rsb2 = load bfloat, bfloat addrspace(1)* %rsp2, align 2\n"
        f"  %rsf2 = fpext bfloat %rsb2 to float\n"
        f"  %h2 = fadd fast float %yw2, %rsf2\n"
        f"  store float %h2, float addrspace(3)* %smy2, align 4\n"
        f"  %d2_n = add nuw i32 %d2, {wg}\n"
        f"  br label %r2_hdr\n"
        f"r2_done:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
    )

    # Step 3: PLE gate (D -> ple_dim) -> gelu_tanh * E_ple -> sm_p[ple_dim]
    pg_ir, pg_sums = _emit_codec_dot_row_ir(
        codec=ple_codec, B=1, K=D, sm_x=sm_y, w_buf="%W_pg", sw_buf="%SW_pg",
        row_idx_i32="%pi", lut4_reg=l4_reg, pfx="pg",
    )
    ge_pg_ir, ge_pg_v = _emit_gelu_tanh_ir(pg_sums[0], "pge")
    s3 = (
        f"  br label %p3_pre\n"
        f"p3_pre:\n"
        f"  br label %p3_hdr\n"
        f"p3_hdr:\n"
        f"  %pi = phi i32 [ %sg, %p3_pre ], [ %pi_n, %p3_latch ]\n"
        f"  %pi_ok = icmp ult i32 %pi, {ple_dim}\n"
        f"  br i1 %pi_ok, label %p3_body, label %p3_done\n"
        f"p3_body:\n"
        f"{pg_ir}"
        f"  %p3_l0 = icmp eq i32 %lane, 0\n"
        f"  br i1 %p3_l0, label %p3_st, label %p3_latch\n"
        f"p3_st:\n"
        f"  %pi64 = zext i32 %pi to i64\n"
        f"  %epi = add nuw i64 %b_p, %pi64\n"
        f"  %epp = getelementptr inbounds bfloat, bfloat addrspace(1)* %E_ple, i64 %epi\n"
        f"  %epb = load bfloat, bfloat addrspace(1)* %epp, align 2\n"
        f"  %epf = fpext bfloat %epb to float\n"
        f"{ge_pg_ir}"
        f"  %pmul = fmul fast float {ge_pg_v}, %epf\n"
        f"  %smp_p = getelementptr inbounds [{ple_dim} x float], [{ple_dim} x float] addrspace(3)* {sm_p}, i64 0, i64 %pi64\n"
        f"  store float %pmul, float addrspace(3)* %smp_p, align 4\n"
        f"  br label %p3_latch\n"
        f"p3_latch:\n"
        f"  %pi_n = add nuw i32 %pi, {nsg}\n"
        f"  br label %p3_hdr\n"
        f"p3_done:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
    )

    # Step 4: PLE proj (ple_dim -> D) -> post_ple_norm -> + sm_y[d] -> * layer_scalar -> OUT[b, d]
    pp_ir, pp_sums = _emit_codec_dot_row_ir(
        codec=ple_codec, B=1, K=ple_dim, sm_x=sm_p, w_buf="%W_pp", sw_buf="%SW_pp",
        row_idx_i32="%d4", lut4_reg=l4_reg, pfx="pp",
    )
    # Reuse sm_y? We need sm_y for residual! Store proj output into OUT temporarily as bfloat?
    # Better: use a second 6 KiB TG array sm_pp[D] (total TG = 6 + 6 + 1 = 13 KiB << 32 KiB!)
    sm_pp = f"@tg_{name}_pp"
    tg_decls += f"{sm_pp} = internal unnamed_addr addrspace(3) global [{D} x float] undef, align 16\n"
    s4 = (
        f"  br label %p4_pre\n"
        f"p4_pre:\n"
        f"  br label %p4_hdr\n"
        f"p4_hdr:\n"
        f"  %d4 = phi i32 [ %sg, %p4_pre ], [ %d4_n, %p4_latch ]\n"
        f"  %sq4 = phi float [ {_F32_ZERO}, %p4_pre ], [ %sq4_n, %p4_latch ]\n"
        f"  %d4_ok = icmp ult i32 %d4, {D}\n"
        f"  br i1 %d4_ok, label %p4_body, label %p4_done\n"
        f"p4_body:\n"
        f"{pp_ir}"
        f"  %p4_l0 = icmp eq i32 %lane, 0\n"
        f"  br i1 %p4_l0, label %p4_st, label %p4_nl0\n"
        f"p4_st:\n"
        f"  %d4_64 = zext i32 %d4 to i64\n"
        f"  %smpp_p = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* {sm_pp}, i64 0, i64 %d4_64\n"
        f"  store float {pp_sums[0]}, float addrspace(3)* %smpp_p, align 4\n"
        f"  %sq4_s = call fast float @air.fma.f32(float {pp_sums[0]}, float {pp_sums[0]}, float %sq4) #11\n"
        f"  br label %p4_latch\n"
        f"p4_nl0:\n"
        f"  br label %p4_latch\n"
        f"p4_latch:\n"
        f"  %sq4_n = phi float [ %sq4_s, %p4_st ], [ %sq4, %p4_nl0 ]\n"
        f"  %d4_n = add nuw i32 %d4, {nsg}\n"
        f"  br label %p4_hdr\n"
        f"p4_done:\n"
    )
    rms4_ir, irms4 = _wg_rms("%sq4", "rm4")
    gn4 = f"  %nw4_g = fadd fast float %nw4_f, {_F32_ONE}\n" if gemma_norm else ""
    nw4_v = "%nw4_g" if gemma_norm else "%nw4_f"
    s5 = (
        f"  %lsc_b = load bfloat, bfloat addrspace(1)* %L_sc, align 2\n"
        f"  %lsc_f = fpext bfloat %lsc_b to float\n"
        f"  br label %p5_pre\n"
        f"p5_pre:\n"
        f"  br label %p5_hdr\n"
        f"p5_hdr:\n"
        f"  %d5 = phi i32 [ %tid, %p5_pre ], [ %d5_n, %p5_body ]\n"
        f"  %d5_ok = icmp ult i32 %d5, {D}\n"
        f"  br i1 %d5_ok, label %p5_body, label %p5_done\n"
        f"p5_body:\n"
        f"  %d5_64 = zext i32 %d5 to i64\n"
        f"  %bd5 = add nuw i64 %b_d, %d5_64\n"
        f"  %smy5 = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* {sm_y}, i64 0, i64 %d5_64\n"
        f"  %smpp5 = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* {sm_pp}, i64 0, i64 %d5_64\n"
        f"  %y5 = load float, float addrspace(3)* %smy5, align 4\n"
        f"  %pp5 = load float, float addrspace(3)* %smpp5, align 4\n"
        f"  %nw4_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %NW_ple, i64 %d5_64\n"
        f"  %nw4_b = load bfloat, bfloat addrspace(1)* %nw4_p, align 2\n"
        f"  %nw4_f = fpext bfloat %nw4_b to float\n"
        f"{gn4}"
        f"  %ppn5 = fmul fast float %pp5, {irms4}\n"
        f"  %ppw5 = fmul fast float %ppn5, {nw4_v}\n"
        f"  %sum5 = fadd fast float %y5, %ppw5\n"
        f"  %out5 = fmul fast float %sum5, %lsc_f\n"
        f"  %ob5 = fptrunc float %out5 to bfloat\n"
        f"  %op5 = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 %bd5\n"
        f"  store bfloat %ob5, bfloat addrspace(1)* %op5, align 2\n"
        f"  %d5_n = add nuw i32 %d5, {wg}\n"
        f"  br label %p5_hdr\n"
        f"p5_done:\n"
    )

    ir = (
        f"\n{tg_decls}"
        f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n"
        f"  %sg = lshr i32 %tid, 5\n"
        f"  %lane = and i32 %tid, 31\n"
        f"{l4_init}{s1}{rms1_ir}{s2}{s3}{s4}{rms4_ir}{s5}  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=tuple(dyn_args)), ir)


def emit_fused_lm_head_softcap_topk(
    builder: AirModuleBuilder,
    name: str,
    *,
    vocab_shard: int,
    D: int,
    codec: str = "slut2b",
    rows_per_tg: int = 256,
    nsg: int = 4,
    softcap: float = 30.0,
    fuse_rms_norm: bool = True,
    fuse_fwht64: bool = False,
    apply_norm_weight: bool = True,
    gemma_norm: bool = False,
    eps: float = 1e-6,
) -> AirKernelSpec:
    """Fused final_rms_norm -> AOT coded lm_head GEMV -> softcap -> per-TG argmax (val, id).

    Grid: (ceil(vocab_shard / rows_per_tg), 1, 1), TG: (nsg * 32, 1, 1).
    Writes ONLY 1 (float val, i32 id) pair per TG (~4 KiB total instead of 524 KiB of logits!).
    """
    if (D % 64) != 0 or (rows_per_tg % nsg) != 0:
        raise ValueError(f"lm_head requires D%64==0 and rows_per_tg%nsg==0, got D={D}, rows_per_tg={rows_per_tg}")
    wg = nsg * 32
    w_ty = "bfloat" if codec == "bf16" else "i32"
    dyn_args: list[tuple[str, str, str]] = [("buf_r", "bfloat", "X"), ("buf_r", w_ty, "W")]
    if codec != "bf16":
        dyn_args.append(("buf_r", "half", "SW"))
    if apply_norm_weight:
        dyn_args.append(("buf_r", "bfloat", "NW"))
    dyn_args += [("buf_w", "float", "OUT_VAL"), ("buf_w", "i32", "OUT_ID"), ("tid", "", "tid"), ("group_u1", "", "group")]

    sm_x = f"@tg_{name}_x"
    sm_r = f"@tg_{name}_r"
    sm_v = f"@tg_{name}_v"
    sm_i = f"@tg_{name}_i"
    tg_decls = (
        f"{sm_x} = internal unnamed_addr addrspace(3) global [{D} x float] undef, align 16\n"
        f"{sm_r} = internal unnamed_addr addrspace(3) global [{nsg} x float] undef, align 16\n"
        f"{sm_v} = internal unnamed_addr addrspace(3) global [{nsg} x float] undef, align 16\n"
        f"{sm_i} = internal unnamed_addr addrspace(3) global [{nsg} x i32] undef, align 16\n"
    )
    l4_init, l4_reg = _emit_lut4_reg_init("l4") if codec == "slut4b" else (_emit_lut2_reg_init("l2") if codec == "slut2b" else ("", _F32_ZERO))
    ld_x = _emit_load_x_into_tg_sram(
        B=1, K=D, nsg=nsg, sm_x=sm_x, sm_red=sm_r,
        fuse_rms_norm=fuse_rms_norm, fuse_fwht64=fuse_fwht64, eps=eps,
        apply_norm_weight=apply_norm_weight, gemma_norm=gemma_norm, pfx="ldx",
    )
    neg_inf = _f32_llvm_hex(-1e30)
    sc_h = _f32_llvm_hex(softcap)
    inv_sc_h = _f32_llvm_hex(1.0 / softcap) if softcap > 0.0 else _F32_ONE
    dot_ir, sums = _emit_codec_dot_row_ir(
        codec=codec, B=1, K=D, sm_x=sm_x, w_buf="%W", sw_buf="%SW",
        row_idx_i32="%vrow", lut4_reg=l4_reg, pfx="lmd",
    )
    c_n15 = _f32_llvm_hex(-15.0)
    c_p15 = _f32_llvm_hex(15.0)
    sc_ir = (
        f"  %sc_d0 = fmul fast float {sums[0]}, {inv_sc_h}\n"
        f"  %sc_d = call fast float @air.fast_clamp.f32(float %sc_d0, float {c_n15}, float {c_p15}) #11\n"
        f"  %sc_t = call fast float @air.fast_tanh.f32(float %sc_d) #11\n"
        f"  %logit = fmul fast float %sc_t, {sc_h}\n"
    ) if softcap > 0.0 else f"  %logit = fadd fast float {sums[0]}, {_F32_ZERO}\n"

    body = (
        f"  %v_base = mul nuw i32 %group, {rows_per_tg}\n"
        f"  br label %lm_pre\n"
        f"lm_pre:\n"
        f"  br label %lm_hdr\n"
        f"lm_hdr:\n"
        f"  %vi = phi i32 [ %sg, %lm_pre ], [ %vi_n, %lm_latch ]\n"
        f"  %bv = phi float [ {neg_inf}, %lm_pre ], [ %bv_n, %lm_latch ]\n"
        f"  %bi = phi i32 [ 0, %lm_pre ], [ %bi_n, %lm_latch ]\n"
        f"  %vi_ok = icmp ult i32 %vi, {rows_per_tg}\n"
        f"  br i1 %vi_ok, label %lm_chk, label %lm_done\n"
        f"lm_chk:\n"
        f"  %vrow = add nuw i32 %v_base, %vi\n"
        f"  %v_in = icmp ult i32 %vrow, {vocab_shard}\n"
        f"  br i1 %v_in, label %lm_body, label %lm_done\n"
        f"lm_body:\n"
        f"{dot_ir}{sc_ir}"
        f"  %gt = fcmp fast ogt float %logit, %bv\n"
        f"  %bv_u = select i1 %gt, float %logit, float %bv\n"
        f"  %bi_u = select i1 %gt, i32 %vrow, i32 %bi\n"
        f"  br label %lm_latch\n"
        f"lm_latch:\n"
        f"  %bv_n = phi float [ %bv_u, %lmd_done ]\n"
        f"  %bi_n = phi i32 [ %bi_u, %lmd_done ]\n"
        f"  %vi_n = add nuw i32 %vi, {nsg}\n"
        f"  br label %lm_hdr\n"
        f"lm_done:\n"
        f"  %l0 = icmp eq i32 %lane, 0\n"
        f"  br i1 %l0, label %st_sg, label %st_sg_dn\n"
        f"st_sg:\n"
        f"  %sg64 = zext i32 %sg to i64\n"
        f"  %vp = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_v}, i64 0, i64 %sg64\n"
        f"  %ip = getelementptr inbounds [{nsg} x i32], [{nsg} x i32] addrspace(3)* {sm_i}, i64 0, i64 %sg64\n"
        f"  store float %bv, float addrspace(3)* %vp, align 4\n"
        f"  store i32 %bi, i32 addrspace(3)* %ip, align 4\n"
        f"  br label %st_sg_dn\n"
        f"st_sg_dn:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        f"  %t0 = icmp eq i32 %tid, 0\n"
        f"  br i1 %t0, label %fin, label %ret_bb\n"
        f"fin:\n"
    )
    fin_l: list[str] = []
    fin_l.append(
        f"  %fv0p = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_v}, i64 0, i64 0\n"
        f"  %fi0p = getelementptr inbounds [{nsg} x i32], [{nsg} x i32] addrspace(3)* {sm_i}, i64 0, i64 0\n"
        f"  %fv0 = load float, float addrspace(3)* %fv0p, align 4\n"
        f"  %fi0 = load i32, i32 addrspace(3)* %fi0p, align 4\n"
    )
    cv, ci = "%fv0", "%fi0"
    for s in range(1, nsg):
        fin_l.append(
            f"  %fv{s}p = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_v}, i64 0, i64 {s}\n"
            f"  %fi{s}p = getelementptr inbounds [{nsg} x i32], [{nsg} x i32] addrspace(3)* {sm_i}, i64 0, i64 {s}\n"
            f"  %fv{s} = load float, float addrspace(3)* %fv{s}p, align 4\n"
            f"  %fi{s} = load i32, i32 addrspace(3)* %fi{s}p, align 4\n"
            f"  %fg{s} = fcmp fast ogt float %fv{s}, {cv}\n"
            f"  %mv{s} = select i1 %fg{s}, float %fv{s}, float {cv}\n"
            f"  %mi{s} = select i1 %fg{s}, i32 %fi{s}, i32 {ci}\n"
        )
        cv, ci = f"%mv{s}", f"%mi{s}"
    fin_l.append(
        f"  %g64 = zext i32 %group to i64\n"
        f"  %ovp = getelementptr inbounds float, float addrspace(1)* %OUT_VAL, i64 %g64\n"
        f"  %oip = getelementptr inbounds i32, i32 addrspace(1)* %OUT_ID, i64 %g64\n"
        f"  store float {cv}, float addrspace(1)* %ovp, align 4\n"
        f"  store i32 {ci}, i32 addrspace(1)* %oip, align 4\n"
        f"  br label %ret_bb\n"
        f"ret_bb:\n"
    )

    ir = (
        f"\n{tg_decls}"
        f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n"
        f"  %sg = lshr i32 %tid, 5\n"
        f"  %lane = and i32 %tid, 31\n"
        f"{l4_init}{ld_x}{body}{''.join(fin_l)}  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=tuple(dyn_args)), ir)


def emit_fused_gemma4_mqa_had_kv_decode(
    builder: AirModuleBuilder,
    name: str,
    *,
    num_q_heads: int = 8,
    head_dim: int = 256,
    kv_len: int = 512,
    kv_codec: str = "bf16",
    num_splits: int = 1,
    scale: float | None = None,
) -> AirKernelSpec:
    """Fused MQA (8Q:1KV) decode attention with homomorphic FWHT64+INT4 or BF16 KV cache.

    Grid: (num_q_heads, num_splits, 1), TG: (32, 1, 1) (1 simdgroup per (head, split)).
    Supports direct output (num_splits == 1 -> O[H, D] bfloat16) or associative F11 split-K
    (num_splits > 1 -> O_part[S, H, D] float, M_part[S, H] float, L_part[S, H] float).
    When kv_codec == 'had_int4', K/V are stored in FWHT64-rotated INT4 (block-64 half scale),
    and Q is rotated inline in registers for homomorphic (HQ)(HK)^T == QK^T without decoding K.
    """
    if (head_dim % 64) != 0 or num_q_heads < 1 or kv_len < 1 or num_splits < 1:
        raise ValueError(f"Invalid MQA decode dims: H={num_q_heads}, D={head_dim}, L={kv_len}, S={num_splits}")
    d_per_lane = head_dim // 32
    eff_sc = (1.0 / math.sqrt(float(head_dim))) if scale is None else float(scale)
    sc_h = _f32_llvm_hex(eff_sc)
    neg_inf = _f32_llvm_hex(-1e30)
    is_q4 = kv_codec == "had_int4"

    dyn_args: list[tuple[str, str, str]] = [
        ("buf_r", "bfloat", "Q"),
        ("buf_r", "i32" if is_q4 else "bfloat", "K_cache"),
        ("buf_r", "i32" if is_q4 else "bfloat", "V_cache"),
    ]
    if is_q4:
        dyn_args += [("buf_r", "half", "SK"), ("buf_r", "half", "SV")]
    if num_splits == 1:
        dyn_args += [("buf_w", "bfloat", "O")]
    else:
        dyn_args += [("buf_w", "float", "O_part"), ("buf_w", "float", "M_part"), ("buf_w", "float", "L_part")]
    dyn_args += [("lane", "", "lane"), ("group_u2", "", "group")]

    # Load Q[head, head_dim] into d_per_lane registers per lane (head_dim=256 -> 8 regs; 512 -> 16 regs!)
    lines: list[str] = [
        "  %h_idx = extractelement <2 x i32> %group, i64 0\n",
        "  %s_idx = extractelement <2 x i32> %group, i64 1\n",
        "  %h64 = zext i32 %h_idx to i64\n",
        f"  %qbase = mul nuw i64 %h64, {head_dim}\n",
        "  %lane64 = zext i32 %lane to i64\n",
    ]
    if is_q4:
        lines.append("  %lane2 = shl nuw i32 %lane, 1\n")
        lines.append(_emit_rad_sign_hoist((~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)))
    q_regs: list[str] = []
    if is_q4:
        # Process in blocks of 64 (2 elems per lane per block) so FWHT64 runs inline in registers!
        n_qblks = head_dim // 64
        lines.append("  %l2 = shl nuw i32 %lane, 1\n  %l2_64 = zext i32 %l2 to i64\n")
        for qb in range(n_qblks):
            lines.append(
                f"  %qi0_{qb} = add nuw i64 %qbase, {qb * 64}\n"
                f"  %qa_{qb} = add nuw i64 %qi0_{qb}, %l2_64\n"
                f"  %qb_{qb} = add nuw i64 %qa_{qb}, 1\n"
                f"  %qpa_{qb} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Q, i64 %qa_{qb}\n"
                f"  %qpb_{qb} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Q, i64 %qb_{qb}\n"
                f"  %qba_{qb} = load bfloat, bfloat addrspace(1)* %qpa_{qb}, align 2\n"
                f"  %qbb_{qb} = load bfloat, bfloat addrspace(1)* %qpb_{qb}, align 2\n"
                f"  %qfa_{qb} = fpext bfloat %qba_{qb} to float\n"
                f"  %qfb_{qb} = fpext bfloat %qbb_{qb} to float\n"
            )
            fw_ir, fa, fb = _emit_fwht64_ssa(f"%qfa_{qb}", f"%qfb_{qb}", "%lane", f"qfw{qb}", apply_sign=True)
            lines.append(fw_ir + "\n")
            lines.append(
                f"  %qsa_{qb} = fmul fast float {fa}, {sc_h}\n"
                f"  %qsb_{qb} = fmul fast float {fb}, {sc_h}\n"
            )
            q_regs += [f"%qsa_{qb}", f"%qsb_{qb}"]
    else:
        for d in range(d_per_lane):
            lines.append(
                f"  %qi_{d} = add nuw i64 %qbase, {d * 32}\n"
                f"  %qix_{d} = add nuw i64 %qi_{d}, %lane64\n"
                f"  %qp_{d} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Q, i64 %qix_{d}\n"
                f"  %qb_{d} = load bfloat, bfloat addrspace(1)* %qp_{d}, align 2\n"
                f"  %qf_{d} = fpext bfloat %qb_{d} to float\n"
                f"  %qs_{d} = fmul fast float %qf_{d}, {sc_h}\n"
            )
            q_regs.append(f"%qs_{d}")

    # Split range [p_start, p_end) over kv_len
    chunk = (kv_len + num_splits - 1) // num_splits
    lines.append(
        f"  %p_start = mul nuw i32 %s_idx, {chunk}\n"
        f"  %p_end_r = add nuw i32 %p_start, {chunk}\n"
        f"  %p_lt = icmp ult i32 %p_end_r, {kv_len}\n"
        f"  %p_end = select i1 %p_lt, i32 %p_end_r, i32 {kv_len}\n"
        f"  br label %kv_pre\n"
        f"kv_pre:\n"
        f"  br label %kv_hdr\n"
        f"kv_hdr:\n"
        f"  %pos = phi i32 [ %p_start, %kv_pre ], [ %pos_n, %kv_body ]\n"
        f"  %m_acc = phi float [ {neg_inf}, %kv_pre ], [ %m_new, %kv_body ]\n"
        f"  %l_acc = phi float [ {_F32_ZERO}, %kv_pre ], [ %l_new, %kv_body ]\n"
    )
    for d in range(d_per_lane):
        lines.append(f"  %o_acc_{d} = phi float [ {_F32_ZERO}, %kv_pre ], [ %o_new_{d}, %kv_body ]\n")
    lines.append(
        "  %p_ok = icmp ult i32 %pos, %p_end\n"
        "  br i1 %p_ok, label %kv_body, label %kv_done\n"
        "kv_body:\n"
        "  %pos64 = zext i32 %pos to i64\n"
    )

    if is_q4:
        # Packed INT4 signed (-8..+7 stored as +8 bias 0..15) 8/i32, 2 values per lane per block-64
        n_qblks = head_dim // 64
        words_pos = head_dim // 8
        c_bias = _f32_llvm_hex(-8.0)
        lines.append(
            f"  %kv_wb = mul nuw i64 %pos64, {words_pos}\n"
            f"  %kv_sb = mul nuw i64 %pos64, {n_qblks}\n"
            "  %lw = lshr i32 %lane, 2\n"
            "  %ls = and i32 %lane, 3\n"
            "  %lsh = shl nuw i32 %ls, 3\n"
            "  %lw64 = zext i32 %lw to i64\n"
        )
        dot_cur = _F32_ZERO
        v_regs: list[str] = []
        for qb in range(n_qblks):
            lines.append(
                f"  %si_{qb} = add nuw i64 %kv_sb, {qb}\n"
                f"  %skp_{qb} = getelementptr inbounds half, half addrspace(1)* %SK, i64 %si_{qb}\n"
                f"  %svp_{qb} = getelementptr inbounds half, half addrspace(1)* %SV, i64 %si_{qb}\n"
                f"  %skh_{qb} = load half, half addrspace(1)* %skp_{qb}, align 2\n"
                f"  %svh_{qb} = load half, half addrspace(1)* %svp_{qb}, align 2\n"
                f"  %skf_{qb} = fpext half %skh_{qb} to float\n"
                f"  %svf_{qb} = fpext half %svh_{qb} to float\n"
                f"  %wi_{qb} = add nuw i64 %kv_wb, {qb * 8}\n"
                f"  %wix_{qb} = add nuw i64 %wi_{qb}, %lw64\n"
                f"  %kp_{qb} = getelementptr inbounds i32, i32 addrspace(1)* %K_cache, i64 %wix_{qb}\n"
                f"  %vp_{qb} = getelementptr inbounds i32, i32 addrspace(1)* %V_cache, i64 %wix_{qb}\n"
                f"  %kpk_{qb} = load i32, i32 addrspace(1)* %kp_{qb}, align 4\n"
                f"  %vpk_{qb} = load i32, i32 addrspace(1)* %vp_{qb}, align 4\n"
                f"  %ksh_{qb} = lshr i32 %kpk_{qb}, %lsh\n"
                f"  %vsh_{qb} = lshr i32 %vpk_{qb}, %lsh\n"
                f"  %ka_i_{qb} = and i32 %ksh_{qb}, 15\n"
                f"  %kb_s_{qb} = lshr i32 %ksh_{qb}, 4\n"
                f"  %kb_i_{qb} = and i32 %kb_s_{qb}, 15\n"
                f"  %va_i_{qb} = and i32 %vsh_{qb}, 15\n"
                f"  %vb_s_{qb} = lshr i32 %vsh_{qb}, 4\n"
                f"  %vb_i_{qb} = and i32 %vb_s_{qb}, 15\n"
                f"  %ka_f0_{qb} = call fast float @air.convert.f.f32.s.i32(i32 %ka_i_{qb}) #11\n"
                f"  %kb_f0_{qb} = call fast float @air.convert.f.f32.s.i32(i32 %kb_i_{qb}) #11\n"
                f"  %va_f0_{qb} = call fast float @air.convert.f.f32.s.i32(i32 %va_i_{qb}) #11\n"
                f"  %vb_f0_{qb} = call fast float @air.convert.f.f32.s.i32(i32 %vb_i_{qb}) #11\n"
                f"  %ka_f1_{qb} = fadd fast float %ka_f0_{qb}, {c_bias}\n"
                f"  %kb_f1_{qb} = fadd fast float %kb_f0_{qb}, {c_bias}\n"
                f"  %va_f1_{qb} = fadd fast float %va_f0_{qb}, {c_bias}\n"
                f"  %vb_f1_{qb} = fadd fast float %vb_f0_{qb}, {c_bias}\n"
                f"  %ka_f_{qb} = fmul fast float %ka_f1_{qb}, %skf_{qb}\n"
                f"  %kb_f_{qb} = fmul fast float %kb_f1_{qb}, %skf_{qb}\n"
                f"  %va_f_{qb} = fmul fast float %va_f1_{qb}, %svf_{qb}\n"
                f"  %vb_f_{qb} = fmul fast float %vb_f1_{qb}, %svf_{qb}\n"
            )
            v_regs += [f"%va_f_{qb}", f"%vb_f_{qb}"]
            qa_r, qb_r = q_regs[2 * qb], q_regs[2 * qb + 1]
            if dot_cur == _F32_ZERO:
                lines.append(f"  %da_{qb} = fmul fast float {qa_r}, %ka_f_{qb}\n")
            else:
                lines.append(f"  %da_{qb} = call fast float @air.fma.f32(float {qa_r}, float %ka_f_{qb}, float {dot_cur}) #11\n")
            lines.append(f"  %db_{qb} = call fast float @air.fma.f32(float {qb_r}, float %kb_f_{qb}, float %da_{qb}) #11\n")
            dot_cur = f"%db_{qb}"
    else:
        lines.append(f"  %kvb = mul nuw i64 %pos64, {head_dim}\n")
        dot_cur = _F32_ZERO
        v_regs = []
        for d in range(d_per_lane):
            lines.append(
                f"  %kvi_{d} = add nuw i64 %kvb, {d * 32}\n"
                f"  %kvix_{d} = add nuw i64 %kvi_{d}, %lane64\n"
                f"  %kp_{d} = getelementptr inbounds bfloat, bfloat addrspace(1)* %K_cache, i64 %kvix_{d}\n"
                f"  %vp_{d} = getelementptr inbounds bfloat, bfloat addrspace(1)* %V_cache, i64 %kvix_{d}\n"
                f"  %kb_{d} = load bfloat, bfloat addrspace(1)* %kp_{d}, align 2\n"
                f"  %vb_{d} = load bfloat, bfloat addrspace(1)* %vp_{d}, align 2\n"
                f"  %kf_{d} = fpext bfloat %kb_{d} to float\n"
                f"  %vf_{d} = fpext bfloat %vb_{d} to float\n"
            )
            v_regs.append(f"%vf_{d}")
            if dot_cur == _F32_ZERO:
                lines.append(f"  %dd_{d} = fmul fast float {q_regs[d]}, %kf_{d}\n")
            else:
                lines.append(f"  %dd_{d} = call fast float @air.fma.f32(float {q_regs[d]}, float %kf_{d}, float {dot_cur}) #11\n")
            dot_cur = f"%dd_{d}"

    # Online softmax update (Milakov-Gimelshein C1 monoid)
    lines.append(
        f"  %score = call fast float @air.simd_sum.f32(float {dot_cur}) #15\n"
        f"  %m_new = call fast float @air.fast_fmax.f32(float %m_acc, float %score) #11\n"
        f"  %dm_old = fsub fast float %m_acc, %m_new\n"
        f"  %dm_cur = fsub fast float %score, %m_new\n"
        f"  %alpha = call fast float @air.fast_exp.f32(float %dm_old) #11\n"
        f"  %p_w = call fast float @air.fast_exp.f32(float %dm_cur) #11\n"
        f"  %l_new = call fast float @air.fma.f32(float %l_acc, float %alpha, float %p_w) #11\n"
    )
    for d in range(d_per_lane):
        lines.append(
            f"  %o_sc_{d} = fmul fast float %o_acc_{d}, %alpha\n"
            f"  %o_new_{d} = call fast float @air.fma.f32(float %p_w, float {v_regs[d]}, float %o_sc_{d}) #11\n"
        )
    lines.append(
        "  %pos_n = add nuw i32 %pos, 1\n"
        "  br label %kv_hdr\n"
        "kv_done:\n"
    )

    # If had_int4, inverse-FWHT64 on accumulated O_acc in registers!
    o_final: list[str] = []
    if is_q4:
        n_qblks = head_dim // 64
        for qb in range(n_qblks):
            fw_ir, fa, fb = _emit_fwht64_ssa(f"%o_acc_{2 * qb}", f"%o_acc_{2 * qb + 1}", "%lane", f"ofw{qb}", apply_sign=False)
            lines.append(fw_ir + "\n")
            lines.append(
                f"  %osa_{qb} = fmul fast float {fa}, %rs0\n"
                f"  %osb_{qb} = fmul fast float {fb}, %rs1\n"
            )
            o_final += [f"%osa_{qb}", f"%osb_{qb}"]
    else:
        o_final = [f"%o_acc_{d}" for d in range(d_per_lane)]

    if num_splits == 1:
        eps_s = _f32_llvm_hex(1e-9)
        lines.append(
            f"  %l_safe = call fast float @air.fast_fmax.f32(float %l_acc, float {eps_s}) #11\n"
            f"  %inv_l = fdiv fast float {_F32_ONE}, %l_safe\n"
        )
        if is_q4:
            for qb in range(head_dim // 64):
                lines.append(
                    f"  %oa_{qb} = fmul fast float {o_final[2 * qb]}, %inv_l\n"
                    f"  %ob_{qb} = fmul fast float {o_final[2 * qb + 1]}, %inv_l\n"
                    f"  %oba_{qb} = fptrunc float %oa_{qb} to bfloat\n"
                    f"  %obb_{qb} = fptrunc float %ob_{qb} to bfloat\n"
                    f"  %oia_{qb} = add nuw i64 %qbase, {qb * 64}\n"
                    f"  %oix0_{qb} = add nuw i64 %oia_{qb}, %l2_64\n"
                    f"  %oix1_{qb} = add nuw i64 %oix0_{qb}, 1\n"
                    f"  %opa_{qb} = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %oix0_{qb}\n"
                    f"  %opb_{qb} = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %oix1_{qb}\n"
                    f"  store bfloat %oba_{qb}, bfloat addrspace(1)* %opa_{qb}, align 2\n"
                    f"  store bfloat %obb_{qb}, bfloat addrspace(1)* %opb_{qb}, align 2\n"
                )
        else:
            for d in range(d_per_lane):
                lines.append(
                    f"  %on_{d} = fmul fast float {o_final[d]}, %inv_l\n"
                    f"  %ob_{d} = fptrunc float %on_{d} to bfloat\n"
                    f"  %oi_{d} = add nuw i64 %qbase, {d * 32}\n"
                    f"  %oix_{d} = add nuw i64 %oi_{d}, %lane64\n"
                    f"  %op_{d} = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %oix_{d}\n"
                    f"  store bfloat %ob_{d}, bfloat addrspace(1)* %op_{d}, align 2\n"
                )
    else:
        lines.append(
            f"  %s64 = zext i32 %s_idx to i64\n"
            f"  %sh_off = mul nuw i64 %s64, {num_q_heads}\n"
            f"  %sh_idx = add nuw i64 %sh_off, %h64\n"
            f"  %ob_base = mul nuw i64 %sh_idx, {head_dim}\n"
        )
        if is_q4:
            for qb in range(head_dim // 64):
                lines.append(
                    f"  %oia_{qb} = add nuw i64 %ob_base, {qb * 64}\n"
                    f"  %oix0_{qb} = add nuw i64 %oia_{qb}, %l2_64\n"
                    f"  %oix1_{qb} = add nuw i64 %oix0_{qb}, 1\n"
                    f"  %opa_{qb} = getelementptr inbounds float, float addrspace(1)* %O_part, i64 %oix0_{qb}\n"
                    f"  %opb_{qb} = getelementptr inbounds float, float addrspace(1)* %O_part, i64 %oix1_{qb}\n"
                    f"  store float {o_final[2 * qb]}, float addrspace(1)* %opa_{qb}, align 4\n"
                    f"  store float {o_final[2 * qb + 1]}, float addrspace(1)* %opb_{qb}, align 4\n"
                )
        else:
            for d in range(d_per_lane):
                lines.append(
                    f"  %oi_{d} = add nuw i64 %ob_base, {d * 32}\n"
                    f"  %oix_{d} = add nuw i64 %oi_{d}, %lane64\n"
                    f"  %op_{d} = getelementptr inbounds float, float addrspace(1)* %O_part, i64 %oix_{d}\n"
                    f"  store float {o_final[d]}, float addrspace(1)* %op_{d}, align 4\n"
                )
        lines.append(
            "  %isl0 = icmp eq i32 %lane, 0\n"
            "  br i1 %isl0, label %st_ml, label %ret_bb\n"
            "st_ml:\n"
            "  %mp = getelementptr inbounds float, float addrspace(1)* %M_part, i64 %sh_idx\n"
            "  %lp = getelementptr inbounds float, float addrspace(1)* %L_part, i64 %sh_idx\n"
            "  store float %m_acc, float addrspace(1)* %mp, align 4\n"
            "  store float %l_acc, float addrspace(1)* %lp, align 4\n"
            "  br label %ret_bb\n"
            "ret_bb:\n"
        )

    ir = (
        f"\ndefine void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n{''.join(lines)}  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", 32, dyn_args=tuple(dyn_args)), ir)


def emit_reduce_postnorm_decode(
    builder: AirModuleBuilder,
    name: str,
    *,
    B: int,
    D: int,
    n_strips: int,
    nsg: int = 8,
    eps: float = 1e-6,
    gemma_norm: bool = False,
    apply_layer_scalar: bool = False,
) -> AirKernelSpec:
    """Fast 256-thread vectorized strip-reduction + RMSNorm + residual (+ optional layer_scalar).

    Grid: (B, 1, 1), TG: (nsg * 32, 1, 1).
    When n_strips == 1, acts as a fused post-norm + residual + optional layer_scalar kernel (~2 us).
    """
    if (D % 64) != 0:
        raise ValueError(f"D ({D}) must be a multiple of 64")
    wg = nsg * 32
    dyn_args: list[tuple[str, str, str]] = [
        ("buf_r", "bfloat", "Y_part"),
        ("buf_r", "bfloat", "RES"),
        ("buf_r", "bfloat", "NW"),
    ]
    if apply_layer_scalar:
        dyn_args.append(("buf_r", "bfloat", "L_sc"))
    dyn_args += [("buf_w", "bfloat", "OUT"), ("tid", "", "tid"), ("group_u1", "", "group")]

    sm_y = f"@tg_{name}_y"
    sm_r = f"@tg_{name}_r"
    tg_decls = (
        f"{sm_y} = internal unnamed_addr addrspace(3) global [{D} x float] undef, align 16\n"
        f"{sm_r} = internal unnamed_addr addrspace(3) global [{nsg} x float] undef, align 16\n"
    )
    inv_d = _f32_llvm_hex(1.0 / float(D))
    eps_h = _f32_llvm_hex(eps)
    gn = f"  %nwg = fadd fast float %nwf, {_F32_ONE}\n" if gemma_norm else ""
    nw_v = "%nwg" if gemma_norm else "%nwf"
    lsc_ld = "  %lsc_b = load bfloat, bfloat addrspace(1)* %L_sc, align 2\n  %lsc_f = fpext bfloat %lsc_b to float\n" if apply_layer_scalar else ""
    lsc_mul = "  %out_v = fmul fast float %h2, %lsc_f\n" if apply_layer_scalar else "  %out_v = fadd fast float %h2, 0.000000e+00\n"

    # Unrolled strip sum (or single load when n_strips == 1)
    if n_strips == 1:
        sum_blk = (
            "  %yp_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y_part, i64 %bd1\n"
            "  %yp_b = load bfloat, bfloat addrspace(1)* %yp_p, align 2\n"
            "  %sa = fpext bfloat %yp_b to float\n"
            "  br label %r1_latch\n"
        )
    else:
        sum_blk = (
            "  br label %rs_hdr\n"
            "rs_hdr:\n"
            "  %st = phi i32 [ 0, %r1_body ], [ %st_n, %rs_body ]\n"
            f"  %sa = phi float [ {_F32_ZERO}, %r1_body ], [ %sa_n, %rs_body ]\n"
            f"  %st_ok = icmp ult i32 %st, {n_strips}\n"
            "  br i1 %st_ok, label %rs_body, label %r1_latch\n"
            "rs_body:\n"
            "  %st64 = zext i32 %st to i64\n"
            f"  %st_off = mul nuw i64 %st64, {B * D}\n"
            "  %yp_i = add nuw i64 %st_off, %bd1\n"
            "  %yp_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y_part, i64 %yp_i\n"
            "  %yp_b = load bfloat, bfloat addrspace(1)* %yp_p, align 2\n"
            "  %yp_f = fpext bfloat %yp_b to float\n"
            "  %sa_n = fadd fast float %sa, %yp_f\n"
            "  %st_n = add nuw i32 %st, 1\n"
            "  br label %rs_hdr\n"
        )

    ir = (
        f"\n{tg_decls}"
        f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n"
        f"  %sg = lshr i32 %tid, 5\n"
        f"  %lane = and i32 %tid, 31\n"
        f"  %b64 = zext i32 %group to i64\n"
        f"  %b_d = mul nuw i64 %b64, {D}\n"
        f"{lsc_ld}"
        f"  br label %r1_pre\n"
        f"r1_pre:\n"
        f"  br label %r1_hdr\n"
        f"r1_hdr:\n"
        f"  %d1 = phi i32 [ %tid, %r1_pre ], [ %d1_n, %r1_latch ]\n"
        f"  %sq1 = phi float [ {_F32_ZERO}, %r1_pre ], [ %sq1_n, %r1_latch ]\n"
        f"  %d1_ok = icmp ult i32 %d1, {D}\n"
        f"  br i1 %d1_ok, label %r1_body, label %r1_done\n"
        f"r1_body:\n"
        f"  %d1_64 = zext i32 %d1 to i64\n"
        f"  %bd1 = add nuw i64 %b_d, %d1_64\n"
        f"{sum_blk}"
        f"r1_latch:\n"
        f"  %smy_p = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* {sm_y}, i64 0, i64 %d1_64\n"
        f"  store float %sa, float addrspace(3)* %smy_p, align 4\n"
        f"  %sq1_n = call fast float @air.fma.f32(float %sa, float %sa, float %sq1) #11\n"
        f"  %d1_n = add nuw i32 %d1, {wg}\n"
        f"  br label %r1_hdr\n"
        f"r1_done:\n"
        f"  %sgs = call fast float @air.simd_sum.f32(float %sq1) #15\n"
        f"  %l0 = icmp eq i32 %lane, 0\n"
        f"  br i1 %l0, label %st_sg, label %st_dn\n"
        f"st_sg:\n"
        f"  %s64 = zext i32 %sg to i64\n"
        f"  %rp = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_r}, i64 0, i64 %s64\n"
        f"  store float %sgs, float addrspace(3)* %rp, align 4\n"
        f"  br label %st_dn\n"
        f"st_dn:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        f"  %lt = icmp ult i32 %lane, {nsg}\n"
        f"  %li = select i1 %lt, i32 %lane, i32 0\n"
        f"  %li64 = zext i32 %li to i64\n"
        f"  %lp = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_r}, i64 0, i64 %li64\n"
        f"  %lv = load float, float addrspace(3)* %lp, align 4\n"
        f"  %lm = select i1 %lt, float %lv, float {_F32_ZERO}\n"
        f"  %tot = call fast float @air.simd_sum.f32(float %lm) #15\n"
        f"  %ms = fmul fast float %tot, {inv_d}\n"
        f"  %me = fadd fast float %ms, {eps_h}\n"
        f"  %irms = call fast float @air.fast_rsqrt.f32(float %me) #11\n"
        f"  br label %r2_pre\n"
        f"r2_pre:\n"
        f"  br label %r2_hdr\n"
        f"r2_hdr:\n"
        f"  %d2 = phi i32 [ %tid, %r2_pre ], [ %d2_n, %r2_body ]\n"
        f"  %d2_ok = icmp ult i32 %d2, {D}\n"
        f"  br i1 %d2_ok, label %r2_body, label %r2_done\n"
        f"r2_body:\n"
        f"  %d2_64 = zext i32 %d2 to i64\n"
        f"  %bd2 = add nuw i64 %b_d, %d2_64\n"
        f"  %smy2 = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* {sm_y}, i64 0, i64 %d2_64\n"
        f"  %yv2 = load float, float addrspace(3)* %smy2, align 4\n"
        f"  %nwp = getelementptr inbounds bfloat, bfloat addrspace(1)* %NW, i64 %d2_64\n"
        f"  %nwb = load bfloat, bfloat addrspace(1)* %nwp, align 2\n"
        f"  %nwf = fpext bfloat %nwb to float\n"
        f"{gn}"
        f"  %yn2 = fmul fast float %yv2, %irms\n"
        f"  %yw2 = fmul fast float %yn2, {nw_v}\n"
        f"  %rsp2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %RES, i64 %bd2\n"
        f"  %rsb2 = load bfloat, bfloat addrspace(1)* %rsp2, align 2\n"
        f"  %rsf2 = fpext bfloat %rsb2 to float\n"
        f"  %h2 = fadd fast float %yw2, %rsf2\n"
        f"{lsc_mul}"
        f"  %ob2 = fptrunc float %out_v to bfloat\n"
        f"  %op2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 %bd2\n"
        f"  store bfloat %ob2, bfloat addrspace(1)* %op2, align 2\n"
        f"  %d2_n = add nuw i32 %d2, {wg}\n"
        f"  br label %r2_hdr\n"
        f"r2_done:\n"
        f"  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=tuple(dyn_args)), ir)


def emit_ple_gate_act_decode(
    builder: AirModuleBuilder,
    name: str,
    *,
    B: int,
    D: int,
    ple_dim: int = 256,
    codec: str = "slut4b",
    nsg: int = 4,
    rows_per_sg: int = 2,
) -> AirKernelSpec:
    """Multi-TG parallel PLE gate GEMV (D -> ple_dim) fused with gelu_tanh * E_ple.

    Grid: (ceil(ple_dim / (nsg * rows_per_sg)), 1, 1) -> 32 TGs saturating GPU (~3 us!).
    """
    wg = nsg * 32
    rows_per_tg = nsg * rows_per_sg
    w_ty = "bfloat" if codec == "bf16" else "i32"
    dyn_args: list[tuple[str, str, str]] = [("buf_r", "bfloat", "X"), ("buf_r", w_ty, "W")]
    if codec != "bf16":
        dyn_args.append(("buf_r", "half", "SW"))
    dyn_args += [("buf_r", "bfloat", "E_ple"), ("buf_w", "bfloat", "O"), ("tid", "", "tid"), ("group_u1", "", "group")]

    sm_x = f"@tg_{name}_x"
    tg_decls = f"{sm_x} = internal unnamed_addr addrspace(3) global [{B * D} x float] undef, align 16\n"
    l_init, l_reg = _emit_lut4_reg_init("l4") if codec == "slut4b" else (_emit_lut2_reg_init("l2") if codec == "slut2b" else ("", _F32_ZERO))
    ld_x = _emit_load_x_into_tg_sram(B=B, K=D, nsg=nsg, sm_x=sm_x, sm_red="", fuse_rms_norm=False, fuse_fwht64=False, pfx="ldx")

    row_blocks: list[str] = []
    for ri in range(rows_per_sg):
        rp = f"r{ri}"
        row_blocks.append(
            f"  %{rp}_tg = mul nuw i32 %group, {rows_per_tg}\n"
            f"  %{rp}_sg = mul nuw i32 %sg, {rows_per_sg}\n"
            f"  %{rp}_it = add nuw i32 %{rp}_sg, {ri}\n"
            f"  %{rp}_row = add nuw i32 %{rp}_tg, %{rp}_it\n"
            f"  %{rp}_ok = icmp ult i32 %{rp}_row, {ple_dim}\n"
            f"  br i1 %{rp}_ok, label %{rp}_go, label %{rp}_sk\n"
            f"{rp}_go:\n"
        )
        dot_ir, sums = _emit_codec_dot_row_ir(
            codec=codec, B=B, K=D, sm_x=sm_x, w_buf="%W", sw_buf="%SW",
            row_idx_i32=f"%{rp}_row", lut4_reg=l_reg, pfx=f"{rp}_d",
        )
        row_blocks.append(dot_ir)
        row_blocks.append(
            f"  %{rp}_l0 = icmp eq i32 %lane, 0\n"
            f"  br i1 %{rp}_l0, label %{rp}_st, label %{rp}_sk\n"
            f"{rp}_st:\n"
            f"  %{rp}_r64 = zext i32 %{rp}_row to i64\n"
        )
        for bi in range(B):
            ge_ir, ge_v = _emit_gelu_tanh_ir(sums[bi], f"{rp}_g{bi}")
            row_blocks.append(
                f"{ge_ir}"
                f"  %{rp}_oi{bi} = add nuw i64 %{rp}_r64, {bi * ple_dim}\n"
                f"  %{rp}_ep{bi} = getelementptr inbounds bfloat, bfloat addrspace(1)* %E_ple, i64 %{rp}_oi{bi}\n"
                f"  %{rp}_eb{bi} = load bfloat, bfloat addrspace(1)* %{rp}_ep{bi}, align 2\n"
                f"  %{rp}_ef{bi} = fpext bfloat %{rp}_eb{bi} to float\n"
                f"  %{rp}_mv{bi} = fmul fast float {ge_v}, %{rp}_ef{bi}\n"
                f"  %{rp}_ob{bi} = fptrunc float %{rp}_mv{bi} to bfloat\n"
                f"  %{rp}_op{bi} = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %{rp}_oi{bi}\n"
                f"  store bfloat %{rp}_ob{bi}, bfloat addrspace(1)* %{rp}_op{bi}, align 2\n"
            )
        row_blocks.append(f"  br label %{rp}_sk\n{rp}_sk:\n")

    ir = (
        f"\n{tg_decls}"
        f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n"
        f"  %sg = lshr i32 %tid, 5\n"
        f"  %lane = and i32 %tid, 31\n"
        f"{l_init}{ld_x}{''.join(row_blocks)}  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=tuple(dyn_args)), ir)


def emit_fused_gemma4_mqa_shared_kv_decode(
    builder: AirModuleBuilder,
    name: str,
    *,
    num_q_heads: int = 8,
    head_dim: int = 256,
    kv_len: int = 512,
    num_splits: int = 16,
    scale: float | None = None,
) -> AirKernelSpec:
    """8-head MQA FlashDecoding split-K where ALL 8 Q heads share ONE coalesced KV load in TG SRAM.

    Grid: (num_splits, 1, 1), TG: (num_q_heads * 32, 1, 1) (256 threads = 8 simdgroups = 8 Q heads!).
    Eliminates 8x redundant KV DRAM traffic + saturates 16..40 GPU cores via split-K.
    Outputs O_part[num_splits, num_q_heads, head_dim] (float), M_part[num_splits, num_q_heads] (float),
    L_part[num_splits, num_q_heads] (float).
    """
    if num_q_heads != 8 or (head_dim % 128) != 0 or num_splits < 1:
        raise ValueError(f"Shared-KV MQA requires H=8, head_dim%128==0, got H={num_q_heads}, Dh={head_dim}")
    wg = num_q_heads * 32
    d_per_lane = head_dim // 32  # 8 for Dh=256, 16 for Dh=512
    v4_per_lane = d_per_lane // 4  # 2 for Dh=256, 4 for Dh=512
    eff_sc = (1.0 / math.sqrt(float(head_dim))) if scale is None else float(scale)
    sc_h = _f32_llvm_hex(eff_sc)
    neg_inf = _f32_llvm_hex(-1e30)
    chunk = (kv_len + num_splits - 1) // num_splits

    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", "bfloat", "Q"),
        ("buf_r", "bfloat", "K_cache"),
        ("buf_r", "bfloat", "V_cache"),
        ("buf_w", "float", "O_part"),
        ("buf_w", "float", "M_part"),
        ("buf_w", "float", "L_part"),
        ("tid", "", "tid"),
        ("group_u1", "", "group"),
    )
    sm_k = f"@tg_{name}_k"
    sm_v = f"@tg_{name}_v"
    tg_decls = (
        f"{sm_k} = internal unnamed_addr addrspace(3) global [{head_dim} x float] undef, align 16\n"
        f"{sm_v} = internal unnamed_addr addrspace(3) global [{head_dim} x float] undef, align 16\n"
    )

    lines: list[str] = [
        "  %h_idx = lshr i32 %tid, 5\n",
        "  %lane = and i32 %tid, 31\n",
        "  %h64 = zext i32 %h_idx to i64\n",
        f"  %qbase = mul nuw i64 %h64, {head_dim}\n",
        "  %l4 = shl nuw i32 %lane, 2\n",
        "  %l4_64 = zext i32 %l4 to i64\n",
        "  %tid64 = zext i32 %tid to i64\n",
    ]
    # Load Q[h_idx, head_dim] into v4_per_lane <4 x float> registers per lane (coalesced!)
    q_v4s: list[str] = []
    for g in range(v4_per_lane):
        lines.append(
            f"  %qi_{g} = add nuw i64 %qbase, {g * 128}\n"
            f"  %qix_{g} = add nuw i64 %qi_{g}, %l4_64\n"
            f"  %qp_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Q, i64 %qix_{g}\n"
            f"  %qvp_{g} = bitcast bfloat addrspace(1)* %qp_{g} to <4 x bfloat> addrspace(1)*\n"
            f"  %qb_{g} = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %qvp_{g}, align 8\n"
            f"  %qf_{g} = fpext <4 x bfloat> %qb_{g} to <4 x float>\n"
            f"  %qs_{g} = fmul fast <4 x float> %qf_{g}, <float {sc_h}, float {sc_h}, float {sc_h}, float {sc_h}>\n"
        )
        q_v4s.append(f"%qs_{g}")

    lines.append(
        f"  %p_start = mul nuw i32 %group, {chunk}\n"
        f"  %p_end_r = add nuw i32 %p_start, {chunk}\n"
        f"  %p_lt = icmp ult i32 %p_end_r, {kv_len}\n"
        f"  %p_end = select i1 %p_lt, i32 %p_end_r, i32 {kv_len}\n"
        f"  br label %kv_pre\n"
        f"kv_pre:\n"
        f"  br label %kv_hdr\n"
        f"kv_hdr:\n"
        f"  %pos = phi i32 [ %p_start, %kv_pre ], [ %pos_n, %kv_body ]\n"
        f"  %m_acc = phi float [ {neg_inf}, %kv_pre ], [ %m_new, %kv_body ]\n"
        f"  %l_acc = phi float [ {_F32_ZERO}, %kv_pre ], [ %l_new, %kv_body ]\n"
    )
    for g in range(v4_per_lane):
        lines.append(f"  %o_acc_{g} = phi <4 x float> [ zeroinitializer, %kv_pre ], [ %o_new_{g}, %kv_body ]\n")
    lines.append(
        "  %p_ok = icmp ult i32 %pos, %p_end\n"
        "  br i1 %p_ok, label %kv_body, label %kv_done\n"
        "kv_body:\n"
        "  %pos64 = zext i32 %pos to i64\n"
        f"  %kvb = mul nuw i64 %pos64, {head_dim}\n"
    )
    # Cooperative load K[pos, head_dim] & V[pos, head_dim] ONCE by all 256 threads into TG SRAM!
    # head_dim=256 -> 1 elem/thread; head_dim=512 -> 2 elems/thread (using <2 x bfloat>!)
    if head_dim == 256:
        lines.append(
            "  %kvi = add nuw i64 %kvb, %tid64\n"
            "  %kp = getelementptr inbounds bfloat, bfloat addrspace(1)* %K_cache, i64 %kvi\n"
            "  %vp = getelementptr inbounds bfloat, bfloat addrspace(1)* %V_cache, i64 %kvi\n"
            "  %kb = load bfloat, bfloat addrspace(1)* %kp, align 2\n"
            "  %vb = load bfloat, bfloat addrspace(1)* %vp, align 2\n"
            "  %kf = fpext bfloat %kb to float\n"
            "  %vf = fpext bfloat %vb to float\n"
            f"  %skp = getelementptr inbounds [{head_dim} x float], [{head_dim} x float] addrspace(3)* {sm_k}, i64 0, i64 %tid64\n"
            f"  %svp = getelementptr inbounds [{head_dim} x float], [{head_dim} x float] addrspace(3)* {sm_v}, i64 0, i64 %tid64\n"
            "  store float %kf, float addrspace(3)* %skp, align 4\n"
            "  store float %vf, float addrspace(3)* %svp, align 4\n"
            "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        )
    else:
        elems_per_t = head_dim // wg
        lines.append(f"  %t_off = mul nuw i64 %tid64, {elems_per_t}\n")
        for ei in range(elems_per_t):
            lines.append(
                f"  %te_{ei} = add nuw i64 %t_off, {ei}\n"
                f"  %kvi_{ei} = add nuw i64 %kvb, %te_{ei}\n"
                f"  %kp_{ei} = getelementptr inbounds bfloat, bfloat addrspace(1)* %K_cache, i64 %kvi_{ei}\n"
                f"  %vp_{ei} = getelementptr inbounds bfloat, bfloat addrspace(1)* %V_cache, i64 %kvi_{ei}\n"
                f"  %kb_{ei} = load bfloat, bfloat addrspace(1)* %kp_{ei}, align 2\n"
                f"  %vb_{ei} = load bfloat, bfloat addrspace(1)* %vp_{ei}, align 2\n"
                f"  %kf_{ei} = fpext bfloat %kb_{ei} to float\n"
                f"  %vf_{ei} = fpext bfloat %vb_{ei} to float\n"
                f"  %skp_{ei} = getelementptr inbounds [{head_dim} x float], [{head_dim} x float] addrspace(3)* {sm_k}, i64 0, i64 %te_{ei}\n"
                f"  %svp_{ei} = getelementptr inbounds [{head_dim} x float], [{head_dim} x float] addrspace(3)* {sm_v}, i64 0, i64 %te_{ei}\n"
                f"  store float %kf_{ei}, float addrspace(3)* %skp_{ei}, align 4\n"
                f"  store float %vf_{ei}, float addrspace(3)* %svp_{ei}, align 4\n"
            )
        lines.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")

    # All 8 Q heads dot against shared sm_k in <4 x float> vectors!
    dot_v = ""
    v_vecs: list[str] = []
    for g in range(v4_per_lane):
        lines.append(
            f"  %si_{g} = add nuw i64 %l4_64, {g * 128}\n"
            f"  %skg_{g} = getelementptr inbounds [{head_dim} x float], [{head_dim} x float] addrspace(3)* {sm_k}, i64 0, i64 %si_{g}\n"
            f"  %skvp_{g} = bitcast float addrspace(3)* %skg_{g} to <4 x float> addrspace(3)*\n"
            f"  %skv_{g} = load <4 x float>, <4 x float> addrspace(3)* %skvp_{g}, align 16\n"
            f"  %svg_{g} = getelementptr inbounds [{head_dim} x float], [{head_dim} x float] addrspace(3)* {sm_v}, i64 0, i64 %si_{g}\n"
            f"  %svvp_{g} = bitcast float addrspace(3)* %svg_{g} to <4 x float> addrspace(3)*\n"
            f"  %svv_{g} = load <4 x float>, <4 x float> addrspace(3)* %svvp_{g}, align 16\n"
        )
        v_vecs.append(f"%svv_{g}")
        if g == 0:
            lines.append(f"  %dv_0 = fmul fast <4 x float> {q_v4s[0]}, %skv_0\n")
            dot_v = "%dv_0"
        else:
            lines.append(f"  %dv_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> {q_v4s[g]}, <4 x float> %skv_{g}, <4 x float> {dot_v}) #11\n")
            dot_v = f"%dv_{g}"
    lines.append(
        f"  %de0 = extractelement <4 x float> {dot_v}, i64 0\n"
        f"  %de1 = extractelement <4 x float> {dot_v}, i64 1\n"
        f"  %de2 = extractelement <4 x float> {dot_v}, i64 2\n"
        f"  %de3 = extractelement <4 x float> {dot_v}, i64 3\n"
        "  %ds01 = fadd fast float %de0, %de1\n"
        "  %ds23 = fadd fast float %de2, %de3\n"
        "  %ds03 = fadd fast float %ds01, %ds23\n"
        "  %score = call fast float @air.simd_sum.f32(float %ds03) #15\n"
        "  %m_new = call fast float @air.fast_fmax.f32(float %m_acc, float %score) #11\n"
        "  %dm_old = fsub fast float %m_acc, %m_new\n"
        "  %dm_cur = fsub fast float %score, %m_new\n"
        "  %alpha = call fast float @air.fast_exp.f32(float %dm_old) #11\n"
        "  %p_w = call fast float @air.fast_exp.f32(float %dm_cur) #11\n"
        "  %l_new = call fast float @air.fma.f32(float %l_acc, float %alpha, float %p_w) #11\n"
        "  %av0 = insertelement <4 x float> undef, float %alpha, i64 0\n"
        "  %av = shufflevector <4 x float> %av0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        "  %pv0 = insertelement <4 x float> undef, float %p_w, i64 0\n"
        "  %pv = shufflevector <4 x float> %pv0, <4 x float> undef, <4 x i32> zeroinitializer\n"
    )
    for g in range(v4_per_lane):
        lines.append(
            f"  %os_{g} = fmul fast <4 x float> %o_acc_{g}, %av\n"
            f"  %o_new_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> %pv, <4 x float> {v_vecs[g]}, <4 x float> %os_{g}) #11\n"
        )
    lines.append(
        "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        "  %pos_n = add nuw i32 %pos, 1\n"
        "  br label %kv_hdr\n"
        "kv_done:\n"
        "  %s64 = zext i32 %group to i64\n"
        f"  %sh_off = mul nuw i64 %s64, {num_q_heads}\n"
        "  %sh_idx = add nuw i64 %sh_off, %h64\n"
        f"  %ob_base = mul nuw i64 %sh_idx, {head_dim}\n"
    )
    for g in range(v4_per_lane):
        lines.append(
            f"  %oi_{g} = add nuw i64 %ob_base, {g * 128}\n"
            f"  %oix_{g} = add nuw i64 %oi_{g}, %l4_64\n"
            f"  %op_{g} = getelementptr inbounds float, float addrspace(1)* %O_part, i64 %oix_{g}\n"
            f"  %ovp_{g} = bitcast float addrspace(1)* %op_{g} to <4 x float> addrspace(1)*\n"
            f"  store <4 x float> %o_acc_{g}, <4 x float> addrspace(1)* %ovp_{g}, align 16\n"
        )
    lines.append(
        "  %isl0 = icmp eq i32 %lane, 0\n"
        "  br i1 %isl0, label %st_ml, label %ret_bb\n"
        "st_ml:\n"
        "  %mp = getelementptr inbounds float, float addrspace(1)* %M_part, i64 %sh_idx\n"
        "  %lp = getelementptr inbounds float, float addrspace(1)* %L_part, i64 %sh_idx\n"
        "  store float %m_acc, float addrspace(1)* %mp, align 4\n"
        "  store float %l_acc, float addrspace(1)* %lp, align 4\n"
        "  br label %ret_bb\n"
        "ret_bb:\n"
    )

    ir = (
        f"\n{tg_decls}"
        f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n{''.join(lines)}  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=dyn_args), ir)


def emit_mqa_split_combine(
    builder: AirModuleBuilder,
    name: str,
    *,
    num_q_heads: int = 8,
    head_dim: int = 256,
    num_splits: int = 16,
) -> AirKernelSpec:
    """Associative C1 Milakov-Gimelshein combine of (O_part, M_part, L_part) -> O[H, D] bfloat16.

    Grid: (num_q_heads, 1, 1), TG: (32, 1, 1). Runs in ~1.5 us!
    """
    v4_per_lane = (head_dim // 32) // 4
    neg_inf = _f32_llvm_hex(-1e30)
    eps_s = _f32_llvm_hex(1e-9)
    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", "float", "O_part"),
        ("buf_r", "float", "M_part"),
        ("buf_r", "float", "L_part"),
        ("buf_w", "bfloat", "O"),
        ("lane", "", "lane"),
        ("group_u1", "", "group"),
    )
    lines: list[str] = [
        "  %h64 = zext i32 %group to i64\n",
        "  %l4 = shl nuw i32 %lane, 2\n",
        "  %l4_64 = zext i32 %l4 to i64\n",
        "  br label %cb_pre\n",
        "cb_pre:\n",
        "  br label %cb_hdr\n",
        "cb_hdr:\n",
        "  %s = phi i32 [ 0, %cb_pre ], [ %s_n, %cb_body ]\n",
        f"  %m_g = phi float [ {neg_inf}, %cb_pre ], [ %m_gn, %cb_body ]\n",
        f"  %l_g = phi float [ {_F32_ZERO}, %cb_pre ], [ %l_gn, %cb_body ]\n",
    ]
    for g in range(v4_per_lane):
        lines.append(f"  %o_g_{g} = phi <4 x float> [ zeroinitializer, %cb_pre ], [ %o_gn_{g}, %cb_body ]\n")
    lines.append(
        f"  %s_ok = icmp ult i32 %s, {num_splits}\n"
        "  br i1 %s_ok, label %cb_body, label %cb_done\n"
        "cb_body:\n"
        "  %s64 = zext i32 %s to i64\n"
        f"  %sh_off = mul nuw i64 %s64, {num_q_heads}\n"
        "  %sh_idx = add nuw i64 %sh_off, %h64\n"
        "  %mp = getelementptr inbounds float, float addrspace(1)* %M_part, i64 %sh_idx\n"
        "  %lp = getelementptr inbounds float, float addrspace(1)* %L_part, i64 %sh_idx\n"
        "  %ms = load float, float addrspace(1)* %mp, align 4\n"
        "  %ls = load float, float addrspace(1)* %lp, align 4\n"
        "  %m_gn = call fast float @air.fast_fmax.f32(float %m_g, float %ms) #11\n"
        "  %d_old = fsub fast float %m_g, %m_gn\n"
        "  %d_cur = fsub fast float %ms, %m_gn\n"
        "  %a_old = call fast float @air.fast_exp.f32(float %d_old) #11\n"
        "  %a_cur = call fast float @air.fast_exp.f32(float %d_cur) #11\n"
        "  %l_s1 = fmul fast float %l_g, %a_old\n"
        "  %l_gn = call fast float @air.fma.f32(float %ls, float %a_cur, float %l_s1) #11\n"
        "  %ao0 = insertelement <4 x float> undef, float %a_old, i64 0\n"
        "  %ao = shufflevector <4 x float> %ao0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        "  %ac0 = insertelement <4 x float> undef, float %a_cur, i64 0\n"
        "  %ac = shufflevector <4 x float> %ac0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        f"  %ob_base = mul nuw i64 %sh_idx, {head_dim}\n"
    )
    for g in range(v4_per_lane):
        lines.append(
            f"  %oi_{g} = add nuw i64 %ob_base, {g * 128}\n"
            f"  %oix_{g} = add nuw i64 %oi_{g}, %l4_64\n"
            f"  %op_{g} = getelementptr inbounds float, float addrspace(1)* %O_part, i64 %oix_{g}\n"
            f"  %ovp_{g} = bitcast float addrspace(1)* %op_{g} to <4 x float> addrspace(1)*\n"
            f"  %ov_{g} = load <4 x float>, <4 x float> addrspace(1)* %ovp_{g}, align 16\n"
            f"  %os_{g} = fmul fast <4 x float> %o_g_{g}, %ao\n"
            f"  %o_gn_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> %ac, <4 x float> %ov_{g}, <4 x float> %os_{g}) #11\n"
        )
    lines.append(
        "  %s_n = add nuw i32 %s, 1\n"
        "  br label %cb_hdr\n"
        "cb_done:\n"
        f"  %l_safe = call fast float @air.fast_fmax.f32(float %l_g, float {eps_s}) #11\n"
        f"  %inv_l = fdiv fast float {_F32_ONE}, %l_safe\n"
        "  %iv0 = insertelement <4 x float> undef, float %inv_l, i64 0\n"
        "  %iv = shufflevector <4 x float> %iv0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        f"  %obase = mul nuw i64 %h64, {head_dim}\n"
    )
    for g in range(v4_per_lane):
        lines.append(
            f"  %on_{g} = fmul fast <4 x float> %o_g_{g}, %iv\n"
            f"  %ob_{g} = fptrunc <4 x float> %on_{g} to <4 x bfloat>\n"
            f"  %oi_o_{g} = add nuw i64 %obase, {g * 128}\n"
            f"  %oix_o_{g} = add nuw i64 %oi_o_{g}, %l4_64\n"
            f"  %op_o_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %oix_o_{g}\n"
            f"  %ovp_o_{g} = bitcast bfloat addrspace(1)* %op_o_{g} to <4 x bfloat> addrspace(1)*\n"
            f"  store <4 x bfloat> %ob_{g}, <4 x bfloat> addrspace(1)* %ovp_o_{g}, align 8\n"
        )
    ir = (
        f"\ndefine void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n{''.join(lines)}  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", 32, dyn_args=dyn_args), ir)


def emit_fused_geglu_gate_up_decode(
    builder: AirModuleBuilder,
    name: str,
    *,
    B: int,
    D: int,
    FF: int,
    codec: str = "slut2b",
    nsg: int = 8,
    rows_per_sg: int = 2,
    fuse_rms_norm: bool = True,
    eps: float = 1e-6,
) -> AirKernelSpec:
    """Fused pre_ffn_rms_norm -> W_gate & W_up -> register GeGLU -> h_act[B, FF] (12-24 KiB in L2!).

    Grid: (ceil(FF / (nsg * rows_per_sg)), 1, 1), TG: (nsg * 32, 1, 1).
    Streams W_gate and W_up against one TG-SRAM copy of RMS-normalized X[B, D], applies
    gelu_tanh(gate) * up in registers, and writes only the tiny h_act[B, FF] vector (12-24 KiB).
    """
    if (D % 64) != 0 or (FF % 64) != 0:
        raise ValueError(f"D ({D}) and FF ({FF}) must be multiples of 64")
    wg = nsg * 32
    rows_per_tg = nsg * rows_per_sg
    w_ty = "bfloat" if codec == "bf16" else "i32"
    dyn_args: list[tuple[str, str, str]] = [("buf_r", "bfloat", "X"), ("buf_r", w_ty, "W_gate"), ("buf_r", w_ty, "W_up")]
    if codec != "bf16":
        dyn_args += [("buf_r", "half", "SW_gate"), ("buf_r", "half", "SW_up")]
    dyn_args += [("buf_w", "bfloat", "H_act"), ("tid", "", "tid"), ("group_u1", "", "group")]

    sm_x = f"@tg_{name}_x"
    sm_r = f"@tg_{name}_r"
    tg_decls = f"{sm_x} = internal unnamed_addr addrspace(3) global [{B * D} x float] undef, align 16\n"
    if fuse_rms_norm:
        tg_decls += f"{sm_r} = internal unnamed_addr addrspace(3) global [{nsg} x float] undef, align 16\n"

    ld_x = _emit_load_x_into_tg_sram(
        B=B, K=D, nsg=nsg, sm_x=sm_x, sm_red=sm_r,
        fuse_rms_norm=fuse_rms_norm, fuse_fwht64=False, eps=eps, pfx="ldx",
    )

    row_blocks: list[str] = []
    for ri in range(rows_per_sg):
        rp = f"r{ri}"
        row_blocks.append(
            f"  %{rp}_tg = mul nuw i32 %group, {rows_per_tg}\n"
            f"  %{rp}_sg = mul nuw i32 %sg, {rows_per_sg}\n"
            f"  %{rp}_it = add nuw i32 %{rp}_sg, {ri}\n"
            f"  %{rp}_row = add nuw i32 %{rp}_tg, %{rp}_it\n"
            f"  %{rp}_ok = icmp ult i32 %{rp}_row, {FF}\n"
            f"  br i1 %{rp}_ok, label %{rp}_go, label %{rp}_sk\n"
            f"{rp}_go:\n"
        )
        g_ir, g_sums = _emit_codec_dot_row_ir(
            codec=codec, B=B, K=D, sm_x=sm_x, w_buf="%W_gate", sw_buf="%SW_gate",
            row_idx_i32=f"%{rp}_row", lut4_reg=_F32_ZERO, pfx=f"{rp}_g",
        )
        u_ir, u_sums = _emit_codec_dot_row_ir(
            codec=codec, B=B, K=D, sm_x=sm_x, w_buf="%W_up", sw_buf="%SW_up",
            row_idx_i32=f"%{rp}_row", lut4_reg=_F32_ZERO, pfx=f"{rp}_u",
        )
        row_blocks.append(g_ir)
        row_blocks.append(u_ir)
        row_blocks.append(
            f"  %{rp}_l0 = icmp eq i32 %lane, 0\n"
            f"  br i1 %{rp}_l0, label %{rp}_st, label %{rp}_sk\n"
            f"{rp}_st:\n"
            f"  %{rp}_r64 = zext i32 %{rp}_row to i64\n"
        )
        for bi in range(B):
            ge_ir, ge_v = _emit_gelu_tanh_ir(g_sums[bi], f"{rp}_ge{bi}")
            row_blocks.append(
                f"{ge_ir}"
                f"  %{rp}_hv{bi} = fmul fast float {ge_v}, {u_sums[bi]}\n"
                f"  %{rp}_hb{bi} = fptrunc float %{rp}_hv{bi} to bfloat\n"
                f"  %{rp}_hi{bi} = add nuw i64 %{rp}_r64, {bi * FF}\n"
                f"  %{rp}_hp{bi} = getelementptr inbounds bfloat, bfloat addrspace(1)* %H_act, i64 %{rp}_hi{bi}\n"
                f"  store bfloat %{rp}_hb{bi}, bfloat addrspace(1)* %{rp}_hp{bi}, align 2\n"
            )
        row_blocks.append(f"  br label %{rp}_sk\n{rp}_sk:\n")

    ir = (
        f"\n{tg_decls}"
        f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n"
        f"  %sg = lshr i32 %tid, 5\n"
        f"  %lane = and i32 %tid, 31\n"
        f"{ld_x}{''.join(row_blocks)}  ret void\n}}\n"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=tuple(dyn_args)), ir)
