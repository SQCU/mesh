# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage 1 SM120 Literal-SASS Fused BlockSplit Decode GEMV (M=1..4) & Tiled GEMM.

Collapses the entire 6-7 kernel SM120BlockSplitLinear pipeline
(memset + pass1_direct_fp4 + pass2_fp8 + cutlass_scaled_fp4_mm + _scaled_mm +
add + hp_addmm + bias) into a SINGLE pure-Python emitted SM120 ELF64 cubin built
on ``sm120_vreg_ir.VRegProgram`` (zero hardcoded physical register numbers):

  Phase 0 (Cooperative CTA prep into SMEM, zero global writes):
    - Loads X[0..M-1] via perm[0..K_total-1]
    - Runs warp-register Rademacher FWHT-64 (mask 0x965a3c69a5c3695aULL, *0.125)
      on bulk [0..k_fp4-1] and stores prepared BF16 rows into SMEM (8 KB/row).
  Phase 1 (Bulk NVFP4 tier, k_fp4 % 64 == 0):
    - 1 warp per output row (8 warps/CTA); 4x-blk64 main loop (256 weights/iter,
      coalesced LDG.E.B32) + 1x-blk64 tail (LDG.E.U8) using hardware SM120
      F2FP.F16.E2M1.UNPACK_B + F2FP.F16.E4M3.UNPACK_B + HADD2.F32.
    - Reads CUTLASS 128x4 swizzled w_fp4_sf directly.
  Phase 2 (Mid FP8 tier, k_fp8 % 64 == 0):
    - Hardware F2FP.F16.E4M3.UNPACK_B (.H0/.H1) + HADD2.F32 + per-row w_fp8_scale.
  Phase 3 (HP BF16 tier, k_hp % 8 == 0):
    - Coalesced BF16 dot product accumulated into the same FP32 accumulators.
  Phase 4 (Warp reduction + optional bias + BF16 store):
    - Single STG.E.U16 per (m, n_idx).
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from functools import lru_cache

from .codec_algebra import CodecExpr
from .hardware_model import (
    RTX_5090_NODE,
    NodeArch,
    derive_tiling_and_occupancy,
    get_node_arch,
)
from .sm120_assembler import AssembledCubin, KernelParam
from .sm120_isa import CmpOp, MemWidth, SpecialReg
from .sm120_vreg_ir import (
    VRZ,
    VPred,
    VReg,
    VRegBundle,
    VRegProgram,
    VUReg,
    VURegBundle,
    compose_vreg_codec_gemv_cubin,
    stage_fwht64_warp_pair,
    stage_warp_reduce_sum,
)


def block_split_max_k_for_node(
    node_arch: str | NodeArch = RTX_5090_NODE,
    *,
    max_m_unroll: int = 8,
    min_ctas_per_cu: int = 1,
) -> int:
    """Derive max K fitting ``max_m_unroll`` BF16 rows inside CU dynamic SRAM."""
    node = get_node_arch(node_arch)
    # Cap by usable SRAM (dividing by 2 for safety headroom alongside 8-row unroll).
    feas = derive_tiling_and_occupancy(
        node,
        elem_bytes=2,
        regs_per_thread_base=48,
        regs_per_unroll=12,
        warps_per_cta=8,
        min_ctas_per_cu=min_ctas_per_cu,
        max_unroll=max_m_unroll,
        alignment=node.fwht_quantum,
    )
    # 12-bit signed SMEM offset encoding on SM120 bounds single-pass row stride to 8 KiB (K=4096).
    isa_offset_k = 4096 if node.backend == "cuda_sm120" else feas.max_k_in_sram
    return min(feas.max_k_in_sram, isa_offset_k)


_SM120_BS_FEAS = derive_tiling_and_occupancy(
    RTX_5090_NODE, elem_bytes=2, warps_per_cta=8, max_unroll=8, alignment=64
)
BLOCK_SPLIT_SASS_MAX_K = block_split_max_k_for_node(RTX_5090_NODE)
BLOCK_SPLIT_WARPS_PER_CTA = _SM120_BS_FEAS.recommended_warps_per_cta
BLOCK_SPLIT_THREADS_PER_CTA = (
    BLOCK_SPLIT_WARPS_PER_CTA * RTX_5090_NODE.primary_cu.warp_size
)


def block_split_smem_row_bytes(k_total: int) -> int:
    """Exact per-row SMEM stride (128-byte aligned for 128-bit LDS/STS)."""
    return ((k_total + 63) // 64) * 128


# Exact Rademacher-64 mask from sm120_block_split_quant.cu:33
_RAD64_MASK_LO = 0xA5C3695A
_RAD64_MASK_HI = 0x965A3C69
_F32_POS_1 = struct.unpack("<I", struct.pack("<f", 1.0))[0]
_F32_NEG_1 = struct.unpack("<I", struct.pack("<f", -1.0))[0]


def _emit_extract_rad_signs_vreg(
    prog: VRegProgram,
    v_lane: VReg,
) -> tuple[VReg, VReg]:
    """Compute Rademacher-64 signs (+1.0f / -1.0f) for idx = lane*2 and lane*2+1.

    Uses bit-exact mask 0x965a3c69_a5c3695a:
      - lane 0..15 -> idx 0..31 -> bit (lane*2) and (lane*2+1) of _RAD64_MASK_LO
      - lane 16..31 -> idx 32..63 -> bit ((lane-16)*2) and +1 of _RAD64_MASK_HI
    """
    p_hi16 = prog.isetp_u32_imm(prog.new_pred("rad_hi16"), CmpOp.GE, v_lane, 16)
    v_lo = prog.mov_imm(prog.new_vreg("rad_lo"), _RAD64_MASK_LO)
    v_hi = prog.mov_imm(prog.new_vreg("rad_hi"), _RAD64_MASK_HI)
    v_mask = prog.fsel(prog.new_vreg("rad_mask"), v_hi, v_lo, p_hi16)

    v_sub = prog.lop3_and_imm(prog.new_vreg("rad_sub"), v_lane, 15)
    v_bit_pos = prog.imad_imm(prog.new_vreg("rad_bpos"), v_sub, 2, VRZ)

    for sh in (16, 8, 4, 2):
        v_bit = prog.lop3_and_imm(prog.new_vreg(f"rad_b{sh}"), v_bit_pos, sh)
        p_sh = prog.isetp_u32_imm(prog.new_pred(f"rad_p{sh}"), CmpOp.NE, v_bit, 0)
        v_shifted = prog.shf_r_u32(prog.new_vreg(f"rad_s{sh}"), v_mask, sh)
        v_mask = prog.fsel(prog.new_vreg(f"rad_m{sh}"), v_shifted, v_mask, p_sh)

    v_pos1 = prog.mov_imm(prog.new_vreg("rad_pos1"), _F32_POS_1)
    v_neg1 = prog.mov_imm(prog.new_vreg("rad_neg1"), _F32_NEG_1)

    v_b0 = prog.lop3_and_imm(prog.new_vreg("rad_b0"), v_mask, 1)
    p_e = prog.isetp_u32_imm(prog.new_pred("rad_pe"), CmpOp.NE, v_b0, 0)
    v_sign_even = prog.fsel(prog.new_vreg("rad_sign_even"), v_pos1, v_neg1, p_e)

    v_b1 = prog.lop3_and_imm(prog.new_vreg("rad_b1"), v_mask, 2)
    p_o = prog.isetp_u32_imm(prog.new_pred("rad_po"), CmpOp.NE, v_b1, 0)
    v_sign_odd = prog.fsel(prog.new_vreg("rad_sign_odd"), v_pos1, v_neg1, p_o)
    return v_sign_even, v_sign_odd


def _emit_extract_ue4m3_scale_vreg(
    prog: VRegProgram,
    v_sf4: VReg,
    p_hi_h: VPred,
    p_hi_b: VPred,
    tag: str,
) -> VReg:
    """Select one UE4M3 byte from packed u32 ``v_sf4`` and convert to FP32."""
    v_h0 = prog.f2fp_f16_e4m3(prog.new_vreg(f"{tag}_h0"), v_sf4, hi_half=False)
    v_h1 = prog.f2fp_f16_e4m3(prog.new_vreg(f"{tag}_h1"), v_sf4, hi_half=True)
    v_hpair = prog.fsel(prog.new_vreg(f"{tag}_hp"), v_h1, v_h0, p_hi_h)
    v_f0 = prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_f0"), v_hpair, hi_half=False)
    v_f1 = prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_f1"), v_hpair, hi_half=True)
    return prog.fsel(prog.new_vreg(f"{tag}_sf"), v_f1, v_f0, p_hi_b)


def _emit_sb_select_preds(
    prog: VRegProgram,
    v_sb: VReg,
    tag: str,
) -> tuple[VPred, VPred]:
    """Derive ``(sb >= 2, (sb & 1) != 0)`` predicates for byte selection in a u32."""
    p_hi_h = prog.isetp_u32_imm(prog.new_pred(f"{tag}_p_hih"), CmpOp.GE, v_sb, 2)
    v_lo_bit = prog.lop3_and_imm(prog.new_vreg(f"{tag}_sb_b0"), v_sb, 1)
    p_hi_b = prog.isetp_u32_imm(prog.new_pred(f"{tag}_p_hib"), CmpOp.NE, v_lo_bit, 0)
    return p_hi_h, p_hi_b


@lru_cache(maxsize=8)
def build_block_split_gemv_bf16_cubin(m_unroll: int = 1) -> AssembledCubin:
    """Single-launch SM120 literal-SASS fused BlockSplit decode GEMV (M=1..4).

    Built via ``sm120_vreg_ir.VRegProgram`` (zero hardcoded physical registers).
    Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1) (8 warps, 1 output row/warp).
    Dynamic SMEM: m_unroll * block_split_smem_row_bytes(k_total).
    Supports:
      - k_fp4 >= 0, k_fp4 % 64 == 0 (bulk NVFP4 + CUTLASS 128x4 swizzled scales)
      - k_fp8 >= 0, k_fp8 % 64 == 0 (mid FP8 E4M3 + per-row scale)
      - k_hp  >= 0, k_hp  % 8  == 0 (HP BF16)
      - k_total = k_fp4 + k_fp8 + k_hp <= 4096
      - optional BF16 bias (has_bias == 0 -> no bias)
    """
    if m_unroll not in (1, 2, 3, 4):
        raise ValueError(f"m_unroll must be 1..4, got {m_unroll}")

    prog = VRegProgram(
        name=f"sass_block_split_gemv_bf16_m{m_unroll}",
        params=[
            KernelParam("p_x", "u64"),
            KernelParam("p_perm", "u64"),
            KernelParam("p_w_fp4", "u64"),
            KernelParam("p_w_fp4_sf", "u64"),
            KernelParam("p_w_fp4_inv_gscale", "u64"),
            KernelParam("p_w_fp8", "u64"),
            KernelParam("p_w_fp8_scale", "u64"),
            KernelParam("p_w_hp", "u64"),
            KernelParam("p_bias", "u64"),
            KernelParam("p_y", "u64"),
            KernelParam("n_out", "u32"),
            KernelParam("k_fp4", "u32"),
            KernelParam("k_fp8", "u32"),
            KernelParam("k_hp", "u32"),
            KernelParam("k_total", "u32"),
            KernelParam("has_bias", "u32"),
        ],
        user_smem_bytes=0,  # dynamic SMEM passed via cuLaunchKernel
        required_block_dim=(BLOCK_SPLIT_THREADS_PER_CTA, 1, 1),
    )

    u_desc = prog.ensure_global_desc()
    u_smem = prog.ensure_smem_base()

    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_ctax = prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X)
    v_warp = prog.shf_r_u32(prog.new_vreg("warp_id"), v_tid, 5)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane"), v_tid, 0x1F)
    v_n_idx = prog.imad_imm(
        prog.new_vreg("n_idx"), v_ctax, BLOCK_SPLIT_WARPS_PER_CTA, v_warp
    )

    v_n_out = prog.ldc_param("n_out")
    v_k_fp4 = prog.ldc_param("k_fp4")
    v_k_fp8 = prog.ldc_param("k_fp8")
    v_k_hp = prog.ldc_param("k_hp")
    v_k_total = prog.ldc_param("k_total")
    assert (
        isinstance(v_n_out, VReg)
        and isinstance(v_k_fp4, VReg)
        and isinstance(v_k_fp8, VReg)
        and isinstance(v_k_hp, VReg)
        and isinstance(v_k_total, VReg)
    )

    # smem_row_bytes = ((k_total + 63) & ~63) * 2 (128-byte aligned)
    v_smem_align = prog.iadd_imm(prog.new_vreg("smem_a0"), v_k_total, 63)
    v_smem_align = prog.lop3_and_imm(
        prog.new_vreg("smem_a1"), v_smem_align, 0xFFFFFFC0
    )
    v_smem_row_bytes = prog.imad_imm(
        prog.new_vreg("smem_row_bytes"), v_smem_align, 2, VRZ
    )

    # Precompute Rademacher signs for this lane (expires right after Phase 0)
    v_rad_even, v_rad_odd = _emit_extract_rad_signs_vreg(prog, v_lane)

    # =========================================================================
    # PHASE 0: Cooperative CTA prep of X[0..M-1] into SMEM BF16
    #   Each of 8 warps processes 64-element blocks: c0 = (warp_id + 8*iter) * 64.
    #   ALL 8 warps participate even if n_idx >= n_out (safe for BAR.SYNC 0!).
    # =========================================================================
    v_c0 = prog.imad_imm(prog.new_vreg("prep_c0"), v_warp, 64, VRZ)
    p_perm = prog.ldc_param("p_perm", width=MemWidth.B64)
    p_x = prog.ldc_param("p_x", width=MemWidth.B64)
    assert isinstance(p_perm, VRegBundle) and isinstance(p_x, VRegBundle)
    v_x_row_bytes = prog.imad_imm(prog.new_vreg("x_row_bytes"), v_k_total, 2, VRZ)

    p_prep_skip = prog.isetp_u32_reg(
        prog.new_pred("p_prep_skip"), CmpOp.GE, v_c0, v_k_total
    )
    prog.bra("prep_done", pred=p_prep_skip)

    prog.label("prep_loop")
    v_col = prog.imad_imm(prog.new_vreg("prep_col"), v_lane, 2, v_c0)
    p_in_bounds = prog.isetp_u32_reg(
        prog.new_pred("p_prep_inb"), CmpOp.LT, v_col, v_k_total
    )
    v_perm_addr = prog.new_bundle(2, align=2, name="perm_addr")
    prog.imad_wide_u32_imm(v_perm_addr, v_col, 4, p_perm)
    v_perm_idx = prog.new_bundle(2, align=2, name="perm_idx")
    prog.mov_imm(v_perm_idx[0], 0)
    prog.mov_imm(v_perm_idx[1], 0)
    prog.ldg_e(v_perm_idx, v_perm_addr, u_desc, width=MemWidth.B64, pred=p_in_bounds)

    # Warp-uniform check: bulk [0..k_fp4) needs Rademacher + FWHT-64
    p_is_fp4 = prog.isetp_u32_reg(prog.new_pred("p_is_fp4"), CmpOp.LT, v_c0, v_k_fp4)

    v_smem_col_b = prog.imad_imm(prog.new_vreg("smem_col_b"), v_col, 2, VRZ)
    v_smem_cur = prog.lea_ur(prog.new_vreg("prep_smem_cur"), v_smem_col_b, u_smem, 0)

    v_x_cur = prog.new_bundle(2, align=2, name="prep_x_cur")
    prog.mov_reg(v_x_cur[0], p_x[0])
    prog.mov_reg(v_x_cur[1], p_x[1])

    for m in range(m_unroll):
        v_xa_addr = prog.new_bundle(2, align=2, name=f"xa_addr_{m}")
        prog.imad_wide_u32_imm(v_xa_addr, v_perm_idx[0], 2, v_x_cur)
        v_raw_a = prog.mov_imm(prog.new_vreg(f"raw_a_{m}"), 0)
        prog.ldg_e(v_raw_a, v_xa_addr, u_desc, width=MemWidth.U16, pred=p_in_bounds)

        v_xb_addr = prog.new_bundle(2, align=2, name=f"xb_addr_{m}")
        prog.imad_wide_u32_imm(v_xb_addr, v_perm_idx[1], 2, v_x_cur)
        v_raw_b = prog.mov_imm(prog.new_vreg(f"raw_b_{m}"), 0)
        prog.ldg_e(v_raw_b, v_xb_addr, u_desc, width=MemWidth.U16, pred=p_in_bounds)

        v_a = prog.prmt_imm(prog.new_vreg(f"prep_a_{m}"), v_raw_a, 0x1044, VRZ)
        v_b = prog.prmt_imm(prog.new_vreg(f"prep_b_{m}"), v_raw_b, 0x1044, VRZ)

        lbl_store = f"prep_store_m{m}"
        prog.bra(lbl_store, pred=p_is_fp4, neg=True)
        v_ra = prog.fmul(prog.new_vreg(f"rad_a_{m}"), v_a, v_rad_even)
        v_rb = prog.fmul(prog.new_vreg(f"rad_b_{m}"), v_b, v_rad_odd)
        v_fa, v_fb = stage_fwht64_warp_pair(prog, v_ra, v_rb, v_lane)
        prog.mov_reg(v_a, v_fa)
        prog.mov_reg(v_b, v_fb)
        prog.label(lbl_store)

        v_pk = prog.f2fp_bf16_pack(prog.new_vreg(f"prep_pk_{m}"), v_b, v_a)
        prog.sts_reg(v_smem_cur, v_pk, width=MemWidth.B32, offset=0, pred=p_in_bounds)
        if m + 1 < m_unroll:
            prog.imad_wide_u32_imm(v_x_cur, v_x_row_bytes, 1, v_x_cur)
            prog.iadd_reg(v_smem_cur, v_smem_cur, v_smem_row_bytes)

    prog.iadd_imm(v_c0, v_c0, BLOCK_SPLIT_WARPS_PER_CTA * 64)
    p_prep_cont = prog.isetp_u32_reg(
        prog.new_pred("p_prep_cont"), CmpOp.LT, v_c0, v_k_total
    )
    prog.bra("prep_loop", pred=p_prep_cont)

    prog.label("prep_done")
    prog.bar_sync(0)

    # Warp-uniform OOB exit for N % 8 != 0 (safe AFTER BAR.SYNC 0!)
    p_oob = prog.isetp_u32_reg(prog.new_pred("p_oob"), CmpOp.GE, v_n_idx, v_n_out)
    prog.exit(pred=p_oob)

    # Initialize main FP32 accumulators acc[0..m_unroll-1]
    v_accs = [prog.mov_imm(prog.new_vreg(f"acc_{m}"), 0) for m in range(m_unroll)]

    # =========================================================================
    # PHASE 1: Bulk NVFP4 Tier (k_fp4 % 64 == 0)
    #   Main loop: 4 x blk64 = 256 weights/iter (32 lanes x LDG.E.B32 = 8 weights/lane)
    #   Tail loop: 1 x blk64 = 64 weights/iter  (32 lanes x LDG.E.U8  = 2 weights/lane)
    # =========================================================================
    p_no_fp4 = prog.isetp_u32_imm(prog.new_pred("p_no_fp4"), CmpOp.EQ, v_k_fp4, 0)
    prog.bra("tier_fp8", pred=p_no_fp4)

    # w_fp4 row base = p_w_fp4 + n_idx * (k_fp4 >> 1)
    v_fp4_row_b = prog.shf_r_u32(prog.new_vreg("fp4_row_b"), v_k_fp4, 1)
    p_w_fp4 = prog.ldc_param("p_w_fp4", width=MemWidth.B64)
    assert isinstance(p_w_fp4, VRegBundle)
    v_w_fp4_row = prog.new_bundle(2, align=2, name="w_fp4_row")
    prog.imad_wide_u32_reg(v_w_fp4_row, v_n_idx, v_fp4_row_b, p_w_fp4)

    # w_fp4_sf row base (CUTLASS 128x4 swizzle)
    v_num_ktiles = prog.shf_r_u32(prog.new_vreg("num_ktiles"), v_k_fp4, 6)
    v_mtile = prog.shf_r_u32(prog.new_vreg("sf_mtile"), v_n_idx, 7)
    v_sf_off = prog.imad_reg(prog.new_vreg("sf_off0"), v_mtile, v_num_ktiles, VRZ)
    v_sf_off = prog.imad_imm(prog.new_vreg("sf_off1"), v_sf_off, 512, VRZ)
    v_rsub = prog.lop3_and_imm(prog.new_vreg("sf_rsub"), v_n_idx, 31)
    v_sf_off = prog.imad_imm(prog.new_vreg("sf_off2"), v_rsub, 16, v_sf_off)
    v_rrem = prog.lop3_and_imm(prog.new_vreg("sf_rrem"), v_n_idx, 127)
    v_rblk = prog.shf_r_u32(prog.new_vreg("sf_rblk"), v_rrem, 5)
    v_sf_off = prog.imad_imm(prog.new_vreg("sf_off3"), v_rblk, 4, v_sf_off)
    p_w_fp4_sf = prog.ldc_param("p_w_fp4_sf", width=MemWidth.B64)
    assert isinstance(p_w_fp4_sf, VRegBundle)
    v_sf_fp4_row = prog.new_bundle(2, align=2, name="sf_fp4_row")
    prog.imad_wide_u32_imm(v_sf_fp4_row, v_sf_off, 1, p_w_fp4_sf)

    # ---- Phase 1a: 4x-blk64 main loop ----
    v_blk = prog.mov_imm(prog.new_vreg("fp4_blk"), 0)
    v_num_4x = prog.lop3_and_imm(
        prog.new_vreg("fp4_num_4x"), v_num_ktiles, 0xFFFFFFFC
    )
    p_skip_4x = prog.isetp_u32_imm(prog.new_pred("p_skip_4x"), CmpOp.EQ, v_num_4x, 0)
    prog.bra("fp4_tail_setup", pred=p_skip_4x)

    v_blk_in_4 = prog.shf_r_u32(prog.new_vreg("blk_in_4"), v_lane, 3)
    v_sf_cur4 = prog.new_bundle(2, align=2, name="sf_cur4")
    prog.imad_wide_u32_imm(v_sf_cur4, v_blk_in_4, 512, v_sf_fp4_row)
    v_w_cur4 = prog.new_bundle(2, align=2, name="w_cur4")
    prog.imad_wide_u32_imm(v_w_cur4, v_lane, 4, v_w_fp4_row)
    v_smem_off4 = prog.imad_imm(prog.new_vreg("smem_off4"), v_lane, 16, VRZ)
    v_smem_cur4 = prog.lea_ur(prog.new_vreg("smem_cur4"), v_smem_off4, u_smem, 0)

    v_sb4_s = prog.shf_r_u32(prog.new_vreg("sb4_s"), v_lane, 1)
    v_sb4 = prog.lop3_and_imm(prog.new_vreg("sb4"), v_sb4_s, 3)
    p_hi_h4, p_hi_b4 = _emit_sb_select_preds(prog, v_sb4, "fp4_4x")

    prog.label("fp4_loop_4x")
    v_w_word = prog.ldg_e(
        prog.new_vreg("fp4_w_word"), v_w_cur4, u_desc, width=MemWidth.B32
    )
    v_sf_word = prog.ldg_e(
        prog.new_vreg("fp4_sf_word"), v_sf_cur4, u_desc, width=MemWidth.B32
    )
    assert isinstance(v_w_word, VReg) and isinstance(v_sf_word, VReg)

    v_scale4 = _emit_extract_ue4m3_scale_vreg(
        prog, v_sf_word, p_hi_h4, p_hi_b4, "fp4_4x"
    )

    v_w_f32: list[VReg] = []
    for byte_idx in range(4):
        if byte_idx == 0:
            v_src_b = v_w_word
        else:
            v_src_b = prog.shf_r_u32(
                prog.new_vreg(f"fp4_sh_{byte_idx}"), v_w_word, byte_idx * 8
            )
        v_h2 = prog.f2fp_f16_e2m1(prog.new_vreg(f"fp4_h2_{byte_idx}"), v_src_b)
        v_w0 = prog.hadd2_f32_cvt(
            prog.new_vreg(f"fp4_w0_{byte_idx}"), v_h2, hi_half=False
        )
        v_w1 = prog.hadd2_f32_cvt(
            prog.new_vreg(f"fp4_w1_{byte_idx}"), v_h2, hi_half=True
        )
        v_w0 = prog.fmul(prog.new_vreg(f"fp4_ws0_{byte_idx}"), v_w0, v_scale4)
        v_w1 = prog.fmul(prog.new_vreg(f"fp4_ws1_{byte_idx}"), v_w1, v_scale4)
        v_w_f32.append(v_w0)
        v_w_f32.append(v_w1)

    v_row_cur4 = prog.mov_reg(prog.new_vreg("fp4_row_cur4"), v_smem_cur4)
    for m in range(m_unroll):
        v_x4 = prog.new_bundle(4, align=4, name=f"fp4_x4_m{m}")
        prog.lds_reg(v_x4, v_row_cur4, width=MemWidth.B128, offset=0)
        for k in range(4):
            v_xlo = prog.prmt_imm(prog.new_vreg(f"xlo4_{m}_{k}"), v_x4[k], 0x1044, VRZ)
            v_xhi = prog.prmt_imm(prog.new_vreg(f"xhi4_{m}_{k}"), v_x4[k], 0x3244, VRZ)
            prog.ffma(v_accs[m], v_xlo, v_w_f32[2 * k], v_accs[m])
            prog.ffma(v_accs[m], v_xhi, v_w_f32[2 * k + 1], v_accs[m])
        if m + 1 < m_unroll:
            prog.iadd_reg(v_row_cur4, v_row_cur4, v_smem_row_bytes)

    prog.iadd_imm(v_blk, v_blk, 4)
    prog.iadd64_imm(v_w_cur4, v_w_cur4, 128)
    prog.iadd64_imm(v_sf_cur4, v_sf_cur4, 2048)
    prog.iadd_imm(v_smem_cur4, v_smem_cur4, 512)
    p_cont_4x = prog.isetp_u32_reg(
        prog.new_pred("p_cont_4x"), CmpOp.LT, v_blk, v_num_4x
    )
    prog.bra("fp4_loop_4x", pred=p_cont_4x)

    # ---- Phase 1b: 1x-blk64 tail loop ----
    prog.label("fp4_tail_setup")
    p_no_tail = prog.isetp_u32_reg(
        prog.new_pred("p_fp4_no_tail"), CmpOp.GE, v_blk, v_num_ktiles
    )
    prog.bra("fp4_scale_global", pred=p_no_tail)

    v_w1_off = prog.imad_imm(prog.new_vreg("fp4_w1_off"), v_blk, 32, v_lane)
    v_w_cur1 = prog.new_bundle(2, align=2, name="w_cur1")
    prog.imad_wide_u32_imm(v_w_cur1, v_w1_off, 1, v_w_fp4_row)
    v_sf_cur1 = prog.new_bundle(2, align=2, name="sf_cur1")
    prog.imad_wide_u32_imm(v_sf_cur1, v_blk, 512, v_sf_fp4_row)
    v_sm1_off0 = prog.imad_imm(prog.new_vreg("sm1_off0"), v_blk, 128, VRZ)
    v_sm1_off1 = prog.imad_imm(prog.new_vreg("sm1_off1"), v_lane, 4, v_sm1_off0)
    v_smem_cur1 = prog.lea_ur(prog.new_vreg("smem_cur1"), v_sm1_off1, u_smem, 0)

    v_sb1 = prog.shf_r_u32(prog.new_vreg("sb1"), v_lane, 3)
    p_hi_h1, p_hi_b1 = _emit_sb_select_preds(prog, v_sb1, "fp4_1x")

    prog.label("fp4_loop_1x")
    v_w1_u8 = prog.ldg_e(
        prog.new_vreg("fp4_w1_u8"), v_w_cur1, u_desc, width=MemWidth.U8
    )
    v_sf1_word = prog.ldg_e(
        prog.new_vreg("fp4_sf1_word"), v_sf_cur1, u_desc, width=MemWidth.B32
    )
    assert isinstance(v_w1_u8, VReg) and isinstance(v_sf1_word, VReg)

    v_scale1 = _emit_extract_ue4m3_scale_vreg(
        prog, v_sf1_word, p_hi_h1, p_hi_b1, "fp4_1x"
    )
    v_h2_1 = prog.f2fp_f16_e2m1(prog.new_vreg("fp4_h2_1x"), v_w1_u8)
    v_w1_0 = prog.hadd2_f32_cvt(prog.new_vreg("fp4_w1_0"), v_h2_1, hi_half=False)
    v_w1_1 = prog.hadd2_f32_cvt(prog.new_vreg("fp4_w1_1"), v_h2_1, hi_half=True)
    v_w1_0 = prog.fmul(prog.new_vreg("fp4_ws1_0"), v_w1_0, v_scale1)
    v_w1_1 = prog.fmul(prog.new_vreg("fp4_ws1_1"), v_w1_1, v_scale1)

    v_row_cur1 = prog.mov_reg(prog.new_vreg("fp4_row_cur1"), v_smem_cur1)
    for m in range(m_unroll):
        v_x1 = prog.lds_reg(
            prog.new_vreg(f"fp4_x1_m{m}"), v_row_cur1, width=MemWidth.B32, offset=0
        )
        assert isinstance(v_x1, VReg)
        v_xlo = prog.prmt_imm(prog.new_vreg(f"xlo1_{m}"), v_x1, 0x1044, VRZ)
        v_xhi = prog.prmt_imm(prog.new_vreg(f"xhi1_{m}"), v_x1, 0x3244, VRZ)
        prog.ffma(v_accs[m], v_xlo, v_w1_0, v_accs[m])
        prog.ffma(v_accs[m], v_xhi, v_w1_1, v_accs[m])
        if m + 1 < m_unroll:
            prog.iadd_reg(v_row_cur1, v_row_cur1, v_smem_row_bytes)

    prog.iadd_imm(v_blk, v_blk, 1)
    prog.iadd64_imm(v_w_cur1, v_w_cur1, 32)
    prog.iadd64_imm(v_sf_cur1, v_sf_cur1, 512)
    prog.iadd_imm(v_smem_cur1, v_smem_cur1, 128)
    p_cont_1x = prog.isetp_u32_reg(
        prog.new_pred("p_cont_1x"), CmpOp.LT, v_blk, v_num_ktiles
    )
    prog.bra("fp4_loop_1x", pred=p_cont_1x)

    # Apply global NVFP4 weight inverse scale: inv_s_wb = inv_gscale[0] * inv_gscale[1]
    prog.label("fp4_scale_global")
    p_inv_gs = prog.ldc_param("p_w_fp4_inv_gscale", width=MemWidth.B64)
    assert isinstance(p_inv_gs, VRegBundle)
    v_gs = prog.new_bundle(2, align=2, name="fp4_gs")
    prog.ldg_e(v_gs, p_inv_gs, u_desc, width=MemWidth.B64)
    v_gs_prod = prog.fmul(prog.new_vreg("fp4_gs_prod"), v_gs[0], v_gs[1])
    for m in range(m_unroll):
        prog.fmul(v_accs[m], v_accs[m], v_gs_prod)

    # =========================================================================
    # PHASE 2: Mid FP8 Tier (k_fp8 % 64 == 0, E4M3 weights + per-row scale)
    #   Main loop: 128 elems/iter (32 lanes x LDG.E.B32 = 4 FP8 weights/lane)
    #   Tail:      general multiple of 16 via BSSY/BSYNC
    # =========================================================================
    prog.label("tier_fp8")
    p_no_fp8 = prog.isetp_u32_imm(prog.new_pred("p_no_fp8"), CmpOp.EQ, v_k_fp8, 0)
    prog.bra("tier_hp", pred=p_no_fp8)

    v_accs8 = [prog.mov_imm(prog.new_vreg(f"acc8_{m}"), 0) for m in range(m_unroll)]

    p_w_fp8 = prog.ldc_param("p_w_fp8", width=MemWidth.B64)
    assert isinstance(p_w_fp8, VRegBundle)
    v_w_fp8_row = prog.new_bundle(2, align=2, name="w_fp8_row")
    prog.imad_wide_u32_reg(v_w_fp8_row, v_n_idx, v_k_fp8, p_w_fp8)

    v_j8 = prog.mov_imm(prog.new_vreg("fp8_j"), 0)
    v_k8_128 = prog.lop3_and_imm(prog.new_vreg("k8_128"), v_k_fp8, 0xFFFFFF80)
    p_skip_fp8_128 = prog.isetp_u32_imm(
        prog.new_pred("p_skip_fp8_128"), CmpOp.EQ, v_k8_128, 0
    )
    prog.bra("fp8_tail", pred=p_skip_fp8_128)

    v_w8_cur = prog.new_bundle(2, align=2, name="w8_cur")
    prog.imad_wide_u32_imm(v_w8_cur, v_lane, 4, v_w_fp8_row)
    v_sm8_off0 = prog.imad_imm(prog.new_vreg("sm8_off0"), v_k_fp4, 2, VRZ)
    v_sm8_off1 = prog.imad_imm(prog.new_vreg("sm8_off1"), v_lane, 8, v_sm8_off0)
    v_sm8_cur = prog.lea_ur(prog.new_vreg("sm8_cur"), v_sm8_off1, u_smem, 0)

    prog.label("fp8_loop_128")
    v_w8_word = prog.ldg_e(
        prog.new_vreg("fp8_w_word"), v_w8_cur, u_desc, width=MemWidth.B32
    )
    assert isinstance(v_w8_word, VReg)
    v_e8_lo = prog.f2fp_f16_e4m3(prog.new_vreg("fp8_h_lo"), v_w8_word, hi_half=False)
    v_e8_hi = prog.f2fp_f16_e4m3(prog.new_vreg("fp8_h_hi"), v_w8_word, hi_half=True)
    v_w8_0 = prog.hadd2_f32_cvt(prog.new_vreg("fp8_w0"), v_e8_lo, hi_half=False)
    v_w8_1 = prog.hadd2_f32_cvt(prog.new_vreg("fp8_w1"), v_e8_lo, hi_half=True)
    v_w8_2 = prog.hadd2_f32_cvt(prog.new_vreg("fp8_w2"), v_e8_hi, hi_half=False)
    v_w8_3 = prog.hadd2_f32_cvt(prog.new_vreg("fp8_w3"), v_e8_hi, hi_half=True)

    v_row8_cur = prog.mov_reg(prog.new_vreg("fp8_row_cur"), v_sm8_cur)
    for m in range(m_unroll):
        v_x2 = prog.new_bundle(2, align=2, name=f"fp8_x2_m{m}")
        prog.lds_reg(v_x2, v_row8_cur, width=MemWidth.B64, offset=0)
        x0 = prog.prmt_imm(prog.new_vreg(f"fp8_x0_{m}"), v_x2[0], 0x1044, VRZ)
        x1 = prog.prmt_imm(prog.new_vreg(f"fp8_x1_{m}"), v_x2[0], 0x3244, VRZ)
        prog.ffma(v_accs8[m], x0, v_w8_0, v_accs8[m])
        prog.ffma(v_accs8[m], x1, v_w8_1, v_accs8[m])
        x2 = prog.prmt_imm(prog.new_vreg(f"fp8_x2_{m}"), v_x2[1], 0x1044, VRZ)
        x3 = prog.prmt_imm(prog.new_vreg(f"fp8_x3_{m}"), v_x2[1], 0x3244, VRZ)
        prog.ffma(v_accs8[m], x2, v_w8_2, v_accs8[m])
        prog.ffma(v_accs8[m], x3, v_w8_3, v_accs8[m])
        if m + 1 < m_unroll:
            prog.iadd_reg(v_row8_cur, v_row8_cur, v_smem_row_bytes)

    prog.iadd_imm(v_j8, v_j8, 128)
    prog.iadd64_imm(v_w8_cur, v_w8_cur, 128)
    prog.iadd_imm(v_sm8_cur, v_sm8_cur, 256)
    p_cont_fp8 = prog.isetp_u32_reg(
        prog.new_pred("p_cont_fp8"), CmpOp.LT, v_j8, v_k8_128
    )
    prog.bra("fp8_loop_128", pred=p_cont_fp8)

    # Optional general FP8 tail (0 < k_fp8 - j < 128)
    prog.label("fp8_tail")
    p_fp8_tail_skip = prog.isetp_u32_reg(
        prog.new_pred("p_fp8_tail_skip"), CmpOp.GE, v_j8, v_k_fp8
    )
    prog.bra("fp8_scale_row", pred=p_fp8_tail_skip)

    v_t8_col = prog.imad_imm(prog.new_vreg("fp8_tcol"), v_lane, 4, v_j8)
    prog.bssy("fp8_tail_reconv")
    p_fp8_t_oob = prog.isetp_u32_reg(
        prog.new_pred("p_fp8_t_oob"), CmpOp.GE, v_t8_col, v_k_fp8
    )
    prog.bra("fp8_tail_done", pred=p_fp8_t_oob)

    v_wt8_addr = prog.new_bundle(2, align=2, name="wt8_addr")
    prog.imad_wide_u32_imm(v_wt8_addr, v_t8_col, 1, v_w_fp8_row)
    v_smt8_c = prog.iadd_reg(prog.new_vreg("smt8_c"), v_k_fp4, v_t8_col)
    v_smt8_b = prog.imad_imm(prog.new_vreg("smt8_b"), v_smt8_c, 2, VRZ)
    v_smt8_cur = prog.lea_ur(prog.new_vreg("smt8_cur"), v_smt8_b, u_smem, 0)

    v_wt8_word = prog.ldg_e(
        prog.new_vreg("fp8_tw_word"), v_wt8_addr, u_desc, width=MemWidth.B32
    )
    assert isinstance(v_wt8_word, VReg)
    v_te8_lo = prog.f2fp_f16_e4m3(prog.new_vreg("fp8_th_lo"), v_wt8_word, hi_half=False)
    v_te8_hi = prog.f2fp_f16_e4m3(prog.new_vreg("fp8_th_hi"), v_wt8_word, hi_half=True)
    v_tw8_0 = prog.hadd2_f32_cvt(prog.new_vreg("fp8_tw0"), v_te8_lo, hi_half=False)
    v_tw8_1 = prog.hadd2_f32_cvt(prog.new_vreg("fp8_tw1"), v_te8_lo, hi_half=True)
    v_tw8_2 = prog.hadd2_f32_cvt(prog.new_vreg("fp8_tw2"), v_te8_hi, hi_half=False)
    v_tw8_3 = prog.hadd2_f32_cvt(prog.new_vreg("fp8_tw3"), v_te8_hi, hi_half=True)

    v_trow8_cur = prog.mov_reg(prog.new_vreg("fp8_trow_cur"), v_smt8_cur)
    for m in range(m_unroll):
        v_tx2 = prog.new_bundle(2, align=2, name=f"fp8_tx2_m{m}")
        prog.lds_reg(v_tx2, v_trow8_cur, width=MemWidth.B64, offset=0)
        x0 = prog.prmt_imm(prog.new_vreg(f"fp8_tx0_{m}"), v_tx2[0], 0x1044, VRZ)
        x1 = prog.prmt_imm(prog.new_vreg(f"fp8_tx1_{m}"), v_tx2[0], 0x3244, VRZ)
        prog.ffma(v_accs8[m], x0, v_tw8_0, v_accs8[m])
        prog.ffma(v_accs8[m], x1, v_tw8_1, v_accs8[m])
        x2 = prog.prmt_imm(prog.new_vreg(f"fp8_tx2_{m}"), v_tx2[1], 0x1044, VRZ)
        x3 = prog.prmt_imm(prog.new_vreg(f"fp8_tx3_{m}"), v_tx2[1], 0x3244, VRZ)
        prog.ffma(v_accs8[m], x2, v_tw8_2, v_accs8[m])
        prog.ffma(v_accs8[m], x3, v_tw8_3, v_accs8[m])
        if m + 1 < m_unroll:
            prog.iadd_reg(v_trow8_cur, v_trow8_cur, v_smem_row_bytes)

    prog.label("fp8_tail_done")
    prog.bsync()
    prog.label("fp8_tail_reconv")

    # Scale FP8 partial dot by per-row w_fp8_scale[n_idx] and fold into accs[m]
    prog.label("fp8_scale_row")
    p_fp8_sc = prog.ldc_param("p_w_fp8_scale", width=MemWidth.B64)
    assert isinstance(p_fp8_sc, VRegBundle)
    v_fp8_sc_addr = prog.new_bundle(2, align=2, name="fp8_sc_addr")
    prog.imad_wide_u32_imm(v_fp8_sc_addr, v_n_idx, 4, p_fp8_sc)
    v_fp8_sc = prog.ldg_e(
        prog.new_vreg("fp8_row_scale"), v_fp8_sc_addr, u_desc, width=MemWidth.B32
    )
    assert isinstance(v_fp8_sc, VReg)
    for m in range(m_unroll):
        prog.ffma(v_accs[m], v_accs8[m], v_fp8_sc, v_accs[m])

    # =========================================================================
    # PHASE 3: HP BF16 Tier (k_hp % 8 == 0; typically 0 or 128)
    #   Loop: 256 elems/iter (32 lanes x LDG.E.128 = 8 BF16/lane) with BSSY tail
    # =========================================================================
    prog.label("tier_hp")
    p_no_hp = prog.isetp_u32_imm(prog.new_pred("p_no_hp"), CmpOp.EQ, v_k_hp, 0)
    prog.bra("reduce_store", pred=p_no_hp)

    v_hp_vecs = prog.shf_r_u32(prog.new_vreg("hp_vecs"), v_k_hp, 3)
    v_hp_row_b = prog.imad_imm(prog.new_vreg("hp_row_b"), v_k_hp, 2, VRZ)
    p_w_hp = prog.ldc_param("p_w_hp", width=MemWidth.B64)
    assert isinstance(p_w_hp, VRegBundle)
    v_whp_cur = prog.new_bundle(2, align=2, name="whp_cur")
    prog.imad_wide_u32_reg(v_whp_cur, v_n_idx, v_hp_row_b, p_w_hp)
    prog.imad_wide_u32_imm(v_whp_cur, v_lane, 16, v_whp_cur)

    v_hp_k0 = prog.iadd_reg(prog.new_vreg("hp_k0"), v_k_fp4, v_k_fp8)
    v_hp_sm0 = prog.imad_imm(prog.new_vreg("hp_sm0"), v_hp_k0, 2, VRZ)
    v_hp_sm1 = prog.imad_imm(prog.new_vreg("hp_sm1"), v_lane, 16, v_hp_sm0)
    v_hp_sm_cur = prog.lea_ur(prog.new_vreg("hp_sm_cur"), v_hp_sm1, u_smem, 0)

    v_hp_vec = prog.mov_reg(prog.new_vreg("hp_vec"), v_lane)
    prog.bssy("hp_reconv")
    p_hp_skip = prog.isetp_u32_reg(
        prog.new_pred("p_hp_skip"), CmpOp.GE, v_hp_vec, v_hp_vecs
    )
    prog.bra("hp_done", pred=p_hp_skip)

    prog.label("hp_loop")
    v_whp4 = prog.new_bundle(4, align=4, name="whp4")
    prog.ldg_e(v_whp4, v_whp_cur, u_desc, width=MemWidth.B128)
    v_hp_row_cur = prog.mov_reg(prog.new_vreg("hp_row_cur"), v_hp_sm_cur)
    for m in range(m_unroll):
        v_xhp4 = prog.new_bundle(4, align=4, name=f"xhp4_m{m}")
        prog.lds_reg(v_xhp4, v_hp_row_cur, width=MemWidth.B128, offset=0)
        for k in range(4):
            wlo = prog.prmt_imm(prog.new_vreg(f"hp_wlo_{m}_{k}"), v_whp4[k], 0x1044, VRZ)
            whi = prog.prmt_imm(prog.new_vreg(f"hp_whi_{m}_{k}"), v_whp4[k], 0x3244, VRZ)
            xlo = prog.prmt_imm(prog.new_vreg(f"hp_xlo_{m}_{k}"), v_xhp4[k], 0x1044, VRZ)
            xhi = prog.prmt_imm(prog.new_vreg(f"hp_xhi_{m}_{k}"), v_xhp4[k], 0x3244, VRZ)
            prog.ffma(v_accs[m], xlo, wlo, v_accs[m])
            prog.ffma(v_accs[m], xhi, whi, v_accs[m])
        if m + 1 < m_unroll:
            prog.iadd_reg(v_hp_row_cur, v_hp_row_cur, v_smem_row_bytes)

    prog.iadd64_imm(v_whp_cur, v_whp_cur, 512)
    prog.iadd_imm(v_hp_sm_cur, v_hp_sm_cur, 512)
    prog.iadd_imm(v_hp_vec, v_hp_vec, 32)
    p_hp_cont = prog.isetp_u32_reg(
        prog.new_pred("p_hp_cont"), CmpOp.LT, v_hp_vec, v_hp_vecs
    )
    prog.bra("hp_loop", pred=p_hp_cont)

    prog.label("hp_done")
    prog.bsync()
    prog.label("hp_reconv")

    # =========================================================================
    # PHASE 4: Warp Reduce + Optional Bias + BF16 Store
    # =========================================================================
    prog.label("reduce_store")
    v_reduced = [stage_warp_reduce_sum(prog, v_accs[m]) for m in range(m_unroll)]

    p_not_l0 = prog.isetp_u32_imm(prog.new_pred("p_not_l0"), CmpOp.NE, v_lane, 0)
    prog.exit(pred=p_not_l0)

    # Optional bias (lane 0 only)
    v_has_bias = prog.ldc_param("has_bias")
    assert isinstance(v_has_bias, VReg)
    p_no_bias = prog.isetp_u32_imm(prog.new_pred("p_no_bias"), CmpOp.EQ, v_has_bias, 0)
    prog.bra("store_y", pred=p_no_bias)

    p_bias = prog.ldc_param("p_bias", width=MemWidth.B64)
    assert isinstance(p_bias, VRegBundle)
    v_bias_addr = prog.new_bundle(2, align=2, name="bias_addr")
    prog.imad_wide_u32_imm(v_bias_addr, v_n_idx, 2, p_bias)
    v_bias_u16 = prog.ldg_e(
        prog.new_vreg("bias_u16"), v_bias_addr, u_desc, width=MemWidth.U16
    )
    assert isinstance(v_bias_u16, VReg)
    v_bias_f32 = prog.prmt_imm(prog.new_vreg("bias_f32"), v_bias_u16, 0x1044, VRZ)
    for m in range(m_unroll):
        prog.fadd(v_reduced[m], v_reduced[m], v_bias_f32)

    prog.label("store_y")
    p_y = prog.ldc_param("p_y", width=MemWidth.B64)
    assert isinstance(p_y, VRegBundle)
    v_y_cur = prog.new_bundle(2, align=2, name="y_cur")
    prog.imad_wide_u32_imm(v_y_cur, v_n_idx, 2, p_y)
    for m in range(m_unroll):
        v_y_bf16 = prog.f2fp_bf16_pack(prog.new_vreg(f"y_bf16_{m}"), VRZ, v_reduced[m])
        prog.stg_e(v_y_cur, v_y_bf16, u_desc, width=MemWidth.U16)
        if m + 1 < m_unroll:
            prog.imad_wide_u32_imm(v_y_cur, v_n_out, 2, v_y_cur)

    prog.exit()
    return prog.assemble()


def build_vreg_block_split_codec_cubin(
    weight_codec: CodecExpr,
    *,
    name: str | None = None,
    activation: str | None = None,
    skip_fwht: bool = False,
    softcap: float = 0.0,
    max_regs: int = 252,
) -> AssembledCubin:
    """Compile an arbitrary ``BlockSplitSum`` (or general ``CodecExpr``) decode GEMV via ``VRegProgram``.

    Delegates directly to ``sm120_vreg_ir.compose_vreg_codec_gemv_cubin`` so any
    compositional multi-stratum ``BlockSplitSum`` expression lowers without
    hand-coded physical registers.

    Args:
        weight_codec: ``CodecExpr`` (typically ``BlockSplitSum``) describing the weight format.
        name: Optional explicit kernel symbol name; defaults to a deterministic
            content-hashed ``sass_vreg_bs_codec_*`` name.
        activation: Optional epilogue activation (``"silu"``, ``"relu"``, ``"tanh"``, or ``None``).
        skip_fwht: When True, omit the inverse FWHT-64 transform on weights (for pre-rotated inputs).
        softcap: Positive tanh softcap value, or ``0.0`` to disable.
        max_regs: Maximum physical GPR budget for linear-scan allocation.

    Returns:
        Assembled SM120 ELF64 cubin.
    """
    if name is None:
        sig = (
            f"{weight_codec!r}|{activation or ''}|{int(skip_fwht)}|"
            f"{float(softcap):.6g}"
        )
        digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
        name = f"sass_vreg_bs_codec_{digest}"
    return compose_vreg_codec_gemv_cubin(
        name,
        weight_codec,
        activation=activation,
        skip_fwht=skip_fwht,
        softcap=softcap,
        max_regs=max_regs,
    )


BLOCK_SPLIT_K_TILE = 256
BLOCK_SPLIT_TILED_WARPS = BLOCK_SPLIT_K_TILE // 64
BLOCK_SPLIT_TILED_ROWS = (1, 2, 4, 8)


def _emit_tiled_stage_vreg(
    prog: VRegProgram,
    m_tile: int,
    tier: str,
    *,
    u_desc: VURegBundle,
    u_smem: VUReg,
    v_warp: VReg,
    v_lane: VReg,
    v_k_tier: VReg,
    v_tile_k: VReg,
    v_k_offset: VReg,
    p_perm: VRegBundle,
    p_x_tile: VRegBundle,
    v_x_row_bytes: VReg,
    v_m0: VReg,
    v_m: VReg,
    v_rad_even: VReg | None,
    v_rad_odd: VReg | None,
) -> None:
    """Stage four 64-element blocks into SMEM, with one warp assigned to each block."""
    v_lcol0 = prog.imad_imm(prog.new_vreg(f"{tier}_lcol0"), v_warp, 64, VRZ)
    v_lcol = prog.imad_imm(prog.new_vreg(f"{tier}_lcol"), v_lane, 2, v_lcol0)
    v_tcol = prog.iadd_reg(prog.new_vreg(f"{tier}_tcol"), v_lcol, v_tile_k)
    p_in0 = prog.isetp_u32_reg(
        prog.new_pred(f"{tier}_st_in0"), CmpOp.LT, v_tcol, v_k_tier
    )
    p_in1: VPred = p_in0
    if tier == "hp":
        v_tcol1 = prog.iadd_imm(prog.new_vreg("hp_tcol1"), v_tcol, 1)
        p_in1 = prog.isetp_u32_reg(
            prog.new_pred("hp_st_in1"), CmpOp.LT, v_tcol1, v_k_tier
        )
    v_pcol = prog.iadd_reg(prog.new_vreg(f"{tier}_pcol"), v_tcol, v_k_offset)
    v_paddr = prog.new_bundle(2, align=2, name=f"{tier}_paddr")
    prog.imad_wide_u32_imm(v_paddr, v_pcol, 4, p_perm)
    v_pidx = prog.new_bundle(2, align=2, name=f"{tier}_pidx")
    prog.mov_imm(v_pidx[0], 0)
    prog.mov_imm(v_pidx[1], 0)
    if tier == "hp":
        prog.ldg_e(v_pidx[0], v_paddr, u_desc, width=MemWidth.B32, pred=p_in0)
        prog.ldg_e(v_pidx[1], v_paddr, u_desc, width=MemWidth.B32, offset=4, pred=p_in1)
    else:
        prog.ldg_e(v_pidx, v_paddr, u_desc, width=MemWidth.B64, pred=p_in0)

    v_sbytes = prog.imad_imm(prog.new_vreg(f"{tier}_sb"), v_lcol, 2, VRZ)
    v_saddr = prog.lea_ur(prog.new_vreg(f"{tier}_saddr"), v_sbytes, u_smem, 0)
    v_xcur = prog.new_bundle(2, align=2, name=f"{tier}_xcur")
    prog.mov_reg(v_xcur[0], p_x_tile[0])
    prog.mov_reg(v_xcur[1], p_x_tile[1])

    for row in range(m_tile):
        v_raw0 = prog.mov_imm(prog.new_vreg(f"{tier}_r0_{row}"), 0)
        v_raw1 = prog.mov_imm(prog.new_vreg(f"{tier}_r1_{row}"), 0)
        v_a0 = prog.new_bundle(2, align=2, name=f"{tier}_xa0_{row}")
        prog.imad_wide_u32_imm(v_a0, v_pidx[0], 2, v_xcur)
        prog.ldg_e(v_raw0, v_a0, u_desc, width=MemWidth.U16, pred=p_in0)
        v_a1 = prog.new_bundle(2, align=2, name=f"{tier}_xa1_{row}")
        prog.imad_wide_u32_imm(v_a1, v_pidx[1], 2, v_xcur)
        prog.ldg_e(v_raw1, v_a1, u_desc, width=MemWidth.U16, pred=p_in1)

        v_f0 = prog.prmt_imm(prog.new_vreg(f"{tier}_f0_{row}"), v_raw0, 0x1044, VRZ)
        v_f1 = prog.prmt_imm(prog.new_vreg(f"{tier}_f1_{row}"), v_raw1, 0x1044, VRZ)
        if tier == "fp4":
            assert v_rad_even is not None and v_rad_odd is not None
            v_f0 = prog.fmul(prog.new_vreg(f"fp4_rf0_{row}"), v_f0, v_rad_even)
            v_f1 = prog.fmul(prog.new_vreg(f"fp4_rf1_{row}"), v_f1, v_rad_odd)
            v_f0, v_f1 = stage_fwht64_warp_pair(prog, v_f0, v_f1, v_lane)
        v_pk = prog.f2fp_bf16_pack(prog.new_vreg(f"{tier}_pk_{row}"), v_f1, v_f0)
        prog.sts_reg(v_saddr, v_pk, width=MemWidth.B32, offset=row * 512)
        if row + 1 < m_tile:
            # Reuse the last valid activation for rows that never store output.
            v_ridx = prog.iadd_imm(prog.new_vreg(f"{tier}_ri_{row}"), v_m0, row + 1)
            p_rvalid = prog.isetp_u32_reg(
                prog.new_pred(f"{tier}_pr_{row}"), CmpOp.LT, v_ridx, v_m
            )
            prog.imad_wide_u32_imm(v_xcur, v_x_row_bytes, 1, v_xcur, pred=p_rvalid)


def _emit_tiled_dot_vreg(
    prog: VRegProgram,
    m_tile: int,
    tier: str,
    elems: int,
    offset: int,
    *,
    u_desc: VURegBundle,
    u_smem: VUReg,
    v_lane: VReg,
    v_n_idx: VReg,
    v_n_out: VReg,
    v_k_tier: VReg,
    v_tile_k: VReg,
    v_w_base: VRegBundle,
    v_sf_base: VRegBundle | None,
    v_target_accs: Sequence[VReg],
) -> None:
    """Load and decode a vector per lane, then reuse it across the row tile."""
    label = f"{tier}_{elems}x_{offset}"
    v_lcol = prog.imad_imm(prog.new_vreg(f"{label}_lc0"), v_lane, elems, VRZ)
    if offset:
        v_lcol = prog.iadd_imm(prog.new_vreg(f"{label}_lc1"), v_lcol, offset)
    v_tcol = prog.iadd_reg(prog.new_vreg(f"{label}_tc"), v_tile_k, v_lcol)

    prog.bssy(f"{label}_joined")
    p_oob_n = prog.isetp_u32_reg(
        prog.new_pred(f"{label}_oobn"), CmpOp.GE, v_n_idx, v_n_out
    )
    prog.bra(f"{label}_done", pred=p_oob_n)
    p_oob_k = prog.isetp_u32_reg(
        prog.new_pred(f"{label}_oobk"), CmpOp.GE, v_tcol, v_k_tier
    )
    prog.bra(f"{label}_done", pred=p_oob_k)

    v_weights: list[VReg] = []
    if tier == "fp4":
        assert v_sf_base is not None
        v_w_byte = prog.shf_r_u32(prog.new_vreg(f"{label}_wb"), v_tcol, 1)
        v_w_addr = prog.new_bundle(2, align=2, name=f"{label}_wa")
        prog.imad_wide_u32_imm(v_w_addr, v_w_byte, 1, v_w_base)
        v_w_word = prog.ldg_e(
            prog.new_vreg(f"{label}_ww"), v_w_addr, u_desc, width=MemWidth.B32
        )
        assert isinstance(v_w_word, VReg)

        v_kblk = prog.shf_r_u32(prog.new_vreg(f"{label}_kb"), v_tcol, 6)
        v_sf_addr = prog.new_bundle(2, align=2, name=f"{label}_sfa")
        prog.imad_wide_u32_imm(v_sf_addr, v_kblk, 512, v_sf_base)
        v_sb = prog.shf_r_u32(prog.new_vreg(f"{label}_sb0"), v_tcol, 4)
        v_sb = prog.lop3_and_imm(prog.new_vreg(f"{label}_sb1"), v_sb, 3)
        prog.imad_wide_u32_imm(v_sf_addr, v_sb, 1, v_sf_addr)
        v_sf_u8 = prog.ldg_e(
            prog.new_vreg(f"{label}_sf8"), v_sf_addr, u_desc, width=MemWidth.U8
        )
        assert isinstance(v_sf_u8, VReg)
        v_sf_h = prog.f2fp_f16_e4m3(prog.new_vreg(f"{label}_sfh"), v_sf_u8)
        v_scale = prog.hadd2_f32_cvt(prog.new_vreg(f"{label}_sc"), v_sf_h)

        for pair in range(4):
            v_src = v_w_word
            if pair:
                v_src = prog.shf_r_u32(
                    prog.new_vreg(f"{label}_sh{pair}"), v_w_word, pair * 8
                )
            v_h2 = prog.f2fp_f16_e2m1(prog.new_vreg(f"{label}_h2_{pair}"), v_src)
            for half in range(2):
                v_w = prog.hadd2_f32_cvt(
                    prog.new_vreg(f"{label}_w_{pair}_{half}"),
                    v_h2,
                    hi_half=bool(half),
                )
                v_w = prog.fmul(
                    prog.new_vreg(f"{label}_ws_{pair}_{half}"), v_w, v_scale
                )
                v_weights.append(v_w)
    elif tier == "fp8":
        v_w_addr = prog.new_bundle(2, align=2, name=f"{label}_wa")
        prog.imad_wide_u32_imm(v_w_addr, v_tcol, 1, v_w_base)
        v_w_word = prog.ldg_e(
            prog.new_vreg(f"{label}_ww"), v_w_addr, u_desc, width=MemWidth.B32
        )
        assert isinstance(v_w_word, VReg)
        for pair in range(2):
            v_h2 = prog.f2fp_f16_e4m3(
                prog.new_vreg(f"{label}_h2_{pair}"), v_w_word, hi_half=bool(pair)
            )
            v_weights.append(
                prog.hadd2_f32_cvt(prog.new_vreg(f"{label}_w0_{pair}"), v_h2)
            )
            v_weights.append(
                prog.hadd2_f32_cvt(
                    prog.new_vreg(f"{label}_w1_{pair}"), v_h2, hi_half=True
                )
            )
    elif elems == 8:
        v_w_addr = prog.new_bundle(2, align=2, name=f"{label}_wa")
        prog.imad_wide_u32_imm(v_w_addr, v_tcol, 2, v_w_base)
        v_w4 = prog.new_bundle(4, align=4, name=f"{label}_w4")
        prog.ldg_e(v_w4, v_w_addr, u_desc, width=MemWidth.B128)
        for pair in range(4):
            v_weights.append(
                prog.prmt_imm(
                    prog.new_vreg(f"{label}_wlo_{pair}"), v_w4[pair], 0x1044, VRZ
                )
            )
            v_weights.append(
                prog.prmt_imm(
                    prog.new_vreg(f"{label}_whi_{pair}"), v_w4[pair], 0x3244, VRZ
                )
            )
    else:
        v_w_addr = prog.new_bundle(2, align=2, name=f"{label}_wa")
        prog.imad_wide_u32_imm(v_w_addr, v_tcol, 2, v_w_base)
        v_w0_raw = prog.ldg_e(
            prog.new_vreg(f"{label}_wr0"), v_w_addr, u_desc, width=MemWidth.U16
        )
        assert isinstance(v_w0_raw, VReg)
        v_tcol1 = prog.iadd_imm(prog.new_vreg(f"{label}_tc1"), v_tcol, 1)
        p_in1 = prog.isetp_u32_reg(
            prog.new_pred(f"{label}_in1"), CmpOp.LT, v_tcol1, v_k_tier
        )
        v_w1_raw = prog.mov_imm(prog.new_vreg(f"{label}_wr1"), 0)
        prog.ldg_e(
            v_w1_raw, v_w_addr, u_desc, width=MemWidth.U16, offset=2, pred=p_in1
        )
        v_weights.append(
            prog.prmt_imm(prog.new_vreg(f"{label}_w0"), v_w0_raw, 0x1044, VRZ)
        )
        v_weights.append(
            prog.prmt_imm(prog.new_vreg(f"{label}_w1"), v_w1_raw, 0x1044, VRZ)
        )

    v_sbytes = prog.imad_imm(prog.new_vreg(f"{label}_sb"), v_lcol, 2, VRZ)
    v_saddr = prog.lea_ur(prog.new_vreg(f"{label}_sa"), v_sbytes, u_smem, 0)
    load_width = {2: MemWidth.B32, 4: MemWidth.B64, 8: MemWidth.B128}[elems]
    for row in range(m_tile):
        acc = v_target_accs[row]
        if elems == 2:
            v_x1 = prog.lds_reg(
                prog.new_vreg(f"{label}_x1_{row}"),
                v_saddr,
                width=load_width,
                offset=row * 512,
            )
            assert isinstance(v_x1, VReg)
            xlo = prog.prmt_imm(prog.new_vreg(f"{label}_xl_{row}"), v_x1, 0x1044, VRZ)
            xhi = prog.prmt_imm(prog.new_vreg(f"{label}_xh_{row}"), v_x1, 0x3244, VRZ)
            prog.ffma(acc, xlo, v_weights[0], acc)
            prog.ffma(acc, xhi, v_weights[1], acc)
        else:
            n_words = elems // 2
            v_xvec = prog.new_bundle(
                n_words, align=n_words, name=f"{label}_xv_{row}"
            )
            prog.lds_reg(v_xvec, v_saddr, width=load_width, offset=row * 512)
            for pair in range(n_words):
                xlo = prog.prmt_imm(
                    prog.new_vreg(f"{label}_xl_{row}_{pair}"),
                    v_xvec[pair],
                    0x1044,
                    VRZ,
                )
                xhi = prog.prmt_imm(
                    prog.new_vreg(f"{label}_xh_{row}_{pair}"),
                    v_xvec[pair],
                    0x3244,
                    VRZ,
                )
                prog.ffma(acc, xlo, v_weights[pair * 2], acc)
                prog.ffma(acc, xhi, v_weights[pair * 2 + 1], acc)

    prog.label(f"{label}_done")
    prog.bsync()
    prog.label(f"{label}_joined")


@lru_cache(maxsize=16)
def build_block_split_tiled_sass_cubin(
    m_tile: int = 8, softcap: float = 0.0
) -> AssembledCubin:
    """Emit a 256-column SMEM tile and reuse each weight across up to eight rows.

    Built via ``sm120_vreg_ir.VRegProgram`` (zero hardcoded physical registers).
    The positive-softcap variant takes the cap and its inverse at launch. Both
    CTA barriers execute for all four warps, including the output-column tail.
    """
    if m_tile not in BLOCK_SPLIT_TILED_ROWS:
        raise ValueError(f"Unsupported BlockSplit row tile {m_tile}")
    capped = softcap > 0.0
    pointers = (
        "x",
        "perm",
        "w_fp4",
        "w_fp4_sf",
        "w_fp4_inv_gscale",
        "w_fp8",
        "w_fp8_scale",
        "w_hp",
        "bias",
        "y",
    )
    prog = VRegProgram(
        name=f"sass_block_split_tiled_m{m_tile}" + ("_softcap" if capped else ""),
        params=[
            *(KernelParam(f"p_{name}", "u64") for name in pointers),
            *(
                KernelParam(name, "u32")
                for name in (
                    "n_out",
                    "k_fp4",
                    "k_fp8",
                    "k_hp",
                    "k_total",
                    "m",
                    "has_bias",
                )
            ),
            *(
                [KernelParam("softcap", "f32"), KernelParam("inv_softcap", "f32")]
                if capped
                else []
            ),
        ],
        user_smem_bytes=BLOCK_SPLIT_K_TILE * 2 * m_tile,
        required_block_dim=(BLOCK_SPLIT_TILED_WARPS * 32, 1, 1),
    )

    u_desc = prog.ensure_global_desc()
    u_smem = prog.ensure_smem_base()

    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_warp = prog.shf_r_u32(prog.new_vreg("warp_id"), v_tid, 5)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane"), v_tid, 31)
    v_ctax = prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X)
    v_n_idx = prog.imad_imm(
        prog.new_vreg("n_idx"), v_ctax, BLOCK_SPLIT_TILED_WARPS, v_warp
    )
    v_n_out = prog.ldc_param("n_out")
    v_k_total = prog.ldc_param("k_total")
    v_m = prog.ldc_param("m")
    p_perm = prog.ldc_param("p_perm", width=MemWidth.B64)
    p_x = prog.ldc_param("p_x", width=MemWidth.B64)
    assert (
        isinstance(v_n_out, VReg)
        and isinstance(v_k_total, VReg)
        and isinstance(v_m, VReg)
        and isinstance(p_perm, VRegBundle)
        and isinstance(p_x, VRegBundle)
    )

    v_k_offset = prog.mov_imm(prog.new_vreg("k_offset"), 0)
    v_x_row_bytes = prog.imad_imm(prog.new_vreg("x_row_bytes"), v_k_total, 2, VRZ)
    v_ctay = prog.s2r(prog.new_vreg("ctay"), SpecialReg.CTAID_Y)
    v_m0 = prog.imad_imm(prog.new_vreg("m0"), v_ctay, m_tile, VRZ)
    p_x_tile = prog.new_bundle(2, align=2, name="p_x_tile")
    prog.imad_wide_u32_reg(p_x_tile, v_m0, v_x_row_bytes, p_x)

    v_accs = [prog.mov_imm(prog.new_vreg(f"acc_{row}"), 0) for row in range(m_tile)]

    for tier, elems in (("fp4", 8), ("fp8", 4), ("hp", 8)):
        v_k_tier = prog.ldc_param(f"k_{tier}")
        assert isinstance(v_k_tier, VReg)
        p_zero = prog.isetp_u32_imm(
            prog.new_pred(f"{tier}_zero"), CmpOp.EQ, v_k_tier, 0
        )
        prog.bra(f"{tier}_end", pred=p_zero)

        p_w_raw = prog.ldc_param(f"p_w_{tier}", width=MemWidth.B64)
        assert isinstance(p_w_raw, VRegBundle)
        v_w_base = prog.new_bundle(2, align=2, name=f"w_{tier}_base")
        v_sf_base: VRegBundle | None = None
        v_rad_even: VReg | None = None
        v_rad_odd: VReg | None = None

        if tier == "fp4":
            v_row_b = prog.shf_r_u32(prog.new_vreg("fp4_rb"), v_k_tier, 1)
            prog.imad_wide_u32_reg(v_w_base, v_n_idx, v_row_b, p_w_raw)
            # CUTLASS 128x4 scale swizzle: one 512-byte tile per 64 columns.
            v_mt = prog.shf_r_u32(prog.new_vreg("t_sf_mt"), v_n_idx, 7)
            v_mt8 = prog.imad_imm(prog.new_vreg("t_sf_mt8"), v_mt, 8, VRZ)
            p_sf_raw = prog.ldc_param("p_w_fp4_sf", width=MemWidth.B64)
            assert isinstance(p_sf_raw, VRegBundle)
            v_sf_base = prog.new_bundle(2, align=2, name="sf_fp4_base")
            prog.imad_wide_u32_reg(v_sf_base, v_mt8, v_k_tier, p_sf_raw)
            v_rsub = prog.lop3_and_imm(prog.new_vreg("t_rsub"), v_n_idx, 31)
            v_off = prog.imad_imm(prog.new_vreg("t_sfo0"), v_rsub, 16, VRZ)
            v_rrem = prog.lop3_and_imm(prog.new_vreg("t_rrem"), v_n_idx, 127)
            v_rblk = prog.shf_r_u32(prog.new_vreg("t_rblk"), v_rrem, 5)
            v_off = prog.imad_imm(prog.new_vreg("t_sfo1"), v_rblk, 4, v_off)
            prog.imad_wide_u32_imm(v_sf_base, v_off, 1, v_sf_base)
            v_rad_even, v_rad_odd = _emit_extract_rad_signs_vreg(prog, v_lane)
        else:
            v_row_b = prog.imad_imm(
                prog.new_vreg(f"{tier}_rb"),
                v_k_tier,
                2 if tier == "hp" else 1,
                VRZ,
            )
            prog.imad_wide_u32_reg(v_w_base, v_n_idx, v_row_b, p_w_raw)

        if tier != "hp":
            v_tier_accs = [
                prog.mov_imm(prog.new_vreg(f"{tier}_acc_{row}"), 0)
                for row in range(m_tile)
            ]
        else:
            v_tier_accs = v_accs

        v_tile_k = prog.mov_imm(prog.new_vreg(f"{tier}_tile_k"), 0)
        prog.label(f"{tier}_tile")
        _emit_tiled_stage_vreg(
            prog,
            m_tile,
            tier,
            u_desc=u_desc,
            u_smem=u_smem,
            v_warp=v_warp,
            v_lane=v_lane,
            v_k_tier=v_k_tier,
            v_tile_k=v_tile_k,
            v_k_offset=v_k_offset,
            p_perm=p_perm,
            p_x_tile=p_x_tile,
            v_x_row_bytes=v_x_row_bytes,
            v_m0=v_m0,
            v_m=v_m,
            v_rad_even=v_rad_even,
            v_rad_odd=v_rad_odd,
        )
        prog.bar_sync(0)

        if tier == "hp":
            v_hp_rem = prog.lop3_and_imm(prog.new_vreg("hp_rem"), v_k_tier, 7)
            p_unaligned = prog.isetp_u32_imm(
                prog.new_pred("hp_unal"), CmpOp.NE, v_hp_rem, 0
            )
            prog.bra("hp_unaligned_dot", pred=p_unaligned)

        for offset in range(0, BLOCK_SPLIT_K_TILE, elems * 32):
            _emit_tiled_dot_vreg(
                prog,
                m_tile,
                tier,
                elems,
                offset,
                u_desc=u_desc,
                u_smem=u_smem,
                v_lane=v_lane,
                v_n_idx=v_n_idx,
                v_n_out=v_n_out,
                v_k_tier=v_k_tier,
                v_tile_k=v_tile_k,
                v_w_base=v_w_base,
                v_sf_base=v_sf_base,
                v_target_accs=v_tier_accs,
            )

        if tier == "hp":
            prog.bra("hp_tile_barrier")
            prog.label("hp_unaligned_dot")
            for offset in range(0, BLOCK_SPLIT_K_TILE, 64):
                _emit_tiled_dot_vreg(
                    prog,
                    m_tile,
                    tier,
                    2,
                    offset,
                    u_desc=u_desc,
                    u_smem=u_smem,
                    v_lane=v_lane,
                    v_n_idx=v_n_idx,
                    v_n_out=v_n_out,
                    v_k_tier=v_k_tier,
                    v_tile_k=v_tile_k,
                    v_w_base=v_w_base,
                    v_sf_base=None,
                    v_target_accs=v_tier_accs,
                )
            prog.label("hp_tile_barrier")

        prog.bar_sync(0)
        prog.iadd_imm(v_tile_k, v_tile_k, BLOCK_SPLIT_K_TILE)
        p_tcont = prog.isetp_u32_reg(
            prog.new_pred(f"{tier}_tcont"), CmpOp.LT, v_tile_k, v_k_tier
        )
        prog.bra(f"{tier}_tile", pred=p_tcont)

        if tier != "hp":
            p_oob_sc = prog.isetp_u32_reg(
                prog.new_pred(f"{tier}_oobsc"), CmpOp.GE, v_n_idx, v_n_out
            )
            prog.bra(f"{tier}_end", pred=p_oob_sc)
            if tier == "fp4":
                p_igs = prog.ldc_param("p_w_fp4_inv_gscale", width=MemWidth.B64)
                assert isinstance(p_igs, VRegBundle)
                v_gs = prog.new_bundle(2, align=2, name="t_fp4_gs")
                prog.ldg_e(v_gs, p_igs, u_desc, width=MemWidth.B64)
                v_tier_sc = prog.fmul(prog.new_vreg("t_fp4_sc"), v_gs[0], v_gs[1])
            else:
                p_f8s = prog.ldc_param("p_w_fp8_scale", width=MemWidth.B64)
                assert isinstance(p_f8s, VRegBundle)
                v_f8s_addr = prog.new_bundle(2, align=2, name="t_f8s_addr")
                prog.imad_wide_u32_imm(v_f8s_addr, v_n_idx, 4, p_f8s)
                v_tier_sc = prog.ldg_e(
                    prog.new_vreg("t_fp8_sc"), v_f8s_addr, u_desc, width=MemWidth.B32
                )
                assert isinstance(v_tier_sc, VReg)
            for row in range(m_tile):
                prog.ffma(v_accs[row], v_tier_accs[row], v_tier_sc, v_accs[row])

        prog.label(f"{tier}_end")
        prog.iadd_reg(v_k_offset, v_k_offset, v_k_tier)

    p_exit_n = prog.isetp_u32_reg(
        prog.new_pred("t_exit_n"), CmpOp.GE, v_n_idx, v_n_out
    )
    prog.exit(pred=p_exit_n)

    v_reduced = [stage_warp_reduce_sum(prog, v_accs[row]) for row in range(m_tile)]
    p_exit_l = prog.isetp_u32_imm(prog.new_pred("t_exit_l"), CmpOp.NE, v_lane, 0)
    prog.exit(pred=p_exit_l)

    v_bias = prog.mov_imm(prog.new_vreg("t_bias"), 0)
    v_has_bias = prog.ldc_param("has_bias")
    assert isinstance(v_has_bias, VReg)
    p_no_b = prog.isetp_u32_imm(prog.new_pred("t_no_b"), CmpOp.EQ, v_has_bias, 0)
    prog.bra("output", pred=p_no_b)
    p_bias = prog.ldc_param("p_bias", width=MemWidth.B64)
    assert isinstance(p_bias, VRegBundle)
    v_b_addr = prog.new_bundle(2, align=2, name="t_b_addr")
    prog.imad_wide_u32_imm(v_b_addr, v_n_idx, 2, p_bias)
    v_b_raw = prog.ldg_e(prog.new_vreg("t_b_raw"), v_b_addr, u_desc, width=MemWidth.U16)
    assert isinstance(v_b_raw, VReg)
    prog.prmt_imm(v_bias, v_b_raw, 0x1044, VRZ)

    prog.label("output")
    v_inv_sc: VReg | None = None
    v_sc: VReg | None = None
    if capped:
        v_inv_sc_r = prog.ldc_param("inv_softcap")
        v_sc_r = prog.ldc_param("softcap")
        assert isinstance(v_inv_sc_r, VReg) and isinstance(v_sc_r, VReg)
        v_inv_sc, v_sc = v_inv_sc_r, v_sc_r

    p_y = prog.ldc_param("p_y", width=MemWidth.B64)
    assert isinstance(p_y, VRegBundle)
    v_y_row_b = prog.imad_imm(prog.new_vreg("t_y_rb"), v_n_out, 2, VRZ)
    v_y_cur = prog.new_bundle(2, align=2, name="t_y_cur")
    prog.imad_wide_u32_reg(v_y_cur, v_m0, v_y_row_b, p_y)
    prog.imad_wide_u32_imm(v_y_cur, v_n_idx, 2, v_y_cur)

    for row in range(m_tile):
        v_val = prog.fadd(prog.new_vreg(f"t_val_{row}"), v_reduced[row], v_bias)
        if capped:
            assert v_inv_sc is not None and v_sc is not None
            v_val = prog.fmul(prog.new_vreg(f"t_sci_{row}"), v_val, v_inv_sc)
            v_val = prog.mufu_tanh(prog.new_vreg(f"t_sct_{row}"), v_val)
            v_val = prog.fmul(prog.new_vreg(f"t_sco_{row}"), v_val, v_sc)
        v_ridx = prog.iadd_imm(prog.new_vreg(f"t_out_r_{row}"), v_m0, row)
        p_store = prog.isetp_u32_reg(
            prog.new_pred(f"t_pst_{row}"), CmpOp.LT, v_ridx, v_m
        )
        v_bf16 = prog.f2fp_bf16_pack(prog.new_vreg(f"t_bf_{row}"), VRZ, v_val)
        prog.stg_e(v_y_cur, v_bf16, u_desc, width=MemWidth.U16, pred=p_store)
        if row + 1 < m_tile:
            prog.imad_wide_u32_imm(v_y_cur, v_n_out, 2, v_y_cur)

    prog.exit()
    return prog.assemble()


__all__ = [
    "BLOCK_SPLIT_K_TILE",
    "BLOCK_SPLIT_SASS_MAX_K",
    "BLOCK_SPLIT_THREADS_PER_CTA",
    "BLOCK_SPLIT_TILED_ROWS",
    "BLOCK_SPLIT_TILED_WARPS",
    "BLOCK_SPLIT_WARPS_PER_CTA",
    "block_split_max_k_for_node",
    "block_split_smem_row_bytes",
    "build_block_split_gemv_bf16_cubin",
    "build_block_split_tiled_sass_cubin",
    "build_vreg_block_split_codec_cubin",
]
