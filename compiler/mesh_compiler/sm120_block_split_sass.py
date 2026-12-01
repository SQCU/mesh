# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage 1 SM120 Literal-SASS Fused BlockSplit Decode GEMV (M=1..4).

Collapses the entire 6-7 kernel SM120BlockSplitLinear pipeline
(memset + pass1_direct_fp4 + pass2_fp8 + cutlass_scaled_fp4_mm + _scaled_mm +
add + hp_addmm + bias) into a SINGLE pure-Python emitted SM120 ELF64 cubin:

  Phase 0 (Cooperative CTA prep into SMEM, zero global writes):
    - Loads X[0..M-1] via perm[0..K_total-1]
    - Runs warp-register Rademacher FWHT-64 (mask 0x965a3c69a5c3695aULL, *0.125)
      on bulk [0..k_fp4-1] and stores prepared BF16 rows into SMEM (8 KB/row).
  Phase 1 (Bulk NVFP4 tier, k_fp4 % 64 == 0):
    - 1 warp per output row (4 warps/CTA); 4x-blk64 main loop (256 weights/iter,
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

import struct
from functools import lru_cache

from .sm120_assembler import AssembledCubin, KernelParam, SasserProgram
from .sm120_isa import (
    RZ,
    SM120_DESC_CBANK_OFFSET,
    SM120_RESERVED_SMEM_BYTES,
    CmpOp,
    MemWidth,
    SpecialReg,
    insn_bar_sync,
    insn_bra,
    insn_bssy,
    insn_bsync,
    insn_exit,
    insn_f2fp_bf16_pack,
    insn_f2fp_f16_e2m1,
    insn_f2fp_f16_e4m3,
    insn_fadd,
    insn_ffma,
    insn_fmul,
    insn_fmul_imm,
    insn_fsel,
    insn_hadd2_f32_cvt,
    insn_iadd64_imm,
    insn_iadd_imm,
    insn_iadd_reg,
    insn_imad_imm,
    insn_imad_reg,
    insn_imad_wide_u32_imm,
    insn_imad_wide_u32_reg,
    insn_isetp_u32_imm,
    insn_isetp_u32_reg,
    insn_ldc,
    insn_ldcu,
    insn_ldg_e,
    insn_lds_reg,
    insn_lea_ur,
    insn_lop3_and_imm,
    insn_mov_imm,
    insn_mov_reg,
    insn_mufu_tanh,
    insn_prmt_imm,
    insn_s2r,
    insn_s2ur,
    insn_shf_r_u32,
    insn_shfl_bfly,
    insn_stg_e,
    insn_sts_reg,
    insn_ulea,
    insn_umov_imm,
)

from .hardware_model import (
    NodeArch,
    RTX_5090_NODE,
    derive_tiling_and_occupancy,
    get_node_arch,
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
BLOCK_SPLIT_THREADS_PER_CTA = BLOCK_SPLIT_WARPS_PER_CTA * RTX_5090_NODE.primary_cu.warp_size


def block_split_smem_row_bytes(k_total: int) -> int:
    """Exact per-row SMEM stride (128-byte aligned for 128-bit LDS/STS)."""
    return ((k_total + 63) // 64) * 128

# Exact Rademacher-64 mask from sm120_block_split_quant.cu:33
_RAD64_MASK_LO = 0xA5C3695A
_RAD64_MASK_HI = 0x965A3C69
_F32_POS_1 = struct.unpack("<I", struct.pack("<f", 1.0))[0]
_F32_NEG_1 = struct.unpack("<I", struct.pack("<f", -1.0))[0]
_F32_0125 = struct.unpack("<I", struct.pack("<f", 0.125))[0]


def _emit_warp_reduce_sum(prog: SasserProgram, r_acc: int, r_tmp: int) -> None:
    for mask in (16, 8, 4, 2, 1):
        prog.emit(insn_shfl_bfly(r_tmp, r_acc, mask))
        prog.emit(insn_fadd(r_acc, r_acc, r_tmp))


def _emit_fwht64_warp_pair(
    prog: SasserProgram,
    r_a: int,
    r_b: int,
    r_lane: int,
    r_oa: int,
    r_ob: int,
    r_sum: int,
    r_diff: int,
    r_tmp: int,
) -> None:
    """Exact SM120 SASS implementation of fwht64_warp_pair(a, b, lane)."""
    # Stage 0: (a, b) = (a + b, a - b)
    prog.emit(insn_fadd(r_sum, r_a, r_b))
    prog.emit(insn_fadd(r_diff, r_a, r_b, neg_b=True))
    prog.emit(insn_mov_reg(r_a, r_sum))
    prog.emit(insn_mov_reg(r_b, r_diff))

    # Stages 1..5: butterfly xor masks 1, 2, 4, 8, 16
    for mask in (1, 2, 4, 8, 16):
        prog.emit(insn_shfl_bfly(r_oa, r_a, mask))
        prog.emit(insn_shfl_bfly(r_ob, r_b, mask))
        prog.emit(insn_lop3_and_imm(r_tmp, r_lane, mask))
        prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, r_tmp, 0))  # P1 = hi
        prog.emit(insn_fadd(r_sum, r_a, r_oa))
        prog.emit(insn_fadd(r_diff, r_oa, r_a, neg_b=True))
        prog.emit(insn_fsel(r_a, r_diff, r_sum, 1))
        prog.emit(insn_fadd(r_sum, r_b, r_ob))
        prog.emit(insn_fadd(r_diff, r_ob, r_b, neg_b=True))
        prog.emit(insn_fsel(r_b, r_diff, r_sum, 1))

    prog.emit(insn_fmul_imm(r_a, r_a, _F32_0125))
    prog.emit(insn_fmul_imm(r_b, r_b, _F32_0125))


def _emit_extract_rad_signs(
    prog: SasserProgram,
    r_lane: int,
    r_sign_even: int,
    r_sign_odd: int,
    r_t0: int,
    r_t1: int,
    r_t2: int,
    r_t3: int,
) -> None:
    """Compute Rademacher-64 signs (+1.0f / -1.0f) for idx = lane*2 and lane*2+1.

    Uses bit-exact mask 0x965a3c69_a5c3695a:
      - lane 0..15 -> idx 0..31 -> bit (lane*2) and (lane*2+1) of _RAD64_MASK_LO
      - lane 16..31 -> idx 32..63 -> bit ((lane-16)*2) and +1 of _RAD64_MASK_HI
    """
    # Select lo vs hi 32-bit mask word based on (lane >= 16)
    prog.emit(insn_isetp_u32_imm(1, CmpOp.GE, r_lane, 16))
    prog.emit(insn_mov_imm(r_t0, _RAD64_MASK_LO))
    prog.emit(insn_mov_imm(r_t1, _RAD64_MASK_HI))
    prog.emit(insn_fsel(r_t0, r_t1, r_t0, 1))  # r_t0 = active 32-bit mask word

    # bit_pos = (lane & 15) * 2 (0, 2, ..., 30)
    prog.emit(insn_lop3_and_imm(r_t1, r_lane, 15))
    prog.emit(insn_imad_imm(r_t1, r_t1, 2, RZ))  # r_t1 = bit_pos (even)

    # Shift r_t0 right by r_t1 using SHFL-free variable shift:
    # We have SHF.R.U32.HI with immediate, OR compute (1 << bit_pos) via 5-step mux?
    # Even simpler: 32-bit shift right by r_t1 via 4 conditional immediate shifts (16, 8, 4, 2)!
    for sh in (16, 8, 4, 2):
        prog.emit(insn_lop3_and_imm(r_t2, r_t1, sh))
        prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, r_t2, 0))
        prog.emit(insn_shf_r_u32(r_t3, r_t0, sh))
        prog.emit(insn_fsel(r_t0, r_t3, r_t0, 1))

    # Now bit 0 of r_t0 is rad_sign64(lane*2), bit 1 of r_t0 is rad_sign64(lane*2+1)!
    prog.emit(insn_mov_imm(r_t2, _F32_POS_1))
    prog.emit(insn_mov_imm(r_t3, _F32_NEG_1))
    prog.emit(insn_lop3_and_imm(r_t1, r_t0, 1))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, r_t1, 0))
    prog.emit(insn_fsel(r_sign_even, r_t2, r_t3, 1))

    prog.emit(insn_lop3_and_imm(r_t1, r_t0, 2))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, r_t1, 0))
    prog.emit(insn_fsel(r_sign_odd, r_t2, r_t3, 1))


@lru_cache(maxsize=8)
def build_block_split_gemv_bf16_cubin(m_unroll: int = 1) -> AssembledCubin:
    """Single-launch SM120 literal-SASS fused BlockSplit decode GEMV (M=1..4).

    Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1) (8 warps, 1 output row/warp).
    Dynamic SMEM: m_unroll * block_split_smem_row_bytes(k_total).
    Supports:
      - k_fp4 >= 0, k_fp4 % 64 == 0 (bulk NVFP4 + CUTLASS 128x4 swizzled scales)
      - k_fp8 >= 0, k_fp8 % 64 == 0 (mid FP8 E4M3 + per-row scale)
      - k_hp  >= 0, k_hp  % 8  == 0 (HP BF16)
      - k_total = k_fp4 + k_fp8 + k_hp <= 4096
      - optional BF16 bias (p_bias == 0 -> no bias)
    """
    if m_unroll not in (1, 2, 3, 4):
        raise ValueError(f"m_unroll must be 1..4, got {m_unroll}")

    prog = SasserProgram(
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

    # ---- Register Map ----
    # UR4 = dynamic smem base address, UR6:UR7 = global descriptor
    # R0 = tid, R1 = ctaid.x, R2 = warp_id (0..7), R3 = lane (0..31)
    # R4 = n_idx, R5 = n_out, R6 = k_fp4, R7 = k_fp8, R8 = k_hp, R9 = k_total
    # R10 = rad_sign_even (f32), R11 = rad_sign_odd (f32)
    # R12..R15 = FP32 main accumulators acc[0..3]
    # R16..R19 = FP32 fp8-tier accumulators acc8[0..3] (or scratch during Phase 0)
    # R20..R23 = 128-bit aligned scratch/load group 1
    # R24..R27 = 128-bit aligned scratch/load group 2
    # R28..R31 = 128-bit aligned scratch/load group 3
    # R32..R35 = 64-bit aligned address pairs (R32:R33, R34:R35)
    # R36..R39 = 64-bit aligned address pairs (R36:R37, R38:R39)
    # R40..R47 = scalar/loop temps
    # R48 = smem_row_bytes (((k_total + 63) & ~63) * 2), R49 = smem_row_cursor

    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_shf_r_u32(2, 0, 5))  # R2 = warp_id (0..7)
    prog.emit(insn_lop3_and_imm(3, 0, 0x1F))  # R3 = lane (0..31)
    prog.emit(insn_imad_imm(4, 1, BLOCK_SPLIT_WARPS_PER_CTA, 2))  # R4 = n_idx

    prog.emit(insn_ldc(5, prog.cbank_off("n_out")))
    prog.emit(insn_ldc(6, prog.cbank_off("k_fp4")))
    prog.emit(insn_ldc(7, prog.cbank_off("k_fp8")))
    prog.emit(insn_ldc(8, prog.cbank_off("k_hp")))
    prog.emit(insn_ldc(9, prog.cbank_off("k_total")))

    # R48 = smem_row_bytes = ((k_total + 63) & ~63) * 2 (128-byte aligned)
    prog.emit(insn_iadd_imm(48, 9, 63))
    prog.emit(insn_lop3_and_imm(48, 48, 0xFFFFFFC0))
    prog.emit(insn_imad_imm(48, 48, 2, RZ))

    # Compute dynamic SMEM base in UR4
    prog.emit(insn_s2ur(5, SpecialReg.CGA_CTA_ID))
    prog.emit(insn_umov_imm(4, SM120_RESERVED_SMEM_BYTES))
    prog.emit(insn_ulea(4, 5, 4, 0x18))  # UR4 = smem base

    # Precompute Rademacher signs for this lane
    _emit_extract_rad_signs(prog, 3, 10, 11, 40, 41, 42, 43)

    # =========================================================================
    # PHASE 0: Cooperative CTA prep of X[0..M-1] into SMEM BF16
    #   Each of 8 warps processes 64-element blocks: c0 = (warp_id + 8*iter) * 64.
    #   Notice ALL 8 warps participate even if n_idx >= n_out (safe for BAR.SYNC 0!).
    # =========================================================================
    prog.emit(insn_imad_imm(40, 2, 64, RZ))  # R40 = c0 = warp_id * 64
    prog.emit(insn_ldc(32, prog.cbank_off("p_perm"), width=MemWidth.B64))
    prog.emit(insn_ldc(34, prog.cbank_off("p_x"), width=MemWidth.B64))
    prog.emit(insn_imad_imm(41, 9, 2, RZ))  # R41 = x_row_bytes = k_total * 2

    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 40, 9))
    prog.emit(insn_bra("prep_done", pred=0))

    prog.label("prep_loop")
    # Load perm[c0 + lane*2] and perm[c0 + lane*2 + 1] (R20 = idx0, R21 = idx1)
    # Guard tail lanes when k_total % 64 != 0 (e.g. TP=2 down_proj k_total=1056).
    prog.emit(insn_imad_imm(42, 3, 2, 40))  # R42 = c0 + lane*2 (element index)
    prog.emit(insn_isetp_u32_reg(5, CmpOp.LT, 42, 9))  # P5 = lane pair in bounds
    prog.emit(insn_imad_wide_u32_imm(36, 42, 4, 32))  # R36:R37 = &perm[c0 + lane*2]
    prog.emit(insn_ldg_e(20, 36, 6, width=MemWidth.B64, pred=5))  # R20 = idx0, R21 = idx1

    # P2 = (c0 < k_fp4): whether this 64-elem block needs FWHT-64!
    # (k_fp4 is a multiple of 64, so P2 is 100% warp-uniform and all 32 lanes are in-bounds!)
    prog.emit(insn_isetp_u32_reg(2, CmpOp.LT, 40, 6))

    # Byte offset inside each SMEM row for this lane's pair: (c0 + lane*2) * 2
    prog.emit(insn_imad_imm(43, 42, 2, RZ))  # R43 = smem_col_bytes
    prog.emit(insn_lea_ur(44, 43, 4, 0))  # R44 = UR4 + smem_col_bytes (row 0)

    # Base X pointer for row m starts at R34:R35; SMEM cursor starts at R49 = R44
    prog.emit(insn_mov_reg(38, 34))
    prog.emit(insn_mov_reg(39, 35))
    prog.emit(insn_mov_reg(49, 44))
    for m in range(m_unroll):
        # Load x[m, idx0] and x[m, idx1] as BF16 -> FP32 (R22 = a, R23 = b)
        prog.emit(insn_imad_wide_u32_imm(36, 20, 2, 38))
        prog.emit(insn_ldg_e(22, 36, 6, width=MemWidth.U16, pred=5))
        prog.emit(insn_imad_wide_u32_imm(36, 21, 2, 38))
        prog.emit(insn_ldg_e(23, 36, 6, width=MemWidth.U16, pred=5))
        prog.emit(insn_prmt_imm(22, 22, 0x1044, RZ))
        prog.emit(insn_prmt_imm(23, 23, 0x1044, RZ))

        # Warp-uniform branch: apply Rademacher + FWHT-64 only for bulk [0..k_fp4)
        lbl_store = f"prep_store_m{m}"
        prog.emit(insn_bra(lbl_store, pred=2, neg=True))
        prog.emit(insn_fmul(22, 22, 10))
        prog.emit(insn_fmul(23, 23, 11))
        _emit_fwht64_warp_pair(prog, 22, 23, 3, 24, 25, 26, 27, 45)
        prog.label(lbl_store)

        # Pack (a, b) -> BF16x2 and store to SMEM[m, c0 + lane*2]
        prog.emit(insn_f2fp_bf16_pack(24, 23, 22))
        prog.emit(insn_sts_reg(49, 24, width=MemWidth.B32, offset=0, pred=5))
        if m + 1 < m_unroll:
            prog.emit(insn_imad_wide_u32_imm(38, 41, 1, 38))
            prog.emit(insn_iadd_reg(49, 49, 48))

    prog.emit(insn_iadd_imm(40, 40, BLOCK_SPLIT_WARPS_PER_CTA * 64))  # next 8 blocks of 64
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 40, 9))
    prog.emit(insn_bra("prep_loop", pred=0))

    prog.label("prep_done")
    prog.emit(insn_bar_sync(0))

    # Now warp-uniform OOB exit for N % 4 != 0 (safe AFTER BAR.SYNC 0!)
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 4, 5))
    prog.emit(insn_exit(pred=0))

    # Initialize FP32 accumulators R12..R15 (main) and R16..R19 (fp8 tier)
    accs = (12, 13, 14, 15)
    accs8 = (16, 17, 18, 19)
    for m in range(m_unroll):
        prog.emit(insn_mov_imm(accs[m], 0))
        prog.emit(insn_mov_imm(accs8[m], 0))

    # =========================================================================
    # PHASE 1: Bulk NVFP4 Tier (k_fp4 % 64 == 0)
    #   Main loop: 4 x blk64 = 256 weights/iter (32 lanes x LDG.E.B32 = 8 weights/lane)
    #   Tail loop: 1 x blk64 = 64 weights/iter  (32 lanes x LDG.E.U8  = 2 weights/lane)
    # =========================================================================
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 6, 0))
    prog.emit(insn_bra("tier_fp8", pred=0))

    # w_fp4 row base: R32:R33 = p_w_fp4 + n_idx * (k_fp4 >> 1)
    prog.emit(insn_shf_r_u32(40, 6, 1))  # R40 = k_fp4 // 2 (row bytes)
    prog.emit(insn_ldc(32, prog.cbank_off("p_w_fp4"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(32, 4, 40, 32))

    # w_fp4_sf row base (CUTLASS 128x4 swizzle):
    #   num_k_tiles = k_fp4 >> 6
    #   m_tile = n_idx >> 7; r_rem = n_idx & 127; r_sub = r_rem & 31; r_blk = r_rem >> 5
    #   row_sf_off = (m_tile * num_k_tiles) * 512 + r_sub * 16 + r_blk * 4
    #   For any blk64, offset = row_sf_off + blk64 * 512!
    prog.emit(insn_shf_r_u32(41, 6, 6))  # R41 = num_k_tiles = k_fp4 >> 6
    prog.emit(insn_shf_r_u32(42, 4, 7))  # R42 = m_tile
    prog.emit(insn_imad_reg(42, 42, 41, RZ))  # R42 = m_tile * num_k_tiles
    prog.emit(insn_imad_imm(42, 42, 512, RZ))
    prog.emit(insn_lop3_and_imm(43, 4, 31))  # R43 = r_sub
    prog.emit(insn_imad_imm(42, 43, 16, 42))
    prog.emit(insn_lop3_and_imm(43, 4, 127))
    prog.emit(insn_shf_r_u32(43, 43, 5))  # R43 = r_blk
    prog.emit(insn_imad_imm(42, 43, 4, 42))  # R42 = row_sf_off
    prog.emit(insn_ldc(34, prog.cbank_off("p_w_fp4_sf"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(34, 42, 1, 34))  # R34:R35 = p_w_fp4_sf_row

    # ---- Phase 1a: 4x-blk64 main loop (256 weights/iter, 8 weights/lane) ----
    # Lane l owns:
    #   blk_in_4 = l >> 3 (0..3) -> sf at R34:R35 + (blk + blk_in_4) * 512
    #   sb_in_blk = (l >> 1) & 3 (0..3) -> byte sb_in_blk of sf4!
    #   w_fp4 at R32:R33 + blk * 32 + l * 4 (LDG.E.B32 -> 8 E2M1 weights!)
    #   x_smem at UR4 + (blk * 64 + l * 8) * 2 (LDS.128 -> 8 BF16 acts!)
    prog.emit(insn_mov_imm(40, 0))  # R40 = blk (in units of blk64)
    prog.emit(insn_shf_r_u32(42, 3, 3))  # R42 = l >> 3 (0..3)
    prog.emit(insn_imad_wide_u32_imm(36, 42, 512, 34))  # R36:R37 = sf_cur_4x
    prog.emit(insn_imad_wide_u32_imm(38, 3, 4, 32))  # R38:R39 = w_cur_4x
    prog.emit(insn_imad_imm(43, 3, 16, RZ))  # R43 = l * 16 bytes in SMEM
    prog.emit(insn_lea_ur(44, 43, 4, 0))  # R44 = smem_cur_4x (row 0)

    # Precompute predicates for selecting byte sb = (l >> 1) & 3 from uint32 sf4:
    #   P3 = (sb >= 2) -> selects .H1 vs .H0 of F2FP.F16.E4M3
    #   P4 = (sb & 1) != 0 -> selects .H1_H1 vs .H0_H0 of HADD2.F32
    prog.emit(insn_shf_r_u32(45, 3, 1))
    prog.emit(insn_lop3_and_imm(45, 45, 3))  # R45 = sb (0..3)
    prog.emit(insn_isetp_u32_imm(3, CmpOp.GE, 45, 2))
    prog.emit(insn_lop3_and_imm(45, 45, 1))
    prog.emit(insn_isetp_u32_imm(4, CmpOp.NE, 45, 0))

    # Loop count for 4x main loop: num_4x = num_k_tiles & ~3
    prog.emit(insn_lop3_and_imm(46, 41, 0xFFFFFFFC))  # R46 = num_4x
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 46, 0))
    prog.emit(insn_bra("fp4_tail_setup", pred=0))

    prog.label("fp4_loop_4x")
    # Load 8 FP4 weights (R20) and 4-subblock scale word (R21)
    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.B32))
    prog.emit(insn_ldg_e(21, 36, 6, width=MemWidth.B32))

    # Extract this lane's UE4M3 scale -> FP32 in R47
    prog.emit(insn_f2fp_f16_e4m3(22, 21, hi_half=False))
    prog.emit(insn_f2fp_f16_e4m3(23, 21, hi_half=True))
    prog.emit(insn_fsel(22, 23, 22, 3))  # R22 = active FP16x2 pair
    prog.emit(insn_hadd2_f32_cvt(23, 22, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(47, 22, hi_half=True))
    prog.emit(insn_fsel(47, 47, 23, 4))  # R47 = exact FP32 scale for these 8 weights!

    # Unpack 8 E2M1 weights from R20 -> FP32 in R24..R31 (pre-scaled by R47!)
    # Byte 0 -> R24, R25; Byte 1 -> R26, R27; Byte 2 -> R28, R29; Byte 3 -> R30, R31
    prog.emit(insn_f2fp_f16_e2m1(22, 20))
    prog.emit(insn_hadd2_f32_cvt(24, 22, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(25, 22, hi_half=True))
    prog.emit(insn_fmul(24, 24, 47))
    prog.emit(insn_fmul(25, 25, 47))

    prog.emit(insn_shf_r_u32(21, 20, 8))
    prog.emit(insn_f2fp_f16_e2m1(22, 21))
    prog.emit(insn_hadd2_f32_cvt(26, 22, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(27, 22, hi_half=True))
    prog.emit(insn_fmul(26, 26, 47))
    prog.emit(insn_fmul(27, 27, 47))

    prog.emit(insn_shf_r_u32(21, 20, 16))
    prog.emit(insn_f2fp_f16_e2m1(22, 21))
    prog.emit(insn_hadd2_f32_cvt(28, 22, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(29, 22, hi_half=True))
    prog.emit(insn_fmul(28, 28, 47))
    prog.emit(insn_fmul(29, 29, 47))

    prog.emit(insn_shf_r_u32(21, 20, 24))
    prog.emit(insn_f2fp_f16_e2m1(22, 21))
    prog.emit(insn_hadd2_f32_cvt(30, 22, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(31, 22, hi_half=True))
    prog.emit(insn_fmul(30, 30, 47))
    prog.emit(insn_fmul(31, 31, 47))

    # Dot scaled 8 weights with SMEM X[m] for m = 0..m_unroll-1 (1 LDS.128 per m!)
    prog.emit(insn_mov_reg(49, 44))
    for m in range(m_unroll):
        prog.emit(insn_lds_reg(20, 49, width=MemWidth.B128, offset=0))
        for k in range(4):
            prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))
            prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))
            prog.emit(insn_ffma(accs[m], 42, 24 + 2 * k, accs[m]))
            prog.emit(insn_ffma(accs[m], 43, 24 + 2 * k + 1, accs[m]))
        if m + 1 < m_unroll:
            prog.emit(insn_iadd_reg(49, 49, 48))

    prog.emit(insn_iadd_imm(40, 40, 4))
    prog.emit(insn_iadd64_imm(38, 38, 128))  # 4 * 32 bytes of FP4 weights
    prog.emit(insn_iadd64_imm(36, 36, 2048))  # 4 * 512 bytes of swizzled scales
    prog.emit(insn_iadd_imm(44, 44, 512))  # 256 BF16 elems = 512 bytes in SMEM
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 40, 46))
    prog.emit(insn_bra("fp4_loop_4x", pred=0))

    # ---- Phase 1b: 1x-blk64 tail loop (0..3 remaining blocks, 2 weights/lane) ----
    prog.label("fp4_tail_setup")
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 40, 41))
    prog.emit(insn_bra("fp4_scale_global", pred=0))

    # Recompute cursors at blk = R40 for 1x-blk64 (each lane handles 2 elements)
    prog.emit(insn_imad_imm(42, 40, 32, 3))  # blk*32 + lane
    prog.emit(insn_imad_wide_u32_imm(38, 42, 1, 32))  # R38:R39 = &w_fp4[n, blk*32+lane]
    prog.emit(insn_imad_wide_u32_imm(36, 40, 512, 34))  # R36:R37 = &w_fp4_sf[n, blk]
    prog.emit(insn_imad_imm(43, 40, 128, RZ))  # blk * 64 * 2 bytes
    prog.emit(insn_imad_imm(43, 3, 4, 43))  # + lane * 2 * 2 bytes
    prog.emit(insn_lea_ur(44, 43, 4, 0))  # R44 = smem_cur_1x

    # Subblock in 1x-blk64: sb = lane >> 3 (0..3)
    prog.emit(insn_shf_r_u32(45, 3, 3))  # R45 = sb (0..3)
    prog.emit(insn_isetp_u32_imm(3, CmpOp.GE, 45, 2))
    prog.emit(insn_lop3_and_imm(45, 45, 1))
    prog.emit(insn_isetp_u32_imm(4, CmpOp.NE, 45, 0))

    prog.label("fp4_loop_1x")
    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.U8))
    prog.emit(insn_ldg_e(21, 36, 6, width=MemWidth.B32))

    prog.emit(insn_f2fp_f16_e4m3(22, 21, hi_half=False))
    prog.emit(insn_f2fp_f16_e4m3(23, 21, hi_half=True))
    prog.emit(insn_fsel(22, 23, 22, 3))
    prog.emit(insn_hadd2_f32_cvt(23, 22, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(47, 22, hi_half=True))
    prog.emit(insn_fsel(47, 47, 23, 4))  # R47 = FP32 scale

    prog.emit(insn_f2fp_f16_e2m1(22, 20))
    prog.emit(insn_hadd2_f32_cvt(24, 22, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(25, 22, hi_half=True))
    prog.emit(insn_fmul(24, 24, 47))
    prog.emit(insn_fmul(25, 25, 47))

    prog.emit(insn_mov_reg(49, 44))
    for m in range(m_unroll):
        prog.emit(insn_lds_reg(20, 49, width=MemWidth.B32, offset=0))
        prog.emit(insn_prmt_imm(42, 20, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 20, 0x3244, RZ))
        prog.emit(insn_ffma(accs[m], 42, 24, accs[m]))
        prog.emit(insn_ffma(accs[m], 43, 25, accs[m]))
        if m + 1 < m_unroll:
            prog.emit(insn_iadd_reg(49, 49, 48))

    prog.emit(insn_iadd_imm(40, 40, 1))
    prog.emit(insn_iadd64_imm(38, 38, 32))
    prog.emit(insn_iadd64_imm(36, 36, 512))
    prog.emit(insn_iadd_imm(44, 44, 128))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 40, 41))
    prog.emit(insn_bra("fp4_loop_1x", pred=0))

    # Apply global NVFP4 weight inverse scale: inv_s_wb = inv_gscale[0] * inv_gscale[1]
    prog.label("fp4_scale_global")
    prog.emit(insn_ldc(32, prog.cbank_off("p_w_fp4_inv_gscale"), width=MemWidth.B64))
    prog.emit(insn_ldg_e(20, 32, 6, width=MemWidth.B64))  # R20 = g0, R21 = g1
    prog.emit(insn_fmul(47, 20, 21))
    for m in range(m_unroll):
        prog.emit(insn_fmul(accs[m], accs[m], 47))

    # =========================================================================
    # PHASE 2: Mid FP8 Tier (k_fp8 % 64 == 0, E4M3 weights + per-row scale)
    #   Main loop: 128 elems/iter (32 lanes x LDG.E.B32 = 4 FP8 weights/lane)
    #   Tail:      64 elems (if k_fp8 & 64, 32 lanes x LDG.E.U16 = 2 FP8 weights/lane)
    # =========================================================================
    prog.label("tier_fp8")
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 7, 0))
    prog.emit(insn_bra("tier_hp", pred=0))

    # w_fp8 row base: R32:R33 = p_w_fp8 + n_idx * k_fp8
    prog.emit(insn_ldc(32, prog.cbank_off("p_w_fp8"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(32, 4, 7, 32))

    # Main 128-elem loop: R40 = j (0, 128, ...), R41 = k_fp8 & ~127
    prog.emit(insn_mov_imm(40, 0))
    prog.emit(insn_lop3_and_imm(41, 7, 0xFFFFFF80))
    prog.emit(insn_imad_wide_u32_imm(38, 3, 4, 32))  # R38:R39 = &w_fp8[n, lane*4]
    prog.emit(insn_imad_imm(43, 6, 2, RZ))  # k_fp4 * 2 bytes in SMEM
    prog.emit(insn_imad_imm(43, 3, 8, 43))  # + lane * 4 * 2 bytes
    prog.emit(insn_lea_ur(44, 43, 4, 0))

    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 41, 0))
    prog.emit(insn_bra("fp8_tail", pred=0))

    prog.label("fp8_loop_128")
    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.B32))
    prog.emit(insn_f2fp_f16_e4m3(22, 20, hi_half=False))
    prog.emit(insn_f2fp_f16_e4m3(23, 20, hi_half=True))
    prog.emit(insn_hadd2_f32_cvt(24, 22, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(25, 22, hi_half=True))
    prog.emit(insn_hadd2_f32_cvt(26, 23, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(27, 23, hi_half=True))

    prog.emit(insn_mov_reg(49, 44))
    for m in range(m_unroll):
        prog.emit(insn_lds_reg(20, 49, width=MemWidth.B64, offset=0))
        prog.emit(insn_prmt_imm(42, 20, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 20, 0x3244, RZ))
        prog.emit(insn_ffma(accs8[m], 42, 24, accs8[m]))
        prog.emit(insn_ffma(accs8[m], 43, 25, accs8[m]))
        prog.emit(insn_prmt_imm(42, 21, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 21, 0x3244, RZ))
        prog.emit(insn_ffma(accs8[m], 42, 26, accs8[m]))
        prog.emit(insn_ffma(accs8[m], 43, 27, accs8[m]))
        if m + 1 < m_unroll:
            prog.emit(insn_iadd_reg(49, 49, 48))

    prog.emit(insn_iadd_imm(40, 40, 128))
    prog.emit(insn_iadd64_imm(38, 38, 128))
    prog.emit(insn_iadd_imm(44, 44, 256))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 40, 41))
    prog.emit(insn_bra("fp8_loop_128", pred=0))

    # Optional general FP8 tail (0 < k_fp8 - j < 128, any multiple of 16; handles TP-sharded row-parallel!)
    prog.label("fp8_tail")
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 40, 7))
    prog.emit(insn_bra("fp8_scale_row", pred=0))

    prog.emit(insn_imad_imm(42, 3, 4, 40))  # R42 = j + lane*4
    prog.emit(insn_bssy("fp8_tail_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 42, 7))
    prog.emit(insn_bra("fp8_tail_done", pred=0))

    prog.emit(insn_imad_wide_u32_imm(38, 42, 1, 32))
    prog.emit(insn_iadd_reg(43, 6, 42))  # k_fp4 + j + lane*4
    prog.emit(insn_imad_imm(43, 43, 2, RZ))
    prog.emit(insn_lea_ur(44, 43, 4, 0))

    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.B32))
    prog.emit(insn_f2fp_f16_e4m3(22, 20, hi_half=False))
    prog.emit(insn_f2fp_f16_e4m3(23, 20, hi_half=True))
    prog.emit(insn_hadd2_f32_cvt(24, 22, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(25, 22, hi_half=True))
    prog.emit(insn_hadd2_f32_cvt(26, 23, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(27, 23, hi_half=True))

    prog.emit(insn_mov_reg(49, 44))
    for m in range(m_unroll):
        prog.emit(insn_lds_reg(20, 49, width=MemWidth.B64, offset=0))
        prog.emit(insn_prmt_imm(42, 20, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 20, 0x3244, RZ))
        prog.emit(insn_ffma(accs8[m], 42, 24, accs8[m]))
        prog.emit(insn_ffma(accs8[m], 43, 25, accs8[m]))
        prog.emit(insn_prmt_imm(42, 21, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 21, 0x3244, RZ))
        prog.emit(insn_ffma(accs8[m], 42, 26, accs8[m]))
        prog.emit(insn_ffma(accs8[m], 43, 27, accs8[m]))
        if m + 1 < m_unroll:
            prog.emit(insn_iadd_reg(49, 49, 48))

    prog.label("fp8_tail_done")
    prog.emit(insn_bsync())
    prog.label("fp8_tail_reconv")

    # Scale FP8 partial dot by per-row w_fp8_scale[n_idx] and fold into accs[m]
    prog.label("fp8_scale_row")
    prog.emit(insn_ldc(32, prog.cbank_off("p_w_fp8_scale"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(32, 4, 4, 32))
    prog.emit(insn_ldg_e(47, 32, 6, width=MemWidth.B32))
    for m in range(m_unroll):
        prog.emit(insn_ffma(accs[m], accs8[m], 47, accs[m]))

    # =========================================================================
    # PHASE 3: HP BF16 Tier (k_hp % 8 == 0; typically 0 or 128)
    #   Loop: 256 elems/iter (32 lanes x LDG.E.128 = 8 BF16/lane) with BSSY tail
    # =========================================================================
    prog.label("tier_hp")
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 8, 0))
    prog.emit(insn_bra("reduce_store", pred=0))

    prog.emit(insn_shf_r_u32(41, 8, 3))  # R41 = hp_vecs = k_hp // 8
    prog.emit(insn_imad_imm(42, 8, 2, RZ))  # R42 = hp_row_bytes = k_hp * 2
    prog.emit(insn_ldc(32, prog.cbank_off("p_w_hp"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(32, 4, 42, 32))
    prog.emit(insn_imad_wide_u32_imm(32, 3, 16, 32))  # R32:R33 = &w_hp[n, lane*8]

    prog.emit(insn_iadd_reg(43, 6, 7))  # k_fp4 + k_fp8
    prog.emit(insn_imad_imm(43, 43, 2, RZ))  # * 2 bytes
    prog.emit(insn_imad_imm(43, 3, 16, 43))  # + lane * 16 bytes
    prog.emit(insn_lea_ur(44, 43, 4, 0))

    prog.emit(insn_mov_reg(40, 3))  # R40 = vec = lane
    prog.emit(insn_bssy("hp_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 40, 41))
    prog.emit(insn_bra("hp_done", pred=0))

    prog.label("hp_loop")
    prog.emit(insn_ldg_e(24, 32, 6, width=MemWidth.B128))  # W_hp[8] in R24..R27
    prog.emit(insn_mov_reg(49, 44))
    for m in range(m_unroll):
        prog.emit(insn_lds_reg(20, 49, width=MemWidth.B128, offset=0))
        for k in range(4):
            prog.emit(insn_prmt_imm(28, 24 + k, 0x1044, RZ))
            prog.emit(insn_prmt_imm(29, 24 + k, 0x3244, RZ))
            prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))
            prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))
            prog.emit(insn_ffma(accs[m], 42, 28, accs[m]))
            prog.emit(insn_ffma(accs[m], 43, 29, accs[m]))
        if m + 1 < m_unroll:
            prog.emit(insn_iadd_reg(49, 49, 48))

    prog.emit(insn_iadd64_imm(32, 32, 512))
    prog.emit(insn_iadd_imm(44, 44, 512))
    prog.emit(insn_iadd_imm(40, 40, 32))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 40, 41))
    prog.emit(insn_bra("hp_loop", pred=0))

    prog.label("hp_done")
    prog.emit(insn_bsync())
    prog.label("hp_reconv")

    # =========================================================================
    # PHASE 4: Warp Reduce + Optional Bias + BF16 Store
    # =========================================================================
    prog.label("reduce_store")
    for m in range(m_unroll):
        _emit_warp_reduce_sum(prog, accs[m], 42)

    prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, 3, 0))
    prog.emit(insn_exit(pred=1))

    # Optional bias (lane 0 only)
    prog.emit(insn_ldc(40, prog.cbank_off("has_bias")))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 40, 0))
    prog.emit(insn_bra("store_y", pred=0))

    prog.emit(insn_ldc(32, prog.cbank_off("p_bias"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(32, 4, 2, 32))
    prog.emit(insn_ldg_e(42, 32, 6, width=MemWidth.U16))
    prog.emit(insn_prmt_imm(42, 42, 0x1044, RZ))
    for m in range(m_unroll):
        prog.emit(insn_fadd(accs[m], accs[m], 42))

    prog.label("store_y")
    prog.emit(insn_ldc(32, prog.cbank_off("p_y"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(32, 4, 2, 32))  # &Y[0, n_idx]
    for m in range(m_unroll):
        prog.emit(insn_f2fp_bf16_pack(42, RZ, accs[m]))
        prog.emit(insn_stg_e(32, 42, 6, width=MemWidth.U16))
        if m + 1 < m_unroll:
            prog.emit(insn_imad_wide_u32_imm(32, 5, 2, 32))  # += N * 2 bytes

    prog.emit(insn_exit())
    return prog.assemble()


BLOCK_SPLIT_K_TILE = 256
BLOCK_SPLIT_TILED_WARPS = BLOCK_SPLIT_K_TILE // 64
BLOCK_SPLIT_TILED_ROWS = (1, 2, 4, 8)


def _emit_tiled_stage(prog: SasserProgram, m_tile: int, tier: str) -> None:
    """Stage four 64-element blocks, with one warp assigned to each block."""
    prog.emit(insn_imad_imm(40, 2, 64, RZ))  # Local column of this warp's block
    prog.emit(insn_imad_imm(40, 3, 2, 40))
    prog.emit(insn_iadd_reg(41, 40, 8))  # Column relative to this tier
    prog.emit(insn_isetp_u32_reg(5, CmpOp.LT, 41, 7))
    if tier == "hp":
        prog.emit(insn_iadd_imm(42, 41, 1))
        prog.emit(insn_isetp_u32_reg(6, CmpOp.LT, 42, 7))
    prog.emit(insn_iadd_reg(41, 41, 9))  # Column in the full permutation
    prog.emit(insn_imad_wide_u32_imm(32, 41, 4, 50))
    if tier == "hp":
        prog.emit(insn_ldg_e(20, 32, 6, width=MemWidth.B32, pred=5))
        prog.emit(insn_ldg_e(21, 32, 6, width=MemWidth.B32, offset=4, pred=6))
    else:
        prog.emit(insn_ldg_e(20, 32, 6, width=MemWidth.B64, pred=5))
    prog.emit(insn_imad_imm(44, 40, 2, RZ))
    prog.emit(insn_lea_ur(44, 44, 4, 0))
    prog.emit(insn_mov_reg(34, 52))
    prog.emit(insn_mov_reg(35, 53))
    for row in range(m_tile):
        # A valid FP4 pair always belongs to a full warp.
        prog.emit(insn_mov_imm(22, 0))
        prog.emit(insn_mov_imm(23, 0))
        prog.emit(insn_imad_wide_u32_imm(32, 20, 2, 34))
        prog.emit(insn_ldg_e(22, 32, 6, width=MemWidth.U16, pred=5))
        prog.emit(insn_imad_wide_u32_imm(32, 21, 2, 34))
        prog.emit(
            insn_ldg_e(23, 32, 6, width=MemWidth.U16, pred=6 if tier == "hp" else 5)
        )
        prog.emit(insn_prmt_imm(22, 22, 0x1044, RZ))
        prog.emit(insn_prmt_imm(23, 23, 0x1044, RZ))
        if tier == "fp4":
            prog.emit(insn_fmul(22, 22, 10))
            prog.emit(insn_fmul(23, 23, 11))
            _emit_fwht64_warp_pair(prog, 22, 23, 3, 24, 25, 26, 27, 45)
        prog.emit(insn_f2fp_bf16_pack(24, 23, 22))
        prog.emit(insn_sts_reg(44, 24, width=MemWidth.B32, offset=row * 512))
        if row + 1 < m_tile:
            # Reuse the last valid activation for rows that never store output.
            prog.emit(insn_iadd_imm(41, 55, row + 1))
            prog.emit(insn_isetp_u32_reg(1, CmpOp.LT, 41, 56))
            prog.emit(insn_imad_wide_u32_imm(34, 54, 1, 34, pred=1))


def _emit_tiled_dot(
    prog: SasserProgram, m_tile: int, tier: str, elems: int, offset: int
) -> None:
    """Load and decode a vector per lane, then reuse it across the row tile."""
    label = f"{tier}_{elems}x_{offset}"
    prog.emit(insn_imad_imm(40, 3, elems, RZ))
    if offset:
        prog.emit(insn_iadd_imm(40, 40, offset))
    prog.emit(insn_iadd_reg(41, 8, 40))
    prog.emit(insn_bssy(f"{label}_joined"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 4, 5))
    prog.emit(insn_bra(f"{label}_done", pred=0))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 41, 7))
    prog.emit(insn_bra(f"{label}_done", pred=0))
    if tier == "fp4":
        prog.emit(insn_shf_r_u32(42, 41, 1))
        prog.emit(insn_imad_wide_u32_imm(32, 42, 1, 60))
        prog.emit(insn_ldg_e(20, 32, 6, width=MemWidth.B32))
        prog.emit(insn_shf_r_u32(42, 41, 6))
        prog.emit(insn_imad_wide_u32_imm(32, 42, 512, 62))
        prog.emit(insn_shf_r_u32(42, 41, 4))
        prog.emit(insn_lop3_and_imm(42, 42, 3))
        prog.emit(insn_imad_wide_u32_imm(32, 42, 1, 32))
        prog.emit(insn_ldg_e(21, 32, 6, width=MemWidth.U8))
        prog.emit(insn_f2fp_f16_e4m3(22, 21))
        prog.emit(insn_hadd2_f32_cvt(47, 22))
        for pair in range(4):
            src = 20
            if pair:
                prog.emit(insn_shf_r_u32(21, 20, pair * 8))
                src = 21
            prog.emit(insn_f2fp_f16_e2m1(22, src))
            for half in range(2):
                w = 24 + pair * 2 + half
                prog.emit(insn_hadd2_f32_cvt(w, 22, hi_half=bool(half)))
                prog.emit(insn_fmul(w, w, 47))
    elif tier == "fp8":
        prog.emit(insn_imad_wide_u32_imm(32, 41, 1, 60))
        prog.emit(insn_ldg_e(20, 32, 6, width=MemWidth.B32))
        for pair in range(2):
            prog.emit(insn_f2fp_f16_e4m3(22, 20, hi_half=bool(pair)))
            prog.emit(insn_hadd2_f32_cvt(24 + 2 * pair, 22))
            prog.emit(insn_hadd2_f32_cvt(25 + 2 * pair, 22, hi_half=True))
    elif elems == 8:
        prog.emit(insn_imad_wide_u32_imm(32, 41, 2, 60))
        prog.emit(insn_ldg_e(20, 32, 6, width=MemWidth.B128))
        for pair in range(4):
            prog.emit(insn_prmt_imm(24 + 2 * pair, 20 + pair, 0x1044, RZ))
            prog.emit(insn_prmt_imm(25 + 2 * pair, 20 + pair, 0x3244, RZ))
    else:
        prog.emit(insn_imad_wide_u32_imm(32, 41, 2, 60))
        prog.emit(insn_ldg_e(20, 32, 6, width=MemWidth.U16))
        prog.emit(insn_iadd_imm(42, 41, 1))
        prog.emit(insn_isetp_u32_reg(5, CmpOp.LT, 42, 7))
        prog.emit(insn_mov_imm(21, 0))
        prog.emit(insn_ldg_e(21, 32, 6, width=MemWidth.U16, offset=2, pred=5))
        prog.emit(insn_prmt_imm(24, 20, 0x1044, RZ))
        prog.emit(insn_prmt_imm(25, 21, 0x1044, RZ))

    prog.emit(insn_imad_imm(44, 40, 2, RZ))
    prog.emit(insn_lea_ur(44, 44, 4, 0))
    load_width = {2: MemWidth.B32, 4: MemWidth.B64, 8: MemWidth.B128}[elems]
    for row in range(m_tile):
        acc = (12 if tier == "hp" else 64) + row
        prog.emit(
            insn_lds_reg(
                20,
                44,
                width=load_width,
                offset=row * 512,
            )
        )
        for pair in range(elems // 2):
            prog.emit(insn_prmt_imm(42, 20 + pair, 0x1044, RZ))
            prog.emit(insn_prmt_imm(43, 20 + pair, 0x3244, RZ))
            prog.emit(insn_ffma(acc, 42, 24 + pair * 2, acc))
            prog.emit(insn_ffma(acc, 43, 25 + pair * 2, acc))
    prog.label(f"{label}_done")
    prog.emit(insn_bsync())
    prog.label(f"{label}_joined")


@lru_cache(maxsize=16)
def build_block_split_tiled_sass_cubin(
    m_tile: int = 8, softcap: float = 0.0
) -> AssembledCubin:
    """Emit a 256-column SMEM tile and reuse each weight across up to eight rows.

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
    prog = SasserProgram(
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
    # R2..R11: warp/lane, output, dimensions, tile cursor, signs.
    # R12..R19: accumulated result. R64..R71: current low-precision tier.
    # R50..R63: persistent pointers, row stride/extent, and current weight base.
    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_shf_r_u32(2, 0, 5))
    prog.emit(insn_lop3_and_imm(3, 0, 31))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_imad_imm(4, 1, BLOCK_SPLIT_TILED_WARPS, 2))
    prog.emit(insn_ldc(5, prog.cbank_off("n_out")))
    prog.emit(insn_mov_imm(9, 0))
    prog.emit(insn_ldc(50, prog.cbank_off("p_perm"), width=MemWidth.B64))
    prog.emit(insn_ldc(52, prog.cbank_off("p_x"), width=MemWidth.B64))
    prog.emit(insn_ldc(54, prog.cbank_off("k_total")))
    prog.emit(insn_imad_imm(54, 54, 2, RZ))
    prog.emit(insn_s2r(55, SpecialReg.CTAID_Y))
    prog.emit(insn_imad_imm(55, 55, m_tile, RZ))
    prog.emit(insn_ldc(56, prog.cbank_off("m")))
    prog.emit(insn_imad_wide_u32_reg(52, 55, 54, 52))
    prog.emit(insn_s2ur(5, SpecialReg.CGA_CTA_ID))
    prog.emit(insn_umov_imm(4, SM120_RESERVED_SMEM_BYTES))
    prog.emit(insn_ulea(4, 5, 4, 0x18))
    for row in range(m_tile):
        prog.emit(insn_mov_imm(12 + row, 0))

    for tier, elems in (("fp4", 8), ("fp8", 4), ("hp", 8)):
        prog.emit(insn_ldc(7, prog.cbank_off(f"k_{tier}")))
        prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 7, 0))
        prog.emit(insn_bra(f"{tier}_end", pred=0))
        prog.emit(insn_ldc(60, prog.cbank_off(f"p_w_{tier}"), width=MemWidth.B64))
        if tier == "fp4":
            prog.emit(insn_shf_r_u32(40, 7, 1))
            prog.emit(insn_imad_wide_u32_reg(60, 4, 40, 60))
            # CUTLASS 128x4 scale swizzle: one 512-byte tile per 64 columns.
            prog.emit(insn_shf_r_u32(41, 4, 7))
            prog.emit(insn_imad_imm(41, 41, 8, RZ))
            prog.emit(insn_ldc(62, prog.cbank_off("p_w_fp4_sf"), width=MemWidth.B64))
            prog.emit(insn_imad_wide_u32_reg(62, 41, 7, 62))
            prog.emit(insn_lop3_and_imm(42, 4, 31))
            prog.emit(insn_imad_imm(41, 42, 16, RZ))
            prog.emit(insn_lop3_and_imm(42, 4, 127))
            prog.emit(insn_shf_r_u32(42, 42, 5))
            prog.emit(insn_imad_imm(41, 42, 4, 41))
            prog.emit(insn_imad_wide_u32_imm(62, 41, 1, 62))
            _emit_extract_rad_signs(prog, 3, 10, 11, 40, 41, 42, 43)
        else:
            prog.emit(insn_imad_imm(40, 7, 2 if tier == "hp" else 1, RZ))
            prog.emit(insn_imad_wide_u32_reg(60, 4, 40, 60))
        if tier != "hp":
            for row in range(m_tile):
                prog.emit(insn_mov_imm(64 + row, 0))

        prog.emit(insn_mov_imm(8, 0))
        prog.label(f"{tier}_tile")
        _emit_tiled_stage(prog, m_tile, tier)
        prog.emit(insn_bar_sync(0))
        if tier == "hp":
            prog.emit(insn_lop3_and_imm(40, 7, 7))
            prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 40, 0))
            prog.emit(insn_bra("hp_unaligned_dot", pred=0))
        for offset in range(0, BLOCK_SPLIT_K_TILE, elems * 32):
            _emit_tiled_dot(prog, m_tile, tier, elems, offset)
        if tier == "hp":
            prog.emit(insn_bra("hp_tile_barrier"))
            prog.label("hp_unaligned_dot")
            for offset in range(0, BLOCK_SPLIT_K_TILE, 64):
                _emit_tiled_dot(prog, m_tile, tier, 2, offset)
            prog.label("hp_tile_barrier")
        prog.emit(insn_bar_sync(0))
        prog.emit(insn_iadd_imm(8, 8, BLOCK_SPLIT_K_TILE))
        prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 8, 7))
        prog.emit(insn_bra(f"{tier}_tile", pred=0))

        if tier != "hp":
            prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 4, 5))
            prog.emit(insn_bra(f"{tier}_end", pred=0))
            if tier == "fp4":
                prog.emit(
                    insn_ldc(
                        32, prog.cbank_off("p_w_fp4_inv_gscale"), width=MemWidth.B64
                    )
                )
                prog.emit(insn_ldg_e(20, 32, 6, width=MemWidth.B64))
                prog.emit(insn_fmul(47, 20, 21))
            else:
                prog.emit(
                    insn_ldc(32, prog.cbank_off("p_w_fp8_scale"), width=MemWidth.B64)
                )
                prog.emit(insn_imad_wide_u32_imm(32, 4, 4, 32))
                prog.emit(insn_ldg_e(47, 32, 6, width=MemWidth.B32))
            for row in range(m_tile):
                prog.emit(insn_ffma(12 + row, 64 + row, 47, 12 + row))
        prog.label(f"{tier}_end")
        prog.emit(insn_iadd_reg(9, 9, 7))

    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 4, 5))
    prog.emit(insn_exit(pred=0))
    for row in range(m_tile):
        _emit_warp_reduce_sum(prog, 12 + row, 42)
    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 3, 0))
    prog.emit(insn_exit(pred=0))
    prog.emit(insn_mov_imm(43, 0))
    prog.emit(insn_ldc(40, prog.cbank_off("has_bias")))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 40, 0))
    prog.emit(insn_bra("output", pred=0))
    prog.emit(insn_ldc(32, prog.cbank_off("p_bias"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(32, 4, 2, 32))
    prog.emit(insn_ldg_e(43, 32, 6, width=MemWidth.U16))
    prog.emit(insn_prmt_imm(43, 43, 0x1044, RZ))
    prog.label("output")
    if capped:
        prog.emit(insn_ldc(46, prog.cbank_off("inv_softcap")))
        prog.emit(insn_ldc(47, prog.cbank_off("softcap")))
    prog.emit(insn_ldc(32, prog.cbank_off("p_y"), width=MemWidth.B64))
    prog.emit(insn_imad_imm(40, 5, 2, RZ))
    prog.emit(insn_imad_wide_u32_reg(32, 55, 40, 32))
    prog.emit(insn_imad_wide_u32_imm(32, 4, 2, 32))
    for row in range(m_tile):
        acc = 12 + row
        prog.emit(insn_fadd(acc, acc, 43))
        if capped:
            prog.emit(insn_fmul(acc, acc, 46))
            prog.emit(insn_mufu_tanh(acc, acc))
            prog.emit(insn_fmul(acc, acc, 47))
        prog.emit(insn_iadd_imm(41, 55, row))
        prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 41, 56))
        prog.emit(insn_f2fp_bf16_pack(42, RZ, acc))
        prog.emit(insn_stg_e(32, 42, 6, width=MemWidth.U16, pred=0))
        if row + 1 < m_tile:
            prog.emit(insn_imad_wide_u32_imm(32, 5, 2, 32))

    prog.emit(insn_exit())
    return prog.assemble()


__all__ = [
    "BLOCK_SPLIT_SASS_MAX_K",
    "BLOCK_SPLIT_THREADS_PER_CTA",
    "BLOCK_SPLIT_WARPS_PER_CTA",
    "block_split_smem_row_bytes",
    "build_block_split_gemv_bf16_cubin",
    "build_block_split_tiled_sass_cubin",
]
