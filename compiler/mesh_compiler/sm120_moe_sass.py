# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage 2 SM120 Literal-SASS Fused MoE NVFP4 Decode Kernels (FC1+GeGLU & FC2+Reduce).

Collapses the 12-kernel FLASHINFER_CUTLASS NVFP4 MoE decode pipeline
(scaled_fp4_quant + shuffle_rows + mm_data + zero_() + grouped_gemm1 + gelu_quant +
grouped_gemm2 + finalize_reduce) into TWO pure-Python emitted SM120 ELF64 cubins:

  1. ``sass_moe_nvfp4_fc1_geglu``:
     - Grid: ``(ceil(I / 8), topk, M)``, Block: ``(256, 1, 1)`` (8 warps/CTA).
     - Dynamic SMEM: ``align64(H) * 2`` bytes (e.g. 5,632 B for Gemma-4 H=2816).
     - Immediately exits on remote experts (EP filtering via ``local_e = global_e - ep_start``).
     - Cooperatively caches ``X[m, 0..H-1]`` BF16 in SMEM once per CTA.
     - Each warp computes BOTH ``up[i]`` (``w13`` row ``i``) and ``gate[i]``
       (``w13`` row ``i + I``, matching FlashInfer's ``reorder_w1w3_to_w3w1`` layout)
       in a single pass over SMEM ``X[m]``, reading CUTLASS 128x4 swizzled
       ``w13_scale`` directly with native Blackwell ``F2FP.F16.E2M1`` / ``E4M3``.
     - Applies exact ``gelu_tanh(gate) * up`` via native SM120 ``MUFU.TANH`` and
       stores BF16 ``inter[m, k, i]`` (11 KiB at M=1, L1/L2 resident).

  2. ``sass_moe_nvfp4_fc2_reduce``:
     - Grid: ``(ceil(H / 8), M, 1)``, Block: ``(256, 1, 1)`` (8 warps/CTA).
     - Dynamic SMEM: ``align64(I) * 2`` bytes (e.g. 1,408 B for Gemma-4 I=704).
     - Loops ``k = 0..topk-1``, skipping remote experts, caching ``inter[m, k]``
       in SMEM, dotting ``w2[local_e, h, 0..I-1]`` with CUTLASS 128x4 swizzled
       ``w2_scale``, scaling by ``g2_alphas[e] * a2_gscale[e] * topk_weights[m, k]``,
       and accumulating directly in FP32 registers before a single BF16 store
       to ``output[m, h]`` (zero ``zero_()``, zero atomics).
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

MOE_SASS_WARPS_PER_CTA = 8
MOE_SASS_THREADS_PER_CTA = MOE_SASS_WARPS_PER_CTA * 32  # 256 threads/CTA
MOE_SASS_MAX_DIM = 4096

_F32_HALF = struct.unpack("<I", struct.pack("<f", 0.5))[0]
_F32_ONE = struct.unpack("<I", struct.pack("<f", 1.0))[0]
_F32_GELU_C0 = struct.unpack("<I", struct.pack("<f", 0.044715))[0]
_F32_GELU_C1 = struct.unpack("<I", struct.pack("<f", 0.7978845608028654))[0]


def moe_sass_smem_bytes(dim: int) -> int:
    """Dynamic SMEM bytes for caching a single BF16 activation vector of length dim."""
    return ((dim + 63) // 64) * 128


def _emit_warp_reduce_sum(prog: SasserProgram, r_acc: int, r_tmp: int) -> None:
    for mask in (16, 8, 4, 2, 1):
        prog.emit(insn_shfl_bfly(r_tmp, r_acc, mask))
        prog.emit(insn_fadd(r_acc, r_acc, r_tmp))


def _emit_cutlass_sf_row_offset(
    prog: SasserProgram,
    r_row: int,
    r_num_k_tiles: int,
    r_out: int,
    r_tmp: int,
) -> None:
    """Compute CUTLASS 128x4 swizzled scale byte offset for row r_row (blk=0).

    row_sf_off = (m_tile * num_k_tiles) * 512 + r_sub * 16 + r_blk * 4
    where m_tile = row >> 7, r_sub = row & 31, r_blk = (row & 127) >> 5.
    """
    prog.emit(insn_shf_r_u32(r_out, r_row, 7))
    prog.emit(insn_imad_reg(r_out, r_out, r_num_k_tiles, RZ))
    prog.emit(insn_imad_imm(r_out, r_out, 512, RZ))
    prog.emit(insn_lop3_and_imm(r_tmp, r_row, 31))
    prog.emit(insn_imad_imm(r_out, r_tmp, 16, r_out))
    prog.emit(insn_lop3_and_imm(r_tmp, r_row, 127))
    prog.emit(insn_shf_r_u32(r_tmp, r_tmp, 5))
    prog.emit(insn_imad_imm(r_out, r_tmp, 4, r_out))


def _emit_unpack_fp4_8_scaled_and_dot(
    prog: SasserProgram,
    r_w_word: int,
    r_sf_word: int,
    r_x_base: int,  # 4 consecutive regs holding 8 BF16s from LDS.128
    r_acc: int,
    r_t0: int,
    r_t1: int,
    r_scale: int,
    r_w0: int,  # scratch 8 regs for unpacked weights? No, unpack 2 at a time -> 4 regs!
    r_w1: int,
    r_x0: int,
    r_x1: int,
    p_hi_h: int,
    p_hi_b: int,
) -> None:
    """Decode 1 UE4M3 scale + 8 E2M1 weights and dot with 8 BF16s in r_x_base..+3."""
    # Extract this lane's UE4M3 scale -> FP32 in r_scale
    prog.emit(insn_f2fp_f16_e4m3(r_t0, r_sf_word, hi_half=False))
    prog.emit(insn_f2fp_f16_e4m3(r_t1, r_sf_word, hi_half=True))
    prog.emit(insn_fsel(r_t0, r_t1, r_t0, p_hi_h))
    prog.emit(insn_hadd2_f32_cvt(r_t1, r_t0, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(r_scale, r_t0, hi_half=True))
    prog.emit(insn_fsel(r_scale, r_scale, r_t1, p_hi_b))

    # Accumulate 8 E2M1 * X into a local sub-dot? Even faster: scale each pair or
    # accumulate unscaled 8-elem dot into r_t1 and do ONE FFMA(acc, subdot, scale, acc)!
    # WAIT: all 8 E2M1 weights in this lane share the EXACT SAME subblock scale r_scale!
    # Accumulating into r_t1 first saves 7 FMULs per 8 weights!
    prog.emit(insn_mov_imm(r_t1, 0))
    for byte_idx in range(4):
        if byte_idx == 0:
            prog.emit(insn_f2fp_f16_e2m1(r_t0, r_w_word))
        else:
            prog.emit(insn_shf_r_u32(r_w0, r_w_word, byte_idx * 8))
            prog.emit(insn_f2fp_f16_e2m1(r_t0, r_w0))
        prog.emit(insn_hadd2_f32_cvt(r_w0, r_t0, hi_half=False))
        prog.emit(insn_hadd2_f32_cvt(r_w1, r_t0, hi_half=True))
        prog.emit(insn_prmt_imm(r_x0, r_x_base + byte_idx, 0x1044, RZ))
        prog.emit(insn_prmt_imm(r_x1, r_x_base + byte_idx, 0x3244, RZ))
        prog.emit(insn_ffma(r_t1, r_x0, r_w0, r_t1))
        prog.emit(insn_ffma(r_t1, r_x1, r_w1, r_t1))
    prog.emit(insn_ffma(r_acc, r_t1, r_scale, r_acc))


@lru_cache(maxsize=2)
def build_moe_nvfp4_fc1_geglu_cubin() -> AssembledCubin:
    """Fused SM120 literal-SASS MoE NVFP4 FC1 (up+gate) + MUFU.TANH GeGLU.

    Grid: (ceil(I / 8), topk, M), Block: (256, 1, 1) (8 warps/CTA).
    Dynamic SMEM: moe_sass_smem_bytes(H).
    Assumes FlashInfer w13 layout: rows [0..I-1] = up (w3), rows [I..2*I-1] = gate (w1).
    Requires H % 64 == 0, H <= 4096, I % 8 == 0 (I % 64 == 0 for FC2).
    """
    prog = SasserProgram(
        name="sass_moe_nvfp4_fc1_geglu",
        params=[
            KernelParam("p_x", "u64"),
            KernelParam("p_topk_ids", "u64"),
            KernelParam("p_w13", "u64"),
            KernelParam("p_w13_sf", "u64"),
            KernelParam("p_g1_alphas", "u64"),
            KernelParam("p_a1_gscale", "u64"),
            KernelParam("p_inter", "u64"),
            KernelParam("h_dim", "u32"),
            KernelParam("i_dim", "u32"),
            KernelParam("topk", "u32"),
            KernelParam("ep_start", "u32"),
            KernelParam("num_local_experts", "u32"),
            KernelParam("w13_sf_expert_stride", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(MOE_SASS_THREADS_PER_CTA, 1, 1),
    )

    # Register Map:
    # UR4 = dynamic smem base, UR6:UR7 = global descriptor
    # R0 = tid, R1 = ctaid.x, R2 = warp_id, R3 = lane
    # R4 = i_idx, R5 = h_dim, R6 = i_dim, R7 = topk
    # R8 = slot (m * topk + k), R9 = local_e, R10 = m_idx, R11 = num_k_tiles (h_dim >> 6)
    # R12 = acc_up, R13 = acc_gate
    # R16..R19 = X SMEM LDS.128 (8 BF16s)
    # R20..R23 = w_up, sf_up, w_gate, sf_gate
    # R24..R27 = 64-bit w_up_cur (R24:R25), sf_up_cur (R26:R27)
    # R28..R31 = 64-bit w_gate_cur (R28:R29), sf_gate_cur (R30:R31)
    # R32..R35 = 64-bit w13_e_base (R32:R33), sf_e_base (R34:R35)
    # R36..R39 = 64-bit temps (R36:R37, R38:R39)
    # R40..R51 = loop counters, smem cursor, unpack temps

    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_s2r(40, SpecialReg.CTAID_Y))  # k_slot
    prog.emit(insn_s2r(10, SpecialReg.CTAID_Z))  # m_idx

    prog.emit(insn_ldc(7, prog.cbank_off("topk")))
    prog.emit(insn_imad_reg(8, 10, 7, 40))  # R8 = slot = m_idx * topk + k_slot

    # CTA-uniform EP filter: exit immediately on remote experts!
    prog.emit(insn_ldc(36, prog.cbank_off("p_topk_ids"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(36, 8, 4, 36))
    prog.emit(insn_ldg_e(9, 36, 6, width=MemWidth.B32))  # R9 = global_e
    prog.emit(insn_ldc(41, prog.cbank_off("ep_start")))
    prog.emit(insn_iadd_reg(9, 9, 41, neg_b=True))  # R9 = local_e = global_e - ep_start
    prog.emit(insn_ldc(42, prog.cbank_off("num_local_experts")))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 9, 42))  # unsigned GE catches negative too!
    prog.emit(insn_exit(pred=0))

    prog.emit(insn_shf_r_u32(2, 0, 5))  # R2 = warp_id (0..7)
    prog.emit(insn_lop3_and_imm(3, 0, 0x1F))  # R3 = lane (0..31)
    prog.emit(insn_imad_imm(4, 1, MOE_SASS_WARPS_PER_CTA, 2))  # R4 = i_idx
    prog.emit(insn_ldc(5, prog.cbank_off("h_dim")))
    prog.emit(insn_ldc(6, prog.cbank_off("i_dim")))

    # Compute dynamic SMEM base in UR4
    prog.emit(insn_s2ur(5, SpecialReg.CGA_CTA_ID))
    prog.emit(insn_umov_imm(4, SM120_RESERVED_SMEM_BYTES))
    prog.emit(insn_ulea(4, 5, 4, 0x18))

    # Cooperative load X[m_idx, 0..H-1] BF16 -> SMEM (256 threads x 16B = 4096 B/iter)
    prog.emit(insn_imad_imm(40, 5, 2, RZ))  # R40 = h_bytes = h_dim * 2
    prog.emit(insn_ldc(36, prog.cbank_off("p_x"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(36, 10, 40, 36))  # R36:R37 = &X[m_idx, 0]
    prog.emit(insn_imad_imm(41, 0, 16, RZ))  # R41 = off = tid * 16
    prog.emit(insn_bssy("x_load_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 41, 40))
    prog.emit(insn_bra("x_load_done", pred=0))

    prog.label("x_load_loop")
    prog.emit(insn_imad_wide_u32_imm(38, 41, 1, 36))
    prog.emit(insn_ldg_e(16, 38, 6, width=MemWidth.B128))
    prog.emit(insn_lea_ur(42, 41, 4, 0))
    prog.emit(insn_sts_reg(42, 16, width=MemWidth.B128, offset=0))
    prog.emit(insn_iadd_imm(41, 41, MOE_SASS_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 41, 40))
    prog.emit(insn_bra("x_load_loop", pred=0))

    prog.label("x_load_done")
    prog.emit(insn_bsync())
    prog.label("x_load_reconv")
    prog.emit(insn_bar_sync(0))

    # Safe warp-uniform OOB exit AFTER BAR.SYNC 0
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 4, 6))
    prog.emit(insn_exit(pred=0))

    # Initialize FP32 accumulators
    prog.emit(insn_mov_imm(12, 0))  # acc_up
    prog.emit(insn_mov_imm(13, 0))  # acc_gate

    # Compute w13 row bases for up (row = i_idx) and gate (row = i_idx + I)
    prog.emit(insn_shf_r_u32(11, 5, 6))  # R11 = num_k_tiles = h_dim >> 6
    prog.emit(insn_shf_r_u32(40, 5, 1))  # R40 = w13_row_bytes = h_dim >> 1
    prog.emit(insn_imad_imm(41, 6, 2, RZ))  # R41 = 2 * i_dim
    prog.emit(insn_imad_reg(42, 9, 41, 4))  # R42 = local_e * (2*I) + i_idx (up row)
    prog.emit(insn_iadd_reg(43, 42, 6))  # R43 = gate row = up row + I
    prog.emit(insn_ldc(32, prog.cbank_off("p_w13"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(24, 42, 40, 32))  # R24:R25 = w_up row base
    prog.emit(insn_imad_wide_u32_reg(28, 43, 40, 32))  # R28:R29 = w_gate row base

    # Compute CUTLASS 128x4 swizzled scale row bases for up (i_idx) and gate (i_idx + I)
    prog.emit(insn_ldc(41, prog.cbank_off("w13_sf_expert_stride")))
    prog.emit(insn_ldc(34, prog.cbank_off("p_w13_sf"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(34, 9, 41, 34))  # R34:R35 = p_w13_sf[local_e]

    _emit_cutlass_sf_row_offset(prog, 4, 11, 42, 43)
    prog.emit(insn_imad_wide_u32_imm(26, 42, 1, 34))  # R26:R27 = sf_up row base
    prog.emit(insn_iadd_reg(44, 4, 6))  # R44 = i_idx + I
    _emit_cutlass_sf_row_offset(prog, 44, 11, 42, 43)
    prog.emit(insn_imad_wide_u32_imm(30, 42, 1, 34))  # R30:R31 = sf_gate row base

    # Save row bases in R32:R33 (w_up), R34:R35 (sf_up) — wait: we can advance cursors
    # directly and for tail just subtract lane-4x offset or recompute from blk!
    # Even simpler: keep row bases? We only have 2 cursors for up + 2 for gate;
    # let's add lane offsets right into R24..R31 for 4x loop, and if tail exists,
    # recompute from p_w13 / p_w13_sf (outside hot loop, only 4 instructions!).
    prog.emit(insn_mov_reg(32, 24))  # backup w_up_row in R32:R33? Wait: reuse after 4x!
    prog.emit(insn_mov_reg(33, 25))
    prog.emit(insn_mov_reg(34, 26))  # backup sf_up_row in R34:R35
    prog.emit(insn_mov_reg(35, 27))
    prog.emit(insn_mov_reg(36, 28))  # backup w_gate_row in R36:R37
    prog.emit(insn_mov_reg(37, 29))
    prog.emit(insn_mov_reg(38, 30))  # backup sf_gate_row in R38:R39
    prog.emit(insn_mov_reg(39, 31))

    # ---- Phase 1a: 4x-blk64 main loop (256 weights/iter, 8 weights/lane) ----
    prog.emit(insn_mov_imm(40, 0))  # R40 = blk
    prog.emit(insn_shf_r_u32(42, 3, 3))  # R42 = lane >> 3 (0..3)
    prog.emit(insn_imad_wide_u32_imm(24, 3, 4, 32))  # w_up_cur
    prog.emit(insn_imad_wide_u32_imm(26, 42, 512, 34))  # sf_up_cur
    prog.emit(insn_imad_wide_u32_imm(28, 3, 4, 36))  # w_gate_cur
    prog.emit(insn_imad_wide_u32_imm(30, 42, 512, 38))  # sf_gate_cur
    prog.emit(insn_imad_imm(43, 3, 16, RZ))
    prog.emit(insn_lea_ur(44, 43, 4, 0))  # R44 = smem_cur

    prog.emit(insn_shf_r_u32(45, 3, 1))
    prog.emit(insn_lop3_and_imm(45, 45, 3))
    prog.emit(insn_isetp_u32_imm(3, CmpOp.GE, 45, 2))
    prog.emit(insn_lop3_and_imm(45, 45, 1))
    prog.emit(insn_isetp_u32_imm(4, CmpOp.NE, 45, 0))

    prog.emit(insn_lop3_and_imm(41, 11, 0xFFFFFFFC))  # R41 = num_4x
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 41, 0))
    prog.emit(insn_bra("fc1_tail_setup", pred=0))

    prog.label("fc1_loop_4x")
    # Issue all 4 global loads + 1 SMEM LDS.128 together for max ILP!
    prog.emit(insn_ldg_e(20, 24, 6, width=MemWidth.B32))  # w_up
    prog.emit(insn_ldg_e(21, 26, 6, width=MemWidth.B32))  # sf_up
    prog.emit(insn_ldg_e(22, 28, 6, width=MemWidth.B32))  # w_gate
    prog.emit(insn_ldg_e(23, 30, 6, width=MemWidth.B32))  # sf_gate
    prog.emit(insn_lds_reg(16, 44, width=MemWidth.B128, offset=0))  # X[8]

    # Dot up & gate sharing X[16..19]!
    _emit_unpack_fp4_8_scaled_and_dot(
        prog, 20, 21, 16, 12, 45, 46, 47, 48, 49, 50, 51, 3, 4
    )
    _emit_unpack_fp4_8_scaled_and_dot(
        prog, 22, 23, 16, 13, 45, 46, 47, 48, 49, 50, 51, 3, 4
    )

    prog.emit(insn_iadd_imm(40, 40, 4))
    prog.emit(insn_iadd64_imm(24, 24, 128))
    prog.emit(insn_iadd64_imm(26, 26, 2048))
    prog.emit(insn_iadd64_imm(28, 28, 128))
    prog.emit(insn_iadd64_imm(30, 30, 2048))
    prog.emit(insn_iadd_imm(44, 44, 512))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 40, 41))
    prog.emit(insn_bra("fc1_loop_4x", pred=0))

    # ---- Phase 1b: 1x-blk64 tail loop (0..3 remaining blocks, 2 weights/lane) ----
    prog.label("fc1_tail_setup")
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 40, 11))
    prog.emit(insn_bra("fc1_epilogue", pred=0))

    prog.emit(insn_imad_imm(42, 40, 32, 3))  # blk*32 + lane
    prog.emit(insn_imad_wide_u32_imm(24, 42, 1, 32))
    prog.emit(insn_imad_wide_u32_imm(26, 40, 512, 34))
    prog.emit(insn_imad_wide_u32_imm(28, 42, 1, 36))
    prog.emit(insn_imad_wide_u32_imm(30, 40, 512, 38))
    prog.emit(insn_imad_imm(43, 40, 128, RZ))
    prog.emit(insn_imad_imm(43, 3, 4, 43))
    prog.emit(insn_lea_ur(44, 43, 4, 0))

    prog.emit(insn_shf_r_u32(45, 3, 3))  # sb = lane >> 3
    prog.emit(insn_isetp_u32_imm(3, CmpOp.GE, 45, 2))
    prog.emit(insn_lop3_and_imm(45, 45, 1))
    prog.emit(insn_isetp_u32_imm(4, CmpOp.NE, 45, 0))

    prog.label("fc1_loop_1x")
    prog.emit(insn_ldg_e(20, 24, 6, width=MemWidth.U8))
    prog.emit(insn_ldg_e(21, 26, 6, width=MemWidth.B32))
    prog.emit(insn_ldg_e(22, 28, 6, width=MemWidth.U8))
    prog.emit(insn_ldg_e(23, 30, 6, width=MemWidth.B32))
    prog.emit(insn_lds_reg(16, 44, width=MemWidth.B32, offset=0))
    prog.emit(insn_prmt_imm(50, 16, 0x1044, RZ))
    prog.emit(insn_prmt_imm(51, 16, 0x3244, RZ))

    # Up 2-elem dot
    prog.emit(insn_f2fp_f16_e4m3(45, 21, hi_half=False))
    prog.emit(insn_f2fp_f16_e4m3(46, 21, hi_half=True))
    prog.emit(insn_fsel(45, 46, 45, 3))
    prog.emit(insn_hadd2_f32_cvt(46, 45, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(47, 45, hi_half=True))
    prog.emit(insn_fsel(47, 47, 46, 4))
    prog.emit(insn_f2fp_f16_e2m1(45, 20))
    prog.emit(insn_hadd2_f32_cvt(48, 45, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(49, 45, hi_half=True))
    prog.emit(insn_fmul(46, 50, 48))
    prog.emit(insn_ffma(46, 51, 49, 46))
    prog.emit(insn_ffma(12, 46, 47, 12))

    # Gate 2-elem dot
    prog.emit(insn_f2fp_f16_e4m3(45, 23, hi_half=False))
    prog.emit(insn_f2fp_f16_e4m3(46, 23, hi_half=True))
    prog.emit(insn_fsel(45, 46, 45, 3))
    prog.emit(insn_hadd2_f32_cvt(46, 45, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(47, 45, hi_half=True))
    prog.emit(insn_fsel(47, 47, 46, 4))
    prog.emit(insn_f2fp_f16_e2m1(45, 22))
    prog.emit(insn_hadd2_f32_cvt(48, 45, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(49, 45, hi_half=True))
    prog.emit(insn_fmul(46, 50, 48))
    prog.emit(insn_ffma(46, 51, 49, 46))
    prog.emit(insn_ffma(13, 46, 47, 13))

    prog.emit(insn_iadd_imm(40, 40, 1))
    prog.emit(insn_iadd64_imm(24, 24, 32))
    prog.emit(insn_iadd64_imm(26, 26, 512))
    prog.emit(insn_iadd64_imm(28, 28, 32))
    prog.emit(insn_iadd64_imm(30, 30, 512))
    prog.emit(insn_iadd_imm(44, 44, 128))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 40, 11))
    prog.emit(insn_bra("fc1_loop_1x", pred=0))

    # ---- Epilogue: Warp-reduce, scale by w13_s2, MUFU.TANH GeGLU, store BF16 ----
    prog.label("fc1_epilogue")
    _emit_warp_reduce_sum(prog, 12, 45)
    _emit_warp_reduce_sum(prog, 13, 45)

    prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, 3, 0))
    prog.emit(insn_exit(pred=1))

    # w13_s2 = g1_alphas[local_e] * a1_gscale[local_e]
    prog.emit(insn_ldc(32, prog.cbank_off("p_g1_alphas"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(32, 9, 4, 32))
    prog.emit(insn_ldg_e(45, 32, 6, width=MemWidth.B32))
    prog.emit(insn_ldc(34, prog.cbank_off("p_a1_gscale"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(34, 9, 4, 34))
    prog.emit(insn_ldg_e(46, 34, 6, width=MemWidth.B32))
    prog.emit(insn_fmul(47, 45, 46))  # R47 = w13_s2

    prog.emit(insn_fmul(12, 12, 47))  # R12 = up
    prog.emit(insn_fmul(13, 13, 47))  # R13 = gate

    # Exact gelu_tanh(gate) * up via native SM120 MUFU.TANH
    prog.emit(insn_fmul(45, 13, 13))  # gate^2
    prog.emit(insn_fmul(45, 45, 13))  # gate^3
    prog.emit(insn_mov_imm(46, _F32_GELU_C0))
    prog.emit(insn_ffma(45, 45, 46, 13))  # gate + 0.044715 * gate^3
    prog.emit(insn_fmul_imm(45, 45, _F32_GELU_C1))  # sqrt(2/pi) * (...)
    prog.emit(insn_mufu_tanh(45, 45))  # tanh(...)
    prog.emit(insn_mov_imm(46, _F32_ONE))
    prog.emit(insn_fadd(45, 45, 46))  # 1 + tanh(...)
    prog.emit(insn_fmul_imm(46, 13, _F32_HALF))  # 0.5 * gate
    prog.emit(insn_fmul(45, 46, 45))  # gelu_tanh(gate)
    prog.emit(insn_fmul(45, 45, 12))  # gelu_tanh(gate) * up

    # Store BF16 to inter[slot * I + i_idx]
    prog.emit(insn_imad_reg(46, 8, 6, 4))  # slot * I + i_idx
    prog.emit(insn_ldc(32, prog.cbank_off("p_inter"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(32, 46, 2, 32))
    prog.emit(insn_f2fp_bf16_pack(47, RZ, 45))
    prog.emit(insn_stg_e(32, 47, 6, width=MemWidth.U16))
    prog.emit(insn_exit())
    return prog.assemble()


@lru_cache(maxsize=2)
def build_moe_nvfp4_fc2_reduce_cubin() -> AssembledCubin:
    """Fused SM120 literal-SASS MoE NVFP4 FC2 + topk_weights Weighted Reduction.

    Grid: (ceil(H / 8), M, 1), Block: (256, 1, 1) (8 warps/CTA).
    Dynamic SMEM: moe_sass_smem_bytes(I).
    Requires I % 64 == 0, I <= 4096. Zero output pre-clearing, zero atomics.
    """
    prog = SasserProgram(
        name="sass_moe_nvfp4_fc2_reduce",
        params=[
            KernelParam("p_inter", "u64"),
            KernelParam("p_topk_ids", "u64"),
            KernelParam("p_topk_weights", "u64"),
            KernelParam("p_w2", "u64"),
            KernelParam("p_w2_sf", "u64"),
            KernelParam("p_g2_alphas", "u64"),
            KernelParam("p_a2_gscale", "u64"),
            KernelParam("p_out", "u64"),
            KernelParam("h_dim", "u32"),
            KernelParam("i_dim", "u32"),
            KernelParam("topk", "u32"),
            KernelParam("ep_start", "u32"),
            KernelParam("num_local_experts", "u32"),
            KernelParam("w2_sf_expert_stride", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(MOE_SASS_THREADS_PER_CTA, 1, 1),
    )

    # Register Map:
    # UR4 = dynamic smem base, UR6:UR7 = global descriptor
    # R0 = tid, R1 = ctaid.x, R2 = warp_id, R3 = lane
    # R4 = h_idx, R5 = h_dim, R6 = i_dim, R7 = topk
    # R8 = k_iter (0..topk-1), R9 = m_idx, R10 = slot (m*topk + k), R11 = num_k_tiles (I >> 6)
    # R12 = acc_out (across all local experts), R13 = acc_k (current expert)
    # R14 = local_e, R15 = h_sf_row_off (constant for this warp across all experts!)
    # R16..R19 = SMEM inter LDS.128
    # R20..R21 = w2_word, sf2_word
    # R24..R27 = w2_cur (R24:R25), sf2_cur (R26:R27)
    # R32..R35 = w2_row_base (R32:R33), sf2_row_base (R34:R35)
    # R36..R39 = 64-bit temps
    # R40..R51 = loop & unpack temps

    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_s2r(9, SpecialReg.CTAID_Y))  # m_idx
    prog.emit(insn_shf_r_u32(2, 0, 5))  # warp_id
    prog.emit(insn_lop3_and_imm(3, 0, 0x1F))  # lane
    prog.emit(insn_imad_imm(4, 1, MOE_SASS_WARPS_PER_CTA, 2))  # R4 = h_idx

    prog.emit(insn_ldc(5, prog.cbank_off("h_dim")))
    prog.emit(insn_ldc(6, prog.cbank_off("i_dim")))
    prog.emit(insn_ldc(7, prog.cbank_off("topk")))
    prog.emit(insn_shf_r_u32(11, 6, 6))  # R11 = num_k_tiles_i = i_dim >> 6

    # Compute dynamic SMEM base in UR4
    prog.emit(insn_s2ur(5, SpecialReg.CGA_CTA_ID))
    prog.emit(insn_umov_imm(4, SM120_RESERVED_SMEM_BYTES))
    prog.emit(insn_ulea(4, 5, 4, 0x18))

    # P5 = (h_idx < h_dim) — warp-uniform! Keeps all 8 warps alive for BAR.SYNC 0.
    prog.emit(insn_isetp_u32_reg(5, CmpOp.LT, 4, 5))

    # Precompute constant CUTLASS 128x4 swizzle row offset for h_idx in R15!
    _emit_cutlass_sf_row_offset(prog, 4, 11, 15, 42)

    # acc_out = 0.0f; k = 0; slot = m_idx * topk
    prog.emit(insn_mov_imm(12, 0))
    prog.emit(insn_mov_imm(8, 0))
    prog.emit(insn_imad_reg(10, 9, 7, RZ))  # R10 = slot = m_idx * topk

    prog.label("fc2_k_loop")
    # Load global_e = topk_ids[slot], check EP membership (CTA-uniform!)
    prog.emit(insn_ldc(36, prog.cbank_off("p_topk_ids"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(36, 10, 4, 36))
    prog.emit(insn_ldg_e(14, 36, 6, width=MemWidth.B32))
    prog.emit(insn_ldc(40, prog.cbank_off("ep_start")))
    prog.emit(insn_iadd_reg(14, 14, 40, neg_b=True))  # R14 = local_e
    prog.emit(insn_ldc(41, prog.cbank_off("num_local_experts")))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 14, 41))
    prog.emit(insn_bra("fc2_next_k", pred=0))

    # Cooperative load inter[slot, 0..I-1] BF16 -> SMEM (256 threads x 8B = 2048 B/iter)
    prog.emit(insn_imad_imm(40, 6, 2, RZ))  # R40 = i_bytes = i_dim * 2
    prog.emit(insn_ldc(36, prog.cbank_off("p_inter"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(36, 10, 40, 36))  # &inter[slot, 0]
    prog.emit(insn_imad_imm(41, 0, 8, RZ))  # R41 = off = tid * 8
    prog.emit(insn_bssy("inter_load_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 41, 40))
    prog.emit(insn_bra("inter_load_done", pred=0))

    prog.label("inter_load_loop")
    prog.emit(insn_imad_wide_u32_imm(38, 41, 1, 36))
    prog.emit(insn_ldg_e(16, 38, 6, width=MemWidth.B64))
    prog.emit(insn_lea_ur(42, 41, 4, 0))
    prog.emit(insn_sts_reg(42, 16, width=MemWidth.B64, offset=0))
    prog.emit(insn_iadd_imm(41, 41, MOE_SASS_THREADS_PER_CTA * 8))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 41, 40))
    prog.emit(insn_bra("inter_load_loop", pred=0))

    prog.label("inter_load_done")
    prog.emit(insn_bsync())
    prog.label("inter_load_reconv")
    prog.emit(insn_bar_sync(0))

    # Warp-uniform guard: OOB warps skip dot and wait at second BAR.SYNC 0
    prog.emit(insn_bra("fc2_k_sync", pred=5, neg=True))

    prog.emit(insn_mov_imm(13, 0))  # acc_k = 0.0f

    # w2 row base: p_w2 + (local_e * H + h_idx) * (I >> 1)
    prog.emit(insn_shf_r_u32(40, 6, 1))  # I >> 1
    prog.emit(insn_imad_reg(41, 14, 5, 4))  # local_e * H + h_idx
    prog.emit(insn_ldc(32, prog.cbank_off("p_w2"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(32, 41, 40, 32))

    # w2_sf row base: p_w2_sf + local_e * w2_sf_expert_stride + h_sf_row_off (R15)
    prog.emit(insn_ldc(41, prog.cbank_off("w2_sf_expert_stride")))
    prog.emit(insn_ldc(34, prog.cbank_off("p_w2_sf"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(34, 14, 41, 34))
    prog.emit(insn_imad_wide_u32_imm(34, 15, 1, 34))

    # ---- 4x-blk64 main loop ----
    prog.emit(insn_mov_imm(40, 0))  # blk
    prog.emit(insn_shf_r_u32(42, 3, 3))  # lane >> 3
    prog.emit(insn_imad_wide_u32_imm(24, 3, 4, 32))
    prog.emit(insn_imad_wide_u32_imm(26, 42, 512, 34))
    prog.emit(insn_imad_imm(43, 3, 16, RZ))
    prog.emit(insn_lea_ur(44, 43, 4, 0))

    prog.emit(insn_shf_r_u32(45, 3, 1))
    prog.emit(insn_lop3_and_imm(45, 45, 3))
    prog.emit(insn_isetp_u32_imm(3, CmpOp.GE, 45, 2))
    prog.emit(insn_lop3_and_imm(45, 45, 1))
    prog.emit(insn_isetp_u32_imm(4, CmpOp.NE, 45, 0))

    prog.emit(insn_lop3_and_imm(41, 11, 0xFFFFFFFC))  # num_4x
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 41, 0))
    prog.emit(insn_bra("fc2_tail_setup", pred=0))

    prog.label("fc2_loop_4x")
    prog.emit(insn_ldg_e(20, 24, 6, width=MemWidth.B32))
    prog.emit(insn_ldg_e(21, 26, 6, width=MemWidth.B32))
    prog.emit(insn_lds_reg(16, 44, width=MemWidth.B128, offset=0))
    _emit_unpack_fp4_8_scaled_and_dot(
        prog, 20, 21, 16, 13, 45, 46, 47, 48, 49, 50, 51, 3, 4
    )
    prog.emit(insn_iadd_imm(40, 40, 4))
    prog.emit(insn_iadd64_imm(24, 24, 128))
    prog.emit(insn_iadd64_imm(26, 26, 2048))
    prog.emit(insn_iadd_imm(44, 44, 512))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 40, 41))
    prog.emit(insn_bra("fc2_loop_4x", pred=0))

    # ---- 1x-blk64 tail loop ----
    prog.label("fc2_tail_setup")
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 40, 11))
    prog.emit(insn_bra("fc2_k_reduce", pred=0))

    prog.emit(insn_imad_imm(42, 40, 32, 3))
    prog.emit(insn_imad_wide_u32_imm(24, 42, 1, 32))
    prog.emit(insn_imad_wide_u32_imm(26, 40, 512, 34))
    prog.emit(insn_imad_imm(43, 40, 128, RZ))
    prog.emit(insn_imad_imm(43, 3, 4, 43))
    prog.emit(insn_lea_ur(44, 43, 4, 0))

    prog.emit(insn_shf_r_u32(45, 3, 3))
    prog.emit(insn_isetp_u32_imm(3, CmpOp.GE, 45, 2))
    prog.emit(insn_lop3_and_imm(45, 45, 1))
    prog.emit(insn_isetp_u32_imm(4, CmpOp.NE, 45, 0))

    prog.label("fc2_loop_1x")
    prog.emit(insn_ldg_e(20, 24, 6, width=MemWidth.U8))
    prog.emit(insn_ldg_e(21, 26, 6, width=MemWidth.B32))
    prog.emit(insn_lds_reg(16, 44, width=MemWidth.B32, offset=0))
    prog.emit(insn_prmt_imm(50, 16, 0x1044, RZ))
    prog.emit(insn_prmt_imm(51, 16, 0x3244, RZ))

    prog.emit(insn_f2fp_f16_e4m3(45, 21, hi_half=False))
    prog.emit(insn_f2fp_f16_e4m3(46, 21, hi_half=True))
    prog.emit(insn_fsel(45, 46, 45, 3))
    prog.emit(insn_hadd2_f32_cvt(46, 45, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(47, 45, hi_half=True))
    prog.emit(insn_fsel(47, 47, 46, 4))
    prog.emit(insn_f2fp_f16_e2m1(45, 20))
    prog.emit(insn_hadd2_f32_cvt(48, 45, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(49, 45, hi_half=True))
    prog.emit(insn_fmul(46, 50, 48))
    prog.emit(insn_ffma(46, 51, 49, 46))
    prog.emit(insn_ffma(13, 46, 47, 13))

    prog.emit(insn_iadd_imm(40, 40, 1))
    prog.emit(insn_iadd64_imm(24, 24, 32))
    prog.emit(insn_iadd64_imm(26, 26, 512))
    prog.emit(insn_iadd_imm(44, 44, 128))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 40, 11))
    prog.emit(insn_bra("fc2_loop_1x", pred=0))

    # Warp reduce acc_k and accumulate into acc_out scaled by g2*a2g*topk_weight
    prog.label("fc2_k_reduce")
    _emit_warp_reduce_sum(prog, 13, 45)
    # Only lane 0 accumulates acc_out (and later stores it!)
    prog.emit(insn_ldc(36, prog.cbank_off("p_g2_alphas"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(36, 14, 4, 36))
    prog.emit(insn_ldg_e(45, 36, 6, width=MemWidth.B32))
    prog.emit(insn_ldc(38, prog.cbank_off("p_a2_gscale"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(38, 14, 4, 38))
    prog.emit(insn_ldg_e(46, 38, 6, width=MemWidth.B32))
    prog.emit(insn_ldc(36, prog.cbank_off("p_topk_weights"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(36, 10, 4, 36))
    prog.emit(insn_ldg_e(47, 36, 6, width=MemWidth.B32))
    prog.emit(insn_fmul(45, 45, 46))
    prog.emit(insn_fmul(45, 45, 47))
    prog.emit(insn_ffma(12, 13, 45, 12))

    prog.label("fc2_k_sync")
    prog.emit(insn_bar_sync(0))

    prog.label("fc2_next_k")
    prog.emit(insn_iadd_imm(8, 8, 1))
    prog.emit(insn_iadd_imm(10, 10, 1))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 8, 7))
    prog.emit(insn_bra("fc2_k_loop", pred=0))

    # Final BF16 store (only h_idx < H and lane == 0)
    prog.emit(insn_bra("fc2_exit", pred=5, neg=True))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, 3, 0))
    prog.emit(insn_exit(pred=1))

    prog.emit(insn_imad_reg(40, 9, 5, 4))  # m_idx * H + h_idx
    prog.emit(insn_ldc(36, prog.cbank_off("p_out"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(36, 40, 2, 36))
    prog.emit(insn_f2fp_bf16_pack(45, RZ, 12))
    prog.emit(insn_stg_e(36, 45, 6, width=MemWidth.U16))

    prog.label("fc2_exit")
    prog.emit(insn_exit())
    return prog.assemble()


__all__ = [
    "MOE_SASS_MAX_DIM",
    "MOE_SASS_THREADS_PER_CTA",
    "MOE_SASS_WARPS_PER_CTA",
    "build_moe_nvfp4_fc1_geglu_cubin",
    "build_moe_nvfp4_fc2_reduce_cubin",
    "moe_sass_smem_bytes",
]
