# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage 3 SM120 Literal-SASS Glue & Spin-Poll P2P Fusions.

1. ``sass_post_ffn_fused_chain_bf16``:
   Collapses the 5-op Gemma-4 inter-layer FFN epilogue + next-layer prologue:
     ``s = h1 + h2``
     ``y = (RMSNorm(s, w_post, eps) + residual) * layer_scalar`` -> ``out_res``
     ``z = RMSNorm(y, w_next, eps)`` -> ``out_next`` (optional when ``has_next_norm=1``)
   into a SINGLE pure-Python SM120 ELF64 cubin (eliminating 4 global round-trips
   and 119 kernel launches per forward pass across 30 layers).

2. ``sass_tp2_p2p_ar_rmsnorm_spin_bf16``:
   Hardware spin-poll TP=2 PCIe P2P AllReduce + Residual Add + RMSNorm using
   Tier-1 SM120 ``MEMBAR.SC.SYS`` + ``STG.E.STRONG.SYS`` + ``CCTL.IVALL`` +
   ``NANOSLEEP``, eliminating host-side ``cudaEventRecord``/``cudaStreamWaitEvent``
   synchronization latency between paired GPUs.
"""

from __future__ import annotations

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
    insn_cctl_ivall,
    insn_exit,
    insn_f2fp_bf16_pack,
    insn_fadd,
    insn_ffma,
    insn_fmul,
    insn_iadd_imm,
    insn_imad_imm,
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
    insn_membar_sys,
    insn_mov_imm,
    insn_mufu_rsq,
    insn_nanosleep,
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

GLUE_THREADS_PER_CTA = 128  # 4 warps
GLUE_MAX_H = 8192


def post_ffn_chain_smem_bytes(h_dim: int) -> int:
    """Dynamic SMEM bytes: 64B warp-reduce header + align8(h_dim)*2 BF16 scratch."""
    return 64 + ((h_dim + 7) // 8) * 16


def _emit_cta4_reduce_sum_to_inv_rms(
    prog: SasserProgram,
    r_sum_sq: int,
    r_warp_id: int,
    r_lane: int,
    ur_smem: int,
    r_inv_h: int,
    r_eps: int,
    r_inv_rms_out: int,
    r_t0: int,
    r_t1: int,
    r_t2: int,
    r_t3: int,
    tag: str,
) -> None:
    """Reduce r_sum_sq across 4 warps (128 threads) via SMEM[0..15] -> r_inv_rms_out."""
    for mask in (16, 8, 4, 2, 1):
        prog.emit(insn_shfl_bfly(r_t0, r_sum_sq, mask))
        prog.emit(insn_fadd(r_sum_sq, r_sum_sq, r_t0))

    # Lane 0 of each warp writes warp partial sum to SMEM[warp_id * 4]
    prog.emit(insn_isetp_u32_imm(1, CmpOp.EQ, r_lane, 0))
    prog.emit(insn_imad_imm(r_t0, r_warp_id, 4, RZ))
    prog.emit(insn_lea_ur(r_t0, r_t0, ur_smem, 0))
    prog.emit(insn_sts_reg(r_t0, r_sum_sq, width=MemWidth.B32, offset=0, pred=1))
    prog.emit(insn_bar_sync(0))

    # Every thread loads all 4 warp partials from SMEM[0..15] (1 LDS.128 -> r_t0..r_t3)
    prog.emit(insn_lea_ur(r_inv_rms_out, RZ, ur_smem, 0))
    prog.emit(insn_lds_reg(r_t0, r_inv_rms_out, width=MemWidth.B128, offset=0))
    prog.emit(insn_fadd(r_t0, r_t0, r_t1))
    prog.emit(insn_fadd(r_t2, r_t2, r_t3))
    prog.emit(insn_fadd(r_t0, r_t0, r_t2))
    prog.emit(insn_ffma(r_t0, r_t0, r_inv_h, r_eps))
    prog.emit(insn_mufu_rsq(r_inv_rms_out, r_t0))
    # Sync before SMEM[0..15] could be reused by a second reduction!
    prog.emit(insn_bar_sync(0))


@lru_cache(maxsize=2)
def build_post_ffn_fused_chain_bf16_cubin() -> AssembledCubin:
    """Single-launch SM120 literal-SASS Gemma-4 post-FFN + next-input-norm chain.

    Grid: (M, 1, 1), Block: (128, 1, 1) (4 warps/CTA, 1 CTA per token row).
    Dynamic SMEM: post_ffn_chain_smem_bytes(H).
    Requires H % 8 == 0, H <= 8192.
    """
    prog = SasserProgram(
        name="sass_post_ffn_fused_chain_bf16",
        params=[
            KernelParam("p_h1", "u64"),
            KernelParam("p_h2", "u64"),
            KernelParam("p_res", "u64"),
            KernelParam("p_w_post", "u64"),
            KernelParam("p_scalar", "u64"),
            KernelParam("p_w_next", "u64"),
            KernelParam("p_out_res", "u64"),
            KernelParam("p_out_next", "u64"),
            KernelParam("h_dim", "u32"),
            KernelParam("eps_bits", "u32"),
            KernelParam("inv_h_bits", "u32"),
            KernelParam("has_next_norm", "u32"),
            KernelParam("scalar_is_bf16", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(GLUE_THREADS_PER_CTA, 1, 1),
    )

    # Register Map:
    # UR4 = dynamic smem base, UR6:UR7 = global descriptor
    # R0 = tid, R1 = m_idx, R2 = warp_id, R3 = lane
    # R4 = h_bytes (h_dim * 2), R5 = eps, R6 = inv_h, R7 = has_next_norm
    # R8 = sum_sq_1 / inv_rms_1, R9 = sum_sq_2 / inv_rms_2, R10 = layer_scalar (f32)
    # R11 = off (byte offset), R12 = smem_ptr
    # R16..R19 = 128-bit load group A (4-reg aligned)
    # R20..R23 = 128-bit load group B (4-reg aligned)
    # R24..R27 = 128-bit load group C (4-reg aligned)
    # R28..R31 = 128-bit store / scratch group D (4-reg aligned)
    # R32..R39 = 64-bit global base pointers
    # R40..R47 = scalar unpack & temp regs

    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_shf_r_u32(2, 0, 5))
    prog.emit(insn_lop3_and_imm(3, 0, 0x1F))

    prog.emit(insn_ldc(4, prog.cbank_off("h_dim")))
    prog.emit(insn_imad_imm(4, 4, 2, RZ))  # R4 = h_bytes = h_dim * 2
    prog.emit(insn_ldc(5, prog.cbank_off("eps_bits")))
    prog.emit(insn_ldc(6, prog.cbank_off("inv_h_bits")))
    prog.emit(insn_ldc(7, prog.cbank_off("has_next_norm")))

    prog.emit(insn_s2ur(5, SpecialReg.CGA_CTA_ID))
    prog.emit(insn_umov_imm(4, SM120_RESERVED_SMEM_BYTES))
    prog.emit(insn_ulea(4, 5, 4, 0x18))  # UR4 = smem base

    # Load layer_scalar (supports both BF16 and FP32 parameter buffers)
    prog.emit(insn_ldc(32, prog.cbank_off("p_scalar"), width=MemWidth.B64))
    prog.emit(insn_ldc(40, prog.cbank_off("scalar_is_bf16")))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 40, 0))
    prog.emit(insn_bra("load_scalar_f32", pred=0))
    prog.emit(insn_ldg_e(10, 32, 6, width=MemWidth.U16))
    prog.emit(insn_prmt_imm(10, 10, 0x1044, RZ))
    prog.emit(insn_bra("pass1_start"))
    prog.label("load_scalar_f32")
    prog.emit(insn_ldg_e(10, 32, 6, width=MemWidth.B32))

    # =========================================================================
    # PASS 1: s = BF16(h1 + h2) -> SMEM[64 + off], accumulate sum_sq_1
    # =========================================================================
    prog.label("pass1_start")
    prog.emit(insn_mov_imm(8, 0))  # R8 = sum_sq_1 = 0.0f
    prog.emit(insn_ldc(32, prog.cbank_off("p_h1"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(32, 1, 4, 32))  # &h1[m, 0]
    prog.emit(insn_ldc(34, prog.cbank_off("p_h2"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))  # &h2[m, 0]

    prog.emit(insn_imad_imm(11, 0, 16, RZ))  # off = tid * 16
    prog.emit(insn_bssy("p1_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("p1_done", pred=0))

    prog.label("p1_loop")
    prog.emit(insn_imad_wide_u32_imm(36, 11, 1, 32))
    prog.emit(insn_ldg_e(16, 36, 6, width=MemWidth.B128))
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 34))
    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.B128))

    for k in range(4):
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))
        prog.emit(insn_fadd(40, 40, 42))
        prog.emit(insn_fadd(41, 41, 43))
        prog.emit(insn_f2fp_bf16_pack(28 + k, 41, 40))
        # Match PyTorch BF16 rounding boundary before RMS accumulation
        prog.emit(insn_prmt_imm(40, 28 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 28 + k, 0x3244, RZ))
        prog.emit(insn_ffma(8, 40, 40, 8))
        prog.emit(insn_ffma(8, 41, 41, 8))

    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_sts_reg(12, 28, width=MemWidth.B128, offset=64))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("p1_loop", pred=0))

    prog.label("p1_done")
    prog.emit(insn_bsync())
    prog.label("p1_reconv")

    # Reduce sum_sq_1 -> inv_rms_1 in R8
    _emit_cta4_reduce_sum_to_inv_rms(
        prog, 8, 2, 3, 4, 6, 5, 8, 28, 29, 30, 31, "p1"
    )

    # =========================================================================
    # PASS 2: y = (s * inv_rms_1 * w_post + residual) * layer_scalar
    #   -> STG out_res[m], STS SMEM[64 + off], accumulate sum_sq_2 in R9
    # =========================================================================
    prog.emit(insn_mov_imm(9, 0))  # R9 = sum_sq_2 = 0.0f
    prog.emit(insn_ldc(32, prog.cbank_off("p_w_post"), width=MemWidth.B64))
    prog.emit(insn_ldc(34, prog.cbank_off("p_res"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))
    prog.emit(insn_ldc(36, prog.cbank_off("p_out_res"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(36, 1, 4, 36))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_bssy("p2_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("p2_done", pred=0))

    prog.label("p2_loop")
    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_lds_reg(16, 12, width=MemWidth.B128, offset=64))  # s
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 32))
    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.B128))  # w_post
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 34))
    prog.emit(insn_ldg_e(24, 38, 6, width=MemWidth.B128))  # residual

    for k in range(4):
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))  # s0
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))  # s1
        prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))  # w0
        prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))  # w1
        prog.emit(insn_prmt_imm(44, 24 + k, 0x1044, RZ))  # r0
        prog.emit(insn_prmt_imm(45, 24 + k, 0x3244, RZ))  # r1
        prog.emit(insn_fmul(40, 40, 8))  # s0 * inv_rms_1
        prog.emit(insn_fmul(41, 41, 8))
        prog.emit(insn_ffma(40, 40, 42, 44))  # + residual0
        prog.emit(insn_ffma(41, 41, 43, 45))
        prog.emit(insn_fmul(40, 40, 10))  # * layer_scalar
        prog.emit(insn_fmul(41, 41, 10))
        prog.emit(insn_f2fp_bf16_pack(28 + k, 41, 40))
        # Match PyTorch BF16 rounding boundary before next-layer RMS accumulation
        prog.emit(insn_prmt_imm(40, 28 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 28 + k, 0x3244, RZ))
        prog.emit(insn_ffma(9, 40, 40, 9))
        prog.emit(insn_ffma(9, 41, 41, 9))

    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 36))
    prog.emit(insn_stg_e(38, 28, 6, width=MemWidth.B128))
    prog.emit(insn_sts_reg(12, 28, width=MemWidth.B128, offset=64))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("p2_loop", pred=0))

    prog.label("p2_done")
    prog.emit(insn_bsync())
    prog.label("p2_reconv")

    # =========================================================================
    # PASS 3 (optional): z = RMSNorm(y, w_next, eps) -> out_next[m]
    # =========================================================================
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 7, 0))
    prog.emit(insn_exit(pred=0))

    _emit_cta4_reduce_sum_to_inv_rms(
        prog, 9, 2, 3, 4, 6, 5, 9, 28, 29, 30, 31, "p2"
    )

    prog.emit(insn_ldc(32, prog.cbank_off("p_w_next"), width=MemWidth.B64))
    prog.emit(insn_ldc(34, prog.cbank_off("p_out_next"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_bssy("p3_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("p3_done", pred=0))

    prog.label("p3_loop")
    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_lds_reg(16, 12, width=MemWidth.B128, offset=64))  # y
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 32))
    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.B128))  # w_next

    for k in range(4):
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))
        prog.emit(insn_fmul(40, 40, 9))
        prog.emit(insn_fmul(41, 41, 9))
        prog.emit(insn_fmul(40, 40, 42))
        prog.emit(insn_fmul(41, 41, 43))
        prog.emit(insn_f2fp_bf16_pack(28 + k, 41, 40))

    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 34))
    prog.emit(insn_stg_e(38, 28, 6, width=MemWidth.B128))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("p3_loop", pred=0))

    prog.label("p3_done")
    prog.emit(insn_bsync())
    prog.label("p3_reconv")
    prog.emit(insn_exit())
    return prog.assemble()


@lru_cache(maxsize=2)
def build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin() -> AssembledCubin:
    """Hardware spin-poll TP=2 P2P AllReduce + Residual Add + RMSNorm (BF16).

    Protocol (zero host cudaEvent sync between paired GPUs):
      1. Thread 0 of CTA 0 executes ``MEMBAR.SC.SYS`` and writes ``epoch`` to
         ``p_peer_flag[0]`` via ``STG.E.STRONG.SYS`` (signaling local ``p_local``
         is ready to read by peer).
      2. Thread 0 of each CTA spins on ``p_local_flag[0]`` with ``LDG.E`` +
         ``CCTL.IVALL`` + ``NANOSLEEP 64`` until ``*p_local_flag >= epoch``,
         followed by ``MEMBAR.SC.SYS`` + ``BAR.SYNC 0``.
      3. All 128 threads compute ``res_out = p_local + p_peer + p_res`` and
         ``norm_out = RMSNorm(res_out, p_weight, eps)`` in a single pass.

    Grid: (M, 1, 1), Block: (128, 1, 1), Dynamic SMEM: post_ffn_chain_smem_bytes(H).
    """
    prog = SasserProgram(
        name="sass_tp2_p2p_ar_rmsnorm_spin_bf16",
        params=[
            KernelParam("p_local", "u64"),
            KernelParam("p_peer", "u64"),
            KernelParam("p_res", "u64"),
            KernelParam("p_weight", "u64"),
            KernelParam("p_norm_out", "u64"),
            KernelParam("p_res_out", "u64"),
            KernelParam("p_local_flag", "u64"),
            KernelParam("p_peer_flag", "u64"),
            KernelParam("h_dim", "u32"),
            KernelParam("eps_bits", "u32"),
            KernelParam("inv_h_bits", "u32"),
            KernelParam("epoch", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(GLUE_THREADS_PER_CTA, 1, 1),
    )

    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_shf_r_u32(2, 0, 5))
    prog.emit(insn_lop3_and_imm(3, 0, 0x1F))

    prog.emit(insn_ldc(4, prog.cbank_off("h_dim")))
    prog.emit(insn_imad_imm(4, 4, 2, RZ))
    prog.emit(insn_ldc(5, prog.cbank_off("eps_bits")))
    prog.emit(insn_ldc(6, prog.cbank_off("inv_h_bits")))
    prog.emit(insn_ldc(7, prog.cbank_off("epoch")))

    prog.emit(insn_s2ur(5, SpecialReg.CGA_CTA_ID))
    prog.emit(insn_umov_imm(4, SM120_RESERVED_SMEM_BYTES))
    prog.emit(insn_ulea(4, 5, 4, 0x18))

    # ---- Hardware P2P Spin-Poll Barrier (100% warp-uniform on warp 0!) ----
    # Only warp 0 participates in signaling & spinning (zero intra-warp divergence
    # around NANOSLEEP / CCTL.IVALL); warps 1..3 jump directly to BAR.SYNC 0.
    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 2, 0))  # P0 = (warp_id != 0)
    prog.emit(insn_bra("spin_bar", pred=0))

    # Only CTA 0, lane 0 signals peer_flag = epoch after system fence
    prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, 1, 0))  # P1 = (ctaid.x != 0)
    prog.emit(insn_bra("spin_wait_start", pred=1))
    prog.emit(insn_membar_sys())
    prog.emit(insn_ldc(32, prog.cbank_off("p_peer_flag"), width=MemWidth.B64))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.EQ, 3, 0))  # P1 = (lane == 0)
    prog.emit(insn_stg_e(32, 7, 6, width=MemWidth.B32, strong_sys=True, pred=1))

    # All 32 lanes of warp 0 poll *p_local_flag in lockstep until >= epoch
    prog.label("spin_wait_start")
    prog.emit(insn_ldc(34, prog.cbank_off("p_local_flag"), width=MemWidth.B64))
    prog.label("spin_poll_loop")
    prog.emit(insn_cctl_ivall())
    prog.emit(insn_ldg_e(40, 34, 6, width=MemWidth.B32))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 40, 7))
    prog.emit(insn_bra("spin_poll_done", pred=0))
    prog.emit(insn_nanosleep(64))
    prog.emit(insn_bra("spin_poll_loop"))

    prog.label("spin_poll_done")
    prog.emit(insn_membar_sys())
    prog.label("spin_bar")
    prog.emit(insn_bar_sync(0))

    # ---- Pass 1: res_out = local + peer + res -> STG + SMEM + sum_sq ----
    prog.emit(insn_mov_imm(8, 0))
    prog.emit(insn_ldc(32, prog.cbank_off("p_local"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(32, 1, 4, 32))
    prog.emit(insn_ldc(34, prog.cbank_off("p_peer"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))
    prog.emit(insn_ldc(36, prog.cbank_off("p_res"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(36, 1, 4, 36))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_bssy("ar1_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("ar1_done", pred=0))

    prog.label("ar1_loop")
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 32))
    prog.emit(insn_ldg_e(16, 38, 6, width=MemWidth.B128))
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 34))
    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.B128))
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 36))
    prog.emit(insn_ldg_e(24, 38, 6, width=MemWidth.B128))

    for k in range(4):
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(44, 24 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(45, 24 + k, 0x3244, RZ))
        prog.emit(insn_fadd(40, 40, 42))
        prog.emit(insn_fadd(41, 41, 43))
        prog.emit(insn_fadd(40, 40, 44))
        prog.emit(insn_fadd(41, 41, 45))
        prog.emit(insn_ffma(8, 40, 40, 8))
        prog.emit(insn_ffma(8, 41, 41, 8))
        prog.emit(insn_f2fp_bf16_pack(28 + k, 41, 40))

    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_sts_reg(12, 28, width=MemWidth.B128, offset=64))
    prog.emit(insn_ldc(38, prog.cbank_off("p_res_out"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(38, 1, 4, 38))
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 38))
    prog.emit(insn_stg_e(38, 28, 6, width=MemWidth.B128))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("ar1_loop", pred=0))

    prog.label("ar1_done")
    prog.emit(insn_bsync())
    prog.label("ar1_reconv")

    _emit_cta4_reduce_sum_to_inv_rms(
        prog, 8, 2, 3, 4, 6, 5, 8, 28, 29, 30, 31, "ar"
    )

    # ---- Pass 2: norm_out = SMEM * inv_rms * weight ----
    prog.emit(insn_ldc(32, prog.cbank_off("p_weight"), width=MemWidth.B64))
    prog.emit(insn_ldc(34, prog.cbank_off("p_norm_out"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_bssy("ar2_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("ar2_done", pred=0))

    prog.label("ar2_loop")
    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_lds_reg(16, 12, width=MemWidth.B128, offset=64))
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 32))
    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.B128))

    for k in range(4):
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))
        prog.emit(insn_fmul(40, 40, 8))
        prog.emit(insn_fmul(41, 41, 8))
        prog.emit(insn_fmul(40, 40, 42))
        prog.emit(insn_fmul(41, 41, 43))
        prog.emit(insn_f2fp_bf16_pack(28 + k, 41, 40))

    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 34))
    prog.emit(insn_stg_e(38, 28, 6, width=MemWidth.B128))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("ar2_loop", pred=0))

    prog.label("ar2_done")
    prog.emit(insn_bsync())
    prog.label("ar2_reconv")
    prog.emit(insn_exit())
    return prog.assemble()


__all__ = [
    "GLUE_MAX_H",
    "GLUE_THREADS_PER_CTA",
    "build_post_ffn_fused_chain_bf16_cubin",
    "build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin",
    "post_ffn_chain_smem_bytes",
]
