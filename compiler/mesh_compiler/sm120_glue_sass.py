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
    insn_iadd_reg,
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

from .hardware_model import NodeArch, RTX_5090_NODE, get_node_arch


def glue_max_h_for_node(
    node_arch: str | NodeArch = RTX_5090_NODE,
    *,
    buffers_in_smem: int = 2,
    header_bytes: int = 64,
) -> int:
    """Derive max hidden dimension H fitting ``buffers_in_smem`` BF16 rows in CU SRAM."""
    node = get_node_arch(node_arch)
    cu = node.primary_cu
    usable = max(0, cu.sram_per_cta(2) - header_bytes)
    raw_h = usable // max(1, buffers_in_smem * 2)
    aligned_h = (raw_h // 64) * 64
    isa_cap = 8192 if node.backend == "cuda_sm120" else aligned_h
    return min(aligned_h, isa_cap)


GLUE_THREADS_PER_CTA = 4 * RTX_5090_NODE.primary_cu.warp_size  # 4 warps
GLUE_MAX_H = glue_max_h_for_node(RTX_5090_NODE)


def post_ffn_chain_smem_bytes(h_dim: int) -> int:
    """Dynamic SMEM bytes: 64B warp-reduce header + align8(h_dim)*2 BF16 scratch."""
    return 64 + ((h_dim + 7) // 8) * 16


def dual_p2p_smem_bytes(h_dim: int) -> int:
    """Dynamic SMEM bytes: 64B warp-reduce header + 2 * align8(h_dim)*2 BF16 scratch."""
    return 64 + 2 * ((h_dim + 7) // 8) * 16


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
            KernelParam("has_scalar", "u32"),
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

    # Load layer_scalar (supports has_scalar=0 -> 1.0f, BF16, or FP32)
    prog.emit(insn_ldc(40, prog.cbank_off("has_scalar")))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 40, 0))
    prog.emit(insn_bra("load_scalar_ptr", pred=0))
    prog.emit(insn_mov_imm(10, 0x3F800000))
    prog.emit(insn_bra("pass1_start"))
    prog.label("load_scalar_ptr")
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


def _emit_common_glue_prologue(prog: SasserProgram) -> None:
    """Load descriptor UR6:UR7, thread/CTA/warp/lane IDs, h_bytes, eps, inv_h, UR4 smem."""
    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_shf_r_u32(2, 0, 5))
    prog.emit(insn_lop3_and_imm(3, 0, 0x1F))
    prog.emit(insn_ldc(4, prog.cbank_off("h_dim")))
    prog.emit(insn_imad_imm(4, 4, 2, RZ))
    prog.emit(insn_ldc(5, prog.cbank_off("eps_bits")))
    prog.emit(insn_ldc(6, prog.cbank_off("inv_h_bits")))
    prog.emit(insn_s2ur(5, SpecialReg.CGA_CTA_ID))
    prog.emit(insn_umov_imm(4, SM120_RESERVED_SMEM_BYTES))
    prog.emit(insn_ulea(4, 5, 4, 0x18))


def _emit_monotonic_spin_entry(prog: SasserProgram, *, skip_label: str) -> None:
    """Device-monotonic N_SLOTS=2 Entry Publish -> Entry Acquire (exact == g).

    Requires R56 = phase_mask (bit 0 enables entry), R1 = ctaid.x, R2 = warp_id,
    R3 = lane, and kernel params p_local_gen, p_local_pub_flag, p_peer_pub_flag.
    """
    prog.emit(insn_lop3_and_imm(40, 56, 1))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 40, 0))
    prog.emit(insn_bra(skip_label, pred=0))

    # Only warp 0 participates in publish/spin; warps 1..3 wait at CTA BAR.SYNC 0.
    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 2, 0))
    prog.emit(insn_bra("entry_bar", pred=0))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 1, 0))
    prog.emit(insn_bra("entry_bar", pred=0))

    # Warp 0 loads g = *local_gen + 1 uniformly; lane 0 updates *local_gen = g.
    prog.emit(insn_ldc(32, prog.cbank_off("p_local_gen"), width=MemWidth.B64))
    prog.emit(insn_ldg_e(7, 32, 6, width=MemWidth.B32, strong_sys=True))
    prog.emit(insn_iadd_imm(7, 7, 1))
    prog.emit(insn_lop3_and_imm(53, 7, 1))
    prog.emit(insn_imad_imm(41, 53, 4, RZ))

    prog.emit(insn_isetp_u32_imm(1, CmpOp.EQ, 3, 0))
    prog.emit(insn_stg_e(32, 7, 6, width=MemWidth.B32, strong_sys=True, pred=1))
    prog.emit(insn_membar_sys())
    prog.emit(insn_ldc(34, prog.cbank_off("p_peer_pub_flag"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(34, 41, 1, 34))
    prog.emit(insn_stg_e(34, 7, 6, width=MemWidth.B32, strong_sys=True, pred=1))

    # Exact generation equality (== g), NEVER >=, preventing future/stale aliasing.
    prog.emit(insn_ldc(36, prog.cbank_off("p_local_pub_flag"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(36, 41, 1, 36))
    prog.label("entry_poll_loop")
    prog.emit(insn_cctl_ivall())
    prog.emit(insn_ldg_e(40, 36, 6, width=MemWidth.B32, strong_sys=True))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.EQ, 40, 7))
    prog.emit(insn_bra("entry_poll_done", pred=0))
    prog.emit(insn_nanosleep(64))
    prog.emit(insn_bra("entry_poll_loop"))

    prog.label("entry_poll_done")
    prog.emit(insn_membar_sys())
    prog.label("entry_bar")
    prog.emit(insn_bar_sync(0))
    prog.label(skip_label)


def _emit_monotonic_spin_retire(prog: SasserProgram, *, label_name: str) -> None:
    """Explicit Exit Retire (peer_retire[slot] = g & spin local_retire[slot] == g)."""
    prog.label(label_name)
    prog.emit(insn_lop3_and_imm(40, 56, 4))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 40, 0))
    prog.emit(insn_bra("retire_skip", pred=0))

    prog.emit(insn_bar_sync(0))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 2, 0))
    prog.emit(insn_bra("retire_bar", pred=0))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 1, 0))
    prog.emit(insn_bra("retire_bar", pred=0))

    prog.emit(insn_ldc(32, prog.cbank_off("p_local_gen"), width=MemWidth.B64))
    prog.emit(insn_ldg_e(7, 32, 6, width=MemWidth.B32, strong_sys=True))
    prog.emit(insn_lop3_and_imm(53, 7, 1))
    prog.emit(insn_imad_imm(41, 53, 4, RZ))

    prog.emit(insn_membar_sys())
    prog.emit(insn_ldc(34, prog.cbank_off("p_peer_retire_flag"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(34, 41, 1, 34))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.EQ, 3, 0))
    prog.emit(insn_stg_e(34, 7, 6, width=MemWidth.B32, strong_sys=True, pred=1))

    prog.emit(insn_ldc(36, prog.cbank_off("p_local_retire_flag"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(36, 41, 1, 36))
    prog.label("retire_poll_loop")
    prog.emit(insn_cctl_ivall())
    prog.emit(insn_ldg_e(40, 36, 6, width=MemWidth.B32, strong_sys=True))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.EQ, 40, 7))
    prog.emit(insn_bra("retire_poll_done", pred=0))
    prog.emit(insn_nanosleep(64))
    prog.emit(insn_bra("retire_poll_loop"))

    prog.label("retire_poll_done")
    prog.emit(insn_membar_sys())
    prog.label("retire_bar")
    prog.emit(insn_bar_sync(0))
    prog.label("retire_skip")
    prog.emit(insn_exit())


def _emit_tp2_p2p_ar_rmsnorm_compute(
    prog: SasserProgram,
    *,
    has_slot_offset: bool,
    done_label: str,
) -> None:
    """Shared TP=2 P2P AllReduce + Residual Add + RMSNorm compute body."""
    if has_slot_offset:
        prog.emit(insn_ldc(32, prog.cbank_off("p_local_gen"), width=MemWidth.B64))
        prog.emit(insn_ldg_e(7, 32, 6, width=MemWidth.B32, strong_sys=True))
        prog.emit(insn_lop3_and_imm(53, 7, 1))
        prog.emit(insn_ldc(57, prog.cbank_off("slot_stride_bytes")))

    prog.emit(insn_mov_imm(8, 0))
    prog.emit(insn_ldc(32, prog.cbank_off("p_local"), width=MemWidth.B64))
    prog.emit(insn_ldc(34, prog.cbank_off("p_peer"), width=MemWidth.B64))
    if has_slot_offset:
        prog.emit(insn_imad_wide_u32_reg(32, 53, 57, 32))
        prog.emit(insn_imad_wide_u32_reg(34, 53, 57, 34))
    prog.emit(insn_imad_wide_u32_reg(32, 1, 4, 32))
    prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))
    prog.emit(insn_ldc(36, prog.cbank_off("p_res"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(36, 1, 4, 36))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_bssy("ar1_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("ar1_done", pred=0))

    prog.label("ar1_loop")
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 34))
    prog.emit(insn_ldg_e(20, 38, 6, width=MemWidth.B128, strong_sys=True))
    prog.emit(insn_imad_wide_u32_imm(38, 11, 1, 32))
    prog.emit(insn_ldg_e(16, 38, 6, width=MemWidth.B128))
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
    prog.emit(insn_bra(done_label))


@lru_cache(maxsize=2)
def build_tp2_p2p_ar_rmsnorm_legacy_spin_bf16_cubin() -> AssembledCubin:
    """Legacy scalar-epoch spin-poll TP=2 P2P AllReduce + Residual + RMSNorm (BF16)."""
    prog = SasserProgram(
        name="sass_tp2_p2p_ar_rmsnorm_legacy_spin_bf16",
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
    _emit_common_glue_prologue(prog)
    prog.emit(insn_ldc(7, prog.cbank_off("epoch")))

    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 2, 0))
    prog.emit(insn_bra("spin_bar", pred=0))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, 1, 0))
    prog.emit(insn_bra("spin_wait_start", pred=1))
    prog.emit(insn_membar_sys())
    prog.emit(insn_ldc(32, prog.cbank_off("p_peer_flag"), width=MemWidth.B64))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.EQ, 3, 0))
    prog.emit(insn_stg_e(32, 7, 6, width=MemWidth.B32, strong_sys=True, pred=1))

    prog.label("spin_wait_start")
    prog.emit(insn_ldc(34, prog.cbank_off("p_local_flag"), width=MemWidth.B64))
    prog.label("spin_poll_loop")
    prog.emit(insn_cctl_ivall())
    prog.emit(insn_ldg_e(40, 34, 6, width=MemWidth.B32, strong_sys=True))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.EQ, 40, 7))
    prog.emit(insn_bra("spin_poll_done", pred=0))
    prog.emit(insn_nanosleep(64))
    prog.emit(insn_bra("spin_poll_loop"))

    prog.label("spin_poll_done")
    prog.emit(insn_membar_sys())
    prog.label("spin_bar")
    prog.emit(insn_bar_sync(0))

    _emit_tp2_p2p_ar_rmsnorm_compute(prog, has_slot_offset=False, done_label="legacy_done")
    prog.label("legacy_done")
    prog.emit(insn_exit())
    return prog.assemble()


@lru_cache(maxsize=2)
def build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin() -> AssembledCubin:
    """Replay-safe device-monotonic N_SLOTS=2 spin-poll TP=2 P2P AR+Residual+RMSNorm.

    Implements full 2-phase rendezvous:
      Publish(slot, gen) -> Acquire(slot, gen) [exact ==] -> Consume -> Retire(slot, gen).
    100% CUDA-graph capturable across consecutive replays with zero host epoch scalar.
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
            KernelParam("p_local_gen", "u64"),
            KernelParam("p_local_pub_flag", "u64"),
            KernelParam("p_peer_pub_flag", "u64"),
            KernelParam("p_local_retire_flag", "u64"),
            KernelParam("p_peer_retire_flag", "u64"),
            KernelParam("h_dim", "u32"),
            KernelParam("eps_bits", "u32"),
            KernelParam("inv_h_bits", "u32"),
            KernelParam("slot_stride_bytes", "u32"),
            KernelParam("phase_mask", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(GLUE_THREADS_PER_CTA, 1, 1),
    )
    _emit_common_glue_prologue(prog)
    prog.emit(insn_ldc(56, prog.cbank_off("phase_mask")))

    _emit_monotonic_spin_entry(prog, skip_label="entry_skip")

    prog.emit(insn_lop3_and_imm(40, 56, 2))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 40, 0))
    prog.emit(insn_bra("phase_retire", pred=0))

    _emit_tp2_p2p_ar_rmsnorm_compute(prog, has_slot_offset=True, done_label="phase_retire")
    _emit_monotonic_spin_retire(prog, label_name="phase_retire")
    return prog.assemble()


def _emit_dual_p2p_norm_post_ffn_compute(
    prog: SasserProgram,
    *,
    has_slot_offset: bool,
    done_label: str,
    has_peer: bool = True,
) -> None:
    """Shared dual-payload P2P AR + dual RMSNorm + post-FFN + scalar + next-norm body."""
    if has_slot_offset:
        prog.emit(insn_ldc(32, prog.cbank_off("p_local_gen"), width=MemWidth.B64))
        prog.emit(insn_ldg_e(7, 32, 6, width=MemWidth.B32, strong_sys=True))
        prog.emit(insn_lop3_and_imm(53, 7, 1))
        prog.emit(insn_ldc(57, prog.cbank_off("slot_stride_bytes")))

    prog.emit(insn_ldc(52, prog.cbank_off("has_next_norm")))

    # Load layer_scalar (supports has_scalar=0 -> 1.0f, BF16, or FP32)
    prog.emit(insn_ldc(40, prog.cbank_off("has_scalar")))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 40, 0))
    prog.emit(insn_bra("load_scalar_ptr", pred=0))
    prog.emit(insn_mov_imm(10, 0x3F800000))  # 1.0f
    prog.emit(insn_bra("dual_p1_start"))
    prog.label("load_scalar_ptr")
    prog.emit(insn_ldc(32, prog.cbank_off("p_scalar"), width=MemWidth.B64))
    prog.emit(insn_ldc(40, prog.cbank_off("scalar_is_bf16")))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 40, 0))
    prog.emit(insn_bra("dual_scalar_f32", pred=0))
    prog.emit(insn_ldg_e(10, 32, 6, width=MemWidth.U16))
    prog.emit(insn_prmt_imm(10, 10, 0x1044, RZ))
    prog.emit(insn_bra("dual_p1_start"))
    prog.label("dual_scalar_f32")
    prog.emit(insn_ldg_e(10, 32, 6, width=MemWidth.B32))

    # =========================================================================
    # PASS 1: x1 = BF16(h1_local + h1_peer), x2 = BF16(h2_local + h2_peer)
    # =========================================================================
    prog.label("dual_p1_start")
    prog.emit(insn_mov_imm(8, 0))
    prog.emit(insn_mov_imm(9, 0))
    prog.emit(insn_ldc(32, prog.cbank_off("p_h1_local"), width=MemWidth.B64))
    prog.emit(insn_ldc(36, prog.cbank_off("p_h2_local"), width=MemWidth.B64))
    if has_peer:
        prog.emit(insn_ldc(34, prog.cbank_off("p_h1_peer"), width=MemWidth.B64))
        prog.emit(insn_ldc(38, prog.cbank_off("p_h2_peer"), width=MemWidth.B64))
    if has_slot_offset:
        prog.emit(insn_imad_wide_u32_reg(32, 53, 57, 32))
        prog.emit(insn_imad_wide_u32_reg(36, 53, 57, 36))
        if has_peer:
            prog.emit(insn_imad_wide_u32_reg(34, 53, 57, 34))
            prog.emit(insn_imad_wide_u32_reg(38, 53, 57, 38))
    prog.emit(insn_imad_wide_u32_reg(32, 1, 4, 32))
    prog.emit(insn_imad_wide_u32_reg(36, 1, 4, 36))
    if has_peer:
        prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))
        prog.emit(insn_imad_wide_u32_reg(38, 1, 4, 38))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_bssy("dp1_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("dp1_done", pred=0))

    prog.label("dp1_loop")
    if has_peer:
        prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 34))
        prog.emit(insn_ldg_e(20, 50, 6, width=MemWidth.B128, strong_sys=True))
        prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 38))
        prog.emit(insn_ldg_e(28, 50, 6, width=MemWidth.B128, strong_sys=True))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 32))
    prog.emit(insn_ldg_e(16, 50, 6, width=MemWidth.B128))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 36))
    prog.emit(insn_ldg_e(24, 50, 6, width=MemWidth.B128))

    for k in range(4):
        # Branch 1 (optional AR + BF16 pack) + sum_sq_1
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        if has_peer:
            prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))
            prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))
            prog.emit(insn_fadd(40, 40, 42))
            prog.emit(insn_fadd(41, 41, 43))
            prog.emit(insn_f2fp_bf16_pack(16 + k, 41, 40))
            prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
            prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        prog.emit(insn_ffma(8, 40, 40, 8))
        prog.emit(insn_ffma(8, 41, 41, 8))
        # Branch 2 (optional AR + BF16 pack) + sum_sq_2
        prog.emit(insn_prmt_imm(40, 24 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 24 + k, 0x3244, RZ))
        if has_peer:
            prog.emit(insn_prmt_imm(42, 28 + k, 0x1044, RZ))
            prog.emit(insn_prmt_imm(43, 28 + k, 0x3244, RZ))
            prog.emit(insn_fadd(40, 40, 42))
            prog.emit(insn_fadd(41, 41, 43))
            prog.emit(insn_f2fp_bf16_pack(24 + k, 41, 40))
            prog.emit(insn_prmt_imm(40, 24 + k, 0x1044, RZ))
            prog.emit(insn_prmt_imm(41, 24 + k, 0x3244, RZ))
        prog.emit(insn_ffma(9, 40, 40, 9))
        prog.emit(insn_ffma(9, 41, 41, 9))

    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_sts_reg(12, 16, width=MemWidth.B128, offset=64))
    prog.emit(insn_iadd_reg(12, 12, 4))
    prog.emit(insn_sts_reg(12, 24, width=MemWidth.B128, offset=64))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("dp1_loop", pred=0))

    prog.label("dp1_done")
    prog.emit(insn_bsync())
    prog.label("dp1_reconv")

    _emit_cta4_reduce_sum_to_inv_rms(
        prog, 8, 2, 3, 4, 6, 5, 8, 28, 29, 30, 31, "dp1_a"
    )
    _emit_cta4_reduce_sum_to_inv_rms(
        prog, 9, 2, 3, 4, 6, 5, 9, 28, 29, 30, 31, "dp1_b"
    )

    # =========================================================================
    # PASS 2: s = BF16(RMSNorm(x1, w1) + RMSNorm(x2, w2)) -> SMEM[64 + off]
    # =========================================================================
    prog.emit(insn_mov_imm(48, 0))
    prog.emit(insn_ldc(32, prog.cbank_off("p_w1"), width=MemWidth.B64))
    prog.emit(insn_ldc(34, prog.cbank_off("p_w2"), width=MemWidth.B64))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_bssy("dp2_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("dp2_done", pred=0))

    prog.label("dp2_loop")
    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_lds_reg(16, 12, width=MemWidth.B128, offset=64))
    prog.emit(insn_iadd_reg(12, 12, 4))
    prog.emit(insn_lds_reg(20, 12, width=MemWidth.B128, offset=64))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 32))
    prog.emit(insn_ldg_e(24, 50, 6, width=MemWidth.B128))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 34))
    prog.emit(insn_ldg_e(28, 50, 6, width=MemWidth.B128))

    for k in range(4):
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(42, 24 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 24 + k, 0x3244, RZ))
        prog.emit(insn_fmul(40, 40, 8))
        prog.emit(insn_fmul(41, 41, 8))
        prog.emit(insn_fmul(40, 40, 42))
        prog.emit(insn_fmul(41, 41, 43))
        prog.emit(insn_f2fp_bf16_pack(46, 41, 40))

        prog.emit(insn_prmt_imm(40, 20 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 20 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(42, 28 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 28 + k, 0x3244, RZ))
        prog.emit(insn_fmul(40, 40, 9))
        prog.emit(insn_fmul(41, 41, 9))
        prog.emit(insn_fmul(40, 40, 42))
        prog.emit(insn_fmul(41, 41, 43))
        prog.emit(insn_f2fp_bf16_pack(47, 41, 40))

        prog.emit(insn_prmt_imm(40, 46, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 46, 0x3244, RZ))
        prog.emit(insn_prmt_imm(42, 47, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 47, 0x3244, RZ))
        prog.emit(insn_fadd(40, 40, 42))
        prog.emit(insn_fadd(41, 41, 43))
        prog.emit(insn_f2fp_bf16_pack(16 + k, 41, 40))
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        prog.emit(insn_ffma(48, 40, 40, 48))
        prog.emit(insn_ffma(48, 41, 41, 48))

    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_sts_reg(12, 16, width=MemWidth.B128, offset=64))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("dp2_loop", pred=0))

    prog.label("dp2_done")
    prog.emit(insn_bsync())
    prog.label("dp2_reconv")

    _emit_cta4_reduce_sum_to_inv_rms(
        prog, 48, 2, 3, 4, 6, 5, 48, 28, 29, 30, 31, "dp2"
    )

    # =========================================================================
    # PASS 3: y = BF16((s * inv_rms_post * w_post + residual) * layer_scalar)
    # =========================================================================
    prog.emit(insn_mov_imm(49, 0))
    prog.emit(insn_ldc(32, prog.cbank_off("p_w_post"), width=MemWidth.B64))
    prog.emit(insn_ldc(34, prog.cbank_off("p_res"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))
    prog.emit(insn_ldc(36, prog.cbank_off("p_out_res"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(36, 1, 4, 36))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_bssy("dp3_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("dp3_done", pred=0))

    prog.label("dp3_loop")
    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_lds_reg(16, 12, width=MemWidth.B128, offset=64))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 32))
    prog.emit(insn_ldg_e(20, 50, 6, width=MemWidth.B128))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 34))
    prog.emit(insn_ldg_e(24, 50, 6, width=MemWidth.B128))

    for k in range(4):
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(44, 24 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(45, 24 + k, 0x3244, RZ))
        prog.emit(insn_fmul(40, 40, 48))
        prog.emit(insn_fmul(41, 41, 48))
        prog.emit(insn_ffma(40, 40, 42, 44))
        prog.emit(insn_ffma(41, 41, 43, 45))
        prog.emit(insn_fmul(40, 40, 10))
        prog.emit(insn_fmul(41, 41, 10))
        prog.emit(insn_f2fp_bf16_pack(28 + k, 41, 40))
        prog.emit(insn_prmt_imm(40, 28 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 28 + k, 0x3244, RZ))
        prog.emit(insn_ffma(49, 40, 40, 49))
        prog.emit(insn_ffma(49, 41, 41, 49))

    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 36))
    prog.emit(insn_stg_e(50, 28, 6, width=MemWidth.B128))
    prog.emit(insn_sts_reg(12, 28, width=MemWidth.B128, offset=64))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("dp3_loop", pred=0))

    prog.label("dp3_done")
    prog.emit(insn_bsync())
    prog.label("dp3_reconv")

    # =========================================================================
    # PASS 4 (optional): z = RMSNorm(y, w_next, eps) -> out_next[m]
    # =========================================================================
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 52, 0))
    prog.emit(insn_bra(done_label, pred=0))

    _emit_cta4_reduce_sum_to_inv_rms(
        prog, 49, 2, 3, 4, 6, 5, 49, 28, 29, 30, 31, "dp3"
    )

    prog.emit(insn_ldc(32, prog.cbank_off("p_w_next"), width=MemWidth.B64))
    prog.emit(insn_ldc(34, prog.cbank_off("p_out_next"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_bssy("dp4_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_bra("dp4_done", pred=0))

    prog.label("dp4_loop")
    prog.emit(insn_lea_ur(12, 11, 4, 0))
    prog.emit(insn_lds_reg(16, 12, width=MemWidth.B128, offset=64))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 32))
    prog.emit(insn_ldg_e(20, 50, 6, width=MemWidth.B128))

    for k in range(4):
        prog.emit(insn_prmt_imm(40, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(41, 16 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(42, 20 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(43, 20 + k, 0x3244, RZ))
        prog.emit(insn_fmul(40, 40, 49))
        prog.emit(insn_fmul(41, 41, 49))
        prog.emit(insn_fmul(40, 40, 42))
        prog.emit(insn_fmul(41, 41, 43))
        prog.emit(insn_f2fp_bf16_pack(28 + k, 41, 40))

    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 34))
    prog.emit(insn_stg_e(50, 28, 6, width=MemWidth.B128))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("dp4_loop", pred=0))

    prog.label("dp4_done")
    prog.emit(insn_bsync())
    prog.label("dp4_reconv")
    prog.emit(insn_bra(done_label))


@lru_cache(maxsize=2)
def build_dual_p2p_ar_norm_post_ffn_bf16_cubin() -> AssembledCubin:
    """Stage 4a: Dual-payload P2P AR + Dual RMSNorm + Post-FFN + Next Input Norm (BF16).

    Grid: (M, 1, 1), Block: (128, 1, 1), Dynamic SMEM: dual_p2p_smem_bytes(H).
    """
    prog = SasserProgram(
        name="sass_dual_p2p_ar_norm_post_ffn_bf16",
        params=[
            KernelParam("p_h1_local", "u64"),
            KernelParam("p_h1_peer", "u64"),
            KernelParam("p_h2_local", "u64"),
            KernelParam("p_h2_peer", "u64"),
            KernelParam("p_res", "u64"),
            KernelParam("p_w1", "u64"),
            KernelParam("p_w2", "u64"),
            KernelParam("p_w_post", "u64"),
            KernelParam("p_scalar", "u64"),
            KernelParam("p_w_next", "u64"),
            KernelParam("p_out_res", "u64"),
            KernelParam("p_out_next", "u64"),
            KernelParam("h_dim", "u32"),
            KernelParam("eps_bits", "u32"),
            KernelParam("inv_h_bits", "u32"),
            KernelParam("has_next_norm", "u32"),
            KernelParam("has_scalar", "u32"),
            KernelParam("scalar_is_bf16", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(GLUE_THREADS_PER_CTA, 1, 1),
    )
    _emit_common_glue_prologue(prog)
    _emit_dual_p2p_norm_post_ffn_compute(
        prog, has_slot_offset=False, done_label="dual_ev_done"
    )
    prog.label("dual_ev_done")
    prog.emit(insn_exit())
    return prog.assemble()


@lru_cache(maxsize=2)
def build_dual_norm_post_ffn_bf16_cubin() -> AssembledCubin:
    """Single-launch Dual RMSNorm + Post-FFN + Scalar + Next Input Norm (already-reduced BF16).

    Grid: (M, 1, 1), Block: (128, 1, 1), Dynamic SMEM: dual_p2p_smem_bytes(H).
    """
    prog = SasserProgram(
        name="sass_dual_norm_post_ffn_bf16",
        params=[
            KernelParam("p_h1_local", "u64"),
            KernelParam("p_h2_local", "u64"),
            KernelParam("p_res", "u64"),
            KernelParam("p_w1", "u64"),
            KernelParam("p_w2", "u64"),
            KernelParam("p_w_post", "u64"),
            KernelParam("p_scalar", "u64"),
            KernelParam("p_w_next", "u64"),
            KernelParam("p_out_res", "u64"),
            KernelParam("p_out_next", "u64"),
            KernelParam("h_dim", "u32"),
            KernelParam("eps_bits", "u32"),
            KernelParam("inv_h_bits", "u32"),
            KernelParam("has_next_norm", "u32"),
            KernelParam("has_scalar", "u32"),
            KernelParam("scalar_is_bf16", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(GLUE_THREADS_PER_CTA, 1, 1),
    )
    _emit_common_glue_prologue(prog)
    _emit_dual_p2p_norm_post_ffn_compute(
        prog, has_slot_offset=False, done_label="dual_local_done", has_peer=False
    )
    prog.label("dual_local_done")
    prog.emit(insn_exit())
    return prog.assemble()


@lru_cache(maxsize=2)
def build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin() -> AssembledCubin:
    """Stage 4b: Replay-safe device-monotonic N_SLOTS=2 spin-poll dual P2P + post-FFN.

    Implements full 2-phase rendezvous:
      Publish(slot, gen) -> Acquire(slot, gen) [exact ==] -> Consume -> Retire(slot, gen).
    Grid: (M, 1, 1) for M==1 (phase_mask=7) or 3-phase capture-safe launches for M>1.
    """
    prog = SasserProgram(
        name="sass_dual_p2p_ar_norm_post_ffn_spin_bf16",
        params=[
            KernelParam("p_h1_local", "u64"),
            KernelParam("p_h1_peer", "u64"),
            KernelParam("p_h2_local", "u64"),
            KernelParam("p_h2_peer", "u64"),
            KernelParam("p_res", "u64"),
            KernelParam("p_w1", "u64"),
            KernelParam("p_w2", "u64"),
            KernelParam("p_w_post", "u64"),
            KernelParam("p_scalar", "u64"),
            KernelParam("p_w_next", "u64"),
            KernelParam("p_out_res", "u64"),
            KernelParam("p_out_next", "u64"),
            KernelParam("p_local_gen", "u64"),
            KernelParam("p_local_pub_flag", "u64"),
            KernelParam("p_peer_pub_flag", "u64"),
            KernelParam("p_local_retire_flag", "u64"),
            KernelParam("p_peer_retire_flag", "u64"),
            KernelParam("h_dim", "u32"),
            KernelParam("eps_bits", "u32"),
            KernelParam("inv_h_bits", "u32"),
            KernelParam("has_next_norm", "u32"),
            KernelParam("has_scalar", "u32"),
            KernelParam("scalar_is_bf16", "u32"),
            KernelParam("slot_stride_bytes", "u32"),
            KernelParam("phase_mask", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(GLUE_THREADS_PER_CTA, 1, 1),
    )
    _emit_common_glue_prologue(prog)
    prog.emit(insn_ldc(56, prog.cbank_off("phase_mask")))

    _emit_monotonic_spin_entry(prog, skip_label="entry_skip")

    prog.emit(insn_lop3_and_imm(40, 56, 2))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 40, 0))
    prog.emit(insn_bra("phase_retire", pred=0))

    _emit_dual_p2p_norm_post_ffn_compute(
        prog, has_slot_offset=True, done_label="phase_retire"
    )
    _emit_monotonic_spin_retire(prog, label_name="phase_retire")
    return prog.assemble()


@lru_cache(maxsize=2)
def build_stage_dual_p2p_slot_bf16_cubin() -> AssembledCubin:
    """Stage (h1, h2) into IPC ping-pong slot ``((*local_gen + 1) & 1)`` before Publish."""
    prog = SasserProgram(
        name="sass_stage_dual_p2p_slot_bf16",
        params=[
            KernelParam("p_h1_src", "u64"),
            KernelParam("p_h2_src", "u64"),
            KernelParam("p_h1_dst", "u64"),
            KernelParam("p_h2_dst", "u64"),
            KernelParam("p_local_gen", "u64"),
            KernelParam("h_bytes", "u32"),
            KernelParam("slot_stride_bytes", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(GLUE_THREADS_PER_CTA, 1, 1),
    )
    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_ldc(4, prog.cbank_off("h_bytes")))
    prog.emit(insn_ldc(10, prog.cbank_off("slot_stride_bytes")))

    prog.emit(insn_ldc(32, prog.cbank_off("p_local_gen"), width=MemWidth.B64))
    prog.emit(insn_ldg_e(7, 32, 6, width=MemWidth.B32, strong_sys=True))
    prog.emit(insn_iadd_imm(7, 7, 1))
    prog.emit(insn_lop3_and_imm(9, 7, 1))

    prog.emit(insn_ldc(32, prog.cbank_off("p_h1_src"), width=MemWidth.B64))
    prog.emit(insn_ldc(34, prog.cbank_off("p_h2_src"), width=MemWidth.B64))
    prog.emit(insn_ldc(36, prog.cbank_off("p_h1_dst"), width=MemWidth.B64))
    prog.emit(insn_ldc(38, prog.cbank_off("p_h2_dst"), width=MemWidth.B64))

    prog.emit(insn_imad_wide_u32_reg(36, 9, 10, 36))
    prog.emit(insn_imad_wide_u32_reg(38, 9, 10, 38))
    prog.emit(insn_imad_wide_u32_reg(32, 1, 4, 32))
    prog.emit(insn_imad_wide_u32_reg(34, 1, 4, 34))
    prog.emit(insn_imad_wide_u32_reg(36, 1, 4, 36))
    prog.emit(insn_imad_wide_u32_reg(38, 1, 4, 38))

    prog.emit(insn_imad_imm(11, 0, 16, RZ))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 4))
    prog.emit(insn_exit(pred=0))

    prog.label("stage_loop")
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 32))
    prog.emit(insn_ldg_e(16, 50, 6, width=MemWidth.B128))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 34))
    prog.emit(insn_ldg_e(20, 50, 6, width=MemWidth.B128))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 36))
    prog.emit(insn_stg_e(50, 16, 6, width=MemWidth.B128))
    prog.emit(insn_imad_wide_u32_imm(50, 11, 1, 38))
    prog.emit(insn_stg_e(50, 20, 6, width=MemWidth.B128))

    prog.emit(insn_iadd_imm(11, 11, GLUE_THREADS_PER_CTA * 16))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 4))
    prog.emit(insn_bra("stage_loop", pred=0))
    prog.emit(insn_exit())
    return prog.assemble()


__all__ = [
    "GLUE_MAX_H",
    "GLUE_THREADS_PER_CTA",
    "build_dual_norm_post_ffn_bf16_cubin",
    "build_dual_p2p_ar_norm_post_ffn_bf16_cubin",
    "build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin",
    "build_post_ffn_fused_chain_bf16_cubin",
    "build_stage_dual_p2p_slot_bf16_cubin",
    "build_tp2_p2p_ar_rmsnorm_legacy_spin_bf16_cubin",
    "build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin",
    "dual_p2p_smem_bytes",
    "post_ffn_chain_smem_bytes",
]
