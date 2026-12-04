# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct SM120 (sm_120a) literal-SASS kernel generators for stereotypical LLM bottlenecks.

Each builder emits a standalone SM120 ELF64 cubin purely from Python via
``SasserProgram`` (zero ``ptxas`` / zero ``nvcc`` / zero PyTorch Inductor):
  1. ``build_fused_add_rmsnorm_bf16_cubin``: fused residual add + RMSNorm (BF16).
  2. ``build_skinny_gemv_bf16_cubin(m_unroll)``: warp-parallel M=1..4 BF16 GEMV
     with FP32 accumulation and M-way weight-load reuse.
  3. ``build_tp2_p2p_ar_rmsnorm_bf16_cubin``: fused 2-GPU P2P peer-buffer reduce
     (LDG.E.128.STRONG.SYS) + residual add + RMSNorm (BF16).
"""

from __future__ import annotations

from functools import lru_cache

from .sm120_assembler import AssembledCubin, KernelParam, SasserProgram
from .sm120_vreg_ir import compose_vreg_row_pipeline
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
    insn_fadd,
    insn_ffma,
    insn_fmul_imm,
    insn_fsetp_geu_abs_imm,
    insn_iadd64_imm,
    insn_iadd_imm,
    insn_imad_imm,
    insn_imad_wide_u32_imm,
    insn_imad_wide_u32_reg,
    insn_isetp_u32_imm,
    insn_isetp_u32_reg,
    insn_ldc,
    insn_ldcu,
    insn_ldg_e,
    insn_lds_ur,
    insn_lea_ur,
    insn_lop3_and_imm,
    insn_mov_imm,
    insn_mov_reg,
    insn_mufu_rsq,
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

# IEEE-754 bit patterns used for subnormal-safe MUFU.RSQ
_F32_MIN_NORMAL_BITS = 0x00800000  # 1.17549435e-38f
_F32_SCALE_UP_BITS = 0x4B800000  # 2^24 = 16777216.0f
_F32_SCALE_SQRT_BITS = 0x45800000  # 2^12 = 4096.0f


def _emit_warp_reduce_sum(prog: SasserProgram, r_acc: int, r_tmp: int) -> None:
    """In-warp butterfly sum reduction across all 32 lanes (all lanes receive total)."""
    for delta in (16, 8, 4, 2, 1):
        prog.emit(insn_shfl_bfly(r_tmp, r_acc, delta))
        prog.emit(insn_fadd(r_acc, r_acc, r_tmp))


def _emit_safe_rsqrt(prog: SasserProgram, r_dst: int, r_val: int, p_norm: int) -> None:
    """Subnormal-safe reciprocal square root matching ptxas rsqrt.approx.f32."""
    prog.emit(insn_fsetp_geu_abs_imm(p_norm, r_val, _F32_MIN_NORMAL_BITS))
    prog.emit(insn_fmul_imm(r_val, r_val, _F32_SCALE_UP_BITS, pred=p_norm, neg=True))
    prog.emit(insn_mufu_rsq(r_dst, r_val))
    prog.emit(insn_fmul_imm(r_dst, r_dst, _F32_SCALE_SQRT_BITS, pred=p_norm, neg=True))


@lru_cache(maxsize=4)
def build_vreg_fused_add_rmsnorm_bf16_cubin() -> AssembledCubin:
    """Kernel 1 (VRegIR): Fused residual += x; y = rmsnorm(residual, weight, eps) in BF16.

    Compiled via ``sm120_vreg_ir.compose_vreg_row_pipeline`` with zero hardcoded
    physical registers (32 cubin regs vs 40 hand-scheduled).
    Grid: (M, 1, 1), Block: (128, 1, 1) (4 warps).
    Requires H % 8 == 0 and 16-byte aligned contiguous row pointers.
    """
    return compose_vreg_row_pipeline(
        "sass_fused_add_rmsnorm_bf16",
        ("add", "rmsnorm"),
        emit_res_out=True,
    )


def build_fused_add_rmsnorm_bf16_cubin() -> AssembledCubin:
    """Kernel 1: Fused residual += x; y = rmsnorm(residual, weight, eps) in BF16."""
    return build_vreg_fused_add_rmsnorm_bf16_cubin()


@lru_cache(maxsize=8)
def build_skinny_gemv_bf16_cubin(m_unroll: int = 1) -> AssembledCubin:
    """Kernel 2: Warp-parallel M=1..4 BF16 GEMV with FP32 accumulation & weight reuse.

    Computes Y[M, N] = X[M, K] @ W[N, K]^T for M == m_unroll in {1, 2, 3, 4}.
    Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1) (4 warps, 1 output column/warp).
    Zero shared memory, zero CTA barriers!
    """
    if m_unroll not in (1, 2, 3, 4):
        raise ValueError(f"m_unroll must be 1..4, got {m_unroll}")

    prog = SasserProgram(
        name=f"sass_skinny_gemv_bf16_m{m_unroll}",
        params=[
            KernelParam("p_x", "u64"),
            KernelParam("p_w", "u64"),
            KernelParam("p_y", "u64"),
            KernelParam("n_out", "u32"),
            KernelParam("k_vecs", "u32"),  # K // 8
            KernelParam("k_bytes", "u32"),  # K * 2
        ],
        user_smem_bytes=0,
        required_block_dim=(128, 1, 1),
    )

    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))  # R0 = tid
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))  # R1 = ctaid.x
    prog.emit(insn_shf_r_u32(2, 0, 5))  # R2 = warp_id (0..3)
    prog.emit(insn_lop3_and_imm(3, 0, 0x1F))  # R3 = lane_id (0..31)
    prog.emit(insn_imad_imm(4, 1, 4, 2))  # R4 = n_idx = ctaid.x * 4 + warp_id

    prog.emit(insn_ldc(5, prog.cbank_off("n_out")))  # R5 = N
    prog.emit(insn_ldc(6, prog.cbank_off("k_vecs")))  # R6 = K // 8
    prog.emit(insn_ldc(7, prog.cbank_off("k_bytes")))  # R7 = K * 2

    # Warp-uniform OOB exit for N % 4 != 0
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 4, 5))
    prog.emit(insn_exit(pred=0))

    # W cursor: R8:R9 = p_w + n_idx * K_bytes + lane_id * 16
    prog.emit(insn_ldc(8, prog.cbank_off("p_w"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(8, 4, 7, 8))
    prog.emit(insn_imad_wide_u32_imm(8, 3, 16, 8))

    # X cursors per token m=0..m_unroll-1 (even-aligned pairs!)
    x_ptrs = (10, 12, 14, 32)
    prog.emit(insn_ldc(x_ptrs[0], prog.cbank_off("p_x"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(x_ptrs[0], 3, 16, x_ptrs[0]))
    for m in range(1, m_unroll):
        # x_ptr[m] = x_ptr[m - 1] + 1 * K_bytes
        prog.emit(insn_imad_wide_u32_imm(x_ptrs[m], 7, 1, x_ptrs[m - 1]))

    # Loop counter & FP32 accumulators R25..R28
    prog.emit(insn_mov_reg(24, 3))  # R24 = k_vec = lane_id
    accs = (25, 26, 27, 28)
    for m in range(m_unroll):
        prog.emit(insn_mov_imm(accs[m], 0))

    # Reconverge warp lanes after K-loop for non-256-multiple K (e.g., K=120)
    prog.emit(insn_bssy("gemv_reconv"))
    # Tail lanes (lane_id >= K_vecs) skip K-loop with acc=0 and join warp reduction
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 24, 6))
    prog.emit(insn_bra("gemv_reduce", pred=0))

    prog.label("gemv_loop")
    # Load 8 BF16 weights ONCE and unpack to FP32 in R36..R43 for M-way reuse!
    prog.emit(insn_ldg_e(16, 8, 6, width=MemWidth.B128))  # R16..R19 = W[8]
    for k in range(4):
        prog.emit(insn_prmt_imm(36 + 2 * k, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(36 + 2 * k + 1, 16 + k, 0x3244, RZ))

    for m in range(m_unroll):
        prog.emit(insn_ldg_e(20, x_ptrs[m], 6, width=MemWidth.B128))  # R20..R23 = X[m, 8]
        for k in range(4):
            prog.emit(insn_prmt_imm(29, 20 + k, 0x1044, RZ))
            prog.emit(insn_prmt_imm(30, 20 + k, 0x3244, RZ))
            prog.emit(insn_ffma(accs[m], 29, 36 + 2 * k, accs[m]))
            prog.emit(insn_ffma(accs[m], 30, 36 + 2 * k + 1, accs[m]))
        prog.emit(insn_iadd64_imm(x_ptrs[m], x_ptrs[m], 512))  # 32 * 16 bytes

    prog.emit(insn_iadd64_imm(8, 8, 512))
    prog.emit(insn_iadd_imm(24, 24, 32))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 24, 6))
    prog.emit(insn_bra("gemv_loop", pred=0))

    prog.label("gemv_reduce")
    prog.emit(insn_bsync())
    prog.label("gemv_reconv")
    for m in range(m_unroll):
        _emit_warp_reduce_sum(prog, accs[m], 29)

    # Only lane 0 stores Y[m, n_idx]
    prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, 3, 0))
    prog.emit(insn_exit(pred=1))

    prog.emit(insn_ldc(10, prog.cbank_off("p_y"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(10, 4, 2, 10))  # &Y[0, n_idx]
    for m in range(m_unroll):
        prog.emit(insn_f2fp_bf16_pack(29, RZ, accs[m]))  # low16 = bf16(acc[m])
        prog.emit(insn_stg_e(10, 29, 6, width=MemWidth.U16))
        if m + 1 < m_unroll:
            prog.emit(insn_imad_wide_u32_imm(10, 5, 2, 10))  # += N * 2 bytes

    prog.emit(insn_exit())
    return prog.assemble()


@lru_cache(maxsize=4)
def build_skinny_gemv_bf16_m1_coop_cubin() -> AssembledCubin:
    """Kernel 2b: 4-warp cooperative K-split M=1 BF16 GEMV for small-N projections (e.g. routers).

    Computes Y[1, N] = X[1, K] @ W[N, K]^T with 1 CTA (4 warps = 128 threads) per
    output row, achieving 4x higher SM occupancy and 4x shorter K-loop on N <= 512.
    Grid: (N, 1, 1), Block: (128, 1, 1).
    """
    prog = SasserProgram(
        name="sass_skinny_gemv_bf16_m1_coop",
        params=[
            KernelParam("p_x", "u64"),
            KernelParam("p_w", "u64"),
            KernelParam("p_y", "u64"),
            KernelParam("k_vecs", "u32"),  # K // 8
            KernelParam("k_bytes", "u32"),  # K * 2
        ],
        user_smem_bytes=16,  # 4 warp partial FP32 sums
        required_block_dim=(128, 1, 1),
    )

    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))  # R0 = tid (0..127)
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))  # R1 = n_idx (0..N-1)
    prog.emit(insn_ldc(2, prog.cbank_off("k_vecs")))  # R2 = K // 8
    prog.emit(insn_ldc(3, prog.cbank_off("k_bytes")))  # R3 = K * 2

    # W cursor: R4:R5 = p_w + n_idx * k_bytes + tid * 16
    prog.emit(insn_ldc(4, prog.cbank_off("p_w"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(4, 1, 3, 4))
    prog.emit(insn_imad_wide_u32_imm(4, 0, 16, 4))

    # X cursor: R6:R7 = p_x + tid * 16
    prog.emit(insn_ldc(6, prog.cbank_off("p_x"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(6, 0, 16, 6))

    prog.emit(insn_mov_reg(24, 0))  # R24 = k_vec = tid
    prog.emit(insn_mov_imm(25, 0))  # R25 = acc (0.0f)

    prog.emit(insn_bssy("coop_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 24, 2))
    prog.emit(insn_bra("coop_reduce", pred=0))

    prog.label("coop_loop")
    prog.emit(insn_ldg_e(16, 4, 6, width=MemWidth.B128))  # R16..R19 = W[8]
    prog.emit(insn_ldg_e(20, 6, 6, width=MemWidth.B128))  # R20..R23 = X[8]
    for k in range(4):
        prog.emit(insn_prmt_imm(26, 16 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(27, 16 + k, 0x3244, RZ))
        prog.emit(insn_prmt_imm(28, 20 + k, 0x1044, RZ))
        prog.emit(insn_prmt_imm(29, 20 + k, 0x3244, RZ))
        prog.emit(insn_ffma(25, 28, 26, 25))
        prog.emit(insn_ffma(25, 29, 27, 25))

    prog.emit(insn_iadd64_imm(4, 4, 2048))  # 128 * 16 bytes
    prog.emit(insn_iadd64_imm(6, 6, 2048))
    prog.emit(insn_iadd_imm(24, 24, 128))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 24, 2))
    prog.emit(insn_bra("coop_loop", pred=0))

    prog.label("coop_reduce")
    prog.emit(insn_bsync())
    prog.label("coop_reconv")
    _emit_warp_reduce_sum(prog, 25, 29)

    prog.emit(insn_shf_r_u32(30, 0, 5))  # R30 = warp_id (0..3)
    prog.emit(insn_lop3_and_imm(31, 0, 0x1F))  # R31 = lane_id
    prog.emit(insn_isetp_u32_imm(2, CmpOp.EQ, 31, 0))  # P2 = (lane_id == 0)

    prog.emit(insn_s2ur(5, SpecialReg.CGA_CTA_ID))
    prog.emit(insn_umov_imm(4, SM120_RESERVED_SMEM_BYTES))
    prog.emit(insn_ulea(4, 5, 4, 0x18))  # UR4 = smem base
    prog.emit(insn_lea_ur(31, 30, 4, 2))  # R31 = UR4 + warp_id * 4
    prog.emit(insn_sts_reg(31, 25, pred=2))
    prog.emit(insn_bar_sync(0))

    prog.emit(insn_isetp_u32_imm(1, CmpOp.NE, 0, 0))  # P1 = (tid != 0)
    prog.emit(insn_exit(pred=1))

    prog.emit(insn_lds_ur(16, 4, width=MemWidth.B128))
    prog.emit(insn_fadd(16, 16, 17))
    prog.emit(insn_fadd(18, 18, 19))
    prog.emit(insn_fadd(25, 16, 18))

    prog.emit(insn_ldc(10, prog.cbank_off("p_y"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(10, 1, 2, 10))  # &Y[0, n_idx]
    prog.emit(insn_f2fp_bf16_pack(29, RZ, 25))
    prog.emit(insn_stg_e(10, 29, 6, width=MemWidth.U16))
    prog.emit(insn_exit())
    return prog.assemble()


@lru_cache(maxsize=4)
def build_vreg_tp2_p2p_ar_rmsnorm_bf16_cubin() -> AssembledCubin:
    """Kernel 3 (VRegIR): Fused TP=2 P2P peer-buffer reduce + residual add + RMSNorm (BF16).

    Compiled via ``sm120_vreg_ir.compose_vreg_row_pipeline`` with zero hardcoded
    physical registers (40 cubin regs vs 48 hand-scheduled).
    Computes in a single launch (replacing separate cross_device_reduce + layernorm):
        out_res = (local_x + peer_x) + residual
        out_y   = rmsnorm(out_res, weight, eps)

    Uses ``LDG.E.128.STRONG.SYS`` for the remote peer buffer read so PCIe P2P
    traffic bypasses stale L1 lines and observes system-scope coherence, overlapped
    with local HBM loads of ``local_x`` and ``residual``.
    Grid: (M, 1, 1), Block: (128, 1, 1).
    """
    return compose_vreg_row_pipeline(
        "sass_tp2_p2p_ar_rmsnorm_bf16",
        ("p2p_ar", "add", "rmsnorm"),
        emit_res_out=True,
    )


def build_tp2_p2p_ar_rmsnorm_bf16_cubin() -> AssembledCubin:
    """Kernel 3: Fused TP=2 P2P peer-buffer reduce + residual add + RMSNorm (BF16)."""
    return build_vreg_tp2_p2p_ar_rmsnorm_bf16_cubin()
