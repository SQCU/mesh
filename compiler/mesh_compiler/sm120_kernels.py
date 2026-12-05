# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct SM120 (sm_120a) literal-SASS kernel generators for stereotypical LLM bottlenecks.

Each builder emits a standalone SM120 ELF64 cubin purely from Python via
``VRegProgram`` (zero ``ptxas`` / zero ``nvcc`` / zero PyTorch Inductor):
  1. ``build_fused_add_rmsnorm_bf16_cubin``: fused residual add + RMSNorm (BF16).
  2. ``build_skinny_gemv_bf16_cubin(m_unroll)``: warp-parallel M=1..4 BF16 GEMV
     with FP32 accumulation and M-way weight-load reuse.
  3. ``build_tp2_p2p_ar_rmsnorm_bf16_cubin``: fused 2-GPU P2P peer-buffer reduce
     (LDG.E.128.STRONG.SYS) + residual add + RMSNorm (BF16).
"""

from __future__ import annotations

from functools import lru_cache

from .sm120_assembler import AssembledCubin, KernelParam
from .sm120_isa import CmpOp, MemWidth, SpecialReg
from .sm120_vreg_ir import (
    VRZ,
    VRegProgram,
    compose_vreg_row_pipeline,
    stage_unpack_bf16x8_f32,
    stage_warp_reduce_sum,
)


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
    """Kernel 2 (VRegIR): Warp-parallel M=1..4 BF16 GEMV with FP32 accumulation & weight reuse.

    Computes Y[M, N] = X[M, K] @ W[N, K]^T for M == m_unroll in {1, 2, 3, 4}.
    Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1) (4 warps, 1 output column/warp).
    Zero shared memory, zero CTA barriers!
    """
    if m_unroll not in (1, 2, 3, 4):
        raise ValueError(f"m_unroll must be 1..4, got {m_unroll}")

    prog = VRegProgram(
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

    u_desc = prog.ensure_global_desc()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_ctaid = prog.s2r(prog.new_vreg("ctaid"), SpecialReg.CTAID_X)
    v_warp = prog.shf_r_u32(prog.new_vreg("warp_id"), v_tid, 5)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane_id"), v_tid, 0x1F)
    v_n_idx = prog.imad_imm(prog.new_vreg("n_idx"), v_ctaid, 4, v_warp)

    v_n_out = prog.new_vreg("n_out")
    prog.ldc(v_n_out, prog.cbank_off("n_out"))
    v_k_vecs = prog.new_vreg("k_vecs")
    prog.ldc(v_k_vecs, prog.cbank_off("k_vecs"))
    v_k_bytes = prog.new_vreg("k_bytes")
    prog.ldc(v_k_bytes, prog.cbank_off("k_bytes"))

    # Warp-uniform OOB exit for N % 4 != 0
    p_oob = prog.isetp_u32_reg(prog.new_pred("p_oob"), CmpOp.GE, v_n_idx, v_n_out)
    prog.exit(pred=p_oob)

    # W cursor: p_w + n_idx * K_bytes + lane_id * 16
    v_w_ptr = prog.new_bundle(2, align=2, name="w_ptr")
    prog.ldc(v_w_ptr, prog.cbank_off("p_w"), width=MemWidth.B64)
    prog.imad_wide_u32_reg(v_w_ptr, v_n_idx, v_k_bytes, v_w_ptr)
    prog.imad_wide_u32_imm(v_w_ptr, v_lane, 16, v_w_ptr)

    # X cursors per token m=0..m_unroll-1 (even-aligned 64-bit pointer pairs)
    v_x_ptrs = [prog.new_bundle(2, align=2, name=f"x_ptr_{m}") for m in range(m_unroll)]
    prog.ldc(v_x_ptrs[0], prog.cbank_off("p_x"), width=MemWidth.B64)
    prog.imad_wide_u32_imm(v_x_ptrs[0], v_lane, 16, v_x_ptrs[0])
    for m in range(1, m_unroll):
        prog.imad_wide_u32_imm(v_x_ptrs[m], v_k_bytes, 1, v_x_ptrs[m - 1])

    # Loop counter & FP32 accumulators
    v_k_vec = prog.mov_reg(prog.new_vreg("k_vec"), v_lane)
    v_accs = [prog.mov_imm(prog.new_vreg(f"acc_{m}"), 0) for m in range(m_unroll)]

    # Reconverge warp lanes after K-loop for non-256-multiple K (e.g., K=120)
    prog.bssy("gemv_reconv")
    p_loop = prog.new_pred("p_loop")
    prog.isetp_u32_reg(p_loop, CmpOp.GE, v_k_vec, v_k_vecs)
    prog.bra("gemv_reduce", pred=p_loop)

    prog.label("gemv_loop")
    # Load 8 BF16 weights ONCE and unpack to FP32 for M-way reuse
    v_w_vec = prog.new_bundle(4, align=4, name="w_vec")
    prog.ldg_e(v_w_vec, v_w_ptr, u_desc, width=MemWidth.B128)
    v_w_f32 = stage_unpack_bf16x8_f32(prog, v_w_vec)

    for m in range(m_unroll):
        v_x_vec = prog.new_bundle(4, align=4, name=f"x_vec_{m}")
        prog.ldg_e(v_x_vec, v_x_ptrs[m], u_desc, width=MemWidth.B128)
        for k in range(4):
            v_x_lo = prog.prmt_imm(prog.new_vreg(f"x_lo_{m}_{k}"), v_x_vec[k], 0x1044, VRZ)
            v_x_hi = prog.prmt_imm(prog.new_vreg(f"x_hi_{m}_{k}"), v_x_vec[k], 0x3244, VRZ)
            prog.ffma(v_accs[m], v_x_lo, v_w_f32[2 * k], v_accs[m])
            prog.ffma(v_accs[m], v_x_hi, v_w_f32[2 * k + 1], v_accs[m])
        prog.iadd64_imm(v_x_ptrs[m], v_x_ptrs[m], 512)  # 32 * 16 bytes

    prog.iadd64_imm(v_w_ptr, v_w_ptr, 512)
    prog.iadd_imm(v_k_vec, v_k_vec, 32)
    prog.isetp_u32_reg(p_loop, CmpOp.LT, v_k_vec, v_k_vecs)
    prog.bra("gemv_loop", pred=p_loop)

    prog.label("gemv_reduce")
    prog.bsync()
    prog.label("gemv_reconv")
    v_sums = [stage_warp_reduce_sum(prog, v_accs[m]) for m in range(m_unroll)]

    # Only lane 0 stores Y[m, n_idx]
    p_not_lane0 = prog.isetp_u32_imm(prog.new_pred("p_not_lane0"), CmpOp.NE, v_lane, 0)
    prog.exit(pred=p_not_lane0)

    v_y_ptr = prog.new_bundle(2, align=2, name="y_ptr")
    prog.ldc(v_y_ptr, prog.cbank_off("p_y"), width=MemWidth.B64)
    prog.imad_wide_u32_imm(v_y_ptr, v_n_idx, 2, v_y_ptr)  # &Y[0, n_idx]
    for m in range(m_unroll):
        v_bf16 = prog.f2fp_bf16_pack(prog.new_vreg(f"y_bf16_{m}"), VRZ, v_sums[m])
        prog.stg_e(v_y_ptr, v_bf16, u_desc, width=MemWidth.U16)
        if m + 1 < m_unroll:
            prog.imad_wide_u32_imm(v_y_ptr, v_n_out, 2, v_y_ptr)  # += N * 2 bytes

    prog.exit()
    return prog.assemble()


@lru_cache(maxsize=4)
def build_skinny_gemv_bf16_m1_coop_cubin() -> AssembledCubin:
    """Kernel 2b (VRegIR): 4-warp cooperative K-split M=1 BF16 GEMV for small-N projections.

    Computes Y[1, N] = X[1, K] @ W[N, K]^T with 1 CTA (4 warps = 128 threads) per
    output row, achieving 4x higher SM occupancy and 4x shorter K-loop on N <= 512.
    Grid: (N, 1, 1), Block: (128, 1, 1).
    """
    prog = VRegProgram(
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

    u_desc = prog.ensure_global_desc()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_n_idx = prog.s2r(prog.new_vreg("n_idx"), SpecialReg.CTAID_X)
    v_k_vecs = prog.new_vreg("k_vecs")
    prog.ldc(v_k_vecs, prog.cbank_off("k_vecs"))
    v_k_bytes = prog.new_vreg("k_bytes")
    prog.ldc(v_k_bytes, prog.cbank_off("k_bytes"))

    # W cursor: p_w + n_idx * k_bytes + tid * 16
    v_w_ptr = prog.new_bundle(2, align=2, name="w_ptr")
    prog.ldc(v_w_ptr, prog.cbank_off("p_w"), width=MemWidth.B64)
    prog.imad_wide_u32_reg(v_w_ptr, v_n_idx, v_k_bytes, v_w_ptr)
    prog.imad_wide_u32_imm(v_w_ptr, v_tid, 16, v_w_ptr)

    # X cursor: p_x + tid * 16
    v_x_ptr = prog.new_bundle(2, align=2, name="x_ptr")
    prog.ldc(v_x_ptr, prog.cbank_off("p_x"), width=MemWidth.B64)
    prog.imad_wide_u32_imm(v_x_ptr, v_tid, 16, v_x_ptr)

    v_k_vec = prog.mov_reg(prog.new_vreg("k_vec"), v_tid)
    v_acc = prog.mov_imm(prog.new_vreg("acc"), 0)

    prog.bssy("coop_reconv")
    p_loop = prog.new_pred("p_loop")
    prog.isetp_u32_reg(p_loop, CmpOp.GE, v_k_vec, v_k_vecs)
    prog.bra("coop_reduce", pred=p_loop)

    prog.label("coop_loop")
    v_w_vec = prog.new_bundle(4, align=4, name="w_vec")
    v_x_vec = prog.new_bundle(4, align=4, name="x_vec")
    prog.ldg_e(v_w_vec, v_w_ptr, u_desc, width=MemWidth.B128)
    prog.ldg_e(v_x_vec, v_x_ptr, u_desc, width=MemWidth.B128)
    for k in range(4):
        v_w_lo = prog.prmt_imm(prog.new_vreg(f"w_lo_{k}"), v_w_vec[k], 0x1044, VRZ)
        v_w_hi = prog.prmt_imm(prog.new_vreg(f"w_hi_{k}"), v_w_vec[k], 0x3244, VRZ)
        v_x_lo = prog.prmt_imm(prog.new_vreg(f"x_lo_{k}"), v_x_vec[k], 0x1044, VRZ)
        v_x_hi = prog.prmt_imm(prog.new_vreg(f"x_hi_{k}"), v_x_vec[k], 0x3244, VRZ)
        prog.ffma(v_acc, v_x_lo, v_w_lo, v_acc)
        prog.ffma(v_acc, v_x_hi, v_w_hi, v_acc)

    prog.iadd64_imm(v_w_ptr, v_w_ptr, 2048)  # 128 * 16 bytes
    prog.iadd64_imm(v_x_ptr, v_x_ptr, 2048)
    prog.iadd_imm(v_k_vec, v_k_vec, 128)
    prog.isetp_u32_reg(p_loop, CmpOp.LT, v_k_vec, v_k_vecs)
    prog.bra("coop_loop", pred=p_loop)

    prog.label("coop_reduce")
    prog.bsync()
    prog.label("coop_reconv")
    v_wsum = stage_warp_reduce_sum(prog, v_acc)

    v_warp = prog.shf_r_u32(prog.new_vreg("warp_id"), v_tid, 5)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane_id"), v_tid, 0x1F)
    p_lane0 = prog.isetp_u32_imm(prog.new_pred("p_lane0"), CmpOp.EQ, v_lane, 0)

    u_smem_base = prog.ensure_smem_base()
    v_smem_addr = prog.lea_ur(prog.new_vreg("smem_addr"), v_warp, u_smem_base, 2)
    prog.sts_reg(v_smem_addr, v_wsum, pred=p_lane0)
    prog.bar_sync(0)

    p_not_tid0 = prog.isetp_u32_imm(prog.new_pred("p_not_tid0"), CmpOp.NE, v_tid, 0)
    prog.exit(pred=p_not_tid0)

    v_partials = prog.new_bundle(4, align=4, name="warp_partials")
    prog.lds_ur(v_partials, u_smem_base, width=MemWidth.B128)
    v_s01 = prog.fadd(prog.new_vreg("s01"), v_partials[0], v_partials[1])
    v_s23 = prog.fadd(prog.new_vreg("s23"), v_partials[2], v_partials[3])
    v_tot = prog.fadd(prog.new_vreg("total"), v_s01, v_s23)

    v_y_ptr = prog.new_bundle(2, align=2, name="y_ptr")
    prog.ldc(v_y_ptr, prog.cbank_off("p_y"), width=MemWidth.B64)
    prog.imad_wide_u32_imm(v_y_ptr, v_n_idx, 2, v_y_ptr)  # &Y[0, n_idx]
    v_bf16 = prog.f2fp_bf16_pack(prog.new_vreg("y_bf16"), VRZ, v_tot)
    prog.stg_e(v_y_ptr, v_bf16, u_desc, width=MemWidth.U16)
    prog.exit()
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
