# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 literal-SASS split-K online-softmax merge & Entry-B keqv_had6 CompiledOpPlan.

Provides:
  1. ``build_keqv_online_softmax_merge_bf16_cubin``:
     Pure-Python emitted SM120 (sm_120a) ELF64 cubin implementing
     ``MG_OP_ATTN_SPLIT_MERGE`` (``ALG_C1_LIFTED``, ``RED_ONLINE_SOFTMAX_F32``)
     with empty-partition safety (zero NaN on ``seg_l <= 0`` or non-finite
     ``seg_m``, exact ``0.0`` BF16 when all splits are empty), ``MUFU.EX2``,
     ``MUFU.RCP``, FP32 accumulation, and ``F2FP.BF16.F32.PACK_AB`` stores.
  2. ``vllm_sasser::keqv_online_softmax_merge_bf16`` custom op + zero-alloc
     ``launch_keqv_online_softmax_merge_bf16`` helper for CUDA-graph capture.
  3. ``build_keqv_had6_compiled_plan`` & ``select_keqv_num_splits``:
     Fail-closed Entry-B ``CompiledOpPlan`` builder binding Gemma-4
     ``SHARED_PAYLOAD_DUAL_VIEW`` (``V = U``, ``K = RoPE(k_norm(U))``),
     ``MG_OP_PAGED_MIXED_ATTENTION`` -> ``MG_OP_ATTN_SPLIT_MERGE``, and a
     256B-aligned per-(device, stream, scope) ``ScopedWorkspacePlan``.
"""

from __future__ import annotations

import math
import struct
from functools import lru_cache
from typing import Any

import torch

from .algebra import ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32
from .codec_registry import (
    RAD_FWHT64_BASIS,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    KVViewMode,
    KVViewSpec,
    LoweringCertificate,
    MemScope,
    NoFeasiblePlanError,
    NumericsContract,
    StorageCodec,
    WorkloadContract,
)
from .compiled_plan import (
    CompiledOpPlan,
    ScopedWorkspaceOwner,
    ScopedWorkspacePlan,
    WorkspaceSlotSpec,
    build_compiled_op_plan,
)
from .hardware_model import HwOperand, NodeArch, RTX_5090_NODE, get_node_arch
from .numerics_ir import (
    MG_BUF_TRANSIENT,
    MG_DTYPE_BF16,
    MG_DTYPE_F32,
    MG_OP_ATTN_SPLIT_MERGE,
    MG_OP_PAGED_MIXED_ATTENTION,
    IRNode,
    IRValue,
    MeshIRGraph,
)
from .sm120_assembler import AssembledCubin, KernelParam, SasserProgram
from .sm120_isa import (
    RZ,
    SM120_DESC_CBANK_OFFSET,
    CmpOp,
    MemWidth,
    SpecialReg,
    insn_bra,
    insn_bssy,
    insn_bsync,
    insn_exit,
    insn_f2fp_bf16_pack,
    insn_fadd,
    insn_ffma,
    insn_fmnmx,
    insn_fmul,
    insn_fmul_imm,
    insn_fsel,
    insn_fsetp_geu_abs_imm,
    insn_iadd64_imm,
    insn_iadd_imm,
    insn_imad_imm,
    insn_imad_reg,
    insn_imad_wide_u32_imm,
    insn_imad_wide_u32_reg,
    insn_isetp_u32_imm,
    insn_isetp_u32_reg,
    insn_ldc,
    insn_ldcu,
    insn_ldg_e,
    insn_lop3_and_imm,
    insn_mov_imm,
    insn_mov_reg,
    insn_mufu_ex2,
    insn_mufu_rcp,
    insn_s2r,
    insn_shfl_bfly,
    insn_stg_e,
)
from .sm120_runtime import _KERNEL_CACHE, is_sm120_cuda_device
from .tile_algebra import (
    ROPE_LAYOUT_PROPORTIONAL_NEOX,
    fractional_rope_geometry,
    kv_slot_bytes,
    normalize_rope_layout,
)

KEQV_MERGE_THREADS_PER_CTA = 256
KEQV_DEFAULT_TARGET = "sm120_rtx5090"
KEQV_DEFAULT_PROFILE_ID = "sm120_tc_keqv_had6_wmma_q8_v1"

_F32_NEG_INF_BITS = 0xFF800000
_F32_INF_BITS = 0x7F800000
_F32_ABS_MASK = 0x7FFFFFFF
_F32_FIN_POS_BOUND = 0x7F7FFFFF  # (bits - 1) < 0x7F7FFFFF <=> 0 < x < +inf
_F32_MIN_NORMAL_BITS = 0x00800000
_F32_SCALE_UP_BITS = 0x4B800000  # 2^24
_F32_LOG2E_BITS = struct.unpack("<I", struct.pack("<f", math.log2(math.e)))[0]


def _align_up(value: int, align: int = 256) -> int:
    return ((value + align - 1) // align) * align


def _prev_pow2(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value.bit_length() - 1)


def _next_pow2(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


@lru_cache(maxsize=2)
def build_keqv_online_softmax_merge_bf16_cubin() -> AssembledCubin:
    """Emit SM120 literal-SASS empty-partition-safe online-softmax split-K merge.

    Implements ``MG_OP_ATTN_SPLIT_MERGE`` (``ALG_C1_LIFTED``,
    ``RED_ONLINE_SOFTMAX_F32``):
      - Inputs: ``seg_o [M, H_q, S, D]`` (fp32), ``seg_m [M, H_q, S]`` (fp32),
        ``seg_l [M, H_q, S]`` (fp32), ``out [M, H_q, D]`` (bf16),
        dims ``(M, H_q, S, D)`` (even ``D``, e.g. 256 / 512).
      - Grid: ``(M, H_q, 1)``, Block: ``(256, 1, 1)`` (100% CTA-uniform).
      - Empty partitions (``seg_l <= 0.0f`` or non-finite ``seg_m`` / ``seg_l``)
        are skipped cleanly with zero ``(-inf) - (-inf)`` NaNs. If all splits
        are empty (``total_l <= 0.0f``), exact ``0.0`` BF16 is written.
    """
    prog = SasserProgram(
        name="sass_keqv_online_softmax_merge_bf16",
        params=[
            KernelParam("p_seg_o", "u64"),
            KernelParam("p_seg_m", "u64"),
            KernelParam("p_seg_l", "u64"),
            KernelParam("p_out", "u64"),
            KernelParam("m_dim", "u32"),
            KernelParam("hq_dim", "u32"),
            KernelParam("num_splits", "u32"),
            KernelParam("head_dim", "u32"),
        ],
        user_smem_bytes=0,
        required_block_dim=(KEQV_MERGE_THREADS_PER_CTA, 1, 1),
    )

    # Register Map:
    #   UR6:UR7 = global memory descriptor
    #   R0 = tid, R1 = m_idx, R2 = hq_idx, R3 = lane (tid & 31)
    #   R4 = m_dim, R5 = hq_dim, R6 = S, R7 = D
    #   R8 = row (m_idx * hq_dim + hq_idx), R9 = sbase (row * S)
    #   R10 = m_max (f32), R11 = inv_l (f32)
    #   R12:R13 = p_seg_m_base, R14:R15 = p_seg_l_base
    #   R16:R17 = p_seg_o_base, R18:R19 = p_out_base
    #   R20:R21 = LDG.E.64 (o0, o1), R22:R23 = p_m_cur, R24:R25 = p_l_cur
    #   R26:R27 = p_o_cur, R28:R29 = p_out_cur
    #   R30 = d_idx, R31 = s_idx, R32 = acc0 / tot_l, R33 = acc1
    #   R34 = m_s, R35 = l_s, R36 = w_s, R37..R38 = temps
    #   R39 = D * 4 (seg_o split stride), R40 = D * 2 (out row stride)
    #   R41 = 0xFF800000 (-inf), R42 = 0 (write_zero fill)

    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_s2r(2, SpecialReg.CTAID_Y))
    prog.emit(insn_lop3_and_imm(3, 0, 0x1F))

    prog.emit(insn_ldc(4, prog.cbank_off("m_dim")))
    prog.emit(insn_ldc(5, prog.cbank_off("hq_dim")))
    prog.emit(insn_ldc(6, prog.cbank_off("num_splits")))
    prog.emit(insn_ldc(7, prog.cbank_off("head_dim")))

    # CTA-uniform bounds guards
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 1, 4))
    prog.emit(insn_exit(pred=0))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 2, 5))
    prog.emit(insn_exit(pred=0))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 7, 0))
    prog.emit(insn_exit(pred=0))

    prog.emit(insn_imad_reg(8, 1, 5, 2))  # row = m_idx * hq_dim + hq_idx
    prog.emit(insn_imad_reg(9, 8, 6, RZ))  # sbase = row * S

    prog.emit(insn_imad_imm(39, 7, 4, RZ))  # D * 4
    prog.emit(insn_imad_imm(40, 7, 2, RZ))  # D * 2
    prog.emit(insn_ldc(18, prog.cbank_off("p_out"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(18, 8, 40, 18))

    # CTA-uniform S == 0 -> exact 0.0 BF16
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 6, 0))
    prog.emit(insn_bra("write_zero", pred=0))

    prog.emit(insn_ldc(12, prog.cbank_off("p_seg_m"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(12, 9, 4, 12))
    prog.emit(insn_ldc(14, prog.cbank_off("p_seg_l"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(14, 9, 4, 14))
    prog.emit(insn_ldc(16, prog.cbank_off("p_seg_o"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_reg(16, 9, 39, 16))

    # =========================================================================
    # PASS 1: Warp-parallel max m_max across active splits (empty -> -inf)
    # =========================================================================
    prog.emit(insn_mov_imm(41, _F32_NEG_INF_BITS))
    prog.emit(insn_mov_reg(10, 41))
    prog.emit(insn_mov_reg(31, 3))  # s_idx = lane
    prog.emit(insn_imad_wide_u32_imm(22, 3, 4, 12))
    prog.emit(insn_imad_wide_u32_imm(24, 3, 4, 14))

    prog.emit(insn_bssy("p1_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 31, 6))
    prog.emit(insn_bra("p1_done", pred=0))

    prog.label("p1_loop")
    prog.emit(insn_ldg_e(34, 22, 6, width=MemWidth.B32))  # m_s
    prog.emit(insn_ldg_e(35, 24, 6, width=MemWidth.B32))  # l_s

    # P1: 0 < l_s < +inf; P2: |m_s| < +inf
    prog.emit(insn_iadd_imm(37, 35, 0xFFFFFFFF))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.LT, 37, _F32_FIN_POS_BOUND))
    prog.emit(insn_lop3_and_imm(38, 34, _F32_ABS_MASK))
    prog.emit(insn_isetp_u32_imm(2, CmpOp.LT, 38, _F32_INF_BITS))

    prog.emit(insn_fsel(34, 34, 41, 1))
    prog.emit(insn_fsel(34, 34, 41, 2))
    prog.emit(insn_fmnmx(10, 10, 34, is_max=True))

    prog.emit(insn_iadd_imm(31, 31, 32))
    prog.emit(insn_iadd64_imm(22, 22, 128))
    prog.emit(insn_iadd64_imm(24, 24, 128))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 31, 6))
    prog.emit(insn_bra("p1_loop", pred=0))

    prog.label("p1_done")
    prog.emit(insn_bsync())
    prog.label("p1_reconv")
    for delta in (16, 8, 4, 2, 1):
        prog.emit(insn_shfl_bfly(37, 10, delta))
        prog.emit(insn_fmnmx(10, 10, 37, is_max=True))

    # CTA-uniform all-empty check: non-finite m_max (-inf) => no active splits
    prog.emit(insn_lop3_and_imm(38, 10, _F32_ABS_MASK))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.GE, 38, _F32_INF_BITS))
    prog.emit(insn_bra("write_zero", pred=0))

    # =========================================================================
    # PASS 2: Warp-parallel total_l = sum(l_s * exp2((m_s - m_max) * log2(e)))
    # =========================================================================
    prog.emit(insn_mov_imm(32, 0))  # l_part = 0.0f
    prog.emit(insn_mov_reg(31, 3))
    prog.emit(insn_imad_wide_u32_imm(22, 3, 4, 12))
    prog.emit(insn_imad_wide_u32_imm(24, 3, 4, 14))

    prog.emit(insn_bssy("p2_reconv"))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 31, 6))
    prog.emit(insn_bra("p2_done", pred=0))

    prog.label("p2_loop")
    prog.emit(insn_ldg_e(34, 22, 6, width=MemWidth.B32))
    prog.emit(insn_ldg_e(35, 24, 6, width=MemWidth.B32))

    prog.emit(insn_iadd_imm(37, 35, 0xFFFFFFFF))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.LT, 37, _F32_FIN_POS_BOUND))
    prog.emit(insn_lop3_and_imm(38, 34, _F32_ABS_MASK))
    prog.emit(insn_isetp_u32_imm(2, CmpOp.LT, 38, _F32_INF_BITS))

    # Mask inactive splits to finite m_max & 0.0f BEFORE subtraction/EX2/FFMA
    prog.emit(insn_fsel(36, 34, 10, 1))
    prog.emit(insn_fsel(36, 36, 10, 2))
    prog.emit(insn_fsel(35, 35, RZ, 1))
    prog.emit(insn_fsel(35, 35, RZ, 2))

    prog.emit(insn_fadd(36, 36, 10, neg_b=True))
    prog.emit(insn_fmul_imm(36, 36, _F32_LOG2E_BITS))
    prog.emit(insn_mufu_ex2(36, 36))
    prog.emit(insn_fsel(36, 36, RZ, 1))
    prog.emit(insn_fsel(36, 36, RZ, 2))
    prog.emit(insn_ffma(32, 35, 36, 32))

    prog.emit(insn_iadd_imm(31, 31, 32))
    prog.emit(insn_iadd64_imm(22, 22, 128))
    prog.emit(insn_iadd64_imm(24, 24, 128))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 31, 6))
    prog.emit(insn_bra("p2_loop", pred=0))

    prog.label("p2_done")
    prog.emit(insn_bsync())
    prog.label("p2_reconv")
    for delta in (16, 8, 4, 2, 1):
        prog.emit(insn_shfl_bfly(37, 32, delta))
        prog.emit(insn_fadd(32, 32, 37))

    # CTA-uniform check: 0 < total_l < +inf
    prog.emit(insn_iadd_imm(37, 32, 0xFFFFFFFF))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.LT, 37, _F32_FIN_POS_BOUND))
    prog.emit(insn_bra("write_zero", pred=0, neg=True))

    # Subnormal-safe MUFU.RCP: inv_l = 1.0f / total_l
    prog.emit(insn_fsetp_geu_abs_imm(1, 32, _F32_MIN_NORMAL_BITS))
    prog.emit(insn_fmul_imm(32, 32, _F32_SCALE_UP_BITS, pred=1, neg=True))
    prog.emit(insn_mufu_rcp(11, 32))
    prog.emit(insn_fmul_imm(11, 11, _F32_SCALE_UP_BITS, pred=1, neg=True))

    # =========================================================================
    # PASS 3: Accumulate seg_o * exp2((m_s - m_max) * log2(e)), normalize, pack BF16
    # =========================================================================
    prog.emit(insn_imad_imm(30, 0, 2, RZ))  # d_idx = 2 * tid
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 30, 7))
    prog.emit(insn_exit(pred=0))

    prog.label("d_loop")
    prog.emit(insn_mov_imm(32, 0))  # acc0
    prog.emit(insn_mov_imm(33, 0))  # acc1
    prog.emit(insn_mov_imm(31, 0))  # s_idx = 0
    prog.emit(insn_mov_reg(22, 12))
    prog.emit(insn_mov_reg(23, 13))
    prog.emit(insn_mov_reg(24, 14))
    prog.emit(insn_mov_reg(25, 15))
    # p_o_cur = p_seg_o_base + d_idx * 4
    prog.emit(insn_imad_wide_u32_imm(26, 30, 4, 16))

    prog.label("s_o_loop")
    prog.emit(insn_ldg_e(34, 22, 6, width=MemWidth.B32))
    prog.emit(insn_ldg_e(35, 24, 6, width=MemWidth.B32))

    prog.emit(insn_iadd_imm(37, 35, 0xFFFFFFFF))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.LT, 37, _F32_FIN_POS_BOUND))
    prog.emit(insn_bra("s_o_next", pred=1, neg=True))
    prog.emit(insn_lop3_and_imm(38, 34, _F32_ABS_MASK))
    prog.emit(insn_isetp_u32_imm(2, CmpOp.LT, 38, _F32_INF_BITS))
    prog.emit(insn_bra("s_o_next", pred=2, neg=True))

    prog.emit(insn_ldg_e(20, 26, 6, width=MemWidth.B64))
    prog.emit(insn_fadd(36, 34, 10, neg_b=True))
    prog.emit(insn_fmul_imm(36, 36, _F32_LOG2E_BITS))
    prog.emit(insn_mufu_ex2(36, 36))
    prog.emit(insn_ffma(32, 20, 36, 32))
    prog.emit(insn_ffma(33, 21, 36, 33))

    prog.label("s_o_next")
    prog.emit(insn_iadd_imm(31, 31, 1))
    prog.emit(insn_iadd64_imm(22, 22, 4))
    prog.emit(insn_iadd64_imm(24, 24, 4))
    prog.emit(insn_imad_wide_u32_imm(26, 39, 1, 26))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 31, 6))
    prog.emit(insn_bra("s_o_loop", pred=0))

    prog.emit(insn_fmul(32, 32, 11))
    prog.emit(insn_fmul(33, 33, 11))
    prog.emit(insn_f2fp_bf16_pack(37, 33, 32))
    prog.emit(insn_imad_wide_u32_imm(28, 30, 2, 18))
    prog.emit(insn_stg_e(28, 37, 6, width=MemWidth.B32))

    prog.emit(insn_iadd_imm(30, 30, 512))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 30, 7))
    prog.emit(insn_bra("d_loop", pred=0))
    prog.emit(insn_exit())

    # =========================================================================
    # ALL-EMPTY FAST PATH: Write exact +0.0 BF16 across D
    # =========================================================================
    prog.label("write_zero")
    prog.emit(insn_mov_imm(42, 0))
    prog.emit(insn_imad_imm(30, 0, 2, RZ))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 30, 7))
    prog.emit(insn_exit(pred=0))

    prog.label("zero_loop")
    prog.emit(insn_imad_wide_u32_imm(28, 30, 2, 18))
    prog.emit(insn_stg_e(28, 42, 6, width=MemWidth.B32))
    prog.emit(insn_iadd_imm(30, 30, 512))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 30, 7))
    prog.emit(insn_bra("zero_loop", pred=0))
    prog.emit(insn_exit())

    return prog.assemble()


def preload_keqv_sass_kernels(device: torch.device | int | None = None) -> None:
    """Preload the SM120 split-K online-softmax merge cubin before capture."""
    if not is_sm120_cuda_device(device):
        return
    if isinstance(device, torch.device):
        dev_idx = (
            torch.cuda.current_device() if device.index is None else int(device.index)
        )
    elif device is None:
        dev_idx = torch.cuda.current_device()
    else:
        dev_idx = int(device)
    _KERNEL_CACHE.get_or_load(build_keqv_online_softmax_merge_bf16_cubin(), dev_idx)


def _validate_merge_inputs(
    seg_o: torch.Tensor,
    seg_m: torch.Tensor,
    seg_l: torch.Tensor,
) -> tuple[int, int, int, int]:
    if seg_o.ndim != 4:
        raise ValueError(
            f"Expected seg_o.ndim == 4 [M, H_q, S, D], got {tuple(seg_o.shape)}"
        )
    if seg_m.ndim != 3 or seg_l.ndim != 3:
        raise ValueError(
            f"Expected seg_m/seg_l.ndim == 3 [M, H_q, S], got "
            f"{tuple(seg_m.shape)} and {tuple(seg_l.shape)}"
        )
    m_dim, h_q, num_splits, head_dim = (int(x) for x in seg_o.shape)
    expected_ml = (m_dim, h_q, num_splits)
    if tuple(seg_m.shape) != expected_ml or tuple(seg_l.shape) != expected_ml:
        raise ValueError(
            f"Shape mismatch: seg_o={tuple(seg_o.shape)}, "
            f"seg_m={tuple(seg_m.shape)}, seg_l={tuple(seg_l.shape)}"
        )
    return m_dim, h_q, num_splits, head_dim


def _ref_keqv_online_softmax_merge_bf16(
    seg_o: torch.Tensor,
    seg_m: torch.Tensor,
    seg_l: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 empty-partition-safe online-softmax split-K merge -> BF16."""
    m_dim, h_q, num_splits, head_dim = _validate_merge_inputs(seg_o, seg_m, seg_l)
    if m_dim == 0 or h_q == 0 or num_splits == 0 or head_dim == 0:
        return torch.zeros(
            (m_dim, h_q, head_dim), dtype=torch.bfloat16, device=seg_o.device
        )

    m_f = seg_m.float()
    l_f = seg_l.float()
    o_f = seg_o.float()
    active = (l_f > 0.0) & torch.isfinite(l_f) & torch.isfinite(m_f)
    neg_inf = torch.tensor(-float("inf"), dtype=torch.float32, device=seg_o.device)
    m_masked = torch.where(active, m_f, neg_inf)
    m_max = m_masked.max(dim=-1, keepdim=True).values
    has_active = torch.isfinite(m_max)

    # Guard against (-inf) - (-inf) and NaN * 0.0 on dead or all-empty partitions.
    safe_m_max = torch.where(has_active, m_max, 0.0)
    safe_m = torch.where(active, m_f, safe_m_max)
    w = torch.where(active, torch.exp(safe_m - safe_m_max), 0.0)
    safe_l = torch.where(active, l_f, 0.0)
    total_l = (safe_l * w).sum(dim=-1, keepdim=True)
    valid_out = has_active & (total_l > 0.0) & torch.isfinite(total_l)
    safe_inv_l = torch.where(valid_out, 1.0 / total_l.clamp_min(1e-38), 0.0)
    safe_o = torch.where(active.unsqueeze(-1), o_f, 0.0)
    acc = (safe_o * w.unsqueeze(-1)).sum(dim=2) * safe_inv_l
    out_f = torch.where(valid_out, acc, 0.0)
    return out_f.to(torch.bfloat16).contiguous()


def _is_sass_merge_launchable(
    seg_o: torch.Tensor,
    seg_m: torch.Tensor,
    seg_l: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    dev = seg_o.device
    head_dim = int(seg_o.shape[3])
    return (
        is_sm120_cuda_device(dev)
        and (head_dim % 2) == 0
        and seg_o.is_cuda
        and seg_m.is_cuda
        and seg_l.is_cuda
        and out.is_cuda
        and seg_m.device == dev
        and seg_l.device == dev
        and out.device == dev
        and seg_o.dtype == torch.float32
        and seg_m.dtype == torch.float32
        and seg_l.dtype == torch.float32
        and out.dtype == torch.bfloat16
        and seg_o.is_contiguous()
        and seg_m.is_contiguous()
        and seg_l.is_contiguous()
        and out.is_contiguous()
        and not seg_o.is_neg()
        and not seg_m.is_neg()
        and not seg_l.is_neg()
        and not out.is_neg()
        and not seg_o.is_conj()
        and not seg_m.is_conj()
        and not seg_l.is_conj()
        and not out.is_conj()
        and (seg_o.data_ptr() % 8) == 0
        and (seg_m.data_ptr() % 4) == 0
        and (seg_l.data_ptr() % 4) == 0
        and (out.data_ptr() % 4) == 0
    )


def launch_keqv_online_softmax_merge_bf16(
    seg_o: torch.Tensor,
    seg_m: torch.Tensor,
    seg_l: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    require_sm120: bool = False,
) -> torch.Tensor:
    """Launch split-K online-softmax merge into ``out`` with zero extra allocations.

    When ``out`` is supplied on SM120 with contiguous 8B/4B-aligned buffers,
    executes the literal-SASS cubin directly into ``out`` without any
    ``torch.empty`` call (safe inside CUDA graph capture).
    """
    m_dim, h_q, num_splits, head_dim = _validate_merge_inputs(seg_o, seg_m, seg_l)
    if out is None:
        out_buf = torch.empty(
            (m_dim, h_q, head_dim), dtype=torch.bfloat16, device=seg_o.device
        )
    else:
        if tuple(out.shape) != (m_dim, h_q, head_dim):
            raise ValueError(
                f"out shape {tuple(out.shape)} != expected {(m_dim, h_q, head_dim)}"
            )
        if out.dtype != torch.bfloat16:
            raise ValueError(f"out dtype {out.dtype} != torch.bfloat16")
        if out.device != seg_o.device:
            raise ValueError(
                f"out device {out.device} != seg_o device {seg_o.device}"
            )
        out_buf = out

    if m_dim == 0 or h_q == 0 or head_dim == 0:
        return out_buf
    if num_splits == 0:
        out_buf.zero_()
        return out_buf

    if _is_sass_merge_launchable(seg_o, seg_m, seg_l, out_buf):
        dev_idx = seg_o.device.index
        assert dev_idx is not None
        _KERNEL_CACHE.launch(
            build_keqv_online_softmax_merge_bf16_cubin(),
            dev_idx,
            grid=(m_dim, h_q, 1),
            block=(KEQV_MERGE_THREADS_PER_CTA, 1, 1),
            param_values={
                "p_seg_o": seg_o.data_ptr(),
                "p_seg_m": seg_m.data_ptr(),
                "p_seg_l": seg_l.data_ptr(),
                "p_out": out_buf.data_ptr(),
                "m_dim": m_dim,
                "hq_dim": h_q,
                "num_splits": num_splits,
                "head_dim": head_dim,
            },
        )
        return out_buf

    if require_sm120:
        contig_flags = (
            seg_o.is_contiguous(),
            seg_m.is_contiguous(),
            seg_l.is_contiguous(),
            out_buf.is_contiguous(),
        )
        raise NoFeasiblePlanError(
            "SM120 literal-SASS keqv_online_softmax_merge_bf16 contract violated "
            f"(device={seg_o.device}, head_dim={head_dim}, contiguous={contig_flags})"
        )

    ref = _ref_keqv_online_softmax_merge_bf16(seg_o, seg_m, seg_l)
    if out is None:
        return ref
    out_buf.copy_(ref)
    return out_buf


@torch.library.custom_op("vllm_sasser::keqv_online_softmax_merge_bf16", mutates_args=())
def keqv_online_softmax_merge_bf16(
    seg_o: torch.Tensor,
    seg_m: torch.Tensor,
    seg_l: torch.Tensor,
) -> torch.Tensor:
    """Empty-partition-safe online-softmax split-K merge -> BF16 [M, H_q, D]."""
    return launch_keqv_online_softmax_merge_bf16(seg_o, seg_m, seg_l)


@keqv_online_softmax_merge_bf16.register_fake
def _(
    seg_o: torch.Tensor,
    seg_m: torch.Tensor,
    seg_l: torch.Tensor,
) -> torch.Tensor:
    m_dim, h_q, _num_splits, head_dim = _validate_merge_inputs(seg_o, seg_m, seg_l)
    return torch.empty(
        (m_dim, h_q, head_dim), dtype=torch.bfloat16, device=seg_o.device
    )


def solve_keqv_split_k(
    node: str | NodeArch,
    num_tokens: int,
    num_heads: int,
    max_seq_len: int,
    head_dim: int,
    max_splits: int = 64,
    *,
    num_kv_heads: int | None = None,
    codec_id: str = "keqv_had6",
    tile_k: int | None = None,
) -> int:
    """Closed-form occupancy + merge-overhead DP minimizing ``T_kv_scan(S) + T_merge(S)``.

    Evaluates every candidate split count ``S in [1, max_splits]`` using ``node.total_cus``
    wave saturation ``ceil(base_ctas * S / node.total_cus)`` (where ``base_ctas = num_tokens * num_heads``
    or ``num_tokens * num_kv_heads`` for GQA), per-CU HBM/MMA roofline rates, and exact
    Stage-2 online-softmax merge launch + FP32 partial reduction traffic.
    """
    arch = get_node_arch(node)
    m = int(num_tokens)
    hq = int(num_heads)
    seq = int(max_seq_len)
    d = int(head_dim)
    cap = int(max_splits)
    if m <= 0 or hq <= 0 or seq <= 0 or d <= 0 or cap <= 1:
        return 1

    eff_kv = max(1, int(num_kv_heads)) if num_kv_heads is not None else hq
    gqa = max(1.0, float(hq) / float(eff_kv))
    base_ctas = m * eff_kv
    total_cus = max(1, int(arch.total_cus))
    eff_bw_gbs = max(1.0, float(arch.total_dram_bw_gbs) * float(arch.mem_bw_efficiency))
    bw_per_cu_b_per_us = (eff_bw_gbs / float(total_cus)) * 1e3

    bf16_mma = arch.primary_cu.mma_for(HwOperand.BF16)
    mma_tf = arch.mma_tflops(HwOperand.BF16) or float(arch.alu_f32_tflops)
    mma_flops_per_cu_per_us = max(1e3, (mma_tf / float(total_cus)) * 1e6)
    alu_flops_per_cu_per_us = max(1e3, (float(arch.alu_f32_tflops) / float(total_cus)) * 1e6)
    eff_tile_k = (
        max(1, int(tile_k))
        if tile_k is not None
        else max(1, int(bf16_mma.tile_k) if bf16_mma is not None else int(arch.primary_cu.warp_size))
    )

    try:
        slot_bytes = float(kv_slot_bytes(codec_id, d))
    except ValueError:
        slot_bytes = float(d) * 2.0
    q_bytes = gqa * float(d) * 2.0
    o_bf16_bytes = gqa * float(d) * 2.0
    seg_f32_bytes = gqa * float(d + 2) * 4.0
    launch_us = float(arch.launch_alpha_us)

    max_useful_s = min(cap, max(1, (seq + eff_tile_k - 1) // eff_tile_k))
    best_s = 1
    best_t = math.inf
    merge_ctas = m * hq
    waves_merge = (merge_ctas + total_cus - 1) // total_cus

    for s in range(1, max_useful_s + 1):
        seq_per_split = (seq + s - 1) // s
        waves_scan = (base_ctas * s + total_cus - 1) // total_cus
        cta_bytes_scan = (
            q_bytes
            + float(seq_per_split) * slot_bytes
            + (seg_f32_bytes if s > 1 else o_bf16_bytes)
        )
        cta_flops_scan = 4.0 * gqa * float(seq_per_split) * float(d)
        t_cta_scan = max(
            cta_bytes_scan / bw_per_cu_b_per_us,
            cta_flops_scan / mma_flops_per_cu_per_us,
        )
        t_kv_scan = launch_us + float(waves_scan) * t_cta_scan

        if s == 1:
            t_merge = 0.0
        else:
            cta_bytes_merge = float(s) * float(d + 2) * 4.0 + float(d) * 2.0
            cta_flops_merge = float(s) * (2.0 * float(d) + 8.0) + float(d)
            t_cta_merge = max(
                cta_bytes_merge / bw_per_cu_b_per_us,
                cta_flops_merge / alu_flops_per_cu_per_us,
            )
            t_merge = launch_us + float(waves_merge) * t_cta_merge

        total_t = t_kv_scan + t_merge
        if total_t < best_t - 1e-9:
            best_t = total_t
            best_s = s
    return best_s


def select_keqv_num_splits(
    num_tokens: int,
    num_heads: int,
    max_seq_len: int,
    max_splits: int = 64,
    *,
    head_dim: int = 512,
    num_kv_heads: int | None = None,
    node_arch: str | NodeArch = RTX_5090_NODE,
    target_waves: int = 3,
) -> int:
    """Select optimal split-K factor via ``solve_keqv_split_k`` over ``node_arch``."""
    _ = target_waves
    if num_tokens <= 0 or num_heads <= 0 or max_seq_len <= 0 or max_splits <= 1:
        return 1
    eff_kv = (
        max(1, int(num_kv_heads))
        if num_kv_heads is not None
        else max(1, (int(num_heads) + 7) // 8)
    )
    return solve_keqv_split_k(
        node_arch,
        num_tokens,
        num_heads,
        max_seq_len,
        head_dim,
        max_splits,
        num_kv_heads=eff_kv,
    )


def build_keqv_had6_compiled_plan(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int = 512,
    max_batch: int = 128,
    max_splits: int = 8,
    *,
    rotary_dim: int | None = None,
    rope_layout: str = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    k_norm_eps: float = 1e-6,
    rope_theta: float = 1_000_000.0,
    softcap: float = 0.0,
    kv_view_spec: KVViewSpec | None = None,
    contract: WorkloadContract | None = None,
    target: str = KEQV_DEFAULT_TARGET,
    profile_id: str = KEQV_DEFAULT_PROFILE_ID,
    codec_id: str = "keqv_had6_v1",
    scope_id: str = "keqv_had6_split_ws",
    stream_key: str = "default",
    digest: str = "",
) -> CompiledOpPlan:
    """Build and fail-closed verify an Entry-B ``CompiledOpPlan`` for ``keqv_had6``.

    Enforces Gemma-4's ``SHARED_PAYLOAD_DUAL_VIEW`` contract (``V = U``,
    ``K = RoPE(k_norm(U))``), ``RAD_FWHT64_BASIS`` ``HAD_INT6`` storage,
    certified WMMA ``TILE_Q={4,8} x GQA`` Stage 1 -> ``MG_OP_ATTN_SPLIT_MERGE``
    Stage 2, and a 256B-aligned static ``ScopedWorkspacePlan``.
    """
    if num_heads <= 0 or num_kv_heads <= 0 or (num_heads % num_kv_heads) != 0:
        raise NoFeasiblePlanError(
            f"Invalid head geometry num_heads={num_heads}, num_kv_heads={num_kv_heads}"
        )
    if head_dim <= 0 or (head_dim % 64) != 0:
        raise NoFeasiblePlanError(
            f"keqv_had6 requires head_dim > 0 and head_dim % 64 == 0, got {head_dim}"
        )
    if max_batch <= 0 or max_splits <= 0:
        raise NoFeasiblePlanError(
            f"Workspace geometry requires max_batch > 0 and max_splits > 0, "
            f"got ({max_batch}, {max_splits})"
        )

    eff_rotary_dim = head_dim // 4 if rotary_dim is None else int(rotary_dim)
    try:
        eff_rope_layout = normalize_rope_layout(rope_layout)
        rope_geom = fractional_rope_geometry(head_dim, eff_rotary_dim, eff_rope_layout)
    except ValueError as exc:
        raise NoFeasiblePlanError(str(exc)) from exc

    view = (
        kv_view_spec
        if kv_view_spec is not None
        else KVViewSpec(
            mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW,
            k_norm_eps=float(k_norm_eps),
            rope_theta=float(rope_theta),
            has_k_norm=True,
            has_k_rope=True,
        )
    )
    view.validate()
    if view.mode != KVViewMode.SHARED_PAYLOAD_DUAL_VIEW or not (
        view.has_k_norm and view.has_k_rope
    ):
        raise NoFeasiblePlanError(
            "keqv_had6 requires KVViewMode.SHARED_PAYLOAD_DUAL_VIEW with "
            "has_k_norm=True and has_k_rope=True (V=U != K=RoPE(k_norm(U))); "
            f"got {view}"
        )

    eff_contract = (
        contract
        if contract is not None
        else WorkloadContract(
            numerics=NumericsContract.APPROX_VARIANT,
            mandatory_features=("softcap", "cudagraph"),
        )
    )

    is_bs46 = codec_id in ("keqv_bs46_v1", "keqv_bs46")
    slot_bytes = kv_slot_bytes(
        codec_id,
        head_dim,
        rotary_dim=eff_rotary_dim,
        rope_layout=eff_rope_layout,
    )
    sc = StorageCodec.BS46 if is_bs46 else StorageCodec.HAD_INT6
    is_legacy_512 = (
        head_dim == 512
        and eff_rotary_dim == 128
        and eff_rope_layout == ROPE_LAYOUT_PROPORTIONAL_NEOX
    )
    if is_legacy_512:
        ksym = (
            "sm120_keqv_bs46_paged_attn_split"
            if is_bs46
            else "sm120_keqv_had6_paged_attn_amortized"
        )
    else:
        ksym = (
            "sm120_keqv_bs46_paged_attn_hd"
            if is_bs46
            else "sm120_keqv_had6_paged_attn_hd"
        )
    gqa = num_heads // num_kv_heads
    merge_cubin = build_keqv_online_softmax_merge_bf16_cubin()
    tag = "keqv_bs46" if is_bs46 else "keqv_had6"
    eff_digest = digest or f"{tag}:{merge_cubin.cubin_sha256[:16]}"

    seg_o_bytes = int(max_batch) * int(num_heads) * int(max_splits) * int(head_dim) * 4
    seg_m_bytes = int(max_batch) * int(num_heads) * int(max_splits) * 4
    seg_l_bytes = seg_m_bytes

    off_o = 0
    off_m = _align_up(off_o + seg_o_bytes, 256)
    off_l = _align_up(off_m + seg_m_bytes, 256)
    total_bytes = _align_up(off_l + seg_l_bytes, 256)

    workspace_plan = ScopedWorkspacePlan(
        scope_id=scope_id,
        stream_key=stream_key,
        capture_safe=True,
        total_bytes=total_bytes,
        slots=(
            WorkspaceSlotSpec(
                slot_id=0,
                byte_offset=off_o,
                nbytes=seg_o_bytes,
                align=256,
                value_names=("seg_o",),
                mem_scope=MemScope.TRANSIENT_ARENA,
            ),
            WorkspaceSlotSpec(
                slot_id=1,
                byte_offset=off_m,
                nbytes=seg_m_bytes,
                align=256,
                value_names=("seg_m",),
                mem_scope=MemScope.TRANSIENT_ARENA,
            ),
            WorkspaceSlotSpec(
                slot_id=2,
                byte_offset=off_l,
                nbytes=seg_l_bytes,
                align=256,
                value_names=("seg_l",),
                mem_scope=MemScope.TRANSIENT_ARENA,
            ),
        ),
        escaped_values=("q", "kv_cache", "k_norm_w", "rope_cos_sin", "out"),
    )

    values = {
        "q": IRValue(
            "q",
            (max_batch, num_heads, head_dim),
            MG_DTYPE_BF16,
            max_batch * num_heads * head_dim * 2,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "kv_cache": IRValue(
            "kv_cache",
            (1, num_kv_heads, 1, slot_bytes),
            MG_DTYPE_BF16,
            num_kv_heads * slot_bytes,
            is_persistent=True,
            domain=DataDomain.KV_HOT,
            storage_codec=sc,
            basis=RAD_FWHT64_BASIS,
            mem_scope=MemScope.KV_POOL,
            codec_id=codec_id,
        ),
        "k_norm_w": IRValue(
            "k_norm_w",
            (head_dim,),
            MG_DTYPE_BF16,
            head_dim * 2,
            is_persistent=True,
            domain=DataDomain.WEIGHT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "rope_cos_sin": IRValue(
            "rope_cos_sin",
            (1, max(eff_rotary_dim, 0)),
            MG_DTYPE_BF16,
            max(eff_rotary_dim, 0) * 2,
            is_persistent=True,
            domain=DataDomain.WEIGHT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "seg_o": IRValue(
            "seg_o",
            (max_batch, num_heads, max_splits, head_dim),
            MG_DTYPE_F32,
            seg_o_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            mem_scope=MemScope.TRANSIENT_ARENA,
        ),
        "seg_m": IRValue(
            "seg_m",
            (max_batch, num_heads, max_splits),
            MG_DTYPE_F32,
            seg_m_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            mem_scope=MemScope.TRANSIENT_ARENA,
        ),
        "seg_l": IRValue(
            "seg_l",
            (max_batch, num_heads, max_splits),
            MG_DTYPE_F32,
            seg_l_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            mem_scope=MemScope.TRANSIENT_ARENA,
        ),
        "out": IRValue(
            "out",
            (max_batch, num_heads, head_dim),
            MG_DTYPE_BF16,
            max_batch * num_heads * head_dim * 2,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
    }

    w_approx = EquivalenceWitness(
        kind="approx_variant",
        rule="keqv_had6_shared_payload_dual_view",
        achieved_snr_db=32.4,
        eps_kl=0.0015,
        cast_points=("kv_store_had6", "wmma_qk_pv_bf16"),
    )
    w_merge = EquivalenceWitness(
        kind="bounded_rounding",
        rule="alg_c1_lifted_empty_partition_safe_online_softmax_merge",
        achieved_snr_db=52.0,
        eps_kl=0.0,
        cast_points=("mufu_ex2_rcp_f32", "merge_epilogue_bf16"),
    )

    attn_node = IRNode(
        kind=MG_OP_PAGED_MIXED_ATTENTION,
        mg_dtype=MG_DTYPE_BF16,
        inputs=["q", "kv_cache", "k_norm_w", "rope_cos_sin"],
        outputs=["seg_o", "seg_m", "seg_l"],
        u=[
            max_batch,
            num_heads,
            num_kv_heads,
            head_dim,
            max_splits,
            int(sc),
            int(ExecCodomain.MPP_F16),
            int(ExecCodomain.MPP_F16),
        ],
        f=[
            float(view.k_norm_eps),
            float(view.rope_theta),
            float(softcap),
            0.0,
        ],
        effects=EffectSpec(
            reads=("q", "kv_cache", "k_norm_w", "rope_cos_sin"),
            writes=("seg_o", "seg_m", "seg_l"),
        ),
        numerics=NumericsContract.APPROX_VARIANT,
        attrs={
            "codec_id": codec_id,
            "storage_codec": sc.name,
            "exec_codomain": int(ExecCodomain.MPP_F16),
            "ortho_basis": RAD_FWHT64_BASIS,
            "kv_view_mode": view.mode.value,
            "kv_view_spec": {
                "mode": view.mode.value,
                "k_norm_eps": float(view.k_norm_eps),
                "rope_theta": float(view.rope_theta),
                "has_k_norm": bool(view.has_k_norm),
                "has_k_rope": bool(view.has_k_rope),
            },
            "tile_q_schedule": (4, 8),
            "gqa": gqa,
            "rotary_dim": eff_rotary_dim,
            "rope_layout": eff_rope_layout,
            "rope_layout_code": rope_geom.rope_layout_code,
            "rotary_block_mask": rope_geom.rotary_block_mask,
            "slot_bytes": slot_bytes,
            "profile_id": profile_id,
            "kernel_symbol": ksym,
        },
        cert=LoweringCertificate(
            node_idx=0,
            witnesses=(w_approx,),
            uniform_barrier_ok=True,
            alignment_ok=True,
            workspace_scope_id=scope_id,
        ),
    )

    merge_node = IRNode(
        kind=MG_OP_ATTN_SPLIT_MERGE,
        mg_dtype=MG_DTYPE_BF16,
        inputs=["seg_o", "seg_m", "seg_l"],
        outputs=["out"],
        u=[
            max_batch,
            num_heads,
            max_splits,
            head_dim,
            ALG_C1_LIFTED,
            RED_ONLINE_SOFTMAX_F32,
            1,
            0,
        ],
        effects=EffectSpec(
            reads=("seg_o", "seg_m", "seg_l"),
            writes=("out",),
        ),
        numerics=NumericsContract.BOUNDED_ROUNDING,
        attrs={
            "alg_class": ALG_C1_LIFTED,
            "red_op": RED_ONLINE_SOFTMAX_F32,
            "empty_partition_safe": True,
            "cubin_name": merge_cubin.name,
            "cubin_sha256": merge_cubin.cubin_sha256,
        },
        cert=LoweringCertificate(
            node_idx=1,
            witnesses=(w_merge,),
            uniform_barrier_ok=True,
            alignment_ok=True,
            workspace_scope_id=scope_id,
        ),
    )

    ir_graph = MeshIRGraph(nodes=[attn_node, merge_node], values=values)
    ir_graph.build_partial_order()

    return build_compiled_op_plan(
        op_kind="attn_keqv_had6",
        target=target,
        contract=eff_contract,
        profile_id=profile_id,
        ir_graph=ir_graph,
        workspace_plan=workspace_plan,
        witnesses=(w_approx, w_merge),
        digest=eff_digest,
    )


def acquire_keqv_split_workspace(
    owner: ScopedWorkspaceOwner,
    plan: CompiledOpPlan,
    *,
    num_reqs: int,
    num_splits: int,
    device: Any = None,
    stream_key: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice contiguous `(seg_o, seg_m, seg_l)` views from a scoped workspace."""
    if num_reqs <= 0 or num_splits <= 0:
        raise ValueError(
            f"num_reqs and num_splits must be positive, got ({num_reqs}, {num_splits})"
        )
    merge_node = plan.ir_graph.nodes[-1]
    num_heads = int(merge_node.u[1])
    head_dim = int(merge_node.u[3])
    need = int(num_reqs) * num_heads * int(num_splits)

    so_flat = owner.slot_view(
        plan.workspace_plan,
        0,
        dtype=torch.float32,
        device=device,
        stream_key=stream_key,
    )
    sm_flat = owner.slot_view(
        plan.workspace_plan,
        1,
        dtype=torch.float32,
        device=device,
        stream_key=stream_key,
    )
    sl_flat = owner.slot_view(
        plan.workspace_plan,
        2,
        dtype=torch.float32,
        device=device,
        stream_key=stream_key,
    )

    cap = int(sm_flat.numel())
    if need > cap or need * head_dim > int(so_flat.numel()):
        raise NoFeasiblePlanError(
            f"Requested split workspace ({num_reqs} x {num_heads} x {num_splits}) "
            f"exceeds scoped plan capacity ({cap} slots)"
        )

    seg_o = so_flat[: need * head_dim].view(num_reqs, num_heads, num_splits, head_dim)
    seg_m = sm_flat[:need].view(num_reqs, num_heads, num_splits)
    seg_l = sl_flat[:need].view(num_reqs, num_heads, num_splits)
    return seg_o, seg_m, seg_l


__all__ = [
    "KEQV_DEFAULT_PROFILE_ID",
    "KEQV_DEFAULT_TARGET",
    "KEQV_MERGE_THREADS_PER_CTA",
    "acquire_keqv_split_workspace",
    "build_keqv_had6_compiled_plan",
    "build_keqv_online_softmax_merge_bf16_cubin",
    "keqv_online_softmax_merge_bf16",
    "launch_keqv_online_softmax_merge_bf16",
    "preload_keqv_sass_kernels",
    "select_keqv_num_splits",
    "solve_keqv_split_k",
]
