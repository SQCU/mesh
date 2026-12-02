# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage 2 SM120 Literal-SASS Fused MoE NVFP4 Decode Kernels (FC1+GeGLU & FC2+Reduce).

Collapses the 12-kernel FLASHINFER_CUTLASS NVFP4 MoE decode pipeline
(scaled_fp4_quant + shuffle_rows + mm_data + zero_() + grouped_gemm1 + gelu_quant +
grouped_gemm2 + finalize_reduce) into TWO pure-Python emitted SM120 ELF64 cubins:

  1. ``sass_moe_nvfp4_fc1_geglu``:
     - Grid: ``(ceil(I / 8), topk, M)``, Block: ``(256, 1, 1)`` (8 warps/CTA).
     - Dynamic SMEM: ``align64(H) * 2`` bytes (e.g. 5,632 B for Gemma-4 H=2816).
     - Exits on remote experts (EP filtering via ``local_e = global_e - ep_start``).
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

import math
import struct
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

import torch

from .codec_registry import (
    CODEC_DEFINITIONS,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    LoweringCertificate,
    MemScope,
    NoFeasiblePlanError,
    NumericsContract,
    ShardSpec,
    StorageCodec,
    WorkloadContract,
)
from .compiled_plan import (
    CompiledOpPlan,
    ScopedWorkspaceOwner,
    ScopedWorkspacePlan,
    WorkspaceSlotSpec,
)
from .hardware_model import (
    RTX_5090_NODE,
    HwOperand,
    NodeArch,
    derive_tiling_and_occupancy,
    get_node_arch,
)
from .numerics_ir import (
    MG_BUF_TRANSIENT,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_OP_ELEMENTWISE,
    MG_OP_MOE_GROUPED_WCODEC,
    MG_OP_MOE_ROUTE_BUCKET,
    MG_OP_QUANT_MATERIALIZE,
    IRNode,
    IRValue,
    MeshIRGraph,
)
from .sm120_assembler import AssembledCubin, KernelParam, SasserProgram
from .sm120_isa import (
    PT,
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
    insn_fmnmx,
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


def moe_max_dim_for_node(
    node_arch: str | NodeArch = RTX_5090_NODE,
    *,
    max_rows: int = 8,
) -> int:
    """Derive max MoE feature dimension fitting CTA SRAM on ``node_arch``."""
    node = get_node_arch(node_arch)
    feas = derive_tiling_and_occupancy(
        node,
        elem_bytes=2,
        warps_per_cta=8,
        max_unroll=max_rows,
        alignment=node.fwht_quantum,
    )
    isa_cap = 4096 if node.backend == "cuda_sm120" else feas.max_k_in_sram
    return min(feas.max_k_in_sram, isa_cap)


_SM120_MOE_FEAS = derive_tiling_and_occupancy(
    RTX_5090_NODE, elem_bytes=2, warps_per_cta=8, max_unroll=8, alignment=64
)
MOE_SASS_WARPS_PER_CTA = _SM120_MOE_FEAS.recommended_warps_per_cta
MOE_SASS_THREADS_PER_CTA = MOE_SASS_WARPS_PER_CTA * RTX_5090_NODE.primary_cu.warp_size
MOE_SASS_MAX_DIM = moe_max_dim_for_node(RTX_5090_NODE)
MOE_SASS_SUPPORTED_ACTIVATIONS: tuple[str, ...] = ("gelu_tanh", "silu", "relu2")

_ACT_KERNEL_SUFFIX: dict[str, str] = {
    "gelu_tanh": "geglu",
    "silu": "swiglu",
    "relu2": "relu2",
}
_ACT_WITNESS_RULE: dict[str, str] = {
    "gelu_tanh": "Grouped FC1 with FP32 tanh GeGLU",
    "silu": "Grouped FC1 with FP32 tanh SiLU",
    "relu2": "Grouped FC1 with FP32 ReLU2",
}
_ACT_ALU_OPS: dict[str, float] = {
    "gelu_tanh": 11.0,
    "silu": 7.0,
    "relu2": 3.0,
}

_F32_HALF = struct.unpack("<I", struct.pack("<f", 0.5))[0]
_F32_ONE = struct.unpack("<I", struct.pack("<f", 1.0))[0]
_F32_GELU_C0 = struct.unpack("<I", struct.pack("<f", 0.044715))[0]
_F32_GELU_C1 = struct.unpack("<I", struct.pack("<f", 0.7978845608028654))[0]


def _normalize_moe_activation(activation: str) -> str:
    """Validate and return a supported SM120 literal-SASS gated MoE activation."""
    if activation not in MOE_SASS_SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported SM120 SASS MoE activation {activation!r}; "
            f"supported={MOE_SASS_SUPPORTED_ACTIVATIONS}"
        )
    return activation


def _emit_gated_activation(
    prog: SasserProgram,
    r_gate: int,
    r_up: int,
    r_out: int,
    r_tmp: int,
    activation: str,
) -> None:
    """Emit ``act(r_gate) * r_up`` into ``r_out`` using scratch register ``r_tmp``.

    Args:
        prog: Target SM120 SASS program builder.
        r_gate: FP32 register holding gate pre-activation.
        r_up: FP32 register holding up projection.
        r_out: Output FP32 scratch register (must not alias ``r_gate`` or ``r_up``).
        r_tmp: Secondary FP32 scratch register (distinct from ``r_out``,
            ``r_gate``, and ``r_up``).
        activation: One of ``("gelu_tanh", "silu", "relu2")``.

    Raises:
        ValueError: If ``activation`` is unsupported or registers alias.
    """
    act = _normalize_moe_activation(activation)
    if r_out == r_tmp or r_out in (r_gate, r_up) or r_tmp in (r_gate, r_up):
        raise ValueError(
            f"Scratch registers (r_out={r_out}, r_tmp={r_tmp}) must be distinct "
            f"from inputs (r_gate={r_gate}, r_up={r_up})"
        )
    if act == "gelu_tanh":
        prog.emit(insn_fmul(r_out, r_gate, r_gate))
        prog.emit(insn_fmul(r_out, r_out, r_gate))
        prog.emit(insn_mov_imm(r_tmp, _F32_GELU_C0))
        prog.emit(insn_ffma(r_out, r_out, r_tmp, r_gate))
        prog.emit(insn_fmul_imm(r_out, r_out, _F32_GELU_C1))
        prog.emit(insn_mufu_tanh(r_out, r_out))
        prog.emit(insn_mov_imm(r_tmp, _F32_ONE))
        prog.emit(insn_fadd(r_out, r_out, r_tmp))
        prog.emit(insn_fmul_imm(r_tmp, r_gate, _F32_HALF))
        prog.emit(insn_fmul(r_out, r_tmp, r_out))
        prog.emit(insn_fmul(r_out, r_out, r_up))
    elif act == "silu":
        prog.emit(insn_fmul_imm(r_out, r_gate, _F32_HALF))
        prog.emit(insn_mufu_tanh(r_out, r_out))
        prog.emit(insn_mov_imm(r_tmp, _F32_ONE))
        prog.emit(insn_fadd(r_out, r_out, r_tmp))
        prog.emit(insn_fmul_imm(r_tmp, r_gate, _F32_HALF))
        prog.emit(insn_fmul(r_out, r_tmp, r_out))
        prog.emit(insn_fmul(r_out, r_out, r_up))
    else:  # relu2: max(gate, 0.0)^2 * up
        prog.emit(insn_fmnmx(r_out, r_gate, RZ, is_max=True))
        prog.emit(insn_fmul(r_out, r_out, r_out))
        prog.emit(insn_fmul(r_out, r_out, r_up))


def _apply_gated_activation_ref(
    gate: torch.Tensor, up: torch.Tensor, activation: str
) -> torch.Tensor:
    """Reference FP32 gated activation matching ``_emit_gated_activation``."""
    act = _normalize_moe_activation(activation)
    if act == "gelu_tanh":
        return torch.nn.functional.gelu(gate, approximate="tanh") * up
    if act == "silu":
        return torch.nn.functional.silu(gate) * up
    return torch.nn.functional.relu(gate).square() * up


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


@lru_cache(maxsize=8)
def build_moe_nvfp4_fc1_cubin(activation: str = "gelu_tanh") -> AssembledCubin:
    """Fused SM120 literal-SASS MoE NVFP4 FC1 (up+gate) + gated activation.

    Grid: (ceil(I / 8), topk, M), Block: (256, 1, 1) (8 warps/CTA).
    Dynamic SMEM: moe_sass_smem_bytes(H).
    Assumes FlashInfer w13 layout: rows [0..I-1] = up (w3), rows [I..2*I-1] = gate (w1).
    Requires H % 64 == 0, H <= 4096, I % 8 == 0 (I % 64 == 0 for FC2).

    Args:
        activation: Gated activation in ``("gelu_tanh", "silu", "relu2")``.

    Returns:
        Assembled SM120 ELF64 cubin.
    """
    act = _normalize_moe_activation(activation)
    prog = SasserProgram(
        name=f"sass_moe_nvfp4_fc1_{_ACT_KERNEL_SUFFIX[act]}",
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
    # R8 = slot (m * topk + k), R9 = local_e, R10 = m_idx, R11 = h_dim >> 6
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
    # Unsigned GE also catches negative local expert IDs.
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 9, 42))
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

    # Gated activation: act(gate) * up -> R45 (scratch R46)
    _emit_gated_activation(prog, 13, 12, 45, 46, act)

    # Store BF16 to inter[slot * I + i_idx]
    prog.emit(insn_imad_reg(46, 8, 6, 4))  # slot * I + i_idx
    prog.emit(insn_ldc(32, prog.cbank_off("p_inter"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(32, 46, 2, 32))
    prog.emit(insn_f2fp_bf16_pack(47, RZ, 45))
    prog.emit(insn_stg_e(32, 47, 6, width=MemWidth.U16))
    prog.emit(insn_exit())
    return prog.assemble()


def build_moe_nvfp4_fc1_geglu_cubin() -> AssembledCubin:
    """Backwards-compatible alias for ``build_moe_nvfp4_fc1_cubin('gelu_tanh')``."""
    return build_moe_nvfp4_fc1_cubin("gelu_tanh")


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
    # R8 = k_iter, R9 = m_idx, R10 = slot (m * topk + k), R11 = I >> 6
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


MOE_SASS_MAX_POST_ROWS = 96
_MOE_TILE_ROWS = 8
_MOE_TILE_WORDS = 2 + _MOE_TILE_ROWS
_MOE_PANEL_K = 2048
_MOE_MAX_TOPK = 64
_MOE_MAX_LOCAL_EXPERTS = 4096


def _emit_smem_base(prog: SasserProgram) -> None:
    prog.emit(insn_s2ur(5, SpecialReg.CGA_CTA_ID))
    prog.emit(insn_umov_imm(4, SM120_RESERVED_SMEM_BYTES))
    prog.emit(insn_ulea(4, 5, 4, 0x18))


@lru_cache(maxsize=1)
def build_moe_route_bucket_cubin() -> AssembledCubin:
    """Pack tiles in first-slot order, preserving every original slot index."""
    prog = SasserProgram(
        name="sass_moe_route_bucket",
        params=[
            KernelParam("p_ids", "u64"),
            KernelParam("p_tiles", "u64"),
            KernelParam("p_num_tiles", "u64"),
            KernelParam("num_slots", "u32"),
            KernelParam("ep_start", "u32"),
            KernelParam("num_experts", "u32"),
        ],
        required_block_dim=(MOE_SASS_THREADS_PER_CTA, 1, 1),
    )
    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    _emit_smem_base(prog)
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_ldc(1, prog.cbank_off("num_slots")))
    prog.emit(insn_ldc(2, prog.cbank_off("num_experts")))
    prog.emit(insn_ldc(3, prog.cbank_off("ep_start")))
    prog.emit(insn_ldc(16, prog.cbank_off("p_ids"), width=MemWidth.B64))
    prog.emit(insn_imad_imm(4, 1, 4, RZ))
    prog.emit(insn_lea_ur(4, 4, 4, 0))

    # Shared layout: flattened IDs, then one packed (tile + 1, count) per expert.
    for label, bound in (("init_ids", 1), ("init_heads", 2)):
        prog.emit(insn_mov_reg(5, 0))
        prog.emit(insn_bssy(f"{label}_reconv"))
        prog.label(label)
        prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 5, bound))
        prog.emit(insn_bra(f"{label}_done", pred=0))
        prog.emit(insn_imad_imm(6, 5, 4, 4 if bound == 2 else RZ))
        if bound == 1:
            prog.emit(insn_imad_wide_u32_imm(18, 5, 4, 16))
            prog.emit(insn_ldg_e(7, 18, 6, width=MemWidth.B32))
            prog.emit(insn_lea_ur(6, 6, 4, 0))
        prog.emit(insn_sts_reg(6, 7 if bound == 1 else RZ))
        prog.emit(insn_iadd_imm(5, 5, MOE_SASS_THREADS_PER_CTA))
        prog.emit(insn_bra(label))
        prog.label(f"{label}_done")
        prog.emit(insn_bsync())
        prog.label(f"{label}_reconv")
    prog.emit(insn_bar_sync(0))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.NE, 0, 0))
    prog.emit(insn_exit(pred=0))

    prog.emit(insn_mov_imm(5, 0))  # slot
    prog.emit(insn_mov_imm(8, 0))  # active tiles
    prog.emit(insn_ldc(20, prog.cbank_off("p_tiles"), width=MemWidth.B64))
    prog.label("bucket_next_slot")
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 5, 1))
    prog.emit(insn_bra("bucket_done", pred=0))
    prog.emit(insn_imad_imm(6, 5, 4, RZ))
    prog.emit(insn_lea_ur(6, 6, 4, 0))
    prog.emit(insn_lds_reg(7, 6))
    prog.emit(insn_iadd_reg(7, 7, 3, neg_b=True))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 7, 2))
    prog.emit(insn_bra("bucket_skip", pred=0))
    prog.emit(insn_imad_imm(9, 7, 4, 4))
    prog.emit(insn_lds_reg(10, 9))
    prog.emit(insn_lop3_and_imm(11, 10, 15))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 10, 0))
    prog.emit(insn_bra("bucket_new_tile", pred=0))
    prog.emit(insn_isetp_u32_imm(0, CmpOp.EQ, 11, _MOE_TILE_ROWS))
    prog.emit(insn_bra("bucket_new_tile", pred=0))
    prog.emit(insn_shf_r_u32(12, 10, 4))
    prog.emit(insn_iadd_imm(12, 12, -1))
    prog.emit(insn_imad_wide_u32_imm(22, 12, 4 * _MOE_TILE_WORDS, 20))
    prog.emit(insn_bra("bucket_append"))
    prog.label("bucket_new_tile")
    prog.emit(insn_mov_reg(12, 8))
    prog.emit(insn_iadd_imm(8, 8, 1))
    prog.emit(insn_mov_imm(11, 0))
    prog.emit(insn_imad_wide_u32_imm(22, 12, 4 * _MOE_TILE_WORDS, 20))
    prog.emit(insn_stg_e(22, 7, 6, width=MemWidth.B32))
    prog.label("bucket_append")
    prog.emit(insn_imad_wide_u32_imm(24, 11, 4, 22))
    prog.emit(insn_stg_e(24, 5, 6, width=MemWidth.B32, offset=8))
    prog.emit(insn_iadd_imm(11, 11, 1))
    prog.emit(insn_stg_e(22, 11, 6, width=MemWidth.B32, offset=4))
    prog.emit(insn_iadd_imm(12, 12, 1))
    prog.emit(insn_imad_imm(10, 12, 16, 11))
    prog.emit(insn_sts_reg(9, 10))
    prog.label("bucket_skip")
    prog.emit(insn_iadd_imm(5, 5, 1))
    prog.emit(insn_bra("bucket_next_slot"))

    prog.label("bucket_done")
    prog.emit(insn_ldc(22, prog.cbank_off("p_num_tiles"), width=MemWidth.B64))
    prog.emit(insn_stg_e(22, 8, 6, width=MemWidth.B32))
    prog.emit(insn_exit())
    return prog.assemble()


def _emit_grouped_weight_decode(prog: SasserProgram, row: int, pairs: int) -> None:
    """Decode packed weights and one CUTLASS scale into registers shared by slots."""
    packed, scales = 16 + 2 * row, 17 + 2 * row
    scale, weights = 42 + row, 48 + 8 * row
    prog.emit(
        insn_ldg_e(
            packed, 32 + 4 * row, 6, width=MemWidth.B32 if pairs == 4 else MemWidth.U8
        )
    )
    prog.emit(insn_ldg_e(scales, 34 + 4 * row, 6, width=MemWidth.B32))
    prog.emit(insn_f2fp_f16_e4m3(40, scales, hi_half=False))
    prog.emit(insn_f2fp_f16_e4m3(41, scales, hi_half=True))
    prog.emit(insn_fsel(40, 41, 40, 3))
    prog.emit(insn_hadd2_f32_cvt(41, 40, hi_half=False))
    prog.emit(insn_hadd2_f32_cvt(scale, 40, hi_half=True))
    prog.emit(insn_fsel(scale, scale, 41, 4))
    for pair in range(pairs):
        source = packed
        if pair:
            prog.emit(insn_shf_r_u32(40, packed, 8 * pair))
            source = 40
        prog.emit(insn_f2fp_f16_e2m1(41, source))
        prog.emit(insn_hadd2_f32_cvt(weights + 2 * pair, 41, hi_half=False))
        prog.emit(insn_hadd2_f32_cvt(weights + 2 * pair + 1, 41, hi_half=True))


def _emit_grouped_panel_dot(prog: SasserProgram, *, fc1: bool, pairs: int) -> None:
    label = f"dot_{pairs}x"
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 11, 10))
    prog.emit(insn_bra(f"{label}_done", pred=0))

    # Recompute packed weight, scale and SMEM cursors for this section of the panel.
    prog.emit(insn_shf_r_u32(13, 1, 3) if pairs == 4 else insn_mov_imm(13, 0))
    prog.emit(insn_iadd_reg(14, 11, 13))
    prog.emit(insn_imad_imm(13, 1, pairs, RZ))
    prog.emit(insn_imad_imm(13, 11, 32, 13))
    for row in range(2 if fc1 else 1):
        prog.emit(insn_imad_wide_u32_imm(32 + 4 * row, 13, 1, 24 + 4 * row))
        prog.emit(insn_imad_wide_u32_imm(34 + 4 * row, 14, 512, 26 + 4 * row))
    prog.emit(insn_iadd_reg(15, 11, 8, neg_b=True))
    prog.emit(insn_imad_imm(15, 15, 128, RZ))
    prog.emit(insn_imad_imm(15, 1, 4 * pairs, 15))
    prog.emit(insn_lea_ur(15, 15, 4, 0))
    prog.emit(insn_shf_r_u32(13, 1, 1 if pairs == 4 else 3))
    prog.emit(insn_lop3_and_imm(13, 13, 3))
    prog.emit(insn_isetp_u32_imm(3, CmpOp.GE, 13, 2))
    prog.emit(insn_lop3_and_imm(13, 13, 1))
    prog.emit(insn_isetp_u32_imm(4, CmpOp.NE, 13, 0))

    prog.label(label)
    for row in range(2 if fc1 else 1):
        _emit_grouped_weight_decode(prog, row, pairs)
    prog.emit(insn_mov_reg(19, 15))
    for slot in range(_MOE_TILE_ROWS):
        if slot:
            prog.emit(insn_isetp_u32_imm(0, CmpOp.LE, 3, slot))
            prog.emit(insn_bra(f"{label}_advance", pred=0))
            prog.emit(insn_iadd_reg(19, 19, 7))
        prog.emit(
            insn_lds_reg(20, 19, width=MemWidth.B128 if pairs == 4 else MemWidth.B32)
        )
        prog.emit(insn_mov_imm(44, 0))
        if fc1:
            prog.emit(insn_mov_imm(45, 0))
        for pair in range(pairs):
            prog.emit(insn_prmt_imm(46, 20 + pair, 0x1044, RZ))
            prog.emit(insn_prmt_imm(47, 20 + pair, 0x3244, RZ))
            for row in range(2 if fc1 else 1):
                w, dot = 48 + 8 * row + 2 * pair, 44 + row
                if pairs == 1:
                    prog.emit(insn_fmul(dot, 46, w))
                else:
                    prog.emit(insn_ffma(dot, 46, w, dot))
                prog.emit(insn_ffma(dot, 47, w + 1, dot))
        for row in range(2 if fc1 else 1):
            acc = 80 + 8 * row + slot
            prog.emit(insn_ffma(acc, 44 + row, 42 + row, acc))
    prog.label(f"{label}_advance")
    for row in range(2 if fc1 else 1):
        prog.emit(insn_iadd64_imm(32 + 4 * row, 32 + 4 * row, 32 * pairs))
        prog.emit(insn_iadd64_imm(34 + 4 * row, 34 + 4 * row, 512 * pairs))
    prog.emit(insn_iadd_imm(15, 15, 128 * pairs))
    prog.emit(insn_iadd_imm(11, 11, pairs))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 11, 10))
    prog.emit(insn_bra(label, pred=0))
    prog.label(f"{label}_done")


def _build_moe_nvfp4_grouped_cubin(
    *, fc1: bool, activation: str = "gelu_tanh"
) -> AssembledCubin:
    act = _normalize_moe_activation(activation)
    ptrs = ["p_in", "p_out", "p_tiles", "p_num_tiles", "p_w", "p_sf"]
    if fc1:
        ptrs += ["p_alpha", "p_gscale"]
    prog = SasserProgram(
        name=f"sass_moe_nvfp4_grouped_fc1_{_ACT_KERNEL_SUFFIX[act]}"
        if fc1
        else "sass_moe_nvfp4_grouped_fc2",
        params=[KernelParam(name, "u64") for name in ptrs]
        + [
            KernelParam("in_dim", "u32"),
            KernelParam("out_dim", "u32"),
            KernelParam("sf_expert_stride", "u32"),
            KernelParam("slot_div_magic", "u32"),
        ],
        required_block_dim=(MOE_SASS_THREADS_PER_CTA, 1, 1),
    )
    # R0..7: thread, lane, output row, tile count, expert, input/output dim, divisor.
    # R8..15: panel bounds and dot cursors. R24..39: weight/scale bases and cursors.
    # R64..79: slots and input rows; R80..95: per-slot FP32 accumulators.
    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(16, SpecialReg.CTAID_Y))
    prog.emit(insn_ldc(40, prog.cbank_off("p_num_tiles"), width=MemWidth.B64))
    prog.emit(insn_ldg_e(17, 40, 6, width=MemWidth.B32))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 16, 17))
    prog.emit(insn_exit(pred=0))

    prog.emit(insn_ldc(40, prog.cbank_off("p_tiles"), width=MemWidth.B64))
    prog.emit(insn_imad_wide_u32_imm(40, 16, 4 * _MOE_TILE_WORDS, 40))
    prog.emit(insn_ldg_e(4, 40, 6, width=MemWidth.B32))
    prog.emit(insn_ldg_e(3, 40, 6, width=MemWidth.B32, offset=4))
    prog.emit(insn_ldc(7, prog.cbank_off("slot_div_magic")))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.EQ, 7, 0))
    for slot in range(_MOE_TILE_ROWS):
        prog.emit(insn_isetp_u32_imm(0, CmpOp.LE, 3, slot))
        prog.emit(insn_bra("slots_loaded", pred=0))
        prog.emit(insn_ldg_e(64 + slot, 40, 6, width=MemWidth.B32, offset=8 + 4 * slot))
        if fc1:
            prog.emit(insn_imad_wide_u32_reg(16, 64 + slot, 7, pred=1, neg=True))
            prog.emit(insn_mov_reg(72 + slot, 17, pred=1, neg=True))
        prog.emit(insn_mov_reg(72 + slot, 64 + slot, pred=1 if fc1 else PT))
        prog.emit(insn_mov_imm(80 + slot, 0))
        if fc1:
            prog.emit(insn_mov_imm(88 + slot, 0))
    prog.label("slots_loaded")

    _emit_smem_base(prog)
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_lop3_and_imm(1, 0, 31))
    prog.emit(insn_s2r(16, SpecialReg.CTAID_X))
    prog.emit(insn_shf_r_u32(2, 0, 5))
    prog.emit(insn_imad_imm(2, 16, MOE_SASS_WARPS_PER_CTA, 2))
    prog.emit(insn_ldc(5, prog.cbank_off("in_dim")))
    prog.emit(insn_ldc(6, prog.cbank_off("out_dim")))

    # Each warp owns a row, and supported dimensions have whole CTAs of rows.
    prog.emit(insn_shf_r_u32(16, 5, 1))
    prog.emit(insn_shf_r_u32(17, 5, 6))
    prog.emit(insn_imad_imm(18, 6, 2 if fc1 else 1, RZ))
    prog.emit(insn_ldc(40, prog.cbank_off("p_w"), width=MemWidth.B64))
    prog.emit(insn_ldc(32, prog.cbank_off("p_sf"), width=MemWidth.B64))
    prog.emit(insn_ldc(19, prog.cbank_off("sf_expert_stride")))
    prog.emit(insn_imad_wide_u32_reg(32, 4, 19, 32))
    for row in range(2 if fc1 else 1):
        prog.emit(insn_iadd_reg(19, 2, 6 if row else RZ))
        prog.emit(insn_imad_reg(20, 4, 18, 19))
        prog.emit(insn_imad_wide_u32_reg(24 + 4 * row, 20, 16, 40))
        _emit_cutlass_sf_row_offset(prog, 19, 17, 20, 21)
        prog.emit(insn_imad_wide_u32_imm(26 + 4 * row, 20, 1, 32))

    prog.emit(insn_mov_imm(7, _MOE_PANEL_K))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 5, 7))
    prog.emit(insn_mov_reg(7, 5, pred=0))
    prog.emit(insn_imad_imm(7, 7, 2, RZ))
    prog.emit(insn_mov_imm(8, 0))
    prog.label("panel")
    prog.emit(insn_iadd_imm(12, 8, _MOE_PANEL_K // 64))
    prog.emit(insn_shf_r_u32(17, 5, 6))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GT, 12, 17))
    prog.emit(insn_mov_reg(12, 17, pred=0))
    prog.emit(insn_iadd_reg(19, 12, 8, neg_b=True))
    prog.emit(insn_imad_imm(19, 19, 128, RZ))
    prog.emit(insn_imad_imm(16, 0, 16, RZ))
    prog.emit(insn_ldc(32, prog.cbank_off("p_in"), width=MemWidth.B64))
    prog.emit(insn_imad_imm(17, 5, 2, RZ))
    prog.emit(insn_imad_imm(18, 8, 128, 16))
    prog.emit(insn_lea_ur(16, 16, 4, 0))

    prog.emit(insn_bssy("panel_copy_reconv"))
    prog.emit(insn_imad_imm(20, 0, 16, RZ))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 20, 19))
    prog.emit(insn_bra("panel_copy_done", pred=0))
    for slot in range(_MOE_TILE_ROWS):
        prog.emit(insn_isetp_u32_imm(0, CmpOp.LE, 3, slot))
        prog.emit(insn_bra("panel_copy_done", pred=0))
        prog.emit(insn_imad_wide_u32_reg(40, 72 + slot, 17, 32))
        prog.emit(insn_imad_wide_u32_imm(40, 18, 1, 40))
        prog.emit(insn_ldg_e(20, 40, 6, width=MemWidth.B128))
        prog.emit(insn_sts_reg(16, 20, width=MemWidth.B128))
        if slot + 1 < _MOE_TILE_ROWS:
            prog.emit(insn_iadd_reg(16, 16, 7))
    prog.label("panel_copy_done")
    prog.emit(insn_bsync())
    prog.label("panel_copy_reconv")
    prog.emit(insn_bar_sync(0))

    prog.emit(insn_mov_reg(11, 8))
    prog.emit(insn_lop3_and_imm(10, 12, 0xFFFFFFFC))
    _emit_grouped_panel_dot(prog, fc1=fc1, pairs=4)
    prog.emit(insn_mov_reg(10, 12))
    _emit_grouped_panel_dot(prog, fc1=fc1, pairs=1)
    prog.emit(insn_shf_r_u32(17, 5, 6))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 12, 17))
    prog.emit(insn_bra("epilogue", pred=0))
    prog.emit(insn_bar_sync(0))
    prog.emit(insn_mov_reg(8, 12))
    prog.emit(insn_bra("panel"))

    prog.label("epilogue")
    prog.emit(insn_ldc(32, prog.cbank_off("p_out"), width=MemWidth.B64))
    if fc1:
        for ptr, reg in (("p_alpha", 18), ("p_gscale", 19)):
            prog.emit(insn_ldc(40, prog.cbank_off(ptr), width=MemWidth.B64))
            prog.emit(insn_imad_wide_u32_imm(40, 4, 4, 40))
            prog.emit(insn_ldg_e(reg, 40, 6, width=MemWidth.B32))
        prog.emit(insn_fmul(19, 18, 19))
    prog.emit(insn_isetp_u32_imm(1, CmpOp.EQ, 1, 0))
    for slot in range(_MOE_TILE_ROWS):
        prog.emit(insn_isetp_u32_imm(0, CmpOp.LE, 3, slot))
        prog.emit(insn_exit(pred=0))
        up, gate = 80 + slot, 88 + slot
        _emit_warp_reduce_sum(prog, up, 45)
        if fc1:
            _emit_warp_reduce_sum(prog, gate, 45)
            prog.emit(insn_fmul(up, up, 19))
            prog.emit(insn_fmul(gate, gate, 19))
            _emit_gated_activation(prog, gate, up, 45, 46, act)
            prog.emit(insn_f2fp_bf16_pack(up, RZ, 45))
        prog.emit(insn_imad_reg(16, 64 + slot, 6, 2))
        prog.emit(insn_imad_wide_u32_imm(40, 16, 2 if fc1 else 4, 32))
        prog.emit(
            insn_stg_e(40, up, 6, width=MemWidth.U16 if fc1 else MemWidth.B32, pred=1)
        )
    prog.emit(insn_exit())
    return prog.assemble()


@lru_cache(maxsize=8)
def build_moe_nvfp4_grouped_cubin(
    fc1: bool = True, activation: str = "gelu_tanh"
) -> AssembledCubin:
    """Assemble grouped SM120 NVFP4 MoE FC1 (with gated activation) or FC2 cubin.

    Args:
        fc1: When True, emit grouped FC1 + ``activation``; otherwise emit FC2.
        activation: Gated activation in ``("gelu_tanh", "silu", "relu2")``.

    Returns:
        Assembled SM120 ELF64 cubin.
    """
    return _build_moe_nvfp4_grouped_cubin(fc1=fc1, activation=activation)


def build_moe_nvfp4_grouped_fc1_geglu_cubin(
    activation: str = "gelu_tanh",
) -> AssembledCubin:
    """Assemble grouped FC1 cubin (defaults to ``gelu_tanh`` for compatibility)."""
    return build_moe_nvfp4_grouped_cubin(fc1=True, activation=activation)


def build_moe_nvfp4_grouped_fc2_cubin() -> AssembledCubin:
    """Assemble grouped FC2 cubin."""
    return build_moe_nvfp4_grouped_cubin(fc1=False)


@lru_cache(maxsize=1)
def build_moe_nvfp4_slot_combine_cubin() -> AssembledCubin:
    """Read only current local slots and reduce them in ascending top-k order."""
    prog = SasserProgram(
        name="sass_moe_nvfp4_slot_combine",
        params=[
            KernelParam(name, "u64")
            for name in (
                "p_ids",
                "p_weights",
                "p_slots",
                "p_alpha",
                "p_gscale",
                "p_out",
            )
        ]
        + [
            KernelParam(name, "u32")
            for name in ("h", "topk", "ep_start", "num_experts")
        ],
        required_block_dim=(128, 1, 1),
    )
    prog.emit(insn_ldcu(6, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64))
    prog.emit(insn_s2r(0, SpecialReg.TID_X))
    prog.emit(insn_s2r(1, SpecialReg.CTAID_X))
    prog.emit(insn_s2r(2, SpecialReg.CTAID_Y))
    prog.emit(insn_imad_imm(0, 1, 128, 0))
    prog.emit(insn_ldc(3, prog.cbank_off("h")))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 0, 3))
    prog.emit(insn_exit(pred=0))
    prog.emit(insn_ldc(4, prog.cbank_off("topk")))
    prog.emit(insn_ldc(5, prog.cbank_off("ep_start")))
    prog.emit(insn_ldc(6, prog.cbank_off("num_experts")))
    prog.emit(insn_imad_reg(7, 2, 4, RZ))
    for idx, ptr in enumerate(
        ("p_ids", "p_weights", "p_slots", "p_alpha", "p_gscale", "p_out")
    ):
        prog.emit(insn_ldc(16 + 2 * idx, prog.cbank_off(ptr), width=MemWidth.B64))
    prog.emit(insn_mov_imm(8, 0))  # k
    prog.emit(insn_mov_imm(9, 0))  # accumulator
    prog.label("combine_slot")
    prog.emit(insn_imad_wide_u32_imm(28, 7, 4, 16))
    prog.emit(insn_ldg_e(10, 28, 6, width=MemWidth.B32))
    prog.emit(insn_iadd_reg(10, 10, 5, neg_b=True))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.GE, 10, 6))
    prog.emit(insn_bra("combine_next", pred=0))
    prog.emit(insn_imad_wide_u32_imm(28, 10, 4, 22))
    prog.emit(insn_imad_wide_u32_imm(30, 10, 4, 24))
    prog.emit(insn_ldg_e(11, 28, 6, width=MemWidth.B32))
    prog.emit(insn_ldg_e(12, 30, 6, width=MemWidth.B32))
    prog.emit(insn_imad_wide_u32_imm(28, 7, 4, 18))
    prog.emit(insn_imad_reg(14, 7, 3, 0))
    prog.emit(insn_imad_wide_u32_imm(30, 14, 4, 20))
    prog.emit(insn_ldg_e(13, 28, 6, width=MemWidth.B32))
    prog.emit(insn_ldg_e(14, 30, 6, width=MemWidth.B32))
    prog.emit(insn_fmul(11, 11, 12))
    prog.emit(insn_fmul(11, 11, 13))
    prog.emit(insn_ffma(9, 14, 11, 9))
    prog.label("combine_next")
    prog.emit(insn_iadd_imm(8, 8, 1))
    prog.emit(insn_iadd_imm(7, 7, 1))
    prog.emit(insn_isetp_u32_reg(0, CmpOp.LT, 8, 4))
    prog.emit(insn_bra("combine_slot", pred=0))
    prog.emit(insn_imad_reg(7, 2, 3, 0))
    prog.emit(insn_imad_wide_u32_imm(28, 7, 2, 26))
    prog.emit(insn_f2fp_bf16_pack(9, RZ, 9))
    prog.emit(insn_stg_e(28, 9, 6, width=MemWidth.U16))
    prog.emit(insn_exit())
    return prog.assemble()


def _verify_shard(
    shard: ShardSpec, global_experts: int, expert_map: tuple[int, ...] | None
) -> None:
    if not (
        shard.ep_size >= 1
        and 0 <= shard.ep_rank < shard.ep_size
        and 0 <= shard.local_count <= _MOE_MAX_LOCAL_EXPERTS
        and 0 < global_experts <= 2**31 - 1
    ):
        raise NoFeasiblePlanError("Invalid MoE EP shard")
    if not 0 <= shard.tp_rank < shard.tp_size:
        raise NoFeasiblePlanError("Invalid MoE TP shard")
    base, remainder = divmod(global_experts, shard.ep_size)
    if shard.local_start != shard.ep_rank * base + min(
        shard.ep_rank, remainder
    ) or shard.local_count != base + (shard.ep_rank < remainder):
        raise NoFeasiblePlanError("MoE EP shard does not match contiguous placement")
    if expert_map is None:
        if shard.ep_size != 1:
            raise NoFeasiblePlanError("Expert map is required for sharded MoE")
        return
    start, count = shard.local_start, shard.local_count
    if len(expert_map) != global_experts or any(
        local != (e - start if start <= e < start + count else -1)
        for e, local in enumerate(expert_map)
    ):
        raise NoFeasiblePlanError(
            "MoE expert map does not match the contiguous EP shard"
        )


def _supported_moe_shape(h: int, i: int, topk: int) -> bool:
    return (
        0 < h <= MOE_SASS_MAX_DIM
        and 0 < i <= MOE_SASS_MAX_DIM
        and h % 64 == 0
        and i % 64 == 0
        and 1 <= topk <= _MOE_MAX_TOPK
    )


class MoeExecCodomain(str, Enum):
    """Entry B execution regimes. The shared codec ABI only names SIMD_GEMV."""

    SIMD_GEMV = "SIMD_GEMV"
    GROUPED_SMALL_ME = "GROUPED_SMALL_ME"
    MPP_FP4 = "MPP_FP4"

    @property
    def accepted_input_dtypes(self) -> tuple[str, ...]:
        return ("nvfp4",) if self is MoeExecCodomain.MPP_FP4 else ("bf16",)

    @property
    def numerics_variant(self) -> str:
        return "W4A4" if self is MoeExecCodomain.MPP_FP4 else "W4A16"


@lru_cache(maxsize=32)
def _grouped_workspace_plan(
    m_post_max: int, topk: int, h: int, i: int
) -> ScopedWorkspacePlan:
    cap = m_post_max * topk
    slots: list[WorkspaceSlotSpec] = []
    offset = 0
    for name, nbytes in (
        ("tiles", cap * _MOE_TILE_WORDS * 4),
        ("num_active_tiles", 4),
        ("inter", cap * i * 2),
        ("fc2_slots", cap * h * 4),
    ):
        offset = (offset + 255) // 256 * 256
        slots.append(WorkspaceSlotSpec(len(slots), offset, nbytes, value_names=(name,)))
        offset += nbytes
    return ScopedWorkspacePlan(
        scope_id="sm120_grouped_moe_nvfp4",
        stream_key="invocation",
        capture_safe=True,
        total_bytes=offset,
        slots=tuple(slots),
        escaped_values=("output",),
    )


@dataclass(frozen=True, kw_only=True)
class MoeNvfp4CompiledPlan(CompiledOpPlan):
    shard: ShardSpec
    global_experts: int
    expert_map: tuple[int, ...] | None
    h: int
    i: int
    topk: int
    m_post_max: int
    simd_max_m: int = 4
    grouped_max_m: int | None = None
    activation: str = "gelu_tanh"

    @property
    def prepare_input_dtypes(self) -> tuple[str, ...]:
        # The prepare/finalize adapter carries BF16 through local dispatch.
        return MoeExecCodomain.SIMD_GEMV.accepted_input_dtypes

    def dispatch_carrier_for_m_post(
        self, m_post: int, *, sass_supported: bool = True
    ) -> str:
        """Return pre-dispatch wire carrier (`"bf16"` or `"nvfp4"`) for ``m_post``."""
        regime = self.select(m_post, sass_supported=sass_supported)
        if "bf16" in regime.accepted_input_dtypes:
            return "bf16"
        return "nvfp4"

    def select(self, m_post: int, *, sass_supported: bool = True) -> MoeExecCodomain:
        if not sass_supported or m_post < 1:
            return MoeExecCodomain.MPP_FP4
        if m_post <= self.simd_max_m:
            return MoeExecCodomain.SIMD_GEMV
        eff_grouped = (
            self.m_post_max if self.grouped_max_m is None else self.grouped_max_m
        )
        if m_post <= eff_grouped:
            return MoeExecCodomain.GROUPED_SMALL_ME
        return MoeExecCodomain.MPP_FP4

    def verify(self) -> None:
        _verify_shard(self.shard, self.global_experts, self.expert_map)
        if self.activation not in MOE_SASS_SUPPORTED_ACTIVATIONS:
            raise NoFeasiblePlanError(
                f"Unsupported MoE activation {self.activation!r}; "
                f"supported={MOE_SASS_SUPPORTED_ACTIVATIONS}"
            )
        if self.contract.numerics is not NumericsContract.APPROX_VARIANT:
            raise NoFeasiblePlanError(
                "MoE W4A16 / W4A4 dispatch requires APPROX_VARIANT"
            )
        if not (
            _supported_moe_shape(self.h, self.i, self.topk)
            and 1 <= self.m_post_max <= MOE_SASS_MAX_POST_ROWS
            and 0 <= self.simd_max_m <= MOE_SASS_MAX_POST_ROWS
            and (
                self.grouped_max_m is None or 0 <= self.grouped_max_m <= self.m_post_max
            )
        ):
            raise NoFeasiblePlanError("Unsupported grouped NVFP4 MoE capacity")
        if self.workspace_plan != _grouped_workspace_plan(
            self.m_post_max, self.topk, self.h, self.i
        ):
            raise NoFeasiblePlanError(
                "MoE workspace does not match its verified capacity"
            )
        if any(
            self.ir_graph.values[name].shard != self.shard for name in ("w13", "w2")
        ):
            raise NoFeasiblePlanError("MoE weights do not match the verified EP shard")
        regimes = set()
        for node in self.ir_graph.nodes:
            try:
                regime = MoeExecCodomain(node.attrs["dispatch_regime"])
            except (KeyError, ValueError) as exc:
                raise NoFeasiblePlanError("Invalid MoE dispatch regime") from exc
            dtypes = (
                ("bf16",)
                if node.kind == MG_OP_QUANT_MATERIALIZE
                else regime.accepted_input_dtypes
            )
            if (
                node.attrs.get("accepted_input_dtypes") != dtypes
                or node.attrs.get("numerics_variant") != regime.numerics_variant
                or node.attrs.get("global_experts") != self.global_experts
                or node.attrs.get("activation") != self.activation
            ):
                raise NoFeasiblePlanError("Invalid MoE dispatch input contract")
            regimes.add(regime)
        if regimes != set(MoeExecCodomain):
            raise NoFeasiblePlanError("MoE plan must declare three dispatch regimes")
        super().verify()


_MOE_NUMERICS_CONTRACT = WorkloadContract(
    numerics=NumericsContract.APPROX_VARIANT,
    mandatory_features=("cudagraph_safe",),
)

_SIMD_REGS_PER_THREAD = 56
_GROUPED_REGS_PER_THREAD = 96


def solve_moe_nvfp4_dispatch_thresholds(
    *,
    h: int,
    i: int,
    topk: int,
    local_experts: int,
    global_experts: int,
    m_post_max: int = MOE_SASS_MAX_POST_ROWS,
    activation: str = "gelu_tanh",
    hw: str | NodeArch = RTX_5090_NODE,
) -> tuple[int, int]:
    """Solve analytical roofline dispatch thresholds ``(simd_max_m, grouped_max_m)``.

    Evaluates expected active local experts and per-expert token coalescing
    ``rho(m)`` across ``m in 1..m_post_max`` and compares predicted execution
    time for ``SIMD_GEMV``, ``GROUPED_SMALL_ME``, and ``MPP_FP4`` using the
    declarative hardware parameters on ``hw`` (SM count, DRAM/L2 bandwidth,
    register-file occupancy, FP32 ALU and FP4 Tensor-Core throughput, launch
    latency).

    Args:
        h: Model hidden dimension.
        i: MoE intermediate dimension per expert.
        topk: Active experts routed per token.
        local_experts: Experts resident on this EP shard.
        global_experts: Total experts across all EP ranks.
        m_post_max: Maximum post-dispatch token rows eligible for SASS regimes.
        activation: Gated activation in ``MOE_SASS_SUPPORTED_ACTIVATIONS``.
        hw: Target ``NodeArch`` or registered hardware SKU name.

    Returns:
        Tuple ``(simd_max_m, grouped_max_m)`` where ``0 <= simd_max_m <= m_post_max``
        and ``grouped_max_m == 0`` when ``GROUPED_SMALL_ME`` is dominated by
        ``min(SIMD_GEMV, MPP_FP4)``.

    Raises:
        ValueError: If activation or problem geometry is invalid.
    """
    act = _normalize_moe_activation(activation)
    if (
        h <= 0
        or i <= 0
        or topk < 1
        or local_experts < 0
        or global_experts < 1
        or m_post_max < 1
    ):
        raise ValueError(
            f"Invalid MoE roofline geometry: h={h}, i={i}, topk={topk}, "
            f"local_experts={local_experts}, global_experts={global_experts}, "
            f"m_post_max={m_post_max}"
        )
    node = get_node_arch(hw)
    if local_experts == 0:
        return (m_post_max, 0)

    cu = node.primary_cu
    num_sms = max(1, node.total_cus)
    dram_bw_gbs = node.total_dram_bw_gbs * node.mem_bw_efficiency
    l2_bw_gbs = max(dram_bw_gbs, node.primary_die.l2_bw_gbs)
    l2_bytes = float(node.total_l2_bytes)
    alu_tflops = max(1e-3, node.alu_f32_tflops)
    fp4_tflops = (
        node.mma_tflops(HwOperand.FP4) or node.mma_tflops(HwOperand.BF16) or alu_tflops
    )
    launch_us = node.launch_alpha_us
    nvfp4_bpe = CODEC_DEFINITIONS["nvfp4_w_v1"].avg_bpe_payload
    fp4_mma = cu.mma_for(HwOperand.FP4)
    mma_tile_m = fp4_mma.tile_m if fp4_mma is not None else 16
    act_ops = _ACT_ALU_OPS[act]

    warps = MOE_SASS_WARPS_PER_CTA
    threads_per_cta = warps * cu.warp_size
    simd_ctas_per_sm = max(
        1,
        min(
            cu.max_resident_tgs_per_cu,
            cu.max_warps_per_cu // warps,
            cu.reg_file_words // (_SIMD_REGS_PER_THREAD * threads_per_cta),
        ),
    )
    grp_ctas_per_sm = max(
        1,
        min(
            cu.max_resident_tgs_per_cu,
            cu.max_warps_per_cu // warps,
            cu.reg_file_words // (_GROUPED_REGS_PER_THREAD * threads_per_cta),
        ),
    )
    grp_reg_eff = min(1.0, float(grp_ctas_per_sm) / float(simd_ctas_per_sm))

    p_hit = min(1.0, float(topk) / float(global_experts))
    k_local = float(topk) * (float(local_experts) / float(global_experts))
    w_elems_e = 3.0 * float(h) * float(i)
    w_bytes_e = w_elems_e * (nvfp4_bpe / 8.0)
    flops_slot = 2.0 * w_elems_e

    cutlass_n_tiles_fc1 = max(1, (2 * i + 127) // 128)
    cutlass_n_tiles_fc2 = max(1, (h + 127) // 128)
    sass_n_tiles_fc1 = max(1, (i + warps - 1) // warps)
    sass_n_tiles_fc2 = max(1, (h + warps - 1) // warps)

    winners: list[MoeExecCodomain] = []
    for m in range(1, m_post_max + 1):
        e_act = float(local_experts) * (1.0 - (1.0 - p_hit) ** m)
        slots_local = float(m) * k_local
        rho = slots_local / max(e_act, 1.0)

        act_in_bytes = float(m) * float(h) * 2.0
        inter_bytes = slots_local * float(i) * 2.0
        fc2_slot_bytes = slots_local * float(h) * 4.0

        working_set_w = e_act * w_bytes_e
        l2_hit = min(1.0, l2_bytes / max(working_set_w, 1.0))

        # 1) SIMD_GEMV: 2 launches, per-slot weight streaming, in-register reduce.
        simd_repeat_w = max(0.0, slots_local - e_act) * w_bytes_e
        simd_dram_bytes = (
            e_act * w_bytes_e
            + (1.0 - 0.35 * l2_hit) * simd_repeat_w
            + act_in_bytes
            + 2.0 * inter_bytes
        )
        simd_l2_bytes = (0.35 * l2_hit) * simd_repeat_w
        simd_ctas = sass_n_tiles_fc1 * max(1.0, slots_local) + sass_n_tiles_fc2 * float(
            m
        )
        simd_occ = max(0.35, min(1.0, simd_ctas / float(num_sms)))
        simd_mem_us = simd_dram_bytes / (dram_bw_gbs * simd_occ * 1e3) + (
            simd_l2_bytes / (l2_bw_gbs * 1e3)
        )
        simd_alu_ops = slots_local * (24.0 * w_elems_e + act_ops * float(i))
        simd_comp_us = simd_alu_ops / (alu_tflops * 1e6)
        t_simd = 2.0 * launch_us + max(simd_mem_us, simd_comp_us)

        # 2) GROUPED_SMALL_ME: 4 launches + serial route_bucket + 8-row tile reuse.
        tiles_per_e = 1.0 + max(0.0, rho - 1.0) / float(_MOE_TILE_ROWS)
        n_tiles = e_act * tiles_per_e
        bucket_us = launch_us + float(m * topk) * 0.10
        grp_repeat_w = max(0.0, n_tiles - e_act) * w_bytes_e
        grp_dram_bytes = (
            e_act * w_bytes_e
            + (1.0 - 0.35 * l2_hit) * grp_repeat_w
            + act_in_bytes
            + 2.0 * inter_bytes
            + 2.0 * fc2_slot_bytes
        )
        grp_l2_bytes = (0.35 * l2_hit) * grp_repeat_w
        grp_ctas = (sass_n_tiles_fc1 + sass_n_tiles_fc2) * max(1.0, n_tiles)
        grp_occ = max(0.35, min(1.0, grp_ctas / float(num_sms)))
        grp_mem_eff = grp_occ * (
            grp_reg_eff + (1.0 - grp_reg_eff) * min(1.0, max(0.0, rho - 1.0) / 3.0)
        )
        grp_mem_us = grp_dram_bytes / (dram_bw_gbs * grp_mem_eff * 1e3) + (
            grp_l2_bytes / (l2_bw_gbs * 1e3)
        )
        grp_alu_ops = n_tiles * (20.0 * w_elems_e) + slots_local * (
            6.0 * w_elems_e + act_ops * float(i)
        )
        grp_comp_us = grp_alu_ops / (alu_tflops * max(0.65, grp_reg_eff) * 1e6)
        t_grp = 3.0 * launch_us + bucket_us + max(grp_mem_us, grp_comp_us)

        # 3) MPP_FP4: CUTLASS NVFP4 W4A4 Tensor-Core grouped GEMM pipeline.
        mpp_ctas = (
            max(1.0, e_act) * float(cutlass_n_tiles_fc1 + cutlass_n_tiles_fc2) * 0.5
        )
        mpp_occ = max(0.35, min(1.0, mpp_ctas / (2.0 * float(num_sms))))
        mpp_dram_bytes = e_act * w_bytes_e + act_in_bytes * 1.5 + inter_bytes * 0.8
        mpp_mem_us = mpp_dram_bytes / (dram_bw_gbs * mpp_occ * 1e3)
        padded_rho = math.ceil(max(rho, 1e-6) / float(mma_tile_m)) * float(mma_tile_m)
        mpp_flops = e_act * padded_rho * flops_slot
        mpp_comp_us = mpp_flops / (fp4_tflops * 0.88 * 1e6)
        t_mpp = 15.0 * launch_us + max(mpp_mem_us, mpp_comp_us)

        if t_simd <= t_grp and t_simd <= t_mpp:
            winners.append(MoeExecCodomain.SIMD_GEMV)
        elif t_grp <= t_mpp:
            winners.append(MoeExecCodomain.GROUPED_SMALL_ME)
        else:
            winners.append(MoeExecCodomain.MPP_FP4)

    simd_max_m = 0
    for idx, regime in enumerate(winners, start=1):
        if regime is MoeExecCodomain.SIMD_GEMV:
            simd_max_m = idx
        else:
            break

    grouped_max_m = 0
    for idx, regime in enumerate(winners[simd_max_m:], start=simd_max_m + 1):
        if regime is MoeExecCodomain.GROUPED_SMALL_ME:
            grouped_max_m = idx
        else:
            break

    return (simd_max_m, grouped_max_m)


def build_moe_nvfp4_compiled_plan(
    *,
    h: int,
    i: int,
    topk: int,
    shard: ShardSpec,
    global_experts: int,
    expert_map: torch.Tensor | tuple[int, ...] | None,
    m_post_max: int = MOE_SASS_MAX_POST_ROWS,
    simd_max_m: int | None = None,
    grouped_max_m: int | None = None,
    contract: WorkloadContract = _MOE_NUMERICS_CONTRACT,
    activation: str = "gelu_tanh",
    hw: str | NodeArch = RTX_5090_NODE,
) -> MoeNvfp4CompiledPlan:
    """Bind the post-dispatch shape, activation, and EP map to a verified plan."""
    if activation not in MOE_SASS_SUPPORTED_ACTIVATIONS:
        raise NoFeasiblePlanError(
            f"Unsupported MoE activation {activation!r}; "
            f"supported={MOE_SASS_SUPPORTED_ACTIVATIONS}"
        )
    if isinstance(expert_map, torch.Tensor):
        if expert_map.shape != (global_experts,) or expert_map.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise NoFeasiblePlanError(
                "Expected a one-dimensional integer MoE expert map"
            )
        expert_map = tuple(expert_map.tolist())

    if simd_max_m is None or grouped_max_m is None:
        if (
            h > 0
            and i > 0
            and topk >= 1
            and shard.local_count >= 0
            and global_experts >= 1
            and m_post_max >= 1
        ):
            solved_simd, solved_grouped = solve_moe_nvfp4_dispatch_thresholds(
                h=h,
                i=i,
                topk=topk,
                local_experts=shard.local_count,
                global_experts=global_experts,
                m_post_max=m_post_max,
                activation=activation,
                hw=hw,
            )
        else:
            solved_simd, solved_grouped = (0, 0)
        if simd_max_m is None:
            simd_max_m = solved_simd
        if grouped_max_m is None:
            grouped_max_m = solved_grouped

    cap = m_post_max * topk
    workspace = _grouped_workspace_plan(m_post_max, topk, h, i)
    local = shard.local_count
    values: dict[str, IRValue] = {}
    for name, shape, width, dtype in (
        ("x", (m_post_max, h), 2, MG_DTYPE_BF16),
        ("topk_ids", (m_post_max, topk), 4, MG_DTYPE_I32),
        ("topk_weights", (m_post_max, topk), 4, MG_DTYPE_F32),
        ("tiles", (cap, _MOE_TILE_WORDS), 4, MG_DTYPE_I32),
        ("num_active_tiles", (1,), 4, MG_DTYPE_I32),
        ("inter", (m_post_max, topk, i), 2, MG_DTYPE_BF16),
        ("fc2_slots", (m_post_max, topk, h), 4, MG_DTYPE_F32),
        ("output", (m_post_max, h), 2, MG_DTYPE_BF16),
    ):
        nbytes = width
        for dim in shape:
            nbytes *= dim
        values[name] = IRValue(name, shape, dtype, nbytes)
    for slot in workspace.slots:
        value = values[slot.value_names[0]]
        value.buf_kind = MG_BUF_TRANSIENT
        value.mem_scope = MemScope.TRANSIENT_ARENA

    for name, rows, cols in (("w13", i * 2, h), ("w2", h, i)):
        values[name] = IRValue(
            name,
            (local, rows, cols),
            MG_DTYPE_BF16,
            local * rows * cols // 2,
            buf_kind=MG_BUF_WEIGHT,
            is_persistent=True,
            domain=DataDomain.WEIGHT,
            storage_codec=StorageCodec.NVFP4,
            shard=shard,
        )
        scales_shape = (local, (rows + 127) // 128 * 128, cols // 16)
        values[f"{name}_sf"] = IRValue(
            f"{name}_sf",
            scales_shape,
            MG_DTYPE_F32,
            scales_shape[0] * scales_shape[1] * scales_shape[2],
            buf_kind=MG_BUF_WEIGHT,
            is_persistent=True,
            shard=shard,
        )
    for name in ("g1", "a1", "g2", "a2"):
        values[name] = IRValue(
            name, (local,), MG_DTYPE_F32, local * 4, is_persistent=True, shard=shard
        )
    values["packed_x"] = IRValue(
        "packed_x",
        (m_post_max, h),
        MG_DTYPE_BF16,
        m_post_max * h // 2,
        storage_codec=StorageCodec.NVFP4,
    )
    values["input_sf"] = IRValue(
        "input_sf", (m_post_max, h // 16), MG_DTYPE_F32, m_post_max * h // 16
    )

    simd, grouped, mpp = MoeExecCodomain
    weights1 = ["w13", "w13_sf", "g1", "a1"]
    weights2 = ["w2", "w2_sf", "g2", "a2"]
    routes = ["topk_ids", "topk_weights"]
    tiles = ["tiles", "num_active_tiles"]
    bounded = NumericsContract.BOUNDED_ROUNDING
    approximate = NumericsContract.APPROX_VARIANT
    nodes: list[IRNode] = []
    certs: list[LoweringCertificate] = []
    for regime, kind, inputs, outputs, numerics, rule, casts in (
        (
            simd,
            MG_OP_MOE_GROUPED_WCODEC,
            ["x", *routes, *weights1, *weights2],
            ["output"],
            bounded,
            "Stage 2 per-slot GEMV",
            ("inter:bf16", "output:bf16"),
        ),
        (
            grouped,
            MG_OP_MOE_ROUTE_BUCKET,
            ["topk_ids"],
            tiles,
            NumericsContract.BIT_EXACT,
            "Stable chunking of local (token, topk_slot)",
            (),
        ),
        (
            grouped,
            MG_OP_MOE_GROUPED_WCODEC,
            ["x", *tiles, *weights1],
            ["inter"],
            bounded,
            _ACT_WITNESS_RULE[activation],
            ("inter:bf16",),
        ),
        (
            grouped,
            MG_OP_MOE_GROUPED_WCODEC,
            ["inter", *tiles, "w2", "w2_sf"],
            ["fc2_slots"],
            bounded,
            "Grouped FC2 with FP32 slot outputs",
            (),
        ),
        (
            grouped,
            MG_OP_ELEMENTWISE,
            ["fc2_slots", *routes, "g2", "a2"],
            ["output"],
            bounded,
            "Ascending top-k FP32 weighted FFMA",
            ("output:bf16",),
        ),
        (
            mpp,
            MG_OP_QUANT_MATERIALIZE,
            ["x", "a1"],
            ["packed_x", "input_sf"],
            approximate,
            "Explicit W4A4 first-activation materialization",
            ("x:nvfp4",),
        ),
        (
            mpp,
            MG_OP_MOE_GROUPED_WCODEC,
            ["packed_x", "input_sf", *routes, *weights1, *weights2],
            ["output"],
            approximate,
            "FlashInfer CUTLASS W4A4",
            ("inter:nvfp4", "output:bf16"),
        ),
    ):
        attrs: dict[str, object] = {
            "dispatch_regime": regime.value,
            "global_experts": global_experts,
            "accepted_input_dtypes": (
                ("bf16",)
                if kind == MG_OP_QUANT_MATERIALIZE
                else regime.accepted_input_dtypes
            ),
            "numerics_variant": regime.numerics_variant,
            "activation": activation,
        }
        if kind == MG_OP_MOE_GROUPED_WCODEC and regime != mpp:
            attrs.update(codec_id="nvfp4_w_v1", exec_codomain=ExecCodomain.SIMD_GEMV)
        witness = EquivalenceWitness(
            "approx_variant"
            if numerics == approximate
            else "bounded_rounding"
            if numerics == bounded
            else "weak_bisim",
            rule,
            achieved_snr_db=0.0,
            cast_points=casts,
        )
        cert = LoweringCertificate(
            len(nodes), (witness,), workspace_scope_id=workspace.scope_id
        )
        nodes.append(
            IRNode(
                kind,
                MG_DTYPE_BF16,
                list(inputs),
                list(outputs),
                attrs=attrs,
                branch_id=(simd, grouped, mpp).index(regime) + 1,
                effects=EffectSpec(reads=tuple(inputs), writes=tuple(outputs)),
                numerics=numerics,
                cert=cert,
            )
        )
        certs.append(cert)

    plan = MoeNvfp4CompiledPlan(
        op_kind=f"moe_nvfp4_{_ACT_KERNEL_SUFFIX[activation]}",
        target="sm120_rtx5090",
        profile_id="sm120_sass_moe_grouped_me8_v1",
        contract=contract,
        ir_graph=MeshIRGraph(nodes, values),
        workspace_plan=workspace,
        certificates=tuple(certs),
        shard=shard,
        global_experts=global_experts,
        expert_map=expert_map,
        h=h,
        i=i,
        topk=topk,
        m_post_max=m_post_max,
        simd_max_m=simd_max_m,
        grouped_max_m=grouped_max_m,
        activation=activation,
    )
    plan.verify()
    return plan


def moe_route_bucket_reference(
    topk_ids: torch.Tensor, ep_start: int, num_local_experts: int
) -> list[tuple[int, list[int]]]:
    """Return the device bucket's active prefix as (expert, flattened slots)."""
    tiles: list[tuple[int, list[int]]] = []
    latest: dict[int, list[int]] = {}
    for slot, expert in enumerate(topk_ids.flatten().tolist()):
        local = expert - ep_start
        if not 0 <= local < num_local_experts:
            continue
        slots = latest.get(local)
        if slots is None or len(slots) == _MOE_TILE_ROWS:
            slots = []
            latest[local] = slots
            tiles.append((local, slots))
        slots.append(slot)
    return tiles


def _decode_nvfp4(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    experts, rows, packed_k = w.shape
    k_tiles = packed_k // 32
    lut = torch.tensor(
        (
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ),
        dtype=torch.float32,
        device=w.device,
    )
    nibbles = torch.stack((w & 15, w >> 4), dim=-1).flatten(-2).long()
    scales = (
        sf.view(torch.float8_e4m3fn)
        .float()
        .reshape(experts, sf.shape[1] // 128, k_tiles, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(experts, sf.shape[1], k_tiles * 4)
    )
    return (lut[nibbles].unflatten(-1, (-1, 16)) * scales[:, :rows, :, None]).flatten(
        -2
    )


def _grouped_moe_reference(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1: torch.Tensor,
    a1: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2: torch.Tensor,
    a2: torch.Tensor,
    ep_start: int,
    locals_count: int,
    *,
    activation: str = "gelu_tanh",
) -> torch.Tensor:
    act = _normalize_moe_activation(activation)
    m, h = x.shape
    topk = ids.shape[1]
    fc2_slots = torch.zeros((m * topk, h), dtype=torch.float32, device=x.device)
    tiles = moe_route_bucket_reference(ids, ep_start, locals_count)
    decoded: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for expert, slots in tiles:
        if expert not in decoded:
            decoded[expert] = (
                _decode_nvfp4(w13[expert : expert + 1], w13_sf[expert : expert + 1])[0],
                _decode_nvfp4(w2[expert : expert + 1], w2_sf[expert : expert + 1])[0],
            )
        up_gate_w, down_w = decoded[expert]
        rows = x[[slot // topk for slot in slots]].float()
        up, gate = ((rows @ up_gate_w.T) * (g1[expert] * a1[expert])).chunk(2, dim=-1)
        inter = _apply_gated_activation_ref(gate, up, act).bfloat16()
        fc2_slots[slots] = inter.float() @ down_w.T

    output = torch.zeros((m, h), dtype=torch.float32, device=x.device)
    if locals_count:
        local = ids.long() - ep_start
        valid = (local >= 0) & (local < locals_count)
        s2 = (g2 * a2)[local.clamp(0, locals_count - 1)]
        weighted_scale = torch.where(valid, s2 * weights.float(), 0.0)
        for k in range(topk):
            output = torch.addcmul(
                output, fc2_slots[k::topk], weighted_scale[:, k, None]
            )
    return output.bfloat16()


def moe_nvfp4_weights_supported(
    h: int,
    i: int,
    topk: int,
    locals_count: int,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_sf: torch.Tensor,
    scales: tuple[torch.Tensor, ...],
) -> bool:
    """Check packed FlashInfer weight and scale layouts from tensor metadata."""
    return (
        _supported_moe_shape(h, i, topk)
        and 0 <= locals_count <= _MOE_MAX_LOCAL_EXPERTS
        and w13.shape == (locals_count, 2 * i, h // 2)
        and w2.shape == (locals_count, h, i // 2)
        and w13_sf.shape == (locals_count, (2 * i + 127) // 128 * 128, h // 16)
        and w2_sf.shape == (locals_count, (h + 127) // 128 * 128, i // 16)
        and w13.dtype == w2.dtype == torch.uint8
        and w13_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
        and w2_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
        and all(t.dtype == torch.float32 and t.shape == (locals_count,) for t in scales)
        and all(
            t.device == w13.device and t.is_contiguous() and not t.is_neg()
            for t in (w13, w2, w13_sf, w2_sf, *scales)
        )
        and all(
            t.storage_offset() * t.element_size() % 4 == 0
            for t in (w13, w2, w13_sf, w2_sf)
        )
    )


def preload_moe_nvfp4_kernels(
    device: torch.device,
    activations: tuple[str, ...] | list[str] = MOE_SASS_SUPPORTED_ACTIVATIONS,
) -> None:
    """Load Entry B SASS MoE cubins for ``activations`` into ``device`` before capture.

    Args:
        device: Target CUDA device.
        activations: Iterable of supported gated activations to preload
            (default: all of ``MOE_SASS_SUPPORTED_ACTIVATIONS``).
    """
    from .sm120_runtime import _KERNEL_CACHE

    validated = tuple(_normalize_moe_activation(act) for act in activations)
    index = device.index if device.index is not None else torch.cuda.current_device()
    cubins = [
        build_moe_nvfp4_fc2_reduce_cubin(),
        build_moe_route_bucket_cubin(),
        build_moe_nvfp4_grouped_fc2_cubin(),
        build_moe_nvfp4_slot_combine_cubin(),
    ]
    for act in validated:
        cubins.append(build_moe_nvfp4_fc1_cubin(act))
        cubins.append(build_moe_nvfp4_grouped_cubin(fc1=True, activation=act))
    for cubin in cubins:
        _KERNEL_CACHE.get_or_load(cubin, index)


@torch.library.custom_op("vllm_sasser::moe_nvfp4_grouped_geglu_bf16", mutates_args=())
def moe_nvfp4_grouped_geglu_bf16(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    ep_start: int,
    num_local_experts: int,
    m_post_max: int = MOE_SASS_MAX_POST_ROWS,
    activation: str = "gelu_tanh",
) -> torch.Tensor:
    """Run bounded grouped W4A16 MoE with replay-owned scratch and FP32 combine."""
    act = _normalize_moe_activation(activation)
    if x.ndim != 2 or topk_ids.ndim != 2 or w13.ndim != 3:
        raise ValueError(
            "Expected two-dimensional inputs/routes and three-dimensional w13"
        )
    m, h = x.shape
    topk = topk_ids.shape[1]
    i = w13.shape[1] // 2
    dev = x.device
    if not (
        0 <= m <= m_post_max <= MOE_SASS_MAX_POST_ROWS
        and m_post_max >= 1
        and 0 <= ep_start <= 2**31 - 1 - num_local_experts
        and x.dtype == torch.bfloat16
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_weights.is_floating_point()
        and topk_ids.shape == topk_weights.shape == (m, topk)
        and dev == topk_ids.device == topk_weights.device == w13.device
        and moe_nvfp4_weights_supported(
            h,
            i,
            topk,
            num_local_experts,
            w13,
            w2,
            w13_sf,
            w2_sf,
            (g1_alphas, a1_gscale, g2_alphas, a2_gscale),
        )
    ):
        raise ValueError("Unsupported grouped NVFP4 MoE operands or capacity")
    if dev.type == "cpu":
        return _grouped_moe_reference(
            x,
            topk_ids,
            topk_weights,
            w13,
            w13_sf,
            g1_alphas,
            a1_gscale,
            w2,
            w2_sf,
            g2_alphas,
            a2_gscale,
            ep_start,
            num_local_experts,
            activation=act,
        )

    from .sm120_runtime import _KERNEL_CACHE, is_sm120_cuda_device

    index = dev.index
    if index is None or not is_sm120_cuda_device(dev):
        raise ValueError("Grouped NVFP4 MoE CUDA execution requires SM120")
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if m == 0:
        return out

    x = x.resolve_neg().contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    # Range-filter int64 before narrowing so a remote ID cannot wrap into this shard.
    if topk_ids.dtype == torch.int64:
        in_range = (topk_ids >= ep_start) & (topk_ids < ep_start + num_local_experts)
        topk_ids = torch.where(in_range, topk_ids, -1).to(torch.int32)
    topk_ids = topk_ids.resolve_neg().contiguous()
    topk_weights = topk_weights.float().resolve_neg().contiguous()

    # Each invocation owns its arena. During capture the graph allocator handles
    # lifetime/reuse, including independent graphs captured on the same stream.
    workspace = _grouped_workspace_plan(m_post_max, topk, h, i)
    tiles, num_tiles, inter, fc2_slots = (
        ScopedWorkspaceOwner().slot_views(workspace, device=dev).values()
    )
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    total_slots = m * topk
    route = dict(
        p_ids=topk_ids.data_ptr(),
        p_tiles=tiles.data_ptr(),
        p_num_tiles=num_tiles.data_ptr(),
        num_slots=total_slots,
        ep_start=ep_start,
        num_experts=num_local_experts,
    )
    _KERNEL_CACHE.launch(
        build_moe_route_bucket_cubin(),
        index,
        (1, 1, 1),
        (MOE_SASS_THREADS_PER_CTA, 1, 1),
        route,
        stream_ptr=stream,
        smem_bytes=(total_slots + num_local_experts) * 4,
    )
    # For 1 < topk <= 64 and slot < 96 * topk, mulhi by ceil(2**32/topk)
    # gives exact floor division. Zero selects identity when topk is one.
    div_magic = ((1 << 32) + topk - 1) // topk if topk > 1 else 0
    tile_params = dict(p_tiles=tiles.data_ptr(), p_num_tiles=num_tiles.data_ptr())
    fc1_cubin = build_moe_nvfp4_grouped_cubin(fc1=True, activation=act)
    fc2_cubin = build_moe_nvfp4_grouped_fc2_cubin()
    for cubin, src, dst, w, sf, in_dim, out_dim, extra in (
        (
            fc1_cubin,
            x,
            inter,
            w13,
            w13_sf,
            h,
            i,
            dict(p_alpha=g1_alphas.data_ptr(), p_gscale=a1_gscale.data_ptr()),
        ),
        (fc2_cubin, inter, fc2_slots, w2, w2_sf, i, h, {}),
    ):
        _KERNEL_CACHE.launch(
            cubin,
            index,
            (out_dim // MOE_SASS_WARPS_PER_CTA, total_slots, 1),
            (MOE_SASS_THREADS_PER_CTA, 1, 1),
            dict(
                **tile_params,
                **extra,
                p_in=src.data_ptr(),
                p_out=dst.data_ptr(),
                p_w=w.data_ptr(),
                p_sf=sf.data_ptr(),
                in_dim=in_dim,
                out_dim=out_dim,
                sf_expert_stride=sf.stride(0),
                slot_div_magic=div_magic,
            ),
            stream_ptr=stream,
            smem_bytes=min(in_dim, _MOE_PANEL_K) * _MOE_TILE_ROWS * 2,
        )
    _KERNEL_CACHE.launch(
        build_moe_nvfp4_slot_combine_cubin(),
        index,
        ((h + 127) // 128, m, 1),
        (128, 1, 1),
        dict(
            p_ids=topk_ids.data_ptr(),
            p_weights=topk_weights.data_ptr(),
            p_slots=fc2_slots.data_ptr(),
            p_alpha=g2_alphas.data_ptr(),
            p_gscale=a2_gscale.data_ptr(),
            p_out=out.data_ptr(),
            h=h,
            topk=topk,
            ep_start=ep_start,
            num_experts=num_local_experts,
        ),
        stream_ptr=stream,
    )
    return out


@moe_nvfp4_grouped_geglu_bf16.register_fake
def _(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    ep_start: int,
    num_local_experts: int,
    m_post_max: int = MOE_SASS_MAX_POST_ROWS,
    activation: str = "gelu_tanh",
) -> torch.Tensor:
    return torch.empty_like(
        x, dtype=torch.bfloat16, memory_format=torch.contiguous_format
    )


def run_moe_nvfp4_compiled_plan(
    plan: MoeNvfp4CompiledPlan,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    *,
    activation: str | None = None,
) -> torch.Tensor:
    """Execute a verified ``MoeNvfp4CompiledPlan`` on SM120 CUDA or CPU reference.

    Args:
        plan: Verified ``MoeNvfp4CompiledPlan`` binding shape, shard, and activation.
        x: Input BF16 activations of shape ``[m_post, h]``.
        topk_ids: Expert routing indices ``[m_post, topk]``.
        topk_weights: Expert routing weights ``[m_post, topk]``.
        w13: Packed NVFP4 gate+up weights.
        w13_sf: CUTLASS swizzled FP8 scales for ``w13``.
        g1_alphas: Per-expert FC1 alpha scales.
        a1_gscale: Per-expert FC1 activation global scales.
        w2: Packed NVFP4 down weights.
        w2_sf: CUTLASS swizzled FP8 scales for ``w2``.
        g2_alphas: Per-expert FC2 alpha scales.
        a2_gscale: Per-expert FC2 activation global scales.
        activation: Optional activation override (must match ``plan.activation``).

    Returns:
        Output BF16 tensor of shape ``[m_post, h]``.

    Raises:
        ValueError: On unsupported or mismatched activation.
        NoFeasiblePlanError: If ``m_post`` falls outside the SASS regimes.
    """
    eff_act = (
        _normalize_moe_activation(plan.activation)
        if activation is None
        else _normalize_moe_activation(activation)
    )
    if eff_act != plan.activation:
        raise ValueError(
            f"Activation mismatch: plan={plan.activation!r}, requested={eff_act!r}"
        )
    m = int(x.shape[0])
    regime = plan.select(m)
    if regime is MoeExecCodomain.MPP_FP4:
        raise NoFeasiblePlanError(
            f"m_post={m} selects MPP_FP4 fallback outside literal-SASS regimes"
        )
    if x.device.type == "cpu" or regime is MoeExecCodomain.GROUPED_SMALL_ME:
        return moe_nvfp4_grouped_geglu_bf16(
            x,
            topk_ids,
            topk_weights,
            w13,
            w13_sf,
            g1_alphas,
            a1_gscale,
            w2,
            w2_sf,
            g2_alphas,
            a2_gscale,
            plan.shard.local_start,
            plan.shard.local_count,
            plan.m_post_max,
            eff_act,
        )
    from .sm120_runtime import moe_nvfp4_geglu_bf16

    return moe_nvfp4_geglu_bf16(
        x,
        topk_ids,
        topk_weights,
        w13,
        w13_sf,
        g1_alphas,
        a1_gscale,
        w2,
        w2_sf,
        g2_alphas,
        a2_gscale,
        plan.shard.local_start,
        plan.shard.local_count,
        eff_act,
    )


__all__ = [
    "MOE_SASS_MAX_DIM",
    "MOE_SASS_MAX_POST_ROWS",
    "MOE_SASS_SUPPORTED_ACTIVATIONS",
    "MOE_SASS_THREADS_PER_CTA",
    "MOE_SASS_WARPS_PER_CTA",
    "MoeExecCodomain",
    "MoeNvfp4CompiledPlan",
    "build_moe_nvfp4_compiled_plan",
    "build_moe_nvfp4_fc1_cubin",
    "build_moe_nvfp4_fc1_geglu_cubin",
    "build_moe_nvfp4_fc2_reduce_cubin",
    "build_moe_nvfp4_grouped_cubin",
    "build_moe_nvfp4_grouped_fc1_geglu_cubin",
    "build_moe_nvfp4_grouped_fc2_cubin",
    "build_moe_nvfp4_slot_combine_cubin",
    "build_moe_route_bucket_cubin",
    "moe_nvfp4_grouped_geglu_bf16",
    "moe_nvfp4_weights_supported",
    "moe_route_bucket_reference",
    "moe_sass_smem_bytes",
    "preload_moe_nvfp4_kernels",
    "run_moe_nvfp4_compiled_plan",
    "solve_moe_nvfp4_dispatch_thresholds",
]
