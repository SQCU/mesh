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

import hashlib
import math
import struct
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

import torch

from .codec_algebra import CodecExpr
from .codec_micro_ir import lower_codec_expr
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
from .sm120_assembler import AssembledCubin, KernelParam
from .sm120_isa import CmpOp, MemWidth, SpecialReg
from .sm120_vreg_ir import (
    VREG_THREADS_PER_CTA,
    VRZ,
    VPred,
    VReg,
    VRegBundle,
    VRegProgram,
    VUReg,
    VURegBundle,
    lower_codec_micro_ir_to_vreg,
    stage_warp_reduce_sum,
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


def _apply_gated_activation_ref(
    gate: torch.Tensor, up: torch.Tensor, activation: str
) -> torch.Tensor:
    """Reference FP32 gated activation matching ``_emit_gated_activation_vreg``."""
    act = _normalize_moe_activation(activation)
    if act == "gelu_tanh":
        return (
            0.5
            * gate
            * (
                1.0
                + torch.tanh(
                    0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
                )
            )
            * up
        )
    if act == "silu":
        return gate * torch.sigmoid(gate) * up
    return gate.clamp_min(0.0).square() * up


def moe_sass_smem_bytes(dim: int) -> int:
    """Dynamic SMEM bytes for caching a single BF16 activation vector of length dim."""
    return ((dim + 63) // 64) * 128


def _emit_gated_activation_vreg(
    prog: VRegProgram,
    v_gate: VReg,
    v_up: VReg,
    activation: str,
    tag: str = "act",
) -> VReg:
    """Emit physical-register-free ``act(v_gate) * v_up`` on ``VRegProgram``."""
    act = _normalize_moe_activation(activation)
    if act == "gelu_tanh":
        v_g2 = prog.fmul(prog.new_vreg(f"{tag}_g2"), v_gate, v_gate)
        v_g3 = prog.fmul(prog.new_vreg(f"{tag}_g3"), v_g2, v_gate)
        v_c0 = prog.mov_imm(prog.new_vreg(f"{tag}_c0"), _F32_GELU_C0)
        v_poly = prog.ffma(prog.new_vreg(f"{tag}_poly"), v_g3, v_c0, v_gate)
        v_arg = prog.fmul_imm(prog.new_vreg(f"{tag}_arg"), v_poly, _F32_GELU_C1)
        v_th = prog.mufu_tanh(prog.new_vreg(f"{tag}_th"), v_arg)
        v_one = prog.mov_imm(prog.new_vreg(f"{tag}_one"), _F32_ONE)
        v_sp = prog.fadd(prog.new_vreg(f"{tag}_sp"), v_th, v_one)
        v_hg = prog.fmul_imm(prog.new_vreg(f"{tag}_hg"), v_gate, _F32_HALF)
        v_gelu = prog.fmul(prog.new_vreg(f"{tag}_gelu"), v_hg, v_sp)
        return prog.fmul(prog.new_vreg(f"{tag}_out"), v_gelu, v_up)
    if act == "silu":
        v_hg = prog.fmul_imm(prog.new_vreg(f"{tag}_hg"), v_gate, _F32_HALF)
        v_th = prog.mufu_tanh(prog.new_vreg(f"{tag}_th"), v_hg)
        v_one = prog.mov_imm(prog.new_vreg(f"{tag}_one"), _F32_ONE)
        v_sp = prog.fadd(prog.new_vreg(f"{tag}_sp"), v_th, v_one)
        v_silu = prog.fmul(prog.new_vreg(f"{tag}_silu"), v_hg, v_sp)
        return prog.fmul(prog.new_vreg(f"{tag}_out"), v_silu, v_up)
    # relu2: max(gate, 0.0)^2 * up
    v_pos = prog.fmnmx(prog.new_vreg(f"{tag}_pos"), v_gate, VRZ, is_max=True)
    v_sq = prog.fmul(prog.new_vreg(f"{tag}_sq"), v_pos, v_pos)
    return prog.fmul(prog.new_vreg(f"{tag}_out"), v_sq, v_up)


def _emit_cutlass_sf_row_offset_vreg(
    prog: VRegProgram,
    v_row: VReg,
    v_num_k_tiles: VReg,
    tag: str,
) -> VReg:
    """Compute CUTLASS 128x4 swizzled scale byte offset for ``v_row`` (blk=0)."""
    v_mtile = prog.shf_r_u32(prog.new_vreg(f"{tag}_mtile"), v_row, 7)
    v_off = prog.imad_reg(prog.new_vreg(f"{tag}_off0"), v_mtile, v_num_k_tiles, VRZ)
    v_off = prog.imad_imm(prog.new_vreg(f"{tag}_off1"), v_off, 512, VRZ)
    v_rsub = prog.lop3_and_imm(prog.new_vreg(f"{tag}_rsub"), v_row, 31)
    v_off = prog.imad_imm(prog.new_vreg(f"{tag}_off2"), v_rsub, 16, v_off)
    v_rrem = prog.lop3_and_imm(prog.new_vreg(f"{tag}_rrem"), v_row, 127)
    v_rblk = prog.shf_r_u32(prog.new_vreg(f"{tag}_rblk"), v_rrem, 5)
    return prog.imad_imm(prog.new_vreg(f"{tag}_sf_off"), v_rblk, 4, v_off)


def _emit_extract_ue4m3_scale_vreg(
    prog: VRegProgram,
    v_sf_word: VReg,
    p_hi_h: VPred,
    p_hi_b: VPred,
    tag: str,
) -> VReg:
    """Select one UE4M3 byte from packed u32 ``v_sf_word`` and convert to FP32."""
    v_h0 = prog.f2fp_f16_e4m3(prog.new_vreg(f"{tag}_h0"), v_sf_word, hi_half=False)
    v_h1 = prog.f2fp_f16_e4m3(prog.new_vreg(f"{tag}_h1"), v_sf_word, hi_half=True)
    v_hp = prog.fsel(prog.new_vreg(f"{tag}_hp"), v_h1, v_h0, p_hi_h)
    v_f0 = prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_f0"), v_hp, hi_half=False)
    v_f1 = prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_f1"), v_hp, hi_half=True)
    return prog.fsel(prog.new_vreg(f"{tag}_sc"), v_f1, v_f0, p_hi_b)


def _emit_unpack_fp4_8_scaled_and_dot_vreg(
    prog: VRegProgram,
    v_w_word: VReg,
    v_sf_word: VReg,
    v_x4: VRegBundle,
    v_acc: VReg,
    p_hi_h: VPred,
    p_hi_b: VPred,
    tag: str,
) -> None:
    """Decode 1 UE4M3 scale + 8 E2M1 weights and dot with 8 BF16s in ``v_x4``."""
    v_scale = _emit_extract_ue4m3_scale_vreg(prog, v_sf_word, p_hi_h, p_hi_b, tag)
    v_subdot = prog.mov_imm(prog.new_vreg(f"{tag}_subdot"), 0)
    for byte_idx in range(4):
        if byte_idx == 0:
            v_src = v_w_word
        else:
            v_src = prog.shf_r_u32(
                prog.new_vreg(f"{tag}_sh{byte_idx}"), v_w_word, byte_idx * 8
            )
        v_h2 = prog.f2fp_f16_e2m1(prog.new_vreg(f"{tag}_h2_{byte_idx}"), v_src)
        v_w0 = prog.hadd2_f32_cvt(
            prog.new_vreg(f"{tag}_w0_{byte_idx}"), v_h2, hi_half=False
        )
        v_w1 = prog.hadd2_f32_cvt(
            prog.new_vreg(f"{tag}_w1_{byte_idx}"), v_h2, hi_half=True
        )
        v_x0 = prog.prmt_imm(
            prog.new_vreg(f"{tag}_x0_{byte_idx}"), v_x4[byte_idx], 0x1044, VRZ
        )
        v_x1 = prog.prmt_imm(
            prog.new_vreg(f"{tag}_x1_{byte_idx}"), v_x4[byte_idx], 0x3244, VRZ
        )
        prog.ffma(v_subdot, v_x0, v_w0, v_subdot)
        prog.ffma(v_subdot, v_x1, v_w1, v_subdot)
    prog.ffma(v_acc, v_subdot, v_scale, v_acc)


def _emit_unpack_fp4_2_scaled_and_dot_vreg(
    prog: VRegProgram,
    v_w_u8: VReg,
    v_sf_word: VReg,
    v_x0: VReg,
    v_x1: VReg,
    v_acc: VReg,
    p_hi_h: VPred,
    p_hi_b: VPred,
    tag: str,
) -> None:
    """Decode 1 UE4M3 scale + 2 E2M1 weights and dot with ``(v_x0, v_x1)``."""
    v_scale = _emit_extract_ue4m3_scale_vreg(prog, v_sf_word, p_hi_h, p_hi_b, tag)
    v_h2 = prog.f2fp_f16_e2m1(prog.new_vreg(f"{tag}_h2"), v_w_u8)
    v_w0 = prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_w0"), v_h2, hi_half=False)
    v_w1 = prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_w1"), v_h2, hi_half=True)
    v_d = prog.fmul(prog.new_vreg(f"{tag}_d0"), v_x0, v_w0)
    v_d = prog.ffma(prog.new_vreg(f"{tag}_d1"), v_x1, v_w1, v_d)
    prog.ffma(v_acc, v_d, v_scale, v_acc)


@lru_cache(maxsize=8)
def build_moe_nvfp4_fc1_cubin(activation: str = "gelu_tanh") -> AssembledCubin:
    """Fused SM120 literal-SASS MoE NVFP4 FC1 (up+gate) + gated activation.

    Built via ``sm120_vreg_ir.VRegProgram`` (zero hardcoded physical registers).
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
    prog = VRegProgram(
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

    u_desc = prog.ensure_global_desc()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_ctax = prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X)
    v_kslot = prog.s2r(prog.new_vreg("k_slot"), SpecialReg.CTAID_Y)
    v_m_idx = prog.s2r(prog.new_vreg("m_idx"), SpecialReg.CTAID_Z)

    v_topk = prog.ldc_param("topk")
    assert isinstance(v_topk, VReg)
    v_slot = prog.imad_reg(prog.new_vreg("slot"), v_m_idx, v_topk, v_kslot)

    # CTA-uniform EP filter: exit immediately on remote experts!
    p_topk_ids = prog.ldc_param("p_topk_ids", width=MemWidth.B64)
    assert isinstance(p_topk_ids, VRegBundle)
    v_id_addr = prog.new_bundle(2, align=2, name="id_addr")
    prog.imad_wide_u32_imm(v_id_addr, v_slot, 4, p_topk_ids)
    v_global_e = prog.ldg_e(
        prog.new_vreg("global_e"), v_id_addr, u_desc, width=MemWidth.B32
    )
    v_ep_start = prog.ldc_param("ep_start")
    v_num_local = prog.ldc_param("num_local_experts")
    assert (
        isinstance(v_global_e, VReg)
        and isinstance(v_ep_start, VReg)
        and isinstance(v_num_local, VReg)
    )
    v_local_e = prog.iadd_reg(
        prog.new_vreg("local_e"), v_global_e, v_ep_start, neg_b=True
    )
    p_remote = prog.isetp_u32_reg(
        prog.new_pred("p_remote"), CmpOp.GE, v_local_e, v_num_local
    )
    prog.exit(pred=p_remote)

    v_warp = prog.shf_r_u32(prog.new_vreg("warp_id"), v_tid, 5)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane"), v_tid, 0x1F)
    v_i_idx = prog.imad_imm(
        prog.new_vreg("i_idx"), v_ctax, MOE_SASS_WARPS_PER_CTA, v_warp
    )
    v_h_dim = prog.ldc_param("h_dim")
    v_i_dim = prog.ldc_param("i_dim")
    assert isinstance(v_h_dim, VReg) and isinstance(v_i_dim, VReg)

    u_smem = prog.ensure_smem_base()

    # Cooperative load X[m_idx, 0..H-1] BF16 -> SMEM (256 threads x 16B = 4096 B/iter)
    v_h_bytes = prog.imad_imm(prog.new_vreg("h_bytes"), v_h_dim, 2, VRZ)
    p_x = prog.ldc_param("p_x", width=MemWidth.B64)
    assert isinstance(p_x, VRegBundle)
    v_x_row = prog.new_bundle(2, align=2, name="x_row")
    prog.imad_wide_u32_reg(v_x_row, v_m_idx, v_h_bytes, p_x)
    v_x_off = prog.imad_imm(prog.new_vreg("x_off"), v_tid, 16, VRZ)

    prog.bssy("x_load_reconv")
    p_x_skip = prog.isetp_u32_reg(
        prog.new_pred("p_x_skip"), CmpOp.GE, v_x_off, v_h_bytes
    )
    prog.bra("x_load_done", pred=p_x_skip)

    prog.label("x_load_loop")
    v_x_addr = prog.new_bundle(2, align=2, name="x_ld_addr")
    prog.imad_wide_u32_imm(v_x_addr, v_x_off, 1, v_x_row)
    v_x_ld = prog.new_bundle(4, align=4, name="x_ld4")
    prog.ldg_e(v_x_ld, v_x_addr, u_desc, width=MemWidth.B128)
    v_x_saddr = prog.lea_ur(prog.new_vreg("x_saddr"), v_x_off, u_smem, 0)
    prog.sts_reg(v_x_saddr, v_x_ld, width=MemWidth.B128, offset=0)
    prog.iadd_imm(v_x_off, v_x_off, MOE_SASS_THREADS_PER_CTA * 16)
    p_x_cont = prog.isetp_u32_reg(
        prog.new_pred("p_x_cont"), CmpOp.LT, v_x_off, v_h_bytes
    )
    prog.bra("x_load_loop", pred=p_x_cont)

    prog.label("x_load_done")
    prog.bsync()
    prog.label("x_load_reconv")
    prog.bar_sync(0)

    # Safe warp-uniform OOB exit AFTER BAR.SYNC 0
    p_oob = prog.isetp_u32_reg(prog.new_pred("p_oob"), CmpOp.GE, v_i_idx, v_i_dim)
    prog.exit(pred=p_oob)

    # Initialize FP32 accumulators
    v_acc_up = prog.mov_imm(prog.new_vreg("acc_up"), 0)
    v_acc_gate = prog.mov_imm(prog.new_vreg("acc_gate"), 0)

    # Compute w13 row bases for up (row = i_idx) and gate (row = i_idx + I)
    v_num_ktiles = prog.shf_r_u32(prog.new_vreg("num_ktiles"), v_h_dim, 6)
    v_w13_rb = prog.shf_r_u32(prog.new_vreg("w13_rb"), v_h_dim, 1)
    v_two_i = prog.imad_imm(prog.new_vreg("two_i"), v_i_dim, 2, VRZ)
    v_up_row = prog.imad_reg(prog.new_vreg("up_row"), v_local_e, v_two_i, v_i_idx)
    v_gate_row = prog.iadd_reg(prog.new_vreg("gate_row"), v_up_row, v_i_dim)
    p_w13 = prog.ldc_param("p_w13", width=MemWidth.B64)
    assert isinstance(p_w13, VRegBundle)
    v_w_up_row = prog.new_bundle(2, align=2, name="w_up_row")
    v_w_gate_row = prog.new_bundle(2, align=2, name="w_gate_row")
    prog.imad_wide_u32_reg(v_w_up_row, v_up_row, v_w13_rb, p_w13)
    prog.imad_wide_u32_reg(v_w_gate_row, v_gate_row, v_w13_rb, p_w13)

    # Compute CUTLASS 128x4 swizzled scale row bases for up and gate
    v_sf_stride = prog.ldc_param("w13_sf_expert_stride")
    p_w13_sf = prog.ldc_param("p_w13_sf", width=MemWidth.B64)
    assert isinstance(v_sf_stride, VReg) and isinstance(p_w13_sf, VRegBundle)
    v_sf_e_base = prog.new_bundle(2, align=2, name="sf_e_base")
    prog.imad_wide_u32_reg(v_sf_e_base, v_local_e, v_sf_stride, p_w13_sf)

    v_sf_up_off = _emit_cutlass_sf_row_offset_vreg(prog, v_i_idx, v_num_ktiles, "up")
    v_sf_up_row = prog.new_bundle(2, align=2, name="sf_up_row")
    prog.imad_wide_u32_imm(v_sf_up_row, v_sf_up_off, 1, v_sf_e_base)
    v_i_gate = prog.iadd_reg(prog.new_vreg("i_gate"), v_i_idx, v_i_dim)
    v_sf_gate_off = _emit_cutlass_sf_row_offset_vreg(
        prog, v_i_gate, v_num_ktiles, "gate"
    )
    v_sf_gate_row = prog.new_bundle(2, align=2, name="sf_gate_row")
    prog.imad_wide_u32_imm(v_sf_gate_row, v_sf_gate_off, 1, v_sf_e_base)

    # ---- Phase 1a: 4x-blk64 main loop (256 weights/iter, 8 weights/lane) ----
    v_blk = prog.mov_imm(prog.new_vreg("blk"), 0)
    v_num_4x = prog.lop3_and_imm(prog.new_vreg("num_4x"), v_num_ktiles, 0xFFFFFFFC)
    p_skip_4x = prog.isetp_u32_imm(prog.new_pred("p_skip_4x"), CmpOp.EQ, v_num_4x, 0)
    prog.bra("fc1_tail_setup", pred=p_skip_4x)

    v_blk_in_4 = prog.shf_r_u32(prog.new_vreg("blk_in_4"), v_lane, 3)
    v_w_up_c4 = prog.new_bundle(2, align=2, name="w_up_c4")
    v_sf_up_c4 = prog.new_bundle(2, align=2, name="sf_up_c4")
    v_w_gate_c4 = prog.new_bundle(2, align=2, name="w_gate_c4")
    v_sf_gate_c4 = prog.new_bundle(2, align=2, name="sf_gate_c4")
    prog.imad_wide_u32_imm(v_w_up_c4, v_lane, 4, v_w_up_row)
    prog.imad_wide_u32_imm(v_sf_up_c4, v_blk_in_4, 512, v_sf_up_row)
    prog.imad_wide_u32_imm(v_w_gate_c4, v_lane, 4, v_w_gate_row)
    prog.imad_wide_u32_imm(v_sf_gate_c4, v_blk_in_4, 512, v_sf_gate_row)
    v_sm_off4 = prog.imad_imm(prog.new_vreg("sm_off4"), v_lane, 16, VRZ)
    v_sm_cur4 = prog.lea_ur(prog.new_vreg("sm_cur4"), v_sm_off4, u_smem, 0)

    v_sb4_s = prog.shf_r_u32(prog.new_vreg("sb4_s"), v_lane, 1)
    v_sb4 = prog.lop3_and_imm(prog.new_vreg("sb4"), v_sb4_s, 3)
    p_hi_h4 = prog.isetp_u32_imm(prog.new_pred("p_hih4"), CmpOp.GE, v_sb4, 2)
    v_sb4_b0 = prog.lop3_and_imm(prog.new_vreg("sb4_b0"), v_sb4, 1)
    p_hi_b4 = prog.isetp_u32_imm(prog.new_pred("p_hib4"), CmpOp.NE, v_sb4_b0, 0)

    prog.label("fc1_loop_4x")
    v_wu = prog.ldg_e(prog.new_vreg("wu4"), v_w_up_c4, u_desc, width=MemWidth.B32)
    v_su = prog.ldg_e(prog.new_vreg("su4"), v_sf_up_c4, u_desc, width=MemWidth.B32)
    v_wg = prog.ldg_e(prog.new_vreg("wg4"), v_w_gate_c4, u_desc, width=MemWidth.B32)
    v_sg = prog.ldg_e(prog.new_vreg("sg4"), v_sf_gate_c4, u_desc, width=MemWidth.B32)
    assert (
        isinstance(v_wu, VReg)
        and isinstance(v_su, VReg)
        and isinstance(v_wg, VReg)
        and isinstance(v_sg, VReg)
    )
    v_x4 = prog.new_bundle(4, align=4, name="fc1_x4")
    prog.lds_reg(v_x4, v_sm_cur4, width=MemWidth.B128, offset=0)

    _emit_unpack_fp4_8_scaled_and_dot_vreg(
        prog, v_wu, v_su, v_x4, v_acc_up, p_hi_h4, p_hi_b4, "u4"
    )
    _emit_unpack_fp4_8_scaled_and_dot_vreg(
        prog, v_wg, v_sg, v_x4, v_acc_gate, p_hi_h4, p_hi_b4, "g4"
    )

    prog.iadd_imm(v_blk, v_blk, 4)
    prog.iadd64_imm(v_w_up_c4, v_w_up_c4, 128)
    prog.iadd64_imm(v_sf_up_c4, v_sf_up_c4, 2048)
    prog.iadd64_imm(v_w_gate_c4, v_w_gate_c4, 128)
    prog.iadd64_imm(v_sf_gate_c4, v_sf_gate_c4, 2048)
    prog.iadd_imm(v_sm_cur4, v_sm_cur4, 512)
    p_cont4 = prog.isetp_u32_reg(
        prog.new_pred("p_fc1_c4"), CmpOp.LT, v_blk, v_num_4x
    )
    prog.bra("fc1_loop_4x", pred=p_cont4)

    # ---- Phase 1b: 1x-blk64 tail loop (0..3 remaining blocks, 2 weights/lane) ----
    prog.label("fc1_tail_setup")
    p_no_tail = prog.isetp_u32_reg(
        prog.new_pred("p_fc1_notail"), CmpOp.GE, v_blk, v_num_ktiles
    )
    prog.bra("fc1_epilogue", pred=p_no_tail)

    v_w1_off = prog.imad_imm(prog.new_vreg("w1_off"), v_blk, 32, v_lane)
    v_w_up_c1 = prog.new_bundle(2, align=2, name="w_up_c1")
    v_sf_up_c1 = prog.new_bundle(2, align=2, name="sf_up_c1")
    v_w_gate_c1 = prog.new_bundle(2, align=2, name="w_gate_c1")
    v_sf_gate_c1 = prog.new_bundle(2, align=2, name="sf_gate_c1")
    prog.imad_wide_u32_imm(v_w_up_c1, v_w1_off, 1, v_w_up_row)
    prog.imad_wide_u32_imm(v_sf_up_c1, v_blk, 512, v_sf_up_row)
    prog.imad_wide_u32_imm(v_w_gate_c1, v_w1_off, 1, v_w_gate_row)
    prog.imad_wide_u32_imm(v_sf_gate_c1, v_blk, 512, v_sf_gate_row)
    v_sm1_0 = prog.imad_imm(prog.new_vreg("sm1_0"), v_blk, 128, VRZ)
    v_sm1_1 = prog.imad_imm(prog.new_vreg("sm1_1"), v_lane, 4, v_sm1_0)
    v_sm_cur1 = prog.lea_ur(prog.new_vreg("sm_cur1"), v_sm1_1, u_smem, 0)

    v_sb1 = prog.shf_r_u32(prog.new_vreg("sb1"), v_lane, 3)
    p_hi_h1 = prog.isetp_u32_imm(prog.new_pred("p_hih1"), CmpOp.GE, v_sb1, 2)
    v_sb1_b0 = prog.lop3_and_imm(prog.new_vreg("sb1_b0"), v_sb1, 1)
    p_hi_b1 = prog.isetp_u32_imm(prog.new_pred("p_hib1"), CmpOp.NE, v_sb1_b0, 0)

    prog.label("fc1_loop_1x")
    v_wu1 = prog.ldg_e(prog.new_vreg("wu1"), v_w_up_c1, u_desc, width=MemWidth.U8)
    v_su1 = prog.ldg_e(prog.new_vreg("su1"), v_sf_up_c1, u_desc, width=MemWidth.B32)
    v_wg1 = prog.ldg_e(prog.new_vreg("wg1"), v_w_gate_c1, u_desc, width=MemWidth.U8)
    v_sg1 = prog.ldg_e(prog.new_vreg("sg1"), v_sf_gate_c1, u_desc, width=MemWidth.B32)
    v_x1 = prog.lds_reg(
        prog.new_vreg("x1"), v_sm_cur1, width=MemWidth.B32, offset=0
    )
    assert (
        isinstance(v_wu1, VReg)
        and isinstance(v_su1, VReg)
        and isinstance(v_wg1, VReg)
        and isinstance(v_sg1, VReg)
        and isinstance(v_x1, VReg)
    )
    v_x1_0 = prog.prmt_imm(prog.new_vreg("x1_0"), v_x1, 0x1044, VRZ)
    v_x1_1 = prog.prmt_imm(prog.new_vreg("x1_1"), v_x1, 0x3244, VRZ)

    _emit_unpack_fp4_2_scaled_and_dot_vreg(
        prog, v_wu1, v_su1, v_x1_0, v_x1_1, v_acc_up, p_hi_h1, p_hi_b1, "u1"
    )
    _emit_unpack_fp4_2_scaled_and_dot_vreg(
        prog, v_wg1, v_sg1, v_x1_0, v_x1_1, v_acc_gate, p_hi_h1, p_hi_b1, "g1"
    )

    prog.iadd_imm(v_blk, v_blk, 1)
    prog.iadd64_imm(v_w_up_c1, v_w_up_c1, 32)
    prog.iadd64_imm(v_sf_up_c1, v_sf_up_c1, 512)
    prog.iadd64_imm(v_w_gate_c1, v_w_gate_c1, 32)
    prog.iadd64_imm(v_sf_gate_c1, v_sf_gate_c1, 512)
    prog.iadd_imm(v_sm_cur1, v_sm_cur1, 128)
    p_cont1 = prog.isetp_u32_reg(
        prog.new_pred("p_fc1_c1"), CmpOp.LT, v_blk, v_num_ktiles
    )
    prog.bra("fc1_loop_1x", pred=p_cont1)

    # ---- Epilogue: Warp-reduce, scale by w13_s2, gated activation, store BF16 ----
    prog.label("fc1_epilogue")
    v_up_red = stage_warp_reduce_sum(prog, v_acc_up)
    v_gate_red = stage_warp_reduce_sum(prog, v_acc_gate)

    p_not_l0 = prog.isetp_u32_imm(prog.new_pred("p_not_l0"), CmpOp.NE, v_lane, 0)
    prog.exit(pred=p_not_l0)

    p_g1 = prog.ldc_param("p_g1_alphas", width=MemWidth.B64)
    p_a1 = prog.ldc_param("p_a1_gscale", width=MemWidth.B64)
    assert isinstance(p_g1, VRegBundle) and isinstance(p_a1, VRegBundle)
    v_g1_addr = prog.new_bundle(2, align=2, name="g1_addr")
    v_a1_addr = prog.new_bundle(2, align=2, name="a1_addr")
    prog.imad_wide_u32_imm(v_g1_addr, v_local_e, 4, p_g1)
    prog.imad_wide_u32_imm(v_a1_addr, v_local_e, 4, p_a1)
    v_g1_val = prog.ldg_e(
        prog.new_vreg("g1_val"), v_g1_addr, u_desc, width=MemWidth.B32
    )
    v_a1_val = prog.ldg_e(
        prog.new_vreg("a1_val"), v_a1_addr, u_desc, width=MemWidth.B32
    )
    assert isinstance(v_g1_val, VReg) and isinstance(v_a1_val, VReg)
    v_w13_s2 = prog.fmul(prog.new_vreg("w13_s2"), v_g1_val, v_a1_val)

    v_up_s = prog.fmul(prog.new_vreg("up_s"), v_up_red, v_w13_s2)
    v_gate_s = prog.fmul(prog.new_vreg("gate_s"), v_gate_red, v_w13_s2)
    v_act_out = _emit_gated_activation_vreg(prog, v_gate_s, v_up_s, act, "fc1")

    v_out_idx = prog.imad_reg(prog.new_vreg("out_idx"), v_slot, v_i_dim, v_i_idx)
    p_inter = prog.ldc_param("p_inter", width=MemWidth.B64)
    assert isinstance(p_inter, VRegBundle)
    v_out_addr = prog.new_bundle(2, align=2, name="inter_addr")
    prog.imad_wide_u32_imm(v_out_addr, v_out_idx, 2, p_inter)
    v_out_bf16 = prog.f2fp_bf16_pack(prog.new_vreg("out_bf16"), VRZ, v_act_out)
    prog.stg_e(v_out_addr, v_out_bf16, u_desc, width=MemWidth.U16)
    prog.exit()
    return prog.assemble()


def build_moe_nvfp4_fc1_geglu_cubin() -> AssembledCubin:
    """Backwards-compatible alias for ``build_moe_nvfp4_fc1_cubin('gelu_tanh')``."""
    return build_moe_nvfp4_fc1_cubin("gelu_tanh")


@lru_cache(maxsize=2)
def build_moe_nvfp4_fc2_reduce_cubin() -> AssembledCubin:
    """Fused SM120 literal-SASS MoE NVFP4 FC2 + topk_weights Weighted Reduction.

    Built via ``sm120_vreg_ir.VRegProgram`` (zero hardcoded physical registers).
    Grid: (ceil(H / 8), M, 1), Block: (256, 1, 1) (8 warps/CTA).
    Dynamic SMEM: moe_sass_smem_bytes(I).
    Requires I % 64 == 0, I <= 4096. Zero output pre-clearing, zero atomics.
    """
    prog = VRegProgram(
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

    u_desc = prog.ensure_global_desc()
    u_smem = prog.ensure_smem_base()

    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_ctax = prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X)
    v_m_idx = prog.s2r(prog.new_vreg("m_idx"), SpecialReg.CTAID_Y)
    v_warp = prog.shf_r_u32(prog.new_vreg("warp_id"), v_tid, 5)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane"), v_tid, 0x1F)
    v_h_idx = prog.imad_imm(
        prog.new_vreg("h_idx"), v_ctax, MOE_SASS_WARPS_PER_CTA, v_warp
    )

    v_h_dim = prog.ldc_param("h_dim")
    v_i_dim = prog.ldc_param("i_dim")
    v_topk = prog.ldc_param("topk")
    assert (
        isinstance(v_h_dim, VReg)
        and isinstance(v_i_dim, VReg)
        and isinstance(v_topk, VReg)
    )
    v_num_ktiles = prog.shf_r_u32(prog.new_vreg("num_ktiles_i"), v_i_dim, 6)

    # Warp-uniform guard keeping all 8 warps alive for BAR.SYNC 0
    p_h_valid = prog.isetp_u32_reg(
        prog.new_pred("p_h_valid"), CmpOp.LT, v_h_idx, v_h_dim
    )

    # Constant CUTLASS 128x4 swizzle row offset for h_idx across all experts
    v_h_sf_off = _emit_cutlass_sf_row_offset_vreg(prog, v_h_idx, v_num_ktiles, "h2")

    v_acc_out = prog.mov_imm(prog.new_vreg("acc_out"), 0)
    v_k_iter = prog.mov_imm(prog.new_vreg("k_iter"), 0)
    v_slot = prog.imad_reg(prog.new_vreg("slot"), v_m_idx, v_topk, VRZ)

    prog.label("fc2_k_loop")
    p_topk_ids = prog.ldc_param("p_topk_ids", width=MemWidth.B64)
    assert isinstance(p_topk_ids, VRegBundle)
    v_id_addr = prog.new_bundle(2, align=2, name="fc2_id_addr")
    prog.imad_wide_u32_imm(v_id_addr, v_slot, 4, p_topk_ids)
    v_global_e = prog.ldg_e(
        prog.new_vreg("fc2_global_e"), v_id_addr, u_desc, width=MemWidth.B32
    )
    v_ep_start = prog.ldc_param("ep_start")
    v_num_local = prog.ldc_param("num_local_experts")
    assert (
        isinstance(v_global_e, VReg)
        and isinstance(v_ep_start, VReg)
        and isinstance(v_num_local, VReg)
    )
    v_local_e = prog.iadd_reg(
        prog.new_vreg("fc2_local_e"), v_global_e, v_ep_start, neg_b=True
    )
    p_remote = prog.isetp_u32_reg(
        prog.new_pred("p_fc2_rem"), CmpOp.GE, v_local_e, v_num_local
    )
    prog.bra("fc2_next_k", pred=p_remote)

    # Cooperative load inter[slot, 0..I-1] BF16 -> SMEM (256 threads x 8B = 2048 B/iter)
    v_i_bytes = prog.imad_imm(prog.new_vreg("i_bytes"), v_i_dim, 2, VRZ)
    p_inter = prog.ldc_param("p_inter", width=MemWidth.B64)
    assert isinstance(p_inter, VRegBundle)
    v_inter_row = prog.new_bundle(2, align=2, name="inter_row")
    prog.imad_wide_u32_reg(v_inter_row, v_slot, v_i_bytes, p_inter)
    v_in_off = prog.imad_imm(prog.new_vreg("in_off"), v_tid, 8, VRZ)

    prog.bssy("inter_load_reconv")
    p_in_skip = prog.isetp_u32_reg(
        prog.new_pred("p_in_skip"), CmpOp.GE, v_in_off, v_i_bytes
    )
    prog.bra("inter_load_done", pred=p_in_skip)

    prog.label("inter_load_loop")
    v_in_addr = prog.new_bundle(2, align=2, name="in_ld_addr")
    prog.imad_wide_u32_imm(v_in_addr, v_in_off, 1, v_inter_row)
    v_in_ld = prog.new_bundle(2, align=2, name="in_ld2")
    prog.ldg_e(v_in_ld, v_in_addr, u_desc, width=MemWidth.B64)
    v_in_saddr = prog.lea_ur(prog.new_vreg("in_saddr"), v_in_off, u_smem, 0)
    prog.sts_reg(v_in_saddr, v_in_ld, width=MemWidth.B64, offset=0)
    prog.iadd_imm(v_in_off, v_in_off, MOE_SASS_THREADS_PER_CTA * 8)
    p_in_cont = prog.isetp_u32_reg(
        prog.new_pred("p_in_cont"), CmpOp.LT, v_in_off, v_i_bytes
    )
    prog.bra("inter_load_loop", pred=p_in_cont)

    prog.label("inter_load_done")
    prog.bsync()
    prog.label("inter_load_reconv")
    prog.bar_sync(0)

    # Warp-uniform guard: OOB warps skip dot and wait at second BAR.SYNC 0
    prog.bra("fc2_k_sync", pred=p_h_valid, neg=True)

    v_acc_k = prog.mov_imm(prog.new_vreg("acc_k"), 0)

    # w2 row base: p_w2 + (local_e * H + h_idx) * (I >> 1)
    v_w2_rb = prog.shf_r_u32(prog.new_vreg("w2_rb"), v_i_dim, 1)
    v_w2_row_idx = prog.imad_reg(
        prog.new_vreg("w2_row_idx"), v_local_e, v_h_dim, v_h_idx
    )
    p_w2 = prog.ldc_param("p_w2", width=MemWidth.B64)
    assert isinstance(p_w2, VRegBundle)
    v_w2_row = prog.new_bundle(2, align=2, name="w2_row")
    prog.imad_wide_u32_reg(v_w2_row, v_w2_row_idx, v_w2_rb, p_w2)

    # w2_sf row base: p_w2_sf + local_e * w2_sf_expert_stride + h_sf_row_off
    v_sf2_stride = prog.ldc_param("w2_sf_expert_stride")
    p_w2_sf = prog.ldc_param("p_w2_sf", width=MemWidth.B64)
    assert isinstance(v_sf2_stride, VReg) and isinstance(p_w2_sf, VRegBundle)
    v_sf2_row = prog.new_bundle(2, align=2, name="sf2_row")
    prog.imad_wide_u32_reg(v_sf2_row, v_local_e, v_sf2_stride, p_w2_sf)
    prog.imad_wide_u32_imm(v_sf2_row, v_h_sf_off, 1, v_sf2_row)

    # ---- 4x-blk64 main loop ----
    v_blk = prog.mov_imm(prog.new_vreg("fc2_blk"), 0)
    v_num_4x = prog.lop3_and_imm(prog.new_vreg("fc2_num_4x"), v_num_ktiles, 0xFFFFFFFC)
    p_skip_4x = prog.isetp_u32_imm(
        prog.new_pred("p_fc2_skip4"), CmpOp.EQ, v_num_4x, 0
    )
    prog.bra("fc2_tail_setup", pred=p_skip_4x)

    v_blk_in_4 = prog.shf_r_u32(prog.new_vreg("fc2_b4"), v_lane, 3)
    v_w2_c4 = prog.new_bundle(2, align=2, name="w2_c4")
    v_sf2_c4 = prog.new_bundle(2, align=2, name="sf2_c4")
    prog.imad_wide_u32_imm(v_w2_c4, v_lane, 4, v_w2_row)
    prog.imad_wide_u32_imm(v_sf2_c4, v_blk_in_4, 512, v_sf2_row)
    v_sm_off4 = prog.imad_imm(prog.new_vreg("fc2_smo4"), v_lane, 16, VRZ)
    v_sm_cur4 = prog.lea_ur(prog.new_vreg("fc2_smc4"), v_sm_off4, u_smem, 0)

    v_sb4_s = prog.shf_r_u32(prog.new_vreg("fc2_sb4s"), v_lane, 1)
    v_sb4 = prog.lop3_and_imm(prog.new_vreg("fc2_sb4"), v_sb4_s, 3)
    p_hi_h4 = prog.isetp_u32_imm(prog.new_pred("p_fc2_hih4"), CmpOp.GE, v_sb4, 2)
    v_sb4_b0 = prog.lop3_and_imm(prog.new_vreg("fc2_sb4b0"), v_sb4, 1)
    p_hi_b4 = prog.isetp_u32_imm(prog.new_pred("p_fc2_hib4"), CmpOp.NE, v_sb4_b0, 0)

    prog.label("fc2_loop_4x")
    v_w2_w = prog.ldg_e(prog.new_vreg("w2_w4"), v_w2_c4, u_desc, width=MemWidth.B32)
    v_sf2_w = prog.ldg_e(prog.new_vreg("sf2_w4"), v_sf2_c4, u_desc, width=MemWidth.B32)
    assert isinstance(v_w2_w, VReg) and isinstance(v_sf2_w, VReg)
    v_x4 = prog.new_bundle(4, align=4, name="fc2_x4")
    prog.lds_reg(v_x4, v_sm_cur4, width=MemWidth.B128, offset=0)
    _emit_unpack_fp4_8_scaled_and_dot_vreg(
        prog, v_w2_w, v_sf2_w, v_x4, v_acc_k, p_hi_h4, p_hi_b4, "fc2_4"
    )
    prog.iadd_imm(v_blk, v_blk, 4)
    prog.iadd64_imm(v_w2_c4, v_w2_c4, 128)
    prog.iadd64_imm(v_sf2_c4, v_sf2_c4, 2048)
    prog.iadd_imm(v_sm_cur4, v_sm_cur4, 512)
    p_cont4 = prog.isetp_u32_reg(
        prog.new_pred("p_fc2_c4"), CmpOp.LT, v_blk, v_num_4x
    )
    prog.bra("fc2_loop_4x", pred=p_cont4)

    # ---- 1x-blk64 tail loop ----
    prog.label("fc2_tail_setup")
    p_no_tail = prog.isetp_u32_reg(
        prog.new_pred("p_fc2_notail"), CmpOp.GE, v_blk, v_num_ktiles
    )
    prog.bra("fc2_k_reduce", pred=p_no_tail)

    v_w1_off = prog.imad_imm(prog.new_vreg("fc2_w1o"), v_blk, 32, v_lane)
    v_w2_c1 = prog.new_bundle(2, align=2, name="w2_c1")
    v_sf2_c1 = prog.new_bundle(2, align=2, name="sf2_c1")
    prog.imad_wide_u32_imm(v_w2_c1, v_w1_off, 1, v_w2_row)
    prog.imad_wide_u32_imm(v_sf2_c1, v_blk, 512, v_sf2_row)
    v_sm1_0 = prog.imad_imm(prog.new_vreg("fc2_sm10"), v_blk, 128, VRZ)
    v_sm1_1 = prog.imad_imm(prog.new_vreg("fc2_sm11"), v_lane, 4, v_sm1_0)
    v_sm_cur1 = prog.lea_ur(prog.new_vreg("fc2_smc1"), v_sm1_1, u_smem, 0)

    v_sb1 = prog.shf_r_u32(prog.new_vreg("fc2_sb1"), v_lane, 3)
    p_hi_h1 = prog.isetp_u32_imm(prog.new_pred("p_fc2_hih1"), CmpOp.GE, v_sb1, 2)
    v_sb1_b0 = prog.lop3_and_imm(prog.new_vreg("fc2_sb1b0"), v_sb1, 1)
    p_hi_b1 = prog.isetp_u32_imm(prog.new_pred("p_fc2_hib1"), CmpOp.NE, v_sb1_b0, 0)

    prog.label("fc2_loop_1x")
    v_w2_1 = prog.ldg_e(prog.new_vreg("w2_1"), v_w2_c1, u_desc, width=MemWidth.U8)
    v_sf2_1 = prog.ldg_e(prog.new_vreg("sf2_1"), v_sf2_c1, u_desc, width=MemWidth.B32)
    v_x1 = prog.lds_reg(
        prog.new_vreg("fc2_x1"), v_sm_cur1, width=MemWidth.B32, offset=0
    )
    assert isinstance(v_w2_1, VReg) and isinstance(v_sf2_1, VReg) and isinstance(v_x1, VReg)
    v_x1_0 = prog.prmt_imm(prog.new_vreg("fc2_x10"), v_x1, 0x1044, VRZ)
    v_x1_1 = prog.prmt_imm(prog.new_vreg("fc2_x11"), v_x1, 0x3244, VRZ)
    _emit_unpack_fp4_2_scaled_and_dot_vreg(
        prog, v_w2_1, v_sf2_1, v_x1_0, v_x1_1, v_acc_k, p_hi_h1, p_hi_b1, "fc2_1"
    )

    prog.iadd_imm(v_blk, v_blk, 1)
    prog.iadd64_imm(v_w2_c1, v_w2_c1, 32)
    prog.iadd64_imm(v_sf2_c1, v_sf2_c1, 512)
    prog.iadd_imm(v_sm_cur1, v_sm_cur1, 128)
    p_cont1 = prog.isetp_u32_reg(
        prog.new_pred("p_fc2_c1"), CmpOp.LT, v_blk, v_num_ktiles
    )
    prog.bra("fc2_loop_1x", pred=p_cont1)

    # Warp reduce acc_k and accumulate into acc_out scaled by g2*a2g*topk_weight
    prog.label("fc2_k_reduce")
    v_acc_k_red = stage_warp_reduce_sum(prog, v_acc_k)
    p_g2 = prog.ldc_param("p_g2_alphas", width=MemWidth.B64)
    p_a2 = prog.ldc_param("p_a2_gscale", width=MemWidth.B64)
    p_tw = prog.ldc_param("p_topk_weights", width=MemWidth.B64)
    assert (
        isinstance(p_g2, VRegBundle)
        and isinstance(p_a2, VRegBundle)
        and isinstance(p_tw, VRegBundle)
    )
    v_g2_addr = prog.new_bundle(2, align=2, name="g2_addr")
    v_a2_addr = prog.new_bundle(2, align=2, name="a2_addr")
    v_tw_addr = prog.new_bundle(2, align=2, name="tw_addr")
    prog.imad_wide_u32_imm(v_g2_addr, v_local_e, 4, p_g2)
    prog.imad_wide_u32_imm(v_a2_addr, v_local_e, 4, p_a2)
    prog.imad_wide_u32_imm(v_tw_addr, v_slot, 4, p_tw)
    v_g2_v = prog.ldg_e(prog.new_vreg("g2_v"), v_g2_addr, u_desc, width=MemWidth.B32)
    v_a2_v = prog.ldg_e(prog.new_vreg("a2_v"), v_a2_addr, u_desc, width=MemWidth.B32)
    v_tw_v = prog.ldg_e(prog.new_vreg("tw_v"), v_tw_addr, u_desc, width=MemWidth.B32)
    assert isinstance(v_g2_v, VReg) and isinstance(v_a2_v, VReg) and isinstance(v_tw_v, VReg)
    v_sc = prog.fmul(prog.new_vreg("fc2_sc0"), v_g2_v, v_a2_v)
    v_sc = prog.fmul(prog.new_vreg("fc2_sc1"), v_sc, v_tw_v)
    prog.ffma(v_acc_out, v_acc_k_red, v_sc, v_acc_out)

    prog.label("fc2_k_sync")
    prog.bar_sync(0)

    prog.label("fc2_next_k")
    prog.iadd_imm(v_k_iter, v_k_iter, 1)
    prog.iadd_imm(v_slot, v_slot, 1)
    p_k_cont = prog.isetp_u32_reg(
        prog.new_pred("p_fc2_kcont"), CmpOp.LT, v_k_iter, v_topk
    )
    prog.bra("fc2_k_loop", pred=p_k_cont)

    # Final BF16 store (only h_idx < H and lane == 0)
    prog.bra("fc2_exit", pred=p_h_valid, neg=True)
    p_not_l0 = prog.isetp_u32_imm(prog.new_pred("p_fc2_notl0"), CmpOp.NE, v_lane, 0)
    prog.exit(pred=p_not_l0)

    v_out_idx = prog.imad_reg(prog.new_vreg("fc2_out_idx"), v_m_idx, v_h_dim, v_h_idx)
    p_out = prog.ldc_param("p_out", width=MemWidth.B64)
    assert isinstance(p_out, VRegBundle)
    v_out_addr = prog.new_bundle(2, align=2, name="fc2_out_addr")
    prog.imad_wide_u32_imm(v_out_addr, v_out_idx, 2, p_out)
    v_out_bf16 = prog.f2fp_bf16_pack(prog.new_vreg("fc2_out_bf16"), VRZ, v_acc_out)
    prog.stg_e(v_out_addr, v_out_bf16, u_desc, width=MemWidth.U16)

    prog.label("fc2_exit")
    prog.exit()
    return prog.assemble()


MOE_SASS_MAX_POST_ROWS = 96
_MOE_TILE_ROWS = 8
_MOE_TILE_WORDS = 2 + _MOE_TILE_ROWS
_MOE_PANEL_K = 2048
_MOE_MAX_TOPK = 64
_MOE_MAX_LOCAL_EXPERTS = 4096


@lru_cache(maxsize=1)
def build_moe_route_bucket_cubin() -> AssembledCubin:
    """Pack tiles in first-slot order, preserving every original slot index.

    Built via ``sm120_vreg_ir.VRegProgram`` (zero hardcoded physical registers).
    """
    prog = VRegProgram(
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
    u_desc = prog.ensure_global_desc()
    u_smem = prog.ensure_smem_base()

    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_num_slots = prog.ldc_param("num_slots")
    v_num_experts = prog.ldc_param("num_experts")
    v_ep_start = prog.ldc_param("ep_start")
    p_ids = prog.ldc_param("p_ids", width=MemWidth.B64)
    assert (
        isinstance(v_num_slots, VReg)
        and isinstance(v_num_experts, VReg)
        and isinstance(v_ep_start, VReg)
        and isinstance(p_ids, VRegBundle)
    )

    v_heads_off = prog.imad_imm(prog.new_vreg("heads_off"), v_num_slots, 4, VRZ)
    v_heads_base = prog.lea_ur(prog.new_vreg("heads_base"), v_heads_off, u_smem, 0)

    # Shared layout: flattened IDs, then one packed (tile + 1, count) per expert.
    for label, v_bound, is_ids in (
        ("init_ids", v_num_slots, True),
        ("init_heads", v_num_experts, False),
    ):
        v_idx = prog.mov_reg(prog.new_vreg(f"{label}_idx"), v_tid)
        prog.bssy(f"{label}_reconv")
        prog.label(label)
        p_done = prog.isetp_u32_reg(
            prog.new_pred(f"p_{label}_done"), CmpOp.GE, v_idx, v_bound
        )
        prog.bra(f"{label}_done", pred=p_done)
        if is_ids:
            v_id_addr = prog.new_bundle(2, align=2, name="init_id_addr")
            prog.imad_wide_u32_imm(v_id_addr, v_idx, 4, p_ids)
            v_val = prog.ldg_e(
                prog.new_vreg("init_id_val"), v_id_addr, u_desc, width=MemWidth.B32
            )
            assert isinstance(v_val, VReg)
            v_sbytes = prog.imad_imm(prog.new_vreg("init_id_sb"), v_idx, 4, VRZ)
            v_saddr = prog.lea_ur(prog.new_vreg("init_id_sa"), v_sbytes, u_smem, 0)
            prog.sts_reg(v_saddr, v_val)
        else:
            v_saddr = prog.imad_imm(
                prog.new_vreg("init_hd_sa"), v_idx, 4, v_heads_base
            )
            prog.sts_reg(v_saddr, VRZ)
        prog.iadd_imm(v_idx, v_idx, MOE_SASS_THREADS_PER_CTA)
        prog.bra(label)
        prog.label(f"{label}_done")
        prog.bsync()
        prog.label(f"{label}_reconv")

    prog.bar_sync(0)
    p_not_t0 = prog.isetp_u32_imm(prog.new_pred("p_not_t0"), CmpOp.NE, v_tid, 0)
    prog.exit(pred=p_not_t0)

    v_slot = prog.mov_imm(prog.new_vreg("slot"), 0)
    v_num_tiles = prog.mov_imm(prog.new_vreg("num_tiles"), 0)
    p_tiles = prog.ldc_param("p_tiles", width=MemWidth.B64)
    assert isinstance(p_tiles, VRegBundle)

    v_tile_idx = prog.new_vreg("tile_idx")
    v_tile_ptr = prog.new_bundle(2, align=2, name="tile_ptr")

    prog.label("bucket_next_slot")
    p_end = prog.isetp_u32_reg(
        prog.new_pred("p_bkt_end"), CmpOp.GE, v_slot, v_num_slots
    )
    prog.bra("bucket_done", pred=p_end)

    v_slot_off = prog.imad_imm(prog.new_vreg("slot_off"), v_slot, 4, VRZ)
    v_slot_saddr = prog.lea_ur(prog.new_vreg("slot_sa"), v_slot_off, u_smem, 0)
    v_eid = prog.lds_reg(prog.new_vreg("eid"), v_slot_saddr)
    assert isinstance(v_eid, VReg)
    v_local = prog.iadd_reg(prog.new_vreg("local_e"), v_eid, v_ep_start, neg_b=True)
    p_skip = prog.isetp_u32_reg(
        prog.new_pred("p_bkt_skip"), CmpOp.GE, v_local, v_num_experts
    )
    prog.bra("bucket_skip", pred=p_skip)

    v_head_addr = prog.imad_imm(
        prog.new_vreg("head_sa"), v_local, 4, v_heads_base
    )
    v_head = prog.lds_reg(prog.new_vreg("head"), v_head_addr)
    assert isinstance(v_head, VReg)
    v_cnt = prog.lop3_and_imm(prog.new_vreg("cnt"), v_head, 15)

    p_head_zero = prog.isetp_u32_imm(prog.new_pred("p_hzero"), CmpOp.EQ, v_head, 0)
    prog.bra("bucket_new_tile", pred=p_head_zero)
    p_tile_full = prog.isetp_u32_imm(
        prog.new_pred("p_tfull"), CmpOp.EQ, v_cnt, _MOE_TILE_ROWS
    )
    prog.bra("bucket_new_tile", pred=p_tile_full)

    # Reuse existing open tile
    v_head_hi = prog.shf_r_u32(prog.new_vreg("head_hi"), v_head, 4)
    prog.iadd_imm(v_tile_idx, v_head_hi, -1)
    prog.imad_wide_u32_imm(v_tile_ptr, v_tile_idx, 4 * _MOE_TILE_WORDS, p_tiles)
    prog.bra("bucket_append")

    # Open a new tile
    prog.label("bucket_new_tile")
    prog.mov_reg(v_tile_idx, v_num_tiles)
    prog.iadd_imm(v_num_tiles, v_num_tiles, 1)
    prog.mov_imm(v_cnt, 0)
    prog.imad_wide_u32_imm(v_tile_ptr, v_tile_idx, 4 * _MOE_TILE_WORDS, p_tiles)
    prog.stg_e(v_tile_ptr, v_local, u_desc, width=MemWidth.B32)

    prog.label("bucket_append")
    v_entry_ptr = prog.new_bundle(2, align=2, name="entry_ptr")
    prog.imad_wide_u32_imm(v_entry_ptr, v_cnt, 4, v_tile_ptr)
    prog.stg_e(v_entry_ptr, v_slot, u_desc, width=MemWidth.B32, offset=8)
    prog.iadd_imm(v_cnt, v_cnt, 1)
    prog.stg_e(v_tile_ptr, v_cnt, u_desc, width=MemWidth.B32, offset=4)
    v_tile_p1 = prog.iadd_imm(prog.new_vreg("tile_p1"), v_tile_idx, 1)
    v_new_head = prog.imad_imm(prog.new_vreg("new_head"), v_tile_p1, 16, v_cnt)
    prog.sts_reg(v_head_addr, v_new_head)

    prog.label("bucket_skip")
    prog.iadd_imm(v_slot, v_slot, 1)
    prog.bra("bucket_next_slot")

    prog.label("bucket_done")
    p_num_tiles = prog.ldc_param("p_num_tiles", width=MemWidth.B64)
    assert isinstance(p_num_tiles, VRegBundle)
    prog.stg_e(p_num_tiles, v_num_tiles, u_desc, width=MemWidth.B32)
    prog.exit()
    return prog.assemble()


def _emit_grouped_weight_decode_vreg(
    prog: VRegProgram,
    v_w_cur: VRegBundle,
    v_sf_cur: VRegBundle,
    u_desc: VURegBundle,
    p_hi_h: VPred,
    p_hi_b: VPred,
    *,
    pairs: int,
    tag: str,
) -> tuple[VReg, list[tuple[VReg, VReg]]]:
    """Decode packed NVFP4 weights and one CUTLASS UE4M3 scale into VRegs."""
    v_packed = prog.ldg_e(
        prog.new_vreg(f"{tag}_pk"),
        v_w_cur,
        u_desc,
        width=MemWidth.B32 if pairs == 4 else MemWidth.U8,
    )
    v_sf_word = prog.ldg_e(
        prog.new_vreg(f"{tag}_sf"), v_sf_cur, u_desc, width=MemWidth.B32
    )
    assert isinstance(v_packed, VReg) and isinstance(v_sf_word, VReg)
    v_scale = _emit_extract_ue4m3_scale_vreg(
        prog, v_sf_word, p_hi_h, p_hi_b, f"{tag}_sc"
    )
    weights: list[tuple[VReg, VReg]] = []
    for pair in range(pairs):
        v_src = (
            v_packed
            if pair == 0
            else prog.shf_r_u32(
                prog.new_vreg(f"{tag}_sh{pair}"), v_packed, 8 * pair
            )
        )
        v_h2 = prog.f2fp_f16_e2m1(prog.new_vreg(f"{tag}_h2_{pair}"), v_src)
        v_w0 = prog.hadd2_f32_cvt(
            prog.new_vreg(f"{tag}_w0_{pair}"), v_h2, hi_half=False
        )
        v_w1 = prog.hadd2_f32_cvt(
            prog.new_vreg(f"{tag}_w1_{pair}"), v_h2, hi_half=True
        )
        weights.append((v_w0, v_w1))
    return v_scale, weights


def _emit_grouped_panel_dot_vreg(
    prog: VRegProgram,
    *,
    fc1: bool,
    pairs: int,
    u_desc: VURegBundle,
    u_smem: VUReg,
    v_lane: VReg,
    v_tile_count: VReg,
    v_smem_slot_stride: VReg,
    v_panel_start: VReg,
    v_ktile: VReg,
    v_ktile_limit: VReg,
    w_bases: list[VRegBundle],
    sf_bases: list[VRegBundle],
    v_accs: list[list[VReg]],
) -> None:
    """Emit physical-register-free grouped panel dot loop (4x main or 1x tail)."""
    label = f"dot_{pairs}x"
    num_rows = 2 if fc1 else 1
    p_skip = prog.isetp_u32_reg(
        prog.new_pred(f"p_{label}_skip"), CmpOp.GE, v_ktile, v_ktile_limit
    )
    prog.bra(f"{label}_done", pred=p_skip)

    # Recompute packed weight, scale, and SMEM cursors for this section of the panel.
    v_lane_sf_tile = (
        prog.shf_r_u32(prog.new_vreg(f"{label}_lsft"), v_lane, 3)
        if pairs == 4
        else prog.mov_imm(prog.new_vreg(f"{label}_lsft"), 0)
    )
    v_sf_tile = prog.iadd_reg(
        prog.new_vreg(f"{label}_sfti"), v_ktile, v_lane_sf_tile
    )
    v_w_off = prog.imad_imm(prog.new_vreg(f"{label}_woff0"), v_lane, pairs, VRZ)
    v_w_off = prog.imad_imm(prog.new_vreg(f"{label}_woff1"), v_ktile, 32, v_w_off)

    w_curs: list[VRegBundle] = []
    sf_curs: list[VRegBundle] = []
    for row in range(num_rows):
        v_w_cur = prog.new_bundle(2, align=2, name=f"{label}_wcur_{row}")
        prog.imad_wide_u32_imm(v_w_cur, v_w_off, 1, w_bases[row])
        v_sf_cur = prog.new_bundle(2, align=2, name=f"{label}_sfcur_{row}")
        prog.imad_wide_u32_imm(v_sf_cur, v_sf_tile, 512, sf_bases[row])
        w_curs.append(v_w_cur)
        sf_curs.append(v_sf_cur)

    v_smem_cur = prog.iadd_reg(
        prog.new_vreg(f"{label}_smem0"), v_ktile, v_panel_start, neg_b=True
    )
    prog.imad_imm(v_smem_cur, v_smem_cur, 128, VRZ)
    prog.imad_imm(v_smem_cur, v_lane, 4 * pairs, v_smem_cur)
    prog.lea_ur(v_smem_cur, v_smem_cur, u_smem, 0)

    v_sb = prog.shf_r_u32(
        prog.new_vreg(f"{label}_sb0"), v_lane, 1 if pairs == 4 else 3
    )
    v_sb = prog.lop3_and_imm(prog.new_vreg(f"{label}_sb1"), v_sb, 3)
    p_hi_h = prog.isetp_u32_imm(prog.new_pred(f"p_{label}_hih"), CmpOp.GE, v_sb, 2)
    v_sb_odd = prog.lop3_and_imm(prog.new_vreg(f"{label}_sb2"), v_sb, 1)
    p_hi_b = prog.isetp_u32_imm(
        prog.new_pred(f"p_{label}_hib"), CmpOp.NE, v_sb_odd, 0
    )

    prog.label(label)
    row_scales: list[VReg] = []
    row_weights: list[list[tuple[VReg, VReg]]] = []
    for row in range(num_rows):
        v_sc, w_pairs = _emit_grouped_weight_decode_vreg(
            prog,
            w_curs[row],
            sf_curs[row],
            u_desc,
            p_hi_h,
            p_hi_b,
            pairs=pairs,
            tag=f"{label}_r{row}",
        )
        row_scales.append(v_sc)
        row_weights.append(w_pairs)

    v_slot_smem = prog.mov_reg(prog.new_vreg(f"{label}_ssmem"), v_smem_cur)
    for slot in range(_MOE_TILE_ROWS):
        if slot:
            p_sd = prog.isetp_u32_imm(
                prog.new_pred(f"p_{label}_sd_{slot}"), CmpOp.LE, v_tile_count, slot
            )
            prog.bra(f"{label}_advance", pred=p_sd)
            prog.iadd_reg(v_slot_smem, v_slot_smem, v_smem_slot_stride)
        if pairs == 4:
            v_x_vec = prog.new_bundle(4, align=4, name=f"{label}_x4_{slot}")
            prog.lds_reg(v_x_vec, v_slot_smem, width=MemWidth.B128)
            x_regs: list[VReg] = list(v_x_vec)
            v_dots = [
                prog.mov_imm(prog.new_vreg(f"{label}_dot_{row}_{slot}"), 0)
                for row in range(num_rows)
            ]
            for pair in range(pairs):
                v_x0 = prog.prmt_imm(
                    prog.new_vreg(f"{label}_x0_{slot}_{pair}"),
                    x_regs[pair],
                    0x1044,
                    VRZ,
                )
                v_x1 = prog.prmt_imm(
                    prog.new_vreg(f"{label}_x1_{slot}_{pair}"),
                    x_regs[pair],
                    0x3244,
                    VRZ,
                )
                for row in range(num_rows):
                    v_w0, v_w1 = row_weights[row][pair]
                    prog.ffma(v_dots[row], v_x0, v_w0, v_dots[row])
                    prog.ffma(v_dots[row], v_x1, v_w1, v_dots[row])
            for row in range(num_rows):
                prog.ffma(
                    v_accs[row][slot], v_dots[row], row_scales[row], v_accs[row][slot]
                )
        else:
            v_x_word = prog.lds_reg(
                prog.new_vreg(f"{label}_x1_{slot}"), v_slot_smem, width=MemWidth.B32
            )
            assert isinstance(v_x_word, VReg)
            v_x0 = prog.prmt_imm(
                prog.new_vreg(f"{label}_x0_{slot}"), v_x_word, 0x1044, VRZ
            )
            v_x1 = prog.prmt_imm(
                prog.new_vreg(f"{label}_x1_{slot}"), v_x_word, 0x3244, VRZ
            )
            for row in range(num_rows):
                v_w0, v_w1 = row_weights[row][0]
                v_dot = prog.fmul(
                    prog.new_vreg(f"{label}_dot_{row}_{slot}"), v_x0, v_w0
                )
                prog.ffma(v_dot, v_x1, v_w1, v_dot)
                prog.ffma(
                    v_accs[row][slot], v_dot, row_scales[row], v_accs[row][slot]
                )

    prog.label(f"{label}_advance")
    for row in range(num_rows):
        prog.iadd64_imm(w_curs[row], w_curs[row], 32 * pairs)
        prog.iadd64_imm(sf_curs[row], sf_curs[row], 512 * pairs)
    prog.iadd_imm(v_smem_cur, v_smem_cur, 128 * pairs)
    prog.iadd_imm(v_ktile, v_ktile, pairs)
    p_cont = prog.isetp_u32_reg(
        prog.new_pred(f"p_{label}_cont"), CmpOp.LT, v_ktile, v_ktile_limit
    )
    prog.bra(label, pred=p_cont)
    prog.label(f"{label}_done")


def _build_moe_nvfp4_grouped_cubin(
    *, fc1: bool, activation: str = "gelu_tanh"
) -> AssembledCubin:
    """Assemble grouped SM120 NVFP4 MoE FC1 or FC2 cubin via ``VRegProgram``."""
    act = _normalize_moe_activation(activation)
    num_rows = 2 if fc1 else 1
    ptrs = ["p_in", "p_out", "p_tiles", "p_num_tiles", "p_w", "p_sf"]
    if fc1:
        ptrs += ["p_alpha", "p_gscale"]
    prog = VRegProgram(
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

    u_desc = prog.ensure_global_desc()
    v_tile_id = prog.s2r(prog.new_vreg("tile_id"), SpecialReg.CTAID_Y)
    p_num_tiles = prog.ldc_param("p_num_tiles", width=MemWidth.B64)
    assert isinstance(p_num_tiles, VRegBundle)
    v_num_tiles = prog.ldg_e(
        prog.new_vreg("num_tiles"), p_num_tiles, u_desc, width=MemWidth.B32
    )
    assert isinstance(v_num_tiles, VReg)
    p_oob_tile = prog.isetp_u32_reg(
        prog.new_pred("p_oob_tile"), CmpOp.GE, v_tile_id, v_num_tiles
    )
    prog.exit(pred=p_oob_tile)

    p_tiles = prog.ldc_param("p_tiles", width=MemWidth.B64)
    assert isinstance(p_tiles, VRegBundle)
    v_tile_ptr = prog.new_bundle(2, align=2, name="tile_ptr")
    prog.imad_wide_u32_imm(v_tile_ptr, v_tile_id, 4 * _MOE_TILE_WORDS, p_tiles)
    v_expert = prog.ldg_e(
        prog.new_vreg("expert"), v_tile_ptr, u_desc, width=MemWidth.B32
    )
    v_tile_count = prog.ldg_e(
        prog.new_vreg("tile_count"), v_tile_ptr, u_desc, width=MemWidth.B32, offset=4
    )
    v_div_magic = prog.ldc_param("slot_div_magic")
    assert (
        isinstance(v_expert, VReg)
        and isinstance(v_tile_count, VReg)
        and isinstance(v_div_magic, VReg)
    )
    p_div_zero = prog.isetp_u32_imm(
        prog.new_pred("p_div_zero"), CmpOp.EQ, v_div_magic, 0
    )

    # Pre-initialize per-slot metadata & accumulators so every path strictly dominates uses.
    v_slots = [
        prog.mov_imm(prog.new_vreg(f"slot_{s}"), 0) for s in range(_MOE_TILE_ROWS)
    ]
    v_in_rows = (
        [prog.mov_imm(prog.new_vreg(f"in_row_{s}"), 0) for s in range(_MOE_TILE_ROWS)]
        if fc1
        else v_slots
    )
    v_accs: list[list[VReg]] = [
        [
            prog.mov_imm(prog.new_vreg(f"acc_r{r}_s{s}"), 0)
            for s in range(_MOE_TILE_ROWS)
        ]
        for r in range(num_rows)
    ]
    for slot in range(_MOE_TILE_ROWS):
        p_s_done = prog.isetp_u32_imm(
            prog.new_pred(f"p_slot_done_{slot}"), CmpOp.LE, v_tile_count, slot
        )
        prog.bra("slots_loaded", pred=p_s_done)
        prog.ldg_e(
            v_slots[slot],
            v_tile_ptr,
            u_desc,
            width=MemWidth.B32,
            offset=8 + 4 * slot,
        )
        if fc1:
            v_prod = prog.new_bundle(2, align=2, name=f"slot_prod_{slot}")
            prog.imad_wide_u32_reg(v_prod, v_slots[slot], v_div_magic, VRZ)
            prog.mov_reg(v_in_rows[slot], v_prod[1])
            prog.mov_reg(v_in_rows[slot], v_slots[slot], pred=p_div_zero)
    prog.label("slots_loaded")

    u_smem = prog.ensure_smem_base()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane"), v_tid, 31)
    v_ctax = prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X)
    v_warp = prog.shf_r_u32(prog.new_vreg("warp"), v_tid, 5)
    v_out_row = prog.imad_imm(
        prog.new_vreg("out_row"), v_ctax, MOE_SASS_WARPS_PER_CTA, v_warp
    )
    v_in_dim = prog.ldc_param("in_dim")
    v_out_dim = prog.ldc_param("out_dim")
    assert isinstance(v_in_dim, VReg) and isinstance(v_out_dim, VReg)

    # Each warp owns a row, and supported dimensions have whole CTAs of rows.
    v_w_row_bytes = prog.shf_r_u32(prog.new_vreg("w_row_bytes"), v_in_dim, 1)
    v_num_ktiles = prog.shf_r_u32(prog.new_vreg("num_ktiles"), v_in_dim, 6)
    v_expert_rows = prog.imad_imm(
        prog.new_vreg("expert_rows"), v_out_dim, num_rows, VRZ
    )
    p_w = prog.ldc_param("p_w", width=MemWidth.B64)
    p_sf = prog.ldc_param("p_sf", width=MemWidth.B64)
    v_sf_stride = prog.ldc_param("sf_expert_stride")
    assert (
        isinstance(p_w, VRegBundle)
        and isinstance(p_sf, VRegBundle)
        and isinstance(v_sf_stride, VReg)
    )
    v_sf_exp_base = prog.new_bundle(2, align=2, name="sf_exp_base")
    prog.imad_wide_u32_reg(v_sf_exp_base, v_expert, v_sf_stride, p_sf)

    w_bases: list[VRegBundle] = []
    sf_bases: list[VRegBundle] = []
    for row in range(num_rows):
        v_row_in_exp = prog.iadd_reg(
            prog.new_vreg(f"row_exp_{row}"), v_out_row, v_out_dim if row else VRZ
        )
        v_global_row = prog.imad_reg(
            prog.new_vreg(f"global_row_{row}"), v_expert, v_expert_rows, v_row_in_exp
        )
        v_w_base = prog.new_bundle(2, align=2, name=f"w_base_{row}")
        prog.imad_wide_u32_reg(v_w_base, v_global_row, v_w_row_bytes, p_w)
        v_sf_off = _emit_cutlass_sf_row_offset_vreg(
            prog, v_row_in_exp, v_num_ktiles, f"grp_r{row}"
        )
        v_sf_base = prog.new_bundle(2, align=2, name=f"sf_base_{row}")
        prog.imad_wide_u32_imm(v_sf_base, v_sf_off, 1, v_sf_exp_base)
        w_bases.append(v_w_base)
        sf_bases.append(v_sf_base)

    v_panel_k = prog.mov_imm(prog.new_vreg("panel_k"), _MOE_PANEL_K)
    p_in_lt = prog.isetp_u32_reg(
        prog.new_pred("p_in_lt"), CmpOp.LT, v_in_dim, v_panel_k
    )
    prog.mov_reg(v_panel_k, v_in_dim, pred=p_in_lt)
    v_smem_slot_stride = prog.imad_imm(
        prog.new_vreg("smem_slot_stride"), v_panel_k, 2, VRZ
    )
    v_panel_start = prog.mov_imm(prog.new_vreg("panel_start"), 0)

    prog.label("panel")
    v_panel_end = prog.iadd_imm(
        prog.new_vreg("panel_end"), v_panel_start, _MOE_PANEL_K // 64
    )
    p_clamp = prog.isetp_u32_reg(
        prog.new_pred("p_clamp"), CmpOp.GT, v_panel_end, v_num_ktiles
    )
    prog.mov_reg(v_panel_end, v_num_ktiles, pred=p_clamp)

    v_panel_ktiles = prog.iadd_reg(
        prog.new_vreg("panel_ktiles"), v_panel_end, v_panel_start, neg_b=True
    )
    v_panel_bytes = prog.imad_imm(
        prog.new_vreg("panel_bytes"), v_panel_ktiles, 128, VRZ
    )
    v_tid_off = prog.imad_imm(prog.new_vreg("tid_off"), v_tid, 16, VRZ)
    p_in = prog.ldc_param("p_in", width=MemWidth.B64)
    assert isinstance(p_in, VRegBundle)
    v_in_row_bytes = prog.imad_imm(prog.new_vreg("in_row_bytes"), v_in_dim, 2, VRZ)
    v_in_col_off = prog.imad_imm(
        prog.new_vreg("in_col_off"), v_panel_start, 128, v_tid_off
    )
    v_smem_dst = prog.lea_ur(prog.new_vreg("smem_dst"), v_tid_off, u_smem, 0)

    prog.bssy("panel_copy_reconv")
    p_cp_skip = prog.isetp_u32_reg(
        prog.new_pred("p_cp_skip"), CmpOp.GE, v_tid_off, v_panel_bytes
    )
    prog.bra("panel_copy_done", pred=p_cp_skip)
    for slot in range(_MOE_TILE_ROWS):
        p_cp_slot = prog.isetp_u32_imm(
            prog.new_pred(f"p_cp_slot_{slot}"), CmpOp.LE, v_tile_count, slot
        )
        prog.bra("panel_copy_done", pred=p_cp_slot)
        v_in_addr = prog.new_bundle(2, align=2, name=f"cp_in_addr_{slot}")
        prog.imad_wide_u32_reg(v_in_addr, v_in_rows[slot], v_in_row_bytes, p_in)
        prog.imad_wide_u32_imm(v_in_addr, v_in_col_off, 1, v_in_addr)
        v_ld4 = prog.new_bundle(4, align=4, name=f"cp_ld4_{slot}")
        prog.ldg_e(v_ld4, v_in_addr, u_desc, width=MemWidth.B128)
        prog.sts_reg(v_smem_dst, v_ld4, width=MemWidth.B128)
        if slot + 1 < _MOE_TILE_ROWS:
            prog.iadd_reg(v_smem_dst, v_smem_dst, v_smem_slot_stride)
    prog.label("panel_copy_done")
    prog.bsync()
    prog.label("panel_copy_reconv")
    prog.bar_sync(0)

    v_ktile = prog.mov_reg(prog.new_vreg("ktile"), v_panel_start)
    v_ktile_limit = prog.lop3_and_imm(
        prog.new_vreg("ktile_limit"), v_panel_end, 0xFFFFFFFC
    )
    _emit_grouped_panel_dot_vreg(
        prog,
        fc1=fc1,
        pairs=4,
        u_desc=u_desc,
        u_smem=u_smem,
        v_lane=v_lane,
        v_tile_count=v_tile_count,
        v_smem_slot_stride=v_smem_slot_stride,
        v_panel_start=v_panel_start,
        v_ktile=v_ktile,
        v_ktile_limit=v_ktile_limit,
        w_bases=w_bases,
        sf_bases=sf_bases,
        v_accs=v_accs,
    )
    prog.mov_reg(v_ktile_limit, v_panel_end)
    _emit_grouped_panel_dot_vreg(
        prog,
        fc1=fc1,
        pairs=1,
        u_desc=u_desc,
        u_smem=u_smem,
        v_lane=v_lane,
        v_tile_count=v_tile_count,
        v_smem_slot_stride=v_smem_slot_stride,
        v_panel_start=v_panel_start,
        v_ktile=v_ktile,
        v_ktile_limit=v_ktile_limit,
        w_bases=w_bases,
        sf_bases=sf_bases,
        v_accs=v_accs,
    )
    p_all_done = prog.isetp_u32_reg(
        prog.new_pred("p_all_done"), CmpOp.GE, v_panel_end, v_num_ktiles
    )
    prog.bra("epilogue", pred=p_all_done)
    prog.bar_sync(0)
    prog.mov_reg(v_panel_start, v_panel_end)
    prog.bra("panel")

    prog.label("epilogue")
    p_out = prog.ldc_param("p_out", width=MemWidth.B64)
    assert isinstance(p_out, VRegBundle)
    v_eff_scale: VReg | None = None
    if fc1:
        p_alpha = prog.ldc_param("p_alpha", width=MemWidth.B64)
        p_gscale = prog.ldc_param("p_gscale", width=MemWidth.B64)
        assert isinstance(p_alpha, VRegBundle) and isinstance(p_gscale, VRegBundle)
        v_alpha_addr = prog.new_bundle(2, align=2, name="alpha_addr")
        v_gs_addr = prog.new_bundle(2, align=2, name="gs_addr")
        prog.imad_wide_u32_imm(v_alpha_addr, v_expert, 4, p_alpha)
        prog.imad_wide_u32_imm(v_gs_addr, v_expert, 4, p_gscale)
        v_alpha = prog.ldg_e(
            prog.new_vreg("alpha"), v_alpha_addr, u_desc, width=MemWidth.B32
        )
        v_gscale = prog.ldg_e(
            prog.new_vreg("gscale"), v_gs_addr, u_desc, width=MemWidth.B32
        )
        assert isinstance(v_alpha, VReg) and isinstance(v_gscale, VReg)
        v_eff_scale = prog.fmul(prog.new_vreg("eff_scale"), v_alpha, v_gscale)

    p_lane0 = prog.isetp_u32_imm(prog.new_pred("p_lane0"), CmpOp.EQ, v_lane, 0)
    for slot in range(_MOE_TILE_ROWS):
        p_ep_done = prog.isetp_u32_imm(
            prog.new_pred(f"p_ep_done_{slot}"), CmpOp.LE, v_tile_count, slot
        )
        prog.exit(pred=p_ep_done)
        v_up = stage_warp_reduce_sum(prog, v_accs[0][slot])
        if fc1:
            assert v_eff_scale is not None
            v_gate = stage_warp_reduce_sum(prog, v_accs[1][slot])
            v_up_s = prog.fmul(prog.new_vreg(f"up_s_{slot}"), v_up, v_eff_scale)
            v_gate_s = prog.fmul(
                prog.new_vreg(f"gate_s_{slot}"), v_gate, v_eff_scale
            )
            v_act_out = _emit_gated_activation_vreg(
                prog, v_gate_s, v_up_s, act, f"grp_s{slot}"
            )
            v_store_val = prog.f2fp_bf16_pack(
                prog.new_vreg(f"bf16_{slot}"), VRZ, v_act_out
            )
        else:
            v_store_val = v_up
        v_out_idx = prog.imad_reg(
            prog.new_vreg(f"out_idx_{slot}"), v_slots[slot], v_out_dim, v_out_row
        )
        v_out_addr = prog.new_bundle(2, align=2, name=f"out_addr_{slot}")
        prog.imad_wide_u32_imm(v_out_addr, v_out_idx, 2 if fc1 else 4, p_out)
        prog.stg_e(
            v_out_addr,
            v_store_val,
            u_desc,
            width=MemWidth.U16 if fc1 else MemWidth.B32,
            pred=p_lane0,
        )
    prog.exit()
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
    """Read only current local slots and reduce them in ascending top-k order.

    Built via ``sm120_vreg_ir.VRegProgram`` (zero hardcoded physical registers).
    """
    prog = VRegProgram(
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
    u_desc = prog.ensure_global_desc()

    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_ctax = prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X)
    v_m_idx = prog.s2r(prog.new_vreg("m_idx"), SpecialReg.CTAID_Y)
    v_h_idx = prog.imad_imm(prog.new_vreg("h_idx"), v_ctax, 128, v_tid)

    v_h = prog.ldc_param("h")
    assert isinstance(v_h, VReg)
    p_oob = prog.isetp_u32_reg(prog.new_pred("p_oob"), CmpOp.GE, v_h_idx, v_h)
    prog.exit(pred=p_oob)

    v_topk = prog.ldc_param("topk")
    v_ep_start = prog.ldc_param("ep_start")
    v_num_experts = prog.ldc_param("num_experts")
    assert (
        isinstance(v_topk, VReg)
        and isinstance(v_ep_start, VReg)
        and isinstance(v_num_experts, VReg)
    )
    v_slot = prog.imad_reg(prog.new_vreg("slot"), v_m_idx, v_topk, VRZ)

    p_ids = prog.ldc_param("p_ids", width=MemWidth.B64)
    p_weights = prog.ldc_param("p_weights", width=MemWidth.B64)
    p_slots = prog.ldc_param("p_slots", width=MemWidth.B64)
    p_alpha = prog.ldc_param("p_alpha", width=MemWidth.B64)
    p_gscale = prog.ldc_param("p_gscale", width=MemWidth.B64)
    p_out = prog.ldc_param("p_out", width=MemWidth.B64)
    assert (
        isinstance(p_ids, VRegBundle)
        and isinstance(p_weights, VRegBundle)
        and isinstance(p_slots, VRegBundle)
        and isinstance(p_alpha, VRegBundle)
        and isinstance(p_gscale, VRegBundle)
        and isinstance(p_out, VRegBundle)
    )

    v_k = prog.mov_imm(prog.new_vreg("k"), 0)
    v_acc = prog.mov_imm(prog.new_vreg("acc"), 0)

    prog.label("combine_slot")
    v_id_addr = prog.new_bundle(2, align=2, name="id_addr")
    prog.imad_wide_u32_imm(v_id_addr, v_slot, 4, p_ids)
    v_eid = prog.ldg_e(prog.new_vreg("eid"), v_id_addr, u_desc, width=MemWidth.B32)
    assert isinstance(v_eid, VReg)
    v_local = prog.iadd_reg(prog.new_vreg("local_e"), v_eid, v_ep_start, neg_b=True)
    p_rem = prog.isetp_u32_reg(
        prog.new_pred("p_rem"), CmpOp.GE, v_local, v_num_experts
    )
    prog.bra("combine_next", pred=p_rem)

    v_alpha_addr = prog.new_bundle(2, align=2, name="alpha_addr")
    v_gs_addr = prog.new_bundle(2, align=2, name="gs_addr")
    prog.imad_wide_u32_imm(v_alpha_addr, v_local, 4, p_alpha)
    prog.imad_wide_u32_imm(v_gs_addr, v_local, 4, p_gscale)
    v_alpha = prog.ldg_e(
        prog.new_vreg("alpha"), v_alpha_addr, u_desc, width=MemWidth.B32
    )
    v_gs = prog.ldg_e(prog.new_vreg("gs"), v_gs_addr, u_desc, width=MemWidth.B32)

    v_w_addr = prog.new_bundle(2, align=2, name="w_addr")
    prog.imad_wide_u32_imm(v_w_addr, v_slot, 4, p_weights)
    v_sl_idx = prog.imad_reg(prog.new_vreg("sl_idx"), v_slot, v_h, v_h_idx)
    v_sl_addr = prog.new_bundle(2, align=2, name="sl_addr")
    prog.imad_wide_u32_imm(v_sl_addr, v_sl_idx, 4, p_slots)
    v_weight = prog.ldg_e(
        prog.new_vreg("weight"), v_w_addr, u_desc, width=MemWidth.B32
    )
    v_val = prog.ldg_e(prog.new_vreg("val"), v_sl_addr, u_desc, width=MemWidth.B32)
    assert (
        isinstance(v_alpha, VReg)
        and isinstance(v_gs, VReg)
        and isinstance(v_weight, VReg)
        and isinstance(v_val, VReg)
    )

    v_sc = prog.fmul(prog.new_vreg("sc0"), v_alpha, v_gs)
    v_sc = prog.fmul(prog.new_vreg("sc1"), v_sc, v_weight)
    prog.ffma(v_acc, v_val, v_sc, v_acc)

    prog.label("combine_next")
    prog.iadd_imm(v_k, v_k, 1)
    prog.iadd_imm(v_slot, v_slot, 1)
    p_cont = prog.isetp_u32_reg(prog.new_pred("p_cont"), CmpOp.LT, v_k, v_topk)
    prog.bra("combine_slot", pred=p_cont)

    v_out_idx = prog.imad_reg(prog.new_vreg("out_idx"), v_m_idx, v_h, v_h_idx)
    v_out_addr = prog.new_bundle(2, align=2, name="out_addr")
    prog.imad_wide_u32_imm(v_out_addr, v_out_idx, 2, p_out)
    v_bf16 = prog.f2fp_bf16_pack(prog.new_vreg("out_bf16"), VRZ, v_acc)
    prog.stg_e(v_out_addr, v_bf16, u_desc, width=MemWidth.U16)
    prog.exit()
    return prog.assemble()


def build_vreg_moe_codec_fc1_cubin(
    weight_codec: CodecExpr,
    *,
    activation: str = "gelu_tanh",
    name: str | None = None,
    skip_fwht: bool = False,
    max_regs: int = 252,
) -> AssembledCubin:
    """Compile an arbitrary ``CodecExpr`` MoE FC1 (up + gate + gated activation) cubin via ``VRegProgram``.

    Hooks ``sm120_vreg_ir.lower_codec_micro_ir_to_vreg`` directly inside the inner
    64-element block loop for both ``up`` (rows ``0..I-1``) and ``gate``
    (rows ``I..2*I-1``) of each local expert, supporting any compositional
    ``CodecExpr`` (NVFP4, MXFP8, INT4/INT6/INT8, LUT16, BlockSplitSum, RadFWHT64,
    ResidualCode, etc.) without hand-coded physical registers.

    Launch geometry:
      - ``block = (128, 1, 1)`` (4 warps/CTA; 1 warp per output intermediate index ``i_idx``)
      - ``grid = ((I + 3) // 4, topk, M)``

    Args:
        weight_codec: ``CodecExpr`` describing the packed MoE expert weights.
        activation: Gated activation in ``("gelu_tanh", "silu", "relu2")``.
        name: Optional explicit kernel name; defaults to a deterministic
            content-hashed ``sass_vreg_moe_codec_fc1_<act>_<hash>``.
        skip_fwht: When True, skip the inverse FWHT-64 transform on weights.
        max_regs: Maximum physical GPR budget for linear-scan allocation.

    Returns:
        Assembled SM120 ELF64 cubin.
    """
    act = _normalize_moe_activation(activation)
    micro = lower_codec_expr(weight_codec, direction="decode", skip_fwht=skip_fwht)
    if name is None:
        sig = f"{weight_codec!r}|{act}|{int(skip_fwht)}"
        digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
        name = f"sass_vreg_moe_codec_fc1_{_ACT_KERNEL_SUFFIX[act]}_{digest}"

    params: list[KernelParam] = [
        KernelParam("p_x", "u64"),
        KernelParam("p_topk_ids", "u64"),
    ]
    for spec in micro.inputs:
        if spec.is_scalar:
            params.append(KernelParam(f"w13_{spec.name}", "u32"))
        else:
            params.append(KernelParam(f"p_w13_{spec.name}", "u64"))
    params.extend(
        [
            KernelParam("p_inter", "u64"),
            KernelParam("h_blocks", "u32"),
            KernelParam("i_dim", "u32"),
            KernelParam("topk", "u32"),
            KernelParam("ep_start", "u32"),
            KernelParam("num_local_experts", "u32"),
        ]
    )

    prog = VRegProgram(
        name=name,
        params=params,
        user_smem_bytes=0,
        required_block_dim=(VREG_THREADS_PER_CTA, 1, 1),
        max_regs=max_regs,
    )

    u_desc = prog.ensure_global_desc()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_warp = prog.shf_r_u32(prog.new_vreg("warp_id"), v_tid, 5)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane"), v_tid, 0x1F)
    v_ctax = prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X)
    v_kslot = prog.s2r(prog.new_vreg("k_slot"), SpecialReg.CTAID_Y)
    v_m_idx = prog.s2r(prog.new_vreg("m_idx"), SpecialReg.CTAID_Z)

    v_h_blocks = prog.ldc_param("h_blocks")
    v_i_dim = prog.ldc_param("i_dim")
    v_topk = prog.ldc_param("topk")
    v_ep_start = prog.ldc_param("ep_start")
    v_num_local = prog.ldc_param("num_local_experts")
    assert (
        isinstance(v_h_blocks, VReg)
        and isinstance(v_i_dim, VReg)
        and isinstance(v_topk, VReg)
        and isinstance(v_ep_start, VReg)
        and isinstance(v_num_local, VReg)
    )

    v_i_idx = prog.imad_imm(prog.new_vreg("i_idx"), v_ctax, 4, v_warp)
    p_oob_i = prog.isetp_u32_reg(prog.new_pred("p_oob_i"), CmpOp.GE, v_i_idx, v_i_dim)
    prog.exit(pred=p_oob_i)
    p_zero_k = prog.isetp_u32_imm(prog.new_pred("p_zero_k"), CmpOp.EQ, v_h_blocks, 0)
    prog.exit(pred=p_zero_k)

    # EP filter
    v_slot = prog.imad_reg(prog.new_vreg("slot"), v_m_idx, v_topk, v_kslot)
    p_topk_ids = prog.ldc_param("p_topk_ids", width=MemWidth.B64)
    assert isinstance(p_topk_ids, VRegBundle)
    v_id_addr = prog.new_bundle(2, align=2, name="id_addr")
    prog.imad_wide_u32_imm(v_id_addr, v_slot, 4, p_topk_ids)
    v_global_e = prog.ldg_e(
        prog.new_vreg("global_e"), v_id_addr, u_desc, width=MemWidth.B32
    )
    assert isinstance(v_global_e, VReg)
    v_local_e = prog.iadd_reg(
        prog.new_vreg("local_e"), v_global_e, v_ep_start, neg_b=True
    )
    p_rem = prog.isetp_u32_reg(
        prog.new_pred("p_rem"), CmpOp.GE, v_local_e, v_num_local
    )
    prog.exit(pred=p_rem)

    # FP32 X[m_idx, :] row pointer (h_blocks * 256 bytes per row)
    p_x = prog.ldc_param("p_x", width=MemWidth.B64)
    assert isinstance(p_x, VRegBundle)
    v_x_stride = prog.imad_imm(prog.new_vreg("x_stride"), v_h_blocks, 256, VRZ)
    p_x_row = prog.new_bundle(2, align=2, name="p_x_row")
    prog.imad_wide_u32_reg(p_x_row, v_m_idx, v_x_stride, p_x)
    v_x_off = prog.imad_imm(prog.new_vreg("x_off"), v_lane, 8, VRZ)

    buf_ptrs: dict[str, VRegBundle] = {}
    scalars: dict[str, VReg] = {}
    for spec in micro.inputs:
        if spec.is_scalar:
            sv = prog.ldc_param(
                f"w13_{spec.name}", width=MemWidth.B32, name=f"w13_{spec.name}"
            )
            assert isinstance(sv, VReg)
            scalars[spec.name] = sv
        else:
            pv = prog.ldc_param(
                f"p_w13_{spec.name}", width=MemWidth.B64, name=f"p_w13_{spec.name}"
            )
            assert isinstance(pv, VRegBundle)
            buf_ptrs[spec.name] = pv

    # Block indices for expert up (row = local_e * 2*I + i_idx) and gate (+ I)
    v_two_i = prog.imad_imm(prog.new_vreg("two_i"), v_i_dim, 2, VRZ)
    v_up_row = prog.imad_reg(prog.new_vreg("up_row"), v_local_e, v_two_i, v_i_idx)
    v_gate_row = prog.iadd_reg(prog.new_vreg("gate_row"), v_up_row, v_i_dim)
    v_blk_up = prog.imad_reg(prog.new_vreg("blk_up"), v_up_row, v_h_blocks, VRZ)
    v_blk_gate = prog.imad_reg(prog.new_vreg("blk_gate"), v_gate_row, v_h_blocks, VRZ)

    v_kb = prog.mov_imm(prog.new_vreg("kb"), 0)
    v_acc_up = prog.mov_imm(prog.new_vreg("acc_up"), 0)
    v_acc_gate = prog.mov_imm(prog.new_vreg("acc_gate"), 0)

    lbl_loop = prog.fresh_label("moe_codec_k")
    prog.label(lbl_loop)

    v_x_addr = prog.new_bundle(2, align=2, name="x_addr")
    prog.imad_wide_u32_imm(v_x_addr, v_x_off, 1, p_x_row)
    v_x_pair = prog.ldg_e(
        prog.new_bundle(2, align=2, name="x_pair"),
        v_x_addr,
        u_desc,
        width=MemWidth.B64,
    )
    assert isinstance(v_x_pair, VRegBundle)

    wu_a, wu_b = lower_codec_micro_ir_to_vreg(
        prog,
        micro,
        buf_ptrs,
        v_lane,
        v_blk_idx=v_blk_up,
        v_k_blk=v_kb,
        scalars=scalars,
    )
    prog.ffma(v_acc_up, v_x_pair[0], wu_a, v_acc_up)
    prog.ffma(v_acc_up, v_x_pair[1], wu_b, v_acc_up)

    wg_a, wg_b = lower_codec_micro_ir_to_vreg(
        prog,
        micro,
        buf_ptrs,
        v_lane,
        v_blk_idx=v_blk_gate,
        v_k_blk=v_kb,
        scalars=scalars,
    )
    prog.ffma(v_acc_gate, v_x_pair[0], wg_a, v_acc_gate)
    prog.ffma(v_acc_gate, v_x_pair[1], wg_b, v_acc_gate)

    prog.iadd_imm(v_x_off, v_x_off, 256)
    prog.iadd_imm(v_blk_up, v_blk_up, 1)
    prog.iadd_imm(v_blk_gate, v_blk_gate, 1)
    prog.iadd_imm(v_kb, v_kb, 1)
    p_cont = prog.isetp_u32_reg(prog.new_pred("p_k_cont"), CmpOp.LT, v_kb, v_h_blocks)
    prog.bra(lbl_loop, pred=p_cont)

    v_up_tot = stage_warp_reduce_sum(prog, v_acc_up)
    v_gate_tot = stage_warp_reduce_sum(prog, v_acc_gate)
    v_out_val = _emit_gated_activation_vreg(prog, v_gate_tot, v_up_tot, act, "codec")

    p_inter = prog.ldc_param("p_inter", width=MemWidth.B64)
    assert isinstance(p_inter, VRegBundle)
    v_out_idx = prog.imad_reg(prog.new_vreg("out_idx"), v_slot, v_i_dim, v_i_idx)
    v_out_addr = prog.new_bundle(2, align=2, name="out_addr")
    prog.imad_wide_u32_imm(v_out_addr, v_out_idx, 4, p_inter)
    p_l0 = prog.isetp_u32_imm(prog.new_pred("p_l0"), CmpOp.EQ, v_lane, 0)
    prog.stg_e(v_out_addr, v_out_val, u_desc, width=MemWidth.B32, pred=p_l0)
    prog.exit()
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
    "build_vreg_moe_codec_fc1_cubin",
    "moe_nvfp4_grouped_geglu_bf16",
    "moe_nvfp4_weights_supported",
    "moe_route_bucket_reference",
    "moe_sass_smem_bytes",
    "preload_moe_nvfp4_kernels",
    "run_moe_nvfp4_compiled_plan",
    "solve_moe_nvfp4_dispatch_thresholds",
]
