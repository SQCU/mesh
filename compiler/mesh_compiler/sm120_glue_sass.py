# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage 3 SM120 Virtual-Register-Allocated SASS Glue & Spin-Poll P2P Fusions.

All kernels in this module are built exclusively via ``sm120_vreg_ir.VRegProgram``
(zero manual physical register numbering): exact fixed-point CFG liveness and the
alignment-aware linear-scan allocator assign all physical GPRs, aligned 64b/128b
bundles, predicates, and uniform registers automatically.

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

from .hardware_model import NodeArch, RTX_5090_NODE, get_node_arch
from .sm120_assembler import AssembledCubin, KernelParam
from .sm120_isa import CmpOp, MemWidth, SpecialReg
from .sm120_vreg_ir import (
    VRZ,
    VReg,
    VRegBundle,
    VRegProgram,
    compose_vreg_row_pipeline,
    stage_cta_reduce_sum_to_inv_rms,
    stage_load_bf16x8,
    stage_p2p_spin_wait,
    stage_store_bf16x8,
)

_F32_ONE_BITS = 0x3F800000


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


# ---- Reusable VRegProgram Glue Helpers (Zero Hardcoded Physical Regs) ----


def _emit_common_glue_prologue(prog: VRegProgram) -> tuple[VReg, VReg, VReg]:
    """Initialize descriptor & SMEM base, returning ``(v_tid, v_ctaid, v_h_bytes)``."""
    prog.ensure_global_desc()
    prog.ensure_smem_base()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_ctaid = prog.s2r(prog.new_vreg("ctaid"), SpecialReg.CTAID_X)
    v_h_dim = prog.ldc_param("h_dim")
    assert isinstance(v_h_dim, VReg)
    v_h_bytes = prog.imad_imm(prog.new_vreg("h_bytes"), v_h_dim, 2, VRZ)
    return v_tid, v_ctaid, v_h_bytes


def _emit_row_ptr(
    prog: VRegProgram,
    param_name: str,
    v_ctaid: VReg,
    v_h_bytes: VReg,
    *,
    v_slot: VReg | None = None,
    v_slot_stride: VReg | None = None,
) -> VRegBundle:
    """Load 64-bit base pointer param and offset by optional ping-pong slot + CTA row."""
    p_base = prog.ldc_param(param_name, width=MemWidth.B64)
    assert isinstance(p_base, VRegBundle)
    if v_slot is not None and v_slot_stride is not None:
        prog.imad_wide_u32_reg(p_base, v_slot, v_slot_stride, p_base)
    prog.imad_wide_u32_reg(p_base, v_ctaid, v_h_bytes, p_base)
    return p_base


def _emit_reduce_to_inv_rms(
    prog: VRegProgram,
    v_sum_sq: VReg,
    v_tid: VReg,
) -> VReg:
    """Load ``inv_h_bits`` / ``eps_bits`` on-demand and reduce across 4 warps -> ``inv_rms``."""
    v_inv_h = prog.ldc_param("inv_h_bits")
    v_eps = prog.ldc_param("eps_bits")
    assert isinstance(v_inv_h, VReg) and isinstance(v_eps, VReg)
    return stage_cta_reduce_sum_to_inv_rms(
        prog, v_sum_sq, v_inv_h, v_eps, v_tid, smem_off=0, safe_rsqrt=True
    )


def _emit_load_layer_scalar(prog: VRegProgram) -> VReg:
    """Load FP32 ``layer_scalar`` supporting ``has_scalar=0`` (1.0f), BF16, or FP32."""
    u_desc = prog.ensure_global_desc()
    v_scalar = prog.new_vreg("layer_scalar")
    v_has_sc = prog.ldc_param("has_scalar")
    assert isinstance(v_has_sc, VReg)

    lbl_ptr = prog.fresh_label("load_scalar_ptr")
    lbl_f32 = prog.fresh_label("load_scalar_f32")
    lbl_done = prog.fresh_label("load_scalar_done")

    p_has_sc = prog.isetp_u32_imm(prog.new_pred("p_has_sc"), CmpOp.NE, v_has_sc, 0)
    prog.bra(lbl_ptr, pred=p_has_sc)
    prog.mov_imm(v_scalar, _F32_ONE_BITS)
    prog.bra(lbl_done)

    prog.label(lbl_ptr)
    p_sc = prog.ldc_param("p_scalar", width=MemWidth.B64)
    assert isinstance(p_sc, VRegBundle)
    v_is_bf16 = prog.ldc_param("scalar_is_bf16")
    assert isinstance(v_is_bf16, VReg)
    p_is_f32 = prog.isetp_u32_imm(prog.new_pred("p_sc_f32"), CmpOp.EQ, v_is_bf16, 0)
    prog.bra(lbl_f32, pred=p_is_f32)
    v_raw16 = prog.new_vreg("sc_bf16")
    prog.ldg_e(v_raw16, p_sc, u_desc, width=MemWidth.U16)
    prog.prmt_imm(v_scalar, v_raw16, 0x1044, VRZ)
    prog.bra(lbl_done)

    prog.label(lbl_f32)
    prog.ldg_e(v_scalar, p_sc, u_desc, width=MemWidth.B32)
    prog.label(lbl_done)
    return v_scalar


def _emit_smem_load_bf16x8(
    prog: VRegProgram,
    v_off: VReg,
    *,
    extra_reg_off: VReg | None = None,
    imm_off: int = 64,
    name: str = "sm_ld",
) -> VRegBundle:
    """Load 128-bit BF16x8 vector from dynamic SMEM at ``u_smem + v_off [+ extra] + imm_off``."""
    u_smem = prog.ensure_smem_base()
    v_sptr = prog.lea_ur(prog.new_vreg(f"{name}_ptr"), v_off, u_smem, 0)
    if extra_reg_off is not None:
        prog.iadd_reg(v_sptr, v_sptr, extra_reg_off)
    v_vec4 = prog.new_bundle(4, align=4, name=name)
    prog.lds_reg(v_vec4, v_sptr, width=MemWidth.B128, offset=imm_off)
    return v_vec4


def _emit_smem_store_bf16x8(
    prog: VRegProgram,
    v_off: VReg,
    v_vec4: VRegBundle,
    *,
    extra_reg_off: VReg | None = None,
    imm_off: int = 64,
) -> None:
    """Store 128-bit BF16x8 vector to dynamic SMEM at ``u_smem + v_off [+ extra] + imm_off``."""
    u_smem = prog.ensure_smem_base()
    v_sptr = prog.lea_ur(prog.new_vreg("sm_st_ptr"), v_off, u_smem, 0)
    if extra_reg_off is not None:
        prog.iadd_reg(v_sptr, v_sptr, extra_reg_off)
    prog.sts_reg(v_sptr, v_vec4, width=MemWidth.B128, offset=imm_off)


def _emit_post_ffn_y_pass(
    prog: VRegProgram,
    v_tid: VReg,
    v_ctaid: VReg,
    v_h_bytes: VReg,
    v_inv_rms_post: VReg,
    v_scalar: VReg,
    *,
    tag: str,
) -> VReg:
    """Pass: ``y = BF16((s * inv_rms_post * w_post + res) * scalar)`` -> ``out_res`` & SMEM."""
    v_sum_sq_next = prog.mov_imm(prog.new_vreg(f"{tag}_sum_sq"), 0)
    p_w_post = prog.ldc_param("p_w_post", width=MemWidth.B64)
    assert isinstance(p_w_post, VRegBundle)
    p_res_row = _emit_row_ptr(prog, "p_res", v_ctaid, v_h_bytes)
    p_out_res_row = _emit_row_ptr(prog, "p_out_res", v_ctaid, v_h_bytes)

    v_off = prog.imad_imm(prog.new_vreg(f"{tag}_off"), v_tid, 16, VRZ)
    lbl_reconv = prog.fresh_label(f"{tag}_reconv")
    lbl_done = prog.fresh_label(f"{tag}_done")
    lbl_loop = prog.fresh_label(f"{tag}_loop")

    prog.bssy(lbl_reconv)
    p_skip = prog.isetp_u32_reg(prog.new_pred(f"p_{tag}_skip"), CmpOp.GE, v_off, v_h_bytes)
    prog.bra(lbl_done, pred=p_skip)

    prog.label(lbl_loop)
    v_s4 = _emit_smem_load_bf16x8(prog, v_off, imm_off=64, name=f"{tag}_s")
    v_w4 = stage_load_bf16x8(prog, p_w_post, v_off)
    v_r4 = stage_load_bf16x8(prog, p_res_row, v_off)
    v_y4 = prog.new_bundle(4, align=4, name=f"{tag}_y")

    for k in range(4):
        s0 = prog.prmt_imm(prog.new_vreg(), v_s4[k], 0x1044, VRZ)
        s1 = prog.prmt_imm(prog.new_vreg(), v_s4[k], 0x3244, VRZ)
        w0 = prog.prmt_imm(prog.new_vreg(), v_w4[k], 0x1044, VRZ)
        w1 = prog.prmt_imm(prog.new_vreg(), v_w4[k], 0x3244, VRZ)
        r0 = prog.prmt_imm(prog.new_vreg(), v_r4[k], 0x1044, VRZ)
        r1 = prog.prmt_imm(prog.new_vreg(), v_r4[k], 0x3244, VRZ)
        prog.fmul(s0, s0, v_inv_rms_post)
        prog.fmul(s1, s1, v_inv_rms_post)
        prog.ffma(s0, s0, w0, r0)
        prog.ffma(s1, s1, w1, r1)
        prog.fmul(s0, s0, v_scalar)
        prog.fmul(s1, s1, v_scalar)
        prog.f2fp_bf16_pack(v_y4[k], s1, s0)
        # Match PyTorch BF16 rounding boundary before next-layer RMS accumulation
        y0 = prog.prmt_imm(prog.new_vreg(), v_y4[k], 0x1044, VRZ)
        y1 = prog.prmt_imm(prog.new_vreg(), v_y4[k], 0x3244, VRZ)
        prog.ffma(v_sum_sq_next, y0, y0, v_sum_sq_next)
        prog.ffma(v_sum_sq_next, y1, y1, v_sum_sq_next)

    stage_store_bf16x8(prog, p_out_res_row, v_off, v_y4)
    _emit_smem_store_bf16x8(prog, v_off, v_y4, imm_off=64)

    prog.iadd_imm(v_off, v_off, GLUE_THREADS_PER_CTA * 16)
    p_cont = prog.isetp_u32_reg(prog.new_pred(f"p_{tag}_cont"), CmpOp.LT, v_off, v_h_bytes)
    prog.bra(lbl_loop, pred=p_cont)

    prog.label(lbl_done)
    prog.bsync()
    prog.label(lbl_reconv)
    return v_sum_sq_next


def _emit_optional_next_norm_pass(
    prog: VRegProgram,
    v_tid: VReg,
    v_ctaid: VReg,
    v_h_bytes: VReg,
    v_sum_sq_next: VReg,
    *,
    skip_target: str | None,
    tag: str,
) -> None:
    """Optional pass: ``z = RMSNorm(y_smem, w_next, eps)`` -> ``out_next``."""
    v_has_next = prog.ldc_param("has_next_norm")
    assert isinstance(v_has_next, VReg)
    p_no_next = prog.isetp_u32_imm(prog.new_pred(f"p_{tag}_skip"), CmpOp.EQ, v_has_next, 0)
    if skip_target is None:
        prog.exit(pred=p_no_next)
    else:
        prog.bra(skip_target, pred=p_no_next)

    v_inv_rms_next = _emit_reduce_to_inv_rms(prog, v_sum_sq_next, v_tid)

    p_w_next = prog.ldc_param("p_w_next", width=MemWidth.B64)
    assert isinstance(p_w_next, VRegBundle)
    p_out_next_row = _emit_row_ptr(prog, "p_out_next", v_ctaid, v_h_bytes)

    v_off = prog.imad_imm(prog.new_vreg(f"{tag}_off"), v_tid, 16, VRZ)
    lbl_reconv = prog.fresh_label(f"{tag}_reconv")
    lbl_done = prog.fresh_label(f"{tag}_done")
    lbl_loop = prog.fresh_label(f"{tag}_loop")

    prog.bssy(lbl_reconv)
    p_skip = prog.isetp_u32_reg(prog.new_pred(f"p_{tag}_ge"), CmpOp.GE, v_off, v_h_bytes)
    prog.bra(lbl_done, pred=p_skip)

    prog.label(lbl_loop)
    v_y4 = _emit_smem_load_bf16x8(prog, v_off, imm_off=64, name=f"{tag}_y")
    v_w4 = stage_load_bf16x8(prog, p_w_next, v_off)
    v_z4 = prog.new_bundle(4, align=4, name=f"{tag}_z")

    for k in range(4):
        y0 = prog.prmt_imm(prog.new_vreg(), v_y4[k], 0x1044, VRZ)
        y1 = prog.prmt_imm(prog.new_vreg(), v_y4[k], 0x3244, VRZ)
        w0 = prog.prmt_imm(prog.new_vreg(), v_w4[k], 0x1044, VRZ)
        w1 = prog.prmt_imm(prog.new_vreg(), v_w4[k], 0x3244, VRZ)
        prog.fmul(y0, y0, v_inv_rms_next)
        prog.fmul(y1, y1, v_inv_rms_next)
        prog.fmul(y0, y0, w0)
        prog.fmul(y1, y1, w1)
        prog.f2fp_bf16_pack(v_z4[k], y1, y0)

    stage_store_bf16x8(prog, p_out_next_row, v_off, v_z4)

    prog.iadd_imm(v_off, v_off, GLUE_THREADS_PER_CTA * 16)
    p_cont = prog.isetp_u32_reg(prog.new_pred(f"p_{tag}_lt"), CmpOp.LT, v_off, v_h_bytes)
    prog.bra(lbl_loop, pred=p_cont)

    prog.label(lbl_done)
    prog.bsync()
    prog.label(lbl_reconv)


def _emit_monotonic_spin_entry(
    prog: VRegProgram,
    v_tid: VReg,
    v_ctaid: VReg,
    *,
    skip_label: str,
) -> None:
    """Device-monotonic N_SLOTS=2 Entry Publish -> Entry Acquire (exact ``== g``)."""
    u_desc = prog.ensure_global_desc()
    v_pm = prog.ldc_param("phase_mask")
    assert isinstance(v_pm, VReg)
    v_bit0 = prog.lop3_and_imm(prog.new_vreg("pm_b0"), v_pm, 1)
    p_skip = prog.isetp_u32_imm(prog.new_pred("p_entry_skip"), CmpOp.EQ, v_bit0, 0)
    prog.bra(skip_label, pred=p_skip)

    lbl_bar = prog.fresh_label("entry_bar")
    v_warp = prog.shf_r_u32(prog.new_vreg("entry_warp"), v_tid, 5)
    p_nw0 = prog.isetp_u32_imm(prog.new_pred("p_entry_nw0"), CmpOp.NE, v_warp, 0)
    prog.bra(lbl_bar, pred=p_nw0)
    p_nc0 = prog.isetp_u32_imm(prog.new_pred("p_entry_nc0"), CmpOp.NE, v_ctaid, 0)
    prog.bra(lbl_bar, pred=p_nc0)

    # Warp 0 loads g = *local_gen + 1 uniformly; lane 0 updates *local_gen = g.
    p_loc_gen = prog.ldc_param("p_local_gen", width=MemWidth.B64)
    assert isinstance(p_loc_gen, VRegBundle)
    v_g = prog.new_vreg("entry_g")
    prog.ldg_e(v_g, p_loc_gen, u_desc, width=MemWidth.B32, strong_sys=True)
    prog.iadd_imm(v_g, v_g, 1)
    v_slot = prog.lop3_and_imm(prog.new_vreg("entry_slot"), v_g, 1)
    v_slot_off = prog.imad_imm(prog.new_vreg("entry_slot_off"), v_slot, 4, VRZ)

    v_lane = prog.lop3_and_imm(prog.new_vreg("entry_lane"), v_tid, 0x1F)
    p_lane0 = prog.isetp_u32_imm(prog.new_pred("p_entry_l0"), CmpOp.EQ, v_lane, 0)
    prog.stg_e(p_loc_gen, v_g, u_desc, width=MemWidth.B32, strong_sys=True, pred=p_lane0)
    prog.membar_sys()

    p_peer_pub = prog.ldc_param("p_peer_pub_flag", width=MemWidth.B64)
    assert isinstance(p_peer_pub, VRegBundle)
    prog.imad_wide_u32_imm(p_peer_pub, v_slot_off, 1, p_peer_pub)
    prog.stg_e(p_peer_pub, v_g, u_desc, width=MemWidth.B32, strong_sys=True, pred=p_lane0)

    # Exact generation equality (== g), NEVER >=, preventing future/stale aliasing.
    p_loc_pub = prog.ldc_param("p_local_pub_flag", width=MemWidth.B64)
    assert isinstance(p_loc_pub, VRegBundle)
    prog.imad_wide_u32_imm(p_loc_pub, v_slot_off, 1, p_loc_pub)
    stage_p2p_spin_wait(prog, p_loc_pub, v_g, backoff_cycles=64, tag="entry_poll")

    prog.label(lbl_bar)
    prog.bar_sync(0)
    prog.label(skip_label)


def _emit_monotonic_spin_retire(
    prog: VRegProgram,
    v_tid: VReg,
    v_ctaid: VReg,
    *,
    label_name: str,
) -> None:
    """Explicit Exit Retire (``peer_retire[slot] = g`` & spin ``local_retire[slot] == g``)."""
    u_desc = prog.ensure_global_desc()
    prog.label(label_name)
    v_pm = prog.ldc_param("phase_mask")
    assert isinstance(v_pm, VReg)
    v_bit2 = prog.lop3_and_imm(prog.new_vreg("pm_b2"), v_pm, 4)
    lbl_skip = prog.fresh_label("retire_skip")
    lbl_bar = prog.fresh_label("retire_bar")

    p_skip = prog.isetp_u32_imm(prog.new_pred("p_ret_skip"), CmpOp.EQ, v_bit2, 0)
    prog.bra(lbl_skip, pred=p_skip)

    prog.bar_sync(0)
    v_warp = prog.shf_r_u32(prog.new_vreg("ret_warp"), v_tid, 5)
    p_nw0 = prog.isetp_u32_imm(prog.new_pred("p_ret_nw0"), CmpOp.NE, v_warp, 0)
    prog.bra(lbl_bar, pred=p_nw0)
    p_nc0 = prog.isetp_u32_imm(prog.new_pred("p_ret_nc0"), CmpOp.NE, v_ctaid, 0)
    prog.bra(lbl_bar, pred=p_nc0)

    p_loc_gen = prog.ldc_param("p_local_gen", width=MemWidth.B64)
    assert isinstance(p_loc_gen, VRegBundle)
    v_g = prog.new_vreg("ret_g")
    prog.ldg_e(v_g, p_loc_gen, u_desc, width=MemWidth.B32, strong_sys=True)
    v_slot = prog.lop3_and_imm(prog.new_vreg("ret_slot"), v_g, 1)
    v_slot_off = prog.imad_imm(prog.new_vreg("ret_slot_off"), v_slot, 4, VRZ)

    prog.membar_sys()
    p_peer_ret = prog.ldc_param("p_peer_retire_flag", width=MemWidth.B64)
    assert isinstance(p_peer_ret, VRegBundle)
    prog.imad_wide_u32_imm(p_peer_ret, v_slot_off, 1, p_peer_ret)
    v_lane = prog.lop3_and_imm(prog.new_vreg("ret_lane"), v_tid, 0x1F)
    p_lane0 = prog.isetp_u32_imm(prog.new_pred("p_ret_l0"), CmpOp.EQ, v_lane, 0)
    prog.stg_e(p_peer_ret, v_g, u_desc, width=MemWidth.B32, strong_sys=True, pred=p_lane0)

    p_loc_ret = prog.ldc_param("p_local_retire_flag", width=MemWidth.B64)
    assert isinstance(p_loc_ret, VRegBundle)
    prog.imad_wide_u32_imm(p_loc_ret, v_slot_off, 1, p_loc_ret)
    stage_p2p_spin_wait(prog, p_loc_ret, v_g, backoff_cycles=64, tag="retire_poll")

    prog.label(lbl_bar)
    prog.bar_sync(0)
    prog.label(lbl_skip)
    prog.exit()


def _emit_load_active_slot(prog: VRegProgram) -> tuple[VReg, VReg]:
    """Load active ping-pong ``(slot = (*p_local_gen) & 1, slot_stride_bytes)``."""
    u_desc = prog.ensure_global_desc()
    p_loc_gen = prog.ldc_param("p_local_gen", width=MemWidth.B64)
    assert isinstance(p_loc_gen, VRegBundle)
    v_g = prog.new_vreg("cur_g")
    prog.ldg_e(v_g, p_loc_gen, u_desc, width=MemWidth.B32, strong_sys=True)
    v_slot = prog.lop3_and_imm(prog.new_vreg("cur_slot"), v_g, 1)
    v_stride = prog.ldc_param("slot_stride_bytes")
    assert isinstance(v_stride, VReg)
    return v_slot, v_stride


# ---- Kernel 1: Post-FFN + Next-Input-Norm Fused Chain ----


@lru_cache(maxsize=2)
def build_post_ffn_fused_chain_bf16_cubin() -> AssembledCubin:
    """Single-launch SM120 VReg-allocated Gemma-4 post-FFN + next-input-norm chain.

    Grid: (M, 1, 1), Block: (128, 1, 1) (4 warps/CTA, 1 CTA per token row).
    Dynamic SMEM: post_ffn_chain_smem_bytes(H).
    Requires H % 8 == 0, H <= 8192.
    """
    prog = VRegProgram(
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

    v_tid, v_ctaid, v_h_bytes = _emit_common_glue_prologue(prog)

    # PASS 1: s = BF16(h1 + h2) -> SMEM[64 + off], accumulate sum_sq_1
    v_sum_sq_1 = prog.mov_imm(prog.new_vreg("sum_sq_1"), 0)
    p_h1_row = _emit_row_ptr(prog, "p_h1", v_ctaid, v_h_bytes)
    p_h2_row = _emit_row_ptr(prog, "p_h2", v_ctaid, v_h_bytes)

    v_off = prog.imad_imm(prog.new_vreg("p1_off"), v_tid, 16, VRZ)
    prog.bssy("p1_reconv")
    p_skip1 = prog.isetp_u32_reg(prog.new_pred("p_p1_skip"), CmpOp.GE, v_off, v_h_bytes)
    prog.bra("p1_done", pred=p_skip1)

    prog.label("p1_loop")
    v_h1 = stage_load_bf16x8(prog, p_h1_row, v_off)
    v_h2 = stage_load_bf16x8(prog, p_h2_row, v_off)
    v_s4 = prog.new_bundle(4, align=4, name="p1_s")

    for k in range(4):
        a0 = prog.prmt_imm(prog.new_vreg(), v_h1[k], 0x1044, VRZ)
        a1 = prog.prmt_imm(prog.new_vreg(), v_h1[k], 0x3244, VRZ)
        b0 = prog.prmt_imm(prog.new_vreg(), v_h2[k], 0x1044, VRZ)
        b1 = prog.prmt_imm(prog.new_vreg(), v_h2[k], 0x3244, VRZ)
        prog.fadd(a0, a0, b0)
        prog.fadd(a1, a1, b1)
        prog.f2fp_bf16_pack(v_s4[k], a1, a0)
        # Match PyTorch BF16 rounding boundary before RMS accumulation
        s0 = prog.prmt_imm(prog.new_vreg(), v_s4[k], 0x1044, VRZ)
        s1 = prog.prmt_imm(prog.new_vreg(), v_s4[k], 0x3244, VRZ)
        prog.ffma(v_sum_sq_1, s0, s0, v_sum_sq_1)
        prog.ffma(v_sum_sq_1, s1, s1, v_sum_sq_1)

    _emit_smem_store_bf16x8(prog, v_off, v_s4, imm_off=64)

    prog.iadd_imm(v_off, v_off, GLUE_THREADS_PER_CTA * 16)
    p_cont1 = prog.isetp_u32_reg(prog.new_pred("p_p1_cont"), CmpOp.LT, v_off, v_h_bytes)
    prog.bra("p1_loop", pred=p_cont1)

    prog.label("p1_done")
    prog.bsync()
    prog.label("p1_reconv")

    v_inv_rms_1 = _emit_reduce_to_inv_rms(prog, v_sum_sq_1, v_tid)
    v_scalar = _emit_load_layer_scalar(prog)

    # PASS 2: y = BF16((s * inv_rms_1 * w_post + residual) * layer_scalar)
    v_sum_sq_2 = _emit_post_ffn_y_pass(
        prog, v_tid, v_ctaid, v_h_bytes, v_inv_rms_1, v_scalar, tag="p2"
    )

    # PASS 3 (optional): z = RMSNorm(y, w_next, eps) -> out_next[m]
    _emit_optional_next_norm_pass(
        prog, v_tid, v_ctaid, v_h_bytes, v_sum_sq_2, skip_target=None, tag="p3"
    )
    prog.exit()
    return prog.assemble()


# ---- Kernels 2 & 3: TP=2 P2P AllReduce + Residual + RMSNorm (Legacy & Monotonic Spin) ----


def _emit_tp2_p2p_ar_rmsnorm_compute(
    prog: VRegProgram,
    v_tid: VReg,
    v_ctaid: VReg,
    v_h_bytes: VReg,
    *,
    has_slot_offset: bool,
    done_label: str,
) -> None:
    """Shared TP=2 P2P AllReduce + Residual Add + RMSNorm compute body."""
    v_slot: VReg | None = None
    v_slot_stride: VReg | None = None
    if has_slot_offset:
        v_slot, v_slot_stride = _emit_load_active_slot(prog)

    v_sum_sq = prog.mov_imm(prog.new_vreg("ar_sum_sq"), 0)
    p_local_row = _emit_row_ptr(
        prog, "p_local", v_ctaid, v_h_bytes, v_slot=v_slot, v_slot_stride=v_slot_stride
    )
    p_peer_row = _emit_row_ptr(
        prog, "p_peer", v_ctaid, v_h_bytes, v_slot=v_slot, v_slot_stride=v_slot_stride
    )
    p_res_row = _emit_row_ptr(prog, "p_res", v_ctaid, v_h_bytes)
    p_res_out_row = _emit_row_ptr(prog, "p_res_out", v_ctaid, v_h_bytes)

    v_off = prog.imad_imm(prog.new_vreg("ar1_off"), v_tid, 16, VRZ)
    prog.bssy("ar1_reconv")
    p_skip1 = prog.isetp_u32_reg(prog.new_pred("p_ar1_skip"), CmpOp.GE, v_off, v_h_bytes)
    prog.bra("ar1_done", pred=p_skip1)

    prog.label("ar1_loop")
    # Issue peer STRONG.SYS load first to overlap PCIe latency with local HBM
    v_peer4 = stage_load_bf16x8(prog, p_peer_row, v_off, strong_sys=True)
    v_loc4 = stage_load_bf16x8(prog, p_local_row, v_off)
    v_res4 = stage_load_bf16x8(prog, p_res_row, v_off)
    v_pk4 = prog.new_bundle(4, align=4, name="ar1_pk")

    for k in range(4):
        l0 = prog.prmt_imm(prog.new_vreg(), v_loc4[k], 0x1044, VRZ)
        l1 = prog.prmt_imm(prog.new_vreg(), v_loc4[k], 0x3244, VRZ)
        p0 = prog.prmt_imm(prog.new_vreg(), v_peer4[k], 0x1044, VRZ)
        p1 = prog.prmt_imm(prog.new_vreg(), v_peer4[k], 0x3244, VRZ)
        r0 = prog.prmt_imm(prog.new_vreg(), v_res4[k], 0x1044, VRZ)
        r1 = prog.prmt_imm(prog.new_vreg(), v_res4[k], 0x3244, VRZ)
        prog.fadd(l0, l0, p0)
        prog.fadd(l1, l1, p1)
        prog.fadd(l0, l0, r0)
        prog.fadd(l1, l1, r1)
        prog.ffma(v_sum_sq, l0, l0, v_sum_sq)
        prog.ffma(v_sum_sq, l1, l1, v_sum_sq)
        prog.f2fp_bf16_pack(v_pk4[k], l1, l0)

    _emit_smem_store_bf16x8(prog, v_off, v_pk4, imm_off=64)
    stage_store_bf16x8(prog, p_res_out_row, v_off, v_pk4)

    prog.iadd_imm(v_off, v_off, GLUE_THREADS_PER_CTA * 16)
    p_cont1 = prog.isetp_u32_reg(prog.new_pred("p_ar1_cont"), CmpOp.LT, v_off, v_h_bytes)
    prog.bra("ar1_loop", pred=p_cont1)

    prog.label("ar1_done")
    prog.bsync()
    prog.label("ar1_reconv")

    v_inv_rms = _emit_reduce_to_inv_rms(prog, v_sum_sq, v_tid)

    p_weight = prog.ldc_param("p_weight", width=MemWidth.B64)
    assert isinstance(p_weight, VRegBundle)
    p_norm_out_row = _emit_row_ptr(prog, "p_norm_out", v_ctaid, v_h_bytes)

    v_off2 = prog.imad_imm(prog.new_vreg("ar2_off"), v_tid, 16, VRZ)
    prog.bssy("ar2_reconv")
    p_skip2 = prog.isetp_u32_reg(prog.new_pred("p_ar2_skip"), CmpOp.GE, v_off2, v_h_bytes)
    prog.bra("ar2_done", pred=p_skip2)

    prog.label("ar2_loop")
    v_x4 = _emit_smem_load_bf16x8(prog, v_off2, imm_off=64, name="ar2_x")
    v_w4 = stage_load_bf16x8(prog, p_weight, v_off2)
    v_out4 = prog.new_bundle(4, align=4, name="ar2_out")

    for k in range(4):
        x0 = prog.prmt_imm(prog.new_vreg(), v_x4[k], 0x1044, VRZ)
        x1 = prog.prmt_imm(prog.new_vreg(), v_x4[k], 0x3244, VRZ)
        w0 = prog.prmt_imm(prog.new_vreg(), v_w4[k], 0x1044, VRZ)
        w1 = prog.prmt_imm(prog.new_vreg(), v_w4[k], 0x3244, VRZ)
        prog.fmul(x0, x0, v_inv_rms)
        prog.fmul(x1, x1, v_inv_rms)
        prog.fmul(x0, x0, w0)
        prog.fmul(x1, x1, w1)
        prog.f2fp_bf16_pack(v_out4[k], x1, x0)

    stage_store_bf16x8(prog, p_norm_out_row, v_off2, v_out4)

    prog.iadd_imm(v_off2, v_off2, GLUE_THREADS_PER_CTA * 16)
    p_cont2 = prog.isetp_u32_reg(prog.new_pred("p_ar2_cont"), CmpOp.LT, v_off2, v_h_bytes)
    prog.bra("ar2_loop", pred=p_cont2)

    prog.label("ar2_done")
    prog.bsync()
    prog.label("ar2_reconv")
    prog.bra(done_label)


@lru_cache(maxsize=2)
def build_tp2_p2p_ar_rmsnorm_legacy_spin_bf16_cubin() -> AssembledCubin:
    """Legacy scalar-epoch spin-poll TP=2 P2P AllReduce + Residual + RMSNorm (BF16)."""
    prog = VRegProgram(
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
    u_desc = prog.ensure_global_desc()
    v_tid, v_ctaid, v_h_bytes = _emit_common_glue_prologue(prog)

    v_epoch = prog.ldc_param("epoch")
    assert isinstance(v_epoch, VReg)
    v_warp = prog.shf_r_u32(prog.new_vreg("spin_warp"), v_tid, 5)
    p_nw0 = prog.isetp_u32_imm(prog.new_pred("p_spin_nw0"), CmpOp.NE, v_warp, 0)
    prog.bra("spin_bar", pred=p_nw0)

    p_nc0 = prog.isetp_u32_imm(prog.new_pred("p_spin_nc0"), CmpOp.NE, v_ctaid, 0)
    prog.bra("spin_wait_start", pred=p_nc0)

    prog.membar_sys()
    p_peer_flag = prog.ldc_param("p_peer_flag", width=MemWidth.B64)
    assert isinstance(p_peer_flag, VRegBundle)
    v_lane = prog.lop3_and_imm(prog.new_vreg("spin_lane"), v_tid, 0x1F)
    p_lane0 = prog.isetp_u32_imm(prog.new_pred("p_spin_l0"), CmpOp.EQ, v_lane, 0)
    prog.stg_e(p_peer_flag, v_epoch, u_desc, width=MemWidth.B32, strong_sys=True, pred=p_lane0)

    prog.label("spin_wait_start")
    p_local_flag = prog.ldc_param("p_local_flag", width=MemWidth.B64)
    assert isinstance(p_local_flag, VRegBundle)
    stage_p2p_spin_wait(prog, p_local_flag, v_epoch, backoff_cycles=64, tag="spin_poll")

    prog.label("spin_bar")
    prog.bar_sync(0)

    _emit_tp2_p2p_ar_rmsnorm_compute(
        prog, v_tid, v_ctaid, v_h_bytes, has_slot_offset=False, done_label="legacy_done"
    )
    prog.label("legacy_done")
    prog.exit()
    return prog.assemble()


@lru_cache(maxsize=2)
def build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin() -> AssembledCubin:
    """Replay-safe device-monotonic N_SLOTS=2 spin-poll TP=2 P2P AR+Residual+RMSNorm.

    Implements full 2-phase rendezvous:
      Publish(slot, gen) -> Acquire(slot, gen) [exact ==] -> Consume -> Retire(slot, gen).
    100% CUDA-graph capturable across consecutive replays with zero host epoch scalar.
    """
    prog = VRegProgram(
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
    v_tid, v_ctaid, v_h_bytes = _emit_common_glue_prologue(prog)

    _emit_monotonic_spin_entry(prog, v_tid, v_ctaid, skip_label="entry_skip")

    v_pm = prog.ldc_param("phase_mask")
    assert isinstance(v_pm, VReg)
    v_bit1 = prog.lop3_and_imm(prog.new_vreg("pm_b1"), v_pm, 2)
    p_skip_cmp = prog.isetp_u32_imm(prog.new_pred("p_skip_cmp"), CmpOp.EQ, v_bit1, 0)
    prog.bra("phase_retire", pred=p_skip_cmp)

    _emit_tp2_p2p_ar_rmsnorm_compute(
        prog, v_tid, v_ctaid, v_h_bytes, has_slot_offset=True, done_label="phase_retire"
    )
    _emit_monotonic_spin_retire(prog, v_tid, v_ctaid, label_name="phase_retire")
    return prog.assemble()


# ---- Kernels 4, 5, 6: Dual RMSNorm + Post-FFN + Next-Norm (3 Variants) ----


def _emit_dual_p2p_norm_post_ffn_compute(
    prog: VRegProgram,
    v_tid: VReg,
    v_ctaid: VReg,
    v_h_bytes: VReg,
    *,
    has_slot_offset: bool,
    done_label: str,
    has_peer: bool = True,
) -> None:
    """Shared dual-payload P2P AR + dual RMSNorm + post-FFN + scalar + next-norm body."""
    v_slot: VReg | None = None
    v_slot_stride: VReg | None = None
    if has_slot_offset:
        v_slot, v_slot_stride = _emit_load_active_slot(prog)

    # =========================================================================
    # PASS 1: x1 = BF16(h1_local [+ h1_peer]), x2 = BF16(h2_local [+ h2_peer])
    #   -> SMEM[64 + off] and SMEM[64 + h_bytes + off], accumulate sum_sq_1 & 2
    # =========================================================================
    v_sum_sq_1 = prog.mov_imm(prog.new_vreg("dp1_sum_sq_1"), 0)
    v_sum_sq_2 = prog.mov_imm(prog.new_vreg("dp1_sum_sq_2"), 0)

    p_h1_loc = _emit_row_ptr(
        prog, "p_h1_local", v_ctaid, v_h_bytes, v_slot=v_slot, v_slot_stride=v_slot_stride
    )
    p_h2_loc = _emit_row_ptr(
        prog, "p_h2_local", v_ctaid, v_h_bytes, v_slot=v_slot, v_slot_stride=v_slot_stride
    )
    p_h1_peer: VRegBundle | None = None
    p_h2_peer: VRegBundle | None = None
    if has_peer:
        p_h1_peer = _emit_row_ptr(
            prog, "p_h1_peer", v_ctaid, v_h_bytes, v_slot=v_slot, v_slot_stride=v_slot_stride
        )
        p_h2_peer = _emit_row_ptr(
            prog, "p_h2_peer", v_ctaid, v_h_bytes, v_slot=v_slot, v_slot_stride=v_slot_stride
        )

    v_off1 = prog.imad_imm(prog.new_vreg("dp1_off"), v_tid, 16, VRZ)
    prog.bssy("dp1_reconv")
    p_skip1 = prog.isetp_u32_reg(prog.new_pred("p_dp1_skip"), CmpOp.GE, v_off1, v_h_bytes)
    prog.bra("dp1_done", pred=p_skip1)

    prog.label("dp1_loop")
    if has_peer:
        assert p_h1_peer is not None and p_h2_peer is not None
        # Overlap peer PCIe STRONG.SYS loads before local HBM loads
        v_p1 = stage_load_bf16x8(prog, p_h1_peer, v_off1, strong_sys=True)
        v_l1 = stage_load_bf16x8(prog, p_h1_loc, v_off1)
        v_x1 = prog.new_bundle(4, align=4, name="dp1_x1")
        for k in range(4):
            a0 = prog.prmt_imm(prog.new_vreg(), v_l1[k], 0x1044, VRZ)
            a1 = prog.prmt_imm(prog.new_vreg(), v_l1[k], 0x3244, VRZ)
            b0 = prog.prmt_imm(prog.new_vreg(), v_p1[k], 0x1044, VRZ)
            b1 = prog.prmt_imm(prog.new_vreg(), v_p1[k], 0x3244, VRZ)
            prog.fadd(a0, a0, b0)
            prog.fadd(a1, a1, b1)
            prog.f2fp_bf16_pack(v_x1[k], a1, a0)
            r0 = prog.prmt_imm(prog.new_vreg(), v_x1[k], 0x1044, VRZ)
            r1 = prog.prmt_imm(prog.new_vreg(), v_x1[k], 0x3244, VRZ)
            prog.ffma(v_sum_sq_1, r0, r0, v_sum_sq_1)
            prog.ffma(v_sum_sq_1, r1, r1, v_sum_sq_1)
        _emit_smem_store_bf16x8(prog, v_off1, v_x1, imm_off=64)

        v_p2 = stage_load_bf16x8(prog, p_h2_peer, v_off1, strong_sys=True)
        v_l2 = stage_load_bf16x8(prog, p_h2_loc, v_off1)
        v_x2 = prog.new_bundle(4, align=4, name="dp1_x2")
        for k in range(4):
            a0 = prog.prmt_imm(prog.new_vreg(), v_l2[k], 0x1044, VRZ)
            a1 = prog.prmt_imm(prog.new_vreg(), v_l2[k], 0x3244, VRZ)
            b0 = prog.prmt_imm(prog.new_vreg(), v_p2[k], 0x1044, VRZ)
            b1 = prog.prmt_imm(prog.new_vreg(), v_p2[k], 0x3244, VRZ)
            prog.fadd(a0, a0, b0)
            prog.fadd(a1, a1, b1)
            prog.f2fp_bf16_pack(v_x2[k], a1, a0)
            r0 = prog.prmt_imm(prog.new_vreg(), v_x2[k], 0x1044, VRZ)
            r1 = prog.prmt_imm(prog.new_vreg(), v_x2[k], 0x3244, VRZ)
            prog.ffma(v_sum_sq_2, r0, r0, v_sum_sq_2)
            prog.ffma(v_sum_sq_2, r1, r1, v_sum_sq_2)
        _emit_smem_store_bf16x8(prog, v_off1, v_x2, extra_reg_off=v_h_bytes, imm_off=64)
    else:
        v_l1 = stage_load_bf16x8(prog, p_h1_loc, v_off1)
        for k in range(4):
            r0 = prog.prmt_imm(prog.new_vreg(), v_l1[k], 0x1044, VRZ)
            r1 = prog.prmt_imm(prog.new_vreg(), v_l1[k], 0x3244, VRZ)
            prog.ffma(v_sum_sq_1, r0, r0, v_sum_sq_1)
            prog.ffma(v_sum_sq_1, r1, r1, v_sum_sq_1)
        _emit_smem_store_bf16x8(prog, v_off1, v_l1, imm_off=64)

        v_l2 = stage_load_bf16x8(prog, p_h2_loc, v_off1)
        for k in range(4):
            r0 = prog.prmt_imm(prog.new_vreg(), v_l2[k], 0x1044, VRZ)
            r1 = prog.prmt_imm(prog.new_vreg(), v_l2[k], 0x3244, VRZ)
            prog.ffma(v_sum_sq_2, r0, r0, v_sum_sq_2)
            prog.ffma(v_sum_sq_2, r1, r1, v_sum_sq_2)
        _emit_smem_store_bf16x8(prog, v_off1, v_l2, extra_reg_off=v_h_bytes, imm_off=64)

    prog.iadd_imm(v_off1, v_off1, GLUE_THREADS_PER_CTA * 16)
    p_cont1 = prog.isetp_u32_reg(prog.new_pred("p_dp1_cont"), CmpOp.LT, v_off1, v_h_bytes)
    prog.bra("dp1_loop", pred=p_cont1)

    prog.label("dp1_done")
    prog.bsync()
    prog.label("dp1_reconv")

    v_inv_rms_1 = _emit_reduce_to_inv_rms(prog, v_sum_sq_1, v_tid)
    v_inv_rms_2 = _emit_reduce_to_inv_rms(prog, v_sum_sq_2, v_tid)

    # =========================================================================
    # PASS 2: s = BF16(BF16(x1 * inv_rms_1 * w1) + BF16(x2 * inv_rms_2 * w2))
    #   -> SMEM[64 + off], accumulate sum_sq_post
    # =========================================================================
    v_sum_sq_post = prog.mov_imm(prog.new_vreg("dp2_sum_sq"), 0)
    p_w1 = prog.ldc_param("p_w1", width=MemWidth.B64)
    p_w2 = prog.ldc_param("p_w2", width=MemWidth.B64)
    assert isinstance(p_w1, VRegBundle) and isinstance(p_w2, VRegBundle)

    v_off2 = prog.imad_imm(prog.new_vreg("dp2_off"), v_tid, 16, VRZ)
    prog.bssy("dp2_reconv")
    p_skip2 = prog.isetp_u32_reg(prog.new_pred("p_dp2_skip"), CmpOp.GE, v_off2, v_h_bytes)
    prog.bra("dp2_done", pred=p_skip2)

    prog.label("dp2_loop")
    v_x1_sm = _emit_smem_load_bf16x8(prog, v_off2, imm_off=64, name="dp2_x1")
    v_w1_vec = stage_load_bf16x8(prog, p_w1, v_off2)
    v_n1 = prog.new_bundle(4, align=4, name="dp2_n1")
    for k in range(4):
        x0 = prog.prmt_imm(prog.new_vreg(), v_x1_sm[k], 0x1044, VRZ)
        x1 = prog.prmt_imm(prog.new_vreg(), v_x1_sm[k], 0x3244, VRZ)
        w0 = prog.prmt_imm(prog.new_vreg(), v_w1_vec[k], 0x1044, VRZ)
        w1 = prog.prmt_imm(prog.new_vreg(), v_w1_vec[k], 0x3244, VRZ)
        prog.fmul(x0, x0, v_inv_rms_1)
        prog.fmul(x1, x1, v_inv_rms_1)
        prog.fmul(x0, x0, w0)
        prog.fmul(x1, x1, w1)
        prog.f2fp_bf16_pack(v_n1[k], x1, x0)

    v_x2_sm = _emit_smem_load_bf16x8(
        prog, v_off2, extra_reg_off=v_h_bytes, imm_off=64, name="dp2_x2"
    )
    v_w2_vec = stage_load_bf16x8(prog, p_w2, v_off2)
    v_s4 = prog.new_bundle(4, align=4, name="dp2_s")
    for k in range(4):
        x0 = prog.prmt_imm(prog.new_vreg(), v_x2_sm[k], 0x1044, VRZ)
        x1 = prog.prmt_imm(prog.new_vreg(), v_x2_sm[k], 0x3244, VRZ)
        w0 = prog.prmt_imm(prog.new_vreg(), v_w2_vec[k], 0x1044, VRZ)
        w1 = prog.prmt_imm(prog.new_vreg(), v_w2_vec[k], 0x3244, VRZ)
        prog.fmul(x0, x0, v_inv_rms_2)
        prog.fmul(x1, x1, v_inv_rms_2)
        prog.fmul(x0, x0, w0)
        prog.fmul(x1, x1, w1)
        v_n2_pk = prog.f2fp_bf16_pack(prog.new_vreg(), x1, x0)

        a0 = prog.prmt_imm(prog.new_vreg(), v_n1[k], 0x1044, VRZ)
        a1 = prog.prmt_imm(prog.new_vreg(), v_n1[k], 0x3244, VRZ)
        b0 = prog.prmt_imm(prog.new_vreg(), v_n2_pk, 0x1044, VRZ)
        b1 = prog.prmt_imm(prog.new_vreg(), v_n2_pk, 0x3244, VRZ)
        prog.fadd(a0, a0, b0)
        prog.fadd(a1, a1, b1)
        prog.f2fp_bf16_pack(v_s4[k], a1, a0)
        s0 = prog.prmt_imm(prog.new_vreg(), v_s4[k], 0x1044, VRZ)
        s1 = prog.prmt_imm(prog.new_vreg(), v_s4[k], 0x3244, VRZ)
        prog.ffma(v_sum_sq_post, s0, s0, v_sum_sq_post)
        prog.ffma(v_sum_sq_post, s1, s1, v_sum_sq_post)

    _emit_smem_store_bf16x8(prog, v_off2, v_s4, imm_off=64)

    prog.iadd_imm(v_off2, v_off2, GLUE_THREADS_PER_CTA * 16)
    p_cont2 = prog.isetp_u32_reg(prog.new_pred("p_dp2_cont"), CmpOp.LT, v_off2, v_h_bytes)
    prog.bra("dp2_loop", pred=p_cont2)

    prog.label("dp2_done")
    prog.bsync()
    prog.label("dp2_reconv")

    v_inv_rms_post = _emit_reduce_to_inv_rms(prog, v_sum_sq_post, v_tid)
    v_scalar = _emit_load_layer_scalar(prog)

    # =========================================================================
    # PASS 3: y = BF16((s * inv_rms_post * w_post + residual) * layer_scalar)
    # =========================================================================
    v_sum_sq_next = _emit_post_ffn_y_pass(
        prog, v_tid, v_ctaid, v_h_bytes, v_inv_rms_post, v_scalar, tag="dp3"
    )

    # =========================================================================
    # PASS 4 (optional): z = RMSNorm(y, w_next, eps) -> out_next[m]
    # =========================================================================
    _emit_optional_next_norm_pass(
        prog,
        v_tid,
        v_ctaid,
        v_h_bytes,
        v_sum_sq_next,
        skip_target=done_label,
        tag="dp4",
    )
    prog.bra(done_label)


_DUAL_POST_FFN_COMMON_PARAMS = [
    KernelParam("p_res", "u64"),
    KernelParam("p_w1", "u64"),
    KernelParam("p_w2", "u64"),
    KernelParam("p_w_post", "u64"),
    KernelParam("p_scalar", "u64"),
    KernelParam("p_w_next", "u64"),
    KernelParam("p_out_res", "u64"),
    KernelParam("p_out_next", "u64"),
]
_DUAL_POST_FFN_SCALAR_PARAMS = [
    KernelParam("h_dim", "u32"),
    KernelParam("eps_bits", "u32"),
    KernelParam("inv_h_bits", "u32"),
    KernelParam("has_next_norm", "u32"),
    KernelParam("has_scalar", "u32"),
    KernelParam("scalar_is_bf16", "u32"),
]
_MONOTONIC_SPIN_PTR_PARAMS = [
    KernelParam("p_local_gen", "u64"),
    KernelParam("p_local_pub_flag", "u64"),
    KernelParam("p_peer_pub_flag", "u64"),
    KernelParam("p_local_retire_flag", "u64"),
    KernelParam("p_peer_retire_flag", "u64"),
]
_MONOTONIC_SPIN_TAIL_PARAMS = [
    KernelParam("slot_stride_bytes", "u32"),
    KernelParam("phase_mask", "u32"),
]


@lru_cache(maxsize=4)
def build_dual_post_ffn_cubin(*, has_peer: bool, monotonic_spin: bool) -> AssembledCubin:
    """Parameterized VReg builder for Dual RMSNorm + Post-FFN + Next-Norm."""
    if monotonic_spin and not has_peer:
        raise ValueError("monotonic_spin requires has_peer=True")
    name = (
        "sass_dual_p2p_ar_norm_post_ffn_spin_bf16"
        if monotonic_spin
        else (
            "sass_dual_p2p_ar_norm_post_ffn_bf16"
            if has_peer
            else "sass_dual_norm_post_ffn_bf16"
        )
    )
    head_params = (
        [
            KernelParam("p_h1_local", "u64"),
            KernelParam("p_h1_peer", "u64"),
            KernelParam("p_h2_local", "u64"),
            KernelParam("p_h2_peer", "u64"),
        ]
        if has_peer
        else [KernelParam("p_h1_local", "u64"), KernelParam("p_h2_local", "u64")]
    )
    params = (
        head_params
        + _DUAL_POST_FFN_COMMON_PARAMS
        + (_MONOTONIC_SPIN_PTR_PARAMS if monotonic_spin else [])
        + _DUAL_POST_FFN_SCALAR_PARAMS
        + (_MONOTONIC_SPIN_TAIL_PARAMS if monotonic_spin else [])
    )
    prog = VRegProgram(
        name=name,
        params=params,
        user_smem_bytes=0,
        required_block_dim=(GLUE_THREADS_PER_CTA, 1, 1),
    )
    v_tid, v_ctaid, v_h_bytes = _emit_common_glue_prologue(prog)
    if monotonic_spin:
        _emit_monotonic_spin_entry(prog, v_tid, v_ctaid, skip_label="entry_skip")
        v_pm = prog.ldc_param("phase_mask")
        assert isinstance(v_pm, VReg)
        v_bit1 = prog.lop3_and_imm(prog.new_vreg("pm_b1"), v_pm, 2)
        p_skip_cmp = prog.isetp_u32_imm(prog.new_pred("p_skip_cmp"), CmpOp.EQ, v_bit1, 0)
        prog.bra("phase_retire", pred=p_skip_cmp)
        _emit_dual_p2p_norm_post_ffn_compute(
            prog,
            v_tid,
            v_ctaid,
            v_h_bytes,
            has_slot_offset=True,
            done_label="phase_retire",
            has_peer=True,
        )
        _emit_monotonic_spin_retire(prog, v_tid, v_ctaid, label_name="phase_retire")
    else:
        done_lbl = "dual_ev_done" if has_peer else "dual_local_done"
        _emit_dual_p2p_norm_post_ffn_compute(
            prog,
            v_tid,
            v_ctaid,
            v_h_bytes,
            has_slot_offset=False,
            done_label=done_lbl,
            has_peer=has_peer,
        )
        prog.label(done_lbl)
        prog.exit()
    return prog.assemble()


def build_dual_p2p_ar_norm_post_ffn_bf16_cubin() -> AssembledCubin:
    return build_dual_post_ffn_cubin(has_peer=True, monotonic_spin=False)


def build_dual_norm_post_ffn_bf16_cubin() -> AssembledCubin:
    return build_dual_post_ffn_cubin(has_peer=False, monotonic_spin=False)


def build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin() -> AssembledCubin:
    return build_dual_post_ffn_cubin(has_peer=True, monotonic_spin=True)


# ---- Kernel 7: Stage Dual P2P Slot ----


@lru_cache(maxsize=2)
def build_stage_dual_p2p_slot_bf16_cubin() -> AssembledCubin:
    """Stage (h1, h2) into IPC ping-pong slot ``((*local_gen + 1) & 1)`` before Publish."""
    prog = VRegProgram(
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
    u_desc = prog.ensure_global_desc()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_ctaid = prog.s2r(prog.new_vreg("ctaid"), SpecialReg.CTAID_X)
    v_h_bytes = prog.ldc_param("h_bytes")
    v_slot_stride = prog.ldc_param("slot_stride_bytes")
    assert isinstance(v_h_bytes, VReg) and isinstance(v_slot_stride, VReg)

    p_loc_gen = prog.ldc_param("p_local_gen", width=MemWidth.B64)
    assert isinstance(p_loc_gen, VRegBundle)
    v_g = prog.new_vreg("stage_g")
    prog.ldg_e(v_g, p_loc_gen, u_desc, width=MemWidth.B32, strong_sys=True)
    prog.iadd_imm(v_g, v_g, 1)
    v_slot = prog.lop3_and_imm(prog.new_vreg("stage_slot"), v_g, 1)

    p_h1_src = _emit_row_ptr(prog, "p_h1_src", v_ctaid, v_h_bytes)
    p_h2_src = _emit_row_ptr(prog, "p_h2_src", v_ctaid, v_h_bytes)
    p_h1_dst = _emit_row_ptr(
        prog, "p_h1_dst", v_ctaid, v_h_bytes, v_slot=v_slot, v_slot_stride=v_slot_stride
    )
    p_h2_dst = _emit_row_ptr(
        prog, "p_h2_dst", v_ctaid, v_h_bytes, v_slot=v_slot, v_slot_stride=v_slot_stride
    )

    v_off = prog.imad_imm(prog.new_vreg("stage_off"), v_tid, 16, VRZ)
    p_exit = prog.isetp_u32_reg(prog.new_pred("p_stage_exit"), CmpOp.GE, v_off, v_h_bytes)
    prog.exit(pred=p_exit)

    prog.label("stage_loop")
    v_b1 = stage_load_bf16x8(prog, p_h1_src, v_off)
    v_b2 = stage_load_bf16x8(prog, p_h2_src, v_off)
    stage_store_bf16x8(prog, p_h1_dst, v_off, v_b1)
    stage_store_bf16x8(prog, p_h2_dst, v_off, v_b2)

    prog.iadd_imm(v_off, v_off, GLUE_THREADS_PER_CTA * 16)
    p_cont = prog.isetp_u32_reg(prog.new_pred("p_stage_cont"), CmpOp.LT, v_off, v_h_bytes)
    prog.bra("stage_loop", pred=p_cont)
    prog.exit()
    return prog.assemble()


@lru_cache(maxsize=32)
def build_composed_glue_cubin(
    name: str,
    *,
    has_peer: bool = False,
    has_residual: bool = False,
    has_rms_norm: bool = False,
    has_fwht64: bool = False,
    has_spin: bool = False,
    has_swiglu: bool = False,
    emit_res_out: bool | None = None,
) -> AssembledCubin:
    """Compile a composed SM120 glue kernel purely via ``sm120_vreg_ir.compose_vreg_row_pipeline``.

    Zero hardcoded physical registers: the virtual-register SSA IR + alignment-aware
    linear-scan allocator assigns all GPRs, aligned 64b/128b bundles, predicates,
    and uniform registers automatically.
    """
    stages: list[str] = []
    if has_spin:
        stages.append("p2p_spin")
    if has_peer:
        stages.append("p2p_ar")
    if has_residual:
        stages.append("add")
    if has_rms_norm:
        stages.append("rmsnorm")
    if has_swiglu:
        stages.append("swiglu")
    if has_fwht64:
        stages.append("fwht64")
    if not stages:
        stages.append("identity")
    return compose_vreg_row_pipeline(name, stages, emit_res_out=emit_res_out)


__all__ = [
    "GLUE_MAX_H",
    "GLUE_THREADS_PER_CTA",
    "build_composed_glue_cubin",
    "build_dual_norm_post_ffn_bf16_cubin",
    "build_dual_p2p_ar_norm_post_ffn_bf16_cubin",
    "build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin",
    "build_dual_post_ffn_cubin",
    "build_post_ffn_fused_chain_bf16_cubin",
    "build_stage_dual_p2p_slot_bf16_cubin",
    "build_tp2_p2p_ar_rmsnorm_legacy_spin_bf16_cubin",
    "build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin",
    "dual_p2p_smem_bytes",
    "post_ffn_chain_smem_bytes",
]
