# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 VReg-SASS Fused BlockSplit Decode GEMV (M=1..4) & Tiled GEMM.

Pure-Python SM120 ELF64 cubins built on ``sm120_vreg_ir.VRegProgram`` (zero
hardcoded physical registers):
  - ``build_block_split_gemv_bf16_cubin``: single-pass SMEM cooperative prep
    (perm + Rademacher FWHT-64) + NVFP4 (CUTLASS 128x4 scales) + FP8 + BF16 HP
    + warp reduce + optional bias.
  - ``build_block_split_tiled_sass_cubin``: 256-column SMEM-tiled GEMM reusing
    decoded weights across ``m_tile in {1, 2, 4, 8}`` rows with optional fused
    FP32 ``MUFU.TANH`` logit softcap.
  - ``build_vreg_block_split_codec_cubin``: arbitrary ``CodecExpr`` lowering via
    ``sm120_vreg_ir.compose_vreg_codec_gemv_cubin``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import lru_cache

from .codec_algebra import CodecExpr
from .codec_registry import RAD_FWHT64_BASIS
from .hardware_model import (
    RTX_5090_NODE,
    NodeArch,
    derive_tiling_and_occupancy,
    get_node_arch,
)
from .sm120_assembler import AssembledCubin, KernelParam
from .sm120_isa import CmpOp, MemWidth, SpecialReg
from .sm120_vreg_ir import (
    VRZ,
    VPred,
    VReg,
    VRegBundle,
    VRegProgram,
    VUReg,
    VURegBundle,
    _emit_rad_sign_flip_vreg,
    compose_vreg_codec_gemv_cubin,
    stage_fwht64_warp_pair,
    stage_warp_reduce_sum,
)
from .vreg_verifier import KernelLaunchContract


def block_split_max_k_for_node(
    node_arch: str | NodeArch = RTX_5090_NODE,
    *,
    max_m_unroll: int = 8,
    min_ctas_per_cu: int = 1,
) -> int:
    """Derive max K fitting ``max_m_unroll`` BF16 rows inside CU dynamic SRAM."""
    node = get_node_arch(node_arch)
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
    isa_offset_k = 4096 if node.backend == "cuda_sm120" else feas.max_k_in_sram
    return min(feas.max_k_in_sram, isa_offset_k)


_SM120_BS_FEAS = derive_tiling_and_occupancy(
    RTX_5090_NODE, elem_bytes=2, warps_per_cta=8, max_unroll=8, alignment=64
)
BLOCK_SPLIT_SASS_MAX_K = block_split_max_k_for_node(RTX_5090_NODE)
BLOCK_SPLIT_WARPS_PER_CTA = _SM120_BS_FEAS.recommended_warps_per_cta
BLOCK_SPLIT_THREADS_PER_CTA = BLOCK_SPLIT_WARPS_PER_CTA * RTX_5090_NODE.primary_cu.warp_size
BLOCK_SPLIT_K_TILE = 256
BLOCK_SPLIT_TILED_WARPS = BLOCK_SPLIT_K_TILE // 64
BLOCK_SPLIT_TILED_ROWS = (1, 2, 4, 8)
_PTR_NAMES = (
    "x", "perm", "w_fp4", "w_fp4_sf", "w_fp4_inv_gscale",
    "w_fp8", "w_fp8_scale", "w_hp", "bias", "y",
)


def block_split_smem_row_bytes(k_total: int) -> int:
    """Exact per-row SMEM stride (128-byte aligned for 128-bit LDS/STS)."""
    return ((k_total + 63) // 64) * 128


def _block_split_params(*, include_m: bool, capped: bool) -> list[KernelParam]:
    u32s = ("n_out", "k_fp4", "k_fp8", "k_hp", "k_total", *(("m",) if include_m else ()), "has_bias")
    params = [*(KernelParam(f"p_{n}", "u64") for n in _PTR_NAMES), *(KernelParam(n, "u32") for n in u32s)]
    if capped:
        params.extend((KernelParam("softcap", "f32"), KernelParam("inv_softcap", "f32")))
    return params


def _ptr_add_imm(prog: VRegProgram, base: VRegBundle, idx: VReg, scale: int, name: str) -> VRegBundle:
    out = prog.new_bundle(2, align=2, name=name)
    prog.imad_wide_u32_imm(out, idx, scale, base)
    return out


def _ptr_add_reg(prog: VRegProgram, base: VRegBundle, idx: VReg, stride: VReg, name: str) -> VRegBundle:
    out = prog.new_bundle(2, align=2, name=name)
    prog.imad_wide_u32_reg(out, idx, stride, base)
    return out


def _copy_ptr(prog: VRegProgram, src: VRegBundle, name: str) -> VRegBundle:
    dst = prog.new_bundle(2, align=2, name=name)
    prog.mov_reg(dst[0], src[0])
    prog.mov_reg(dst[1], src[1])
    return dst


def _emit_cutlass_sf_row_base_vreg(prog: VRegProgram, v_n_idx: VReg, v_k_fp4: VReg, tag: str) -> VRegBundle:
    """Compute CUTLASS 128x4 swizzled NVFP4 scale row base pointer."""
    v_mt8 = prog.imad_imm(
        prog.new_vreg(f"{tag}_mt8"), prog.shf_r_u32(prog.new_vreg(f"{tag}_mt"), v_n_idx, 7), 8, VRZ
    )
    p_sf_raw = prog.ldc_param("p_w_fp4_sf", width=MemWidth.B64)
    assert isinstance(p_sf_raw, VRegBundle)
    v_sf_base = _ptr_add_reg(prog, p_sf_raw, v_mt8, v_k_fp4, f"{tag}_sf_base")
    v_rsub = prog.lop3_and_imm(prog.new_vreg(f"{tag}_rsub"), v_n_idx, 31)
    v_rblk = prog.shf_r_u32(
        prog.new_vreg(f"{tag}_rblk"), prog.lop3_and_imm(prog.new_vreg(f"{tag}_rrem"), v_n_idx, 127), 5
    )
    v_off = prog.imad_imm(
        prog.new_vreg(f"{tag}_sfo1"), v_rblk, 4, prog.imad_imm(prog.new_vreg(f"{tag}_sfo0"), v_rsub, 16, VRZ)
    )
    prog.imad_wide_u32_imm(v_sf_base, v_off, 1, v_sf_base)
    return v_sf_base


def _emit_sb_select_preds(prog: VRegProgram, v_sb: VReg, tag: str) -> tuple[VPred, VPred]:
    p_hih = prog.isetp_u32_imm(prog.new_pred(f"{tag}_phih"), CmpOp.GE, v_sb, 2)
    p_hib = prog.isetp_u32_imm(
        prog.new_pred(f"{tag}_phib"), CmpOp.NE, prog.lop3_and_imm(prog.new_vreg(f"{tag}_b0"), v_sb, 1), 0
    )
    return p_hih, p_hib


def _emit_extract_ue4m3_scale_vreg(
    prog: VRegProgram, v_sf4: VReg, p_hih: VPred, p_hib: VPred, tag: str
) -> VReg:
    """Select one UE4M3 byte from packed u32 ``v_sf4`` and convert to FP32."""
    v_hp = prog.fsel(
        prog.new_vreg(f"{tag}_hp"),
        prog.f2fp_f16_e4m3(prog.new_vreg(f"{tag}_h1"), v_sf4, hi_half=True),
        prog.f2fp_f16_e4m3(prog.new_vreg(f"{tag}_h0"), v_sf4, hi_half=False),
        p_hih,
    )
    return prog.fsel(
        prog.new_vreg(f"{tag}_sf"),
        prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_f1"), v_hp, hi_half=True),
        prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_f0"), v_hp, hi_half=False),
        p_hib,
    )


def _emit_decode_fp4_vreg(
    prog: VRegProgram, v_w_word: VReg, v_scale: VReg, n_bytes: int, tag: str
) -> list[VReg]:
    out: list[VReg] = []
    for b in range(n_bytes):
        v_src = v_w_word if b == 0 else prog.shf_r_u32(prog.new_vreg(f"{tag}_sh{b}"), v_w_word, b * 8)
        v_h2 = prog.f2fp_f16_e2m1(prog.new_vreg(f"{tag}_h2_{b}"), v_src)
        for hi in (False, True):
            v_w = prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_w_{b}_{int(hi)}"), v_h2, hi_half=hi)
            out.append(prog.fmul(prog.new_vreg(f"{tag}_ws_{b}_{int(hi)}"), v_w, v_scale))
    return out


def _emit_decode_fp8x4_vreg(prog: VRegProgram, v_w_word: VReg, tag: str) -> list[VReg]:
    out: list[VReg] = []
    for pair in (False, True):
        v_h2 = prog.f2fp_f16_e4m3(prog.new_vreg(f"{tag}_h{int(pair)}"), v_w_word, hi_half=pair)
        for hi in (False, True):
            out.append(prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_w{int(pair)}_{int(hi)}"), v_h2, hi_half=hi))
    return out


def _emit_stage_x_rows_vreg(
    prog: VRegProgram,
    m_rows: int,
    *,
    u_desc: VURegBundle,
    v_lane: VReg,
    v_pidx: VRegBundle,
    p_x_base: VRegBundle,
    v_x_row_bytes: VReg,
    v_smem_addr: VReg,
    p_in0: VPred,
    p_in1: VPred,
    v_smem_row_bytes: VReg | None = None,
    row_stride_imm: int = 512,
    p_is_fp4: VPred | None = None,
    always_fwht: bool = False,
    v_m0: VReg | None = None,
    v_m: VReg | None = None,
    pred_store: bool = False,
    tag: str,
) -> None:
    """Gather ``m_rows`` pairs of BF16 activations via ``v_pidx``, optionally FWHT64, store to SMEM."""
    v_xcur = _copy_ptr(prog, p_x_base, f"{tag}_xcur")
    v_scur = prog.mov_reg(prog.new_vreg(f"{tag}_scur"), v_smem_addr) if v_smem_row_bytes is not None else v_smem_addr
    for row in range(m_rows):
        v_r0 = prog.mov_imm(prog.new_vreg(f"{tag}_r0_{row}"), 0)
        v_r1 = prog.mov_imm(prog.new_vreg(f"{tag}_r1_{row}"), 0)
        prog.ldg_e(v_r0, _ptr_add_imm(prog, v_xcur, v_pidx[0], 2, f"{tag}_xa0_{row}"), u_desc, width=MemWidth.U16, pred=p_in0)
        prog.ldg_e(v_r1, _ptr_add_imm(prog, v_xcur, v_pidx[1], 2, f"{tag}_xa1_{row}"), u_desc, width=MemWidth.U16, pred=p_in1)
        v_f0 = prog.prmt_imm(prog.new_vreg(f"{tag}_f0_{row}"), v_r0, 0x1044, VRZ)
        v_f1 = prog.prmt_imm(prog.new_vreg(f"{tag}_f1_{row}"), v_r1, 0x1044, VRZ)
        if always_fwht or p_is_fp4 is not None:
            lbl = f"{tag}_st_{row}"
            if p_is_fp4 is not None:
                prog.bra(lbl, pred=p_is_fp4, neg=True)
            v_ra, v_rb = _emit_rad_sign_flip_vreg(prog, v_f0, v_f1, v_lane, RAD_FWHT64_BASIS.rad_sign_mask)
            v_fa, v_fb = stage_fwht64_warp_pair(prog, v_ra, v_rb, v_lane)
            prog.mov_reg(v_f0, v_fa)
            prog.mov_reg(v_f1, v_fb)
            if p_is_fp4 is not None:
                prog.label(lbl)
        v_pk = prog.f2fp_bf16_pack(prog.new_vreg(f"{tag}_pk_{row}"), v_f1, v_f0)
        off = 0 if v_smem_row_bytes is not None else row * row_stride_imm
        prog.sts_reg(v_scur, v_pk, width=MemWidth.B32, offset=off, pred=(p_in0 if pred_store else None))
        if row + 1 < m_rows:
            p_rv: VPred | None = None
            if v_m0 is not None and v_m is not None:
                p_rv = prog.isetp_u32_reg(
                    prog.new_pred(f"{tag}_prv_{row}"), CmpOp.LT, prog.iadd_imm(prog.new_vreg(f"{tag}_ri_{row}"), v_m0, row + 1), v_m
                )
            prog.imad_wide_u32_imm(v_xcur, v_x_row_bytes, 1, v_xcur, pred=p_rv)
            if v_smem_row_bytes is not None:
                prog.iadd_reg(v_scur, v_scur, v_smem_row_bytes)


def _emit_smem_bf16_dot_vreg(
    prog: VRegProgram,
    v_saddr: VReg,
    v_weights: Sequence[VReg],
    v_accs: Sequence[VReg],
    *,
    v_smem_row_bytes: VReg | None = None,
    row_stride_imm: int = 512,
    tag: str,
) -> None:
    """Load BF16 activations from SMEM and FFMA against ``v_weights`` across rows."""
    elems = len(v_weights)
    n_words = elems // 2
    width = {2: MemWidth.B32, 4: MemWidth.B64, 8: MemWidth.B128}[elems]
    v_cur = prog.mov_reg(prog.new_vreg(f"{tag}_rcur"), v_saddr) if v_smem_row_bytes is not None else v_saddr
    for m, acc in enumerate(v_accs):
        off = 0 if v_smem_row_bytes is not None else m * row_stride_imm
        if n_words == 1:
            v_x = prog.lds_reg(prog.new_vreg(f"{tag}_x1_{m}"), v_cur, width=width, offset=off)
            assert isinstance(v_x, VReg)
            words: Sequence[VReg] = (v_x,)
        else:
            v_xv = prog.new_bundle(n_words, align=n_words, name=f"{tag}_xv_{m}")
            prog.lds_reg(v_xv, v_cur, width=width, offset=off)
            words = v_xv.lanes
        for k, wword in enumerate(words):
            xlo = prog.prmt_imm(prog.new_vreg(f"{tag}_xl_{m}_{k}"), wword, 0x1044, VRZ)
            xhi = prog.prmt_imm(prog.new_vreg(f"{tag}_xh_{m}_{k}"), wword, 0x3244, VRZ)
            prog.ffma(acc, xlo, v_weights[2 * k], acc)
            prog.ffma(acc, xhi, v_weights[2 * k + 1], acc)
        if v_smem_row_bytes is not None and m + 1 < len(v_accs):
            prog.iadd_reg(v_cur, v_cur, v_smem_row_bytes)


def _emit_tier_scale_fold_vreg(
    prog: VRegProgram,
    tier: str,
    u_desc: VURegBundle,
    v_n_idx: VReg,
    v_tier_accs: Sequence[VReg],
    v_accs: Sequence[VReg],
    *,
    in_place: bool = False,
    tag: str,
) -> None:
    if tier == "fp4":
        p_igs = prog.ldc_param("p_w_fp4_inv_gscale", width=MemWidth.B64)
        assert isinstance(p_igs, VRegBundle)
        v_gs = prog.new_bundle(2, align=2, name=f"{tag}_gs")
        prog.ldg_e(v_gs, p_igs, u_desc, width=MemWidth.B64)
        v_sc = prog.fmul(prog.new_vreg(f"{tag}_sc"), v_gs[0], v_gs[1])
    else:
        p_f8s = prog.ldc_param("p_w_fp8_scale", width=MemWidth.B64)
        assert isinstance(p_f8s, VRegBundle)
        v_sc_r = prog.ldg_e(
            prog.new_vreg(f"{tag}_f8s"), _ptr_add_imm(prog, p_f8s, v_n_idx, 4, f"{tag}_f8sa"), u_desc, width=MemWidth.B32
        )
        assert isinstance(v_sc_r, VReg)
        v_sc = v_sc_r
    for src, dst in zip(v_tier_accs, v_accs):
        if in_place:
            prog.fmul(dst, src, v_sc)
        else:
            prog.ffma(dst, src, v_sc, dst)


def _emit_reduce_bias_store_vreg(
    prog: VRegProgram,
    u_desc: VURegBundle,
    v_lane: VReg,
    v_n_idx: VReg,
    v_n_out: VReg,
    v_accs: Sequence[VReg],
    *,
    v_m0: VReg | None = None,
    v_m: VReg | None = None,
    capped: bool = False,
    tag: str,
) -> None:
    """Warp-reduce FP32 accumulators, add optional BF16 bias, optional softcap, store BF16."""
    v_reduced = [stage_warp_reduce_sum(prog, acc) for acc in v_accs]
    prog.exit(pred=prog.isetp_u32_imm(prog.new_pred(f"{tag}_not_l0"), CmpOp.NE, v_lane, 0))

    v_has_bias = prog.ldc_param("has_bias")
    assert isinstance(v_has_bias, VReg)
    prog.bra(f"{tag}_store", pred=prog.isetp_u32_imm(prog.new_pred(f"{tag}_nob"), CmpOp.EQ, v_has_bias, 0))
    p_bias = prog.ldc_param("p_bias", width=MemWidth.B64)
    assert isinstance(p_bias, VRegBundle)
    v_b_u16 = prog.ldg_e(
        prog.new_vreg(f"{tag}_bu16"), _ptr_add_imm(prog, p_bias, v_n_idx, 2, f"{tag}_baddr"), u_desc, width=MemWidth.U16
    )
    assert isinstance(v_b_u16, VReg)
    v_bias = prog.prmt_imm(prog.new_vreg(f"{tag}_bf32"), v_b_u16, 0x1044, VRZ)
    for r in v_reduced:
        prog.fadd(r, r, v_bias)

    prog.label(f"{tag}_store")
    v_inv_sc = v_sc = None
    if capped:
        v_inv_sc_r, v_sc_r = prog.ldc_param("inv_softcap"), prog.ldc_param("softcap")
        assert isinstance(v_inv_sc_r, VReg) and isinstance(v_sc_r, VReg)
        v_inv_sc, v_sc = v_inv_sc_r, v_sc_r

    p_y = prog.ldc_param("p_y", width=MemWidth.B64)
    assert isinstance(p_y, VRegBundle)
    if v_m0 is not None:
        v_y_cur = _ptr_add_reg(prog, p_y, v_m0, prog.imad_imm(prog.new_vreg(f"{tag}_yrb"), v_n_out, 2, VRZ), f"{tag}_ycur")
        prog.imad_wide_u32_imm(v_y_cur, v_n_idx, 2, v_y_cur)
    else:
        v_y_cur = _ptr_add_imm(prog, p_y, v_n_idx, 2, f"{tag}_ycur")

    for row, val in enumerate(v_reduced):
        v_out = val
        if capped:
            assert v_inv_sc is not None and v_sc is not None
            v_out = prog.fmul(
                prog.new_vreg(f"{tag}_sco_{row}"),
                prog.mufu_tanh(prog.new_vreg(f"{tag}_sct_{row}"), prog.fmul(prog.new_vreg(f"{tag}_sci_{row}"), v_out, v_inv_sc)),
                v_sc,
            )
        p_st = (
            prog.isetp_u32_reg(
                prog.new_pred(f"{tag}_pst_{row}"), CmpOp.LT, prog.iadd_imm(prog.new_vreg(f"{tag}_ri_{row}"), v_m0, row), v_m
            )
            if v_m0 is not None and v_m is not None
            else None
        )
        prog.stg_e(v_y_cur, prog.f2fp_bf16_pack(prog.new_vreg(f"{tag}_bf_{row}"), VRZ, v_out), u_desc, width=MemWidth.U16, pred=p_st)
        if row + 1 < len(v_reduced):
            prog.imad_wide_u32_imm(v_y_cur, v_n_out, 2, v_y_cur)
    prog.exit()


@lru_cache(maxsize=8)
def build_block_split_gemv_bf16_cubin(m_unroll: int = 1) -> AssembledCubin:
    """Single-launch SM120 VReg-SASS fused BlockSplit decode GEMV (M=1..4)."""
    if m_unroll not in (1, 2, 3, 4):
        raise ValueError(f"m_unroll must be 1..4, got {m_unroll}")

    kname = f"sass_block_split_gemv_bf16_m{m_unroll}"
    prog = VRegProgram(
        name=kname,
        params=_block_split_params(include_m=False, capped=False),
        user_smem_bytes=0,
        required_block_dim=(BLOCK_SPLIT_THREADS_PER_CTA, 1, 1),
        launch_contract=KernelLaunchContract(
            kernel_name=kname,
            required_block_dim=(BLOCK_SPLIT_THREADS_PER_CTA, 1, 1),
            min_smem_bytes=0,
            smem_bytes_fn=lambda d: m_unroll * block_split_smem_row_bytes(int(d["k_total"])) if "k_total" in d else 0,
            min_ptr_align_bytes=4,
            divisibility_constraints=(("k_fp4", 64), ("k_fp8", 16), ("k_hp", 8)),
        ),
    )

    u_desc, u_smem = prog.ensure_global_desc(), prog.ensure_smem_base()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_warp = prog.shf_r_u32(prog.new_vreg("warp_id"), v_tid, 5)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane"), v_tid, 0x1F)
    v_n_idx = prog.imad_imm(
        prog.new_vreg("n_idx"), prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X), BLOCK_SPLIT_WARPS_PER_CTA, v_warp
    )
    v_n_out, v_k_fp4, v_k_fp8, v_k_hp, v_k_total = (
        prog.ldc_param(k) for k in ("n_out", "k_fp4", "k_fp8", "k_hp", "k_total")
    )
    assert (
        isinstance(v_n_out, VReg) and isinstance(v_k_fp4, VReg)
        and isinstance(v_k_fp8, VReg) and isinstance(v_k_hp, VReg) and isinstance(v_k_total, VReg)
    )

    v_smem_rb = prog.imad_imm(
        prog.new_vreg("smem_rb"),
        prog.lop3_and_imm(prog.new_vreg("smem_a1"), prog.iadd_imm(prog.new_vreg("smem_a0"), v_k_total, 63), 0xFFFFFFC0),
        2, VRZ,
    )

    # PHASE 0: Cooperative CTA prep of X[0..M-1] into SMEM BF16
    v_c0 = prog.imad_imm(prog.new_vreg("prep_c0"), v_warp, 64, VRZ)
    p_perm, p_x = prog.ldc_param("p_perm", width=MemWidth.B64), prog.ldc_param("p_x", width=MemWidth.B64)
    assert isinstance(p_perm, VRegBundle) and isinstance(p_x, VRegBundle)
    v_x_rb = prog.imad_imm(prog.new_vreg("x_rb"), v_k_total, 2, VRZ)

    prog.bra("prep_done", pred=prog.isetp_u32_reg(prog.new_pred("p_prep_skip"), CmpOp.GE, v_c0, v_k_total))
    prog.label("prep_loop")
    v_col = prog.imad_imm(prog.new_vreg("prep_col"), v_lane, 2, v_c0)
    p_inb = prog.isetp_u32_reg(prog.new_pred("p_prep_inb"), CmpOp.LT, v_col, v_k_total)
    v_pidx = prog.new_bundle(2, align=2, name="perm_idx")
    prog.mov_imm(v_pidx[0], 0)
    prog.mov_imm(v_pidx[1], 0)
    prog.ldg_e(v_pidx, _ptr_add_imm(prog, p_perm, v_col, 4, "perm_addr"), u_desc, width=MemWidth.B64, pred=p_inb)
    v_smem_cur = prog.lea_ur(prog.new_vreg("prep_sm"), prog.imad_imm(prog.new_vreg("sm_cb"), v_col, 2, VRZ), u_smem, 0)
    _emit_stage_x_rows_vreg(
        prog, m_unroll, u_desc=u_desc, v_lane=v_lane, v_pidx=v_pidx, p_x_base=p_x,
        v_x_row_bytes=v_x_rb, v_smem_addr=v_smem_cur, p_in0=p_inb, p_in1=p_inb,
        v_smem_row_bytes=v_smem_rb, p_is_fp4=prog.isetp_u32_reg(prog.new_pred("p_is_fp4"), CmpOp.LT, v_c0, v_k_fp4),
        pred_store=True, tag="prep",
    )
    prog.iadd_imm(v_c0, v_c0, BLOCK_SPLIT_WARPS_PER_CTA * 64)
    prog.bra("prep_loop", pred=prog.isetp_u32_reg(prog.new_pred("p_prep_cont"), CmpOp.LT, v_c0, v_k_total))
    prog.label("prep_done")
    prog.bar_sync(0)

    prog.exit(pred=prog.isetp_u32_reg(prog.new_pred("p_oob"), CmpOp.GE, v_n_idx, v_n_out))
    v_accs = [prog.mov_imm(prog.new_vreg(f"acc_{m}"), 0) for m in range(m_unroll)]

    # PHASE 1: Bulk NVFP4 Tier (k_fp4 % 64 == 0)
    prog.bra("tier_fp8", pred=prog.isetp_u32_imm(prog.new_pred("p_no_fp4"), CmpOp.EQ, v_k_fp4, 0))
    p_w_fp4 = prog.ldc_param("p_w_fp4", width=MemWidth.B64)
    assert isinstance(p_w_fp4, VRegBundle)
    v_w_fp4_row = _ptr_add_reg(prog, p_w_fp4, v_n_idx, prog.shf_r_u32(prog.new_vreg("fp4_rb"), v_k_fp4, 1), "w_fp4_row")
    v_num_ktiles = prog.shf_r_u32(prog.new_vreg("num_ktiles"), v_k_fp4, 6)
    v_sf_row = _emit_cutlass_sf_row_base_vreg(prog, v_n_idx, v_k_fp4, "g_fp4")

    v_blk = prog.mov_imm(prog.new_vreg("fp4_blk"), 0)
    v_num_4x = prog.lop3_and_imm(prog.new_vreg("fp4_n4x"), v_num_ktiles, 0xFFFFFFFC)
    prog.bra("fp4_tail_setup", pred=prog.isetp_u32_imm(prog.new_pred("p_skip_4x"), CmpOp.EQ, v_num_4x, 0))
    v_sf_c4 = _ptr_add_imm(prog, v_sf_row, prog.shf_r_u32(prog.new_vreg("b_in4"), v_lane, 3), 512, "sf_c4")
    v_w_c4 = _ptr_add_imm(prog, v_w_fp4_row, v_lane, 4, "w_c4")
    v_sm_c4 = prog.lea_ur(prog.new_vreg("sm_c4"), prog.imad_imm(prog.new_vreg("sm_o4"), v_lane, 16, VRZ), u_smem, 0)
    p_hh4, p_hb4 = _emit_sb_select_preds(
        prog, prog.lop3_and_imm(prog.new_vreg("sb4"), prog.shf_r_u32(prog.new_vreg("sb4s"), v_lane, 1), 3), "fp4_4x"
    )
    prog.label("fp4_loop_4x")
    v_w4 = prog.ldg_e(prog.new_vreg("fp4_w4"), v_w_c4, u_desc, width=MemWidth.B32)
    v_sf4 = prog.ldg_e(prog.new_vreg("fp4_sf4"), v_sf_c4, u_desc, width=MemWidth.B32)
    assert isinstance(v_w4, VReg) and isinstance(v_sf4, VReg)
    _emit_smem_bf16_dot_vreg(
        prog, v_sm_c4,
        _emit_decode_fp4_vreg(prog, v_w4, _emit_extract_ue4m3_scale_vreg(prog, v_sf4, p_hh4, p_hb4, "fp4_4x"), 4, "fp4_4x"),
        v_accs, v_smem_row_bytes=v_smem_rb, tag="fp4_4x",
    )
    prog.iadd_imm(v_blk, v_blk, 4)
    prog.iadd64_imm(v_w_c4, v_w_c4, 128)
    prog.iadd64_imm(v_sf_c4, v_sf_c4, 2048)
    prog.iadd_imm(v_sm_c4, v_sm_c4, 512)
    prog.bra("fp4_loop_4x", pred=prog.isetp_u32_reg(prog.new_pred("p_cont_4x"), CmpOp.LT, v_blk, v_num_4x))

    prog.label("fp4_tail_setup")
    prog.bra("fp4_scale_global", pred=prog.isetp_u32_reg(prog.new_pred("p_no_t1x"), CmpOp.GE, v_blk, v_num_ktiles))
    v_w_c1 = _ptr_add_imm(prog, v_w_fp4_row, prog.imad_imm(prog.new_vreg("w1_off"), v_blk, 32, v_lane), 1, "w_c1")
    v_sf_c1 = _ptr_add_imm(prog, v_sf_row, v_blk, 512, "sf_c1")
    v_sm_c1 = prog.lea_ur(
        prog.new_vreg("sm_c1"),
        prog.imad_imm(prog.new_vreg("sm1_o1"), v_lane, 4, prog.imad_imm(prog.new_vreg("sm1_o0"), v_blk, 128, VRZ)),
        u_smem, 0,
    )
    p_hh1, p_hb1 = _emit_sb_select_preds(prog, prog.shf_r_u32(prog.new_vreg("sb1"), v_lane, 3), "fp4_1x")
    prog.label("fp4_loop_1x")
    v_w1 = prog.ldg_e(prog.new_vreg("fp4_w1"), v_w_c1, u_desc, width=MemWidth.U8)
    v_sf1 = prog.ldg_e(prog.new_vreg("fp4_sf1"), v_sf_c1, u_desc, width=MemWidth.B32)
    assert isinstance(v_w1, VReg) and isinstance(v_sf1, VReg)
    _emit_smem_bf16_dot_vreg(
        prog, v_sm_c1,
        _emit_decode_fp4_vreg(prog, v_w1, _emit_extract_ue4m3_scale_vreg(prog, v_sf1, p_hh1, p_hb1, "fp4_1x"), 1, "fp4_1x"),
        v_accs, v_smem_row_bytes=v_smem_rb, tag="fp4_1x",
    )
    prog.iadd_imm(v_blk, v_blk, 1)
    prog.iadd64_imm(v_w_c1, v_w_c1, 32)
    prog.iadd64_imm(v_sf_c1, v_sf_c1, 512)
    prog.iadd_imm(v_sm_c1, v_sm_c1, 128)
    prog.bra("fp4_loop_1x", pred=prog.isetp_u32_reg(prog.new_pred("p_cont_1x"), CmpOp.LT, v_blk, v_num_ktiles))

    prog.label("fp4_scale_global")
    _emit_tier_scale_fold_vreg(prog, "fp4", u_desc, v_n_idx, v_accs, v_accs, in_place=True, tag="g_fp4")

    # PHASE 2: Mid FP8 Tier
    prog.label("tier_fp8")
    prog.bra("tier_hp", pred=prog.isetp_u32_imm(prog.new_pred("p_no_fp8"), CmpOp.EQ, v_k_fp8, 0))
    v_accs8 = [prog.mov_imm(prog.new_vreg(f"acc8_{m}"), 0) for m in range(m_unroll)]
    p_w_fp8 = prog.ldc_param("p_w_fp8", width=MemWidth.B64)
    assert isinstance(p_w_fp8, VRegBundle)
    v_w_fp8_row = _ptr_add_reg(prog, p_w_fp8, v_n_idx, v_k_fp8, "w_fp8_row")
    v_j8 = prog.mov_imm(prog.new_vreg("fp8_j"), 0)
    v_k8_128 = prog.lop3_and_imm(prog.new_vreg("k8_128"), v_k_fp8, 0xFFFFFF80)
    prog.bra("fp8_tail", pred=prog.isetp_u32_imm(prog.new_pred("p_skip_f8"), CmpOp.EQ, v_k8_128, 0))

    v_w8_c = _ptr_add_imm(prog, v_w_fp8_row, v_lane, 4, "w8_c")
    v_sm8_c = prog.lea_ur(
        prog.new_vreg("sm8_c"),
        prog.imad_imm(prog.new_vreg("sm8_o1"), v_lane, 8, prog.imad_imm(prog.new_vreg("sm8_o0"), v_k_fp4, 2, VRZ)),
        u_smem, 0,
    )
    prog.label("fp8_loop_128")
    v_w8 = prog.ldg_e(prog.new_vreg("fp8_w"), v_w8_c, u_desc, width=MemWidth.B32)
    assert isinstance(v_w8, VReg)
    _emit_smem_bf16_dot_vreg(prog, v_sm8_c, _emit_decode_fp8x4_vreg(prog, v_w8, "fp8_m"), v_accs8, v_smem_row_bytes=v_smem_rb, tag="fp8_m")
    prog.iadd_imm(v_j8, v_j8, 128)
    prog.iadd64_imm(v_w8_c, v_w8_c, 128)
    prog.iadd_imm(v_sm8_c, v_sm8_c, 256)
    prog.bra("fp8_loop_128", pred=prog.isetp_u32_reg(prog.new_pred("p_cont_f8"), CmpOp.LT, v_j8, v_k8_128))

    prog.label("fp8_tail")
    prog.bra("fp8_scale_row", pred=prog.isetp_u32_reg(prog.new_pred("p_f8_tskip"), CmpOp.GE, v_j8, v_k_fp8))
    v_t8c = prog.imad_imm(prog.new_vreg("fp8_tc"), v_lane, 4, v_j8)
    prog.bssy("fp8_tail_reconv")
    prog.bra("fp8_tail_done", pred=prog.isetp_u32_reg(prog.new_pred("p_f8_toob"), CmpOp.GE, v_t8c, v_k_fp8))
    v_wt8 = prog.ldg_e(prog.new_vreg("fp8_tw"), _ptr_add_imm(prog, v_w_fp8_row, v_t8c, 1, "wt8_a"), u_desc, width=MemWidth.B32)
    assert isinstance(v_wt8, VReg)
    v_smt8 = prog.lea_ur(
        prog.new_vreg("smt8_c"),
        prog.imad_imm(prog.new_vreg("smt8_b"), prog.iadd_reg(prog.new_vreg("smt8_k"), v_k_fp4, v_t8c), 2, VRZ),
        u_smem, 0,
    )
    _emit_smem_bf16_dot_vreg(prog, v_smt8, _emit_decode_fp8x4_vreg(prog, v_wt8, "fp8_t"), v_accs8, v_smem_row_bytes=v_smem_rb, tag="fp8_t")
    prog.label("fp8_tail_done")
    prog.bsync()
    prog.label("fp8_tail_reconv")
    prog.label("fp8_scale_row")
    _emit_tier_scale_fold_vreg(prog, "fp8", u_desc, v_n_idx, v_accs8, v_accs, tag="g_fp8")

    # PHASE 3: HP BF16 Tier
    prog.label("tier_hp")
    prog.bra("reduce_store", pred=prog.isetp_u32_imm(prog.new_pred("p_no_hp"), CmpOp.EQ, v_k_hp, 0))
    v_hp_vecs = prog.shf_r_u32(prog.new_vreg("hp_vecs"), v_k_hp, 3)
    p_w_hp = prog.ldc_param("p_w_hp", width=MemWidth.B64)
    assert isinstance(p_w_hp, VRegBundle)
    v_whp_c = _ptr_add_reg(prog, p_w_hp, v_n_idx, prog.imad_imm(prog.new_vreg("hp_rb"), v_k_hp, 2, VRZ), "whp_c")
    prog.imad_wide_u32_imm(v_whp_c, v_lane, 16, v_whp_c)
    v_hp_sm = prog.lea_ur(
        prog.new_vreg("hp_sm"),
        prog.imad_imm(
            prog.new_vreg("hp_sm1"), v_lane, 16,
            prog.imad_imm(prog.new_vreg("hp_sm0"), prog.iadd_reg(prog.new_vreg("hp_k0"), v_k_fp4, v_k_fp8), 2, VRZ),
        ),
        u_smem, 0,
    )
    v_hp_vec = prog.mov_reg(prog.new_vreg("hp_vec"), v_lane)
    prog.bssy("hp_reconv")
    prog.bra("hp_done", pred=prog.isetp_u32_reg(prog.new_pred("p_hp_skip"), CmpOp.GE, v_hp_vec, v_hp_vecs))
    prog.label("hp_loop")
    v_whp4 = prog.new_bundle(4, align=4, name="whp4")
    prog.ldg_e(v_whp4, v_whp_c, u_desc, width=MemWidth.B128)
    v_hp_w = [prog.prmt_imm(prog.new_vreg(f"hp_w{k}_{i}"), v_whp4[k], imm, VRZ) for k in range(4) for i, imm in enumerate((0x1044, 0x3244))]
    _emit_smem_bf16_dot_vreg(prog, v_hp_sm, v_hp_w, v_accs, v_smem_row_bytes=v_smem_rb, tag="hp")
    prog.iadd64_imm(v_whp_c, v_whp_c, 512)
    prog.iadd_imm(v_hp_sm, v_hp_sm, 512)
    prog.iadd_imm(v_hp_vec, v_hp_vec, 32)
    prog.bra("hp_loop", pred=prog.isetp_u32_reg(prog.new_pred("p_hp_cont"), CmpOp.LT, v_hp_vec, v_hp_vecs))
    prog.label("hp_done")
    prog.bsync()
    prog.label("hp_reconv")

    prog.label("reduce_store")
    _emit_reduce_bias_store_vreg(prog, u_desc, v_lane, v_n_idx, v_n_out, v_accs, tag="gemv")
    return prog.assemble()


def build_vreg_block_split_codec_cubin(
    weight_codec: CodecExpr,
    *,
    name: str | None = None,
    activation: str | None = None,
    skip_fwht: bool = False,
    softcap: float = 0.0,
    max_regs: int = 252,
) -> AssembledCubin:
    """Compile an arbitrary ``BlockSplitSum`` (or general ``CodecExpr``) decode GEMV via ``VRegProgram``."""
    if name is None:
        sig = f"{weight_codec!r}|{activation or ''}|{int(skip_fwht)}|{float(softcap):.6g}"
        name = f"sass_vreg_bs_codec_{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:12]}"
    return compose_vreg_codec_gemv_cubin(
        name, weight_codec, activation=activation, skip_fwht=skip_fwht, softcap=softcap, max_regs=max_regs
    )


def _emit_tiled_dot_vreg(
    prog: VRegProgram,
    tier: str,
    elems: int,
    offset: int,
    *,
    u_desc: VURegBundle,
    u_smem: VUReg,
    v_lane: VReg,
    v_n_idx: VReg,
    v_n_out: VReg,
    v_k_tier: VReg,
    v_tile_k: VReg,
    v_w_base: VRegBundle,
    v_sf_base: VRegBundle | None,
    v_target_accs: Sequence[VReg],
) -> None:
    """Load and decode one vector per lane, then reuse it across the row tile."""
    label = f"{tier}_{elems}x_{offset}"
    v_lcol = prog.imad_imm(prog.new_vreg(f"{label}_lc0"), v_lane, elems, VRZ)
    if offset:
        v_lcol = prog.iadd_imm(prog.new_vreg(f"{label}_lc1"), v_lcol, offset)
    v_tcol = prog.iadd_reg(prog.new_vreg(f"{label}_tc"), v_tile_k, v_lcol)

    prog.bssy(f"{label}_joined")
    prog.bra(f"{label}_done", pred=prog.isetp_u32_reg(prog.new_pred(f"{label}_oobn"), CmpOp.GE, v_n_idx, v_n_out))
    prog.bra(f"{label}_done", pred=prog.isetp_u32_reg(prog.new_pred(f"{label}_oobk"), CmpOp.GE, v_tcol, v_k_tier))

    if tier == "fp4":
        assert v_sf_base is not None
        v_wa = _ptr_add_imm(prog, v_w_base, prog.shf_r_u32(prog.new_vreg(f"{label}_wb"), v_tcol, 1), 1, f"{label}_wa")
        v_ww = prog.ldg_e(prog.new_vreg(f"{label}_ww"), v_wa, u_desc, width=MemWidth.B32)
        assert isinstance(v_ww, VReg)
        v_sfa = _ptr_add_imm(prog, v_sf_base, prog.shf_r_u32(prog.new_vreg(f"{label}_kb"), v_tcol, 6), 512, f"{label}_sfa")
        v_sb = prog.lop3_and_imm(prog.new_vreg(f"{label}_sb1"), prog.shf_r_u32(prog.new_vreg(f"{label}_sb0"), v_tcol, 4), 3)
        prog.imad_wide_u32_imm(v_sfa, v_sb, 1, v_sfa)
        v_sf8 = prog.ldg_e(prog.new_vreg(f"{label}_sf8"), v_sfa, u_desc, width=MemWidth.U8)
        assert isinstance(v_sf8, VReg)
        v_sc = prog.hadd2_f32_cvt(prog.new_vreg(f"{label}_sc"), prog.f2fp_f16_e4m3(prog.new_vreg(f"{label}_sfh"), v_sf8))
        v_weights = _emit_decode_fp4_vreg(prog, v_ww, v_sc, 4, label)
    elif tier == "fp8":
        v_ww = prog.ldg_e(prog.new_vreg(f"{label}_ww"), _ptr_add_imm(prog, v_w_base, v_tcol, 1, f"{label}_wa"), u_desc, width=MemWidth.B32)
        assert isinstance(v_ww, VReg)
        v_weights = _emit_decode_fp8x4_vreg(prog, v_ww, label)
    elif elems == 8:
        v_w4 = prog.new_bundle(4, align=4, name=f"{label}_w4")
        prog.ldg_e(v_w4, _ptr_add_imm(prog, v_w_base, v_tcol, 2, f"{label}_wa"), u_desc, width=MemWidth.B128)
        v_weights = [prog.prmt_imm(prog.new_vreg(f"{label}_w{p}_{i}"), v_w4[p], imm, VRZ) for p in range(4) for i, imm in enumerate((0x1044, 0x3244))]
    else:
        v_wa = _ptr_add_imm(prog, v_w_base, v_tcol, 2, f"{label}_wa")
        v_w0 = prog.ldg_e(prog.new_vreg(f"{label}_wr0"), v_wa, u_desc, width=MemWidth.U16)
        assert isinstance(v_w0, VReg)
        p_in1 = prog.isetp_u32_reg(prog.new_pred(f"{label}_in1"), CmpOp.LT, prog.iadd_imm(prog.new_vreg(f"{label}_tc1"), v_tcol, 1), v_k_tier)
        v_w1 = prog.mov_imm(prog.new_vreg(f"{label}_wr1"), 0)
        prog.ldg_e(v_w1, v_wa, u_desc, width=MemWidth.U16, offset=2, pred=p_in1)
        v_weights = [
            prog.prmt_imm(prog.new_vreg(f"{label}_w0"), v_w0, 0x1044, VRZ),
            prog.prmt_imm(prog.new_vreg(f"{label}_w1"), v_w1, 0x1044, VRZ),
        ]

    v_sa = prog.lea_ur(prog.new_vreg(f"{label}_sa"), prog.imad_imm(prog.new_vreg(f"{label}_sb"), v_lcol, 2, VRZ), u_smem, 0)
    _emit_smem_bf16_dot_vreg(prog, v_sa, v_weights, v_target_accs, row_stride_imm=512, tag=label)
    prog.label(f"{label}_done")
    prog.bsync()
    prog.label(f"{label}_joined")


@lru_cache(maxsize=16)
def build_block_split_tiled_sass_cubin(m_tile: int = 8, softcap: float = 0.0) -> AssembledCubin:
    """Emit a 256-column SMEM-tiled VReg-SASS BlockSplit GEMM reusing weights across ``m_tile`` rows."""
    if m_tile not in BLOCK_SPLIT_TILED_ROWS:
        raise ValueError(f"Unsupported BlockSplit row tile {m_tile}")
    capped = softcap > 0.0
    kname = f"sass_block_split_tiled_m{m_tile}" + ("_softcap" if capped else "")
    prog = VRegProgram(
        name=kname,
        params=_block_split_params(include_m=True, capped=capped),
        user_smem_bytes=BLOCK_SPLIT_K_TILE * 2 * m_tile,
        required_block_dim=(BLOCK_SPLIT_TILED_WARPS * 32, 1, 1),
        launch_contract=KernelLaunchContract(
            kernel_name=kname,
            required_block_dim=(BLOCK_SPLIT_TILED_WARPS * 32, 1, 1),
            min_smem_bytes=0,
            min_ptr_align_bytes=4,
            divisibility_constraints=(("k_fp4", 64), ("k_fp8", 16)),
        ),
    )

    u_desc, u_smem = prog.ensure_global_desc(), prog.ensure_smem_base()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_warp = prog.shf_r_u32(prog.new_vreg("warp_id"), v_tid, 5)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane"), v_tid, 31)
    v_n_idx = prog.imad_imm(
        prog.new_vreg("n_idx"), prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X), BLOCK_SPLIT_TILED_WARPS, v_warp
    )
    v_n_out, v_k_total, v_m = (prog.ldc_param(k) for k in ("n_out", "k_total", "m"))
    p_perm, p_x = prog.ldc_param("p_perm", width=MemWidth.B64), prog.ldc_param("p_x", width=MemWidth.B64)
    assert (
        isinstance(v_n_out, VReg) and isinstance(v_k_total, VReg) and isinstance(v_m, VReg)
        and isinstance(p_perm, VRegBundle) and isinstance(p_x, VRegBundle)
    )

    v_k_offset = prog.mov_imm(prog.new_vreg("k_offset"), 0)
    v_x_rb = prog.imad_imm(prog.new_vreg("x_rb"), v_k_total, 2, VRZ)
    v_m0 = prog.imad_imm(prog.new_vreg("m0"), prog.s2r(prog.new_vreg("ctay"), SpecialReg.CTAID_Y), m_tile, VRZ)
    p_x_tile = _ptr_add_reg(prog, p_x, v_m0, v_x_rb, "p_x_tile")
    v_accs = [prog.mov_imm(prog.new_vreg(f"acc_{r}"), 0) for r in range(m_tile)]

    for tier, elems in (("fp4", 8), ("fp8", 4), ("hp", 8)):
        v_k_tier = prog.ldc_param(f"k_{tier}")
        assert isinstance(v_k_tier, VReg)
        prog.bra(f"{tier}_end", pred=prog.isetp_u32_imm(prog.new_pred(f"{tier}_zero"), CmpOp.EQ, v_k_tier, 0))
        p_w_raw = prog.ldc_param(f"p_w_{tier}", width=MemWidth.B64)
        assert isinstance(p_w_raw, VRegBundle)

        v_sf_base: VRegBundle | None = None
        if tier == "fp4":
            v_w_base = _ptr_add_reg(prog, p_w_raw, v_n_idx, prog.shf_r_u32(prog.new_vreg("fp4_rb"), v_k_tier, 1), "w_fp4_b")
            v_sf_base = _emit_cutlass_sf_row_base_vreg(prog, v_n_idx, v_k_tier, "t_fp4")
        else:
            v_w_base = _ptr_add_reg(
                prog, p_w_raw, v_n_idx, prog.imad_imm(prog.new_vreg(f"{tier}_rb"), v_k_tier, 2 if tier == "hp" else 1, VRZ), f"w_{tier}_b"
            )

        v_tier_accs = [prog.mov_imm(prog.new_vreg(f"{tier}_acc_{r}"), 0) for r in range(m_tile)] if tier != "hp" else v_accs
        v_tile_k = prog.mov_imm(prog.new_vreg(f"{tier}_tk"), 0)
        prog.label(f"{tier}_tile")

        v_lcol = prog.imad_imm(prog.new_vreg(f"{tier}_lc"), v_lane, 2, prog.imad_imm(prog.new_vreg(f"{tier}_lc0"), v_warp, 64, VRZ))
        v_tcol = prog.iadd_reg(prog.new_vreg(f"{tier}_tc"), v_lcol, v_tile_k)
        p_in0 = prog.isetp_u32_reg(prog.new_pred(f"{tier}_in0"), CmpOp.LT, v_tcol, v_k_tier)
        p_in1 = (
            prog.isetp_u32_reg(prog.new_pred("hp_in1"), CmpOp.LT, prog.iadd_imm(prog.new_vreg("hp_tc1"), v_tcol, 1), v_k_tier)
            if tier == "hp"
            else p_in0
        )
        v_paddr = _ptr_add_imm(prog, p_perm, prog.iadd_reg(prog.new_vreg(f"{tier}_pc"), v_tcol, v_k_offset), 4, f"{tier}_pa")
        v_pidx = prog.new_bundle(2, align=2, name=f"{tier}_pi")
        prog.mov_imm(v_pidx[0], 0)
        prog.mov_imm(v_pidx[1], 0)
        if tier == "hp":
            prog.ldg_e(v_pidx[0], v_paddr, u_desc, width=MemWidth.B32, pred=p_in0)
            prog.ldg_e(v_pidx[1], v_paddr, u_desc, width=MemWidth.B32, offset=4, pred=p_in1)
        else:
            prog.ldg_e(v_pidx, v_paddr, u_desc, width=MemWidth.B64, pred=p_in0)
        v_saddr = prog.lea_ur(prog.new_vreg(f"{tier}_sa"), prog.imad_imm(prog.new_vreg(f"{tier}_sb"), v_lcol, 2, VRZ), u_smem, 0)
        _emit_stage_x_rows_vreg(
            prog, m_tile, u_desc=u_desc, v_lane=v_lane, v_pidx=v_pidx, p_x_base=p_x_tile,
            v_x_row_bytes=v_x_rb, v_smem_addr=v_saddr, p_in0=p_in0, p_in1=p_in1,
            row_stride_imm=512, always_fwht=(tier == "fp4"), v_m0=v_m0, v_m=v_m, tag=f"t_{tier}",
        )
        prog.bar_sync(0)

        if tier == "hp":
            prog.bra(
                "hp_unaligned_dot",
                pred=prog.isetp_u32_imm(prog.new_pred("hp_unal"), CmpOp.NE, prog.lop3_and_imm(prog.new_vreg("hp_rem"), v_k_tier, 7), 0),
            )
        for offset in range(0, BLOCK_SPLIT_K_TILE, elems * 32):
            _emit_tiled_dot_vreg(
                prog, tier, elems, offset, u_desc=u_desc, u_smem=u_smem, v_lane=v_lane,
                v_n_idx=v_n_idx, v_n_out=v_n_out, v_k_tier=v_k_tier, v_tile_k=v_tile_k,
                v_w_base=v_w_base, v_sf_base=v_sf_base, v_target_accs=v_tier_accs,
            )
        if tier == "hp":
            prog.bra("hp_tile_barrier")
            prog.label("hp_unaligned_dot")
            for offset in range(0, BLOCK_SPLIT_K_TILE, 64):
                _emit_tiled_dot_vreg(
                    prog, tier, 2, offset, u_desc=u_desc, u_smem=u_smem, v_lane=v_lane,
                    v_n_idx=v_n_idx, v_n_out=v_n_out, v_k_tier=v_k_tier, v_tile_k=v_tile_k,
                    v_w_base=v_w_base, v_sf_base=None, v_target_accs=v_tier_accs,
                )
            prog.label("hp_tile_barrier")

        prog.bar_sync(0)
        prog.iadd_imm(v_tile_k, v_tile_k, BLOCK_SPLIT_K_TILE)
        prog.bra(f"{tier}_tile", pred=prog.isetp_u32_reg(prog.new_pred(f"{tier}_tc"), CmpOp.LT, v_tile_k, v_k_tier))
        if tier != "hp":
            prog.bra(f"{tier}_end", pred=prog.isetp_u32_reg(prog.new_pred(f"{tier}_oobsc"), CmpOp.GE, v_n_idx, v_n_out))
            _emit_tier_scale_fold_vreg(prog, tier, u_desc, v_n_idx, v_tier_accs, v_accs, tag=f"t_{tier}")
        prog.label(f"{tier}_end")
        prog.iadd_reg(v_k_offset, v_k_offset, v_k_tier)

    prog.exit(pred=prog.isetp_u32_reg(prog.new_pred("t_exit_n"), CmpOp.GE, v_n_idx, v_n_out))
    _emit_reduce_bias_store_vreg(
        prog, u_desc, v_lane, v_n_idx, v_n_out, v_accs, v_m0=v_m0, v_m=v_m, capped=capped, tag="tiled"
    )
    return prog.assemble()


__all__ = [
    "BLOCK_SPLIT_K_TILE",
    "BLOCK_SPLIT_SASS_MAX_K",
    "BLOCK_SPLIT_THREADS_PER_CTA",
    "BLOCK_SPLIT_TILED_ROWS",
    "BLOCK_SPLIT_TILED_WARPS",
    "BLOCK_SPLIT_WARPS_PER_CTA",
    "block_split_max_k_for_node",
    "block_split_smem_row_bytes",
    "build_block_split_gemv_bf16_cubin",
    "build_block_split_tiled_sass_cubin",
    "build_vreg_block_split_codec_cubin",
]
