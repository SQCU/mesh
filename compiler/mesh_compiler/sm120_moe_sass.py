# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure ragged SM120 NVFP4 grouped-MoE fragment lowering via VRegProgram & IndirectGridSpec."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import struct

from .hardware_model import NodeArch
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
    emit_extract_ue4m3_scale_vreg,
    stage_warp_reduce_sum,
)
from .solver_dispatch import IndirectGridSpec

MOE_SASS_WARPS_PER_CTA = 8
MOE_SASS_THREADS_PER_CTA = MOE_SASS_WARPS_PER_CTA * 32
MOE_SASS_MAX_POST_ROWS = 4096
MOE_SASS_SUPPORTED_ACTIVATIONS = ("gelu_tanh", "silu", "relu2")

_MOE_TILE_ROWS = 4
_MOE_TILE_WORDS = 2 + _MOE_TILE_ROWS
_MOE_PANEL_K = 2048

_F32_ONE = struct.unpack("<I", struct.pack("<f", 1.0))[0]
_F32_HALF = struct.unpack("<I", struct.pack("<f", 0.5))[0]
_F32_GELU_C0 = struct.unpack("<I", struct.pack("<f", 0.044715))[0]
_F32_GELU_C1 = struct.unpack("<I", struct.pack("<f", 0.7978845608028654))[0]
_ACT_SUFFIX = {"gelu_tanh": "geglu", "silu": "swiglu", "relu2": "relu2"}


class MoeExecCodomain(str, Enum):
    """Ragged MoE execution codomain."""

    SIMD_GEMV = "SIMD_GEMV"
    GROUPED_SMALL_ME = "GROUPED_SMALL_ME"
    MPP_FP4 = "MPP_FP4"

    @property
    def accepted_input_dtypes(self) -> tuple[str, ...]:
        return ("nvfp4",) if self is MoeExecCodomain.MPP_FP4 else ("bf16",)

    @property
    def numerics_variant(self) -> str:
        return "W4A4" if self is MoeExecCodomain.MPP_FP4 else "W4A16"


@dataclass(frozen=True)
class MoeGroupedWorkspaceLayout:
    """Static page-table byte offsets for ragged grouped-MoE indirect dispatch."""

    max_slots: int
    h: int
    i: int
    tiles_offset: int
    num_tiles_offset: int
    inter_offset: int
    fc2_slots_offset: int
    total_bytes: int

    @classmethod
    def build(cls, m_post_max: int, topk: int, h: int, i: int) -> MoeGroupedWorkspaceLayout:
        cap = max(1, int(m_post_max) * int(topk))
        off = 0
        offs: list[int] = []
        for nbytes in (cap * _MOE_TILE_WORDS * 4, 4, cap * i * 2, cap * h * 4):
            off = (off + 255) & ~255
            offs.append(off)
            off += nbytes
        return cls(cap, h, i, offs[0], offs[1], offs[2], offs[3], (off + 255) & ~255)


def build_moe_indirect_grid_spec(
    *,
    num_tiles_edge: str,
    tiles_edge: str,
    out_dim: int,
    max_active_tiles: int,
    offset_bytes: int = 0,
) -> IndirectGridSpec:
    """Build zero-host-readback IndirectGridSpec for ragged MoE grouped contraction."""
    grid_x = max(1, (int(out_dim) + MOE_SASS_WARPS_PER_CTA - 1) // MOE_SASS_WARPS_PER_CTA)
    return IndirectGridSpec(
        indirect_edge=num_tiles_edge,
        offset_bytes=offset_bytes,
        max_grid=(grid_x, max(1, int(max_active_tiles)), 1),
        ragged_offsets_edge=tiles_edge,
    )


def moe_max_dim_for_node(node: NodeArch) -> int:
    """Derive max single-vector BF16 SMEM dim strictly from NodeArch shared memory."""
    smem_cap = max(4096, int(getattr(node, "max_smem_per_block_bytes", 49152)))
    return ((smem_cap // 2) // 64) * 64


def moe_sass_smem_bytes(dim: int) -> int:
    """Dynamic SMEM bytes for caching a single BF16 activation vector of length dim."""
    return ((int(dim) + 63) // 64) * 128


def _normalize_moe_activation(activation: str) -> str:
    act = activation.strip().lower()
    if act not in MOE_SASS_SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported MoE activation {activation!r}; expected {MOE_SASS_SUPPORTED_ACTIVATIONS}")
    return act


def _emit_gated_activation_vreg(prog: VRegProgram, v_gate: VReg, v_up: VReg, activation: str, tag: str = "act") -> VReg:
    act = _normalize_moe_activation(activation)
    if act == "gelu_tanh":
        g2 = prog.fmul(prog.new_vreg(f"{tag}_g2"), v_gate, v_gate)
        poly = prog.ffma(prog.new_vreg(f"{tag}_p"), prog.fmul(prog.new_vreg(f"{tag}_g3"), g2, v_gate), prog.mov_imm(prog.new_vreg(), _F32_GELU_C0), v_gate)
        th = prog.mufu_tanh(prog.new_vreg(f"{tag}_th"), prog.fmul_imm(prog.new_vreg(), poly, _F32_GELU_C1))
        sp = prog.fadd(prog.new_vreg(), th, prog.mov_imm(prog.new_vreg(), _F32_ONE))
        return prog.fmul(prog.new_vreg(f"{tag}_out"), prog.fmul(prog.new_vreg(), prog.fmul_imm(prog.new_vreg(), v_gate, _F32_HALF), sp), v_up)
    if act == "silu":
        hg = prog.fmul_imm(prog.new_vreg(f"{tag}_hg"), v_gate, _F32_HALF)
        sp = prog.fadd(prog.new_vreg(), prog.mufu_tanh(prog.new_vreg(), hg), prog.mov_imm(prog.new_vreg(), _F32_ONE))
        return prog.fmul(prog.new_vreg(f"{tag}_out"), prog.fmul(prog.new_vreg(), hg, sp), v_up)
    pos = prog.fmnmx(prog.new_vreg(f"{tag}_pos"), v_gate, VRZ, is_max=True)
    return prog.fmul(prog.new_vreg(f"{tag}_out"), prog.fmul(prog.new_vreg(), pos, pos), v_up)


def _emit_cutlass_sf_row_offset_vreg(prog: VRegProgram, v_row: VReg, v_num_ktiles: VReg, tag: str) -> VReg:
    mtile = prog.shf_r_u32(prog.new_vreg(f"{tag}_mt"), v_row, 7)
    off = prog.imad_imm(prog.new_vreg(), prog.imad_reg(prog.new_vreg(), mtile, v_num_ktiles, VRZ), 512, VRZ)
    off = prog.imad_imm(prog.new_vreg(), prog.lop3_and_imm(prog.new_vreg(), v_row, 31), 16, off)
    rblk = prog.shf_r_u32(prog.new_vreg(), prog.lop3_and_imm(prog.new_vreg(), v_row, 127), 5)
    return prog.imad_imm(prog.new_vreg(f"{tag}_sfo"), rblk, 4, off)


def _emit_grouped_weight_decode_vreg(
    prog: VRegProgram, v_w_cur: VRegBundle, v_sf_cur: VRegBundle, u_desc: VURegBundle,
    p_hi_h: VPred, p_hi_b: VPred, *, pairs: int, tag: str,
) -> tuple[VReg, list[tuple[VReg, VReg]]]:
    packed = prog.ldg_e(prog.new_vreg(f"{tag}_pk"), v_w_cur, u_desc, width=MemWidth.B32 if pairs == 4 else MemWidth.U8)
    sf_word = prog.ldg_e(prog.new_vreg(f"{tag}_sf"), v_sf_cur, u_desc, width=MemWidth.B32)
    assert isinstance(packed, VReg) and isinstance(sf_word, VReg)
    scale = emit_extract_ue4m3_scale_vreg(prog, sf_word, p_hi_h, p_hi_b, f"{tag}_sc")
    weights: list[tuple[VReg, VReg]] = []
    for pair in range(pairs):
        src = packed if pair == 0 else prog.shf_r_u32(prog.new_vreg(), packed, 8 * pair)
        h2 = prog.f2fp_f16_e2m1(prog.new_vreg(), src)
        weights.append((prog.hadd2_f32_cvt(prog.new_vreg(), h2, hi_half=False), prog.hadd2_f32_cvt(prog.new_vreg(), h2, hi_half=True)))
    return scale, weights


def _emit_grouped_panel_dot_vreg(
    prog: VRegProgram, *, fc1: bool, pairs: int, u_desc: VURegBundle, u_smem: VUReg,
    v_lane: VReg, v_tile_count: VReg, v_smem_slot_stride: VReg, v_panel_start: VReg,
    v_ktile: VReg, v_ktile_limit: VReg, w_bases: list[VRegBundle], sf_bases: list[VRegBundle], v_accs: list[list[VReg]],
) -> None:
    label = f"dot_{pairs}x"
    num_rows = 2 if fc1 else 1
    prog.bra(f"{label}_done", pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.GE, v_ktile, v_ktile_limit))
    lsft = prog.shf_r_u32(prog.new_vreg(), v_lane, 3) if pairs == 4 else prog.mov_imm(prog.new_vreg(), 0)
    sf_tile = prog.iadd_reg(prog.new_vreg(), v_ktile, lsft)
    w_off = prog.imad_imm(prog.new_vreg(), v_ktile, 32, prog.imad_imm(prog.new_vreg(), v_lane, pairs, VRZ))
    w_curs = [prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), w_off, 1, w_bases[r]) for r in range(num_rows)]
    sf_curs = [prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), sf_tile, 512, sf_bases[r]) for r in range(num_rows)]

    smem_cur = prog.iadd_reg(prog.new_vreg(), v_ktile, v_panel_start, neg_b=True)
    prog.imad_imm(smem_cur, smem_cur, 128, VRZ)
    prog.imad_imm(smem_cur, v_lane, 4 * pairs, smem_cur)
    prog.lea_ur(smem_cur, smem_cur, u_smem, 0)

    sb = prog.lop3_and_imm(prog.new_vreg(), prog.shf_r_u32(prog.new_vreg(), v_lane, 1 if pairs == 4 else 3), 3)
    p_hi_h = prog.isetp_u32_imm(prog.new_pred(), CmpOp.GE, sb, 2)
    p_hi_b = prog.isetp_u32_imm(prog.new_pred(), CmpOp.NE, prog.lop3_and_imm(prog.new_vreg(), sb, 1), 0)

    prog.label(label)
    rscales, rweights = zip(*[_emit_grouped_weight_decode_vreg(prog, w_curs[r], sf_curs[r], u_desc, p_hi_h, p_hi_b, pairs=pairs, tag=f"{label}_r{r}") for r in range(num_rows)])
    ssmem = prog.mov_reg(prog.new_vreg(), smem_cur)
    for slot in range(_MOE_TILE_ROWS):
        if slot:
            prog.bra(f"{label}_adv", pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.LE, v_tile_count, slot))
            prog.iadd_reg(ssmem, ssmem, v_smem_slot_stride)
        if pairs == 4:
            xv = prog.lds_reg(prog.new_bundle(4, align=4), ssmem, width=MemWidth.B128)
            assert isinstance(xv, VRegBundle)
            dots = [prog.mov_imm(prog.new_vreg(), 0) for _ in range(num_rows)]
            for pair in range(4):
                x0 = prog.prmt_imm(prog.new_vreg(), xv[pair], 0x1044, VRZ)
                x1 = prog.prmt_imm(prog.new_vreg(), xv[pair], 0x3244, VRZ)
                for r in range(num_rows):
                    w0, w1 = rweights[r][pair]
                    prog.ffma(dots[r], x0, w0, dots[r])
                    prog.ffma(dots[r], x1, w1, dots[r])
            for r in range(num_rows):
                prog.ffma(v_accs[r][slot], dots[r], rscales[r], v_accs[r][slot])
        else:
            xw = prog.lds_reg(prog.new_vreg(), ssmem, width=MemWidth.B32)
            assert isinstance(xw, VReg)
            x0, x1 = prog.prmt_imm(prog.new_vreg(), xw, 0x1044, VRZ), prog.prmt_imm(prog.new_vreg(), xw, 0x3244, VRZ)
            for r in range(num_rows):
                w0, w1 = rweights[r][0]
                d = prog.ffma(prog.new_vreg(), x1, w1, prog.fmul(prog.new_vreg(), x0, w0))
                prog.ffma(v_accs[r][slot], d, rscales[r], v_accs[r][slot])
    prog.label(f"{label}_adv")
    for r in range(num_rows):
        prog.iadd64_imm(w_curs[r], w_curs[r], 32 * pairs)
        prog.iadd64_imm(sf_curs[r], sf_curs[r], 512 * pairs)
    prog.iadd_imm(smem_cur, smem_cur, 128 * pairs)
    prog.iadd_imm(v_ktile, v_ktile, pairs)
    prog.bra(label, pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.LT, v_ktile, v_ktile_limit))
    prog.label(f"{label}_done")


@lru_cache(maxsize=8)
def build_moe_nvfp4_grouped_cubin(fc1: bool = True, activation: str = "gelu_tanh") -> AssembledCubin:
    """Assemble ragged grouped SM120 NVFP4 MoE FC1 (with gated activation) or FC2 cubin."""
    act = _normalize_moe_activation(activation)
    num_rows = 2 if fc1 else 1
    ptrs = ["p_in", "p_out", "p_tiles", "p_num_tiles", "p_w", "p_sf"] + (["p_alpha", "p_gscale"] if fc1 else [])
    prog = VRegProgram(
        name=f"sass_moe_nvfp4_grouped_fc1_{_ACT_SUFFIX[act]}" if fc1 else "sass_moe_nvfp4_grouped_fc2",
        params=[KernelParam(n, "u64") for n in ptrs] + [KernelParam(n, "u32") for n in ("in_dim", "out_dim", "sf_expert_stride", "slot_div_magic")],
        required_block_dim=(MOE_SASS_THREADS_PER_CTA, 1, 1),
    )
    u_desc = prog.ensure_global_desc()
    tile_id = prog.s2r(prog.new_vreg("tile_id"), SpecialReg.CTAID_Y)
    p_nt = prog.ldc_param("p_num_tiles", width=MemWidth.B64)
    assert isinstance(p_nt, VRegBundle)
    nt = prog.ldg_e(prog.new_vreg("num_tiles"), p_nt, u_desc, width=MemWidth.B32)
    assert isinstance(nt, VReg)
    prog.exit(pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.GE, tile_id, nt))

    p_tiles = prog.ldc_param("p_tiles", width=MemWidth.B64)
    assert isinstance(p_tiles, VRegBundle)
    tptr = prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), tile_id, 4 * _MOE_TILE_WORDS, p_tiles)
    expert = prog.ldg_e(prog.new_vreg("expert"), tptr, u_desc, width=MemWidth.B32)
    tcnt = prog.ldg_e(prog.new_vreg("tile_count"), tptr, u_desc, width=MemWidth.B32, offset=4)
    dmagic = prog.ldc_param("slot_div_magic")
    assert isinstance(expert, VReg) and isinstance(tcnt, VReg) and isinstance(dmagic, VReg)
    p_dz = prog.isetp_u32_imm(prog.new_pred(), CmpOp.EQ, dmagic, 0)

    v_slots = [prog.mov_imm(prog.new_vreg(f"slot_{s}"), 0) for s in range(_MOE_TILE_ROWS)]
    v_in_rows = [prog.mov_imm(prog.new_vreg(f"in_row_{s}"), 0) for s in range(_MOE_TILE_ROWS)] if fc1 else v_slots
    v_accs = [[prog.mov_imm(prog.new_vreg(f"acc_{r}_{s}"), 0) for s in range(_MOE_TILE_ROWS)] for r in range(num_rows)]
    for s in range(_MOE_TILE_ROWS):
        prog.bra("slots_loaded", pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.LE, tcnt, s))
        prog.ldg_e(v_slots[s], tptr, u_desc, width=MemWidth.B32, offset=8 + 4 * s)
        if fc1:
            prod = prog.imad_wide_u32_reg(prog.new_bundle(2, align=2), v_slots[s], dmagic, VRZ)
            prog.mov_reg(v_in_rows[s], prod[1])
            prog.mov_reg(v_in_rows[s], v_slots[s], pred=p_dz)
    prog.label("slots_loaded")

    u_smem = prog.ensure_smem_base()
    tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    lane = prog.lop3_and_imm(prog.new_vreg("lane"), tid, 31)
    out_row = prog.imad_imm(prog.new_vreg("out_row"), prog.s2r(prog.new_vreg(), SpecialReg.CTAID_X), MOE_SASS_WARPS_PER_CTA, prog.shf_r_u32(prog.new_vreg(), tid, 5))
    in_dim, out_dim, sf_stride = prog.ldc_param("in_dim"), prog.ldc_param("out_dim"), prog.ldc_param("sf_expert_stride")
    p_w, p_sf = prog.ldc_param("p_w", width=MemWidth.B64), prog.ldc_param("p_sf", width=MemWidth.B64)
    assert isinstance(in_dim, VReg) and isinstance(out_dim, VReg) and isinstance(sf_stride, VReg) and isinstance(p_w, VRegBundle) and isinstance(p_sf, VRegBundle)

    w_rbytes = prog.shf_r_u32(prog.new_vreg(), in_dim, 1)
    nktiles = prog.shf_r_u32(prog.new_vreg(), in_dim, 6)
    exp_rows = prog.imad_imm(prog.new_vreg(), out_dim, num_rows, VRZ)
    sf_ebase = prog.imad_wide_u32_reg(prog.new_bundle(2, align=2), expert, sf_stride, p_sf)
    w_bases, sf_bases = [], []
    for r in range(num_rows):
        rexp = prog.iadd_reg(prog.new_vreg(), out_row, out_dim if r else VRZ)
        grow = prog.imad_reg(prog.new_vreg(), expert, exp_rows, rexp)
        w_bases.append(prog.imad_wide_u32_reg(prog.new_bundle(2, align=2), grow, w_rbytes, p_w))
        sf_bases.append(prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), _emit_cutlass_sf_row_offset_vreg(prog, rexp, nktiles, f"r{r}"), 1, sf_ebase))

    panel_k = prog.mov_imm(prog.new_vreg(), _MOE_PANEL_K)
    prog.mov_reg(panel_k, in_dim, pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.LT, in_dim, panel_k))
    smem_sstride = prog.imad_imm(prog.new_vreg(), panel_k, 2, VRZ)
    pstart = prog.mov_imm(prog.new_vreg(), 0)
    p_in = prog.ldc_param("p_in", width=MemWidth.B64)
    assert isinstance(p_in, VRegBundle)
    in_rbytes = prog.imad_imm(prog.new_vreg(), in_dim, 2, VRZ)
    tid_off = prog.imad_imm(prog.new_vreg(), tid, 16, VRZ)

    prog.label("panel")
    pend = prog.iadd_imm(prog.new_vreg(), pstart, _MOE_PANEL_K // 64)
    prog.mov_reg(pend, nktiles, pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.GT, pend, nktiles))
    pbytes = prog.imad_imm(prog.new_vreg(), prog.iadd_reg(prog.new_vreg(), pend, pstart, neg_b=True), 128, VRZ)
    in_coff = prog.imad_imm(prog.new_vreg(), pstart, 128, tid_off)
    sdst = prog.lea_ur(prog.new_vreg(), tid_off, u_smem, 0)

    prog.bssy("cp_reconv")
    prog.bra("cp_done", pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.GE, tid_off, pbytes))
    for s in range(_MOE_TILE_ROWS):
        prog.bra("cp_done", pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.LE, tcnt, s))
        addr = prog.new_bundle(2, align=2, name=f"cp_in_{s}")
        prog.imad_wide_u32_reg(addr, v_in_rows[s], in_rbytes, p_in)
        prog.imad_wide_u32_imm(addr, in_coff, 1, addr)
        ld4 = prog.ldg_e(prog.new_bundle(4, align=4), addr, u_desc, width=MemWidth.B128)
        prog.sts_reg(sdst, ld4, width=MemWidth.B128)
        if s + 1 < _MOE_TILE_ROWS:
            prog.iadd_reg(sdst, sdst, smem_sstride)
    prog.label("cp_done")
    prog.bsync()
    prog.label("cp_reconv")
    prog.bar_sync(0)

    ktile = prog.mov_reg(prog.new_vreg(), pstart)
    klimit = prog.lop3_and_imm(prog.new_vreg(), pend, 0xFFFFFFFC)
    _emit_grouped_panel_dot_vreg(prog, fc1=fc1, pairs=4, u_desc=u_desc, u_smem=u_smem, v_lane=lane, v_tile_count=tcnt, v_smem_slot_stride=smem_sstride, v_panel_start=pstart, v_ktile=ktile, v_ktile_limit=klimit, w_bases=w_bases, sf_bases=sf_bases, v_accs=v_accs)
    prog.mov_reg(klimit, pend)
    _emit_grouped_panel_dot_vreg(prog, fc1=fc1, pairs=1, u_desc=u_desc, u_smem=u_smem, v_lane=lane, v_tile_count=tcnt, v_smem_slot_stride=smem_sstride, v_panel_start=pstart, v_ktile=ktile, v_ktile_limit=klimit, w_bases=w_bases, sf_bases=sf_bases, v_accs=v_accs)
    prog.bra("epilogue", pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.GE, pend, nktiles))
    prog.bar_sync(0)
    prog.mov_reg(pstart, pend)
    prog.bra("panel")

    prog.label("epilogue")
    p_out = prog.ldc_param("p_out", width=MemWidth.B64)
    assert isinstance(p_out, VRegBundle)
    eff_sc: VReg | None = None
    if fc1:
        p_al, p_gs = prog.ldc_param("p_alpha", width=MemWidth.B64), prog.ldc_param("p_gscale", width=MemWidth.B64)
        assert isinstance(p_al, VRegBundle) and isinstance(p_gs, VRegBundle)
        al = prog.ldg_e(prog.new_vreg(), prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), expert, 4, p_al), u_desc, width=MemWidth.B32)
        gs = prog.ldg_e(prog.new_vreg(), prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), expert, 4, p_gs), u_desc, width=MemWidth.B32)
        assert isinstance(al, VReg) and isinstance(gs, VReg)
        eff_sc = prog.fmul(prog.new_vreg(), al, gs)

    p_l0 = prog.isetp_u32_imm(prog.new_pred(), CmpOp.EQ, lane, 0)
    for s in range(_MOE_TILE_ROWS):
        prog.exit(pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.LE, tcnt, s))
        v_up = stage_warp_reduce_sum(prog, v_accs[0][s])
        if fc1:
            assert eff_sc is not None
            v_gt = stage_warp_reduce_sum(prog, v_accs[1][s])
            sval = prog.f2fp_bf16_pack(prog.new_vreg(), VRZ, _emit_gated_activation_vreg(prog, prog.fmul(prog.new_vreg(), v_gt, eff_sc), prog.fmul(prog.new_vreg(), v_up, eff_sc), act, f"s{s}"))
        else:
            sval = v_up
        oaddr = prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), prog.imad_reg(prog.new_vreg(), v_slots[s], out_dim, out_row), 2 if fc1 else 4, p_out)
        prog.stg_e(oaddr, sval, u_desc, width=MemWidth.U16 if fc1 else MemWidth.B32, pred=p_l0)
    prog.exit()
    return prog.assemble()


def build_moe_nvfp4_grouped_fc1_geglu_cubin(activation: str = "gelu_tanh") -> AssembledCubin:
    return build_moe_nvfp4_grouped_cubin(fc1=True, activation=activation)


def build_moe_nvfp4_grouped_fc2_cubin() -> AssembledCubin:
    return build_moe_nvfp4_grouped_cubin(fc1=False)


__all__ = [
    "MOE_SASS_MAX_POST_ROWS",
    "MOE_SASS_SUPPORTED_ACTIVATIONS",
    "MOE_SASS_THREADS_PER_CTA",
    "MOE_SASS_WARPS_PER_CTA",
    "MoeExecCodomain",
    "MoeGroupedWorkspaceLayout",
    "build_moe_indirect_grid_spec",
    "build_moe_nvfp4_grouped_cubin",
    "build_moe_nvfp4_grouped_fc1_geglu_cubin",
    "build_moe_nvfp4_grouped_fc2_cubin",
    "moe_max_dim_for_node",
    "moe_sass_smem_bytes",
]
