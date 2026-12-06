# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physical-Register-Free SM120 Virtual-Register IR, Linear-Scan RA & CodecMicroIR Lowering."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import struct

from .basis_gauge_types import type_check_codec_micro_program
from .codec_algebra import CodecExpr
from .codec_micro_ir import (
    BufferSpec,
    CodecMicroProgram,
    CombineStrataOp,
    DequantAtomOp,
    DiagonalGaugeOp,
    LoadBitsOp,
    OrthoTransformOp,
    ScaleApplyOp,
    lower_codec_expr,
)
from .sm120_assembler import AssembledCubin, KernelParam, SasserProgram
from .sm120_isa import (
    PT,
    RZ,
    SM120_DESC_CBANK_OFFSET,
    URZ,
    CmpOp,
    EncodedInsn,
    MemWidth,
    SpecialReg,
    insn_bar_sync,
    insn_bra,
    insn_bssy,
    insn_bsync,
    insn_cctl_ivall,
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
    insn_fsetp_geu_abs_imm,
    insn_fsetp_reg,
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
    insn_lds_reg_ur,
    insn_lds_ur,
    insn_lea_ur,
    insn_lop3_and_imm,
    insn_lop3_imm,
    insn_lop3_reg,
    insn_membar_sys,
    insn_mov_imm,
    insn_mov_reg,
    insn_mufu_ex2,
    insn_mufu_rcp,
    insn_mufu_rsq,
    insn_mufu_tanh,
    insn_nanosleep,
    insn_prmt_imm,
    insn_s2r,
    insn_s2ur,
    insn_shf_r_u32,
    insn_shfl_bfly,
    insn_shfl_idx,
    insn_stg_e,
    insn_sts_reg,
    insn_ulea,
    insn_umov_imm,
)
from .tile_monoid_ir import LayoutMorphism, derive_row_reduce_xor_masks_from_morphism
from .vreg_verifier import KernelLaunchContract, verify_vreg_program

_F32_MIN_NORMAL_BITS = 0x00800000
_F32_SCALE_UP_BITS = 0x5F800000
_F32_SCALE_SQRT_BITS = 0x4F800000
_F32_HALF_BITS = 0x3F000000
_F32_ONE_BITS = 0x3F800000
_F32_INV_SQRT64_BITS = 0x3E000000

_SM120_MAX_USABLE_GPRS = 252
_SM120_MAX_PREDS = 7
_SM120_MIN_UREG = 4
_SM120_MAX_UREGS = 63
VREG_THREADS_PER_CTA = 128


class RegisterAllocationError(RuntimeError):
    """Raised when alignment-aware linear-scan allocation exceeds the register cap."""


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


@dataclass(frozen=True)
class VReg:
    id: int
    name: str = ""
    bundle_id: int | None = None
    lane_index: int = 0
    is_zero: bool = False

    def __repr__(self) -> str:
        if self.is_zero:
            return "VRZ"
        tag = f"({self.name})" if self.name else ""
        return f"%b{self.bundle_id}[{self.lane_index}]{tag}" if self.bundle_id is not None else f"%r{self.id}{tag}"


@dataclass(frozen=True)
class VRegBundle:
    id: int
    width: int
    align: int
    lanes: tuple[VReg, ...]
    name: str = ""

    def __post_init__(self) -> None:
        if self.width not in (1, 2, 4) or self.align not in (1, 2, 4) or self.align < self.width or len(self.lanes) != self.width:
            raise ValueError(f"Invalid VRegBundle(width={self.width}, align={self.align})")

    def __getitem__(self, idx: int) -> VReg:
        return self.lanes[idx]

    def __len__(self) -> int:
        return self.width

    def __iter__(self):
        return iter(self.lanes)


@dataclass(frozen=True)
class VPred:
    id: int
    name: str = ""
    is_true: bool = False


@dataclass(frozen=True)
class VUReg:
    id: int
    name: str = ""
    bundle_id: int | None = None
    lane_index: int = 0
    is_zero: bool = False


@dataclass(frozen=True)
class VURegBundle:
    id: int
    width: int
    align: int
    lanes: tuple[VUReg, ...]
    name: str = ""

    def __getitem__(self, idx: int) -> VUReg:
        return self.lanes[idx]

    def __len__(self) -> int:
        return self.width


VRZ = VReg(id=-1, name="RZ", is_zero=True)
VURZ = VUReg(id=-1, name="URZ", is_zero=True)
VPT = VPred(id=-1, name="PT", is_true=True)


@dataclass(frozen=True)
class PhysMap:
    r_map: dict[int, int]
    b_map: dict[int, int]
    p_map: dict[int, int]
    ur_map: dict[int, int]
    ub_map: dict[int, int]

    def r(self, v: VReg) -> int:
        return RZ if v.is_zero else self.r_map[v.id]

    def b(self, b: VRegBundle | VReg) -> int:
        return self.r(b) if isinstance(b, VReg) else self.b_map[b.id]

    def p(self, p: VPred | None) -> int:
        return PT if (p is None or p.is_true) else self.p_map[p.id]

    def ur(self, u: VUReg) -> int:
        return URZ if u.is_zero else self.ur_map[u.id]

    def ub(self, ub: VURegBundle | VUReg) -> int:
        return self.ur(ub) if isinstance(ub, VUReg) else self.ub_map[ub.id]


@dataclass(frozen=True)
class LiveInterval:
    unit_key: tuple[str, int]
    start: int
    end: int
    width: int
    align: int
    name: str = ""


@dataclass(frozen=True)
class BasicBlock:
    block_id: int
    start: int
    end: int
    succs: tuple[int, ...]


@dataclass(frozen=True)
class AllocationReport:
    peak_regs: int
    max_phys_reg: int
    cubin_reg_count: int
    max_pred_regs: int
    max_ureg: int
    vreg_count: int
    bundle_count: int
    pred_count: int
    insn_count: int
    block_count: int
    reg_intervals: tuple[LiveInterval, ...]
    pred_intervals: tuple[LiveInterval, ...]
    phys_map: PhysMap


@dataclass
class VRegInsn:
    op: str
    lower_fn: Callable[[PhysMap], EncodedInsn]
    reads_r: tuple[VReg, ...] = ()
    writes_r: tuple[VReg, ...] = ()
    reads_ur: tuple[VUReg, ...] = ()
    writes_ur: tuple[VUReg, ...] = ()
    reads_p: tuple[VPred, ...] = ()
    writes_p: tuple[VPred, ...] = ()
    pred_guard: VPred | None = None
    pred_neg: bool = False
    branch_target: str | None = None
    is_bssy: bool = False
    is_exit: bool = False
    is_bar_sync: bool = False


def _filter_r(*items: VReg | VRegBundle | None) -> tuple[VReg, ...]:
    out: list[VReg] = []
    for it in items:
        if isinstance(it, VRegBundle):
            out.extend(it.lanes)
        elif it is not None and not it.is_zero:
            out.append(it)
    return tuple(out)


def _filter_ur(*items: VUReg | VURegBundle | None) -> tuple[VUReg, ...]:
    out: list[VUReg] = []
    for it in items:
        if isinstance(it, VURegBundle):
            out.extend(it.lanes)
        elif it is not None and not it.is_zero:
            out.append(it)
    return tuple(out)


def _filter_p(*items: VPred | None) -> tuple[VPred, ...]:
    return tuple(p for p in items if p is not None and not p.is_true)


def _norm_pred(pred: VPred | None) -> VPred | None:
    return None if (pred is None or pred.is_true) else pred


# ---- CFG Liveness & Alignment-Aware Linear-Scan Register Allocation ----


def _build_cfg(insns: Sequence[VRegInsn], labels: dict[str, int]) -> tuple[list[BasicBlock], dict[int, int]]:
    n = len(insns)
    if n == 0:
        return [], {}
    leaders: set[int] = {0}
    for idx, insn in enumerate(insns):
        if insn.branch_target is not None:
            if insn.branch_target not in labels:
                raise ValueError(f"Undefined label {insn.branch_target!r} at insn {idx}")
            tgt = labels[insn.branch_target]
            if not (0 <= tgt < n):
                raise ValueError(f"Label {insn.branch_target!r} idx {tgt} out of [0, {n})")
            leaders.add(tgt)
            if not insn.is_bssy and idx + 1 < n:
                leaders.add(idx + 1)
        elif insn.is_exit and idx + 1 < n:
            leaders.add(idx + 1)
    slead = sorted(leaders)
    s2b = {s: i for i, s in enumerate(slead)}
    blocks: list[BasicBlock] = []
    for bid, start in enumerate(slead):
        end = (slead[bid + 1] - 1) if (bid + 1 < len(slead)) else (n - 1)
        last = insns[end]
        succs: list[int] = []
        if last.is_exit:
            if last.pred_guard is not None and end + 1 < n:
                succs.append(s2b[end + 1])
        elif last.branch_target is not None and not last.is_bssy:
            tb = s2b[labels[last.branch_target]]
            succs.append(tb)
            if last.pred_guard is not None and end + 1 < n and s2b[end + 1] != tb:
                succs.append(s2b[end + 1])
        elif end + 1 < n:
            succs.append(s2b[end + 1])
        blocks.append(BasicBlock(bid, start, end, tuple(succs)))
    return blocks, s2b


def _compute_scalar_intervals(
    insns: Sequence[VRegInsn], blocks: Sequence[BasicBlock],
    get_r: Callable[[VRegInsn], tuple[int, ...]], get_w: Callable[[VRegInsn], tuple[int, ...]],
) -> dict[int, tuple[int, int]]:
    use_s = [set() for _ in blocks]
    def_s = [set() for _ in blocks]
    for b in blocks:
        bu, bd = use_s[b.block_id], def_s[b.block_id]
        for i in range(b.start, b.end + 1):
            insn = insns[i]
            for vid in get_r(insn):
                if vid not in bd:
                    bu.add(vid)
            for vid in get_w(insn):
                if insn.pred_guard is None:
                    bd.add(vid)
                elif vid not in bd:
                    bu.add(vid)
    lin: list[set[int]] = [set() for _ in blocks]
    lout: list[set[int]] = [set() for _ in blocks]
    changed = True
    while changed:
        changed = False
        for b in reversed(blocks):
            bid = b.block_id
            no = set().union(*(lin[s] for s in b.succs)) if b.succs else set()
            ni = use_s[bid] | (no - def_s[bid])
            if no != lout[bid] or ni != lin[bid]:
                lout[bid], lin[bid], changed = no, ni, True
    spans: dict[int, list[int]] = {}

    def touch(vid: int, pos: int) -> None:
        c = spans.get(vid)
        if c is None:
            spans[vid] = [pos, pos]
        else:
            if pos < c[0]:
                c[0] = pos
            if pos > c[1]:
                c[1] = pos

    for i, insn in enumerate(insns):
        for vid in get_r(insn) + get_w(insn):
            touch(vid, i)
    for b in blocks:
        for vid in lin[b.block_id]:
            touch(vid, b.start)
        for vid in lout[b.block_id]:
            touch(vid, b.end)
    return {k: (v[0], v[1]) for k, v in spans.items()}


def analyze_liveness(prog: VRegProgram) -> tuple[list[BasicBlock], list[LiveInterval], list[LiveInterval], list[LiveInterval]]:
    insns = prog._insns
    blocks, _ = _build_cfg(insns, prog._labels)
    rs = _compute_scalar_intervals(insns, blocks, lambda x: tuple(v.id for v in x.reads_r), lambda x: tuple(v.id for v in x.writes_r))
    ps = _compute_scalar_intervals(insns, blocks, lambda x: tuple(v.id for v in x.reads_p), lambda x: tuple(v.id for v in x.writes_p))
    us = _compute_scalar_intervals(insns, blocks, lambda x: tuple(v.id for v in x.reads_ur), lambda x: tuple(v.id for v in x.writes_ur))

    def _pack(bundles, scalars, spans, btag, stag) -> list[LiveInterval]:
        ivs: list[LiveInterval] = []
        for b in bundles:
            ls = [spans[ln.id] for ln in b.lanes if ln.id in spans]
            if ls:
                ivs.append(LiveInterval((btag, b.id), min(s for s, _ in ls), max(e for _, e in ls), b.width, b.align, b.name))
        for v in scalars:
            if getattr(v, "bundle_id", None) is None and v.id in spans:
                s, e = spans[v.id]
                ivs.append(LiveInterval((stag, v.id), s, e, 1, 1, v.name))
        return ivs

    return blocks, _pack(prog._bundles, prog._vregs, rs, "b", "r"), _pack((), prog._preds, ps, "pb", "p"), _pack(prog._ubundles, prog._uregs, us, "ub", "ur")


def _linear_scan_pool(
    intervals: Sequence[LiveInterval], *, min_slot: int, max_slots: int, pool_name: str, pack_into_groups: bool = True,
) -> tuple[dict[tuple[str, int], int], int]:
    ordered = sorted(intervals, key=lambda iv: (iv.start, -iv.align, -iv.width, iv.unit_key))
    used = [s < min_slot for s in range(max_slots)]
    active: list[tuple[int, int, int]] = []
    assigned: dict[tuple[str, int], int] = {}
    max_phys = -1

    def find_slot(w: int, a: int) -> int | None:
        first = ((min_slot + a - 1) // a) * a
        lim = max_slots - w
        if first > lim:
            return None
        if pack_into_groups and w < 4 and max_slots >= 4:
            for cand in range(first, lim + 1, a):
                if not any(used[cand : cand + w]):
                    grp = (cand // 4) * 4
                    if any(used[grp : min(grp + 4, max_slots)]):
                        return cand
        for cand in range(first, lim + 1, a):
            if not any(used[cand : cand + w]):
                return cand
        return None

    for iv in ordered:
        nxt_active = []
        for ae, ab, aw in active:
            if ae < iv.start:
                for k in range(aw):
                    used[ab + k] = False
            else:
                nxt_active.append((ae, ab, aw))
        active = nxt_active
        slot = find_slot(iv.width, iv.align)
        if slot is None:
            raise RegisterAllocationError(f"{pool_name} cap ({max_slots}) exceeded allocating {iv.unit_key} ({iv.name!r})")
        for k in range(iv.width):
            used[slot + k] = True
        active.append((iv.end, slot, iv.width))
        assigned[iv.unit_key] = slot
        max_phys = max(max_phys, slot + iv.width - 1)
    return assigned, max_phys


def allocate_registers(prog: VRegProgram, *, max_regs: int = _SM120_MAX_USABLE_GPRS, max_preds: int = _SM120_MAX_PREDS) -> AllocationReport:
    if not (1 <= max_regs <= _SM120_MAX_USABLE_GPRS and 1 <= max_preds <= _SM120_MAX_PREDS):
        raise ValueError(f"Invalid register caps: max_regs={max_regs}, max_preds={max_preds}")
    blocks, r_iv, p_iv, ur_iv = analyze_liveness(prog)
    r_as, max_r = _linear_scan_pool(r_iv, min_slot=0, max_slots=max_regs, pool_name="GPR", pack_into_groups=True)
    p_as, max_p = _linear_scan_pool(p_iv, min_slot=0, max_slots=max_preds, pool_name="Predicate", pack_into_groups=False)
    ur_as, max_ur = _linear_scan_pool(ur_iv, min_slot=_SM120_MIN_UREG, max_slots=_SM120_MAX_UREGS, pool_name="Uniform", pack_into_groups=True)

    def _expand(bundles, scalars, assign, btag, stag) -> tuple[dict[int, int], dict[int, int]]:
        smap, bmap = {}, {}
        for b in bundles:
            if (btag, b.id) in assign:
                base = assign[(btag, b.id)]
                bmap[b.id] = base
                for ln in b.lanes:
                    smap[ln.id] = base + ln.lane_index
        for v in scalars:
            if getattr(v, "bundle_id", None) is None and (stag, v.id) in assign:
                smap[v.id] = assign[(stag, v.id)]
        return smap, bmap

    r_map, b_map = _expand(prog._bundles, prog._vregs, r_as, "b", "r")
    ur_map, ub_map = _expand(prog._ubundles, prog._uregs, ur_as, "ub", "ur")
    p_map = {p.id: p_as[("p", p.id)] for p in prog._preds if ("p", p.id) in p_as}
    return AllocationReport(
        peak_regs=max_r + 1 if max_r >= 0 else 0,
        max_phys_reg=max_r,
        cubin_reg_count=max(16, (((max(0, max_r) + 3) + 7) // 8) * 8),
        max_pred_regs=max_p + 1 if max_p >= 0 else 0,
        max_ureg=max_ur,
        vreg_count=len(prog._vregs),
        bundle_count=len(prog._bundles),
        pred_count=len(prog._preds),
        insn_count=len(prog._insns),
        block_count=len(blocks),
        reg_intervals=tuple(r_iv),
        pred_intervals=tuple(p_iv),
        phys_map=PhysMap(r_map, b_map, p_map, ur_map, ub_map),
    )


# ---- Physical-Register-Free VRegProgram Builder ----


@dataclass
class VRegProgram:
    """Physical-register-free SM120 kernel builder lowering to SasserProgram -> Cubin."""

    name: str
    params: list[KernelParam]
    user_smem_bytes: int = 0
    required_block_dim: tuple[int, int, int] | None = (VREG_THREADS_PER_CTA, 1, 1)
    max_regs: int = _SM120_MAX_USABLE_GPRS
    launch_contract: KernelLaunchContract | None = None
    _insns: list[VRegInsn] = field(default_factory=list)
    _labels: dict[str, int] = field(default_factory=dict)
    _vregs: list[VReg] = field(default_factory=list)
    _bundles: list[VRegBundle] = field(default_factory=list)
    _preds: list[VPred] = field(default_factory=list)
    _uregs: list[VUReg] = field(default_factory=list)
    _ubundles: list[VURegBundle] = field(default_factory=list)
    _label_seq: int = 0
    _global_desc: VURegBundle | None = None
    _smem_base: VUReg | None = None

    def __post_init__(self) -> None:
        self._sasser_layout = SasserProgram(self.name, self.params, self.user_smem_bytes).layout

    def cbank_off(self, param_name: str) -> int:
        return self._sasser_layout.cbank_offset(param_name)

    def new_vreg(self, name: str = "") -> VReg:
        v = VReg(id=len(self._vregs), name=name)
        self._vregs.append(v)
        return v

    def new_bundle(self, width: int, *, align: int | None = None, name: str = "") -> VRegBundle:
        eff_align = width if align is None else align
        bid = len(self._bundles)
        lanes = []
        for i in range(width):
            v = VReg(id=len(self._vregs), name=f"{name}[{i}]" if name else "", bundle_id=bid, lane_index=i)
            self._vregs.append(v)
            lanes.append(v)
        b = VRegBundle(bid, width, eff_align, tuple(lanes), name)
        self._bundles.append(b)
        return b

    def new_pred(self, name: str = "") -> VPred:
        p = VPred(id=len(self._preds), name=name)
        self._preds.append(p)
        return p

    def new_ureg(self, name: str = "") -> VUReg:
        u = VUReg(id=len(self._uregs), name=name)
        self._uregs.append(u)
        return u

    def new_ubundle(self, width: int, *, align: int | None = None, name: str = "") -> VURegBundle:
        eff_align = width if align is None else align
        bid = len(self._ubundles)
        lanes = []
        for i in range(width):
            u = VUReg(id=len(self._uregs), name=f"{name}[{i}]" if name else "", bundle_id=bid, lane_index=i)
            self._uregs.append(u)
            lanes.append(u)
        ub = VURegBundle(bid, width, eff_align, tuple(lanes), name)
        self._ubundles.append(ub)
        return ub

    def fresh_label(self, prefix: str = "L") -> str:
        self._label_seq += 1
        return f"{prefix}_{self._label_seq}"

    def label(self, name: str) -> None:
        if name in self._labels:
            raise ValueError(f"Duplicate label {name!r} in {self.name!r}")
        self._labels[name] = len(self._insns)

    def _add(
        self, op: str, lower_fn: Callable[[PhysMap], EncodedInsn], *,
        rr=(), wr=(), rur=(), wur=(), rp=(), wp=(), pred: VPred | None = None, neg: bool = False,
        target: str | None = None, is_bssy: bool = False, is_exit: bool = False, is_bar: bool = False,
    ) -> None:
        gp = _norm_pred(pred)
        self._insns.append(VRegInsn(
            op, lower_fn, _filter_r(*rr), _filter_r(*wr), _filter_ur(*rur), _filter_ur(*wur),
            _filter_p(*rp, gp), _filter_p(*wp), gp, neg if gp is not None else False, target, is_bssy, is_exit, is_bar,
        ))

    def ensure_global_desc(self) -> VURegBundle:
        if self._global_desc is None:
            ub = self.new_ubundle(2, align=2, name="desc")
            self.ldcu(ub, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64)
            self._global_desc = ub
        return self._global_desc

    def ensure_smem_base(self) -> VUReg:
        if self._smem_base is None:
            u = self.new_ureg("smem_base")
            self.umov_imm(u, 0x400)
            self._smem_base = u
        return self._smem_base

    def ldc_param(self, param_name: str, *, width: MemWidth = MemWidth.B32, name: str = "") -> VReg | VRegBundle:
        dst: VReg | VRegBundle = self.new_bundle(2, align=2, name=name or param_name) if width == MemWidth.B64 else self.new_vreg(name or param_name)
        return self.ldc(dst, self.cbank_off(param_name), width=width)

    # ---- Virtual ISA Emission Methods ----

    def s2r(self, rd: VReg, sr: SpecialReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("S2R", lambda m: insn_s2r(m.r(rd), sr, m.p(pred), neg), wr=(rd,), pred=pred, neg=neg)
        return rd

    def s2ur(self, ud: VUReg, sr: SpecialReg) -> VUReg:
        self._add("S2UR", lambda m: insn_s2ur(m.ur(ud), sr), wur=(ud,))
        return ud

    def mov_reg(self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("MOV", lambda m: insn_mov_reg(m.r(rd), m.r(rs), m.p(pred), neg), rr=(rs,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def mov_imm(self, rd: VReg, imm32: int, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("MOV.IMM", lambda m: insn_mov_imm(m.r(rd), imm32, m.p(pred), neg), wr=(rd,), pred=pred, neg=neg)
        return rd

    def umov_imm(self, ud: VUReg, imm32: int) -> VUReg:
        self._add("UMOV.IMM", lambda m: insn_umov_imm(m.ur(ud), imm32), wur=(ud,))
        return ud

    def ldc(self, rd: VReg | VRegBundle, cbank_off: int, *, width: MemWidth = MemWidth.B32, pred: VPred | None = None, neg: bool = False) -> VReg | VRegBundle:
        self._add(f"LDC.{width.name}", lambda m: insn_ldc(m.b(rd), cbank_off, width=width, pred=m.p(pred), neg=neg), wr=(rd,), pred=pred, neg=neg)
        return rd

    def ldcu(self, ud: VUReg | VURegBundle, cbank_off: int, *, width: MemWidth = MemWidth.B32) -> VUReg | VURegBundle:
        self._add(f"LDCU.{width.name}", lambda m: insn_ldcu(m.ub(ud), cbank_off, width=width), wur=(ud,))
        return ud

    def iadd_reg(self, rd: VReg, ra: VReg, rb: VReg, *, neg_b: bool = False, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("IADD", lambda m: insn_iadd_reg(m.r(rd), m.r(ra), m.r(rb), neg_b=neg_b, pred=m.p(pred), neg=neg), rr=(ra, rb), wr=(rd,), pred=pred, neg=neg)
        return rd

    def iadd_imm(self, rd: VReg, ra: VReg, imm32: int, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("IADD.IMM", lambda m: insn_iadd_imm(m.r(rd), m.r(ra), imm32, m.p(pred), neg), rr=(ra,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def iadd64_imm(self, rd: VRegBundle, ra: VRegBundle, imm32: int, pred: VPred | None = None, neg: bool = False) -> VRegBundle:
        self._add("IADD.64", lambda m: insn_iadd64_imm(m.b(rd), m.b(ra), imm32, m.p(pred), neg), rr=(ra,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def imad_reg(self, rd: VReg, ra: VReg, rb: VReg, rc: VReg = VRZ, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("IMAD", lambda m: insn_imad_reg(m.r(rd), m.r(ra), m.r(rb), m.r(rc), m.p(pred), neg), rr=(ra, rb, rc), wr=(rd,), pred=pred, neg=neg)
        return rd

    def imad_imm(self, rd: VReg, ra: VReg, imm32: int, rc: VReg = VRZ, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("IMAD.IMM", lambda m: insn_imad_imm(m.r(rd), m.r(ra), imm32, m.r(rc), m.p(pred), neg), rr=(ra, rc), wr=(rd,), pred=pred, neg=neg)
        return rd

    def imad_wide_u32_reg(self, rd: VRegBundle, ra: VReg, rb: VReg, rc64: VRegBundle | VReg = VRZ, pred: VPred | None = None, neg: bool = False) -> VRegBundle:
        self._add("IMAD.WIDE.U32", lambda m: insn_imad_wide_u32_reg(m.b(rd), m.r(ra), m.r(rb), m.b(rc64), m.p(pred), neg), rr=(ra, rb, rc64), wr=(rd,), pred=pred, neg=neg)
        return rd

    def imad_wide_u32_imm(self, rd: VRegBundle, ra: VReg, imm32: int, rc64: VRegBundle | VReg = VRZ, pred: VPred | None = None, neg: bool = False) -> VRegBundle:
        self._add("IMAD.WIDE.U32.IMM", lambda m: insn_imad_wide_u32_imm(m.b(rd), m.r(ra), imm32, m.b(rc64), m.p(pred), neg), rr=(ra, rc64), wr=(rd,), pred=pred, neg=neg)
        return rd

    def shf_r_u32(self, rd: VReg, rs: VReg, shift: int, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("SHF.R.U32", lambda m: insn_shf_r_u32(m.r(rd), m.r(rs), shift, m.p(pred), neg), rr=(rs,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def lop3_reg(self, rd: VReg, ra: VReg, rb: VReg, rc: VReg, lut: int, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("LOP3", lambda m: insn_lop3_reg(m.r(rd), m.r(ra), m.r(rb), m.r(rc), lut, m.p(pred), neg), rr=(ra, rb, rc), wr=(rd,), pred=pred, neg=neg)
        return rd

    def lop3_imm(self, rd: VReg, ra: VReg, imm32: int, rc: VReg, lut: int, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("LOP3.IMM", lambda m: insn_lop3_imm(m.r(rd), m.r(ra), imm32, m.r(rc), lut, m.p(pred), neg), rr=(ra, rc), wr=(rd,), pred=pred, neg=neg)
        return rd

    def lop3_and_imm(self, rd: VReg, ra: VReg, mask32: int, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("LOP3.AND", lambda m: insn_lop3_and_imm(m.r(rd), m.r(ra), mask32, m.p(pred), neg), rr=(ra,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def ulea(self, ud: VUReg, ua: VUReg, ub: VUReg, shift: int) -> VUReg:
        self._add("ULEA", lambda m: insn_ulea(m.ur(ud), m.ur(ua), m.ur(ub), shift), rur=(ua, ub), wur=(ud,))
        return ud

    def lea_ur(self, rd: VReg, ra: VReg, ub: VUReg, shift: int, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("LEA.UR", lambda m: insn_lea_ur(m.r(rd), m.r(ra), m.ur(ub), shift, m.p(pred), neg), rr=(ra,), rur=(ub,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def isetp_u32_reg(self, pd: VPred, cmp_op: CmpOp, ra: VReg, rb: VReg, pred: VPred | None = None, neg: bool = False) -> VPred:
        self._add("ISETP", lambda m: insn_isetp_u32_reg(m.p(pd), cmp_op, m.r(ra), m.r(rb), m.p(pred), neg), rr=(ra, rb), wp=(pd,), pred=pred, neg=neg)
        return pd

    def isetp_u32_imm(self, pd: VPred, cmp_op: CmpOp, ra: VReg, imm32: int, pred: VPred | None = None, neg: bool = False) -> VPred:
        self._add("ISETP.IMM", lambda m: insn_isetp_u32_imm(m.p(pd), cmp_op, m.r(ra), imm32, m.p(pred), neg), rr=(ra,), wp=(pd,), pred=pred, neg=neg)
        return pd

    def fsetp_geu_abs_imm(self, pd: VPred, ra: VReg, imm32_bits: int) -> VPred:
        self._add("FSETP.GEU", lambda m: insn_fsetp_geu_abs_imm(m.p(pd), m.r(ra), imm32_bits), rr=(ra,), wp=(pd,))
        return pd

    def fsetp_reg(self, pd: VPred, cmp_op: CmpOp, ra: VReg, rb: VReg, *, pred: VPred | None = None, neg: bool = False) -> VPred:
        self._add("FSETP", lambda m: insn_fsetp_reg(m.p(pd), cmp_op, m.r(ra), m.r(rb), pred=m.p(pred), neg=neg), rr=(ra, rb), wp=(pd,), pred=pred, neg=neg)
        return pd

    def prmt_imm(self, rd: VReg, ra: VReg, sel16: int, rc: VReg = VRZ, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("PRMT", lambda m: insn_prmt_imm(m.r(rd), m.r(ra), sel16, m.r(rc), m.p(pred), neg), rr=(ra, rc), wr=(rd,), pred=pred, neg=neg)
        return rd

    def fadd(self, rd: VReg, ra: VReg, rb: VReg, *, neg_b: bool = False, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("FADD", lambda m: insn_fadd(m.r(rd), m.r(ra), m.r(rb), neg_b=neg_b, pred=m.p(pred), neg=neg), rr=(ra, rb), wr=(rd,), pred=pred, neg=neg)
        return rd

    def fmul(self, rd: VReg, ra: VReg, rb: VReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("FMUL", lambda m: insn_fmul(m.r(rd), m.r(ra), m.r(rb), m.p(pred), neg), rr=(ra, rb), wr=(rd,), pred=pred, neg=neg)
        return rd

    def fmul_imm(self, rd: VReg, ra: VReg, imm32_bits: int, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("FMUL.IMM", lambda m: insn_fmul_imm(m.r(rd), m.r(ra), imm32_bits, m.p(pred), neg), rr=(ra,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def ffma(self, rd: VReg, ra: VReg, rb: VReg, rc: VReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("FFMA", lambda m: insn_ffma(m.r(rd), m.r(ra), m.r(rb), m.r(rc), m.p(pred), neg), rr=(ra, rb, rc), wr=(rd,), pred=pred, neg=neg)
        return rd

    def fmnmx(self, rd: VReg, ra: VReg, rb: VReg, *, is_max: bool = True, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("FMNMX", lambda m: insn_fmnmx(m.r(rd), m.r(ra), m.r(rb), is_max=is_max, pred=m.p(pred), neg=neg), rr=(ra, rb), wr=(rd,), pred=pred, neg=neg)
        return rd

    def fsel(self, rd: VReg, ra: VReg, rb: VReg, pred_src: VPred, *, neg_p: bool = False, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("FSEL", lambda m: insn_fsel(m.r(rd), m.r(ra), m.r(rb), m.p(pred_src), neg_p=neg_p, pred=m.p(pred), neg=neg), rr=(ra, rb), rp=(pred_src,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def mufu_rsq(self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("MUFU.RSQ", lambda m: insn_mufu_rsq(m.r(rd), m.r(rs), m.p(pred), neg), rr=(rs,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def mufu_ex2(self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("MUFU.EX2", lambda m: insn_mufu_ex2(m.r(rd), m.r(rs), m.p(pred), neg), rr=(rs,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def mufu_rcp(self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("MUFU.RCP", lambda m: insn_mufu_rcp(m.r(rd), m.r(rs), m.p(pred), neg), rr=(rs,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def mufu_tanh(self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("MUFU.TANH", lambda m: insn_mufu_tanh(m.r(rd), m.r(rs), m.p(pred), neg), rr=(rs,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def f2fp_bf16_pack(self, rd: VReg, r_hi: VReg, r_lo: VReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("F2FP.BF16", lambda m: insn_f2fp_bf16_pack(m.r(rd), m.r(r_hi), m.r(r_lo), m.p(pred), neg), rr=(r_hi, r_lo), wr=(rd,), pred=pred, neg=neg)
        return rd

    def f2fp_f16_e2m1(self, rd: VReg, rb: VReg, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("F2FP.E2M1", lambda m: insn_f2fp_f16_e2m1(m.r(rd), m.r(rb), m.p(pred), neg), rr=(rb,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def f2fp_f16_e4m3(self, rd: VReg, rb: VReg, *, hi_half: bool = False, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("F2FP.E4M3", lambda m: insn_f2fp_f16_e4m3(m.r(rd), m.r(rb), hi_half=hi_half, pred=m.p(pred), neg=neg), rr=(rb,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def hadd2_f32_cvt(self, rd: VReg, rb: VReg, *, hi_half: bool = False, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("HADD2.F32", lambda m: insn_hadd2_f32_cvt(m.r(rd), m.r(rb), hi_half=hi_half, pred=m.p(pred), neg=neg), rr=(rb,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def shfl_bfly(self, rd: VReg, rs: VReg, lane_mask: int, clamp: int = 0x1F, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("SHFL.BFLY", lambda m: insn_shfl_bfly(m.r(rd), m.r(rs), lane_mask, clamp, m.p(pred), neg), rr=(rs,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def shfl_idx(self, rd: VReg, ra: VReg, r_lane: VReg, clamp: int = 0x1F, pred: VPred | None = None, neg: bool = False) -> VReg:
        self._add("SHFL.IDX", lambda m: insn_shfl_idx(m.r(rd), m.r(ra), m.r(r_lane), clamp, m.p(pred), neg), rr=(ra, r_lane), wr=(rd,), pred=pred, neg=neg)
        return rd

    def ldg_e(self, rd: VReg | VRegBundle, r_addr64: VRegBundle, u_desc64: VURegBundle, *, width: MemWidth = MemWidth.B128, offset: int = 0, strong_sys: bool = False, pred: VPred | None = None, neg: bool = False) -> VReg | VRegBundle:
        self._add(f"LDG.E.{width.name}", lambda m: insn_ldg_e(m.b(rd), m.b(r_addr64), m.ub(u_desc64), width=width, offset=offset, strong_sys=strong_sys, pred=m.p(pred), neg=neg), rr=(r_addr64,), rur=(u_desc64,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def stg_e(self, r_addr64: VRegBundle, r_val: VReg | VRegBundle, u_desc64: VURegBundle, *, width: MemWidth = MemWidth.B128, offset: int = 0, strong_sys: bool = False, pred: VPred | None = None, neg: bool = False) -> None:
        self._add(f"STG.E.{width.name}", lambda m: insn_stg_e(m.b(r_addr64), m.b(r_val), m.ub(u_desc64), width=width, offset=offset, strong_sys=strong_sys, pred=m.p(pred), neg=neg), rr=(r_addr64, r_val), rur=(u_desc64,), pred=pred, neg=neg)

    def sts_reg(self, r_addr: VReg, r_val: VReg | VRegBundle, *, width: MemWidth = MemWidth.B32, offset: int = 0, pred: VPred | None = None, neg: bool = False) -> None:
        self._add(f"STS.{width.name}", lambda m: insn_sts_reg(m.r(r_addr), m.b(r_val), width=width, offset=offset, pred=m.p(pred), neg=neg), rr=(r_addr, r_val), pred=pred, neg=neg)

    def lds_reg(self, rd: VReg | VRegBundle, r_addr: VReg, *, width: MemWidth = MemWidth.B32, offset: int = 0, pred: VPred | None = None, neg: bool = False) -> VReg | VRegBundle:
        self._add(f"LDS.{width.name}", lambda m: insn_lds_reg(m.b(rd), m.r(r_addr), width=width, offset=offset, pred=m.p(pred), neg=neg), rr=(r_addr,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def lds_reg_ur(self, rd: VReg | VRegBundle, r_addr: VReg, u_addr: VUReg, *, width: MemWidth = MemWidth.B128, offset: int = 0, pred: VPred | None = None, neg: bool = False) -> VReg | VRegBundle:
        self._add(f"LDS.{width.name}", lambda m: insn_lds_reg_ur(m.b(rd), m.r(r_addr), m.ur(u_addr), width=width, offset=offset, pred=m.p(pred), neg=neg), rr=(r_addr,), rur=(u_addr,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def lds_ur(self, rd: VReg | VRegBundle, u_addr: VUReg, *, width: MemWidth = MemWidth.B128, pred: VPred | None = None, neg: bool = False) -> VReg | VRegBundle:
        self._add(f"LDS.{width.name}", lambda m: insn_lds_ur(m.b(rd), m.ur(u_addr), width=width, pred=m.p(pred), neg=neg), rur=(u_addr,), wr=(rd,), pred=pred, neg=neg)
        return rd

    def bar_sync(self, barrier_id: int = 0) -> None:
        self._add("BAR.SYNC", lambda _m: insn_bar_sync(barrier_id), is_bar=True)

    def bssy(self, target: str, bar_reg: int = 0) -> None:
        self._add(f"BSSY B{bar_reg}, {target}", lambda _m: insn_bssy(target, bar_reg), target=target, is_bssy=True)

    def bsync(self, bar_reg: int = 0) -> None:
        self._add(f"BSYNC B{bar_reg}", lambda _m: insn_bsync(bar_reg), is_bar=True)

    def bra(self, target: str, pred: VPred | None = None, neg: bool = False) -> None:
        self._add(f"BRA {target}", lambda m: insn_bra(target, m.p(pred), neg), target=target, pred=pred, neg=neg)

    def exit(self, pred: VPred | None = None, neg: bool = False) -> None:
        self._add("EXIT", lambda m: insn_exit(m.p(pred), neg), is_exit=True, pred=pred, neg=neg)

    def membar_sys(self, *, all_sys: bool = False) -> None:
        self._add("MEMBAR.SYS", lambda _m: insn_membar_sys(all_sys=all_sys))

    def cctl_ivall(self) -> None:
        self._add("CCTL.IVALL", lambda _m: insn_cctl_ivall())

    def nanosleep(self, cycles: int = 32) -> None:
        self._add("NANOSLEEP", lambda _m: insn_nanosleep(cycles))

    def lower_to_sasser(self) -> tuple[SasserProgram, AllocationReport]:
        verify_vreg_program(self)
        report = allocate_registers(self, max_regs=self.max_regs)
        sasser = SasserProgram(
            self.name, self.params, self.user_smem_bytes,
            required_block_dim=self.required_block_dim, launch_contract=self.launch_contract,
        )
        idx_to_labels: dict[int, list[str]] = {}
        for lbl, idx in self._labels.items():
            idx_to_labels.setdefault(idx, []).append(lbl)
        for idx, insn in enumerate(self._insns):
            for lbl in idx_to_labels.get(idx, ()):
                sasser.label(lbl)
            sasser.emit(insn.lower_fn(report.phys_map))
        return sasser, report

    def assemble(self) -> AssembledCubin:
        sasser, _ = self.lower_to_sasser()
        return sasser.assemble()


# ---- Composable Micro-Stages ----


def stage_load_bf16x8(prog: VRegProgram, v_ptr_pair: VRegBundle, v_byte_off: VReg | None = None, *, strong_sys: bool = False, offset: int = 0) -> VRegBundle:
    u_desc = prog.ensure_global_desc()
    addr = prog.imad_wide_u32_imm(prog.new_bundle(2, align=2, name="ldg_addr"), v_byte_off, 1, v_ptr_pair) if v_byte_off is not None else v_ptr_pair
    vec4 = prog.new_bundle(4, align=4, name="bf16x8_ld")
    prog.ldg_e(vec4, addr, u_desc, width=MemWidth.B128, offset=offset, strong_sys=strong_sys)
    return vec4


def stage_store_bf16x8(prog: VRegProgram, v_ptr_pair: VRegBundle, v_byte_off: VReg | None, v_vec4: VRegBundle, *, strong_sys: bool = False, offset: int = 0) -> None:
    u_desc = prog.ensure_global_desc()
    addr = prog.imad_wide_u32_imm(prog.new_bundle(2, align=2, name="stg_addr"), v_byte_off, 1, v_ptr_pair) if v_byte_off is not None else v_ptr_pair
    prog.stg_e(addr, v_vec4, u_desc, width=MemWidth.B128, offset=offset, strong_sys=strong_sys)


def stage_unpack_bf16x8_f32(prog: VRegProgram, v_vec4: VRegBundle) -> list[VReg]:
    out: list[VReg] = []
    for k in range(4):
        out.append(prog.prmt_imm(prog.new_vreg(f"u_lo_{k}"), v_vec4[k], 0x1044, VRZ))
        out.append(prog.prmt_imm(prog.new_vreg(f"u_hi_{k}"), v_vec4[k], 0x3244, VRZ))
    return out


def stage_pack_f32x8_bf16(prog: VRegProgram, v_f32_8: Sequence[VReg]) -> VRegBundle:
    if len(v_f32_8) != 8:
        raise ValueError(f"Expected 8 FP32 VRegs, got {len(v_f32_8)}")
    out4 = prog.new_bundle(4, align=4, name="bf16x8_pk")
    for k in range(4):
        prog.f2fp_bf16_pack(out4[k], v_f32_8[2 * k + 1], v_f32_8[2 * k])
    return out4


def stage_bf16x8_add_f32(prog: VRegProgram, v_a4: VRegBundle, v_b4: VRegBundle) -> list[VReg]:
    ua, ub = stage_unpack_bf16x8_f32(prog, v_a4), stage_unpack_bf16x8_f32(prog, v_b4)
    return [prog.fadd(prog.new_vreg(f"sum_{k}"), a, b) for k, (a, b) in enumerate(zip(ua, ub))]


def stage_f32x8_accum_sq(prog: VRegProgram, v_sum_sq: VReg, v_vals: Sequence[VReg]) -> VReg:
    for v in v_vals:
        prog.ffma(v_sum_sq, v, v, v_sum_sq)
    return v_sum_sq


def stage_warp_reduce_sum(
    prog: VRegProgram, v_acc: VReg, *, xor_masks: Sequence[int] | None = None,
    mma_morphism: Callable[[int], tuple[tuple[int, int], ...]] | None = None, warp_size: int = 32,
) -> VReg:
    if xor_masks is not None and mma_morphism is not None:
        raise ValueError("Specify at most one of xor_masks or mma_morphism")
    masks = (
        tuple(reversed(derive_row_reduce_xor_masks_from_morphism(warp_size, mma_morphism)))
        if mma_morphism is not None
        else tuple(int(m) for m in xor_masks) if xor_masks is not None else (16, 8, 4, 2, 1)
    )
    cur = v_acc
    for delta in masks:
        other = prog.shfl_bfly(prog.new_vreg(f"shfl_{delta}"), cur, delta)
        cur = prog.fadd(prog.new_vreg(f"wsum_{delta}"), cur, other)
    return cur


def stage_layout_swizzle_offset(prog: VRegProgram, v_byte_off: VReg, layout: LayoutMorphism) -> VReg:
    bits, base, shift = int(layout.swizzle_bits), int(layout.swizzle_base), int(layout.swizzle_shift)
    if bits <= 0 or base >= 32 or shift >= 32:
        return v_byte_off
    if base < 0 or shift < 0:
        raise ValueError(f"LayoutMorphism swizzle_base ({base}) and swizzle_shift ({shift}) must be >= 0")
    smask = (((1 << min(bits, 32)) - 1) << base) & 0xFFFFFFFF
    if smask == 0:
        return v_byte_off
    if shift > base:
        if shift - base >= 32:
            return v_byte_off
        shifted = prog.shf_r_u32(prog.new_vreg("swz_shr"), v_byte_off, shift - base)
    elif shift < base:
        if base - shift >= 32:
            return v_byte_off
        shifted = prog.imad_imm(prog.new_vreg("swz_shl"), v_byte_off, 1 << (base - shift), VRZ)
    else:
        shifted = v_byte_off
    return prog.lop3_imm(prog.new_vreg("swz_off"), shifted, smask, v_byte_off, 0x6A)


def stage_rope_2d_f32(prog: VRegProgram, v_even: VReg, v_odd: VReg, v_cos: VReg, v_sin: VReg, *, inverse: bool = False) -> tuple[VReg, VReg]:
    v_nsin = prog.lop3_imm(prog.new_vreg("rope_nsin"), v_sin, 0x80000000, VRZ, 0x3C)
    t_ec = prog.fmul(prog.new_vreg("rope_ec"), v_even, v_cos)
    t_oc = prog.fmul(prog.new_vreg("rope_oc"), v_odd, v_cos)
    if inverse:
        return prog.ffma(prog.new_vreg("rope_e"), v_odd, v_sin, t_ec), prog.ffma(prog.new_vreg("rope_o"), v_even, v_nsin, t_oc)
    return prog.ffma(prog.new_vreg("rope_e"), v_odd, v_nsin, t_ec), prog.ffma(prog.new_vreg("rope_o"), v_even, v_sin, t_oc)


def stage_rope_2d_bf16x8(prog: VRegProgram, v_in4: VRegBundle, v_cos4: VRegBundle | Sequence[VReg], v_sin4: VRegBundle | Sequence[VReg], *, inverse: bool = False) -> VRegBundle:
    if len(v_cos4) != 4 or len(v_sin4) != 4:
        raise ValueError("stage_rope_2d_bf16x8 expects 4 cos and 4 sin FP32 VRegs")
    out4 = prog.new_bundle(4, align=4, name="rope_bf16x8")
    for k in range(4):
        re, ro = stage_rope_2d_f32(
            prog, prog.prmt_imm(prog.new_vreg(f"rp_e_{k}"), v_in4[k], 0x1044, VRZ),
            prog.prmt_imm(prog.new_vreg(f"rp_o_{k}"), v_in4[k], 0x3244, VRZ), v_cos4[k], v_sin4[k], inverse=inverse,
        )
        prog.f2fp_bf16_pack(out4[k], ro, re)
    return out4


def stage_diagonal_gauge_f32(prog: VRegProgram, vals: Sequence[VReg], scales: Sequence[VReg], *, inverse: bool = False) -> list[VReg]:
    if len(vals) != len(scales):
        raise ValueError("stage_diagonal_gauge_f32 length mismatch")
    out: list[VReg] = []
    for idx, (sv, dv) in enumerate(zip(vals, scales)):
        if inverse:
            pnz = prog.fsetp_reg(prog.new_pred(f"dg_nz_{idx}"), CmpOp.NE, dv, VRZ)
            qv = prog.fmul(prog.new_vreg(f"dg_out_{idx}"), sv, prog.mufu_rcp(prog.new_vreg(f"dg_rcp_{idx}"), dv))
            prog.mov_imm(qv, 0, pred=pnz, neg=True)
            out.append(qv)
        else:
            out.append(prog.fmul(prog.new_vreg(f"dg_out_{idx}"), sv, dv))
    return out


def stage_cta_reduce_sum_to_inv_rms(
    prog: VRegProgram, v_sum_sq: VReg, v_inv_h: VReg, v_eps: VReg, tid: VReg, smem_off: int = 0, *, safe_rsqrt: bool = True,
) -> VReg:
    wsum = stage_warp_reduce_sum(prog, v_sum_sq)
    wid = prog.shf_r_u32(prog.new_vreg("warp_id"), tid, 5)
    pl0 = prog.isetp_u32_imm(prog.new_pred("p_lane0"), CmpOp.EQ, prog.lop3_and_imm(prog.new_vreg("lane_id"), tid, 0x1F), 0)
    usmem = prog.ensure_smem_base()
    prog.sts_reg(prog.lea_ur(prog.new_vreg("smem_waddr"), wid, usmem, 2), wsum, width=MemWidth.B32, offset=smem_off, pred=pl0)
    prog.bar_sync(0)
    part = prog.new_bundle(4, align=4, name="warp_partials")
    if smem_off == 0:
        prog.lds_ur(part, usmem, width=MemWidth.B128)
    else:
        prog.lds_reg(part, prog.lea_ur(prog.new_vreg("smem_rd"), VRZ, usmem, 0), width=MemWidth.B128, offset=smem_off)
    tot = prog.fadd(prog.new_vreg("tot_sq"), prog.fadd(prog.new_vreg("s01"), part[0], part[1]), prog.fadd(prog.new_vreg("s23"), part[2], part[3]))
    var = prog.ffma(prog.new_vreg("var_eps"), tot, v_inv_h, v_eps)
    inv_rms = prog.new_vreg("inv_rms")
    if safe_rsqrt:
        pnorm = prog.fsetp_geu_abs_imm(prog.new_pred("p_rsq_norm"), var, _F32_MIN_NORMAL_BITS)
        prog.fmul_imm(var, var, _F32_SCALE_UP_BITS, pred=pnorm, neg=True)
        prog.mufu_rsq(inv_rms, var)
        prog.fmul_imm(inv_rms, inv_rms, _F32_SCALE_SQRT_BITS, pred=pnorm, neg=True)
    else:
        prog.mufu_rsq(inv_rms, var)
    prog.bar_sync(0)
    return inv_rms


def stage_rms_scale_bf16x8(prog: VRegProgram, v_in4: VRegBundle, v_w4: VRegBundle, v_inv_rms: VReg) -> VRegBundle:
    xs, ws = stage_unpack_bf16x8_f32(prog, v_in4), stage_unpack_bf16x8_f32(prog, v_w4)
    scaled = [prog.fmul(prog.new_vreg(f"rm_{k}"), prog.fmul(prog.new_vreg(f"rs_{k}"), x, v_inv_rms), w) for k, (x, w) in enumerate(zip(xs, ws))]
    return stage_pack_f32x8_bf16(prog, scaled)


def stage_swiglu_bf16x8(prog: VRegProgram, v_gate4: VRegBundle, v_up4: VRegBundle) -> VRegBundle:
    v_one = prog.mov_imm(prog.new_vreg("f32_one"), _F32_ONE_BITS)
    gs, us = stage_unpack_bf16x8_f32(prog, v_gate4), stage_unpack_bf16x8_f32(prog, v_up4)
    out = []
    for k, (g, u) in enumerate(zip(gs, us)):
        hg = prog.fmul_imm(prog.new_vreg(f"hg_{k}"), g, _F32_HALF_BITS)
        sp = prog.fadd(prog.new_vreg(f"sp_{k}"), prog.mufu_tanh(prog.new_vreg(f"th_{k}"), hg), v_one)
        out.append(prog.fmul(prog.new_vreg(f"sg_{k}"), prog.fmul(prog.new_vreg(f"si_{k}"), hg, sp), u))
    return stage_pack_f32x8_bf16(prog, out)


def stage_fwht64_warp_pair(prog: VRegProgram, v_a: VReg, v_b: VReg, v_lane: VReg | None = None) -> tuple[VReg, VReg]:
    if v_lane is None:
        v_lane = prog.s2r(prog.new_vreg("fwht_lane"), SpecialReg.LANEID)
    ca = prog.fadd(prog.new_vreg("fwht_s0_a"), v_a, v_b)
    cb = prog.fadd(prog.new_vreg("fwht_s0_b"), v_a, v_b, neg_b=True)
    for mask in (1, 2, 4, 8, 16):
        oa = prog.shfl_bfly(prog.new_vreg(f"fwht_oa_{mask}"), ca, mask)
        ob = prog.shfl_bfly(prog.new_vreg(f"fwht_ob_{mask}"), cb, mask)
        phi = prog.isetp_u32_imm(prog.new_pred(f"p_fwht_{mask}"), CmpOp.NE, prog.lop3_and_imm(prog.new_vreg(f"fb_{mask}"), v_lane, mask), 0)
        ca = prog.fsel(prog.new_vreg(f"fna_{mask}"), prog.fadd(prog.new_vreg(f"fda_{mask}"), oa, ca, neg_b=True), prog.fadd(prog.new_vreg(f"fsa_{mask}"), ca, oa), phi)
        cb = prog.fsel(prog.new_vreg(f"fnb_{mask}"), prog.fadd(prog.new_vreg(f"fdb_{mask}"), ob, cb, neg_b=True), prog.fadd(prog.new_vreg(f"fsb_{mask}"), cb, ob), phi)
    return prog.fmul_imm(prog.new_vreg("fwht_out_a"), ca, _F32_INV_SQRT64_BITS), prog.fmul_imm(prog.new_vreg("fwht_out_b"), cb, _F32_INV_SQRT64_BITS)


# ---- Composable Row Pipeline (add / rmsnorm / swiglu / fwht64) ----


_STAGE_ALIASES = {"identity": "identity", "add": "add", "residual": "add", "rmsnorm": "rmsnorm", "rms_norm": "rmsnorm", "swiglu": "swiglu", "fwht64": "fwht64", "fwht": "fwht64"}


def build_vreg_row_pipeline_program(
    name: str, stages: Sequence[str], *, emit_res_out: bool | None = None, max_regs: int = _SM120_MAX_USABLE_GPRS,
) -> VRegProgram:
    """Build a zero-physical-register VRegProgram for a composable BF16x8 row pipeline."""
    norm = tuple(_STAGE_ALIASES[s.strip().lower()] for s in stages)
    has_res, has_rms, has_swiglu = "add" in norm, "rmsnorm" in norm, "swiglu" in norm
    if emit_res_out is None:
        emit_res_out = has_rms and has_res
    params: list[KernelParam] = [KernelParam("p_gate" if (has_swiglu and not has_res) else "p_x", "u64")]
    if has_res:
        params.append(KernelParam("p_res", "u64"))
    if has_swiglu:
        params.append(KernelParam("p_up", "u64"))
    if has_rms:
        params.append(KernelParam("p_w", "u64"))
    params.append(KernelParam("p_out_y", "u64"))
    if emit_res_out:
        params.append(KernelParam("p_out_res", "u64"))
    params.extend([KernelParam("h_vecs", "u32"), KernelParam("row_stride_bytes", "u32")])
    if has_rms:
        params.extend([KernelParam("inv_h", "f32"), KernelParam("eps", "f32")])

    prog = VRegProgram(name, params, user_smem_bytes=16 if has_rms else 0, max_regs=max_regs)
    prog.ensure_global_desc()
    tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    row = prog.s2r(prog.new_vreg("row_m"), SpecialReg.CTAID_X)
    h_vecs = prog.ldc_param("h_vecs")
    row_stride = prog.ldc_param("row_stride_bytes")
    assert isinstance(h_vecs, VReg) and isinstance(row_stride, VReg)

    def _row_ptr(pname: str) -> VRegBundle:
        base = prog.ldc_param(pname, width=MemWidth.B64)
        assert isinstance(base, VRegBundle)
        return prog.imad_wide_u32_reg(prog.new_bundle(2, align=2, name=f"{pname}_r"), row, row_stride, base)

    p_src = _row_ptr("p_gate" if (has_swiglu and not has_res) else "p_x")
    p_res = _row_ptr("p_res") if has_res else None
    p_up = _row_ptr("p_up") if has_swiglu else None
    p_w = _row_ptr("p_w") if has_rms else None
    p_y = _row_ptr("p_out_y")
    p_ores = _row_ptr("p_out_res") if emit_res_out else None

    v_inv_rms: VReg | None = None
    if has_rms:
        v_idx = prog.mov_reg(prog.new_vreg("p1_idx"), tid)
        v_off = prog.imad_imm(prog.new_vreg("p1_off"), tid, 16, VRZ)
        v_ssq = prog.mov_imm(prog.new_vreg("sum_sq"), 0)
        prog.bssy("p1_reconv")
        prog.bra("p1_done", pred=prog.isetp_u32_reg(prog.new_pred("p1_skip"), CmpOp.GE, v_idx, h_vecs))
        prog.label("p1_loop")
        vx = stage_load_bf16x8(prog, p_src, v_off)
        if p_res is not None:
            vals = stage_bf16x8_add_f32(prog, vx, stage_load_bf16x8(prog, p_res, v_off))
            stage_f32x8_accum_sq(prog, v_ssq, vals)
            if p_ores is not None:
                stage_store_bf16x8(prog, p_ores, v_off, stage_pack_f32x8_bf16(prog, vals))
        else:
            stage_f32x8_accum_sq(prog, v_ssq, stage_unpack_bf16x8_f32(prog, vx))
        prog.iadd_imm(v_idx, v_idx, VREG_THREADS_PER_CTA)
        prog.iadd_imm(v_off, v_off, VREG_THREADS_PER_CTA * 16)
        prog.bra("p1_loop", pred=prog.isetp_u32_reg(prog.new_pred("p1_cont"), CmpOp.LT, v_idx, h_vecs))
        prog.label("p1_done")
        prog.bsync()
        prog.label("p1_reconv")
        v_inv_h = prog.ldc_param("inv_h")
        v_eps = prog.ldc_param("eps")
        assert isinstance(v_inv_h, VReg) and isinstance(v_eps, VReg)
        v_inv_rms = stage_cta_reduce_sum_to_inv_rms(prog, v_ssq, v_inv_h, v_eps, tid)

    v_idx2 = prog.mov_reg(prog.new_vreg("p2_idx"), tid)
    v_off2 = prog.imad_imm(prog.new_vreg("p2_off"), tid, 16, VRZ)
    prog.bra("p2_done", pred=prog.isetp_u32_reg(prog.new_pred("p2_skip"), CmpOp.GE, v_idx2, h_vecs))
    prog.label("p2_loop")
    v_cur = stage_load_bf16x8(prog, p_ores if (has_rms and p_ores is not None) else p_src, v_off2)
    if has_res and not has_rms and p_res is not None:
        v_cur = stage_pack_f32x8_bf16(prog, stage_bf16x8_add_f32(prog, v_cur, stage_load_bf16x8(prog, p_res, v_off2)))
    if has_rms and p_w is not None and v_inv_rms is not None:
        v_cur = stage_rms_scale_bf16x8(prog, v_cur, stage_load_bf16x8(prog, p_w, v_off2), v_inv_rms)
    if has_swiglu and p_up is not None:
        v_cur = stage_swiglu_bf16x8(prog, v_cur, stage_load_bf16x8(prog, p_up, v_off2))
    stage_store_bf16x8(prog, p_y, v_off2, v_cur)
    prog.iadd_imm(v_idx2, v_idx2, VREG_THREADS_PER_CTA)
    prog.iadd_imm(v_off2, v_off2, VREG_THREADS_PER_CTA * 16)
    prog.bra("p2_loop", pred=prog.isetp_u32_reg(prog.new_pred("p2_cont"), CmpOp.LT, v_idx2, h_vecs))
    prog.label("p2_done")
    prog.exit()
    return prog


@lru_cache(maxsize=32)
def compose_vreg_row_pipeline(name: str, stages: tuple[str, ...], *, emit_res_out: bool | None = None, max_regs: int = _SM120_MAX_USABLE_GPRS) -> AssembledCubin:
    return build_vreg_row_pipeline_program(name, stages, emit_res_out=emit_res_out, max_regs=max_regs).assemble()


# ---- CodecMicroIR -> VRegSASS Lowering ----


def emit_extract_ue4m3_scale_vreg(prog: VRegProgram, v_sf_word: VReg, p_hi_h: VPred, p_hi_b: VPred, tag: str) -> VReg:
    """Select one UE4M3 byte from packed u32 v_sf_word and convert to FP32."""
    h0 = prog.f2fp_f16_e4m3(prog.new_vreg(f"{tag}_h0"), v_sf_word, hi_half=False)
    h1 = prog.f2fp_f16_e4m3(prog.new_vreg(f"{tag}_h1"), v_sf_word, hi_half=True)
    hp = prog.fsel(prog.new_vreg(f"{tag}_hp"), h1, h0, p_hi_h)
    f0 = prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_f0"), hp, hi_half=False)
    f1 = prog.hadd2_f32_cvt(prog.new_vreg(f"{tag}_f1"), hp, hi_half=True)
    return prog.fsel(prog.new_vreg(f"{tag}_sc"), f1, f0, p_hi_b)


def _emit_rad_sign_flip_vreg(prog: VRegProgram, v_a: VReg, v_b: VReg, v_lane: VReg, mask64: int) -> tuple[VReg, VReg]:
    m = int(mask64) & ((1 << 64) - 1)
    v_bits = prog.mov_imm(prog.new_vreg("rad_m32"), m & 0xFFFFFFFF)
    prog.mov_imm(v_bits, (m >> 32) & 0xFFFFFFFF, pred=prog.isetp_u32_imm(prog.new_pred("rad_hi16"), CmpOp.GE, v_lane, 16))
    for bm, sh in ((8, 16), (4, 8), (2, 4), (1, 2)):
        ps = prog.isetp_u32_imm(prog.new_pred(f"rad_p{bm}"), CmpOp.NE, prog.lop3_and_imm(prog.new_vreg(f"rad_b{bm}"), v_lane, bm), 0)
        prog.shf_r_u32(v_bits, v_bits, sh, pred=ps)
    out = []
    for bit, src, nm in ((1, v_a, "rad_a"), (2, v_b, "rad_b")):
        pneg = prog.isetp_u32_imm(prog.new_pred(f"p_{nm}"), CmpOp.EQ, prog.lop3_and_imm(prog.new_vreg(f"b_{nm}"), v_bits, bit), 0)
        dst = prog.mov_reg(prog.new_vreg(nm), src)
        prog.lop3_imm(dst, dst, 0x80000000, VRZ, 0x3C, pred=pneg)
        out.append(dst)
    return out[0], out[1]


def _emit_packed6_load_vreg(prog: VRegProgram, bp: VRegBundle, v_lane: VReg, u_desc: VURegBundle) -> tuple[VReg, VReg]:
    gaddr = prog.imad_wide_u32_imm(prog.new_bundle(2, align=2, name="p6_ga"), prog.shf_r_u32(prog.new_vreg("p6_g"), v_lane, 3), 12, bp)
    sub = prog.lop3_and_imm(prog.new_vreg("p6_sub"), v_lane, 7)
    w = [prog.ldg_e(prog.new_vreg(f"p6_w{i}"), gaddr, u_desc, width=MemWidth.B32, offset=4 * i) for i in range(3)]
    assert all(isinstance(x, VReg) for x in w)
    w0, w1, w2 = w  # type: ignore[misc]
    u12 = prog.lop3_and_imm(prog.new_vreg("p6_u12"), w0, 0xFFF)
    for idx, src, sh in ((1, w0, 12), (3, w1, 4), (4, w1, 16), (6, w2, 8), (7, w2, 20)):
        prog.shf_r_u32(u12, src, sh, pred=prog.isetp_u32_imm(prog.new_pred(f"p6_s{idx}"), CmpOp.EQ, sub, idx))
    for idx, lo_w, lo_sh, hi_w, hi_mul in ((2, w0, 24, w1, 256), (5, w1, 28, w2, 16)):
        p = prog.isetp_u32_imm(prog.new_pred(f"p6_s{idx}"), CmpOp.EQ, sub, idx)
        prog.lop3_reg(u12, prog.shf_r_u32(prog.new_vreg(f"p6_{idx}l"), lo_w, lo_sh), prog.imad_imm(prog.new_vreg(f"p6_{idx}h"), hi_w, hi_mul, VRZ), VRZ, 0xFC, pred=p)
    return prog.lop3_and_imm(prog.new_vreg("p6_a"), u12, 63), prog.lop3_and_imm(prog.new_vreg("p6_b"), prog.shf_r_u32(prog.new_vreg("p6_bs"), u12, 6), 63)


def lower_codec_micro_ir_to_vreg(
    prog: VRegProgram, micro: CodecMicroProgram, buf_ptrs: dict[str, VRegBundle], v_lane: VReg | None = None,
    *, v_blk_idx: VReg | None = None, v_k_blk: VReg | None = None, scalars: dict[str, VReg] | None = None,
) -> tuple[VReg, VReg]:
    """Lower a decode CodecMicroProgram into physical-register-free VRegProgram ops."""
    if micro.direction != "decode":
        raise ValueError(f"Expected direction='decode', got {micro.direction!r}")
    type_check_codec_micro_program(micro)
    u_desc = prog.ensure_global_desc()
    if v_lane is None:
        v_lane = prog.s2r(prog.new_vreg("c_lane"), SpecialReg.LANEID)
    v_l2 = prog.imad_imm(prog.new_vreg("c_l2"), v_lane, 2, VRZ)
    v_l2_1 = prog.iadd_imm(prog.new_vreg("c_l2_1"), v_l2, 1)
    spec_by = {sp.name: sp for sp in micro.inputs}
    bcache: dict[str, VRegBundle] = {}

    def _bptr(name: str) -> VRegBundle:
        if name in bcache:
            return bcache[name]
        base, spec = buf_ptrs[name], spec_by[name]
        if v_blk_idx is None or spec.role in ("global_scale", "lut"):
            bcache[name] = base
            return base
        iv = v_k_blk if (spec.role == "diag" and v_k_blk is not None) else v_blk_idx
        bp = prog.imad_wide_u32_imm(prog.new_bundle(2, align=2, name=f"bp_{name}"), iv, spec.block_bytes, base)
        bcache[name] = bp
        return bp

    ssa: dict[str, tuple[VReg, VReg]] = {}
    packed_raw: dict[str, tuple[str, VReg]] = {}
    _LOAD_TBL = {"nibble": (1, MemWidth.U8, 0xF, 4, "nibble_u8"), "byte": (2, MemWidth.U16, 0xFF, 8, "byte_u16"), "u16": (4, MemWidth.B32, 0xFFFF, 16, "u16_b32")}

    for op in micro.ops:
        if isinstance(op, LoadBitsOp):
            bp = _bptr(op.buf_name)
            if op.packing in _LOAD_TBL:
                stride, mw, mask, sh, ptag = _LOAD_TBL[op.packing]
                addr = prog.imad_wide_u32_imm(prog.new_bundle(2, align=2, name=f"{op.out}_a"), v_lane, stride, bp)
                raw = prog.ldg_e(prog.new_vreg(f"{op.out}_raw"), addr, u_desc, width=mw)
                assert isinstance(raw, VReg)
                va = prog.lop3_and_imm(prog.new_vreg(f"{op.out}_lo"), raw, mask)
                vb = prog.shf_r_u32(prog.new_vreg(f"{op.out}_hi"), raw, sh)
                if op.packing == "nibble":
                    vb = prog.lop3_and_imm(prog.new_vreg(f"{op.out}_him"), vb, mask)
                packed_raw[op.out] = (ptag, raw)
                ssa[op.out] = (va, vb)
            elif op.packing == "u32":
                addr = prog.imad_wide_u32_imm(prog.new_bundle(2, align=2, name=f"{op.out}_a"), v_lane, 8, bp)
                r64 = prog.ldg_e(prog.new_bundle(2, align=2, name=f"{op.out}_r64"), addr, u_desc, width=MemWidth.B64)
                assert isinstance(r64, VRegBundle)
                ssa[op.out] = (r64[0], r64[1])
            elif op.packing == "packed6_3w8l":
                ssa[op.out] = _emit_packed6_load_vreg(prog, bp, v_lane, u_desc)
            else:
                raise ValueError(f"Unsupported LoadBitsOp packing: {op.packing!r}")
        elif isinstance(op, DequantAtomOp):
            sa, sb = ssa[op.src]
            pk = packed_raw.get(op.src)
            if op.atom_kind in ("NVFP4", "MXFP8"):
                is_fp4 = op.atom_kind == "NVFP4"
                raw = pk[1] if (pk is not None and pk[0] == ("nibble_u8" if is_fp4 else "byte_u16")) else prog.imad_imm(prog.new_vreg(f"{op.out}_pk"), sb, 16 if is_fp4 else 256, sa)
                h2 = prog.f2fp_f16_e2m1(prog.new_vreg(f"{op.out}_h2"), raw) if is_fp4 else prog.f2fp_f16_e4m3(prog.new_vreg(f"{op.out}_h2"), raw)
                ssa[op.out] = (prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_a"), h2, hi_half=False), prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_b"), h2, hi_half=True))
            elif op.atom_kind in ("INT8", "INT4", "INT6"):
                if op.atom_kind == "INT6":
                    vb = prog.mov_imm(prog.new_vreg(f"{op.out}_bi"), _f32_bits(8388608.0 - float(op.bias)))
                    ma, mb = prog.lop3_imm(prog.new_vreg(f"{op.out}_ma"), sa, 0x4B000000, VRZ, 0xFC), prog.lop3_imm(prog.new_vreg(f"{op.out}_mb"), sb, 0x4B000000, VRZ, 0xFC)
                else:
                    imm = 0x4B000080 if op.atom_kind == "INT8" else 0x4B000008
                    vb = prog.mov_imm(prog.new_vreg(f"{op.out}_bi"), imm)
                    ma, mb = prog.lop3_imm(prog.new_vreg(f"{op.out}_ma"), sa, imm, VRZ, 0x3C), prog.lop3_imm(prog.new_vreg(f"{op.out}_mb"), sb, imm, VRZ, 0x3C)
                ssa[op.out] = (prog.fadd(prog.new_vreg(f"{op.out}_a"), ma, vb, neg_b=True), prog.fadd(prog.new_vreg(f"{op.out}_b"), mb, vb, neg_b=True))
            elif op.atom_kind == "BF16":
                if pk is not None and pk[0] == "u16_b32":
                    ssa[op.out] = (prog.prmt_imm(prog.new_vreg(f"{op.out}_a"), pk[1], 0x1044, VRZ), prog.prmt_imm(prog.new_vreg(f"{op.out}_b"), pk[1], 0x3244, VRZ))
                else:
                    ssa[op.out] = (prog.prmt_imm(prog.new_vreg(f"{op.out}_a"), sa, 0x1044, VRZ), prog.prmt_imm(prog.new_vreg(f"{op.out}_b"), sb, 0x1044, VRZ))
            elif op.atom_kind == "FP16":
                if pk is not None and pk[0] == "u16_b32":
                    ssa[op.out] = (prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_a"), pk[1], hi_half=False), prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_b"), pk[1], hi_half=True))
                else:
                    ssa[op.out] = (prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_a"), sa, hi_half=False), prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_b"), sb, hi_half=False))
            elif op.atom_kind == "FP32":
                ssa[op.out] = (sa, sb)
            elif op.atom_kind == "LUT16":
                assert op.lut_buf is not None
                lbp = _bptr(op.lut_buf)
                da = prog.ldg_e(prog.new_vreg(f"{op.out}_a"), prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), sa, 4, lbp), u_desc, width=MemWidth.B32)
                db = prog.ldg_e(prog.new_vreg(f"{op.out}_b"), prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), sb, 4, lbp), u_desc, width=MemWidth.B32)
                assert isinstance(da, VReg) and isinstance(db, VReg)
                ssa[op.out] = (da, db)
            else:
                raise ValueError(f"Unsupported DequantAtomOp: {op.atom_kind!r}")
        elif isinstance(op, ScaleApplyOp):
            sa, sb = ssa[op.src]
            v_sc: VReg | None = None
            if op.scale_fmt != "none":
                assert op.scale_buf is not None
                sbp = _bptr(op.scale_buf)
                eb = 1 if op.scale_fmt in ("e4m3", "e8m0") else (2 if op.scale_fmt == "fp16" else 4)
                saddr = sbp if op.block_size >= 64 else prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), prog.shf_r_u32(prog.new_vreg(), v_lane, (op.block_size // 2).bit_length() - 1), eb, sbp)
                if op.scale_fmt == "e4m3":
                    u8 = prog.ldg_e(prog.new_vreg(), saddr, u_desc, width=MemWidth.U8)
                    assert isinstance(u8, VReg)
                    v_sc = prog.hadd2_f32_cvt(prog.new_vreg(), prog.f2fp_f16_e4m3(prog.new_vreg(), u8))
                elif op.scale_fmt == "e8m0":
                    e8 = prog.ldg_e(prog.new_vreg(), saddr, u_desc, width=MemWidth.U8)
                    assert isinstance(e8, VReg)
                    v_sc = prog.imad_imm(prog.new_vreg(), e8, 0x00800000, VRZ)
                    prog.mov_imm(v_sc, 0x00400000, pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.EQ, e8, 0))
                    prog.mov_imm(v_sc, 0, pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.EQ, e8, 255))
                elif op.scale_fmt == "fp16":
                    u16 = prog.ldg_e(prog.new_vreg(), saddr, u_desc, width=MemWidth.U16)
                    assert isinstance(u16, VReg)
                    v_sc = prog.hadd2_f32_cvt(prog.new_vreg(), u16)
                elif op.scale_fmt == "fp32":
                    f32 = prog.ldg_e(prog.new_vreg(), saddr, u_desc, width=MemWidth.B32)
                    assert isinstance(f32, VReg)
                    v_sc = f32
                else:
                    raise ValueError(f"Unsupported scale_fmt: {op.scale_fmt!r}")
            if op.row_scale_buf is not None and op.global_scale_mode != "none":
                v_gs = prog.ldg_e(prog.new_vreg(), _bptr(op.row_scale_buf), u_desc, width=MemWidth.B32)
                assert isinstance(v_gs, VReg)
                v_sc = v_gs if v_sc is None else prog.fmul(prog.new_vreg(), v_sc, v_gs)
            ssa[op.out] = (sa, sb) if v_sc is None else (prog.fmul(prog.new_vreg(), sa, v_sc), prog.fmul(prog.new_vreg(), sb, v_sc))
        elif isinstance(op, DiagonalGaugeOp):
            sa, sb = ssa[op.src]
            dp = prog.ldg_e(prog.new_bundle(2, align=2), prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), v_lane, 8, _bptr(op.diag_buf)), u_desc, width=MemWidth.B64)
            assert isinstance(dp, VRegBundle)
            res = stage_diagonal_gauge_f32(prog, (sa, sb), (dp[0], dp[1]), inverse=op.inverse)
            ssa[op.out] = (res[0], res[1])
        elif isinstance(op, OrthoTransformOp):
            ca, cb = ssa[op.src]
            if op.kind in ("rad_fwht64", "rad_ifwht64") and op.apply_pre_sign:
                ca, cb = _emit_rad_sign_flip_vreg(prog, ca, cb, v_lane, op.rad_sign_mask)
            ca, cb = stage_fwht64_warp_pair(prog, ca, cb, v_lane)
            if op.kind in ("rad_fwht64", "rad_ifwht64") and op.apply_post_sign:
                ca, cb = _emit_rad_sign_flip_vreg(prog, ca, cb, v_lane, op.rad_sign_mask)
            ssa[op.out] = (ca, cb)
        elif isinstance(op, CombineStrataOp):
            if op.op == "select":
                assert op.selector is not None and scalars is not None
                psel = prog.isetp_u32_imm(prog.new_pred(), CmpOp.NE, scalars[op.selector], 0)
                (s0a, s0b), (s1a, s1b) = ssa[op.sources[0]], ssa[op.sources[1]]
                ssa[op.out] = (prog.fsel(prog.new_vreg(), s0a, s1a, psel), prog.fsel(prog.new_vreg(), s0b, s1b, psel))
            elif op.op == "add":
                pairs = []
                if op.stratum_ranges and len(op.stratum_ranges) == len(op.sources):
                    for sname, (lo, hi) in zip(op.sources, op.stratum_ranges):
                        sa, sb = ssa[sname]
                        m_ab = []
                        for sv, lvar in ((sa, v_l2), (sb, v_l2_1)):
                            mv = prog.mov_imm(prog.new_vreg(), 0)
                            if lo == 0 and hi >= 64:
                                prog.mov_reg(mv, sv)
                            elif lo == 0:
                                prog.mov_reg(mv, sv, pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.LT, lvar, hi))
                            elif hi >= 64:
                                prog.mov_reg(mv, sv, pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.GE, lvar, lo))
                            else:
                                prog.mov_reg(mv, sv, pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.GE, lvar, lo))
                                prog.mov_imm(mv, 0, pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.LT, lvar, hi), neg=True)
                            m_ab.append(mv)
                        pairs.append((m_ab[0], m_ab[1]))
                else:
                    pairs = [ssa[s] for s in op.sources]
                aa, ab = pairs[0]
                for na, nb in pairs[1:]:
                    aa, ab = prog.fadd(prog.new_vreg(), aa, na), prog.fadd(prog.new_vreg(), ab, nb)
                ssa[op.out] = (aa, ab)
            else:
                raise ValueError(f"Unsupported CombineStrataOp: {op.op!r}")
        else:
            raise TypeError(f"Unsupported CodecMicroOp: {type(op)}")
    return ssa[micro.result_ssa]


def build_vreg_codec_gemv_program(
    name: str, weight_codec: CodecExpr, *, activation: str | None = None,
    skip_fwht: bool = False, softcap: float = 0.0, max_regs: int = _SM120_MAX_USABLE_GPRS,
) -> VRegProgram:
    """Build VRegProgram for CodecMicroIR decode o FMA dot o warp_reduce_sum."""
    micro = lower_codec_expr(weight_codec, direction="decode", skip_fwht=skip_fwht)
    params = [KernelParam("p_x", "u64")] + [
        KernelParam(f"w_{sp.name}", "u32") if sp.is_scalar else KernelParam(f"p_w_{sp.name}", "u64")
        for sp in micro.inputs
    ] + [KernelParam("p_y", "u64"), KernelParam("M", "u32"), KernelParam("N", "u32"), KernelParam("num_k_blocks", "u32")]
    prog = VRegProgram(name, params, user_smem_bytes=0, max_regs=max_regs)
    u_desc = prog.ensure_global_desc()
    tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    warp, lane = prog.shf_r_u32(prog.new_vreg("warp"), tid, 5), prog.lop3_and_imm(prog.new_vreg("lane"), tid, 0x1F)
    v_n = prog.imad_imm(prog.new_vreg("n"), prog.s2r(prog.new_vreg("cx"), SpecialReg.CTAID_X), 4, warp)
    v_m = prog.s2r(prog.new_vreg("m"), SpecialReg.CTAID_Y)
    v_M, v_N, v_nkb = prog.ldc_param("M"), prog.ldc_param("N"), prog.ldc_param("num_k_blocks")
    assert isinstance(v_M, VReg) and isinstance(v_N, VReg) and isinstance(v_nkb, VReg)
    prog.exit(pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.GE, v_m, v_M))
    prog.exit(pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.GE, v_n, v_N))
    prog.exit(pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.EQ, v_nkb, 0))
    px = prog.ldc_param("p_x", width=MemWidth.B64)
    assert isinstance(px, VRegBundle)
    px_row = prog.imad_wide_u32_reg(prog.new_bundle(2, align=2), v_m, prog.imad_imm(prog.new_vreg(), v_nkb, 256, VRZ), px)
    v_xoff = prog.imad_imm(prog.new_vreg("xoff"), lane, 8, VRZ)
    buf_ptrs: dict[str, VRegBundle] = {}
    scalars: dict[str, VReg] = {}
    for sp in micro.inputs:
        if sp.is_scalar:
            sv = prog.ldc_param(f"w_{sp.name}")
            assert isinstance(sv, VReg)
            scalars[sp.name] = sv
        else:
            pv = prog.ldc_param(f"p_w_{sp.name}", width=MemWidth.B64)
            assert isinstance(pv, VRegBundle)
            buf_ptrs[sp.name] = pv
    v_blk = prog.imad_reg(prog.new_vreg("blk"), v_n, v_nkb, VRZ)
    v_kb, v_acc = prog.mov_imm(prog.new_vreg("kb"), 0), prog.mov_imm(prog.new_vreg("acc"), 0)
    lbl = prog.fresh_label("k_loop")
    prog.label(lbl)
    wa, wb = lower_codec_micro_ir_to_vreg(prog, micro, buf_ptrs, lane, v_blk_idx=v_blk, v_k_blk=v_kb, scalars=scalars)
    xp = prog.ldg_e(prog.new_bundle(2, align=2), prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), v_xoff, 1, px_row), u_desc, width=MemWidth.B64)
    assert isinstance(xp, VRegBundle)
    prog.ffma(v_acc, xp[0], wa, v_acc)
    prog.ffma(v_acc, xp[1], wb, v_acc)
    prog.iadd_imm(v_xoff, v_xoff, 256)
    prog.iadd_imm(v_blk, v_blk, 1)
    prog.iadd_imm(v_kb, v_kb, 1)
    prog.bra(lbl, pred=prog.isetp_u32_reg(prog.new_pred(), CmpOp.LT, v_kb, v_nkb))
    tot = stage_warp_reduce_sum(prog, v_acc)
    if softcap > 0.0:
        tot = prog.fmul_imm(prog.new_vreg(), prog.mufu_tanh(prog.new_vreg(), prog.fmul_imm(prog.new_vreg(), tot, _f32_bits(1.0 / softcap))), _f32_bits(softcap))
    if activation:
        act = activation.strip().lower()
        if act == "silu":
            hg = prog.fmul_imm(prog.new_vreg(), tot, _F32_HALF_BITS)
            tot = prog.fmul(prog.new_vreg(), hg, prog.fadd(prog.new_vreg(), prog.mufu_tanh(prog.new_vreg(), hg), prog.mov_imm(prog.new_vreg(), _F32_ONE_BITS)))
        elif act == "relu":
            tot = prog.fmnmx(prog.new_vreg(), tot, VRZ, is_max=True)
        elif act == "tanh":
            tot = prog.mufu_tanh(prog.new_vreg(), tot)
        elif act not in ("none", "identity"):
            raise ValueError(f"Unsupported activation: {activation!r}")
    py = prog.ldc_param("p_y", width=MemWidth.B64)
    assert isinstance(py, VRegBundle)
    yaddr = prog.imad_wide_u32_imm(prog.new_bundle(2, align=2), prog.imad_reg(prog.new_vreg(), v_m, v_N, v_n), 4, py)
    prog.stg_e(yaddr, tot, u_desc, width=MemWidth.B32, pred=prog.isetp_u32_imm(prog.new_pred(), CmpOp.EQ, lane, 0))
    prog.exit()
    return prog


def compose_vreg_codec_gemv_cubin(
    name: str, weight_codec: CodecExpr, *, activation: str | None = None,
    skip_fwht: bool = False, softcap: float = 0.0, max_regs: int = _SM120_MAX_USABLE_GPRS,
) -> AssembledCubin:
    return build_vreg_codec_gemv_program(name, weight_codec, activation=activation, skip_fwht=skip_fwht, softcap=softcap, max_regs=max_regs).assemble()


__all__ = [
    "AllocationReport",
    "BasicBlock",
    "LiveInterval",
    "PhysMap",
    "RegisterAllocationError",
    "VPT",
    "VPred",
    "VREG_THREADS_PER_CTA",
    "VRZ",
    "VReg",
    "VRegBundle",
    "VRegInsn",
    "VRegProgram",
    "VURZ",
    "VUReg",
    "VURegBundle",
    "allocate_registers",
    "analyze_liveness",
    "build_vreg_codec_gemv_program",
    "build_vreg_row_pipeline_program",
    "compose_vreg_codec_gemv_cubin",
    "compose_vreg_row_pipeline",
    "emit_extract_ue4m3_scale_vreg",
    "lower_codec_micro_ir_to_vreg",
    "stage_bf16x8_add_f32",
    "stage_cta_reduce_sum_to_inv_rms",
    "stage_diagonal_gauge_f32",
    "stage_f32x8_accum_sq",
    "stage_fwht64_warp_pair",
    "stage_layout_swizzle_offset",
    "stage_load_bf16x8",
    "stage_pack_f32x8_bf16",
    "stage_rms_scale_bf16x8",
    "stage_rope_2d_bf16x8",
    "stage_rope_2d_f32",
    "stage_store_bf16x8",
    "stage_swiglu_bf16x8",
    "stage_unpack_bf16x8_f32",
    "stage_warp_reduce_sum",
]
