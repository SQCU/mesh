# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Virtual-Register SSA IR, Exact CFG Liveness, Linear-Scan Allocator & Composable SM120 Stages.

Provides a zero-physical-register compositional layer on top of ``sm120_isa`` and
``sm120_assembler``:
  - ``VReg`` (32-bit virtual GPR), ``VRegBundle`` (2-reg 64-bit aligned address pairs
    and 4-reg 128-bit aligned vector quads), ``VPred`` (virtual predicate),
    ``VUReg`` / ``VURegBundle`` (virtual uniform registers).
  - Exact fixed-point CFG dataflow liveness (``live_in`` / ``live_out``) across
    basic blocks, labels, diamonds, and backward loop edges.
  - Alignment-aware linear-scan physical register allocator with fragmentation-
    reducing packing, clean ``RegisterAllocationError`` on cap overflow, and
    exact ``peak_regs`` / ``max_pred_regs`` reporting.
  - Physical-register-free composable ``VRegStage`` primitives and
    ``compose_vreg_row_pipeline`` compiling arbitrary row pipelines directly to
    ``sm_120a`` ELF64 ``AssembledCubin``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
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
from .vreg_verifier import KernelLaunchContract, verify_vreg_program
from .sm120_isa import (
    PT,
    RZ,
    SM120_DESC_CBANK_OFFSET,
    SM120_RESERVED_SMEM_BYTES,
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
    insn_nop,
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
from .tile_monoid_ir import (
    LayoutMorphism,
    derive_row_reduce_xor_masks_from_morphism,
)

# IEEE-754 bit constants for SM120 FP32 math
_F32_MIN_NORMAL_BITS = 0x00800000  # 1.17549435e-38f
_F32_SCALE_UP_BITS = 0x4B800000  # 2^24 = 16777216.0f
_F32_SCALE_SQRT_BITS = 0x45800000  # 2^12 = 4096.0f
_F32_HALF_BITS = 0x3F000000  # 0.5f
_F32_ONE_BITS = 0x3F800000  # 1.0f
_F32_INV_SQRT64_BITS = 0x3E000000  # 0.125f = 1 / sqrt(64)

_SM120_MAX_USABLE_GPRS = 252  # Hardware reserves top 2 regs; max ABI reg_count=255
_SM120_MAX_PREDS = 7  # P0..P6 (P7 = PT)
_SM120_MIN_UREG = 4  # Match SM120 convention (UR4..UR62)
_SM120_MAX_UREGS = 63  # UR0..UR62 (UR63 = URZ)

VREG_THREADS_PER_CTA = 128  # 4 warps x 32 lanes


class RegisterAllocationError(RuntimeError):
    """Raised when alignment-aware linear-scan allocation exceeds the register cap."""


# ---- Virtual Register Value Types ----


@dataclass(frozen=True)
class VReg:
    """Single 32-bit virtual general-purpose register (or lane of a VRegBundle)."""

    id: int
    name: str = ""
    bundle_id: int | None = None
    lane_index: int = 0
    is_zero: bool = False

    def __repr__(self) -> str:
        if self.is_zero:
            return "VRZ"
        tag = f"({self.name})" if self.name else ""
        if self.bundle_id is not None:
            return f"%b{self.bundle_id}[{self.lane_index}]{tag}"
        return f"%r{self.id}{tag}"


@dataclass(frozen=True)
class VRegBundle:
    """Contiguous aligned bundle of virtual GPRs (width=2 for u64 ptrs, width=4 for 128b)."""

    id: int
    width: int
    align: int
    lanes: tuple[VReg, ...]
    name: str = ""

    def __post_init__(self) -> None:
        if self.width not in (1, 2, 4):
            raise ValueError(f"VRegBundle width must be 1, 2, or 4, got {self.width}")
        if self.align not in (1, 2, 4) or self.align < self.width:
            raise ValueError(
                f"VRegBundle align ({self.align}) must be in {{1,2,4}} and >= width ({self.width})"
            )
        if len(self.lanes) != self.width:
            raise ValueError("VRegBundle lanes length must match width")

    def __getitem__(self, idx: int) -> VReg:
        return self.lanes[idx]

    def __len__(self) -> int:
        return self.width

    def __iter__(self):
        return iter(self.lanes)

    def __repr__(self) -> str:
        tag = f"({self.name})" if self.name else ""
        return f"%b{self.id}:{self.width}x{self.align}{tag}"


@dataclass(frozen=True)
class VPred:
    """Virtual predicate register (allocated into SM120 physical P0..P6)."""

    id: int
    name: str = ""
    is_true: bool = False

    def __repr__(self) -> str:
        if self.is_true:
            return "VPT"
        tag = f"({self.name})" if self.name else ""
        return f"%p{self.id}{tag}"


@dataclass(frozen=True)
class VUReg:
    """Single 32-bit virtual uniform register (allocated into UR4..UR62)."""

    id: int
    name: str = ""
    bundle_id: int | None = None
    lane_index: int = 0
    is_zero: bool = False

    def __repr__(self) -> str:
        if self.is_zero:
            return "VURZ"
        tag = f"({self.name})" if self.name else ""
        if self.bundle_id is not None:
            return f"%ub{self.bundle_id}[{self.lane_index}]{tag}"
        return f"%ur{self.id}{tag}"


@dataclass(frozen=True)
class VURegBundle:
    """Contiguous aligned bundle of virtual uniform registers (e.g., 64-bit descriptor)."""

    id: int
    width: int
    align: int
    lanes: tuple[VUReg, ...]
    name: str = ""

    def __getitem__(self, idx: int) -> VUReg:
        return self.lanes[idx]

    def __len__(self) -> int:
        return self.width


# Constant hardware zero/true sentinels (never allocated or tracked in liveness)
VRZ = VReg(id=-1, name="RZ", is_zero=True)
VURZ = VUReg(id=-1, name="URZ", is_zero=True)
VPT = VPred(id=-1, name="PT", is_true=True)


# ---- Physical Register Map & Allocation Report ----


@dataclass(frozen=True)
class PhysMap:
    """Resolved physical register lookup passed to each VRegInsn lowering callback."""

    r_map: dict[int, int]  # VReg.id -> physical R index
    b_map: dict[int, int]  # VRegBundle.id -> base physical R index
    p_map: dict[int, int]  # VPred.id -> physical P index (0..6)
    ur_map: dict[int, int]  # VUReg.id -> physical UR index
    ub_map: dict[int, int]  # VURegBundle.id -> base physical UR index

    def r(self, v: VReg) -> int:
        if v.is_zero:
            return RZ
        return self.r_map[v.id]

    def b(self, b: VRegBundle | VReg) -> int:
        if isinstance(b, VReg):
            return self.r(b)
        return self.b_map[b.id]

    def p(self, p: VPred | None) -> int:
        if p is None or p.is_true:
            return PT
        return self.p_map[p.id]

    def ur(self, u: VUReg) -> int:
        if u.is_zero:
            return URZ
        return self.ur_map[u.id]

    def ub(self, ub: VURegBundle | VUReg) -> int:
        if isinstance(ub, VUReg):
            return self.ur(ub)
        return self.ub_map[ub.id]


@dataclass(frozen=True)
class LiveInterval:
    """Inclusive instruction-index live interval [start, end] for one allocation unit."""

    unit_key: tuple[str, int]  # ("r", vreg_id) or ("b", bundle_id)
    start: int
    end: int
    width: int
    align: int
    name: str = ""


@dataclass(frozen=True)
class BasicBlock:
    """Control-flow basic block covering instruction indices [start, end] inclusive."""

    block_id: int
    start: int
    end: int
    succs: tuple[int, ...]


@dataclass(frozen=True)
class AllocationReport:
    """Exact register allocation statistics produced by linear-scan lowering."""

    peak_regs: int  # max_phys_reg + 1 (0 if no GPRs used)
    max_phys_reg: int  # highest physical R index assigned (-1 if none)
    cubin_reg_count: int  # SM120 ABI aligned reg count (granule=8, +2 hw reserved)
    max_pred_regs: int  # number of physical predicate regs P0..P6 used
    max_ureg: int  # highest physical UR index assigned (-1 if none)
    vreg_count: int
    bundle_count: int
    pred_count: int
    insn_count: int
    block_count: int
    reg_intervals: tuple[LiveInterval, ...]
    pred_intervals: tuple[LiveInterval, ...]
    phys_map: PhysMap


# ---- Virtual Instruction ----


@dataclass
class VRegInsn:
    """Single virtual-register SM120 instruction referencing VReg/VRegBundle/VPred."""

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
    for item in items:
        if item is None:
            continue
        if isinstance(item, VRegBundle):
            out.extend(item.lanes)
        elif not item.is_zero:
            out.append(item)
    return tuple(out)


def _filter_ur(*items: VUReg | VURegBundle | None) -> tuple[VUReg, ...]:
    out: list[VUReg] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, VURegBundle):
            out.extend(item.lanes)
        elif not item.is_zero:
            out.append(item)
    return tuple(out)


def _filter_p(*items: VPred | None) -> tuple[VPred, ...]:
    out: list[VPred] = []
    for item in items:
        if item is not None and not item.is_true:
            out.append(item)
    return tuple(out)


def _norm_pred(pred: VPred | None) -> VPred | None:
    if pred is None or pred.is_true:
        return None
    return pred


# ---- CFG Construction & Fixed-Point Liveness Analysis ----


def _build_cfg(
    insns: Sequence[VRegInsn], labels: dict[str, int]
) -> tuple[list[BasicBlock], dict[int, int]]:
    """Split instruction stream into basic blocks and wire CFG successor edges."""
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
                raise ValueError(
                    f"Label {insn.branch_target!r} index {tgt} out of bounds [0, {n})"
                )
            leaders.add(tgt)
            if not insn.is_bssy and idx + 1 < n:
                leaders.add(idx + 1)
        elif insn.is_exit and idx + 1 < n:
            leaders.add(idx + 1)

    sorted_leaders = sorted(leaders)
    start_to_bid = {s: bid for bid, s in enumerate(sorted_leaders)}
    blocks: list[BasicBlock] = []
    for bid, start in enumerate(sorted_leaders):
        end = (sorted_leaders[bid + 1] - 1) if (bid + 1 < len(sorted_leaders)) else (n - 1)
        last = insns[end]
        succs: list[int] = []
        if last.is_exit:
            if last.pred_guard is not None and end + 1 < n:
                succs.append(start_to_bid[end + 1])
        elif last.branch_target is not None and not last.is_bssy:
            tgt_bid = start_to_bid[labels[last.branch_target]]
            succs.append(tgt_bid)
            if last.pred_guard is not None and end + 1 < n:
                fall_bid = start_to_bid[end + 1]
                if fall_bid != tgt_bid:
                    succs.append(fall_bid)
        else:
            if end + 1 < n:
                succs.append(start_to_bid[end + 1])
        blocks.append(BasicBlock(block_id=bid, start=start, end=end, succs=tuple(succs)))

    return blocks, start_to_bid


def _compute_scalar_intervals(
    insns: Sequence[VRegInsn],
    blocks: Sequence[BasicBlock],
    get_reads: Callable[[VRegInsn], tuple[int, ...]],
    get_writes: Callable[[VRegInsn], tuple[int, ...]],
) -> tuple[dict[int, tuple[int, int]], list[set[int]], list[set[int]]]:
    """Fixed-point backward dataflow liveness (live_in / live_out) -> [start, end] per ID."""
    num_blocks = len(blocks)
    use_sets: list[set[int]] = [set() for _ in range(num_blocks)]
    def_sets: list[set[int]] = [set() for _ in range(num_blocks)]

    for b in blocks:
        b_use = use_sets[b.block_id]
        b_def = def_sets[b.block_id]
        for i in range(b.start, b.end + 1):
            insn = insns[i]
            for vid in get_reads(insn):
                if vid not in b_def:
                    b_use.add(vid)
            is_uncond = insn.pred_guard is None
            for vid in get_writes(insn):
                if is_uncond:
                    b_def.add(vid)
                else:
                    # Predicated write preserves old value on inactive lanes:
                    # do not kill prior defs and treat as upward-exposed if not yet defined.
                    if vid not in b_def:
                        b_use.add(vid)

    live_in: list[set[int]] = [set() for _ in range(num_blocks)]
    live_out: list[set[int]] = [set() for _ in range(num_blocks)]

    changed = True
    while changed:
        changed = False
        for b in reversed(blocks):
            bid = b.block_id
            new_out: set[int] = set()
            for s in b.succs:
                new_out |= live_in[s]
            new_in = use_sets[bid] | (new_out - def_sets[bid])
            if new_out != live_out[bid] or new_in != live_in[bid]:
                live_out[bid] = new_out
                live_in[bid] = new_in
                changed = True

    spans: dict[int, list[int]] = {}

    def _touch(vid: int, pos: int) -> None:
        cur = spans.get(vid)
        if cur is None:
            spans[vid] = [pos, pos]
        else:
            if pos < cur[0]:
                cur[0] = pos
            if pos > cur[1]:
                cur[1] = pos

    for i, insn in enumerate(insns):
        for vid in get_reads(insn):
            _touch(vid, i)
        for vid in get_writes(insn):
            _touch(vid, i)

    for b in blocks:
        for vid in live_in[b.block_id]:
            _touch(vid, b.start)
        for vid in live_out[b.block_id]:
            _touch(vid, b.end)

    return {vid: (lo, hi) for vid, (lo, hi) in spans.items()}, live_in, live_out


def analyze_liveness(
    prog: VRegProgram,
) -> tuple[
    list[BasicBlock],
    list[LiveInterval],
    list[LiveInterval],
    list[LiveInterval],
]:
    """Run exact fixed-point CFG liveness for GPRs (with bundles), predicates, and URs."""
    insns = prog._insns
    blocks, _ = _build_cfg(insns, prog._labels)

    r_spans, _, _ = _compute_scalar_intervals(
        insns,
        blocks,
        lambda insn: tuple(v.id for v in insn.reads_r),
        lambda insn: tuple(v.id for v in insn.writes_r),
    )
    p_spans, _, _ = _compute_scalar_intervals(
        insns,
        blocks,
        lambda insn: tuple(p.id for p in insn.reads_p),
        lambda insn: tuple(p.id for p in insn.writes_p),
    )
    ur_spans, _, _ = _compute_scalar_intervals(
        insns,
        blocks,
        lambda insn: tuple(u.id for u in insn.reads_ur),
        lambda insn: tuple(u.id for u in insn.writes_ur),
    )

    # Merge VRegBundle lane intervals into single contiguous bundle intervals
    r_intervals: list[LiveInterval] = []
    for bundle in prog._bundles:
        lane_spans = [r_spans[lane.id] for lane in bundle.lanes if lane.id in r_spans]
        if not lane_spans:
            continue
        r_intervals.append(
            LiveInterval(
                unit_key=("b", bundle.id),
                start=min(s for s, _ in lane_spans),
                end=max(e for _, e in lane_spans),
                width=bundle.width,
                align=bundle.align,
                name=bundle.name,
            )
        )
    for vreg in prog._vregs:
        if vreg.bundle_id is not None or vreg.id not in r_spans:
            continue
        s, e = r_spans[vreg.id]
        r_intervals.append(
            LiveInterval(
                unit_key=("r", vreg.id),
                start=s,
                end=e,
                width=1,
                align=1,
                name=vreg.name,
            )
        )

    p_intervals: list[LiveInterval] = []
    for pred in prog._preds:
        if pred.id not in p_spans:
            continue
        s, e = p_spans[pred.id]
        p_intervals.append(
            LiveInterval(
                unit_key=("p", pred.id),
                start=s,
                end=e,
                width=1,
                align=1,
                name=pred.name,
            )
        )

    ur_intervals: list[LiveInterval] = []
    for ubundle in prog._ubundles:
        lane_spans = [ur_spans[lane.id] for lane in ubundle.lanes if lane.id in ur_spans]
        if not lane_spans:
            continue
        ur_intervals.append(
            LiveInterval(
                unit_key=("ub", ubundle.id),
                start=min(s for s, _ in lane_spans),
                end=max(e for _, e in lane_spans),
                width=ubundle.width,
                align=ubundle.align,
                name=ubundle.name,
            )
        )
    for ureg in prog._uregs:
        if ureg.bundle_id is not None or ureg.id not in ur_spans:
            continue
        s, e = ur_spans[ureg.id]
        ur_intervals.append(
            LiveInterval(
                unit_key=("ur", ureg.id),
                start=s,
                end=e,
                width=1,
                align=1,
                name=ureg.name,
            )
        )

    return blocks, r_intervals, p_intervals, ur_intervals


# ---- Alignment-Aware Linear-Scan Physical Register Allocator ----


def _linear_scan_pool(
    intervals: Sequence[LiveInterval],
    *,
    min_slot: int,
    max_slots: int,
    pool_name: str,
    pack_into_groups: bool = True,
) -> tuple[dict[tuple[str, int], int], int]:
    """Alignment-aware linear-scan allocator over physical slots [min_slot, max_slots).

    Expires active intervals strictly before ``iv.start`` (``active.end < iv.start``)
    so distinct virtual registers read and written by the same instruction never alias.
    For scalar/pair widths, prefers filling partially-occupied 4-register aligned groups
    before opening a fresh 4-aligned quad, minimizing alignment fragmentation and peak regs.
    """
    ordered = sorted(
        intervals, key=lambda iv: (iv.start, -iv.align, -iv.width, iv.unit_key)
    )
    used = [False] * max_slots
    # Mark slots below min_slot as unavailable
    for s in range(min(min_slot, max_slots)):
        used[s] = True

    active: list[tuple[int, int, int]] = []  # (end, base_slot, width)
    assigned: dict[tuple[str, int], int] = {}
    max_phys = -1

    def _find_slot(width: int, align: int) -> int | None:
        first_cand = ((min_slot + align - 1) // align) * align
        limit = max_slots - width
        if first_cand > limit:
            return None

        if pack_into_groups and width < 4 and max_slots >= 4:
            # Prefer a free aligned slot inside a 4-reg group that already has a live reg,
            # leaving completely empty 4-aligned quads intact for 128-bit VRegBundle(4).
            for cand in range(first_cand, limit + 1, align):
                if any(used[cand + k] for k in range(width)):
                    continue
                grp = (cand // 4) * 4
                grp_end = min(grp + 4, max_slots)
                if any(used[g] for g in range(grp, grp_end)):
                    return cand

        for cand in range(first_cand, limit + 1, align):
            if not any(used[cand + k] for k in range(width)):
                return cand
        return None

    for iv in ordered:
        # Expire intervals strictly ended before current start
        if active:
            still_active: list[tuple[int, int, int]] = []
            for a_end, a_base, a_w in active:
                if a_end < iv.start:
                    for k in range(a_w):
                        used[a_base + k] = False
                else:
                    still_active.append((a_end, a_base, a_w))
            active = still_active

        slot = _find_slot(iv.width, iv.align)
        if slot is None:
            live_count = sum(1 for s in range(min_slot, max_slots) if used[s])
            raise RegisterAllocationError(
                f"{pool_name} register cap ({max_slots}) exceeded while allocating "
                f"{iv.unit_key} ({iv.name!r}, width={iv.width}, align={iv.align}) "
                f"at insn {iv.start}..{iv.end} ({live_count} slots currently live)"
            )

        for k in range(iv.width):
            used[slot + k] = True
        active.append((iv.end, slot, iv.width))
        assigned[iv.unit_key] = slot
        if slot + iv.width - 1 > max_phys:
            max_phys = slot + iv.width - 1

    return assigned, max_phys


def allocate_registers(
    prog: VRegProgram,
    *,
    max_regs: int = _SM120_MAX_USABLE_GPRS,
    max_preds: int = _SM120_MAX_PREDS,
) -> AllocationReport:
    """Run exact CFG liveness + alignment-aware linear-scan allocation on ``prog``."""
    if not (1 <= max_regs <= _SM120_MAX_USABLE_GPRS):
        raise ValueError(
            f"max_regs must be in [1, {_SM120_MAX_USABLE_GPRS}], got {max_regs}"
        )
    if not (1 <= max_preds <= _SM120_MAX_PREDS):
        raise ValueError(f"max_preds must be in [1, {_SM120_MAX_PREDS}], got {max_preds}")

    blocks, r_intervals, p_intervals, ur_intervals = analyze_liveness(prog)

    r_assign, max_phys_r = _linear_scan_pool(
        r_intervals, min_slot=0, max_slots=max_regs, pool_name="GPR", pack_into_groups=True
    )
    p_assign, max_phys_p = _linear_scan_pool(
        p_intervals,
        min_slot=0,
        max_slots=max_preds,
        pool_name="Predicate",
        pack_into_groups=False,
    )
    ur_assign, max_phys_ur = _linear_scan_pool(
        ur_intervals,
        min_slot=_SM120_MIN_UREG,
        max_slots=_SM120_MAX_UREGS,
        pool_name="Uniform",
        pack_into_groups=True,
    )

    r_map: dict[int, int] = {}
    b_map: dict[int, int] = {}
    for bundle in prog._bundles:
        key = ("b", bundle.id)
        if key in r_assign:
            base = r_assign[key]
            b_map[bundle.id] = base
            for lane in bundle.lanes:
                r_map[lane.id] = base + lane.lane_index
    for vreg in prog._vregs:
        if vreg.bundle_id is None:
            key = ("r", vreg.id)
            if key in r_assign:
                r_map[vreg.id] = r_assign[key]

    p_map: dict[int, int] = {}
    for pred in prog._preds:
        key = ("p", pred.id)
        if key in p_assign:
            p_map[pred.id] = p_assign[key]

    ur_map: dict[int, int] = {}
    ub_map: dict[int, int] = {}
    for ubundle in prog._ubundles:
        key = ("ub", ubundle.id)
        if key in ur_assign:
            base = ur_assign[key]
            ub_map[ubundle.id] = base
            for lane in ubundle.lanes:
                ur_map[lane.id] = base + lane.lane_index
    for ureg in prog._uregs:
        if ureg.bundle_id is None:
            key = ("ur", ureg.id)
            if key in ur_assign:
                ur_map[ureg.id] = ur_assign[key]

    peak_regs = (max_phys_r + 1) if max_phys_r >= 0 else 0
    max_pred_regs = (max_phys_p + 1) if max_phys_p >= 0 else 0
    cubin_reg_count = max(16, (((max(0, max_phys_r) + 3) + 7) // 8) * 8)

    phys_map = PhysMap(
        r_map=r_map,
        b_map=b_map,
        p_map=p_map,
        ur_map=ur_map,
        ub_map=ub_map,
    )
    return AllocationReport(
        peak_regs=peak_regs,
        max_phys_reg=max_phys_r,
        cubin_reg_count=cubin_reg_count,
        max_pred_regs=max_pred_regs,
        max_ureg=max_phys_ur,
        vreg_count=len(prog._vregs),
        bundle_count=len(prog._bundles),
        pred_count=len(prog._preds),
        insn_count=len(prog._insns),
        block_count=len(blocks),
        reg_intervals=tuple(r_intervals),
        pred_intervals=tuple(p_intervals),
        phys_map=phys_map,
    )


# ---- Virtual-Register Program Builder ----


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
    _label_counter: int = 0
    _global_desc: VURegBundle | None = None
    _smem_base: VUReg | None = None
    last_allocation: AllocationReport | None = None

    def __post_init__(self) -> None:
        self._sasser_probe = SasserProgram(
            name=self.name,
            params=self.params,
            user_smem_bytes=self.user_smem_bytes,
            required_block_dim=self.required_block_dim,
        )

    def cbank_off(self, param_name: str) -> int:
        return self._sasser_probe.cbank_off(param_name)

    def new_vreg(self, name: str = "") -> VReg:
        v = VReg(id=len(self._vregs), name=name)
        self._vregs.append(v)
        return v

    def new_bundle(
        self, width: int, *, align: int | None = None, name: str = ""
    ) -> VRegBundle:
        eff_align = width if align is None else align
        bid = len(self._bundles)
        lanes: list[VReg] = []
        for k in range(width):
            v = VReg(
                id=len(self._vregs),
                name=f"{name}[{k}]" if name else "",
                bundle_id=bid,
                lane_index=k,
            )
            self._vregs.append(v)
            lanes.append(v)
        b = VRegBundle(id=bid, width=width, align=eff_align, lanes=tuple(lanes), name=name)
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

    def new_ubundle(
        self, width: int, *, align: int | None = None, name: str = ""
    ) -> VURegBundle:
        eff_align = width if align is None else align
        ubid = len(self._ubundles)
        lanes: list[VUReg] = []
        for k in range(width):
            u = VUReg(
                id=len(self._uregs),
                name=f"{name}[{k}]" if name else "",
                bundle_id=ubid,
                lane_index=k,
            )
            self._uregs.append(u)
            lanes.append(u)
        ub = VURegBundle(
            id=ubid, width=width, align=eff_align, lanes=tuple(lanes), name=name
        )
        self._ubundles.append(ub)
        return ub

    def fresh_label(self, prefix: str = "L") -> str:
        idx = self._label_counter
        self._label_counter += 1
        return f"{prefix}_{idx}"

    def label(self, name: str) -> None:
        if name in self._labels:
            raise ValueError(f"Duplicate label {name!r} in VRegProgram {self.name!r}")
        self._labels[name] = len(self._insns)

    def emit(self, insn: VRegInsn) -> None:
        self._insns.append(insn)

    def ensure_global_desc(self) -> VURegBundle:
        """Load the SM120 64-bit global descriptor pair once and return its VURegBundle."""
        if self._global_desc is None:
            self._global_desc = self.new_ubundle(2, align=2, name="u_desc")
            self.ldcu(self._global_desc, SM120_DESC_CBANK_OFFSET, width=MemWidth.B64)
        return self._global_desc

    def ensure_smem_base(self) -> VUReg:
        """Compute SM120 dynamic/static SMEM uniform base once and return its VUReg."""
        if self._smem_base is None:
            u_cga = self.new_ureg("u_cga_cta")
            u_res = self.new_ureg("u_smem_res")
            u_base = self.new_ureg("u_smem_base")
            self.s2ur(u_cga, SpecialReg.CGA_CTA_ID)
            self.umov_imm(u_res, SM120_RESERVED_SMEM_BYTES)
            self.ulea(u_base, u_cga, u_res, 0x18)
            self._smem_base = u_base
        return self._smem_base

    # ---- Typed Virtual Instruction Emitters (wrapping sm120_isa.insn_*) ----

    def nop(self) -> None:
        self.emit(VRegInsn("NOP", lambda _m: insn_nop()))

    def exit(self, pred: VPred | None = None, neg: bool = False) -> None:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "EXIT",
                lambda m: insn_exit(pred=m.p(gp), neg=neg),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
                is_exit=True,
            )
        )

    def bra(self, target: str, pred: VPred | None = None, neg: bool = False) -> None:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"BRA {target}",
                lambda m: insn_bra(target, pred=m.p(gp), neg=neg),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
                branch_target=target,
            )
        )

    def bssy(self, target: str, bar_reg: int = 0) -> None:
        self.emit(
            VRegInsn(
                f"BSSY {target}",
                lambda _m: insn_bssy(target, bar_reg=bar_reg),
                branch_target=target,
                is_bssy=True,
            )
        )

    def bsync(self, bar_reg: int = 0) -> None:
        self.emit(
            VRegInsn(
                f"BSYNC B{bar_reg}",
                lambda _m: insn_bsync(bar_reg=bar_reg),
                is_bar_sync=True,
            )
        )

    def bar_sync(self, barrier_id: int = 0) -> None:
        self.emit(
            VRegInsn(
                f"BAR.SYNC {barrier_id}",
                lambda _m: insn_bar_sync(barrier_id),
                is_bar_sync=True,
            )
        )

    def membar_sys(self, *, all_sys: bool = False) -> None:
        self.emit(
            VRegInsn(
                "MEMBAR.ALL.SYS" if all_sys else "MEMBAR.SC.SYS",
                lambda _m: insn_membar_sys(all_sys=all_sys),
            )
        )

    def cctl_ivall(self) -> None:
        self.emit(VRegInsn("CCTL.IVALL", lambda _m: insn_cctl_ivall()))

    def nanosleep(self, cycles: int = 32) -> None:
        self.emit(VRegInsn(f"NANOSLEEP {cycles}", lambda _m: insn_nanosleep(cycles)))

    def s2r(
        self, rd: VReg, sr: SpecialReg, pred: VPred | None = None, neg: bool = False
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"S2R {sr.name}",
                lambda m: insn_s2r(m.r(rd), sr, pred=m.p(gp), neg=neg),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def s2ur(self, ud: VUReg, sr: SpecialReg) -> VUReg:
        self.emit(
            VRegInsn(
                f"S2UR {sr.name}",
                lambda m: insn_s2ur(m.ur(ud), sr),
                writes_ur=_filter_ur(ud),
            )
        )
        return ud

    def mov_reg(
        self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "MOV",
                lambda m: insn_mov_reg(m.r(rd), m.r(rs), pred=m.p(gp), neg=neg),
                reads_r=_filter_r(rs),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def mov_imm(
        self, rd: VReg, imm32: int, pred: VPred | None = None, neg: bool = False
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"MOV 0x{imm32 & 0xFFFFFFFF:x}",
                lambda m: insn_mov_imm(m.r(rd), imm32, pred=m.p(gp), neg=neg),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def umov_imm(self, ud: VUReg, imm32: int) -> VUReg:
        self.emit(
            VRegInsn(
                f"UMOV 0x{imm32 & 0xFFFFFFFF:x}",
                lambda m: insn_umov_imm(m.ur(ud), imm32),
                writes_ur=_filter_ur(ud),
            )
        )
        return ud

    def ldc(
        self,
        rd: VReg | VRegBundle,
        cbank_off: int,
        *,
        width: MemWidth = MemWidth.B32,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg | VRegBundle:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"LDC.{width.name}",
                lambda m: insn_ldc(
                    m.b(rd), cbank_off, width=width, pred=m.p(gp), neg=neg
                ),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def ldc_param(
        self,
        param_name: str,
        *,
        width: MemWidth = MemWidth.B32,
        name: str | None = None,
    ) -> VReg | VRegBundle:
        lbl = name or param_name
        off = self.cbank_off(param_name)
        if width == MemWidth.B64:
            dst = self.new_bundle(2, align=2, name=lbl)
            self.ldc(dst, off, width=MemWidth.B64)
            return dst
        dst_r = self.new_vreg(lbl)
        self.ldc(dst_r, off, width=width)
        return dst_r

    def ldcu(
        self,
        ud: VUReg | VURegBundle,
        cbank_off: int,
        *,
        width: MemWidth = MemWidth.B32,
    ) -> VUReg | VURegBundle:
        self.emit(
            VRegInsn(
                f"LDCU.{width.name}",
                lambda m: insn_ldcu(m.ub(ud), cbank_off, width=width),
                writes_ur=_filter_ur(ud),
            )
        )
        return ud

    def iadd_reg(
        self,
        rd: VReg,
        ra: VReg,
        rb: VReg,
        *,
        neg_b: bool = False,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "IADD",
                lambda m: insn_iadd_reg(
                    m.r(rd), m.r(ra), m.r(rb), neg_b=neg_b, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def iadd_imm(
        self,
        rd: VReg,
        ra: VReg,
        imm32: int,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"IADD 0x{imm32 & 0xFFFFFFFF:x}",
                lambda m: insn_iadd_imm(m.r(rd), m.r(ra), imm32, pred=m.p(gp), neg=neg),
                reads_r=_filter_r(ra),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def iadd64_imm(
        self,
        rd: VRegBundle,
        ra: VRegBundle,
        imm32: int,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VRegBundle:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"IADD.64 0x{imm32 & 0xFFFFFFFF:x}",
                lambda m: insn_iadd64_imm(
                    m.b(rd), m.b(ra), imm32, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def imad_reg(
        self,
        rd: VReg,
        ra: VReg,
        rb: VReg,
        rc: VReg = VRZ,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "IMAD",
                lambda m: insn_imad_reg(
                    m.r(rd), m.r(ra), m.r(rb), m.r(rc), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb, rc),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def imad_imm(
        self,
        rd: VReg,
        ra: VReg,
        imm32: int,
        rc: VReg = VRZ,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"IMAD 0x{imm32 & 0xFFFFFFFF:x}",
                lambda m: insn_imad_imm(
                    m.r(rd), m.r(ra), imm32, m.r(rc), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rc),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def imad_wide_u32_reg(
        self,
        rd: VRegBundle,
        ra: VReg,
        rb: VReg,
        rc64: VRegBundle | VReg = VRZ,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VRegBundle:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "IMAD.WIDE.U32",
                lambda m: insn_imad_wide_u32_reg(
                    m.b(rd), m.r(ra), m.r(rb), m.b(rc64), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb, rc64),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def imad_wide_u32_imm(
        self,
        rd: VRegBundle,
        ra: VReg,
        imm32: int,
        rc64: VRegBundle | VReg = VRZ,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VRegBundle:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"IMAD.WIDE.U32 0x{imm32 & 0xFFFFFFFF:x}",
                lambda m: insn_imad_wide_u32_imm(
                    m.b(rd), m.r(ra), imm32, m.b(rc64), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rc64),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def shf_r_u32(
        self,
        rd: VReg,
        rs: VReg,
        shift: int,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"SHF.R.U32.HI {shift}",
                lambda m: insn_shf_r_u32(m.r(rd), m.r(rs), shift, pred=m.p(gp), neg=neg),
                reads_r=_filter_r(rs),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def lop3_and_imm(
        self,
        rd: VReg,
        ra: VReg,
        mask32: int,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"LOP3.AND 0x{mask32 & 0xFFFFFFFF:x}",
                lambda m: insn_lop3_and_imm(
                    m.r(rd), m.r(ra), mask32, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def lop3_reg(
        self,
        rd: VReg,
        ra: VReg,
        rb: VReg,
        rc: VReg,
        lut: int,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"LOP3.LUT 0x{lut & 0xFF:02x}",
                lambda m: insn_lop3_reg(
                    m.r(rd), m.r(ra), m.r(rb), m.r(rc), lut, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb, rc),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def lop3_imm(
        self,
        rd: VReg,
        ra: VReg,
        imm32: int,
        rc: VReg,
        lut: int,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"LOP3.LUT 0x{lut & 0xFF:02x}",
                lambda m: insn_lop3_imm(
                    m.r(rd), m.r(ra), imm32, m.r(rc), lut, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rc),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def ulea(self, ud: VUReg, ua: VUReg, ub: VUReg, shift: int) -> VUReg:
        self.emit(
            VRegInsn(
                f"ULEA {shift}",
                lambda m: insn_ulea(m.ur(ud), m.ur(ua), m.ur(ub), shift),
                reads_ur=_filter_ur(ua, ub),
                writes_ur=_filter_ur(ud),
            )
        )
        return ud

    def lea_ur(
        self,
        rd: VReg,
        ra: VReg,
        ub: VUReg,
        shift: int,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"LEA {shift}",
                lambda m: insn_lea_ur(
                    m.r(rd), m.r(ra), m.ur(ub), shift, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra),
                reads_ur=_filter_ur(ub),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def isetp_u32_reg(
        self,
        pd: VPred,
        cmp_op: CmpOp,
        ra: VReg,
        rb: VReg,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VPred:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"ISETP.{cmp_op.name}.U32",
                lambda m: insn_isetp_u32_reg(
                    m.p(pd), cmp_op, m.r(ra), m.r(rb), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb),
                writes_p=_filter_p(pd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return pd

    def isetp_u32_imm(
        self,
        pd: VPred,
        cmp_op: CmpOp,
        ra: VReg,
        imm32: int,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VPred:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"ISETP.{cmp_op.name}.U32 0x{imm32 & 0xFFFFFFFF:x}",
                lambda m: insn_isetp_u32_imm(
                    m.p(pd), cmp_op, m.r(ra), imm32, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra),
                writes_p=_filter_p(pd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return pd

    def fsetp_geu_abs_imm(self, pd: VPred, ra: VReg, imm32_bits: int) -> VPred:
        self.emit(
            VRegInsn(
                f"FSETP.GEU.ABS 0x{imm32_bits:08x}",
                lambda m: insn_fsetp_geu_abs_imm(m.p(pd), m.r(ra), imm32_bits),
                reads_r=_filter_r(ra),
                writes_p=_filter_p(pd),
            )
        )
        return pd

    def fsetp_reg(
        self,
        pd: VPred,
        cmp_op: CmpOp,
        ra: VReg,
        rb: VReg,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VPred:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"FSETP.{cmp_op.name}",
                lambda m: insn_fsetp_reg(
                    m.p(pd), cmp_op, m.r(ra), m.r(rb), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb),
                writes_p=_filter_p(pd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return pd

    def prmt_imm(
        self,
        rd: VReg,
        ra: VReg,
        sel16: int,
        rc: VReg = VRZ,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"PRMT 0x{sel16:04x}",
                lambda m: insn_prmt_imm(
                    m.r(rd), m.r(ra), sel16, m.r(rc), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rc),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def fadd(
        self,
        rd: VReg,
        ra: VReg,
        rb: VReg,
        *,
        neg_b: bool = False,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "FSUB" if neg_b else "FADD",
                lambda m: insn_fadd(
                    m.r(rd), m.r(ra), m.r(rb), neg_b=neg_b, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def fmul(
        self,
        rd: VReg,
        ra: VReg,
        rb: VReg,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "FMUL",
                lambda m: insn_fmul(
                    m.r(rd), m.r(ra), m.r(rb), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def fmul_imm(
        self,
        rd: VReg,
        ra: VReg,
        imm32_bits: int,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"FMUL 0x{imm32_bits:08x}",
                lambda m: insn_fmul_imm(
                    m.r(rd), m.r(ra), imm32_bits, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def ffma(
        self,
        rd: VReg,
        ra: VReg,
        rb: VReg,
        rc: VReg,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "FFMA",
                lambda m: insn_ffma(
                    m.r(rd), m.r(ra), m.r(rb), m.r(rc), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb, rc),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def fmnmx(
        self,
        rd: VReg,
        ra: VReg,
        rb: VReg,
        *,
        is_max: bool = True,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "FMAX" if is_max else "FMIN",
                lambda m: insn_fmnmx(
                    m.r(rd), m.r(ra), m.r(rb), is_max=is_max, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, rb),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def fsel(
        self,
        rd: VReg,
        ra: VReg,
        rb: VReg,
        pred_src: VPred,
        *,
        neg_p: bool = False,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "FSEL",
                lambda m: insn_fsel(
                    m.r(rd),
                    m.r(ra),
                    m.r(rb),
                    m.p(pred_src),
                    neg_p=neg_p,
                    pred=m.p(gp),
                    neg=neg,
                ),
                reads_r=_filter_r(ra, rb),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp, pred_src),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def mufu_rsq(
        self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "MUFU.RSQ",
                lambda m: insn_mufu_rsq(m.r(rd), m.r(rs), pred=m.p(gp), neg=neg),
                reads_r=_filter_r(rs),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def mufu_tanh(
        self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "MUFU.TANH",
                lambda m: insn_mufu_tanh(m.r(rd), m.r(rs), pred=m.p(gp), neg=neg),
                reads_r=_filter_r(rs),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def mufu_ex2(
        self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "MUFU.EX2",
                lambda m: insn_mufu_ex2(m.r(rd), m.r(rs), pred=m.p(gp), neg=neg),
                reads_r=_filter_r(rs),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def mufu_rcp(
        self, rd: VReg, rs: VReg, pred: VPred | None = None, neg: bool = False
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "MUFU.RCP",
                lambda m: insn_mufu_rcp(m.r(rd), m.r(rs), pred=m.p(gp), neg=neg),
                reads_r=_filter_r(rs),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def f2fp_bf16_pack(
        self,
        rd: VReg,
        r_hi: VReg,
        r_lo: VReg,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "F2FP.BF16.PACK",
                lambda m: insn_f2fp_bf16_pack(
                    m.r(rd), m.r(r_hi), m.r(r_lo), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(r_hi, r_lo),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def f2fp_f16_e2m1(
        self,
        rd: VReg,
        rb: VReg,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "F2FP.F16.E2M1",
                lambda m: insn_f2fp_f16_e2m1(
                    m.r(rd), m.r(rb), pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(rb),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def f2fp_f16_e4m3(
        self,
        rd: VReg,
        rb: VReg,
        *,
        hi_half: bool = False,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "F2FP.F16.E4M3.H1" if hi_half else "F2FP.F16.E4M3",
                lambda m: insn_f2fp_f16_e4m3(
                    m.r(rd), m.r(rb), hi_half=hi_half, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(rb),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def hadd2_f32_cvt(
        self,
        rd: VReg,
        rb: VReg,
        *,
        hi_half: bool = False,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "HADD2.F32.H1" if hi_half else "HADD2.F32.H0",
                lambda m: insn_hadd2_f32_cvt(
                    m.r(rd), m.r(rb), hi_half=hi_half, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(rb),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def shfl_bfly(
        self,
        rd: VReg,
        rs: VReg,
        lane_mask: int,
        clamp: int = 0x1F,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"SHFL.BFLY 0x{lane_mask:x}",
                lambda m: insn_shfl_bfly(
                    m.r(rd), m.r(rs), lane_mask, clamp=clamp, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(rs),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def shfl_idx(
        self,
        rd: VReg,
        ra: VReg,
        r_lane: VReg,
        clamp: int = 0x1F,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                "SHFL.IDX",
                lambda m: insn_shfl_idx(
                    m.r(rd), m.r(ra), m.r(r_lane), clamp=clamp, pred=m.p(gp), neg=neg
                ),
                reads_r=_filter_r(ra, r_lane),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def ldg_e(
        self,
        rd: VReg | VRegBundle,
        r_addr64: VRegBundle,
        u_desc64: VURegBundle,
        *,
        width: MemWidth = MemWidth.B128,
        offset: int = 0,
        strong_sys: bool = False,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg | VRegBundle:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"LDG.E.{width.name}{'.SYS' if strong_sys else ''}",
                lambda m: insn_ldg_e(
                    m.b(rd),
                    m.b(r_addr64),
                    m.ub(u_desc64),
                    width=width,
                    offset=offset,
                    strong_sys=strong_sys,
                    pred=m.p(gp),
                    neg=neg,
                ),
                reads_r=_filter_r(r_addr64),
                reads_ur=_filter_ur(u_desc64),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def stg_e(
        self,
        r_addr64: VRegBundle,
        r_val: VReg | VRegBundle,
        u_desc64: VURegBundle,
        *,
        width: MemWidth = MemWidth.B128,
        offset: int = 0,
        strong_sys: bool = False,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> None:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"STG.E.{width.name}{'.SYS' if strong_sys else ''}",
                lambda m: insn_stg_e(
                    m.b(r_addr64),
                    m.b(r_val),
                    m.ub(u_desc64),
                    width=width,
                    offset=offset,
                    strong_sys=strong_sys,
                    pred=m.p(gp),
                    neg=neg,
                ),
                reads_r=_filter_r(r_addr64, r_val),
                reads_ur=_filter_ur(u_desc64),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )

    def sts_reg(
        self,
        r_addr: VReg,
        r_val: VReg | VRegBundle,
        *,
        width: MemWidth = MemWidth.B32,
        offset: int = 0,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> None:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"STS.{width.name}",
                lambda m: insn_sts_reg(
                    m.r(r_addr),
                    m.b(r_val),
                    width=width,
                    offset=offset,
                    pred=m.p(gp),
                    neg=neg,
                ),
                reads_r=_filter_r(r_addr, r_val),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )

    def lds_reg(
        self,
        rd: VReg | VRegBundle,
        r_addr: VReg,
        *,
        width: MemWidth = MemWidth.B32,
        offset: int = 0,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg | VRegBundle:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"LDS.{width.name}",
                lambda m: insn_lds_reg(
                    m.b(rd),
                    m.r(r_addr),
                    width=width,
                    offset=offset,
                    pred=m.p(gp),
                    neg=neg,
                ),
                reads_r=_filter_r(r_addr),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def lds_ur(
        self,
        rd: VReg | VRegBundle,
        u_addr: VUReg,
        *,
        width: MemWidth = MemWidth.B128,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg | VRegBundle:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"LDS.{width.name}.UR",
                lambda m: insn_lds_ur(
                    m.b(rd), m.ur(u_addr), width=width, pred=m.p(gp), neg=neg
                ),
                reads_ur=_filter_ur(u_addr),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    def lds_reg_ur(
        self,
        rd: VReg | VRegBundle,
        r_addr: VReg,
        u_addr: VUReg,
        *,
        width: MemWidth = MemWidth.B128,
        offset: int = 0,
        pred: VPred | None = None,
        neg: bool = False,
    ) -> VReg | VRegBundle:
        gp = _norm_pred(pred)
        self.emit(
            VRegInsn(
                f"LDS.{width.name}.RUR",
                lambda m: insn_lds_reg_ur(
                    m.b(rd),
                    m.r(r_addr),
                    m.ur(u_addr),
                    width=width,
                    offset=offset,
                    pred=m.p(gp),
                    neg=neg,
                ),
                reads_r=_filter_r(r_addr),
                reads_ur=_filter_ur(u_addr),
                writes_r=_filter_r(rd),
                reads_p=_filter_p(gp),
                pred_guard=gp,
                pred_neg=neg,
            )
        )
        return rd

    # ---- Lowering to SasserProgram & ELF64 Cubin Assembly ----

    def lower(
        self, *, max_regs: int | None = None
    ) -> tuple[SasserProgram, AllocationReport]:
        """Verify CFG/alignment/BSSY, allocate physical registers, and lower to SasserProgram."""
        verify_vreg_program(self)
        cap = self.max_regs if max_regs is None else max_regs
        report = allocate_registers(self, max_regs=cap)
        self.last_allocation = report

        sasser = SasserProgram(
            name=self.name,
            params=list(self.params),
            user_smem_bytes=self.user_smem_bytes,
            required_block_dim=self.required_block_dim,
            launch_contract=self.launch_contract,
        )

        # Reconstruct labels at exact instruction positions
        idx_to_labels: dict[int, list[str]] = {}
        for lbl, pos in self._labels.items():
            idx_to_labels.setdefault(pos, []).append(lbl)

        pm = report.phys_map
        for idx, v_insn in enumerate(self._insns):
            for lbl in idx_to_labels.get(idx, ()):
                sasser.label(lbl)
            sasser.emit(v_insn.lower_fn(pm))

        # Preserve any trailing label (SasserProgram will validate bounds)
        for lbl in idx_to_labels.get(len(self._insns), ()):
            sasser.label(lbl)

        return sasser, report

    def assemble_with_report(
        self, *, max_regs: int | None = None
    ) -> tuple[AssembledCubin, AllocationReport]:
        """Lower via linear-scan allocator and assemble into SM120 ELF64 cubin."""
        sasser, report = self.lower(max_regs=max_regs)
        cubin = sasser.assemble()
        return cubin, report

    def assemble(self, *, max_regs: int | None = None) -> AssembledCubin:
        """Lower via linear-scan allocator and return AssembledCubin."""
        cubin, _ = self.assemble_with_report(max_regs=max_regs)
        return cubin


# ---- Composable Physical-Register-Free VRegStage Primitives ----


def stage_load_bf16x8(
    prog: VRegProgram,
    v_ptr_pair: VRegBundle,
    v_byte_off: VReg | None = None,
    *,
    strong_sys: bool = False,
    offset: int = 0,
) -> VRegBundle:
    """Load 8 BF16 elements (128 bits) via LDG.E.128[.STRONG.SYS]."""
    u_desc = prog.ensure_global_desc()
    if v_byte_off is not None:
        v_addr = prog.new_bundle(2, align=2, name="ldg_addr")
        prog.imad_wide_u32_imm(v_addr, v_byte_off, 1, v_ptr_pair)
    else:
        v_addr = v_ptr_pair
    v_vec4 = prog.new_bundle(4, align=4, name="bf16x8_ld")
    prog.ldg_e(
        v_vec4,
        v_addr,
        u_desc,
        width=MemWidth.B128,
        offset=offset,
        strong_sys=strong_sys,
    )
    return v_vec4


def stage_store_bf16x8(
    prog: VRegProgram,
    v_ptr_pair: VRegBundle,
    v_byte_off: VReg | None,
    v_vec4: VRegBundle,
    *,
    strong_sys: bool = False,
    offset: int = 0,
) -> None:
    """Store 8 BF16 elements (128 bits) via STG.E.128[.STRONG.SYS]."""
    u_desc = prog.ensure_global_desc()
    if v_byte_off is not None:
        v_addr = prog.new_bundle(2, align=2, name="stg_addr")
        prog.imad_wide_u32_imm(v_addr, v_byte_off, 1, v_ptr_pair)
    else:
        v_addr = v_ptr_pair
    prog.stg_e(
        v_addr,
        v_vec4,
        u_desc,
        width=MemWidth.B128,
        offset=offset,
        strong_sys=strong_sys,
    )


def stage_unpack_bf16x8_f32(prog: VRegProgram, v_vec4: VRegBundle) -> list[VReg]:
    """Unpack a 4-register BF16x8 bundle into 8 FP32 VRegs via PRMT."""
    out: list[VReg] = []
    for k in range(4):
        lo = prog.new_vreg(f"u_lo_{k}")
        hi = prog.new_vreg(f"u_hi_{k}")
        prog.prmt_imm(lo, v_vec4[k], 0x1044, VRZ)
        prog.prmt_imm(hi, v_vec4[k], 0x3244, VRZ)
        out.append(lo)
        out.append(hi)
    return out


def stage_pack_f32x8_bf16(prog: VRegProgram, v_f32_8: Sequence[VReg]) -> VRegBundle:
    """Pack 8 FP32 VRegs into a 4-register aligned BF16x8 VRegBundle."""
    if len(v_f32_8) != 8:
        raise ValueError(f"Expected 8 FP32 VRegs, got {len(v_f32_8)}")
    v_out4 = prog.new_bundle(4, align=4, name="bf16x8_pk")
    for k in range(4):
        prog.f2fp_bf16_pack(v_out4[k], v_f32_8[2 * k + 1], v_f32_8[2 * k])
    return v_out4


def stage_bf16x8_add_f32(
    prog: VRegProgram, v_a4: VRegBundle, v_b4: VRegBundle
) -> list[VReg]:
    """Unpack two BF16x8 bundles and return their 8 elementwise FP32 sums."""
    sums: list[VReg] = []
    for k in range(4):
        a_lo = prog.new_vreg(f"a_lo_{k}")
        b_lo = prog.new_vreg(f"b_lo_{k}")
        a_hi = prog.new_vreg(f"a_hi_{k}")
        b_hi = prog.new_vreg(f"b_hi_{k}")
        s_lo = prog.new_vreg(f"s_lo_{k}")
        s_hi = prog.new_vreg(f"s_hi_{k}")
        prog.prmt_imm(a_lo, v_a4[k], 0x1044, VRZ)
        prog.prmt_imm(b_lo, v_b4[k], 0x1044, VRZ)
        prog.prmt_imm(a_hi, v_a4[k], 0x3244, VRZ)
        prog.prmt_imm(b_hi, v_b4[k], 0x3244, VRZ)
        prog.fadd(s_lo, a_lo, b_lo)
        prog.fadd(s_hi, a_hi, b_hi)
        sums.append(s_lo)
        sums.append(s_hi)
    return sums


def stage_f32x8_accum_sq(
    prog: VRegProgram, v_sum_sq: VReg, v_vals: Sequence[VReg]
) -> VReg:
    """Accumulate sum of squares of 8 FP32 values into ``v_sum_sq`` in-place."""
    for v in v_vals:
        prog.ffma(v_sum_sq, v, v, v_sum_sq)
    return v_sum_sq


def stage_warp_reduce_sum(
    prog: VRegProgram,
    v_acc: VReg,
    *,
    xor_masks: Sequence[int] | None = None,
    mma_morphism: Callable[[int], tuple[tuple[int, int], ...]] | None = None,
    warp_size: int = 32,
) -> VReg:
    """In-warp butterfly FP32 sum reduction (full warp or derived from ``mma_morphism``).

    Defaults to full 32-lane warp reduction ``(16, 8, 4, 2, 1)``. When ``mma_morphism``
    is supplied, XOR shuffle masks are derived mechanically via
    ``tile_monoid_ir.derive_row_reduce_xor_masks_from_morphism``.
    """
    if xor_masks is not None and mma_morphism is not None:
        raise ValueError("Specify at most one of xor_masks or mma_morphism")
    if mma_morphism is not None:
        derived = derive_row_reduce_xor_masks_from_morphism(warp_size, mma_morphism)
        masks: tuple[int, ...] = tuple(reversed(derived))
    elif xor_masks is not None:
        masks = tuple(int(m) for m in xor_masks)
    else:
        masks = (16, 8, 4, 2, 1)

    v_cur = v_acc
    for delta in masks:
        v_other = prog.new_vreg(f"shfl_{delta}")
        v_next = prog.new_vreg(f"wsum_{delta}")
        prog.shfl_bfly(v_other, v_cur, delta)
        prog.fadd(v_next, v_cur, v_other)
        v_cur = v_next
    return v_cur


def stage_layout_swizzle_offset(
    prog: VRegProgram,
    v_byte_off: VReg,
    layout: LayoutMorphism,
) -> VReg:
    """Apply exact GF(2)^k XOR bank swizzle from ``LayoutMorphism`` to ``v_byte_off``.

    Emits ``byte_off ^ (((byte_off >> swizzle_shift) & ((1 << swizzle_bits) - 1)) << swizzle_base)``
    in at most two SM120 instructions (shift + ``LOP3.LUT 0x6A``).
    """
    bits = int(layout.swizzle_bits)
    if bits <= 0:
        return v_byte_off
    base = int(layout.swizzle_base)
    shift = int(layout.swizzle_shift)
    if base < 0 or shift < 0:
        raise ValueError(
            f"LayoutMorphism swizzle_base ({base}) and swizzle_shift ({shift}) must be >= 0"
        )
    if base >= 32 or shift >= 32:
        return v_byte_off
    mask = (1 << min(bits, 32)) - 1
    shifted_mask = (mask << base) & 0xFFFFFFFF
    if shifted_mask == 0:
        return v_byte_off

    if shift > base:
        net_rshift = shift - base
        if net_rshift >= 32:
            return v_byte_off
        v_shifted = prog.shf_r_u32(
            prog.new_vreg("swz_shr"), v_byte_off, net_rshift
        )
    elif shift < base:
        net_lshift = base - shift
        if net_lshift >= 32:
            return v_byte_off
        v_shifted = prog.imad_imm(
            prog.new_vreg("swz_shl"), v_byte_off, 1 << net_lshift, VRZ
        )
    else:
        v_shifted = v_byte_off

    return prog.lop3_imm(
        prog.new_vreg("swz_off"), v_shifted, shifted_mask, v_byte_off, 0x6A
    )


def stage_rope_2d_f32(
    prog: VRegProgram,
    v_even: VReg,
    v_odd: VReg,
    v_cos: VReg,
    v_sin: VReg,
    *,
    inverse: bool = False,
) -> tuple[VReg, VReg]:
    """Exact SO(2) 2D pairwise RoPE rotation ``R(+theta)`` or adjoint ``R(-theta)``.

    Forward (``inverse=False``):
      ``out_even = v_even * v_cos - v_odd * v_sin``
      ``out_odd  = v_odd  * v_cos + v_even * v_sin``
    Adjoint / inverse (``inverse=True``):
      ``out_even = v_even * v_cos + v_odd * v_sin``
      ``out_odd  = v_odd  * v_cos - v_even * v_sin``
    """
    v_nsin = prog.lop3_imm(
        prog.new_vreg("rope_nsin"), v_sin, 0x80000000, VRZ, 0x3C
    )
    t_ec = prog.fmul(prog.new_vreg("rope_ec"), v_even, v_cos)
    t_oc = prog.fmul(prog.new_vreg("rope_oc"), v_odd, v_cos)
    if inverse:
        out_even = prog.ffma(prog.new_vreg("rope_e"), v_odd, v_sin, t_ec)
        out_odd = prog.ffma(prog.new_vreg("rope_o"), v_even, v_nsin, t_oc)
    else:
        out_even = prog.ffma(prog.new_vreg("rope_e"), v_odd, v_nsin, t_ec)
        out_odd = prog.ffma(prog.new_vreg("rope_o"), v_even, v_sin, t_oc)
    return out_even, out_odd


def stage_rope_2d_bf16x8(
    prog: VRegProgram,
    v_in4: VRegBundle,
    v_cos4: VRegBundle | Sequence[VReg],
    v_sin4: VRegBundle | Sequence[VReg],
    *,
    inverse: bool = False,
) -> VRegBundle:
    """Apply exact 4x SO(2) RoPE rotation to a BF16x8 bundle (4 adjacent pairs)."""
    if len(v_cos4) != 4 or len(v_sin4) != 4:
        raise ValueError(
            "stage_rope_2d_bf16x8 expects 4 cos and 4 sin FP32 VRegs, "
            f"got {len(v_cos4)} and {len(v_sin4)}"
        )
    v_out4 = prog.new_bundle(4, align=4, name="rope_bf16x8")
    for k in range(4):
        v_even = prog.prmt_imm(prog.new_vreg(f"rp_e_{k}"), v_in4[k], 0x1044, VRZ)
        v_odd = prog.prmt_imm(prog.new_vreg(f"rp_o_{k}"), v_in4[k], 0x3244, VRZ)
        r_even, r_odd = stage_rope_2d_f32(
            prog, v_even, v_odd, v_cos4[k], v_sin4[k], inverse=inverse
        )
        prog.f2fp_bf16_pack(v_out4[k], r_odd, r_even)
    return v_out4


def stage_diagonal_gauge_f32(
    prog: VRegProgram,
    vals: Sequence[VReg],
    scales: Sequence[VReg],
    *,
    inverse: bool = False,
) -> list[VReg]:
    """Apply SmoothQuant / Po2 diagonal gauge scaling ``D`` or ``D^{-1}`` in FP32.

    Computes ``vals[i] * scales[i]`` when ``inverse=False`` and zero-safe
    ``vals[i] / scales[i]`` via ``MUFU.RCP`` when ``inverse=True``.
    """
    if len(vals) != len(scales):
        raise ValueError(
            "stage_diagonal_gauge_f32 length mismatch: "
            f"{len(vals)} vals vs {len(scales)} scales"
        )
    out: list[VReg] = []
    for idx, (sv, dv) in enumerate(zip(vals, scales)):
        if inverse:
            p_nz = prog.fsetp_reg(
                prog.new_pred(f"dg_nz_{idx}"), CmpOp.NE, dv, VRZ
            )
            v_inv = prog.mufu_rcp(prog.new_vreg(f"dg_rcp_{idx}"), dv)
            qv = prog.fmul(prog.new_vreg(f"dg_out_{idx}"), sv, v_inv)
            prog.mov_imm(qv, 0, pred=p_nz, neg=True)
            out.append(qv)
        else:
            out.append(prog.fmul(prog.new_vreg(f"dg_out_{idx}"), sv, dv))
    return out


def stage_cta_reduce_sum_to_inv_rms(
    prog: VRegProgram,
    v_sum_sq: VReg,
    v_inv_h: VReg,
    v_eps: VReg,
    tid: VReg,
    smem_off: int = 0,
    *,
    safe_rsqrt: bool = True,
) -> VReg:
    """4-warp (128-thread) CTA reduction of ``v_sum_sq`` -> subnormal-safe ``inv_rms``."""
    v_warp_sum = stage_warp_reduce_sum(prog, v_sum_sq)

    v_warp_id = prog.new_vreg("warp_id")
    v_lane = prog.new_vreg("lane_id")
    p_lane0 = prog.new_pred("p_lane0")
    prog.shf_r_u32(v_warp_id, tid, 5)
    prog.lop3_and_imm(v_lane, tid, 0x1F)
    prog.isetp_u32_imm(p_lane0, CmpOp.EQ, v_lane, 0)

    u_smem = prog.ensure_smem_base()
    v_saddr = prog.new_vreg("smem_warp_addr")
    prog.lea_ur(v_saddr, v_warp_id, u_smem, 2)  # u_smem + warp_id * 4
    prog.sts_reg(v_saddr, v_warp_sum, width=MemWidth.B32, offset=smem_off, pred=p_lane0)
    prog.bar_sync(0)

    v_partials = prog.new_bundle(4, align=4, name="warp_partials")
    if smem_off == 0:
        prog.lds_ur(v_partials, u_smem, width=MemWidth.B128)
    else:
        v_rd_base = prog.new_vreg("smem_rd_base")
        prog.lea_ur(v_rd_base, VRZ, u_smem, 0)
        prog.lds_reg(v_partials, v_rd_base, width=MemWidth.B128, offset=smem_off)

    v_s01 = prog.new_vreg("s01")
    v_s23 = prog.new_vreg("s23")
    v_tot = prog.new_vreg("tot_sq")
    v_var = prog.new_vreg("var_eps")
    prog.fadd(v_s01, v_partials[0], v_partials[1])
    prog.fadd(v_s23, v_partials[2], v_partials[3])
    prog.fadd(v_tot, v_s01, v_s23)
    prog.ffma(v_var, v_tot, v_inv_h, v_eps)

    v_inv_rms = prog.new_vreg("inv_rms")
    if safe_rsqrt:
        p_norm = prog.new_pred("p_rsq_norm")
        prog.fsetp_geu_abs_imm(p_norm, v_var, _F32_MIN_NORMAL_BITS)
        prog.fmul_imm(v_var, v_var, _F32_SCALE_UP_BITS, pred=p_norm, neg=True)
        prog.mufu_rsq(v_inv_rms, v_var)
        prog.fmul_imm(v_inv_rms, v_inv_rms, _F32_SCALE_SQRT_BITS, pred=p_norm, neg=True)
    else:
        prog.mufu_rsq(v_inv_rms, v_var)

    # Barrier before SMEM[smem_off..smem_off+15] can be reused by a later reduction
    prog.bar_sync(0)
    return v_inv_rms


def stage_rms_scale_bf16x8(
    prog: VRegProgram,
    v_in4: VRegBundle,
    v_w4: VRegBundle,
    v_inv_rms: VReg,
) -> VRegBundle:
    """Compute BF16x8 ``(x * inv_rms) * w`` elementwise with tight scalar temps."""
    v_out4 = prog.new_bundle(4, align=4, name="rms_out")
    for k in range(4):
        x_lo = prog.new_vreg(f"rx_lo_{k}")
        w_lo = prog.new_vreg(f"rw_lo_{k}")
        x_hi = prog.new_vreg(f"rx_hi_{k}")
        w_hi = prog.new_vreg(f"rw_hi_{k}")
        prog.prmt_imm(x_lo, v_in4[k], 0x1044, VRZ)
        prog.prmt_imm(w_lo, v_w4[k], 0x1044, VRZ)
        prog.prmt_imm(x_hi, v_in4[k], 0x3244, VRZ)
        prog.prmt_imm(w_hi, v_w4[k], 0x3244, VRZ)
        prog.fmul(x_lo, x_lo, v_inv_rms)
        prog.fmul(x_hi, x_hi, v_inv_rms)
        prog.fmul(x_lo, x_lo, w_lo)
        prog.fmul(x_hi, x_hi, w_hi)
        prog.f2fp_bf16_pack(v_out4[k], x_hi, x_lo)
    return v_out4


def _emit_silu_mul_scalar(
    prog: VRegProgram, v_gate: VReg, v_up: VReg, v_one: VReg, tag: str
) -> VReg:
    """Compute ``SiLU(gate) * up = (0.5 * gate) * (1 + tanh(0.5 * gate)) * up``."""
    v_hg = prog.new_vreg(f"hg_{tag}")
    v_th = prog.new_vreg(f"th_{tag}")
    v_sp = prog.new_vreg(f"sp_{tag}")
    v_si = prog.new_vreg(f"si_{tag}")
    v_out = prog.new_vreg(f"sg_{tag}")
    prog.fmul_imm(v_hg, v_gate, _F32_HALF_BITS)
    prog.mufu_tanh(v_th, v_hg)
    prog.fadd(v_sp, v_th, v_one)
    prog.fmul(v_si, v_hg, v_sp)
    prog.fmul(v_out, v_si, v_up)
    return v_out


def stage_swiglu_bf16x8(
    prog: VRegProgram, v_gate4: VRegBundle, v_up4: VRegBundle
) -> VRegBundle:
    """Compute BF16x8 ``SiLU(gate) * up`` using native SM120 ``MUFU.TANH``."""
    v_out4 = prog.new_bundle(4, align=4, name="swiglu_out")
    v_one = prog.new_vreg("f32_one")
    prog.mov_imm(v_one, _F32_ONE_BITS)
    for k in range(4):
        g_lo = prog.new_vreg(f"g_lo_{k}")
        u_lo = prog.new_vreg(f"u_lo_{k}")
        g_hi = prog.new_vreg(f"g_hi_{k}")
        u_hi = prog.new_vreg(f"u_hi_{k}")
        prog.prmt_imm(g_lo, v_gate4[k], 0x1044, VRZ)
        prog.prmt_imm(u_lo, v_up4[k], 0x1044, VRZ)
        prog.prmt_imm(g_hi, v_gate4[k], 0x3244, VRZ)
        prog.prmt_imm(u_hi, v_up4[k], 0x3244, VRZ)
        r_lo = _emit_silu_mul_scalar(prog, g_lo, u_lo, v_one, f"lo_{k}")
        r_hi = _emit_silu_mul_scalar(prog, g_hi, u_hi, v_one, f"hi_{k}")
        prog.f2fp_bf16_pack(v_out4[k], r_hi, r_lo)
    return v_out4


def stage_fwht64_warp_pair(
    prog: VRegProgram,
    v_a: VReg,
    v_b: VReg,
    v_lane: VReg | None = None,
) -> tuple[VReg, VReg]:
    """6-stage orthonormal FWHT64 warp-shuffle butterfly across 32 lanes (2 elems/lane).

    Lane ``l`` holds ``(x[2*l], x[2*l + 1])`` of a 64-element block and returns
    ``(y[2*l], y[2*l + 1])`` where ``y = (H_64 / sqrt(64)) @ x``.
    """
    if v_lane is None:
        v_lane = prog.new_vreg("fwht_lane")
        prog.s2r(v_lane, SpecialReg.LANEID)

    # Stage 0: intra-lane butterfly (bit 0)
    cur_a = prog.new_vreg("fwht_s0_a")
    cur_b = prog.new_vreg("fwht_s0_b")
    prog.fadd(cur_a, v_a, v_b)
    prog.fadd(cur_b, v_a, v_b, neg_b=True)

    # Stages 1..5: warp-shuffle butterflies across lane masks 1, 2, 4, 8, 16
    for mask in (1, 2, 4, 8, 16):
        oa = prog.new_vreg(f"fwht_oa_{mask}")
        ob = prog.new_vreg(f"fwht_ob_{mask}")
        bit = prog.new_vreg(f"fwht_bit_{mask}")
        p_hi = prog.new_pred(f"p_fwht_hi_{mask}")
        sum_a = prog.new_vreg(f"fwht_sa_{mask}")
        diff_a = prog.new_vreg(f"fwht_da_{mask}")
        nxt_a = prog.new_vreg(f"fwht_na_{mask}")
        sum_b = prog.new_vreg(f"fwht_sb_{mask}")
        diff_b = prog.new_vreg(f"fwht_db_{mask}")
        nxt_b = prog.new_vreg(f"fwht_nb_{mask}")

        prog.shfl_bfly(oa, cur_a, mask)
        prog.shfl_bfly(ob, cur_b, mask)
        prog.lop3_and_imm(bit, v_lane, mask)
        prog.isetp_u32_imm(p_hi, CmpOp.NE, bit, 0)

        prog.fadd(sum_a, cur_a, oa)
        prog.fadd(diff_a, oa, cur_a, neg_b=True)
        prog.fsel(nxt_a, diff_a, sum_a, p_hi)

        prog.fadd(sum_b, cur_b, ob)
        prog.fadd(diff_b, ob, cur_b, neg_b=True)
        prog.fsel(nxt_b, diff_b, sum_b, p_hi)

        cur_a, cur_b = nxt_a, nxt_b

    out_a = prog.new_vreg("fwht_out_a")
    out_b = prog.new_vreg("fwht_out_b")
    prog.fmul_imm(out_a, cur_a, _F32_INV_SQRT64_BITS)
    prog.fmul_imm(out_b, cur_b, _F32_INV_SQRT64_BITS)
    return out_a, out_b


def stage_p2p_spin_wait(
    prog: VRegProgram,
    p_flag_pair: VRegBundle,
    v_expected_gen: VReg,
    *,
    backoff_cycles: int = 64,
    tag: str | None = None,
) -> None:
    """System-coherent ``LDG.E.STRONG.SYS`` spin loop until ``*p_flag == expected_gen``."""
    u_desc = prog.ensure_global_desc()
    prefix = tag or "p2p_spin"
    lbl_loop = prog.fresh_label(f"{prefix}_loop")
    lbl_done = prog.fresh_label(f"{prefix}_done")

    prog.label(lbl_loop)
    prog.cctl_ivall()
    v_flag = prog.new_vreg("spin_flag")
    prog.ldg_e(v_flag, p_flag_pair, u_desc, width=MemWidth.B32, strong_sys=True)
    p_eq = prog.new_pred("p_spin_eq")
    prog.isetp_u32_reg(p_eq, CmpOp.EQ, v_flag, v_expected_gen)
    prog.bra(lbl_done, pred=p_eq)
    prog.nanosleep(backoff_cycles)
    prog.bra(lbl_loop)

    prog.label(lbl_done)
    prog.membar_sys()


# ---- Arbitrary Composable Row Pipeline Compiler ----


_STAGE_ALIASES = {
    "spin": "p2p_spin",
    "p2p_spin": "p2p_spin",
    "identity": "identity",
    "add": "add",
    "residual": "add",
    "p2p_ar": "p2p_ar",
    "p2p_ar_add": "p2p_ar_add",
    "rmsnorm": "rmsnorm",
    "rms_norm": "rmsnorm",
    "swiglu": "swiglu",
    "fwht64": "fwht64",
    "fwht": "fwht64",
}


def _normalize_pipeline_stages(stages: Sequence[str]) -> tuple[str, ...]:
    norm: list[str] = []
    for raw in stages:
        key = raw.strip().lower()
        if key not in _STAGE_ALIASES:
            raise ValueError(
                f"Unknown VReg pipeline stage {raw!r}; supported: {sorted(_STAGE_ALIASES)}"
            )
        canon = _STAGE_ALIASES[key]
        if canon == "p2p_ar_add":
            norm.extend(("p2p_ar", "add"))
        else:
            norm.append(canon)
    if not norm:
        raise ValueError("Pipeline must contain at least one stage")
    return tuple(norm)


def build_vreg_row_pipeline_program(
    name: str,
    stages: Sequence[str],
    *,
    emit_res_out: bool | None = None,
    max_regs: int = _SM120_MAX_USABLE_GPRS,
) -> VRegProgram:
    """Build a zero-physical-register ``VRegProgram`` for ANY row pipeline composition.

    Supported arbitrary compositions include:
      - ``("add", "rmsnorm")`` -> fused Residual Add + RMSNorm
      - ``("p2p_ar", "add", "rmsnorm")`` -> TP=2 P2P AllReduce + Residual Add + RMSNorm
      - ``("p2p_ar", "rmsnorm")`` -> TP=2 P2P AllReduce + RMSNorm
      - ``("add", "rmsnorm", "fwht64")`` -> Residual Add + RMSNorm + orthonormal FWHT64
      - ``("swiglu",)`` -> SiLU(gate) * up
      - ``("rmsnorm", "swiglu")`` -> RMSNorm(gate, w) followed by SwiGLU(..., up)
      - ``("swiglu", "rmsnorm")`` -> SwiGLU(gate, up) followed by RMSNorm(..., w)
      - Any of the above prefixed with ``"p2p_spin"`` and/or suffixed with ``"fwht64"``!

    Grid: ``(M, 1, 1)``, Block: ``(128, 1, 1)`` (4 warps/CTA, 1 CTA per row).
    Requires ``H % 8 == 0`` (and ``H % 64 == 0`` when ``"fwht64"`` is included).
    """
    norm = _normalize_pipeline_stages(stages)
    has_spin = "p2p_spin" in norm
    has_peer = "p2p_ar" in norm
    has_residual = "add" in norm
    has_rms = "rmsnorm" in norm
    has_swiglu = "swiglu" in norm
    has_fwht = "fwht64" in norm
    swiglu_before_rms = (
        has_swiglu and has_rms and norm.index("swiglu") < norm.index("rmsnorm")
    )

    if emit_res_out is None:
        emit_res_out = has_rms and (has_peer or has_residual)

    # ---- Construct canonical KernelParam ABI ----
    params: list[KernelParam] = []
    use_gate_name = has_swiglu and not has_peer and not has_residual
    if use_gate_name:
        params.append(KernelParam("p_gate", "u64"))
        params.append(KernelParam("p_up", "u64"))
    else:
        if has_peer:
            params.append(KernelParam("p_local_x", "u64"))
            params.append(KernelParam("p_peer_x", "u64"))
        else:
            params.append(KernelParam("p_x", "u64"))
        if has_residual:
            params.append(KernelParam("p_res", "u64"))
        if has_swiglu:
            params.append(KernelParam("p_up", "u64"))

    if has_rms:
        params.append(KernelParam("p_w", "u64"))
    params.append(KernelParam("p_out_y", "u64"))
    if emit_res_out:
        params.append(KernelParam("p_out_res", "u64"))
    if has_spin:
        params.append(KernelParam("p_local_flag", "u64"))
        params.append(KernelParam("p_peer_flag", "u64"))

    params.append(KernelParam("h_vecs", "u32"))
    params.append(KernelParam("row_stride_bytes", "u32"))
    if has_rms:
        params.append(KernelParam("inv_h", "f32"))
        params.append(KernelParam("eps", "f32"))
    if has_spin:
        params.append(KernelParam("expected_gen", "u32"))

    prog = VRegProgram(
        name=name,
        params=params,
        user_smem_bytes=16 if has_rms else 0,
        required_block_dim=(VREG_THREADS_PER_CTA, 1, 1),
        max_regs=max_regs,
    )

    u_desc = prog.ensure_global_desc()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_row = prog.s2r(prog.new_vreg("row_m"), SpecialReg.CTAID_X)
    v_h_vecs = prog.ldc_param("h_vecs")
    v_row_stride = prog.ldc_param("row_stride_bytes")
    assert isinstance(v_h_vecs, VReg) and isinstance(v_row_stride, VReg)

    # ---- Optional Stage 0: P2P Spin Rendezvous ----
    if has_spin:
        v_exp = prog.ldc_param("expected_gen")
        assert isinstance(v_exp, VReg)
        v_warp = prog.shf_r_u32(prog.new_vreg("spin_warp"), v_tid, 5)
        v_lane_s = prog.lop3_and_imm(prog.new_vreg("spin_lane"), v_tid, 0x1F)
        lbl_spin_bar = prog.fresh_label("spin_bar")
        lbl_spin_wait = prog.fresh_label("spin_wait")

        p_not_w0 = prog.isetp_u32_imm(prog.new_pred("p_not_w0"), CmpOp.NE, v_warp, 0)
        prog.bra(lbl_spin_bar, pred=p_not_w0)

        p_not_cta0 = prog.isetp_u32_imm(prog.new_pred("p_not_cta0"), CmpOp.NE, v_row, 0)
        prog.bra(lbl_spin_wait, pred=p_not_cta0)

        v_peer_flag = prog.ldc_param("p_peer_flag", width=MemWidth.B64)
        assert isinstance(v_peer_flag, VRegBundle)
        # Skip publish if p_peer_flag == 0 (allows pure spin-wait testing)
        v_pf_or = prog.lop3_reg(
            prog.new_vreg("pf_or"), v_peer_flag[0], v_peer_flag[1], VRZ, 0xFC
        )
        p_pf_zero = prog.isetp_u32_imm(prog.new_pred("p_pf_zero"), CmpOp.EQ, v_pf_or, 0)
        prog.bra(lbl_spin_wait, pred=p_pf_zero)

        prog.membar_sys()
        p_l0 = prog.isetp_u32_imm(prog.new_pred("p_spin_l0"), CmpOp.EQ, v_lane_s, 0)
        prog.stg_e(
            v_peer_flag,
            v_exp,
            u_desc,
            width=MemWidth.B32,
            strong_sys=True,
            pred=p_l0,
        )

        prog.label(lbl_spin_wait)
        v_local_flag = prog.ldc_param("p_local_flag", width=MemWidth.B64)
        assert isinstance(v_local_flag, VRegBundle)
        stage_p2p_spin_wait(prog, v_local_flag, v_exp, tag="entry_spin")

        prog.label(lbl_spin_bar)
        prog.bar_sync(0)

    def _row_ptr(param_name: str, lbl: str) -> VRegBundle:
        base = prog.ldc_param(param_name, width=MemWidth.B64, name=lbl)
        assert isinstance(base, VRegBundle)
        row_p = prog.new_bundle(2, align=2, name=f"{lbl}_row")
        prog.imad_wide_u32_reg(row_p, v_row, v_row_stride, base)
        return row_p

    # Helper: compute Pass 1 BF16x8 source values & optional intermediate global write
    # When RMSNorm is present, Pass 1 accumulates sum_sq and (if needed) materializes
    # the pre-norm BF16 row into p_out_res (or p_out_y) for L1-hot Pass 2 reload.
    v_inv_rms: VReg | None = None
    interm_row_ptr: VRegBundle | None = None
    interm_written = False

    if has_rms:
        # Decide where Pass 1 reads inputs and whether it writes an intermediate row
        needs_materialize = has_peer or has_residual or swiglu_before_rms or emit_res_out
        if emit_res_out:
            interm_row_ptr = _row_ptr("p_out_res", "out_res")
        elif needs_materialize:
            interm_row_ptr = _row_ptr("p_out_y", "interm_y")
        else:
            src_name = "p_gate" if use_gate_name else "p_x"
            interm_row_ptr = _row_ptr(src_name, "src_x")

        # Load Pass 1 input row pointers
        if use_gate_name:
            p1_a_row = _row_ptr("p_gate", "gate")
            p1_b_row = _row_ptr("p_up", "up") if swiglu_before_rms else None
            p1_c_row = None
        else:
            if has_peer:
                p1_a_row = _row_ptr("p_local_x", "local_x")
                p1_b_row = _row_ptr("p_peer_x", "peer_x")
            else:
                p1_a_row = _row_ptr("p_x", "x")
                p1_b_row = None
            p1_c_row = _row_ptr("p_res", "res") if has_residual else None

        # Per-thread byte offset & loop counter
        v_vec_idx = prog.mov_reg(prog.new_vreg("vec_idx"), v_tid)
        v_byte_off = prog.imad_imm(prog.new_vreg("byte_off"), v_tid, 16, VRZ)
        v_sum_sq = prog.mov_imm(prog.new_vreg("sum_sq"), 0)

        lbl_p1_reconv = prog.fresh_label("p1_reconv")
        lbl_p1_done = prog.fresh_label("p1_done")
        lbl_p1_loop = prog.fresh_label("p1_loop")

        prog.bssy(lbl_p1_reconv)
        p_skip1 = prog.isetp_u32_reg(
            prog.new_pred("p_skip1"), CmpOp.GE, v_vec_idx, v_h_vecs
        )
        prog.bra(lbl_p1_done, pred=p_skip1)

        prog.label(lbl_p1_loop)
        if has_peer:
            assert p1_b_row is not None
            # Issue peer STRONG.SYS load first to overlap PCIe latency with local HBM
            v_peer4 = stage_load_bf16x8(prog, p1_b_row, v_byte_off, strong_sys=True)
            v_loc4 = stage_load_bf16x8(prog, p1_a_row, v_byte_off)
            if p1_c_row is not None:
                v_res4 = stage_load_bf16x8(prog, p1_c_row, v_byte_off)
                v_pk = prog.new_bundle(4, align=4, name="p2p_pk")
                for k in range(4):
                    al = prog.prmt_imm(prog.new_vreg(), v_loc4[k], 0x1044, VRZ)
                    pl = prog.prmt_imm(prog.new_vreg(), v_peer4[k], 0x1044, VRZ)
                    rl = prog.prmt_imm(prog.new_vreg(), v_res4[k], 0x1044, VRZ)
                    prog.fadd(al, al, pl)
                    prog.fadd(al, al, rl)
                    ah = prog.prmt_imm(prog.new_vreg(), v_loc4[k], 0x3244, VRZ)
                    ph = prog.prmt_imm(prog.new_vreg(), v_peer4[k], 0x3244, VRZ)
                    rh = prog.prmt_imm(prog.new_vreg(), v_res4[k], 0x3244, VRZ)
                    prog.fadd(ah, ah, ph)
                    prog.fadd(ah, ah, rh)
                    prog.ffma(v_sum_sq, al, al, v_sum_sq)
                    prog.ffma(v_sum_sq, ah, ah, v_sum_sq)
                    prog.f2fp_bf16_pack(v_pk[k], ah, al)
            else:
                v_sums = stage_bf16x8_add_f32(prog, v_loc4, v_peer4)
                stage_f32x8_accum_sq(prog, v_sum_sq, v_sums)
                v_pk = stage_pack_f32x8_bf16(prog, v_sums)
            stage_store_bf16x8(prog, interm_row_ptr, v_byte_off, v_pk)
            interm_written = True
        elif has_residual:
            assert p1_c_row is not None
            v_x4 = stage_load_bf16x8(prog, p1_a_row, v_byte_off)
            v_r4 = stage_load_bf16x8(prog, p1_c_row, v_byte_off)
            v_pk = prog.new_bundle(4, align=4, name="add_pk")
            for k in range(4):
                xl = prog.prmt_imm(prog.new_vreg(), v_x4[k], 0x1044, VRZ)
                rl = prog.prmt_imm(prog.new_vreg(), v_r4[k], 0x1044, VRZ)
                xh = prog.prmt_imm(prog.new_vreg(), v_x4[k], 0x3244, VRZ)
                rh = prog.prmt_imm(prog.new_vreg(), v_r4[k], 0x3244, VRZ)
                prog.fadd(xl, xl, rl)
                prog.fadd(xh, xh, rh)
                prog.ffma(v_sum_sq, xl, xl, v_sum_sq)
                prog.ffma(v_sum_sq, xh, xh, v_sum_sq)
                prog.f2fp_bf16_pack(v_pk[k], xh, xl)
            stage_store_bf16x8(prog, interm_row_ptr, v_byte_off, v_pk)
            interm_written = True
        elif swiglu_before_rms:
            assert p1_b_row is not None
            v_g4 = stage_load_bf16x8(prog, p1_a_row, v_byte_off)
            v_u4 = stage_load_bf16x8(prog, p1_b_row, v_byte_off)
            v_sg4 = stage_swiglu_bf16x8(prog, v_g4, v_u4)
            v_vals = stage_unpack_bf16x8_f32(prog, v_sg4)
            stage_f32x8_accum_sq(prog, v_sum_sq, v_vals)
            stage_store_bf16x8(prog, interm_row_ptr, v_byte_off, v_sg4)
            interm_written = True
        else:
            v_x4 = stage_load_bf16x8(prog, p1_a_row, v_byte_off)
            for k in range(4):
                xl = prog.prmt_imm(prog.new_vreg(), v_x4[k], 0x1044, VRZ)
                xh = prog.prmt_imm(prog.new_vreg(), v_x4[k], 0x3244, VRZ)
                prog.ffma(v_sum_sq, xl, xl, v_sum_sq)
                prog.ffma(v_sum_sq, xh, xh, v_sum_sq)
            if emit_res_out:
                stage_store_bf16x8(prog, interm_row_ptr, v_byte_off, v_x4)
                interm_written = True

        prog.iadd_imm(v_vec_idx, v_vec_idx, VREG_THREADS_PER_CTA)
        prog.iadd_imm(v_byte_off, v_byte_off, VREG_THREADS_PER_CTA * 16)
        p_cont1 = prog.isetp_u32_reg(
            prog.new_pred("p_cont1"), CmpOp.LT, v_vec_idx, v_h_vecs
        )
        prog.bra(lbl_p1_loop, pred=p_cont1)

        prog.label(lbl_p1_done)
        prog.bsync()
        prog.label(lbl_p1_reconv)

        v_inv_h = prog.ldc_param("inv_h")
        v_eps = prog.ldc_param("eps")
        assert isinstance(v_inv_h, VReg) and isinstance(v_eps, VReg)
        v_inv_rms = stage_cta_reduce_sum_to_inv_rms(
            prog, v_sum_sq, v_inv_h, v_eps, v_tid, smem_off=0
        )

    # ---- Pass 2 (or Single Pass when no RMSNorm): Output Transform & Store ----
    v_out_y_row = _row_ptr("p_out_y", "out_y")

    if has_fwht:
        # 64-element warp-parallel FWHT64 pass:
        # Each lane holds 2 contiguous BF16 elements (4 bytes), so a warp covers one
        # exact 64-element block (128 bytes = 1 coalesced cache line) per iteration.
        # Ensure cross-thread global visibility if Pass 1 materialized a global buffer.
        if interm_written:
            prog.membar_sys()
            prog.bar_sync(0)

        v_lane = prog.lop3_and_imm(prog.new_vreg("fwht_lane"), v_tid, 0x1F)
        v_w_ptr = (
            prog.ldc_param("p_w", width=MemWidth.B64, name="w") if has_rms else None
        )
        v_up_row = (
            _row_ptr("p_up", "up")
            if (has_swiglu and not swiglu_before_rms)
            else None
        )

        # Source row pointers when Pass 1 did not run
        p2_a_row: VRegBundle | None = interm_row_ptr
        p2_b_row: VRegBundle | None = None
        p2_c_row: VRegBundle | None = None
        if not has_rms:
            if use_gate_name:
                p2_a_row = _row_ptr("p_gate", "gate")
            elif has_peer:
                p2_a_row = _row_ptr("p_local_x", "local_x")
                p2_b_row = _row_ptr("p_peer_x", "peer_x")
                p2_c_row = _row_ptr("p_res", "res") if has_residual else None
            else:
                p2_a_row = _row_ptr("p_x", "x")
                p2_c_row = _row_ptr("p_res", "res") if has_residual else None
        assert p2_a_row is not None

        v_off4 = prog.imad_imm(prog.new_vreg("fwht_off"), v_tid, 4, VRZ)
        p_exit_fw = prog.isetp_u32_reg(
            prog.new_pred("p_exit_fw"), CmpOp.GE, v_off4, v_row_stride
        )
        prog.exit(pred=p_exit_fw)

        v_one_fw = (
            prog.mov_imm(prog.new_vreg("fw_one"), _F32_ONE_BITS)
            if (has_swiglu and not swiglu_before_rms)
            else None
        )

        lbl_fw_loop = prog.fresh_label("fwht_loop")
        prog.label(lbl_fw_loop)

        def _ldg_bf16x2(base: VRegBundle, strong: bool = False) -> tuple[VReg, VReg]:
            addr = prog.new_bundle(2, align=2, name="fw_addr")
            prog.imad_wide_u32_imm(addr, v_off4, 1, base)
            raw = prog.new_vreg("fw_raw")
            prog.ldg_e(raw, addr, u_desc, width=MemWidth.B32, strong_sys=strong)
            lo = prog.prmt_imm(prog.new_vreg("fw_lo"), raw, 0x1044, VRZ)
            hi = prog.prmt_imm(prog.new_vreg("fw_hi"), raw, 0x3244, VRZ)
            return lo, hi

        v_a, v_b = _ldg_bf16x2(p2_a_row)
        if not has_rms:
            if p2_b_row is not None:
                pa, pb = _ldg_bf16x2(p2_b_row, strong=True)
                prog.fadd(v_a, v_a, pa)
                prog.fadd(v_b, v_b, pb)
            if p2_c_row is not None:
                ra, rb = _ldg_bf16x2(p2_c_row)
                prog.fadd(v_a, v_a, ra)
                prog.fadd(v_b, v_b, rb)

        if has_rms:
            assert v_inv_rms is not None and isinstance(v_w_ptr, VRegBundle)
            wa, wb = _ldg_bf16x2(v_w_ptr)
            prog.fmul(v_a, v_a, v_inv_rms)
            prog.fmul(v_b, v_b, v_inv_rms)
            prog.fmul(v_a, v_a, wa)
            prog.fmul(v_b, v_b, wb)

        if has_swiglu and not swiglu_before_rms:
            assert v_up_row is not None and v_one_fw is not None
            ua, ub = _ldg_bf16x2(v_up_row)
            v_a = _emit_silu_mul_scalar(prog, v_a, ua, v_one_fw, "fwa")
            v_b = _emit_silu_mul_scalar(prog, v_b, ub, v_one_fw, "fwb")

        v_fa, v_fb = stage_fwht64_warp_pair(prog, v_a, v_b, v_lane)
        v_pk2 = prog.f2fp_bf16_pack(prog.new_vreg("fw_pk2"), v_fb, v_fa)
        v_out_addr = prog.new_bundle(2, align=2, name="fw_out_addr")
        prog.imad_wide_u32_imm(v_out_addr, v_off4, 1, v_out_y_row)
        prog.stg_e(v_out_addr, v_pk2, u_desc, width=MemWidth.B32)

        prog.iadd_imm(v_off4, v_off4, VREG_THREADS_PER_CTA * 4)
        p_cont_fw = prog.isetp_u32_reg(
            prog.new_pred("p_cont_fw"), CmpOp.LT, v_off4, v_row_stride
        )
        prog.bra(lbl_fw_loop, pred=p_cont_fw)
        prog.exit()
        return prog

    # ---- Vectorized 128-bit BF16x8 Output Pass (no FWHT64) ----
    v_w_ptr = prog.ldc_param("p_w", width=MemWidth.B64, name="w") if has_rms else None
    v_up_row = (
        _row_ptr("p_up", "up") if (has_swiglu and not swiglu_before_rms) else None
    )

    p2_a_row = interm_row_ptr
    p2_b_row = None
    p2_c_row = None
    if not has_rms:
        if use_gate_name:
            p2_a_row = _row_ptr("p_gate", "gate")
        elif has_peer:
            p2_a_row = _row_ptr("p_local_x", "local_x")
            p2_b_row = _row_ptr("p_peer_x", "peer_x")
            p2_c_row = _row_ptr("p_res", "res") if has_residual else None
        else:
            p2_a_row = _row_ptr("p_x", "x")
            p2_c_row = _row_ptr("p_res", "res") if has_residual else None
    assert p2_a_row is not None

    v_vec2 = prog.mov_reg(prog.new_vreg("vec_idx2"), v_tid)
    v_off2 = prog.imad_imm(prog.new_vreg("byte_off2"), v_tid, 16, VRZ)
    p_exit2 = prog.isetp_u32_reg(
        prog.new_pred("p_exit2"), CmpOp.GE, v_vec2, v_h_vecs
    )
    prog.exit(pred=p_exit2)

    lbl_p2_loop = prog.fresh_label("p2_loop")
    prog.label(lbl_p2_loop)

    v_cur4 = stage_load_bf16x8(prog, p2_a_row, v_off2)
    if not has_rms:
        if p2_b_row is not None:
            v_peer4 = stage_load_bf16x8(prog, p2_b_row, v_off2, strong_sys=True)
            v_sums = stage_bf16x8_add_f32(prog, v_cur4, v_peer4)
            if p2_c_row is not None:
                v_res4 = stage_load_bf16x8(prog, p2_c_row, v_off2)
                v_r_f32 = stage_unpack_bf16x8_f32(prog, v_res4)
                for j in range(8):
                    prog.fadd(v_sums[j], v_sums[j], v_r_f32[j])
            v_cur4 = stage_pack_f32x8_bf16(prog, v_sums)
        elif p2_c_row is not None:
            v_res4 = stage_load_bf16x8(prog, p2_c_row, v_off2)
            v_sums = stage_bf16x8_add_f32(prog, v_cur4, v_res4)
            v_cur4 = stage_pack_f32x8_bf16(prog, v_sums)

    if has_rms:
        assert v_inv_rms is not None and isinstance(v_w_ptr, VRegBundle)
        v_w4 = stage_load_bf16x8(prog, v_w_ptr, v_off2)
        v_cur4 = stage_rms_scale_bf16x8(prog, v_cur4, v_w4, v_inv_rms)

    if has_swiglu and not swiglu_before_rms:
        assert v_up_row is not None
        v_up4 = stage_load_bf16x8(prog, v_up_row, v_off2)
        v_cur4 = stage_swiglu_bf16x8(prog, v_cur4, v_up4)

    stage_store_bf16x8(prog, v_out_y_row, v_off2, v_cur4)

    prog.iadd_imm(v_vec2, v_vec2, VREG_THREADS_PER_CTA)
    prog.iadd_imm(v_off2, v_off2, VREG_THREADS_PER_CTA * 16)
    p_cont2 = prog.isetp_u32_reg(
        prog.new_pred("p_cont2"), CmpOp.LT, v_vec2, v_h_vecs
    )
    prog.bra(lbl_p2_loop, pred=p_cont2)
    prog.exit()
    return prog


def compose_vreg_row_pipeline(
    name: str,
    stages: Sequence[str],
    *,
    emit_res_out: bool | None = None,
    max_regs: int = _SM120_MAX_USABLE_GPRS,
) -> AssembledCubin:
    """Compile any arbitrary row pipeline composition into an SM120 ELF64 cubin."""
    prog = build_vreg_row_pipeline_program(
        name, stages, emit_res_out=emit_res_out, max_regs=max_regs
    )
    return prog.assemble()


def build_vreg_norm_rope_program(
    name: str,
    *,
    inverse_rope: bool = False,
    apply_gauge: bool = False,
    apply_rms_norm: bool = True,
    inverse_gauge: bool = False,
    max_regs: int = _SM120_MAX_USABLE_GPRS,
) -> VRegProgram:
    """Build a physical-register-free ``VRegProgram`` for ``[RMSNorm] -> RoPE(+-theta) -> [DiagonalGauge]``.

    Implements the Gemma-4 dual-view K-prepare / RoPE forward & adjoint kernel with
    zero hardcoded physical registers.

    KernelParam ABI (in order):
      - ``p_x`` (u64): input BF16 ``[M, H]``
      - ``p_w`` (u64, if ``apply_rms_norm``): RMSNorm weight BF16 ``[H]``
      - ``p_cos`` (u64): RoPE cosine table FP32 ``[M, H // 2]``
      - ``p_sin`` (u64): RoPE sine table FP32 ``[M, H // 2]``
      - ``p_gauge`` (u64, if ``apply_gauge``): diagonal gauge FP32 ``[H]``
      - ``p_out_y`` (u64): output BF16 ``[M, H]``
      - ``h_vecs`` (u32): ``H // 8``
      - ``row_stride_bytes`` (u32): ``H * 2``
      - ``inv_h`` (f32, if ``apply_rms_norm``): ``1.0 / H``
      - ``eps`` (f32, if ``apply_rms_norm``): RMSNorm epsilon

    Grid: ``(M, 1, 1)``, Block: ``(128, 1, 1)`` (1 CTA per row, requires ``H % 8 == 0``).
    """
    params: list[KernelParam] = [KernelParam("p_x", "u64")]
    if apply_rms_norm:
        params.append(KernelParam("p_w", "u64"))
    params.append(KernelParam("p_cos", "u64"))
    params.append(KernelParam("p_sin", "u64"))
    if apply_gauge:
        params.append(KernelParam("p_gauge", "u64"))
    params.append(KernelParam("p_out_y", "u64"))
    params.append(KernelParam("h_vecs", "u32"))
    params.append(KernelParam("row_stride_bytes", "u32"))
    if apply_rms_norm:
        params.append(KernelParam("inv_h", "f32"))
        params.append(KernelParam("eps", "f32"))

    prog = VRegProgram(
        name=name,
        params=params,
        user_smem_bytes=16 if apply_rms_norm else 0,
        required_block_dim=(VREG_THREADS_PER_CTA, 1, 1),
        max_regs=max_regs,
    )

    u_desc = prog.ensure_global_desc()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_row = prog.s2r(prog.new_vreg("row_m"), SpecialReg.CTAID_X)
    v_h_vecs = prog.ldc_param("h_vecs")
    v_row_stride = prog.ldc_param("row_stride_bytes")
    assert isinstance(v_h_vecs, VReg) and isinstance(v_row_stride, VReg)

    def _row_ptr(param_name: str, lbl: str) -> VRegBundle:
        base = prog.ldc_param(param_name, width=MemWidth.B64, name=lbl)
        assert isinstance(base, VRegBundle)
        row_p = prog.new_bundle(2, align=2, name=f"{lbl}_row")
        prog.imad_wide_u32_reg(row_p, v_row, v_row_stride, base)
        return row_p

    p_x_row = _row_ptr("p_x", "x")
    v_inv_rms: VReg | None = None

    if apply_rms_norm:
        v_vec1 = prog.mov_reg(prog.new_vreg("nr_vec1"), v_tid)
        v_off1 = prog.imad_imm(prog.new_vreg("nr_off1"), v_tid, 16, VRZ)
        v_sum_sq = prog.mov_imm(prog.new_vreg("nr_sum_sq"), 0)

        lbl_p1_reconv = prog.fresh_label("nr_p1_reconv")
        lbl_p1_done = prog.fresh_label("nr_p1_done")
        lbl_p1_loop = prog.fresh_label("nr_p1_loop")

        prog.bssy(lbl_p1_reconv)
        p_skip1 = prog.isetp_u32_reg(
            prog.new_pred("p_nr_skip1"), CmpOp.GE, v_vec1, v_h_vecs
        )
        prog.bra(lbl_p1_done, pred=p_skip1)

        prog.label(lbl_p1_loop)
        v_x4_p1 = stage_load_bf16x8(prog, p_x_row, v_off1)
        for k in range(4):
            xl = prog.prmt_imm(prog.new_vreg(f"p1_xl_{k}"), v_x4_p1[k], 0x1044, VRZ)
            xh = prog.prmt_imm(prog.new_vreg(f"p1_xh_{k}"), v_x4_p1[k], 0x3244, VRZ)
            prog.ffma(v_sum_sq, xl, xl, v_sum_sq)
            prog.ffma(v_sum_sq, xh, xh, v_sum_sq)

        prog.iadd_imm(v_vec1, v_vec1, VREG_THREADS_PER_CTA)
        prog.iadd_imm(v_off1, v_off1, VREG_THREADS_PER_CTA * 16)
        p_cont1 = prog.isetp_u32_reg(
            prog.new_pred("p_nr_cont1"), CmpOp.LT, v_vec1, v_h_vecs
        )
        prog.bra(lbl_p1_loop, pred=p_cont1)

        prog.label(lbl_p1_done)
        prog.bsync()
        prog.label(lbl_p1_reconv)

        v_inv_h = prog.ldc_param("inv_h")
        v_eps = prog.ldc_param("eps")
        assert isinstance(v_inv_h, VReg) and isinstance(v_eps, VReg)
        v_inv_rms = stage_cta_reduce_sum_to_inv_rms(
            prog, v_sum_sq, v_inv_h, v_eps, v_tid, smem_off=0
        )

    p_cos_row = _row_ptr("p_cos", "cos")
    p_sin_row = _row_ptr("p_sin", "sin")
    p_out_y_row = _row_ptr("p_out_y", "out_y")
    p_w_base = (
        prog.ldc_param("p_w", width=MemWidth.B64, name="w")
        if apply_rms_norm
        else None
    )
    p_gauge_base = (
        prog.ldc_param("p_gauge", width=MemWidth.B64, name="gauge")
        if apply_gauge
        else None
    )

    v_vec2 = prog.mov_reg(prog.new_vreg("nr_vec2"), v_tid)
    v_off2 = prog.imad_imm(prog.new_vreg("nr_off2"), v_tid, 16, VRZ)
    p_exit2 = prog.isetp_u32_reg(
        prog.new_pred("p_nr_exit2"), CmpOp.GE, v_vec2, v_h_vecs
    )
    prog.exit(pred=p_exit2)

    lbl_p2_loop = prog.fresh_label("nr_p2_loop")
    prog.label(lbl_p2_loop)

    v_x4 = stage_load_bf16x8(prog, p_x_row, v_off2)
    v_cos4 = stage_load_bf16x8(prog, p_cos_row, v_off2)
    v_sin4 = stage_load_bf16x8(prog, p_sin_row, v_off2)

    if not apply_rms_norm and not apply_gauge:
        v_out4 = stage_rope_2d_bf16x8(
            prog, v_x4, v_cos4, v_sin4, inverse=inverse_rope
        )
    else:
        v_w4: VRegBundle | None = None
        if apply_rms_norm:
            assert isinstance(p_w_base, VRegBundle)
            v_w4 = stage_load_bf16x8(prog, p_w_base, v_off2)

        v_g_addr: VRegBundle | None = None
        if apply_gauge:
            assert isinstance(p_gauge_base, VRegBundle)
            v_g_off = prog.imad_imm(prog.new_vreg("nr_g_off"), v_off2, 2, VRZ)
            v_g_addr = prog.new_bundle(2, align=2, name="nr_g_addr")
            prog.imad_wide_u32_imm(v_g_addr, v_g_off, 1, p_gauge_base)

        v_out4 = prog.new_bundle(4, align=4, name="nr_out")
        v_g_cur: VRegBundle | None = None
        for k in range(4):
            if apply_gauge and (k % 2 == 0):
                assert v_g_addr is not None
                g_ld = prog.ldg_e(
                    prog.new_bundle(4, align=4, name=f"nr_g_{k}"),
                    v_g_addr,
                    u_desc,
                    width=MemWidth.B128,
                    offset=0 if k == 0 else 16,
                )
                assert isinstance(g_ld, VRegBundle)
                v_g_cur = g_ld

            xe = prog.prmt_imm(prog.new_vreg(f"nr_xe_{k}"), v_x4[k], 0x1044, VRZ)
            xo = prog.prmt_imm(prog.new_vreg(f"nr_xo_{k}"), v_x4[k], 0x3244, VRZ)
            if apply_rms_norm:
                assert v_inv_rms is not None and v_w4 is not None
                we = prog.prmt_imm(prog.new_vreg(f"nr_we_{k}"), v_w4[k], 0x1044, VRZ)
                wo = prog.prmt_imm(prog.new_vreg(f"nr_wo_{k}"), v_w4[k], 0x3244, VRZ)
                xe = prog.fmul(prog.new_vreg(f"nr_nxe_{k}"), xe, v_inv_rms)
                xo = prog.fmul(prog.new_vreg(f"nr_nxo_{k}"), xo, v_inv_rms)
                xe = prog.fmul(prog.new_vreg(f"nr_wxe_{k}"), xe, we)
                xo = prog.fmul(prog.new_vreg(f"nr_wxo_{k}"), xo, wo)

            re, ro = stage_rope_2d_f32(
                prog, xe, xo, v_cos4[k], v_sin4[k], inverse=inverse_rope
            )
            if apply_gauge:
                assert v_g_cur is not None
                g_sub = 2 * (k % 2)
                re, ro = stage_diagonal_gauge_f32(
                    prog,
                    (re, ro),
                    (v_g_cur[g_sub], v_g_cur[g_sub + 1]),
                    inverse=inverse_gauge,
                )
            prog.f2fp_bf16_pack(v_out4[k], ro, re)

    stage_store_bf16x8(prog, p_out_y_row, v_off2, v_out4)

    prog.iadd_imm(v_vec2, v_vec2, VREG_THREADS_PER_CTA)
    prog.iadd_imm(v_off2, v_off2, VREG_THREADS_PER_CTA * 16)
    p_cont2 = prog.isetp_u32_reg(
        prog.new_pred("p_nr_cont2"), CmpOp.LT, v_vec2, v_h_vecs
    )
    prog.bra(lbl_p2_loop, pred=p_cont2)
    prog.exit()
    return prog


def compose_vreg_norm_rope_cubin(
    name: str,
    *,
    inverse_rope: bool = False,
    apply_gauge: bool = False,
    apply_rms_norm: bool = True,
    inverse_gauge: bool = False,
    max_regs: int = _SM120_MAX_USABLE_GPRS,
) -> AssembledCubin:
    """Compose ``[RMSNorm] -> RoPE(+-theta) -> [DiagonalGauge]`` into an SM120 ELF64 cubin."""
    prog = build_vreg_norm_rope_program(
        name,
        inverse_rope=inverse_rope,
        apply_gauge=apply_gauge,
        apply_rms_norm=apply_rms_norm,
        inverse_gauge=inverse_gauge,
        max_regs=max_regs,
    )
    return prog.assemble()


# ---- CodecMicroIR -> Physical-Register-Free VRegSASS Lowering ----


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def emit_extract_ue4m3_scale_vreg(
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


def _emit_rad_sign_flip_vreg(
    prog: VRegProgram,
    v_a: VReg,
    v_b: VReg,
    v_lane: VReg,
    mask64: int,
) -> tuple[VReg, VReg]:
    """Apply 64-bit Rademacher +/-1 sign mask to lane pair ``(2*lane, 2*lane+1)``."""
    m = int(mask64) & ((1 << 64) - 1)
    lo32 = m & 0xFFFFFFFF
    hi32 = (m >> 32) & 0xFFFFFFFF

    p_hi16 = prog.isetp_u32_imm(prog.new_pred("rad_hi16"), CmpOp.GE, v_lane, 16)
    v_bits = prog.mov_imm(prog.new_vreg("rad_m32"), lo32)
    prog.mov_imm(v_bits, hi32, pred=p_hi16)

    for bit_mask, shift_amt in ((8, 16), (4, 8), (2, 4), (1, 2)):
        v_t = prog.lop3_and_imm(prog.new_vreg(f"rad_b{bit_mask}"), v_lane, bit_mask)
        p_s = prog.isetp_u32_imm(prog.new_pred(f"rad_p{bit_mask}"), CmpOp.NE, v_t, 0)
        prog.shf_r_u32(v_bits, v_bits, shift_amt, pred=p_s)

    v_b0 = prog.lop3_and_imm(prog.new_vreg("rad_bit0"), v_bits, 1)
    p_neg0 = prog.isetp_u32_imm(prog.new_pred("rad_neg0"), CmpOp.EQ, v_b0, 0)
    out_a = prog.mov_reg(prog.new_vreg("rad_a"), v_a)
    prog.lop3_imm(out_a, out_a, 0x80000000, VRZ, 0x3C, pred=p_neg0)

    v_b1 = prog.lop3_and_imm(prog.new_vreg("rad_bit1"), v_bits, 2)
    p_neg1 = prog.isetp_u32_imm(prog.new_pred("rad_neg1"), CmpOp.EQ, v_b1, 0)
    out_b = prog.mov_reg(prog.new_vreg("rad_b"), v_b)
    prog.lop3_imm(out_b, out_b, 0x80000000, VRZ, 0x3C, pred=p_neg1)
    return out_a, out_b


def _emit_packed6_load_vreg(
    prog: VRegProgram,
    bp: VRegBundle,
    v_lane: VReg,
    u_desc: VURegBundle,
) -> tuple[VReg, VReg]:
    """Load 2x6-bit values per lane from 3 u32 words per 8-lane group (48B / 64 elems)."""
    v_grp = prog.shf_r_u32(prog.new_vreg("p6_grp"), v_lane, 3)
    v_sub = prog.lop3_and_imm(prog.new_vreg("p6_sub"), v_lane, 7)
    v_gaddr = prog.new_bundle(2, align=2, name="p6_gaddr")
    prog.imad_wide_u32_imm(v_gaddr, v_grp, 12, bp)

    w0 = prog.ldg_e(prog.new_vreg("p6_w0"), v_gaddr, u_desc, width=MemWidth.B32, offset=0)
    w1 = prog.ldg_e(prog.new_vreg("p6_w1"), v_gaddr, u_desc, width=MemWidth.B32, offset=4)
    w2 = prog.ldg_e(prog.new_vreg("p6_w2"), v_gaddr, u_desc, width=MemWidth.B32, offset=8)
    assert isinstance(w0, VReg) and isinstance(w1, VReg) and isinstance(w2, VReg)

    u12 = prog.lop3_and_imm(prog.new_vreg("p6_u12"), w0, 0xFFF)

    # sub == 1: (w0 >> 12) & 0xFFF
    p1 = prog.isetp_u32_imm(prog.new_pred("p6_s1"), CmpOp.EQ, v_sub, 1)
    prog.shf_r_u32(u12, w0, 12, pred=p1)
    # sub == 2: (w0 >> 24) | ((w1 & 0xF) << 8)
    p2 = prog.isetp_u32_imm(prog.new_pred("p6_s2"), CmpOp.EQ, v_sub, 2)
    t2_lo = prog.shf_r_u32(prog.new_vreg("p6_2l"), w0, 24)
    t2_hi = prog.imad_imm(prog.new_vreg("p6_2h"), w1, 256, VRZ)
    prog.lop3_reg(u12, t2_lo, t2_hi, VRZ, 0xFC, pred=p2)
    # sub == 3: (w1 >> 4) & 0xFFF
    p3 = prog.isetp_u32_imm(prog.new_pred("p6_s3"), CmpOp.EQ, v_sub, 3)
    prog.shf_r_u32(u12, w1, 4, pred=p3)
    # sub == 4: (w1 >> 16) & 0xFFF
    p4 = prog.isetp_u32_imm(prog.new_pred("p6_s4"), CmpOp.EQ, v_sub, 4)
    prog.shf_r_u32(u12, w1, 16, pred=p4)
    # sub == 5: (w1 >> 28) | ((w2 & 0xFF) << 4)
    p5 = prog.isetp_u32_imm(prog.new_pred("p6_s5"), CmpOp.EQ, v_sub, 5)
    t5_lo = prog.shf_r_u32(prog.new_vreg("p6_5l"), w1, 28)
    t5_hi = prog.imad_imm(prog.new_vreg("p6_5h"), w2, 16, VRZ)
    prog.lop3_reg(u12, t5_lo, t5_hi, VRZ, 0xFC, pred=p5)
    # sub == 6: (w2 >> 8) & 0xFFF
    p6 = prog.isetp_u32_imm(prog.new_pred("p6_s6"), CmpOp.EQ, v_sub, 6)
    prog.shf_r_u32(u12, w2, 8, pred=p6)
    # sub == 7: (w2 >> 20) & 0xFFF
    p7 = prog.isetp_u32_imm(prog.new_pred("p6_s7"), CmpOp.EQ, v_sub, 7)
    prog.shf_r_u32(u12, w2, 20, pred=p7)

    va = prog.lop3_and_imm(prog.new_vreg("p6_va"), u12, 63)
    vb_s = prog.shf_r_u32(prog.new_vreg("p6_vbs"), u12, 6)
    vb = prog.lop3_and_imm(prog.new_vreg("p6_vb"), vb_s, 63)
    return va, vb


def lower_codec_micro_ir_to_vreg(
    prog: VRegProgram,
    micro: CodecMicroProgram,
    buf_ptrs: dict[str, VRegBundle],
    v_lane: VReg | None = None,
    *,
    v_blk_idx: VReg | None = None,
    v_k_blk: VReg | None = None,
    scalars: dict[str, VReg] | None = None,
) -> tuple[VReg, VReg]:
    """Recursively lower a decode ``CodecMicroProgram`` into physical-register-free ``VRegProgram`` ops.

    Supports ``LoadBitsOp``, ``DequantAtomOp`` (``NVFP4``, ``MXFP8``, ``INT8``, ``INT6``,
    ``INT4``, ``BF16``, ``FP16``, ``FP32``, ``LUT16``), ``ScaleApplyOp`` (``e4m3``,
    ``e8m0``, ``fp16``, ``fp32``, ``none`` + ``global_scale``), ``DiagonalGaugeOp``,
    ``OrthoTransformOp`` (via ``stage_fwht64_warp_pair`` + Rademacher sign masks), and
    ``CombineStrataOp`` (``BlockSplitSum``, ``ResidualCode``, ``KVCacheCodec``, etc.).

    Returns:
        ``(v_out_a, v_out_b)`` holding decoded FP32 elements ``(2*lane, 2*lane + 1)``
        of the 64-element block.
    """
    if micro.direction != "decode":
        raise ValueError(
            f"lower_codec_micro_ir_to_vreg requires direction='decode', got {micro.direction!r}"
        )
    type_check_codec_micro_program(micro)

    u_desc = prog.ensure_global_desc()
    if v_lane is None:
        v_lane = prog.s2r(prog.new_vreg("c_lane"), SpecialReg.LANEID)
    v_lane2 = prog.imad_imm(prog.new_vreg("c_lane2"), v_lane, 2, VRZ)
    v_lane2_1 = prog.iadd_imm(prog.new_vreg("c_lane2_1"), v_lane2, 1)

    spec_by_name: dict[str, BufferSpec] = {sp.name: sp for sp in micro.inputs}
    blk_ptr_cache: dict[str, VRegBundle] = {}

    def _block_ptr(buf_name: str) -> VRegBundle:
        cached = blk_ptr_cache.get(buf_name)
        if cached is not None:
            return cached
        base = buf_ptrs[buf_name]
        spec = spec_by_name[buf_name]
        if v_blk_idx is None or spec.role in ("global_scale", "lut"):
            blk_ptr_cache[buf_name] = base
            return base
        idx_v = v_k_blk if (spec.role == "diag" and v_k_blk is not None) else v_blk_idx
        bp = prog.new_bundle(2, align=2, name=f"bp_{buf_name}")
        prog.imad_wide_u32_imm(bp, idx_v, spec.block_bytes, base)
        blk_ptr_cache[buf_name] = bp
        return bp

    ssa: dict[str, tuple[VReg, VReg]] = {}
    packed_raw: dict[str, tuple[str, VReg]] = {}

    for op in micro.ops:
        if isinstance(op, LoadBitsOp):
            bp = _block_ptr(op.buf_name)
            if op.packing == "nibble":
                addr = prog.new_bundle(2, align=2, name=f"{op.out}_addr")
                prog.imad_wide_u32_imm(addr, v_lane, 1, bp)
                raw = prog.ldg_e(
                    prog.new_vreg(f"{op.out}_raw"), addr, u_desc, width=MemWidth.U8
                )
                assert isinstance(raw, VReg)
                va = prog.lop3_and_imm(prog.new_vreg(f"{op.out}_a"), raw, 0xF)
                vb_s = prog.shf_r_u32(prog.new_vreg(f"{op.out}_bs"), raw, 4)
                vb = prog.lop3_and_imm(prog.new_vreg(f"{op.out}_b"), vb_s, 0xF)
                packed_raw[op.out] = ("nibble_u8", raw)
                ssa[op.out] = (va, vb)
            elif op.packing == "byte":
                addr = prog.new_bundle(2, align=2, name=f"{op.out}_addr")
                prog.imad_wide_u32_imm(addr, v_lane, 2, bp)
                raw16 = prog.ldg_e(
                    prog.new_vreg(f"{op.out}_raw16"), addr, u_desc, width=MemWidth.U16
                )
                assert isinstance(raw16, VReg)
                va = prog.lop3_and_imm(prog.new_vreg(f"{op.out}_a"), raw16, 0xFF)
                vb = prog.shf_r_u32(prog.new_vreg(f"{op.out}_b"), raw16, 8)
                packed_raw[op.out] = ("byte_u16", raw16)
                ssa[op.out] = (va, vb)
            elif op.packing == "u16":
                addr = prog.new_bundle(2, align=2, name=f"{op.out}_addr")
                prog.imad_wide_u32_imm(addr, v_lane, 4, bp)
                raw32 = prog.ldg_e(
                    prog.new_vreg(f"{op.out}_raw32"), addr, u_desc, width=MemWidth.B32
                )
                assert isinstance(raw32, VReg)
                va = prog.lop3_and_imm(prog.new_vreg(f"{op.out}_a"), raw32, 0xFFFF)
                vb = prog.shf_r_u32(prog.new_vreg(f"{op.out}_b"), raw32, 16)
                packed_raw[op.out] = ("u16_b32", raw32)
                ssa[op.out] = (va, vb)
            elif op.packing == "u32":
                addr = prog.new_bundle(2, align=2, name=f"{op.out}_addr")
                prog.imad_wide_u32_imm(addr, v_lane, 8, bp)
                raw64 = prog.ldg_e(
                    prog.new_bundle(2, align=2, name=f"{op.out}_raw64"),
                    addr,
                    u_desc,
                    width=MemWidth.B64,
                )
                assert isinstance(raw64, VRegBundle)
                ssa[op.out] = (raw64[0], raw64[1])
            elif op.packing == "packed6_3w8l":
                ssa[op.out] = _emit_packed6_load_vreg(prog, bp, v_lane, u_desc)
            else:
                raise ValueError(f"Unsupported LoadBitsOp packing in VReg lowering: {op.packing!r}")

        elif isinstance(op, DequantAtomOp):
            sa, sb = ssa[op.src]
            pk = packed_raw.get(op.src)
            if op.atom_kind == "NVFP4":
                if pk is not None and pk[0] == "nibble_u8":
                    raw_n = pk[1]
                else:
                    raw_n = prog.imad_imm(prog.new_vreg(f"{op.out}_pk"), sb, 16, sa)
                h2 = prog.f2fp_f16_e2m1(prog.new_vreg(f"{op.out}_h2"), raw_n)
                da = prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_a"), h2, hi_half=False)
                db = prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_b"), h2, hi_half=True)
            elif op.atom_kind == "MXFP8":
                if pk is not None and pk[0] == "byte_u16":
                    raw_b = pk[1]
                else:
                    raw_b = prog.imad_imm(prog.new_vreg(f"{op.out}_pk"), sb, 256, sa)
                h2 = prog.f2fp_f16_e4m3(
                    prog.new_vreg(f"{op.out}_h2"), raw_b, hi_half=False
                )
                da = prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_a"), h2, hi_half=False)
                db = prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_b"), h2, hi_half=True)
            elif op.atom_kind == "INT8":
                # Exact IEEE-754 int8 -> f32: (2^23 + (u8 ^ 0x80)) - (2^23 + 128)
                v_bias = prog.mov_imm(prog.new_vreg(f"{op.out}_b8"), 0x4B000080)
                ma = prog.lop3_imm(prog.new_vreg(f"{op.out}_ma"), sa, 0x4B000080, VRZ, 0x3C)
                mb = prog.lop3_imm(prog.new_vreg(f"{op.out}_mb"), sb, 0x4B000080, VRZ, 0x3C)
                da = prog.fadd(prog.new_vreg(f"{op.out}_a"), ma, v_bias, neg_b=True)
                db = prog.fadd(prog.new_vreg(f"{op.out}_b"), mb, v_bias, neg_b=True)
            elif op.atom_kind == "INT4":
                # Exact IEEE-754 int4 -> f32: (2^23 + (u4 ^ 0x8)) - (2^23 + 8)
                v_bias = prog.mov_imm(prog.new_vreg(f"{op.out}_b4"), 0x4B000008)
                ma = prog.lop3_imm(prog.new_vreg(f"{op.out}_ma"), sa, 0x4B000008, VRZ, 0x3C)
                mb = prog.lop3_imm(prog.new_vreg(f"{op.out}_mb"), sb, 0x4B000008, VRZ, 0x3C)
                da = prog.fadd(prog.new_vreg(f"{op.out}_a"), ma, v_bias, neg_b=True)
                db = prog.fadd(prog.new_vreg(f"{op.out}_b"), mb, v_bias, neg_b=True)
            elif op.atom_kind == "INT6":
                bias_bits = _f32_bits(8388608.0 - float(op.bias))
                v_bias = prog.mov_imm(prog.new_vreg(f"{op.out}_b6"), bias_bits)
                ma = prog.lop3_imm(prog.new_vreg(f"{op.out}_ma"), sa, 0x4B000000, VRZ, 0xFC)
                mb = prog.lop3_imm(prog.new_vreg(f"{op.out}_mb"), sb, 0x4B000000, VRZ, 0xFC)
                da = prog.fadd(prog.new_vreg(f"{op.out}_a"), ma, v_bias, neg_b=True)
                db = prog.fadd(prog.new_vreg(f"{op.out}_b"), mb, v_bias, neg_b=True)
            elif op.atom_kind == "BF16":
                if pk is not None and pk[0] == "u16_b32":
                    da = prog.prmt_imm(prog.new_vreg(f"{op.out}_a"), pk[1], 0x1044, VRZ)
                    db = prog.prmt_imm(prog.new_vreg(f"{op.out}_b"), pk[1], 0x3244, VRZ)
                else:
                    da = prog.prmt_imm(prog.new_vreg(f"{op.out}_a"), sa, 0x1044, VRZ)
                    db = prog.prmt_imm(prog.new_vreg(f"{op.out}_b"), sb, 0x1044, VRZ)
            elif op.atom_kind == "FP16":
                if pk is not None and pk[0] == "u16_b32":
                    da = prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_a"), pk[1], hi_half=False)
                    db = prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_b"), pk[1], hi_half=True)
                else:
                    da = prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_a"), sa, hi_half=False)
                    db = prog.hadd2_f32_cvt(prog.new_vreg(f"{op.out}_b"), sb, hi_half=False)
            elif op.atom_kind == "FP32":
                da, db = sa, sb
            elif op.atom_kind == "LUT16":
                assert op.lut_buf is not None
                lbp = _block_ptr(op.lut_buf)
                aa = prog.new_bundle(2, align=2, name=f"{op.out}_la")
                ab = prog.new_bundle(2, align=2, name=f"{op.out}_lb")
                prog.imad_wide_u32_imm(aa, sa, 4, lbp)
                prog.imad_wide_u32_imm(ab, sb, 4, lbp)
                da_r = prog.ldg_e(prog.new_vreg(f"{op.out}_a"), aa, u_desc, width=MemWidth.B32)
                db_r = prog.ldg_e(prog.new_vreg(f"{op.out}_b"), ab, u_desc, width=MemWidth.B32)
                assert isinstance(da_r, VReg) and isinstance(db_r, VReg)
                da, db = da_r, db_r
            else:
                raise ValueError(f"Unsupported DequantAtomOp atom_kind in VReg lowering: {op.atom_kind!r}")
            ssa[op.out] = (da, db)

        elif isinstance(op, ScaleApplyOp):
            sa, sb = ssa[op.src]
            v_sc: VReg | None = None
            if op.scale_fmt != "none":
                assert op.scale_buf is not None
                sbp = _block_ptr(op.scale_buf)
                eb = 1 if op.scale_fmt in ("e4m3", "e8m0") else (2 if op.scale_fmt == "fp16" else 4)
                if op.block_size >= 64:
                    saddr = sbp
                else:
                    shift = (op.block_size // 2).bit_length() - 1
                    v_si = prog.shf_r_u32(prog.new_vreg(f"{op.out}_si"), v_lane, shift)
                    saddr = prog.new_bundle(2, align=2, name=f"{op.out}_sa")
                    prog.imad_wide_u32_imm(saddr, v_si, eb, sbp)

                if op.scale_fmt == "e4m3":
                    r_u8 = prog.ldg_e(
                        prog.new_vreg(f"{op.out}_su8"), saddr, u_desc, width=MemWidth.U8
                    )
                    assert isinstance(r_u8, VReg)
                    r_h = prog.f2fp_f16_e4m3(
                        prog.new_vreg(f"{op.out}_sh"), r_u8, hi_half=False
                    )
                    v_sc = prog.hadd2_f32_cvt(
                        prog.new_vreg(f"{op.out}_sc"), r_h, hi_half=False
                    )
                elif op.scale_fmt == "e8m0":
                    r_e8 = prog.ldg_e(
                        prog.new_vreg(f"{op.out}_se8"), saddr, u_desc, width=MemWidth.U8
                    )
                    assert isinstance(r_e8, VReg)
                    v_sc = prog.imad_imm(
                        prog.new_vreg(f"{op.out}_sc"), r_e8, 0x00800000, VRZ
                    )
                    p_z = prog.isetp_u32_imm(prog.new_pred(f"{op.out}_ez"), CmpOp.EQ, r_e8, 0)
                    p_n = prog.isetp_u32_imm(prog.new_pred(f"{op.out}_en"), CmpOp.EQ, r_e8, 255)
                    prog.mov_imm(v_sc, 0x00400000, pred=p_z)
                    prog.mov_imm(v_sc, 0, pred=p_n)
                elif op.scale_fmt == "fp16":
                    r_u16 = prog.ldg_e(
                        prog.new_vreg(f"{op.out}_sf16"), saddr, u_desc, width=MemWidth.U16
                    )
                    assert isinstance(r_u16, VReg)
                    v_sc = prog.hadd2_f32_cvt(
                        prog.new_vreg(f"{op.out}_sc"), r_u16, hi_half=False
                    )
                elif op.scale_fmt == "fp32":
                    r_f32 = prog.ldg_e(
                        prog.new_vreg(f"{op.out}_sc"), saddr, u_desc, width=MemWidth.B32
                    )
                    assert isinstance(r_f32, VReg)
                    v_sc = r_f32
                else:
                    raise ValueError(f"Unsupported ScaleApplyOp scale_fmt: {op.scale_fmt!r}")

            if op.row_scale_buf is not None and op.global_scale_mode != "none":
                gbp = _block_ptr(op.row_scale_buf)
                v_gs = prog.ldg_e(
                    prog.new_vreg(f"{op.out}_gs"), gbp, u_desc, width=MemWidth.B32
                )
                assert isinstance(v_gs, VReg)
                if v_sc is None:
                    v_sc = v_gs
                else:
                    v_sc = prog.fmul(prog.new_vreg(f"{op.out}_sct"), v_sc, v_gs)

            if v_sc is None:
                ssa[op.out] = (sa, sb)
            else:
                da = prog.fmul(prog.new_vreg(f"{op.out}_a"), sa, v_sc)
                db = prog.fmul(prog.new_vreg(f"{op.out}_b"), sb, v_sc)
                ssa[op.out] = (da, db)

        elif isinstance(op, DiagonalGaugeOp):
            sa, sb = ssa[op.src]
            dbp = _block_ptr(op.diag_buf)
            daddr = prog.new_bundle(2, align=2, name=f"{op.out}_da")
            prog.imad_wide_u32_imm(daddr, v_lane, 8, dbp)
            dpair = prog.ldg_e(
                prog.new_bundle(2, align=2, name=f"{op.out}_dp"),
                daddr,
                u_desc,
                width=MemWidth.B64,
            )
            assert isinstance(dpair, VRegBundle)
            d0, d1 = dpair[0], dpair[1]
            if op.inverse:
                outs: list[VReg] = []
                for sv, dv, tag in ((sa, d0, "a"), (sb, d1, "b")):
                    p_nz = prog.fsetp_reg(
                        prog.new_pred(f"{op.out}_nz{tag}"), CmpOp.NE, dv, VRZ
                    )
                    inv = prog.mufu_rcp(prog.new_vreg(f"{op.out}_rcp{tag}"), dv)
                    qv = prog.fmul(prog.new_vreg(f"{op.out}_{tag}"), sv, inv)
                    prog.mov_imm(qv, 0, pred=p_nz, neg=True)
                    outs.append(qv)
                ssa[op.out] = (outs[0], outs[1])
            else:
                da = prog.fmul(prog.new_vreg(f"{op.out}_a"), sa, d0)
                db = prog.fmul(prog.new_vreg(f"{op.out}_b"), sb, d1)
                ssa[op.out] = (da, db)

        elif isinstance(op, OrthoTransformOp):
            ca, cb = ssa[op.src]
            if op.kind in ("fwht64", "ifwht64"):
                ca, cb = stage_fwht64_warp_pair(prog, ca, cb, v_lane)
            elif op.kind in ("rad_fwht64", "rad_ifwht64"):
                if op.apply_pre_sign:
                    ca, cb = _emit_rad_sign_flip_vreg(prog, ca, cb, v_lane, op.rad_sign_mask)
                ca, cb = stage_fwht64_warp_pair(prog, ca, cb, v_lane)
                if op.apply_post_sign:
                    ca, cb = _emit_rad_sign_flip_vreg(prog, ca, cb, v_lane, op.rad_sign_mask)
            ssa[op.out] = (ca, cb)

        elif isinstance(op, CombineStrataOp):
            if op.op == "select":
                assert op.selector is not None and len(op.sources) == 2
                if scalars is None or op.selector not in scalars:
                    raise KeyError(f"Missing scalar VReg for CombineStrataOp selector {op.selector!r}")
                p_sel = prog.isetp_u32_imm(
                    prog.new_pred(f"{op.out}_sel"), CmpOp.NE, scalars[op.selector], 0
                )
                (s0a, s0b), (s1a, s1b) = ssa[op.sources[0]], ssa[op.sources[1]]
                da = prog.fsel(prog.new_vreg(f"{op.out}_a"), s0a, s1a, p_sel)
                db = prog.fsel(prog.new_vreg(f"{op.out}_b"), s0b, s1b, p_sel)
                ssa[op.out] = (da, db)
            elif op.op == "add":
                pairs: list[tuple[VReg, VReg]] = []
                if op.stratum_ranges and len(op.stratum_ranges) == len(op.sources):
                    for idx, (src_name, (lo, hi)) in enumerate(
                        zip(op.sources, op.stratum_ranges)
                    ):
                        sa, sb = ssa[src_name]
                        masked: list[VReg] = []
                        for sv, lvar, tag in ((sa, v_lane2, "a"), (sb, v_lane2_1, "b")):
                            mv = prog.mov_imm(prog.new_vreg(f"{op.out}_m{idx}_{tag}"), 0)
                            if lo == 0 and hi >= 64:
                                prog.mov_reg(mv, sv)
                            elif lo == 0:
                                p_lt = prog.isetp_u32_imm(
                                    prog.new_pred(f"{op.out}_lt{idx}_{tag}"), CmpOp.LT, lvar, hi
                                )
                                prog.mov_reg(mv, sv, pred=p_lt)
                            elif hi >= 64:
                                p_ge = prog.isetp_u32_imm(
                                    prog.new_pred(f"{op.out}_ge{idx}_{tag}"), CmpOp.GE, lvar, lo
                                )
                                prog.mov_reg(mv, sv, pred=p_ge)
                            else:
                                p_ge = prog.isetp_u32_imm(
                                    prog.new_pred(f"{op.out}_ge{idx}_{tag}"), CmpOp.GE, lvar, lo
                                )
                                p_lt = prog.isetp_u32_imm(
                                    prog.new_pred(f"{op.out}_lt{idx}_{tag}"), CmpOp.LT, lvar, hi
                                )
                                prog.mov_reg(mv, sv, pred=p_ge)
                                prog.mov_imm(mv, 0, pred=p_lt, neg=True)
                            masked.append(mv)
                        pairs.append((masked[0], masked[1]))
                else:
                    pairs = [ssa[s] for s in op.sources]
                acc_a, acc_b = pairs[0]
                for idx, (na, nb) in enumerate(pairs[1:], start=1):
                    acc_a = prog.fadd(prog.new_vreg(f"{op.out}_sa{idx}"), acc_a, na)
                    acc_b = prog.fadd(prog.new_vreg(f"{op.out}_sb{idx}"), acc_b, nb)
                ssa[op.out] = (acc_a, acc_b)
            else:
                raise ValueError(f"Unsupported CombineStrataOp op: {op.op!r}")

        else:
            raise TypeError(f"Unsupported CodecMicroOp in VReg decode lowering: {type(op)}")

    return ssa[micro.result_ssa]


def build_vreg_codec_gemv_program(
    name: str,
    weight_codec: CodecExpr,
    *,
    activation: str | None = None,
    skip_fwht: bool = False,
    softcap: float = 0.0,
    max_regs: int = _SM120_MAX_USABLE_GPRS,
) -> VRegProgram:
    """Build a physical-register-free ``VRegProgram`` for ``CodecMicroIR decode ∘ FMA dot ∘ warp_reduce_sum``.

    Computes ``Y[m, n] = epilogue(sum_{k=0}^{K-1} X[m, k] * decode(W)[n, k])`` for
    FP32 ``X[M, K]``, codec-encoded ``W[N, K]`` (``K = 64 * num_k_blocks``), and FP32 ``Y[M, N]``.

    Launch geometry:
      - ``block = (128, 1, 1)`` (4 warps/CTA; 1 warp per output element ``(m, n)``)
      - ``grid = ((N + 3) // 4, M, 1)``
    """
    micro = lower_codec_expr(weight_codec, direction="decode", skip_fwht=skip_fwht)

    params: list[KernelParam] = [KernelParam("p_x", "u64")]
    for spec in micro.inputs:
        if spec.is_scalar:
            params.append(KernelParam(f"w_{spec.name}", "u32"))
        else:
            params.append(KernelParam(f"p_w_{spec.name}", "u64"))
    params.extend([
        KernelParam("p_y", "u64"),
        KernelParam("M", "u32"),
        KernelParam("N", "u32"),
        KernelParam("num_k_blocks", "u32"),
    ])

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
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane_id"), v_tid, 0x1F)
    v_ctax = prog.s2r(prog.new_vreg("ctax"), SpecialReg.CTAID_X)
    v_m = prog.s2r(prog.new_vreg("row_m"), SpecialReg.CTAID_Y)
    v_n = prog.imad_imm(prog.new_vreg("col_n"), v_ctax, 4, v_warp)

    v_M = prog.ldc_param("M")
    v_N = prog.ldc_param("N")
    v_num_kb = prog.ldc_param("num_k_blocks")
    assert isinstance(v_M, VReg) and isinstance(v_N, VReg) and isinstance(v_num_kb, VReg)

    p_oob_m = prog.isetp_u32_reg(prog.new_pred("p_oob_m"), CmpOp.GE, v_m, v_M)
    prog.exit(pred=p_oob_m)
    p_oob_n = prog.isetp_u32_reg(prog.new_pred("p_oob_n"), CmpOp.GE, v_n, v_N)
    prog.exit(pred=p_oob_n)
    p_zero_k = prog.isetp_u32_imm(prog.new_pred("p_zero_k"), CmpOp.EQ, v_num_kb, 0)
    prog.exit(pred=p_zero_k)

    # Row base pointer for X[m, :] (K floats = num_k_blocks * 256 bytes)
    p_x_base = prog.ldc_param("p_x", width=MemWidth.B64, name="p_x")
    assert isinstance(p_x_base, VRegBundle)
    v_x_row_stride = prog.imad_imm(prog.new_vreg("x_stride"), v_num_kb, 256, VRZ)
    p_x_row = prog.new_bundle(2, align=2, name="p_x_row")
    prog.imad_wide_u32_reg(p_x_row, v_m, v_x_row_stride, p_x_base)
    v_x_off = prog.imad_imm(prog.new_vreg("x_off"), v_lane, 8, VRZ)

    buf_ptrs: dict[str, VRegBundle] = {}
    scalars: dict[str, VReg] = {}
    for spec in micro.inputs:
        if spec.is_scalar:
            sv = prog.ldc_param(f"w_{spec.name}", width=MemWidth.B32, name=f"w_{spec.name}")
            assert isinstance(sv, VReg)
            scalars[spec.name] = sv
        else:
            pv = prog.ldc_param(f"p_w_{spec.name}", width=MemWidth.B64, name=f"p_w_{spec.name}")
            assert isinstance(pv, VRegBundle)
            buf_ptrs[spec.name] = pv

    v_blk_idx = prog.imad_reg(prog.new_vreg("blk_idx"), v_n, v_num_kb, VRZ)
    v_kb = prog.mov_imm(prog.new_vreg("kb"), 0)
    v_acc = prog.mov_imm(prog.new_vreg("acc"), 0)

    lbl_k_loop = prog.fresh_label("codec_k_loop")
    prog.label(lbl_k_loop)

    w_a, w_b = lower_codec_micro_ir_to_vreg(
        prog,
        micro,
        buf_ptrs,
        v_lane,
        v_blk_idx=v_blk_idx,
        v_k_blk=v_kb,
        scalars=scalars,
    )

    x_addr = prog.new_bundle(2, align=2, name="x_addr")
    prog.imad_wide_u32_imm(x_addr, v_x_off, 1, p_x_row)
    x_pair = prog.ldg_e(
        prog.new_bundle(2, align=2, name="x_pair"),
        x_addr,
        u_desc,
        width=MemWidth.B64,
    )
    assert isinstance(x_pair, VRegBundle)
    prog.ffma(v_acc, x_pair[0], w_a, v_acc)
    prog.ffma(v_acc, x_pair[1], w_b, v_acc)

    prog.iadd_imm(v_x_off, v_x_off, 256)
    prog.iadd_imm(v_blk_idx, v_blk_idx, 1)
    prog.iadd_imm(v_kb, v_kb, 1)
    p_cont = prog.isetp_u32_reg(prog.new_pred("p_k_cont"), CmpOp.LT, v_kb, v_num_kb)
    prog.bra(lbl_k_loop, pred=p_cont)

    v_tot = stage_warp_reduce_sum(prog, v_acc)

    if softcap > 0.0:
        v_sc_in = prog.fmul_imm(prog.new_vreg("sc_in"), v_tot, _f32_bits(1.0 / softcap))
        v_sc_th = prog.mufu_tanh(prog.new_vreg("sc_th"), v_sc_in)
        v_tot = prog.fmul_imm(prog.new_vreg("sc_out"), v_sc_th, _f32_bits(softcap))

    if activation is not None:
        act = activation.strip().lower()
        if act == "silu":
            v_one = prog.mov_imm(prog.new_vreg("act_one"), _F32_ONE_BITS)
            v_hg = prog.fmul_imm(prog.new_vreg("act_hg"), v_tot, _F32_HALF_BITS)
            v_th = prog.mufu_tanh(prog.new_vreg("act_th"), v_hg)
            v_sp = prog.fadd(prog.new_vreg("act_sp"), v_th, v_one)
            v_tot = prog.fmul(prog.new_vreg("act_silu"), v_hg, v_sp)
        elif act == "relu":
            v_tot = prog.fmnmx(prog.new_vreg("act_relu"), v_tot, VRZ, is_max=True)
        elif act == "tanh":
            v_tot = prog.mufu_tanh(prog.new_vreg("act_tanh"), v_tot)
        elif act not in ("", "none", "identity"):
            raise ValueError(f"Unsupported activation in compose_vreg_codec_gemv_cubin: {activation!r}")

    p_y_base = prog.ldc_param("p_y", width=MemWidth.B64, name="p_y")
    assert isinstance(p_y_base, VRegBundle)
    v_y_idx = prog.imad_reg(prog.new_vreg("y_idx"), v_m, v_N, v_n)
    v_y_addr = prog.new_bundle(2, align=2, name="y_addr")
    prog.imad_wide_u32_imm(v_y_addr, v_y_idx, 4, p_y_base)
    p_l0 = prog.isetp_u32_imm(prog.new_pred("p_l0"), CmpOp.EQ, v_lane, 0)
    prog.stg_e(v_y_addr, v_tot, u_desc, width=MemWidth.B32, pred=p_l0)
    prog.exit()
    return prog


def compose_vreg_codec_gemv_cubin(
    name: str,
    weight_codec: CodecExpr,
    *,
    activation: str | None = None,
    skip_fwht: bool = False,
    softcap: float = 0.0,
    max_regs: int = _SM120_MAX_USABLE_GPRS,
) -> AssembledCubin:
    """Compose ``CodecMicroIR decode ∘ FMA dot ∘ warp_reduce_sum`` into an SM120 ELF64 cubin."""
    prog = build_vreg_codec_gemv_program(
        name,
        weight_codec,
        activation=activation,
        skip_fwht=skip_fwht,
        softcap=softcap,
        max_regs=max_regs,
    )
    return prog.assemble()


__all__ = [
    "AllocationReport",
    "BasicBlock",
    "LiveInterval",
    "PhysMap",
    "RegisterAllocationError",
    "VPT",
    "VPred",
    "VRZ",
    "VReg",
    "VRegBundle",
    "VRegInsn",
    "VRegProgram",
    "VREG_THREADS_PER_CTA",
    "VURZ",
    "VUReg",
    "VURegBundle",
    "allocate_registers",
    "analyze_liveness",
    "build_vreg_codec_gemv_program",
    "build_vreg_norm_rope_program",
    "build_vreg_row_pipeline_program",
    "compose_vreg_codec_gemv_cubin",
    "compose_vreg_norm_rope_cubin",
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
    "stage_p2p_spin_wait",
    "stage_pack_f32x8_bf16",
    "stage_rms_scale_bf16x8",
    "stage_rope_2d_bf16x8",
    "stage_rope_2d_f32",
    "stage_store_bf16x8",
    "stage_swiglu_bf16x8",
    "stage_unpack_bf16x8_f32",
    "stage_warp_reduce_sum",
]
