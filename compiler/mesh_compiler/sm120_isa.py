# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Empirically verified SM120 (Blackwell sm_120a) 128-bit literal SASS encoders.

Every instruction encoding, bitfield position, and scheduling control word in
this module was empirically extracted and verified against CUDA 13.3
``ptxas -arch=sm_120a``, ``nvdisasm -c -hex``, and live RTX 5090 silicon.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

# ---- Physical register sentinels ----
RZ = 255
URZ = 63
PT = 7

SM120_PARAM_CBANK_BASE = 0x380
SM120_DESC_CBANK_OFFSET = 0x358
SM120_RESERVED_SMEM_BYTES = 0x400


class SpecialReg(IntEnum):
    """SM120 special register IDs for S2R / S2UR."""

    LANEID = 0x00
    TID_X = 0x21
    TID_Y = 0x22
    TID_Z = 0x23
    CTAID_X = 0x25
    CTAID_Y = 0x26
    CTAID_Z = 0x27
    CGA_CTA_ID = 0x88


class CmpOp(IntEnum):
    """3-bit unsigned/signed comparison codes for SM120 ISETP."""

    LT = 1
    EQ = 2
    LE = 3
    GT = 4
    NE = 5
    GE = 6


class MemWidth(IntEnum):
    """Width selector for LDG.E / STG.E / LDS / STS."""

    U8 = 1
    U16 = 2
    B32 = 4
    B64 = 8
    B128 = 16


class LatencyClass(IntEnum):
    """Pipeline latency classification for automatic scoreboard scheduling."""

    FIXED_SHORT = 0  # 2-4 cycle ALU (MOV, IADD, LOP3, PRMT, SHF, UMOV, ULEA)
    FIXED_FP = 1  # 4-6 cycle FP/IMAD/ISETP/F2FP/LEA
    VAR_MEM_LD = 2  # Variable-latency read-producing memory op (LDG, LDS, LDC, LDCU)
    VAR_SPECIAL = 3  # Variable-latency special/SFU/warp op (S2R, S2UR, SHFL, MUFU)
    VAR_MEM_ST = 4  # Async store with source-register read hazard (STG, STS)
    BARRIER = 5  # CTA barrier (BAR.SYNC)
    CONTROL = 6  # Control transfer / termination (BRA, EXIT, NOP)


def guard_pred(pred: int = PT, negate: bool = False) -> int:
    """Encode a 4-bit guard predicate for lo64[12:15]."""
    if pred == PT:
        if negate:
            raise ValueError("Cannot negate PT guard predicate directly.")
        return PT
    if not (0 <= pred <= 6):
        raise ValueError(f"Predicate index must be 0..6 or PT(7), got {pred}")
    return (0x8 | pred) if negate else pred


def _check_reg(
    r: int, *, allow_rz: bool = True, align: int = 1, count: int = 1, name: str = "R"
) -> int:
    if r == RZ:
        if not allow_rz:
            raise ValueError(f"{name} cannot be RZ")
        return RZ
    if not (0 <= r <= 254):
        raise ValueError(f"{name} index out of range [0, 254]: {r}")
    if align > 1 and (r % align) != 0:
        raise ValueError(f"{name}{r} must be {align}-register aligned")
    if r + count - 1 > 254:
        raise ValueError(f"{name}{r}..R{r + count - 1} spans into RZ (255)")
    return r


def _check_ureg(
    u: int, *, allow_urz: bool = True, align: int = 1, count: int = 1, name: str = "UR"
) -> int:
    if u == URZ:
        if not allow_urz:
            raise ValueError(f"{name} cannot be URZ")
        return URZ
    if not (0 <= u <= 62):
        raise ValueError(f"{name} index out of range [0, 62]: {u}")
    if align > 1 and (u % align) != 0:
        raise ValueError(f"{name}{u} must be {align}-register aligned")
    if u + count - 1 > 62:
        raise ValueError(f"{name}{u}..UR{u + count - 1} spans into URZ (63)")
    return u


def _check_pred_dst(p: int) -> int:
    if p == PT or (0 <= p <= 6):
        return p
    raise ValueError(f"Predicate index must be 0..6 or PT(7), got {p}")


def _reg_tuple(base: int, count: int) -> tuple[int, ...]:
    if base == RZ:
        return ()
    return tuple(base + i for i in range(count))


def _ureg_tuple(base: int, count: int) -> tuple[int, ...]:
    if base == URZ:
        return ()
    return tuple(base + i for i in range(count))


@dataclass(frozen=True)
class SchedCtrl:
    """SM120 21-bit scheduling control word packed into high64[41:57].

    Bit layout (verified via sm120_sass_analyzer.py & nvdisasm -hex):
      - bits [41:44]: 4-bit stall cycles (0..15)
      - bit  [45]:    yield hint (active low: 0 = yield, 1 = no-yield)
      - bits [46:48]: write dependency barrier slot (0..5, 7 = none)
      - bits [49:51]: read dependency barrier slot (0..5, 7 = none)
      - bits [52:57]: 6-bit wait barrier mask (bit i waits on barrier i)
    """

    stall: int = 1
    yield_hint: bool = False
    wr_bar: int = 7
    rd_bar: int = 7
    wait_mask: int = 0

    def encode(self) -> int:
        if not (0 <= self.stall <= 15):
            raise ValueError(f"stall out of range 0..15: {self.stall}")
        if self.wr_bar not in (0, 1, 2, 3, 4, 5, 7):
            raise ValueError(f"wr_bar must be 0..5 or 7: {self.wr_bar}")
        if self.rd_bar not in (0, 1, 2, 3, 4, 5, 7):
            raise ValueError(f"rd_bar must be 0..5 or 7: {self.rd_bar}")
        if not (0 <= self.wait_mask <= 0x3F):
            raise ValueError(f"wait_mask out of range 0..0x3f: {self.wait_mask}")
        # SM120 TABLES_opex encoding constraint (empirically verified via nvdisasm):
        # opex = ((0 if yield else 1) << 4) | stall; 0x10 (stall=0, no-yield) and
        # 0x1c..0x1f (stall>=12, no-yield on TABLES_opex_4 e.g. IMAD.WIDE) are
        # undefined, so stall==0 or stall>=12 MUST use yield=True (bit 45 = 0).
        eff_yield = self.yield_hint or (self.stall == 0) or (self.stall >= 12)
        return (
            ((self.stall & 0xF) << 41)
            | ((0 if eff_yield else 1) << 45)
            | ((self.wr_bar & 0x7) << 46)
            | ((self.rd_bar & 0x7) << 49)
            | ((self.wait_mask & 0x3F) << 52)
        )

    @classmethod
    def decode(cls, high64: int) -> SchedCtrl:
        return cls(
            stall=(high64 >> 41) & 0xF,
            yield_hint=((high64 >> 45) & 1) == 0,
            wr_bar=(high64 >> 46) & 0x7,
            rd_bar=(high64 >> 49) & 0x7,
            wait_mask=(high64 >> 52) & 0x3F,
        )


# Exact 17-bit scheduling control word mask: bits [41:57]
# (4 stall + 1 yield + 3 wr_bar + 3 rd_bar + 6 wait_mask = 17 bits).
SCHED_CTRL_MASK = ((1 << 17) - 1) << 41


@dataclass
class EncodedInsn:
    """A single SM120 128-bit SASS instruction plus hazard metadata."""

    mnemonic: str
    lo: int
    hi_base: int
    latency_class: LatencyClass
    reads_r: tuple[int, ...] = ()
    writes_r: tuple[int, ...] = ()
    reads_ur: tuple[int, ...] = ()
    writes_ur: tuple[int, ...] = ()
    reads_p: tuple[int, ...] = ()
    writes_p: tuple[int, ...] = ()
    branch_target: str | None = None
    is_bssy: bool = False
    is_exit: bool = False
    is_bar_sync: bool = False
    pred_guard: int = PT
    sched: SchedCtrl = SchedCtrl()

    def words(self) -> tuple[int, int]:
        hi = (self.hi_base & ~SCHED_CTRL_MASK) | self.sched.encode()
        return self.lo & 0xFFFFFFFFFFFFFFFF, hi & 0xFFFFFFFFFFFFFFFF


def _pred_reads(pred: int) -> tuple[int, ...]:
    if pred == PT:
        return ()
    return (pred & 0x7,)


# ---- Empirically Verified SM120 Instruction Constructors ----


def insn_nop() -> EncodedInsn:
    return EncodedInsn(
        mnemonic="NOP",
        lo=0x0000000000007918,
        hi_base=0x0000000000000000,
        latency_class=LatencyClass.CONTROL,
        sched=SchedCtrl(stall=0, yield_hint=True),
    )


def insn_exit(pred: int = PT, neg: bool = False) -> EncodedInsn:
    gp = guard_pred(pred, neg)
    return EncodedInsn(
        mnemonic="EXIT",
        lo=0x94D | (gp << 12),
        hi_base=0x03800000,
        latency_class=LatencyClass.CONTROL,
        reads_p=_pred_reads(gp),
        is_exit=True,
        pred_guard=gp,
        sched=SchedCtrl(stall=5),
    )


def encode_bra_words(delta_bytes: int, pred_code: int = PT) -> tuple[int, int]:
    """Encode SM120 relative BRA from byte delta relative to next PC (pc + 16)."""
    if (delta_bytes & 0xF) != 0:
        raise ValueError(f"BRA delta must be 16-byte aligned, got {delta_bytes}")
    d = delta_bytes >> 2
    if not (-(1 << 55) <= d < (1 << 55)):
        raise ValueError(f"BRA displacement out of 56-bit signed range: {delta_bytes}")
    lo = (
        0x947
        | ((pred_code & 0xF) << 12)
        | ((d & 0xFF) << 16)
        | (((d >> 8) & 0x3FFFFFFF) << 34)
    )
    hi_base = 0x03800000 | ((d >> 38) & 0x3FFFF)
    return lo, hi_base


def insn_bra(target: str, pred: int = PT, neg: bool = False) -> EncodedInsn:
    gp = guard_pred(pred, neg)
    lo, hi_base = encode_bra_words(0, gp)
    return EncodedInsn(
        mnemonic=f"BRA {target}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.CONTROL,
        reads_p=_pred_reads(gp),
        branch_target=target,
        pred_guard=gp,
        sched=SchedCtrl(stall=5),
    )


def insn_self_bra() -> EncodedInsn:
    """Trailing infinite self-branch required after EXIT on SM120."""
    lo, hi_base = encode_bra_words(-16, PT)
    return EncodedInsn(
        mnemonic="BRA .self",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.CONTROL,
        sched=SchedCtrl(stall=0, yield_hint=True),
    )


def encode_bssy_lo(delta_bytes: int, bar_reg: int = 0) -> int:
    """Encode SM120 BSSY.RECONVERGENT B<bar_reg>, target (byte delta from pc + 16)."""
    if (delta_bytes & 0xF) != 0:
        raise ValueError(f"BSSY delta must be 16-byte aligned, got {delta_bytes}")
    if not (0 <= bar_reg <= 15):
        raise ValueError(f"BSSY barrier register must be 0..15, got {bar_reg}")
    if not (-(1 << 31) <= delta_bytes < (1 << 31)):
        raise ValueError(f"BSSY displacement out of 32-bit signed range: {delta_bytes}")
    return 0x945 | (PT << 12) | ((bar_reg & 0xF) << 16) | ((delta_bytes & 0xFFFFFFFF) << 32)


def insn_bssy(target: str, bar_reg: int = 0) -> EncodedInsn:
    """BSSY.RECONVERGENT B<bar_reg>, target: set warp reconvergence barrier before divergent loop."""
    if not (0 <= bar_reg <= 15):
        raise ValueError(f"BSSY barrier register must be 0..15, got {bar_reg}")
    return EncodedInsn(
        mnemonic=f"BSSY.RECONVERGENT B{bar_reg}, {target}",
        lo=encode_bssy_lo(0, bar_reg),
        hi_base=0x03800200,
        latency_class=LatencyClass.CONTROL,
        branch_target=target,
        is_bssy=True,
        sched=SchedCtrl(stall=1),
    )


def insn_bsync(bar_reg: int = 0) -> EncodedInsn:
    """BSYNC.RECONVERGENT B<bar_reg>: reconverge all warp lanes before warp-level SHFL."""
    if not (0 <= bar_reg <= 15):
        raise ValueError(f"BSYNC barrier register must be 0..15, got {bar_reg}")
    return EncodedInsn(
        mnemonic=f"BSYNC.RECONVERGENT B{bar_reg}",
        lo=0x941 | (PT << 12) | ((bar_reg & 0xF) << 16),
        hi_base=0x03800200,
        latency_class=LatencyClass.BARRIER,
        is_bar_sync=True,
        sched=SchedCtrl(stall=5),
    )


def insn_s2r(rd: int, sr: SpecialReg, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    gp = guard_pred(pred, neg)
    lo = 0x919 | (gp << 12) | (rd << 16)
    hi_base = (int(sr) & 0xFF) << 8
    return EncodedInsn(
        mnemonic=f"S2R R{rd}, {sr.name}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.VAR_SPECIAL,
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_s2ur(ud: int, sr: SpecialReg) -> EncodedInsn:
    _check_ureg(ud, allow_urz=False, name="URd")
    lo = 0x9C3 | (PT << 12) | (ud << 16)
    hi_base = (int(sr) & 0xFF) << 8
    return EncodedInsn(
        mnemonic=f"S2UR UR{ud}, {sr.name}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.VAR_SPECIAL,
        writes_ur=(ud,),
    )


def insn_mov_reg(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(rs, allow_rz=True, name="Rs")
    gp = guard_pred(pred, neg)
    lo = 0x202 | (gp << 12) | (rd << 16) | (rs << 32)
    hi_base = 0x00000F00
    return EncodedInsn(
        mnemonic=f"MOV R{rd}, R{rs}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_r=_reg_tuple(rs, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_mov_imm(rd: int, imm32: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    gp = guard_pred(pred, neg)
    lo = 0x802 | (gp << 12) | (rd << 16) | ((imm32 & 0xFFFFFFFF) << 32)
    hi_base = 0x00000F00
    return EncodedInsn(
        mnemonic=f"MOV R{rd}, 0x{imm32 & 0xFFFFFFFF:x}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_umov_imm(ud: int, imm32: int) -> EncodedInsn:
    _check_ureg(ud, allow_urz=False, name="URd")
    lo = 0x882 | (PT << 12) | (ud << 16) | ((imm32 & 0xFFFFFFFF) << 32)
    hi_base = 0x00000000
    return EncodedInsn(
        mnemonic=f"UMOV UR{ud}, 0x{imm32 & 0xFFFFFFFF:x}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        writes_ur=(ud,),
    )


def insn_ldc(
    rd: int, cbank_off: int, *, width: MemWidth = MemWidth.B32, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """LDC / LDC.64 Rd, c[0x0][cbank_off]."""
    if width == MemWidth.B32:
        nregs, size_bits, suffix = 1, 0x0800, ""
    elif width == MemWidth.B64:
        nregs, size_bits, suffix = 2, 0x0A00, ".64"
    else:
        raise ValueError(f"Unsupported LDC width: {width}")
    _check_reg(rd, allow_rz=False, align=nregs, count=nregs, name="Rd")
    if (cbank_off & (width.value - 1)) != 0 or not (0 <= cbank_off <= 0xFFF):
        raise ValueError(f"Invalid LDC cbank offset 0x{cbank_off:x} for width {width.value}")
    gp = guard_pred(pred, neg)
    lo = 0xB82 | (gp << 12) | (rd << 16) | (RZ << 24) | ((cbank_off << 6) << 32)
    hi_base = size_bits
    return EncodedInsn(
        mnemonic=f"LDC{suffix} R{rd}, c[0x0][0x{cbank_off:x}]",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.VAR_MEM_LD,
        writes_r=_reg_tuple(rd, nregs),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_ldcu(ud: int, cbank_off: int, *, width: MemWidth = MemWidth.B32) -> EncodedInsn:
    """LDCU / LDCU.64 / LDCU.128 URd, c[0x0][cbank_off]."""
    if width == MemWidth.B32:
        nregs, size_bits, suffix = 1, 0x08000800, ""
    elif width == MemWidth.B64:
        nregs, size_bits, suffix = 2, 0x08000A00, ".64"
    elif width == MemWidth.B128:
        nregs, size_bits, suffix = 4, 0x08000C00, ".128"
    else:
        raise ValueError(f"Unsupported LDCU width: {width}")
    _check_ureg(ud, allow_urz=False, align=nregs, count=nregs, name="URd")
    if (cbank_off & (width.value - 1)) != 0 or not (0 <= cbank_off <= 0xFFF):
        raise ValueError(f"Invalid LDCU cbank offset 0x{cbank_off:x} for width {width.value}")
    lo = 0x7AC | (PT << 12) | (ud << 16) | (RZ << 24) | ((cbank_off << 5) << 32)
    hi_base = size_bits
    return EncodedInsn(
        mnemonic=f"LDCU{suffix} UR{ud}, c[0x0][0x{cbank_off:x}]",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.VAR_MEM_LD,
        writes_ur=_ureg_tuple(ud, nregs),
    )


def insn_iadd_reg(
    rd: int,
    ra: int,
    rb: int,
    *,
    neg_b: bool = False,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    gp = guard_pred(pred, neg)
    lo = 0x235 | (gp << 12) | (rd << 16) | (ra << 24) | (rb << 32) | ((1 if neg_b else 0) << 63)
    hi_base = 0x078E0000
    b_s = f"-R{rb}" if neg_b else f"R{rb}"
    return EncodedInsn(
        mnemonic=f"IADD R{rd}, R{ra}, {b_s}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_iadd_imm(rd: int, ra: int, imm32: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    gp = guard_pred(pred, neg)
    lo = 0x835 | (gp << 12) | (rd << 16) | (ra << 24) | ((imm32 & 0xFFFFFFFF) << 32)
    hi_base = 0x078E0000
    return EncodedInsn(
        mnemonic=f"IADD R{rd}, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_r=_reg_tuple(ra, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_iadd64_imm(rd: int, ra: int, imm32: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    """64-bit pointer/integer add: Rd:Rd+1 = Ra:Ra+1 + sign/zero-ext(imm32)."""
    _check_reg(rd, allow_rz=False, align=2, count=2, name="Rd")
    _check_reg(ra, allow_rz=False, align=2, count=2, name="Ra")
    gp = guard_pred(pred, neg)
    lo = 0x835 | (gp << 12) | (rd << 16) | (ra << 24) | ((imm32 & 0xFFFFFFFF) << 32)
    hi_base = 0x078E0200
    return EncodedInsn(
        mnemonic=f"IADD.64 R{rd}, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_r=_reg_tuple(ra, 2),
        writes_r=_reg_tuple(rd, 2),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_imad_reg(
    rd: int, ra: int, rb: int, rc: int = RZ, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    _check_reg(rc, allow_rz=True, name="Rc")
    gp = guard_pred(pred, neg)
    lo = 0x224 | (gp << 12) | (rd << 16) | (ra << 24) | (rb << 32)
    hi_base = 0x078E0200 | (rc & 0xFF)
    return EncodedInsn(
        mnemonic=f"IMAD R{rd}, R{ra}, R{rb}, R{rc}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1) + _reg_tuple(rc, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_imad_imm(
    rd: int, ra: int, imm32: int, rc: int = RZ, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rc, allow_rz=True, name="Rc")
    gp = guard_pred(pred, neg)
    lo = 0x824 | (gp << 12) | (rd << 16) | (ra << 24) | ((imm32 & 0xFFFFFFFF) << 32)
    hi_base = 0x078E0200 | (rc & 0xFF)
    return EncodedInsn(
        mnemonic=f"IMAD R{rd}, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}, R{rc}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rc, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_imad_wide_u32_reg(
    rd: int, ra: int, rb: int, rc64: int = RZ, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """64-bit unsigned wide multiply-add: Rd:Rd+1 = u64(Ra) * u64(Rb) + Rc:Rc+1."""
    _check_reg(rd, allow_rz=False, align=2, count=2, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    if rc64 != RZ:
        _check_reg(rc64, allow_rz=False, align=2, count=2, name="Rc64")
    gp = guard_pred(pred, neg)
    lo = 0x225 | (gp << 12) | (rd << 16) | (ra << 24) | (rb << 32)
    hi_base = 0x078E0000 | (rc64 & 0xFF)
    return EncodedInsn(
        mnemonic=f"IMAD.WIDE.U32 R{rd}, R{ra}, R{rb}, R{rc64}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1) + _reg_tuple(rc64, 2),
        writes_r=_reg_tuple(rd, 2),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_imad_wide_u32_imm(
    rd: int, ra: int, imm32: int, rc64: int = RZ, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """64-bit unsigned wide multiply-add with imm32: Rd:Rd+1 = u64(Ra) * u64(imm32) + Rc:Rc+1."""
    _check_reg(rd, allow_rz=False, align=2, count=2, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    if rc64 != RZ:
        _check_reg(rc64, allow_rz=False, align=2, count=2, name="Rc64")
    gp = guard_pred(pred, neg)
    lo = 0x825 | (gp << 12) | (rd << 16) | (ra << 24) | ((imm32 & 0xFFFFFFFF) << 32)
    hi_base = 0x078E0000 | (rc64 & 0xFF)
    return EncodedInsn(
        mnemonic=f"IMAD.WIDE.U32 R{rd}, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}, R{rc64}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rc64, 2),
        writes_r=_reg_tuple(rd, 2),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_shf_r_u32(
    rd: int, rs: int, shift: int, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """Unsigned logical right shift: SHF.R.U32.HI Rd, RZ, shift, Rs."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(rs, allow_rz=True, name="Rs")
    if not (0 <= shift <= 31):
        raise ValueError(f"shift must be 0..31, got {shift}")
    gp = guard_pred(pred, neg)
    lo = 0x819 | (gp << 12) | (rd << 16) | (RZ << 24) | (shift << 32)
    hi_base = 0x00011600 | (rs & 0xFF)
    return EncodedInsn(
        mnemonic=f"SHF.R.U32.HI R{rd}, RZ, 0x{shift:x}, R{rs}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_r=_reg_tuple(rs, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_lop3_and_imm(
    rd: int, ra: int, mask32: int, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """Bitwise AND with 32-bit immediate via LOP3.LUT (truth table 0xC0 = A & B)."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    gp = guard_pred(pred, neg)
    lo = 0x812 | (gp << 12) | (rd << 16) | (ra << 24) | ((mask32 & 0xFFFFFFFF) << 32)
    hi_base = 0x078EC0FF
    return EncodedInsn(
        mnemonic=f"LOP3.LUT R{rd}, R{ra}, 0x{mask32 & 0xFFFFFFFF:x}, RZ, 0xc0",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_r=_reg_tuple(ra, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_ulea(ud: int, ua: int, ub: int, shift: int) -> EncodedInsn:
    """Uniform LEA: ULEA URd, URa, URb, shift -> (URa << shift) + URb."""
    _check_ureg(ud, allow_urz=False, name="URd")
    _check_ureg(ua, allow_urz=True, name="URa")
    _check_ureg(ub, allow_urz=True, name="URb")
    if not (0 <= shift <= 31):
        raise ValueError(f"ULEA shift must be 0..31, got {shift}")
    lo = 0x291 | (PT << 12) | (ud << 16) | (ua << 24) | (ub << 32)
    hi_base = 0x0F8E00FF | ((shift & 0x1F) << 11)
    return EncodedInsn(
        mnemonic=f"ULEA UR{ud}, UR{ua}, UR{ub}, 0x{shift:x}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_ur=_ureg_tuple(ua, 1) + _ureg_tuple(ub, 1),
        writes_ur=(ud,),
    )


def insn_lea_ur(
    rd: int, ra: int, ub: int, shift: int, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """LEA Rd, Ra, URb, shift -> (Ra << shift) + URb (used for SM120 shared addr)."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_ureg(ub, allow_urz=True, name="URb")
    if not (0 <= shift <= 31):
        raise ValueError(f"LEA shift must be 0..31, got {shift}")
    gp = guard_pred(pred, neg)
    lo = 0xC11 | (gp << 12) | (rd << 16) | (ra << 24) | (ub << 32)
    hi_base = 0x0F8E00FF | ((shift & 0x1F) << 11)
    return EncodedInsn(
        mnemonic=f"LEA R{rd}, R{ra}, UR{ub}, 0x{shift:x}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1),
        reads_ur=_ureg_tuple(ub, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_isetp_u32_reg(
    pd: int, cmp_op: CmpOp, ra: int, rb: int, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """ISETP.<cmp>.U32.AND Pd, PT, Ra, Rb, PT."""
    _check_pred_dst(pd)
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    gp = guard_pred(pred, neg)
    lo = 0x20C | (gp << 12) | (ra << 24) | (rb << 32)
    hi_base = 0x03F00070 | ((pd & 0x7) << 17) | ((int(cmp_op) & 0x7) << 12)
    return EncodedInsn(
        mnemonic=f"ISETP.{cmp_op.name}.U32.AND P{pd}, PT, R{ra}, R{rb}, PT",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1),
        writes_p=(pd,) if pd != PT else (),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_isetp_u32_imm(
    pd: int, cmp_op: CmpOp, ra: int, imm32: int, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """ISETP.<cmp>.U32.AND Pd, PT, Ra, imm32, PT."""
    _check_pred_dst(pd)
    _check_reg(ra, allow_rz=True, name="Ra")
    gp = guard_pred(pred, neg)
    lo = 0x80C | (gp << 12) | (ra << 24) | ((imm32 & 0xFFFFFFFF) << 32)
    hi_base = 0x03F00070 | ((pd & 0x7) << 17) | ((int(cmp_op) & 0x7) << 12)
    return EncodedInsn(
        mnemonic=f"ISETP.{cmp_op.name}.U32.AND P{pd}, PT, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}, PT",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1),
        writes_p=(pd,) if pd != PT else (),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_fsetp_geu_abs_imm(pd: int, ra: int, imm32_bits: int) -> EncodedInsn:
    """FSETP.GEU.AND Pd, PT, |Ra|, imm_f32, PT (for MUFU.RSQ subnormal guard)."""
    _check_pred_dst(pd)
    _check_reg(ra, allow_rz=True, name="Ra")
    lo = 0x80B | (PT << 12) | (ra << 24) | ((imm32_bits & 0xFFFFFFFF) << 32)
    hi_base = 0x03F0E200 | ((pd & 0x7) << 17)
    return EncodedInsn(
        mnemonic=f"FSETP.GEU.AND P{pd}, PT, |R{ra}|, 0x{imm32_bits:08x}, PT",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1),
        writes_p=(pd,) if pd != PT else (),
    )


def insn_prmt_imm(
    rd: int, ra: int, sel16: int, rc: int = RZ, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """PRMT Rd, Ra, sel16, Rc (0x1044 = low BF16->FP32, 0x3244 = high BF16->FP32)."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rc, allow_rz=True, name="Rc")
    gp = guard_pred(pred, neg)
    lo = 0x816 | (gp << 12) | (rd << 16) | (ra << 24) | ((sel16 & 0xFFFF) << 32)
    hi_base = rc & 0xFF
    return EncodedInsn(
        mnemonic=f"PRMT R{rd}, R{ra}, 0x{sel16:04x}, R{rc}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rc, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_fadd(
    rd: int,
    ra: int,
    rb: int,
    *,
    neg_b: bool = False,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    gp = guard_pred(pred, neg)
    lo = 0x221 | (gp << 12) | (rd << 16) | (ra << 24) | (rb << 32) | ((1 if neg_b else 0) << 63)
    hi_base = 0x00000000
    b_s = f"-R{rb}" if neg_b else f"R{rb}"
    return EncodedInsn(
        mnemonic=f"FADD R{rd}, R{ra}, {b_s}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_fmul(rd: int, ra: int, rb: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    gp = guard_pred(pred, neg)
    lo = 0x220 | (gp << 12) | (rd << 16) | (ra << 24) | (rb << 32)
    hi_base = 0x00400000
    return EncodedInsn(
        mnemonic=f"FMUL R{rd}, R{ra}, R{rb}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_fmul_imm(
    rd: int, ra: int, imm32_bits: int, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    gp = guard_pred(pred, neg)
    lo = 0x820 | (gp << 12) | (rd << 16) | (ra << 24) | ((imm32_bits & 0xFFFFFFFF) << 32)
    hi_base = 0x00400000
    return EncodedInsn(
        mnemonic=f"FMUL R{rd}, R{ra}, 0x{imm32_bits:08x}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_ffma(
    rd: int, ra: int, rb: int, rc: int, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """FP32 fused multiply-add: Rd = Ra * Rb + Rc."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    _check_reg(rc, allow_rz=True, name="Rc")
    gp = guard_pred(pred, neg)
    lo = 0x223 | (gp << 12) | (rd << 16) | (ra << 24) | (rb << 32)
    hi_base = rc & 0xFF
    return EncodedInsn(
        mnemonic=f"FFMA R{rd}, R{ra}, R{rb}, R{rc}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1) + _reg_tuple(rc, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_mufu_rsq(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    """MUFU.RSQ Rd, Rs -> approx 1/sqrt(Rs)."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(rs, allow_rz=True, name="Rs")
    gp = guard_pred(pred, neg)
    lo = 0x308 | (gp << 12) | (rd << 16) | (rs << 32)
    hi_base = 0x00001400
    return EncodedInsn(
        mnemonic=f"MUFU.RSQ R{rd}, R{rs}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.VAR_SPECIAL,
        reads_r=_reg_tuple(rs, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_f2fp_bf16_pack(
    rd: int, r_hi: int, r_lo: int, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """F2FP.BF16.F32.PACK_AB Rd, r_hi, r_lo -> low16=bf16(r_lo), high16=bf16(r_hi)."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(r_hi, allow_rz=True, name="Rhi")
    _check_reg(r_lo, allow_rz=True, name="Rlo")
    gp = guard_pred(pred, neg)
    lo = 0x23E | (gp << 12) | (rd << 16) | (r_hi << 24) | (r_lo << 32)
    hi_base = 0x000010FF
    return EncodedInsn(
        mnemonic=f"F2FP.BF16.F32.PACK_AB R{rd}, R{r_hi}, R{r_lo}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(r_hi, 1) + _reg_tuple(r_lo, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_shfl_bfly(
    rd: int, rs: int, lane_mask: int, clamp: int = 0x1F, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """SHFL.BFLY PT, Rd, Rs, lane_mask, clamp."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(rs, allow_rz=True, name="Rs")
    if not (0 <= lane_mask <= 31) or not (0 <= clamp <= 31):
        raise ValueError(f"Invalid SHFL params lane_mask={lane_mask}, clamp={clamp}")
    gp = guard_pred(pred, neg)
    imm_word = ((0x0C00 | (lane_mask << 5)) << 16) | (clamp << 8)
    lo = 0xF89 | (gp << 12) | (rd << 16) | (rs << 24) | (imm_word << 32)
    hi_base = 0x000E0000
    return EncodedInsn(
        mnemonic=f"SHFL.BFLY PT, R{rd}, R{rs}, 0x{lane_mask:x}, 0x{clamp:x}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.VAR_SPECIAL,
        reads_r=_reg_tuple(rs, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_bar_sync(barrier_id: int = 0) -> EncodedInsn:
    if barrier_id != 0:
        raise ValueError(f"Only barrier_id=0 is currently encoded, got {barrier_id}")
    return EncodedInsn(
        mnemonic="BAR.SYNC.DEFER_BLOCKING 0x0",
        lo=0x0000000000007B1D,
        hi_base=0x00010000,
        latency_class=LatencyClass.BARRIER,
        is_bar_sync=True,
        sched=SchedCtrl(stall=6),
    )


def insn_ldg_e(
    rd: int,
    r_addr64: int,
    u_desc64: int,
    *,
    width: MemWidth = MemWidth.B128,
    offset: int = 0,
    strong_sys: bool = False,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """LDG.E[.<width>][.STRONG.SYS] Rd, desc[UR_desc][R_addr.64 + offset]."""
    _check_reg(r_addr64, allow_rz=False, align=2, count=2, name="R_addr")
    _check_ureg(u_desc64, allow_urz=False, align=2, count=2, name="UR_desc")
    if width == MemWidth.U8:
        nregs, hi_w, suffix = 1, 0x0C1E1100, ".U8"
    elif width == MemWidth.U16:
        nregs, hi_w, suffix = 1, 0x0C1E1500, ".U16"
    elif width == MemWidth.B32:
        nregs, hi_w, suffix = 1, 0x0C1E1900, ""
    elif width == MemWidth.B64:
        nregs, hi_w, suffix = 2, 0x0C1E1B00, ".64"
    elif width == MemWidth.B128:
        nregs, hi_w, suffix = 4, 0x0C1E1D00, ".128"
    else:
        raise ValueError(f"Unsupported LDG width: {width}")
    _check_reg(rd, allow_rz=False, align=nregs, count=nregs, name="Rd")
    if not (-(1 << 23) <= offset < (1 << 23)):
        raise ValueError(f"LDG offset out of 24-bit signed range: {offset}")
    if strong_sys:
        hi_w |= 0x00014000
    gp = guard_pred(pred, neg)
    imm24 = offset & 0xFFFFFF
    lo = 0x981 | (gp << 12) | (rd << 16) | (r_addr64 << 24) | ((u_desc64 & 0xFF) << 32) | (imm24 << 40)
    scope_s = ".STRONG.SYS" if strong_sys else ""
    off_s = f"+0x{offset:x}" if offset else ""
    return EncodedInsn(
        mnemonic=f"LDG.E{suffix}{scope_s} R{rd}, desc[UR{u_desc64}][R{r_addr64}.64{off_s}]",
        lo=lo,
        hi_base=hi_w,
        latency_class=LatencyClass.VAR_MEM_LD,
        reads_r=_reg_tuple(r_addr64, 2),
        reads_ur=_ureg_tuple(u_desc64, 2),
        writes_r=_reg_tuple(rd, nregs),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_stg_e(
    r_addr64: int,
    r_val: int,
    u_desc64: int,
    *,
    width: MemWidth = MemWidth.B128,
    offset: int = 0,
    strong_sys: bool = False,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """STG.E[.<width>][.STRONG.SYS] desc[UR_desc][R_addr.64 + offset], R_val."""
    _check_reg(r_addr64, allow_rz=False, align=2, count=2, name="R_addr")
    _check_ureg(u_desc64, allow_urz=False, align=2, count=2, name="UR_desc")
    if width == MemWidth.U8:
        nregs, hi_w, suffix = 1, 0x0C101100, ".U8"
    elif width == MemWidth.U16:
        nregs, hi_w, suffix = 1, 0x0C101500, ".U16"
    elif width == MemWidth.B32:
        nregs, hi_w, suffix = 1, 0x0C101900, ""
    elif width == MemWidth.B64:
        nregs, hi_w, suffix = 2, 0x0C101B00, ".64"
    elif width == MemWidth.B128:
        nregs, hi_w, suffix = 4, 0x0C101D00, ".128"
    else:
        raise ValueError(f"Unsupported STG width: {width}")
    _check_reg(r_val, allow_rz=False, align=nregs, count=nregs, name="R_val")
    if not (-(1 << 23) <= offset < (1 << 23)):
        raise ValueError(f"STG offset out of 24-bit signed range: {offset}")
    if strong_sys:
        hi_w |= 0x00014000
    gp = guard_pred(pred, neg)
    imm24 = offset & 0xFFFFFF
    lo = 0x986 | (gp << 12) | (r_addr64 << 24) | ((r_val & 0xFF) << 32) | (imm24 << 40)
    hi_base = hi_w | (u_desc64 & 0xFF)
    scope_s = ".STRONG.SYS" if strong_sys else ""
    off_s = f"+0x{offset:x}" if offset else ""
    return EncodedInsn(
        mnemonic=f"STG.E{suffix}{scope_s} desc[UR{u_desc64}][R{r_addr64}.64{off_s}], R{r_val}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.VAR_MEM_ST,
        reads_r=_reg_tuple(r_addr64, 2) + _reg_tuple(r_val, nregs),
        reads_ur=_ureg_tuple(u_desc64, 2),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_sts_reg(
    r_addr: int,
    r_val: int,
    *,
    width: MemWidth = MemWidth.B32,
    offset: int = 0,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """STS / STS.64 / STS.128 [R_addr + offset], R_val."""
    _check_reg(r_addr, allow_rz=False, name="R_addr")
    if width == MemWidth.B32:
        nregs, hi_w, suffix = 1, 0x00000800, ""
    elif width == MemWidth.B64:
        nregs, hi_w, suffix = 2, 0x00000A00, ".64"
    elif width == MemWidth.B128:
        nregs, hi_w, suffix = 4, 0x00000C00, ".128"
    else:
        raise ValueError(f"Unsupported STS width: {width}")
    _check_reg(r_val, allow_rz=(nregs == 1), align=nregs, count=nregs, name="R_val")
    if not (-(1 << 23) <= offset < (1 << 23)):
        raise ValueError(f"STS offset out of 24-bit signed range: {offset}")
    gp = guard_pred(pred, neg)
    imm24 = offset & 0xFFFFFF
    lo = 0x388 | (gp << 12) | (r_addr << 24) | (r_val << 32) | (imm24 << 40)
    off_s = f"+0x{offset:x}" if offset else ""
    return EncodedInsn(
        mnemonic=f"STS{suffix} [R{r_addr}{off_s}], R{r_val}",
        lo=lo,
        hi_base=hi_w,
        latency_class=LatencyClass.VAR_MEM_ST,
        reads_r=_reg_tuple(r_addr, 1) + _reg_tuple(r_val, nregs),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_lds_reg(
    rd: int,
    r_addr: int,
    *,
    width: MemWidth = MemWidth.B32,
    offset: int = 0,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """LDS / LDS.64 / LDS.128 Rd, [R_addr + offset]."""
    _check_reg(r_addr, allow_rz=False, name="R_addr")
    if width == MemWidth.B32:
        nregs, hi_w, suffix = 1, 0x00000800, ""
    elif width == MemWidth.B64:
        nregs, hi_w, suffix = 2, 0x00000A00, ".64"
    elif width == MemWidth.B128:
        nregs, hi_w, suffix = 4, 0x00000C00, ".128"
    else:
        raise ValueError(f"Unsupported LDS width: {width}")
    _check_reg(rd, allow_rz=False, align=nregs, count=nregs, name="Rd")
    if not (-(1 << 23) <= offset < (1 << 23)):
        raise ValueError(f"LDS offset out of 24-bit signed range: {offset}")
    gp = guard_pred(pred, neg)
    imm24 = offset & 0xFFFFFF
    lo = 0x984 | (gp << 12) | (rd << 16) | (r_addr << 24) | (imm24 << 40)
    off_s = f"+0x{offset:x}" if offset else ""
    return EncodedInsn(
        mnemonic=f"LDS{suffix} R{rd}, [R{r_addr}{off_s}]",
        lo=lo,
        hi_base=hi_w,
        latency_class=LatencyClass.VAR_MEM_LD,
        reads_r=_reg_tuple(r_addr, 1),
        writes_r=_reg_tuple(rd, nregs),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_lds_reg_ur(
    rd: int,
    r_addr: int,
    u_addr: int,
    *,
    width: MemWidth = MemWidth.B128,
    offset: int = 0,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """LDS / LDS.64 / LDS.128 Rd, [R_addr + UR_addr + offset]."""
    _check_reg(r_addr, allow_rz=True, name="R_addr")
    _check_ureg(u_addr, allow_urz=False, name="UR_addr")
    if width == MemWidth.B32:
        nregs, hi_w, suffix = 1, 0x08000800, ""
    elif width == MemWidth.B64:
        nregs, hi_w, suffix = 2, 0x08000A00, ".64"
    elif width == MemWidth.B128:
        nregs, hi_w, suffix = 4, 0x08000C00, ".128"
    else:
        raise ValueError(f"Unsupported LDS width: {width}")
    _check_reg(rd, allow_rz=False, align=nregs, count=nregs, name="Rd")
    if not (-(1 << 23) <= offset < (1 << 23)):
        raise ValueError(f"LDS offset out of 24-bit signed range: {offset}")
    gp = guard_pred(pred, neg)
    imm24 = offset & 0xFFFFFF
    lo = (
        0x984
        | (gp << 12)
        | (rd << 16)
        | (r_addr << 24)
        | ((u_addr & 0xFF) << 32)
        | (imm24 << 40)
    )
    off_s = f"+0x{offset:x}" if offset else ""
    return EncodedInsn(
        mnemonic=f"LDS{suffix} R{rd}, [R{r_addr}+UR{u_addr}{off_s}]",
        lo=lo,
        hi_base=hi_w,
        latency_class=LatencyClass.VAR_MEM_LD,
        reads_r=_reg_tuple(r_addr, 1),
        reads_ur=(u_addr,),
        writes_r=_reg_tuple(rd, nregs),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


# ---- Additional Tier-1 SM120 Instructions (Empirically Verified via ptxas/nvdisasm) ----


def insn_lop3_reg(
    rd: int,
    ra: int,
    rb: int,
    rc: int,
    lut: int,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """LOP3.LUT Rd, Ra, Rb, Rc, lut, !PT (3-input bitwise LUT)."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    _check_reg(rc, allow_rz=True, name="Rc")
    gp = guard_pred(pred, neg)
    lo = 0x212 | (gp << 12) | (rd << 16) | (ra << 24) | (rb << 32)
    hi_base = 0x078E0000 | ((lut & 0xFF) << 8) | (rc & 0xFF)
    return EncodedInsn(
        mnemonic=f"LOP3.LUT R{rd}, R{ra}, R{rb}, R{rc}, 0x{lut & 0xff:02x}, !PT",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1) + _reg_tuple(rc, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_lop3_imm(
    rd: int,
    ra: int,
    imm32: int,
    rc: int,
    lut: int,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """LOP3.LUT Rd, Ra, imm32, Rc, lut, !PT."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rc, allow_rz=True, name="Rc")
    gp = guard_pred(pred, neg)
    lo = 0x812 | (gp << 12) | (rd << 16) | (ra << 24) | ((imm32 & 0xFFFFFFFF) << 32)
    hi_base = 0x078E0000 | ((lut & 0xFF) << 8) | (rc & 0xFF)
    return EncodedInsn(
        mnemonic=f"LOP3.LUT R{rd}, R{ra}, 0x{imm32 & 0xffffffff:x}, R{rc}, 0x{lut & 0xff:02x}, !PT",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_SHORT,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rc, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_fmnmx(
    rd: int,
    ra: int,
    rb: int,
    *,
    is_max: bool = True,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """FMNMX Rd, Ra, Rb, !PT (max) / PT (min)."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    gp = guard_pred(pred, neg)
    lo = 0x209 | (gp << 12) | (rd << 16) | (ra << 24) | (rb << 32)
    hi_base = 0x07800000 if is_max else 0x03800000
    return EncodedInsn(
        mnemonic=f"FMNMX R{rd}, R{ra}, R{rb}, {'!PT' if is_max else 'PT'}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_fsel(
    rd: int,
    ra: int,
    rb: int,
    pred_src: int,
    *,
    neg_p: bool = False,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """FSEL Rd, Ra, Rb, [!]Psel (returns Ra if [!]Psel else Rb)."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    ps = guard_pred(pred_src, neg_p)
    gp = guard_pred(pred, neg)
    lo = 0x208 | (gp << 12) | (rd << 16) | (ra << 24) | (rb << 32)
    hi_base = (ps & 0xF) << 23
    return EncodedInsn(
        mnemonic=f"FSEL R{rd}, R{ra}, R{rb}, {'!' if neg_p else ''}P{pred_src}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp) + _pred_reads(ps),
        pred_guard=gp,
    )


def insn_fsetp_reg(
    pd: int,
    cmp_op: CmpOp,
    ra: int,
    rb: int,
    *,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """FSETP.<cmp>.AND Pd, PT, Ra, Rb, PT."""
    _check_pred_dst(pd)
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(rb, allow_rz=True, name="Rb")
    gp = guard_pred(pred, neg)
    lo = 0x20B | (gp << 12) | (ra << 24) | (rb << 32)
    hi_base = 0x03F00000 | ((int(cmp_op) & 0x7) << 12) | ((pd & 0x7) << 17)
    return EncodedInsn(
        mnemonic=f"FSETP.{cmp_op.name}.AND P{pd}, PT, R{ra}, R{rb}, PT",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(rb, 1),
        writes_p=(pd,) if pd != PT else (),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def _insn_mufu(
    sub_name: str, hi_op: int, rd: int, rs: int, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(rs, allow_rz=True, name="Rs")
    gp = guard_pred(pred, neg)
    lo = 0x308 | (gp << 12) | (rd << 16) | (rs << 32)
    return EncodedInsn(
        mnemonic=f"MUFU.{sub_name} R{rd}, R{rs}",
        lo=lo,
        hi_base=hi_op,
        latency_class=LatencyClass.VAR_SPECIAL,
        reads_r=_reg_tuple(rs, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_mufu_ex2(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    """MUFU.EX2 Rd, Rs -> approx 2^Rs."""
    return _insn_mufu("EX2", 0x00000800, rd, rs, pred=pred, neg=neg)


def insn_mufu_rcp(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    """MUFU.RCP Rd, Rs -> approx 1/Rs."""
    return _insn_mufu("RCP", 0x00001000, rd, rs, pred=pred, neg=neg)


def insn_mufu_tanh(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    """MUFU.TANH Rd, Rs -> approx tanh(Rs) (native SM120 hardware SFU)."""
    return _insn_mufu("TANH", 0x00002400, rd, rs, pred=pred, neg=neg)


def insn_f2fp_f16_e2m1(rd: int, rb: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    """F2FP.F16.E2M1.UNPACK_B Rd, Rb -> unpacks low 2 E2M1 nibbles to FP16x2 in Rd."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(rb, allow_rz=True, name="Rb")
    gp = guard_pred(pred, neg)
    lo = 0x23E | (gp << 12) | (rd << 16) | (RZ << 24) | (rb << 32)
    hi_base = 0x020402FF
    return EncodedInsn(
        mnemonic=f"F2FP.F16.E2M1.UNPACK_B R{rd}, R{rb}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(rb, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_f2fp_f16_e4m3(
    rd: int, rb: int, *, hi_half: bool = False, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """F2FP.F16.E4M3.UNPACK_B Rd, Rb[.H1] -> unpacks 2 E4M3 FP8 bytes to FP16x2 in Rd."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(rb, allow_rz=True, name="Rb")
    gp = guard_pred(pred, neg)
    lo = 0x23E | (gp << 12) | (rd << 16) | (RZ << 24) | (rb << 32)
    hi_base = 0x030006FF if hi_half else 0x020006FF
    suf = ".H1" if hi_half else ""
    return EncodedInsn(
        mnemonic=f"F2FP.F16.E4M3.UNPACK_B R{rd}, R{rb}{suf}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(rb, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_hadd2_f32_cvt(
    rd: int, rb: int, *, hi_half: bool = False, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """HADD2.F32 Rd, -RZ, Rb.H0_H0 / .H1_H1 -> single-cycle FP16 half -> FP32."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(rb, allow_rz=True, name="Rb")
    gp = guard_pred(pred, neg)
    half_bits = (0x3 << 60) if hi_half else (0x2 << 60)
    lo = half_bits | 0x230 | (gp << 12) | (rd << 16) | (RZ << 24) | (rb << 32)
    hi_base = 0x00004100
    suf = ".H1_H1" if hi_half else ".H0_H0"
    return EncodedInsn(
        mnemonic=f"HADD2.F32 R{rd}, -RZ, R{rb}{suf}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.FIXED_FP,
        reads_r=_reg_tuple(rb, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_shfl_idx(
    rd: int,
    ra: int,
    r_lane: int,
    clamp: int = 0x1F,
    pred: int = PT,
    neg: bool = False,
) -> EncodedInsn:
    """SHFL.IDX PT, Rd, Ra, R_lane, clamp."""
    _check_reg(rd, allow_rz=False, name="Rd")
    _check_reg(ra, allow_rz=True, name="Ra")
    _check_reg(r_lane, allow_rz=True, name="R_lane")
    if not (0 <= clamp <= 31):
        raise ValueError(f"Invalid SHFL.IDX clamp={clamp}")
    gp = guard_pred(pred, neg)
    lo = 0x589 | (gp << 12) | (rd << 16) | (ra << 24) | (r_lane << 32) | ((clamp & 0x1F) << 40)
    hi_base = 0x000E0000
    return EncodedInsn(
        mnemonic=f"SHFL.IDX PT, R{rd}, R{ra}, R{r_lane}, 0x{clamp:x}",
        lo=lo,
        hi_base=hi_base,
        latency_class=LatencyClass.VAR_SPECIAL,
        reads_r=_reg_tuple(ra, 1) + _reg_tuple(r_lane, 1),
        writes_r=(rd,),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )


def insn_membar_sys(*, all_sys: bool = False) -> EncodedInsn:
    """MEMBAR.SC.SYS or MEMBAR.ALL.SYS (system-scope PCIe P2P ordering fence)."""
    return EncodedInsn(
        mnemonic="MEMBAR.ALL.SYS" if all_sys else "MEMBAR.SC.SYS",
        lo=0x0000000000007992,
        hi_base=0x0000B000 if all_sys else 0x00003000,
        latency_class=LatencyClass.BARRIER,
        sched=SchedCtrl(stall=6),
    )


def insn_cctl_ivall() -> EncodedInsn:
    """CCTL.IVALL (invalidate L1 data cache for system-scope P2P visibility)."""
    return EncodedInsn(
        mnemonic="CCTL.IVALL",
        lo=0x00000000FF00798F,
        hi_base=0x02000000,
        latency_class=LatencyClass.BARRIER,
        sched=SchedCtrl(stall=6),
    )


def insn_nanosleep(cycles: int = 32) -> EncodedInsn:
    """NANOSLEEP imm (low-power warp backoff for P2P spin-poll barriers)."""
    return EncodedInsn(
        mnemonic=f"NANOSLEEP 0x{cycles & 0xffffffff:x}",
        lo=0x795D | ((cycles & 0xFFFFFFFF) << 32),
        hi_base=0x03800000,
        latency_class=LatencyClass.CONTROL,
        sched=SchedCtrl(stall=5),
    )


def insn_lds_ur(
    rd: int, u_addr: int, *, width: MemWidth = MemWidth.B128, pred: int = PT, neg: bool = False
) -> EncodedInsn:
    """LDS / LDS.128 Rd, [UR_addr] (uniform base address shared load)."""
    _check_ureg(u_addr, allow_urz=False, name="UR_addr")
    if width == MemWidth.B32:
        nregs, hi_w, suffix = 1, 0x08000800, ""
    elif width == MemWidth.B128:
        nregs, hi_w, suffix = 4, 0x08000C00, ".128"
    else:
        raise ValueError(f"Unsupported LDS width: {width}")
    _check_reg(rd, allow_rz=False, align=nregs, count=nregs, name="Rd")
    gp = guard_pred(pred, neg)
    lo = 0x984 | (gp << 12) | (rd << 16) | (RZ << 24) | ((u_addr & 0xFF) << 32)
    return EncodedInsn(
        mnemonic=f"LDS{suffix} R{rd}, [UR{u_addr}]",
        lo=lo,
        hi_base=hi_w,
        latency_class=LatencyClass.VAR_MEM_LD,
        reads_ur=(u_addr,),
        writes_r=_reg_tuple(rd, nregs),
        reads_p=_pred_reads(gp),
        pred_guard=gp,
    )
