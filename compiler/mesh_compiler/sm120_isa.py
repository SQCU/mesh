# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Table-driven SM120 (Blackwell sm_120a) 128-bit literal SASS encoders."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

RZ = 255
URZ = 63
PT = 7

SM120_PARAM_CBANK_BASE = 0x380
SM120_DESC_CBANK_OFFSET = 0x358
SM120_RESERVED_SMEM_BYTES = 0x400
SCHED_CTRL_MASK = ((1 << 17) - 1) << 41


class SpecialReg(IntEnum):
    LANEID = 0x00
    TID_X = 0x21
    TID_Y = 0x22
    TID_Z = 0x23
    CTAID_X = 0x25
    CTAID_Y = 0x26
    CTAID_Z = 0x27
    CGA_CTA_ID = 0x88


class CmpOp(IntEnum):
    LT = 1
    EQ = 2
    LE = 3
    GT = 4
    NE = 5
    GE = 6


class MemWidth(IntEnum):
    U8 = 1
    U16 = 2
    B32 = 4
    B64 = 8
    B128 = 16


class LatencyClass(IntEnum):
    FIXED_SHORT = 0
    FIXED_FP = 1
    VAR_MEM_LD = 2
    VAR_SPECIAL = 3
    VAR_MEM_ST = 4
    BARRIER = 5
    CONTROL = 6


def guard_pred(pred: int = PT, negate: bool = False) -> int:
    if pred == PT:
        if negate:
            raise ValueError("Cannot negate PT guard predicate directly.")
        return PT
    if not (0 <= pred <= 6):
        raise ValueError(f"Predicate index must be 0..6 or PT(7), got {pred}")
    return (0x8 | pred) if negate else pred


def _chk_reg(r: int, *, zero: int, hi_max: int, allow_zero: bool = True, align: int = 1, count: int = 1, name: str = "R") -> int:
    if r == zero:
        if not allow_zero:
            raise ValueError(f"{name} cannot be zero register ({zero})")
        return zero
    if not (0 <= r <= hi_max) or (align > 1 and (r % align) != 0) or r + count - 1 > hi_max:
        raise ValueError(f"Invalid {name}{r} (align={align}, count={count}, max={hi_max})")
    return r


def _check_reg(r: int, *, allow_rz: bool = True, align: int = 1, count: int = 1, name: str = "R") -> int:
    return _chk_reg(r, zero=RZ, hi_max=254, allow_zero=allow_rz, align=align, count=count, name=name)


def _check_ureg(u: int, *, allow_urz: bool = True, align: int = 1, count: int = 1, name: str = "UR") -> int:
    return _chk_reg(u, zero=URZ, hi_max=62, allow_zero=allow_urz, align=align, count=count, name=name)


def _check_pred_dst(p: int) -> int:
    if p == PT or (0 <= p <= 6):
        return p
    raise ValueError(f"Predicate index must be 0..6 or PT(7), got {p}")


def _rtup(base: int, count: int, zero: int = RZ) -> tuple[int, ...]:
    return () if base == zero else tuple(base + i for i in range(count))


def _pred_reads(pred: int) -> tuple[int, ...]:
    return () if pred == PT else (pred & 0x7,)


def _check_off24(offset: int, op: str) -> int:
    if not (-(1 << 23) <= offset < (1 << 23)):
        raise ValueError(f"{op} offset out of 24-bit signed range: {offset}")
    return offset & 0xFFFFFF


@dataclass(frozen=True)
class SchedCtrl:
    """SM120 17-bit scheduling control word packed into high64[41:57]."""

    stall: int = 1
    yield_hint: bool = False
    wr_bar: int = 7
    rd_bar: int = 7
    wait_mask: int = 0

    def encode(self) -> int:
        if not (0 <= self.stall <= 15) or self.wr_bar not in (0, 1, 2, 3, 4, 5, 7) or self.rd_bar not in (0, 1, 2, 3, 4, 5, 7) or not (0 <= self.wait_mask <= 0x3F):
            raise ValueError(f"Invalid SchedCtrl: {self!r}")
        eff_yield = self.yield_hint or (self.stall == 0) or (self.stall >= 12)
        return ((self.stall & 0xF) << 41) | ((0 if eff_yield else 1) << 45) | ((self.wr_bar & 0x7) << 46) | ((self.rd_bar & 0x7) << 49) | ((self.wait_mask & 0x3F) << 52)

    @classmethod
    def decode(cls, high64: int) -> SchedCtrl:
        return cls((high64 >> 41) & 0xF, ((high64 >> 45) & 1) == 0, (high64 >> 46) & 0x7, (high64 >> 49) & 0x7, (high64 >> 52) & 0x3F)


@dataclass
class EncodedInsn:
    """Single SM120 128-bit SASS instruction plus hazard metadata."""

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
        return self.lo & 0xFFFFFFFFFFFFFFFF, ((self.hi_base & ~SCHED_CTRL_MASK) | self.sched.encode()) & 0xFFFFFFFFFFFFFFFF


_LDC_W = {MemWidth.B32: (1, 0x0800, ""), MemWidth.B64: (2, 0x0A00, ".64")}
_LDCU_W = {MemWidth.B32: (1, 0x08000800, ""), MemWidth.B64: (2, 0x08000A00, ".64"), MemWidth.B128: (4, 0x08000C00, ".128")}
_LDG_W = {MemWidth.U8: (1, 0x0C1E1100, ".U8"), MemWidth.U16: (1, 0x0C1E1500, ".U16"), MemWidth.B32: (1, 0x0C1E1900, ""), MemWidth.B64: (2, 0x0C1E1B00, ".64"), MemWidth.B128: (4, 0x0C1E1D00, ".128")}
_STG_W = {MemWidth.U8: (1, 0x0C101100, ".U8"), MemWidth.U16: (1, 0x0C101500, ".U16"), MemWidth.B32: (1, 0x0C101900, ""), MemWidth.B64: (2, 0x0C101B00, ".64"), MemWidth.B128: (4, 0x0C101D00, ".128")}
_SMEM_W = {MemWidth.B32: (1, 0x00000800, ""), MemWidth.B64: (2, 0x00000A00, ".64"), MemWidth.B128: (4, 0x00000C00, ".128")}
_SMEM_UR_W = {MemWidth.B32: (1, 0x08000800, ""), MemWidth.B64: (2, 0x08000A00, ".64"), MemWidth.B128: (4, 0x08000C00, ".128")}
_MUFU_HI = {"EX2": 0x00000800, "RCP": 0x00001000, "RSQ": 0x00001400, "TANH": 0x00002400}


def _wspec(tbl: dict[MemWidth, tuple[int, int, str]], width: MemWidth, op: str) -> tuple[int, int, str]:
    if width not in tbl:
        raise ValueError(f"Unsupported {op} width: {width}")
    return tbl[width]


def _r_insn(
    mnemonic: str, opcode: int, hi_base: int, lat: LatencyClass, *,
    rd: int | None = None, ra: int | None = None, rb_or_imm: int = 0,
    reads_r: tuple[int, ...] = (), writes_r: tuple[int, ...] = (),
    reads_ur: tuple[int, ...] = (), writes_ur: tuple[int, ...] = (),
    extra_reads_p: tuple[int, ...] = (), writes_p: tuple[int, ...] = (),
    lo_extra: int = 0, pred: int = PT, neg: bool = False,
) -> EncodedInsn:
    gp = guard_pred(pred, neg)
    lo = opcode | (gp << 12) | ((rd or 0) << 16) | ((ra or 0) << 24) | ((rb_or_imm & 0xFFFFFFFF) << 32) | lo_extra
    return EncodedInsn(mnemonic, lo, hi_base, lat, reads_r, writes_r, reads_ur, writes_ur, _pred_reads(gp) + extra_reads_p, writes_p, pred_guard=gp)


def _chk_rr(rd: int, *srcs: int) -> None:
    _check_reg(rd, allow_rz=False, name="Rd")
    for s in srcs:
        _check_reg(s, name="Rs")


# ---- Control Flow & Barriers ----

def insn_nop() -> EncodedInsn:
    return EncodedInsn("NOP", 0x0000000000007918, 0, LatencyClass.CONTROL, sched=SchedCtrl(stall=0, yield_hint=True))


def insn_exit(pred: int = PT, neg: bool = False) -> EncodedInsn:
    gp = guard_pred(pred, neg)
    return EncodedInsn("EXIT", 0x94D | (gp << 12), 0x03800000, LatencyClass.CONTROL, reads_p=_pred_reads(gp), is_exit=True, pred_guard=gp, sched=SchedCtrl(stall=5))


def encode_bra_words(delta_bytes: int, pred_code: int = PT) -> tuple[int, int]:
    if (delta_bytes & 0xF) != 0:
        raise ValueError(f"BRA delta must be 16-byte aligned, got {delta_bytes}")
    d = delta_bytes >> 2
    if not (-(1 << 55) <= d < (1 << 55)):
        raise ValueError(f"BRA displacement out of 56-bit signed range: {delta_bytes}")
    return (0x947 | ((pred_code & 0xF) << 12) | ((d & 0xFF) << 16) | (((d >> 8) & 0x3FFFFFFF) << 34)), (0x03800000 | ((d >> 38) & 0x3FFFF))


def insn_bra(target: str, pred: int = PT, neg: bool = False) -> EncodedInsn:
    gp = guard_pred(pred, neg)
    lo, hi = encode_bra_words(0, gp)
    return EncodedInsn(f"BRA {target}", lo, hi, LatencyClass.CONTROL, reads_p=_pred_reads(gp), branch_target=target, pred_guard=gp, sched=SchedCtrl(stall=5))


def insn_self_bra() -> EncodedInsn:
    lo, hi = encode_bra_words(-16, PT)
    return EncodedInsn("BRA .self", lo, hi, LatencyClass.CONTROL, sched=SchedCtrl(stall=0, yield_hint=True))


def encode_bssy_lo(delta_bytes: int, bar_reg: int = 0) -> int:
    if (delta_bytes & 0xF) != 0 or not (0 <= bar_reg <= 15) or not (-(1 << 31) <= delta_bytes < (1 << 31)):
        raise ValueError(f"Invalid BSSY delta={delta_bytes} bar_reg={bar_reg}")
    return 0x945 | (PT << 12) | ((bar_reg & 0xF) << 16) | ((delta_bytes & 0xFFFFFFFF) << 32)


def insn_bssy(target: str, bar_reg: int = 0) -> EncodedInsn:
    return EncodedInsn(f"BSSY.RECONVERGENT B{bar_reg}, {target}", encode_bssy_lo(0, bar_reg), 0x03800200, LatencyClass.CONTROL, branch_target=target, is_bssy=True, sched=SchedCtrl(stall=1))


def insn_bsync(bar_reg: int = 0) -> EncodedInsn:
    if not (0 <= bar_reg <= 15):
        raise ValueError(f"BSYNC bar_reg must be 0..15, got {bar_reg}")
    return EncodedInsn(f"BSYNC.RECONVERGENT B{bar_reg}", 0x941 | (PT << 12) | ((bar_reg & 0xF) << 16), 0x03800200, LatencyClass.BARRIER, is_bar_sync=True, sched=SchedCtrl(stall=5))


def insn_bar_sync(barrier_id: int = 0) -> EncodedInsn:
    if barrier_id != 0:
        raise ValueError(f"Only barrier_id=0 is encoded, got {barrier_id}")
    return EncodedInsn("BAR.SYNC.DEFER_BLOCKING 0x0", 0x0000000000007B1D, 0x00010000, LatencyClass.BARRIER, is_bar_sync=True, sched=SchedCtrl(stall=6))


def insn_membar_sys(*, all_sys: bool = False) -> EncodedInsn:
    return EncodedInsn("MEMBAR.ALL.SYS" if all_sys else "MEMBAR.SC.SYS", 0x0000000000007992, 0x0000B000 if all_sys else 0x00003000, LatencyClass.BARRIER, sched=SchedCtrl(stall=6))


def insn_cctl_ivall() -> EncodedInsn:
    return EncodedInsn("CCTL.IVALL", 0x00000000FF00798F, 0x02000000, LatencyClass.BARRIER, sched=SchedCtrl(stall=6))


def insn_nanosleep(cycles: int = 32) -> EncodedInsn:
    return EncodedInsn(f"NANOSLEEP 0x{cycles & 0xFFFFFFFF:x}", 0x795D | ((cycles & 0xFFFFFFFF) << 32), 0x03800000, LatencyClass.CONTROL, sched=SchedCtrl(stall=5))


# ---- Special Regs, Moves, Constants & ALU ----

def insn_s2r(rd: int, sr: SpecialReg, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False)
    return _r_insn(f"S2R R{rd}, {sr.name}", 0x919, (int(sr) & 0xFF) << 8, LatencyClass.VAR_SPECIAL, rd=rd, writes_r=(rd,), pred=pred, neg=neg)


def insn_s2ur(ud: int, sr: SpecialReg) -> EncodedInsn:
    _check_ureg(ud, allow_urz=False)
    return EncodedInsn(f"S2UR UR{ud}, {sr.name}", 0x9C3 | (PT << 12) | (ud << 16), (int(sr) & 0xFF) << 8, LatencyClass.VAR_SPECIAL, writes_ur=(ud,))


def insn_mov_reg(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, rs)
    return _r_insn(f"MOV R{rd}, R{rs}", 0x202, 0x00000F00, LatencyClass.FIXED_SHORT, rd=rd, rb_or_imm=rs, reads_r=_rtup(rs, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_mov_imm(rd: int, imm32: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False)
    return _r_insn(f"MOV R{rd}, 0x{imm32 & 0xFFFFFFFF:x}", 0x802, 0x00000F00, LatencyClass.FIXED_SHORT, rd=rd, rb_or_imm=imm32, writes_r=(rd,), pred=pred, neg=neg)


def insn_umov_imm(ud: int, imm32: int) -> EncodedInsn:
    _check_ureg(ud, allow_urz=False)
    return EncodedInsn(f"UMOV UR{ud}, 0x{imm32 & 0xFFFFFFFF:x}", 0x882 | (PT << 12) | (ud << 16) | ((imm32 & 0xFFFFFFFF) << 32), 0, LatencyClass.FIXED_SHORT, writes_ur=(ud,))


def insn_ldc(rd: int, cbank_off: int, *, width: MemWidth = MemWidth.B32, pred: int = PT, neg: bool = False) -> EncodedInsn:
    nregs, hi_w, suf = _wspec(_LDC_W, width, "LDC")
    _check_reg(rd, allow_rz=False, align=nregs, count=nregs)
    if (cbank_off & (width.value - 1)) != 0 or not (0 <= cbank_off <= 0xFFF):
        raise ValueError(f"Invalid LDC cbank offset 0x{cbank_off:x}")
    return _r_insn(f"LDC{suf} R{rd}, c[0x0][0x{cbank_off:x}]", 0xB82, hi_w, LatencyClass.VAR_MEM_LD, rd=rd, ra=RZ, rb_or_imm=cbank_off << 6, writes_r=_rtup(rd, nregs), pred=pred, neg=neg)


def insn_ldcu(ud: int, cbank_off: int, *, width: MemWidth = MemWidth.B32) -> EncodedInsn:
    nregs, hi_w, suf = _wspec(_LDCU_W, width, "LDCU")
    _check_ureg(ud, allow_urz=False, align=nregs, count=nregs)
    if (cbank_off & (width.value - 1)) != 0 or not (0 <= cbank_off <= 0xFFF):
        raise ValueError(f"Invalid LDCU cbank offset 0x{cbank_off:x}")
    return EncodedInsn(f"LDCU{suf} UR{ud}, c[0x0][0x{cbank_off:x}]", 0x7AC | (PT << 12) | (ud << 16) | (RZ << 24) | ((cbank_off << 5) << 32), hi_w, LatencyClass.VAR_MEM_LD, writes_ur=_rtup(ud, nregs, URZ))


def insn_iadd_reg(rd: int, ra: int, rb: int, *, neg_b: bool = False, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rb)
    return _r_insn(f"IADD R{rd}, R{ra}, {'-' if neg_b else ''}R{rb}", 0x235, 0x078E0000, LatencyClass.FIXED_SHORT, rd=rd, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1), writes_r=(rd,), lo_extra=(1 << 63) if neg_b else 0, pred=pred, neg=neg)


def insn_iadd_imm(rd: int, ra: int, imm32: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra)
    return _r_insn(f"IADD R{rd}, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}", 0x835, 0x078E0000, LatencyClass.FIXED_SHORT, rd=rd, ra=ra, rb_or_imm=imm32, reads_r=_rtup(ra, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_iadd64_imm(rd: int, ra: int, imm32: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, align=2, count=2)
    _check_reg(ra, allow_rz=False, align=2, count=2)
    return _r_insn(f"IADD.64 R{rd}, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}", 0x835, 0x078E0200, LatencyClass.FIXED_SHORT, rd=rd, ra=ra, rb_or_imm=imm32, reads_r=_rtup(ra, 2), writes_r=_rtup(rd, 2), pred=pred, neg=neg)


def insn_imad_reg(rd: int, ra: int, rb: int, rc: int = RZ, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rb, rc)
    return _r_insn(f"IMAD R{rd}, R{ra}, R{rb}, R{rc}", 0x224, 0x078E0200 | (rc & 0xFF), LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1) + _rtup(rc, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_imad_imm(rd: int, ra: int, imm32: int, rc: int = RZ, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rc)
    return _r_insn(f"IMAD R{rd}, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}, R{rc}", 0x824, 0x078E0200 | (rc & 0xFF), LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=imm32, reads_r=_rtup(ra, 1) + _rtup(rc, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_imad_wide_u32_reg(rd: int, ra: int, rb: int, rc64: int = RZ, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, align=2, count=2)
    _check_reg(ra)
    _check_reg(rb)
    if rc64 != RZ:
        _check_reg(rc64, allow_rz=False, align=2, count=2)
    return _r_insn(f"IMAD.WIDE.U32 R{rd}, R{ra}, R{rb}, R{rc64}", 0x225, 0x078E0000 | (rc64 & 0xFF), LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1) + _rtup(rc64, 2), writes_r=_rtup(rd, 2), pred=pred, neg=neg)


def insn_imad_wide_u32_imm(rd: int, ra: int, imm32: int, rc64: int = RZ, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(rd, allow_rz=False, align=2, count=2)
    _check_reg(ra)
    if rc64 != RZ:
        _check_reg(rc64, allow_rz=False, align=2, count=2)
    return _r_insn(f"IMAD.WIDE.U32 R{rd}, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}, R{rc64}", 0x825, 0x078E0000 | (rc64 & 0xFF), LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=imm32, reads_r=_rtup(ra, 1) + _rtup(rc64, 2), writes_r=_rtup(rd, 2), pred=pred, neg=neg)


def insn_shf_r_u32(rd: int, rs: int, shift: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, rs)
    if not (0 <= shift <= 31):
        raise ValueError(f"shift must be 0..31, got {shift}")
    return _r_insn(f"SHF.R.U32.HI R{rd}, RZ, 0x{shift:x}, R{rs}", 0x819, 0x00011600 | (rs & 0xFF), LatencyClass.FIXED_SHORT, rd=rd, ra=RZ, rb_or_imm=shift, reads_r=_rtup(rs, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_lop3_reg(rd: int, ra: int, rb: int, rc: int, lut: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rb, rc)
    return _r_insn(f"LOP3.LUT R{rd}, R{ra}, R{rb}, R{rc}, 0x{lut & 0xFF:02x}, !PT", 0x212, 0x078E0000 | ((lut & 0xFF) << 8) | (rc & 0xFF), LatencyClass.FIXED_SHORT, rd=rd, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1) + _rtup(rc, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_lop3_imm(rd: int, ra: int, imm32: int, rc: int, lut: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rc)
    return _r_insn(f"LOP3.LUT R{rd}, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}, R{rc}, 0x{lut & 0xFF:02x}, !PT", 0x812, 0x078E0000 | ((lut & 0xFF) << 8) | (rc & 0xFF), LatencyClass.FIXED_SHORT, rd=rd, ra=ra, rb_or_imm=imm32, reads_r=_rtup(ra, 1) + _rtup(rc, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_lop3_and_imm(rd: int, ra: int, mask32: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    return insn_lop3_imm(rd, ra, mask32, RZ, 0xC0, pred=pred, neg=neg)


def insn_ulea(ud: int, ua: int, ub: int, shift: int) -> EncodedInsn:
    _check_ureg(ud, allow_urz=False)
    _check_ureg(ua)
    _check_ureg(ub)
    if not (0 <= shift <= 31):
        raise ValueError(f"ULEA shift must be 0..31, got {shift}")
    return EncodedInsn(f"ULEA UR{ud}, UR{ua}, UR{ub}, 0x{shift:x}", 0x291 | (PT << 12) | (ud << 16) | (ua << 24) | (ub << 32), 0x0F8E00FF | ((shift & 0x1F) << 11), LatencyClass.FIXED_SHORT, reads_ur=_rtup(ua, 1, URZ) + _rtup(ub, 1, URZ), writes_ur=(ud,))


def insn_lea_ur(rd: int, ra: int, ub: int, shift: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra)
    _check_ureg(ub)
    if not (0 <= shift <= 31):
        raise ValueError(f"LEA shift must be 0..31, got {shift}")
    return _r_insn(f"LEA R{rd}, R{ra}, UR{ub}, 0x{shift:x}", 0xC11, 0x0F8E00FF | ((shift & 0x1F) << 11), LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=ub, reads_r=_rtup(ra, 1), reads_ur=_rtup(ub, 1, URZ), writes_r=(rd,), pred=pred, neg=neg)


def insn_isetp_u32_reg(pd: int, cmp_op: CmpOp, ra: int, rb: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_pred_dst(pd); _check_reg(ra); _check_reg(rb)
    return _r_insn(f"ISETP.{cmp_op.name}.U32.AND P{pd}, PT, R{ra}, R{rb}, PT", 0x20C, 0x03F00070 | ((pd & 0x7) << 17) | ((int(cmp_op) & 0x7) << 12), LatencyClass.FIXED_FP, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1), writes_p=(pd,) if pd != PT else (), pred=pred, neg=neg)


def insn_isetp_u32_imm(pd: int, cmp_op: CmpOp, ra: int, imm32: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_pred_dst(pd); _check_reg(ra)
    return _r_insn(f"ISETP.{cmp_op.name}.U32.AND P{pd}, PT, R{ra}, 0x{imm32 & 0xFFFFFFFF:x}, PT", 0x80C, 0x03F00070 | ((pd & 0x7) << 17) | ((int(cmp_op) & 0x7) << 12), LatencyClass.FIXED_FP, ra=ra, rb_or_imm=imm32, reads_r=_rtup(ra, 1), writes_p=(pd,) if pd != PT else (), pred=pred, neg=neg)


def insn_fsetp_geu_abs_imm(pd: int, ra: int, imm32_bits: int) -> EncodedInsn:
    _check_pred_dst(pd); _check_reg(ra)
    return _r_insn(f"FSETP.GEU.AND P{pd}, PT, |R{ra}|, 0x{imm32_bits:08x}, PT", 0x80B, 0x03F0E200 | ((pd & 0x7) << 17), LatencyClass.FIXED_FP, ra=ra, rb_or_imm=imm32_bits, reads_r=_rtup(ra, 1), writes_p=(pd,) if pd != PT else ())


def insn_fsetp_reg(pd: int, cmp_op: CmpOp, ra: int, rb: int, *, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_pred_dst(pd); _check_reg(ra); _check_reg(rb)
    return _r_insn(f"FSETP.{cmp_op.name}.AND P{pd}, PT, R{ra}, R{rb}, PT", 0x20B, 0x03F00000 | ((int(cmp_op) & 0x7) << 12) | ((pd & 0x7) << 17), LatencyClass.FIXED_FP, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1), writes_p=(pd,) if pd != PT else (), pred=pred, neg=neg)


def insn_prmt_imm(rd: int, ra: int, sel16: int, rc: int = RZ, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rc)
    return _r_insn(f"PRMT R{rd}, R{ra}, 0x{sel16:04x}, R{rc}", 0x816, rc & 0xFF, LatencyClass.FIXED_SHORT, rd=rd, ra=ra, rb_or_imm=sel16 & 0xFFFF, reads_r=_rtup(ra, 1) + _rtup(rc, 1), writes_r=(rd,), pred=pred, neg=neg)


# ---- FP32 / BF16 / FP8 / E2M1 / SFU / Warp Shuffle ----

def insn_fadd(rd: int, ra: int, rb: int, *, neg_b: bool = False, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rb)
    return _r_insn(f"FADD R{rd}, R{ra}, {'-' if neg_b else ''}R{rb}", 0x221, 0, LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1), writes_r=(rd,), lo_extra=(1 << 63) if neg_b else 0, pred=pred, neg=neg)


def insn_fmul(rd: int, ra: int, rb: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rb)
    return _r_insn(f"FMUL R{rd}, R{ra}, R{rb}", 0x220, 0x00400000, LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_fmul_imm(rd: int, ra: int, imm32_bits: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra)
    return _r_insn(f"FMUL R{rd}, R{ra}, 0x{imm32_bits:08x}", 0x820, 0x00400000, LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=imm32_bits, reads_r=_rtup(ra, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_ffma(rd: int, ra: int, rb: int, rc: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rb, rc)
    return _r_insn(f"FFMA R{rd}, R{ra}, R{rb}, R{rc}", 0x223, rc & 0xFF, LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1) + _rtup(rc, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_fmnmx(rd: int, ra: int, rb: int, *, is_max: bool = True, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rb)
    return _r_insn(f"FMNMX R{rd}, R{ra}, R{rb}, {'!PT' if is_max else 'PT'}", 0x209, 0x07800000 if is_max else 0x03800000, LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_fsel(rd: int, ra: int, rb: int, pred_src: int, *, neg_p: bool = False, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, rb)
    ps = guard_pred(pred_src, neg_p)
    return _r_insn(f"FSEL R{rd}, R{ra}, R{rb}, {'!' if neg_p else ''}P{pred_src}", 0x208, (ps & 0xF) << 23, LatencyClass.FIXED_FP, rd=rd, ra=ra, rb_or_imm=rb, reads_r=_rtup(ra, 1) + _rtup(rb, 1), writes_r=(rd,), extra_reads_p=_pred_reads(ps), pred=pred, neg=neg)


def _insn_mufu(sub: str, rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, rs)
    return _r_insn(f"MUFU.{sub} R{rd}, R{rs}", 0x308, _MUFU_HI[sub], LatencyClass.VAR_SPECIAL, rd=rd, rb_or_imm=rs, reads_r=_rtup(rs, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_mufu_rsq(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn: return _insn_mufu("RSQ", rd, rs, pred=pred, neg=neg)
def insn_mufu_ex2(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn: return _insn_mufu("EX2", rd, rs, pred=pred, neg=neg)
def insn_mufu_rcp(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn: return _insn_mufu("RCP", rd, rs, pred=pred, neg=neg)
def insn_mufu_tanh(rd: int, rs: int, pred: int = PT, neg: bool = False) -> EncodedInsn: return _insn_mufu("TANH", rd, rs, pred=pred, neg=neg)


def insn_f2fp_bf16_pack(rd: int, r_hi: int, r_lo: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, r_hi, r_lo)
    return _r_insn(f"F2FP.BF16.F32.PACK_AB R{rd}, R{r_hi}, R{r_lo}", 0x23E, 0x000010FF, LatencyClass.FIXED_FP, rd=rd, ra=r_hi, rb_or_imm=r_lo, reads_r=_rtup(r_hi, 1) + _rtup(r_lo, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_f2fp_f16_e2m1(rd: int, rb: int, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, rb)
    return _r_insn(f"F2FP.F16.E2M1.UNPACK_B R{rd}, R{rb}", 0x23E, 0x020402FF, LatencyClass.FIXED_FP, rd=rd, ra=RZ, rb_or_imm=rb, reads_r=_rtup(rb, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_f2fp_f16_e4m3(rd: int, rb: int, *, hi_half: bool = False, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, rb)
    return _r_insn(f"F2FP.F16.E4M3.UNPACK_B R{rd}, R{rb}{'.H1' if hi_half else ''}", 0x23E, 0x030006FF if hi_half else 0x020006FF, LatencyClass.FIXED_FP, rd=rd, ra=RZ, rb_or_imm=rb, reads_r=_rtup(rb, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_hadd2_f32_cvt(rd: int, rb: int, *, hi_half: bool = False, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, rb)
    return _r_insn(f"HADD2.F32 R{rd}, -RZ, R{rb}{'.H1_H1' if hi_half else '.H0_H0'}", 0x230, 0x00004100, LatencyClass.FIXED_FP, rd=rd, ra=RZ, rb_or_imm=rb, reads_r=_rtup(rb, 1), writes_r=(rd,), lo_extra=(0x3 if hi_half else 0x2) << 60, pred=pred, neg=neg)


def insn_shfl_bfly(rd: int, rs: int, lane_mask: int, clamp: int = 0x1F, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, rs)
    if not (0 <= lane_mask <= 31 and 0 <= clamp <= 31):
        raise ValueError(f"Invalid SHFL params lane_mask={lane_mask}, clamp={clamp}")
    return _r_insn(f"SHFL.BFLY PT, R{rd}, R{rs}, 0x{lane_mask:x}, 0x{clamp:x}", 0xF89, 0x000E0000, LatencyClass.VAR_SPECIAL, rd=rd, ra=rs, rb_or_imm=((0x0C00 | (lane_mask << 5)) << 16) | (clamp << 8), reads_r=_rtup(rs, 1), writes_r=(rd,), pred=pred, neg=neg)


def insn_shfl_idx(rd: int, ra: int, r_lane: int, clamp: int = 0x1F, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _chk_rr(rd, ra, r_lane)
    if not (0 <= clamp <= 31):
        raise ValueError(f"Invalid SHFL.IDX clamp={clamp}")
    return _r_insn(f"SHFL.IDX PT, R{rd}, R{ra}, R{r_lane}, 0x{clamp:x}", 0x589, 0x000E0000, LatencyClass.VAR_SPECIAL, rd=rd, ra=ra, rb_or_imm=r_lane, reads_r=_rtup(ra, 1) + _rtup(r_lane, 1), writes_r=(rd,), lo_extra=(clamp & 0x1F) << 40, pred=pred, neg=neg)


# ---- Global & Shared Memory Ops ----

def insn_ldg_e(rd: int, r_addr64: int, u_desc64: int, *, width: MemWidth = MemWidth.B128, offset: int = 0, strong_sys: bool = False, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(r_addr64, allow_rz=False, align=2, count=2); _check_ureg(u_desc64, allow_urz=False, align=2, count=2)
    nregs, hi_w, suf = _wspec(_LDG_W, width, "LDG")
    _check_reg(rd, allow_rz=False, align=nregs, count=nregs)
    imm24 = _check_off24(offset, "LDG")
    hi_w |= 0x00014000 if strong_sys else 0
    return _r_insn(f"LDG.E{suf}{'.STRONG.SYS' if strong_sys else ''} R{rd}, desc[UR{u_desc64}][R{r_addr64}.64{'+0x'+format(offset,'x') if offset else ''}]", 0x981, hi_w, LatencyClass.VAR_MEM_LD, rd=rd, ra=r_addr64, rb_or_imm=(u_desc64 & 0xFF) | (imm24 << 8), reads_r=_rtup(r_addr64, 2), reads_ur=_rtup(u_desc64, 2, URZ), writes_r=_rtup(rd, nregs), pred=pred, neg=neg)


def insn_stg_e(r_addr64: int, r_val: int, u_desc64: int, *, width: MemWidth = MemWidth.B128, offset: int = 0, strong_sys: bool = False, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(r_addr64, allow_rz=False, align=2, count=2); _check_ureg(u_desc64, allow_urz=False, align=2, count=2)
    nregs, hi_w, suf = _wspec(_STG_W, width, "STG")
    _check_reg(r_val, allow_rz=False, align=nregs, count=nregs)
    imm24 = _check_off24(offset, "STG")
    hi_w |= (0x00014000 if strong_sys else 0) | (u_desc64 & 0xFF)
    return _r_insn(f"STG.E{suf}{'.STRONG.SYS' if strong_sys else ''} desc[UR{u_desc64}][R{r_addr64}.64{'+0x'+format(offset,'x') if offset else ''}], R{r_val}", 0x986, hi_w, LatencyClass.VAR_MEM_ST, ra=r_addr64, rb_or_imm=(r_val & 0xFF) | (imm24 << 8), reads_r=_rtup(r_addr64, 2) + _rtup(r_val, nregs), reads_ur=_rtup(u_desc64, 2, URZ), pred=pred, neg=neg)


def insn_sts_reg(r_addr: int, r_val: int, *, width: MemWidth = MemWidth.B32, offset: int = 0, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(r_addr, allow_rz=False)
    nregs, hi_w, suf = _wspec(_SMEM_W, width, "STS")
    _check_reg(r_val, allow_rz=(nregs == 1), align=nregs, count=nregs)
    imm24 = _check_off24(offset, "STS")
    return _r_insn(f"STS{suf} [R{r_addr}{'+0x'+format(offset,'x') if offset else ''}], R{r_val}", 0x388, hi_w, LatencyClass.VAR_MEM_ST, ra=r_addr, rb_or_imm=(r_val & 0xFF) | (imm24 << 8), reads_r=_rtup(r_addr, 1) + _rtup(r_val, nregs), pred=pred, neg=neg)


def insn_lds_reg(rd: int, r_addr: int, *, width: MemWidth = MemWidth.B32, offset: int = 0, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(r_addr, allow_rz=False)
    nregs, hi_w, suf = _wspec(_SMEM_W, width, "LDS")
    _check_reg(rd, allow_rz=False, align=nregs, count=nregs)
    imm24 = _check_off24(offset, "LDS")
    return _r_insn(f"LDS{suf} R{rd}, [R{r_addr}{'+0x'+format(offset,'x') if offset else ''}]", 0x984, hi_w, LatencyClass.VAR_MEM_LD, rd=rd, ra=r_addr, rb_or_imm=imm24 << 8, reads_r=_rtup(r_addr, 1), writes_r=_rtup(rd, nregs), pred=pred, neg=neg)


def insn_lds_reg_ur(rd: int, r_addr: int, u_addr: int, *, width: MemWidth = MemWidth.B128, offset: int = 0, pred: int = PT, neg: bool = False) -> EncodedInsn:
    _check_reg(r_addr); _check_ureg(u_addr, allow_urz=False)
    nregs, hi_w, suf = _wspec(_SMEM_UR_W, width, "LDS")
    _check_reg(rd, allow_rz=False, align=nregs, count=nregs)
    imm24 = _check_off24(offset, "LDS")
    return _r_insn(f"LDS{suf} R{rd}, [R{r_addr}+UR{u_addr}{'+0x'+format(offset,'x') if offset else ''}]", 0x984, hi_w, LatencyClass.VAR_MEM_LD, rd=rd, ra=r_addr, rb_or_imm=(u_addr & 0xFF) | (imm24 << 8), reads_r=_rtup(r_addr, 1), reads_ur=(u_addr,), writes_r=_rtup(rd, nregs), pred=pred, neg=neg)


def insn_lds_ur(rd: int, u_addr: int, *, width: MemWidth = MemWidth.B128, pred: int = PT, neg: bool = False) -> EncodedInsn:
    if width not in (MemWidth.B32, MemWidth.B128):
        raise ValueError(f"Unsupported LDS width: {width}")
    return insn_lds_reg_ur(rd, RZ, u_addr, width=width, offset=0, pred=pred, neg=neg)
