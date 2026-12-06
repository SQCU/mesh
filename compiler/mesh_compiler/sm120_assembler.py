# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Python SM120 literal SASS assembler, scoreboard scheduler & ELF64 cubin emitter."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import struct

from .sm120_isa import (
    PT,
    RZ,
    SM120_PARAM_CBANK_BASE,
    SM120_RESERVED_SMEM_BYTES,
    URZ,
    EncodedInsn,
    LatencyClass,
    SchedCtrl,
    encode_bra_words,
    encode_bssy_lo,
    insn_nop,
    insn_self_bra,
)
from .vreg_verifier import KernelLaunchContract, verify_sasser_hazards

_MAX_CBANK_SIZE = 0x10000
_MAX_SM120_REGS = 255
_NV_COMPAT_SM120 = bytes.fromhex(
    "0209010002020100030d01010307010102030000040b08001000000000000000"
)


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


@dataclass(frozen=True)
class KernelParam:
    """Single kernel parameter descriptor (u64 pointer, u32, or f32)."""

    name: str
    kind: str  # "u64" | "u32" | "f32"

    def __post_init__(self) -> None:
        if not self.name or self.kind not in ("u64", "u32", "f32"):
            raise ValueError(f"Invalid KernelParam({self.name!r}, {self.kind!r})")

    @property
    def size(self) -> int:
        return 8 if self.kind == "u64" else 4


@dataclass(frozen=True)
class ParamLayout:
    """Single-source-of-truth ABI layout for SM120 c[0x0][0x380+] & EIATTR_KPARAM_INFO."""

    params: tuple[KernelParam, ...]
    offsets: tuple[int, ...]
    total_size: int
    cbank_base: int = SM120_PARAM_CBANK_BASE

    def __post_init__(self) -> None:
        if len(self.params) != len(self.offsets) or (self.cbank_base % 4) != 0 or self.cbank_base < 0:
            raise ValueError("Invalid ParamLayout dimensions or cbank_base")
        seen: set[str] = set()
        prev_end = 0
        for p, off in zip(self.params, self.offsets):
            if p.name in seen or off < prev_end or (off % p.size) != 0:
                raise ValueError(f"Invalid offset 0x{off:x} for param {p.name!r}")
            seen.add(p.name)
            prev_end = off + p.size
        if self.total_size < prev_end or (self.total_size % 4) != 0 or self.cbank_base + self.total_size > _MAX_CBANK_SIZE:
            raise ValueError(f"Invalid ParamLayout total_size={self.total_size}")

    @classmethod
    def build(cls, params: list[KernelParam] | tuple[KernelParam, ...]) -> ParamLayout:
        cur, offs = 0, []
        for p in params:
            cur = _align_up(cur, p.size)
            offs.append(cur)
            cur += p.size
        return cls(tuple(params), tuple(offs), _align_up(max(cur, 4), 4))

    def param_offset(self, name: str) -> int:
        for p, off in zip(self.params, self.offsets):
            if p.name == name:
                return off
        raise KeyError(f"Unknown kernel param {name!r}")

    def cbank_offset(self, name: str) -> int:
        return self.cbank_base + self.param_offset(name)


@dataclass(frozen=True)
class AssembledCubin:
    """Immutable SM120 ELF64 cubin emitted from literal SASS."""

    name: str
    cubin: bytes
    cubin_sha256: str
    param_layout: ParamLayout
    reg_count: int
    smem_bytes: int
    bar_count: int
    insn_count: int
    exit_offsets: tuple[int, ...]
    listing: tuple[str, ...]
    required_block_dim: tuple[int, int, int] | None = None
    launch_contract: KernelLaunchContract | None = None


class ScoreboardScheduler:
    """SM120 6-slot dependency scoreboard barrier & fixed-latency scheduler."""

    NUM_SLOTS = 6

    def __init__(self) -> None:
        self._next_slot = 0
        self._wr_pending: dict[tuple[str, int], set[int]] = {}
        self._rd_pending: dict[tuple[str, int], set[int]] = {}
        self._active_slots: set[int] = set()

    def _alloc_slot(self, must_wait: int, *, is_uncond: bool) -> tuple[int, int]:
        for offset in range(self.NUM_SLOTS):
            cand = (self._next_slot + offset) % self.NUM_SLOTS
            if cand not in self._active_slots:
                self._next_slot = (cand + 1) % self.NUM_SLOTS
                return cand, must_wait
        slot = self._next_slot
        self._next_slot = (self._next_slot + 1) % self.NUM_SLOTS
        must_wait |= 1 << slot
        if is_uncond:
            self._clear_mask(1 << slot)
        return slot, must_wait

    def _clear_mask(self, mask: int) -> None:
        if mask == 0:
            return
        cleared = {s for s in range(self.NUM_SLOTS) if (mask & (1 << s))}
        self._active_slots -= cleared
        for tbl in (self._wr_pending, self._rd_pending):
            for k in list(tbl):
                tbl[k] -= cleared
                if not tbl[k]:
                    del tbl[k]

    def _all_active_mask(self) -> int:
        mask = 0
        for s in self._active_slots:
            mask |= 1 << s
        return mask

    @staticmethod
    def _res_keys(rs: tuple[int, ...], urs: tuple[int, ...], ps: tuple[int, ...]) -> list[tuple[str, int]]:
        return [("R", r) for r in rs if r != RZ] + [("UR", u) for u in urs if u != URZ] + [("P", p) for p in ps if p != PT]

    def schedule(self, insns: list[EncodedInsn], join_indices: set[int]) -> list[EncodedInsn]:
        n = len(insns)
        for idx, insn in enumerate(insns):
            wait_mask = 0
            is_uncond = insn.pred_guard == PT
            is_bra = insn.branch_target is not None and not insn.is_bssy
            if idx in join_indices and self._active_slots:
                wait_mask |= self._all_active_mask()
                if is_uncond:
                    self._clear_mask(wait_mask)
            rkeys = self._res_keys(insn.reads_r, insn.reads_ur, insn.reads_p)
            wkeys = self._res_keys(insn.writes_r, insn.writes_ur, insn.writes_p)
            for k in rkeys:
                for s in self._wr_pending.get(k, ()):
                    wait_mask |= 1 << s
            for k in wkeys:
                for s in self._wr_pending.get(k, set()) | self._rd_pending.get(k, set()):
                    wait_mask |= 1 << s
            if insn.is_bar_sync or is_bra or insn.is_exit:
                wait_mask |= self._all_active_mask()
            if is_uncond:
                self._clear_mask(wait_mask)

            wr_bar, rd_bar = 7, 7
            if insn.latency_class in (LatencyClass.VAR_MEM_LD, LatencyClass.VAR_SPECIAL):
                if wkeys:
                    wr_bar, wait_mask = self._alloc_slot(wait_mask, is_uncond=is_uncond)
                    self._active_slots.add(wr_bar)
                    for k in wkeys:
                        self._wr_pending.setdefault(k, set()).add(wr_bar)
                if insn.latency_class == LatencyClass.VAR_MEM_LD and rkeys:
                    rd_bar, wait_mask = self._alloc_slot(wait_mask, is_uncond=is_uncond)
                    self._active_slots.add(rd_bar)
                    for k in rkeys:
                        self._rd_pending.setdefault(k, set()).add(rd_bar)
            elif insn.latency_class == LatencyClass.VAR_MEM_ST and rkeys:
                rd_bar, wait_mask = self._alloc_slot(wait_mask, is_uncond=is_uncond)
                self._active_slots.add(rd_bar)
                for k in rkeys:
                    self._rd_pending.setdefault(k, set()).add(rd_bar)

            stall = (
                6 if insn.is_bar_sync
                else 5 if (insn.is_exit or is_bra)
                else 2 if insn.latency_class in (LatencyClass.VAR_MEM_LD, LatencyClass.VAR_SPECIAL, LatencyClass.VAR_MEM_ST)
                else 1
            )
            insn.sched = SchedCtrl(
                stall=stall,
                yield_hint=insn.latency_class in (LatencyClass.VAR_MEM_LD, LatencyClass.VAR_SPECIAL) and wait_mask == 0,
                wr_bar=wr_bar, rd_bar=rd_bar, wait_mask=wait_mask,
            )

        # Fixed-latency RAW/WAW spacing + edge drain (13 cyc pred, 8 cyc ALU->mem/SFU, 6 cyc ALU->ALU)
        for idx, insn in enumerate(insns):
            if insn.latency_class not in (LatencyClass.FIXED_SHORT, LatencyClass.FIXED_FP):
                continue
            w_r = set(self._res_keys(insn.writes_r, insn.writes_ur, ()))
            w_p = set(self._res_keys((), (), insn.writes_p))
            if not w_r and not w_p:
                continue
            max_need, acc = (13 if w_p else 8), insn.sched.stall
            for j in range(idx + 1, n):
                if acc >= max_need:
                    break
                nxt = insns[j]
                is_edge = j in join_indices or (nxt.branch_target is not None and not nxt.is_bssy) or nxt.is_bar_sync
                r_r = set(self._res_keys(nxt.reads_r, nxt.reads_ur, ()))
                r_p = set(self._res_keys((), (), nxt.reads_p))
                nw_r = set(self._res_keys(nxt.writes_r, nxt.writes_ur, ()))
                nw_p = set(self._res_keys((), (), nxt.writes_p))
                need = 0
                if w_p & r_p:
                    need = max(need, 13)
                if w_r & r_r:
                    need = max(need, 8 if nxt.latency_class in (LatencyClass.VAR_MEM_LD, LatencyClass.VAR_MEM_ST, LatencyClass.VAR_SPECIAL) else 6)
                if (w_r & nw_r) or (w_p & nw_p):
                    need = max(need, 6)
                if is_edge:
                    need = max(need, 13 if w_p else 8)
                if need > acc:
                    prev = insns[j - 1].sched
                    ns = min(15, prev.stall + (need - acc))
                    insns[j - 1].sched = SchedCtrl(ns, prev.yield_hint, prev.wr_bar, prev.rd_bar, prev.wait_mask)
                    acc += ns - prev.stall
                if is_edge:
                    break
                if nxt.pred_guard == PT:
                    w_r -= nw_r
                    w_p -= nw_p
                    if not w_r and not w_p:
                        break
                acc += nxt.sched.stall
        return insns


@dataclass
class SasserProgram:
    """Builder for a single SM120 literal SASS kernel."""

    name: str
    params: list[KernelParam]
    user_smem_bytes: int = 0
    required_block_dim: tuple[int, int, int] | None = None
    launch_contract: KernelLaunchContract | None = None
    _insns: list[EncodedInsn] = field(default_factory=list)
    _labels: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.layout = ParamLayout.build(self.params)

    def cbank_off(self, param_name: str) -> int:
        return self.layout.cbank_offset(param_name)

    def label(self, name: str) -> None:
        if name in self._labels:
            raise ValueError(f"Duplicate label {name!r} in kernel {self.name!r}")
        self._labels[name] = len(self._insns)

    def emit(self, insn: EncodedInsn) -> None:
        self._insns.append(insn)

    def assemble(self) -> AssembledCubin:
        if not self._insns:
            raise ValueError(f"Kernel {self.name!r} has no instructions")
        n_exec = len(self._insns)
        join_indices: set[int] = set()
        for insn in self._insns:
            if insn.branch_target is not None:
                if insn.branch_target not in self._labels:
                    raise ValueError(f"Undefined branch target {insn.branch_target!r} in {self.name!r}")
                tgt = self._labels[insn.branch_target]
                if not (0 <= tgt < n_exec):
                    raise ValueError(f"Target label {insn.branch_target!r} out of bounds [0, {n_exec})")
                if not insn.is_bssy:
                    join_indices.add(tgt)
        last = self._insns[-1]
        if not (last.pred_guard == PT and (last.is_exit or (last.branch_target is not None and not last.is_bssy))):
            raise ValueError(f"Kernel {self.name!r} must end with unconditional EXIT or BRA")

        scheduled = ScoreboardScheduler().schedule(list(self._insns), join_indices)
        verify_sasser_hazards(scheduled, labels=self._labels, name=self.name)

        exit_offsets: list[int] = []
        bar_used, max_reg = False, 0
        for idx, insn in enumerate(scheduled):
            pc = idx * 16
            if insn.is_exit:
                exit_offsets.append(pc)
            if insn.is_bar_sync and not insn.mnemonic.startswith("BSYNC"):
                bar_used = True
            for r in insn.reads_r + insn.writes_r:
                if r != RZ and r > max_reg:
                    max_reg = r
            if insn.branch_target is not None:
                delta = self._labels[insn.branch_target] * 16 - (pc + 16)
                if insn.is_bssy:
                    insn.lo = encode_bssy_lo(delta, (insn.lo >> 16) & 0xF)
                else:
                    insn.lo, insn.hi_base = encode_bra_words(delta, insn.pred_guard)

        reg_count = max(16, _align_up(max_reg + 3, 8))
        if reg_count > _MAX_SM120_REGS:
            raise ValueError(f"Kernel {self.name!r} requires {reg_count} regs (max {_MAX_SM120_REGS})")
        final_insns = list(scheduled) + [insn_self_bra()]
        while (len(final_insns) * 16) % 128 != 0:
            final_insns.append(insn_nop())

        text, listing = bytearray(), []
        for idx, insn in enumerate(final_insns):
            lo, hi = insn.words()
            text.extend(struct.pack("<QQ", lo, hi))
            listing.append(f"/*{idx * 16:04x}*/ {insn.mnemonic:44s} /* 0x{lo:016x} 0x{hi:016x} */")

        smem_total = _align_up(SM120_RESERVED_SMEM_BYTES + self.user_smem_bytes, 16) if self.user_smem_bytes > 0 else 0
        bar_count = 1 if bar_used else 0
        cubin = emit_sm120_cubin(
            fn_name=self.name, text=bytes(text), param_layout=self.layout,
            reg_count=reg_count, smem_bytes=smem_total, bar_count=bar_count, exit_offsets=exit_offsets,
        )
        eff_contract = self.launch_contract or KernelLaunchContract(
            kernel_name=self.name, required_block_dim=self.required_block_dim, min_smem_bytes=0, min_ptr_align_bytes=16,
        )
        return AssembledCubin(
            self.name, cubin, hashlib.sha256(cubin).hexdigest(), self.layout, reg_count, smem_total,
            bar_count, len(scheduled), tuple(exit_offsets), tuple(listing), self.required_block_dim, eff_contract,
        )


def _make_strtab(names: list[str]) -> tuple[bytes, dict[str, int]]:
    buf, idx = bytearray(b"\x00"), {"": 0}
    for n in names:
        if n and n not in idx:
            idx[n] = len(buf)
            buf.extend(n.encode("ascii") + b"\x00")
    return bytes(buf), idx


def _build_tkinfo_note() -> bytes:
    buf, offs = bytearray(b"\x00"), []
    for s in (b"sasser", b"SASSer SM120 literal SASS compiler 1.0", b"vllm-sasser-sm120a", b"-arch sm_120a"):
        offs.append(len(buf))
        buf.extend(s + b"\x00")
    desc = struct.pack("<6I", 2, 0, *offs) + bytes(buf)
    desc += b"\x00" * ((-len(desc)) % 4)
    return struct.pack("<III12s", 12, len(desc), 2000, b"NVIDIA Corp\x00") + desc


def emit_sm120_cubin(
    *, fn_name: str, text: bytes, param_layout: ParamLayout, reg_count: int = 32,
    smem_bytes: int = 0, bar_count: int = 0, exit_offsets: list[int] | tuple[int, ...] = (),
) -> bytes:
    """Emit a standalone SM120 (sm_120a, ABI=8) ELF64 cubin with zero ptxas."""
    if not text or (len(text) % 128) != 0:
        raise ValueError(f".text size must be a positive multiple of 128 bytes, got {len(text)}")
    if not (16 <= reg_count <= _MAX_SM120_REGS):
        raise ValueError(f"reg_count must be in [16, {_MAX_SM120_REGS}], got {reg_count}")

    const0_size = _align_up(param_layout.cbank_base + param_layout.total_size, 4)
    has_smem = smem_bytes > 0
    sec_names = [
        "", ".shstrtab", ".strtab", ".symtab", ".note.nv.tkinfo", ".note.nv.cuinfo",
        ".nv.info", ".nv.compat", f".nv.info.{fn_name}", f".text.{fn_name}", f".nv.constant0.{fn_name}",
    ] + ([f".nv.shared.{fn_name}"] if has_smem else [])
    shstrtab, shstr_idx = _make_strtab(sec_names)
    strtab, str_idx = _make_strtab([".note.nv.tkinfo", ".note.nv.cuinfo", f".text.{fn_name}", f".nv.constant0.{fn_name}", fn_name])

    tkinfo_sec, cuinfo_sec, compat_sec, text_sec, const0_sec, const0_sym, fn_sym = 4, 5, 7, 9, 10, 4, 5
    symtab = b"".join([
        struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0),
        struct.pack("<IBBHQQ", str_idx[".note.nv.tkinfo"], 0x03, 0, tkinfo_sec, 0, 0),
        struct.pack("<IBBHQQ", str_idx[".note.nv.cuinfo"], 0x03, 0, cuinfo_sec, 0, 0),
        struct.pack("<IBBHQQ", str_idx[f".text.{fn_name}"], 0x03, 0, text_sec, 0, 0),
        struct.pack("<IBBHQQ", str_idx[f".nv.constant0.{fn_name}"], 0x03, 0, const0_sec, 0, 0),
        struct.pack("<IBBHQQ", str_idx[fn_name], 0x12, 0x10, text_sec, 0, len(text)),
    ])
    cuinfo = struct.pack("<III12sHHI", 12, 8, 1000, b"NVIDIA Corp\x00", 2, 120, 0x85)
    nv_info = (
        struct.pack("<BBHII", 0x04, 0x2F, 8, fn_sym, reg_count)
        + struct.pack("<BBHII", 0x04, 0x11, 8, fn_sym, 0)
        + struct.pack("<BBHII", 0x04, 0x12, 8, fn_sym, 0)
    )
    nv_fn = bytearray(struct.pack("<BBHI", 0x04, 0x37, 4, 0x85))
    for ordinal in range(len(param_layout.params) - 1, -1, -1):
        p, off = param_layout.params[ordinal], param_layout.offsets[ordinal]
        nv_fn += struct.pack("<BBHIHHI", 0x04, 0x17, 12, 0, ordinal, off, (0x1F << 12) | ((p.size & 0x3FFF) << 18))
    nv_fn += struct.pack("<BBH", 0x03, 0x1B, 0xFF)
    if bar_count > 0:
        nv_fn += struct.pack("<BBH", 0x02, 0x4C, bar_count)
    nv_fn += struct.pack("<BBH", 0x03, 0x5F, 0x0101)
    if exit_offsets:
        nv_fn += struct.pack("<BBH", 0x04, 0x1C, 4 * len(exit_offsets)) + b"".join(struct.pack("<I", eo) for eo in exit_offsets)
    nv_fn += struct.pack("<BBH", 0x03, 0x19, param_layout.total_size)
    nv_fn += struct.pack("<BBHII", 0x04, 0x0A, 8, const0_sym, param_layout.cbank_base | (param_layout.total_size << 16))

    out = bytearray(64)

    def place(blob: bytes, align: int) -> tuple[int, int]:
        out.extend(b"\x00" * ((-len(out)) % align))
        off = len(out)
        out.extend(blob)
        return off, len(blob)

    o_shs, s_shs = place(shstrtab, 1)
    o_str, s_str = place(strtab, 1)
    o_sym, s_sym = place(symtab, 8)
    o_tk, s_tk = place(_build_tkinfo_note(), 4)
    o_cu, s_cu = place(cuinfo, 4)
    o_nvi, s_nvi = place(nv_info, 4)
    o_cmp, s_cmp = place(_NV_COMPAT_SM120, 4)
    o_nvfi, s_nvfi = place(bytes(nv_fn), 4)
    o_txt, s_txt = place(text, 128)
    o_c0, s_c0 = place(bytes(const0_size), 4)

    out.extend(b"\x00" * ((-len(out)) % 8))
    shoff = len(out)
    shdrs = [
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        (shstr_idx[".shstrtab"], 3, 0, 0, o_shs, s_shs, 0, 0, 1, 0),
        (shstr_idx[".strtab"], 3, 0, 0, o_str, s_str, 0, 0, 1, 0),
        (shstr_idx[".symtab"], 2, 0, 0, o_sym, s_sym, 2, fn_sym, 8, 24),
        (shstr_idx[".note.nv.tkinfo"], 7, 0x02000000, 0, o_tk, s_tk, 0, 0, 4, 0),
        (shstr_idx[".note.nv.cuinfo"], 7, 0x01000040, 0, o_cu, s_cu, tkinfo_sec, compat_sec, 4, 0),
        (shstr_idx[".nv.info"], 0x70000000, 0, 0, o_nvi, s_nvi, 3, 0, 4, 0),
        (shstr_idx[".nv.compat"], 0x70000086, 0, 0, o_cmp, s_cmp, 0, 0, 4, 0),
        (shstr_idx[f".nv.info.{fn_name}"], 0x70000000, 0x40, 0, o_nvfi, s_nvfi, 3, text_sec, 4, 0),
        (shstr_idx[f".text.{fn_name}"], 1, 0x06, 0, o_txt, s_txt, 3, fn_sym, 128, 0),
        (shstr_idx[f".nv.constant0.{fn_name}"], 1, 0x42, 0, o_c0, s_c0, 0, text_sec, 4, 0),
    ] + ([(shstr_idx[f".nv.shared.{fn_name}"], 8, 0x43, 0, o_c0, smem_bytes, 0, text_sec, 16, 0)] if has_smem else [])
    for sh in shdrs:
        out.extend(struct.pack("<IIQQQQIIQQ", *sh))

    out.extend(b"\x00" * ((-len(out)) % 8))
    phoff = len(out)
    phnum = 5 if has_smem else 4
    ph_bytes = phnum * 56
    phdrs = [
        (6, 4, phoff, 0, 0, ph_bytes, ph_bytes, 8),
        (1, 4, phoff, 0, 0, ph_bytes, ph_bytes, 8),
        (1, 5, o_txt, 0, 0, s_txt, s_txt, 8),
        (1, 4, o_c0, 0, 0, s_c0, s_c0, 8),
    ] + ([(1, 6, o_c0, 0, 0, 0, smem_bytes, 8)] if has_smem else [])
    for ph in phdrs:
        out.extend(struct.pack("<IIQQQQQQ", *ph))

    e_ident = bytes([0x7F, ord("E"), ord("L"), ord("F"), 2, 1, 1, 0x41, 8, 0, 0, 0, 0, 0, 0, 0])
    out[:64] = e_ident + struct.pack("<HHIQQQIHHHHHH", 2, 190, 1, 0, phoff, shoff, 0x04007802, 64, 56, phnum, 64, len(shdrs), 1)
    return bytes(out)
