# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Python SM120 literal SASS assembler, scoreboard scheduler & ELF64 cubin emitter.

Emits ready-to-execute ``sm_120a`` ELF64 cubins directly from Python with ZERO
``ptxas`` or ``nvcc`` invocation at compile or serving time.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field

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


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


@dataclass(frozen=True)
class KernelParam:
    """Single kernel parameter descriptor (u64 pointer, u32, or f32)."""

    name: str
    kind: str  # "u64" | "u32" | "f32"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("KernelParam name must be non-empty")
        if self.kind not in ("u64", "u32", "f32"):
            raise ValueError(f"Unsupported kernel param kind: {self.kind!r}")

    @property
    def size(self) -> int:
        return 8 if self.kind == "u64" else 4


@dataclass(frozen=True)
class ParamLayout:
    """Validated single-source-of-truth ABI layout for SM120 c[0x0][0x380+] & EIATTR_KPARAM_INFO."""

    params: tuple[KernelParam, ...]
    offsets: tuple[int, ...]
    total_size: int
    cbank_base: int = SM120_PARAM_CBANK_BASE

    def __post_init__(self) -> None:
        if len(self.params) != len(self.offsets):
            raise ValueError("params and offsets lengths must match")
        if (self.cbank_base % 4) != 0 or self.cbank_base < 0:
            raise ValueError(f"Invalid cbank_base: 0x{self.cbank_base:x}")
        seen: set[str] = set()
        prev_end = 0
        for p, off in zip(self.params, self.offsets):
            if p.name in seen:
                raise ValueError(f"Duplicate kernel parameter name: {p.name!r}")
            seen.add(p.name)
            if off < prev_end:
                raise ValueError(
                    f"Overlapping or unsorted offset 0x{off:x} for param {p.name!r} (prev end 0x{prev_end:x})"
                )
            if (off % p.size) != 0:
                raise ValueError(
                    f"Misaligned offset 0x{off:x} for {p.size}-byte param {p.name!r}"
                )
            prev_end = off + p.size
        if self.total_size < prev_end or (self.total_size % 4) != 0:
            raise ValueError(
                f"Invalid total_size {self.total_size} for param end {prev_end}"
            )
        if self.cbank_base + self.total_size > _MAX_CBANK_SIZE:
            raise ValueError(
                f"Parameter cbank extent 0x{self.cbank_base + self.total_size:x} exceeds 64 KiB"
            )

    @classmethod
    def build(cls, params: list[KernelParam] | tuple[KernelParam, ...]) -> ParamLayout:
        cur = 0
        offs: list[int] = []
        for p in params:
            cur = _align_up(cur, p.size)
            offs.append(cur)
            cur += p.size
        total = _align_up(max(cur, 4), 4)
        return cls(params=tuple(params), offsets=tuple(offs), total_size=total)

    def param_offset(self, name: str) -> int:
        for p, off in zip(self.params, self.offsets):
            if p.name == name:
                return off
        raise KeyError(f"Unknown kernel param {name!r}")

    def cbank_offset(self, name: str) -> int:
        return self.cbank_base + self.param_offset(name)


@dataclass(frozen=True)
class AssembledCubin:
    """Immutable result of assembling an SM120 literal SASS program into ELF64 cubin bytes."""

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
    """Dependency scoreboard barrier & fixed-latency scheduler for SM120 SASS streams.

    Tracks:
      - Variable-latency writes (RAW/WAW) and async memory source reads (WAR) across
        the 6 hardware dependency barriers (slots 0..5).
      - Predicated instruction safety: predicated waits NEVER retire pending barrier
        slots for fall-through lanes, and predicated async ops only allocate free slots.
      - Control-flow join & branch draining so loop backedges and conditional targets
        never suffer stale-barrier or fixed-latency predicate hazards (13 cycles for
        ISETP/FSETP -> predicated consumer, 8 cycles for ALU -> memory/SFU, 6 cycles
        for ALU/FP/PRMT -> ALU/FP, plus WAW ordering).
    """

    NUM_SLOTS = 6

    def __init__(self) -> None:
        self._next_slot = 0
        self._wr_pending: dict[tuple[str, int], set[int]] = {}
        self._rd_pending: dict[tuple[str, int], set[int]] = {}
        self._active_slots: set[int] = set()

    def _alloc_slot(self, must_wait: int, *, is_unconditional: bool) -> tuple[int, int]:
        """Allocate a barrier slot (0..5); prefer free slots, never retire on predicated op."""
        for offset in range(self.NUM_SLOTS):
            cand = (self._next_slot + offset) % self.NUM_SLOTS
            if cand not in self._active_slots:
                self._next_slot = (cand + 1) % self.NUM_SLOTS
                return cand, must_wait
        # All 6 slots are currently active.
        slot = self._next_slot
        self._next_slot = (self._next_slot + 1) % self.NUM_SLOTS
        must_wait |= 1 << slot
        if is_unconditional:
            self._clear_mask(1 << slot)
        return slot, must_wait

    def _clear_mask(self, mask: int) -> None:
        if mask == 0:
            return
        cleared = {s for s in range(self.NUM_SLOTS) if (mask & (1 << s))}
        self._active_slots -= cleared
        for tbl in (self._wr_pending, self._rd_pending):
            empty_keys = []
            for k, slots in tbl.items():
                slots -= cleared
                if not slots:
                    empty_keys.append(k)
            for k in empty_keys:
                del tbl[k]

    def _all_active_mask(self) -> int:
        mask = 0
        for s in self._active_slots:
            mask |= 1 << s
        return mask

    def _res_keys(
        self, rs: tuple[int, ...], urs: tuple[int, ...], ps: tuple[int, ...]
    ) -> list[tuple[str, int]]:
        keys: list[tuple[str, int]] = []
        for r in rs:
            if r != RZ:
                keys.append(("R", r))
        for u in urs:
            if u != URZ:
                keys.append(("UR", u))
        for p in ps:
            if p != PT:
                keys.append(("P", p))
        return keys

    def schedule(
        self, insns: list[EncodedInsn], join_indices: set[int]
    ) -> list[EncodedInsn]:
        """Assign stall counts, yield hints, read/write barriers, and wait masks."""
        n = len(insns)
        for idx, insn in enumerate(insns):
            wait_mask = 0
            is_unconditional = insn.pred_guard == PT
            is_real_branch = (insn.branch_target is not None) and (not insn.is_bssy)

            # Drain all pending async barriers at control-flow joins (only retire if unconditional)
            if idx in join_indices and self._active_slots:
                wait_mask |= self._all_active_mask()
                if is_unconditional:
                    self._clear_mask(wait_mask)

            read_keys = self._res_keys(insn.reads_r, insn.reads_ur, insn.reads_p)
            write_keys = self._res_keys(insn.writes_r, insn.writes_ur, insn.writes_p)

            # RAW: wait on any pending async write to a resource we read
            for k in read_keys:
                for s in self._wr_pending.get(k, ()):
                    wait_mask |= 1 << s

            # WAW & WAR: wait on any pending async write or async read of a resource we write
            for k in write_keys:
                for s in self._wr_pending.get(k, ()):
                    wait_mask |= 1 << s
                for s in self._rd_pending.get(k, ()):
                    wait_mask |= 1 << s

            # Drain all active barriers before CTA BAR.SYNC / BSYNC, real branches, or EXIT
            if insn.is_bar_sync or is_real_branch or insn.is_exit:
                wait_mask |= self._all_active_mask()

            if is_unconditional:
                self._clear_mask(wait_mask)

            # Assign write / read barrier slots for variable-latency ops
            wr_bar = 7
            rd_bar = 7
            if insn.latency_class in (LatencyClass.VAR_MEM_LD, LatencyClass.VAR_SPECIAL):
                if write_keys:
                    wr_bar, wait_mask = self._alloc_slot(
                        wait_mask, is_unconditional=is_unconditional
                    )
                    self._active_slots.add(wr_bar)
                    for k in write_keys:
                        self._wr_pending.setdefault(k, set()).add(wr_bar)
                if insn.latency_class == LatencyClass.VAR_MEM_LD and read_keys:
                    rd_bar, wait_mask = self._alloc_slot(
                        wait_mask, is_unconditional=is_unconditional
                    )
                    self._active_slots.add(rd_bar)
                    for k in read_keys:
                        self._rd_pending.setdefault(k, set()).add(rd_bar)
            elif insn.latency_class == LatencyClass.VAR_MEM_ST and read_keys:
                rd_bar, wait_mask = self._alloc_slot(
                    wait_mask, is_unconditional=is_unconditional
                )
                self._active_slots.add(rd_bar)
                for k in read_keys:
                    self._rd_pending.setdefault(k, set()).add(rd_bar)

            stall = 1
            if insn.is_bar_sync:
                stall = 6
            elif insn.is_exit or is_real_branch:
                stall = 5
            elif insn.latency_class in (
                LatencyClass.VAR_MEM_LD,
                LatencyClass.VAR_SPECIAL,
                LatencyClass.VAR_MEM_ST,
            ):
                stall = 2

            yield_hint = (
                insn.latency_class in (LatencyClass.VAR_MEM_LD, LatencyClass.VAR_SPECIAL)
                and wait_mask == 0
            )
            insn.sched = SchedCtrl(
                stall=stall,
                yield_hint=yield_hint,
                wr_bar=wr_bar,
                rd_bar=rd_bar,
                wait_mask=wait_mask,
            )

        # Second pass: enforce full-horizon SM120 fixed-latency RAW & WAW spacing,
        # AND drain outstanding fixed-latency writes before control-flow branches/joins
        # so cross-edge consumers (e.g. ISETP -> BRA -> predicated op) always see mature values.
        for idx, insn in enumerate(insns):
            if insn.latency_class not in (LatencyClass.FIXED_SHORT, LatencyClass.FIXED_FP):
                continue
            w_r = set(self._res_keys(insn.writes_r, insn.writes_ur, ()))
            w_p = set(self._res_keys((), (), insn.writes_p))
            if not w_r and not w_p:
                continue
            max_need = 13 if w_p else 8
            acc_cycles = insn.sched.stall
            for j in range(idx + 1, n):
                if acc_cycles >= max_need:
                    break
                nxt = insns[j]
                is_edge = (
                    (j in join_indices)
                    or ((nxt.branch_target is not None) and (not nxt.is_bssy))
                    or nxt.is_bar_sync
                )
                r_r = set(self._res_keys(nxt.reads_r, nxt.reads_ur, ()))
                r_p = set(self._res_keys((), (), nxt.reads_p))
                nw_r = set(self._res_keys(nxt.writes_r, nxt.writes_ur, ()))
                nw_p = set(self._res_keys((), (), nxt.writes_p))

                need = 0
                if w_p & r_p:
                    need = max(need, 13)
                if w_r & r_r:
                    if nxt.latency_class in (
                        LatencyClass.VAR_MEM_LD,
                        LatencyClass.VAR_MEM_ST,
                        LatencyClass.VAR_SPECIAL,
                    ):
                        need = max(need, 8)
                    else:
                        need = max(need, 6)
                # WAW ordering on fixed-latency writes
                if (w_r & nw_r) or (w_p & nw_p):
                    need = max(need, 6)
                # Before crossing a branch/join/barrier, ensure pending predicate/register write matures
                if is_edge:
                    need = max(need, 13 if w_p else 8)

                if need > 0 and acc_cycles < need:
                    delta = need - acc_cycles
                    prev = insns[j - 1].sched
                    new_stall = min(15, prev.stall + delta)
                    insns[j - 1].sched = SchedCtrl(
                        stall=new_stall,
                        yield_hint=prev.yield_hint,
                        wr_bar=prev.wr_bar,
                        rd_bar=prev.rd_bar,
                        wait_mask=prev.wait_mask,
                    )
                    acc_cycles += new_stall - prev.stall
                if is_edge:
                    break
                if nxt.pred_guard == PT:
                    w_r -= nw_r
                    w_p -= nw_p
                    if not w_r and not w_p:
                        break
                acc_cycles += nxt.sched.stall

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
        # Validate that every branch/BSSY target points to an executable instruction
        # (never past the end into trailing self-BRA padding), and that execution terminates.
        join_indices: set[int] = set()
        for insn in self._insns:
            if insn.branch_target is not None:
                if insn.branch_target not in self._labels:
                    raise ValueError(
                        f"Undefined branch target {insn.branch_target!r} in {self.name!r}"
                    )
                tgt_idx = self._labels[insn.branch_target]
                if not (0 <= tgt_idx < n_exec):
                    raise ValueError(
                        f"Target label {insn.branch_target!r} at index {tgt_idx} is out of "
                        f"executable bounds [0, {n_exec}) in {self.name!r}"
                    )
                if not insn.is_bssy:
                    join_indices.add(tgt_idx)

        last_insn = self._insns[-1]
        terminates = (
            (last_insn.is_exit and last_insn.pred_guard == PT)
            or (
                last_insn.branch_target is not None
                and not last_insn.is_bssy
                and last_insn.pred_guard == PT
            )
        )
        if not terminates:
            raise ValueError(
                f"Kernel {self.name!r} can fall through past last instruction into padding "
                "(must end with unconditional EXIT or BRA)"
            )

        # Schedule scoreboard barriers and stalls, then statically verify zero RAW/WAW/WAR hazards
        scheduler = ScoreboardScheduler()
        scheduled = scheduler.schedule(list(self._insns), join_indices)
        verify_sasser_hazards(scheduled, labels=self._labels, name=self.name)

        # Resolve relative branch & BSSY displacements (each insn is 16 bytes)
        exit_offsets: list[int] = []
        bar_used = False
        max_reg = 0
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
                tgt_pc = self._labels[insn.branch_target] * 16
                delta = tgt_pc - (pc + 16)
                if insn.is_bssy:
                    bar_reg = (insn.lo >> 16) & 0xF
                    insn.lo = encode_bssy_lo(delta, bar_reg)
                else:
                    lo, hi_base = encode_bra_words(delta, insn.pred_guard)
                    insn.lo = lo
                    insn.hi_base = hi_base

        # SM120 hardware reserves the top 2 registers (reg_count - 2, reg_count - 1)
        # per CTA allocation, and allocates in 8-register granules (minimum 16, max 255).
        reg_count = max(16, _align_up(max_reg + 3, 8))
        if reg_count > _MAX_SM120_REGS:
            raise ValueError(
                f"Kernel {self.name!r} requires {reg_count} registers (max SM120 ABI limit {_MAX_SM120_REGS})"
            )
        bar_count = 1 if bar_used else 0

        # Append trailing infinite self-BRA + NOP padding to 128-byte boundary
        final_insns = list(scheduled)
        final_insns.append(insn_self_bra())
        while (len(final_insns) * 16) % 128 != 0:
            final_insns.append(insn_nop())

        text = bytearray()
        listing: list[str] = []
        for idx, insn in enumerate(final_insns):
            lo, hi = insn.words()
            text.extend(struct.pack("<QQ", lo, hi))
            listing.append(
                f"/*{idx * 16:04x}*/ {insn.mnemonic:44s} /* 0x{lo:016x} 0x{hi:016x} */"
            )

        smem_total = (
            _align_up(SM120_RESERVED_SMEM_BYTES + self.user_smem_bytes, 16)
            if self.user_smem_bytes > 0
            else 0
        )

        cubin = emit_sm120_cubin(
            fn_name=self.name,
            text=bytes(text),
            param_layout=self.layout,
            reg_count=reg_count,
            smem_bytes=smem_total,
            bar_count=bar_count,
            exit_offsets=exit_offsets,
        )

        eff_contract = self.launch_contract or KernelLaunchContract(
            kernel_name=self.name,
            required_block_dim=self.required_block_dim,
            min_smem_bytes=0,
            min_ptr_align_bytes=16,
        )

        return AssembledCubin(
            name=self.name,
            cubin=cubin,
            cubin_sha256=hashlib.sha256(cubin).hexdigest(),
            param_layout=self.layout,
            reg_count=reg_count,
            smem_bytes=smem_total,
            bar_count=bar_count,
            insn_count=len(scheduled),
            exit_offsets=tuple(exit_offsets),
            listing=tuple(listing),
            required_block_dim=self.required_block_dim,
            launch_contract=eff_contract,
        )


# ---- Pure-Python SM120 ELF64 Cubin Emitter ----

_NV_COMPAT_SM120 = bytes.fromhex(
    "02090100"  # EICOMPAT_ATTR_CUDA_ACCELERATOR_TARGET = 1
    "02020100"  # EICOMPAT_ATTR_ISA_CLASS = 1
    "030d0101"  # EICOMPAT_ATTR_MERCURY_ISA_MAJOR_MINOR_VERSION_V2 = 1.1
    "03070101"  # EICOMPAT_ATTR_MERCURY_ISA_MAJOR_MINOR_VERSION_V1 = 1.1
    "02030000"  # EICOMPAT_ATTR_INST_TENSORMAP_V1 = 0
    "040b08001000000000000000"  # EICOMPAT_ATTR_CAN_FASTPATH_FINALIZE
)


def _build_tkinfo_note() -> bytes:
    """Build SM120 ABI=8 .note.nv.tkinfo ELF note identifying SASSer."""
    strs = (
        b"sasser",
        b"SASSer SM120 literal SASS compiler 1.0",
        b"vllm-sasser-sm120a",
        b"-arch sm_120a",
    )
    buf = bytearray(b"\x00")
    offs: list[int] = []
    for s in strs:
        offs.append(len(buf))
        buf.extend(s + b"\x00")
    desc = struct.pack("<6I", 2, 0, *offs) + bytes(buf)
    while len(desc) % 4:
        desc += b"\x00"
    return struct.pack("<III12s", 12, len(desc), 2000, b"NVIDIA Corp\x00") + desc


def _build_cuinfo_note() -> bytes:
    """Build SM120 ABI=8 .note.nv.cuinfo ELF note (virtual sm_120, toolkit 13.3)."""
    return struct.pack("<III12sHHI", 12, 8, 1000, b"NVIDIA Corp\x00", 2, 120, 0x85)


def _make_strtab(names: list[str]) -> tuple[bytes, dict[str, int]]:
    buf = bytearray(b"\x00")
    idx: dict[str, int] = {"": 0}
    for n in names:
        if n and n not in idx:
            idx[n] = len(buf)
            buf.extend(n.encode("ascii") + b"\x00")
    return bytes(buf), idx


def emit_sm120_cubin(
    *,
    fn_name: str,
    text: bytes,
    param_layout: ParamLayout,
    reg_count: int = 32,
    smem_bytes: int = 0,
    bar_count: int = 0,
    exit_offsets: list[int] | tuple[int, ...] = (),
) -> bytes:
    """Emit a standalone SM120 (sm_120a, ABI=8) ELF64 cubin with zero ptxas.

    Verified against CUDA 13.3 ``nvdisasm -c -hex``, ``cuobjdump --dump-elf``,
    and ``cuModuleLoadData`` on RTX 5090.
    """
    if not text or (len(text) % 128) != 0:
        raise ValueError(
            f".text size must be a positive multiple of 128 bytes, got {len(text)}"
        )
    if not (16 <= reg_count <= _MAX_SM120_REGS):
        raise ValueError(f"reg_count must be in [16, {_MAX_SM120_REGS}], got {reg_count}")

    const0_size = _align_up(param_layout.cbank_base + param_layout.total_size, 4)
    has_smem = smem_bytes > 0

    sec_names = [
        "",
        ".shstrtab",
        ".strtab",
        ".symtab",
        ".note.nv.tkinfo",
        ".note.nv.cuinfo",
        ".nv.info",
        ".nv.compat",
        f".nv.info.{fn_name}",
        f".text.{fn_name}",
        f".nv.constant0.{fn_name}",
    ]
    if has_smem:
        sec_names.append(f".nv.shared.{fn_name}")

    shstrtab, shstr_idx = _make_strtab(sec_names)
    sym_names = [
        ".note.nv.tkinfo",
        ".note.nv.cuinfo",
        f".text.{fn_name}",
        f".nv.constant0.{fn_name}",
        fn_name,
    ]
    strtab, str_idx = _make_strtab(sym_names)

    tkinfo_sec_idx = 4
    cuinfo_sec_idx = 5
    compat_sec_idx = 7
    text_sec_idx = 9
    const0_sec_idx = 10
    const0_sym_idx = 4
    fn_sym_idx = 5

    # Local symbols first, global kernel entry symbol last (st_other=0x10 STO_CUDA_ENTRY).
    # ELF .symtab sh_info = index of first non-local symbol (= fn_sym_idx = 5).
    sym_entries = [
        struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0),
        struct.pack("<IBBHQQ", str_idx[".note.nv.tkinfo"], 0x03, 0, tkinfo_sec_idx, 0, 0),
        struct.pack("<IBBHQQ", str_idx[".note.nv.cuinfo"], 0x03, 0, cuinfo_sec_idx, 0, 0),
        struct.pack("<IBBHQQ", str_idx[f".text.{fn_name}"], 0x03, 0, text_sec_idx, 0, 0),
        struct.pack(
            "<IBBHQQ", str_idx[f".nv.constant0.{fn_name}"], 0x03, 0, const0_sec_idx, 0, 0
        ),
        struct.pack("<IBBHQQ", str_idx[fn_name], 0x12, 0x10, text_sec_idx, 0, len(text)),
    ]
    symtab = b"".join(sym_entries)
    first_global_sym_idx = fn_sym_idx

    tkinfo = _build_tkinfo_note()
    cuinfo = _build_cuinfo_note()

    # .nv.info: EIATTR_REGCOUNT (0x2f), EIATTR_FRAME_SIZE (0x11), EIATTR_MIN_STACK_SIZE (0x12)
    nv_info = (
        struct.pack("<BBHII", 0x04, 0x2F, 8, fn_sym_idx, reg_count)
        + struct.pack("<BBHII", 0x04, 0x11, 8, fn_sym_idx, 0)
        + struct.pack("<BBHII", 0x04, 0x12, 8, fn_sym_idx, 0)
    )

    # .nv.info.<fn>: ABI version, KPARAM_INFOs, MAXREG_COUNT, BARRIERS, EXITs, PARAM_CBANK
    nv_fn_info = bytearray()
    nv_fn_info += struct.pack("<BBHI", 0x04, 0x37, 4, 0x85)  # EIATTR_CUDA_API_VERSION = 13.3
    for ordinal in range(len(param_layout.params) - 1, -1, -1):
        p = param_layout.params[ordinal]
        off = param_layout.offsets[ordinal]
        flags_word = (0x1F << 12) | ((p.size & 0x3FFF) << 18)
        nv_fn_info += struct.pack("<BBHIHHI", 0x04, 0x17, 12, 0, ordinal, off, flags_word)
    nv_fn_info += struct.pack("<BBH", 0x03, 0x1B, 0xFF)  # EIATTR_MAXREG_COUNT = 255
    if bar_count > 0:
        nv_fn_info += struct.pack("<BBH", 0x02, 0x4C, bar_count)  # EIATTR_NUM_BARRIERS
    nv_fn_info += struct.pack("<BBH", 0x03, 0x5F, 0x0101)  # EIATTR_MERCURY_ISA_VERSION 1.1
    if exit_offsets:
        nv_fn_info += struct.pack("<BBH", 0x04, 0x1C, 4 * len(exit_offsets))
        for eo in exit_offsets:
            nv_fn_info += struct.pack("<I", eo)
    nv_fn_info += struct.pack("<BBH", 0x03, 0x19, param_layout.total_size)
    nv_fn_info += struct.pack(
        "<BBHII",
        0x04,
        0x0A,
        8,
        const0_sym_idx,
        param_layout.cbank_base | (param_layout.total_size << 16),
    )

    const0 = bytes(const0_size)

    out = bytearray(64)

    def place(blob: bytes, align: int) -> tuple[int, int]:
        while len(out) % align:
            out.append(0)
        off = len(out)
        out.extend(blob)
        return off, len(blob)

    o_shs, s_shs = place(shstrtab, 1)
    o_str, s_str = place(strtab, 1)
    o_sym, s_sym = place(symtab, 8)
    o_tk, s_tk = place(tkinfo, 4)
    o_cu, s_cu = place(cuinfo, 4)
    o_nvi, s_nvi = place(nv_info, 4)
    o_cmp, s_cmp = place(_NV_COMPAT_SM120, 4)
    o_nvfi, s_nvfi = place(bytes(nv_fn_info), 4)
    o_txt, s_txt = place(text, 128)
    o_c0, s_c0 = place(const0, 4)
    o_smem = o_c0

    while len(out) % 8:
        out.append(0)
    shoff = len(out)

    shdrs = [
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        (shstr_idx[".shstrtab"], 3, 0, 0, o_shs, s_shs, 0, 0, 1, 0),
        (shstr_idx[".strtab"], 3, 0, 0, o_str, s_str, 0, 0, 1, 0),
        (shstr_idx[".symtab"], 2, 0, 0, o_sym, s_sym, 2, first_global_sym_idx, 8, 24),
        (shstr_idx[".note.nv.tkinfo"], 7, 0x02000000, 0, o_tk, s_tk, 0, 0, 4, 0),
        (
            shstr_idx[".note.nv.cuinfo"],
            7,
            0x01000040,
            0,
            o_cu,
            s_cu,
            tkinfo_sec_idx,
            compat_sec_idx,
            4,
            0,
        ),
        (shstr_idx[".nv.info"], 0x70000000, 0, 0, o_nvi, s_nvi, 3, 0, 4, 0),
        (shstr_idx[".nv.compat"], 0x70000086, 0, 0, o_cmp, s_cmp, 0, 0, 4, 0),
        (
            shstr_idx[f".nv.info.{fn_name}"],
            0x70000000,
            0x40,
            0,
            o_nvfi,
            s_nvfi,
            3,
            text_sec_idx,
            4,
            0,
        ),
        (
            shstr_idx[f".text.{fn_name}"],
            1,
            0x06,
            0,
            o_txt,
            s_txt,
            3,
            fn_sym_idx,
            128,
            0,
        ),
        (
            shstr_idx[f".nv.constant0.{fn_name}"],
            1,
            0x42,
            0,
            o_c0,
            s_c0,
            0,
            text_sec_idx,
            4,
            0,
        ),
    ]
    if has_smem:
        shdrs.append(
            (
                shstr_idx[f".nv.shared.{fn_name}"],
                8,
                0x43,
                0,
                o_smem,
                smem_bytes,
                0,
                text_sec_idx,
                16,
                0,
            )
        )

    for sh in shdrs:
        out.extend(struct.pack("<IIQQQQIIQQ", *sh))

    while len(out) % 8:
        out.append(0)
    phoff = len(out)
    # Match NVIDIA ptxas SM120 ABI=8 vendor PT_PHDR / PT_LOAD layout (vaddr=0 per CUDA cubin convention)
    phdrs = [
        (6, 4, phoff, 0, 0, 0, 0, 8),  # PT_PHDR
        (1, 4, phoff, 0, 0, 0, 0, 8),  # PT_LOAD PHDR
        (1, 5, o_txt, 0, 0, s_txt, s_txt, 8),  # PT_LOAD .text (R E)
        (1, 4, o_c0, 0, 0, s_c0, s_c0, 8),  # PT_LOAD .nv.constant0 (R)
    ]
    if has_smem:
        phdrs.append((1, 6, o_smem, 0, 0, 0, smem_bytes, 8))  # PT_LOAD .nv.shared (RW)
    phnum = len(phdrs)
    ph_bytes = phnum * 56
    phdrs[0] = (6, 4, phoff, 0, 0, ph_bytes, ph_bytes, 8)
    phdrs[1] = (1, 4, phoff, 0, 0, ph_bytes, ph_bytes, 8)
    for ph in phdrs:
        out.extend(struct.pack("<IIQQQQQQ", *ph))

    e_ident = bytes(
        [0x7F, ord("E"), ord("L"), ord("F"), 2, 1, 1, 0x41, 8, 0, 0, 0, 0, 0, 0, 0]
    )
    out[:64] = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        2,  # ET_EXEC
        190,  # EM_CUDA
        1,  # EV_CURRENT
        0,  # e_entry
        phoff,
        shoff,
        0x04007802,  # EF_CUDA_SM120 (sm_120a, finalized SASS; passes nvdisasm, cuobjdump & cuModuleLoadData)
        64,
        56,
        phnum,
        64,
        len(shdrs),
        1,  # e_shstrndx = .shstrtab
    )
    return bytes(out)
