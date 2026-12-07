# SPDX-License-Identifier: Apache-2.0
"""Unified Interval-Graph Page-Table & Wave Crossing-Slab Arena Solver."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any


def _align_up(value: int, align: int) -> int:
    a = max(1, int(align))
    return 0 if value <= 0 else ((int(value) + a - 1) // a) * a


def _steps_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    return int(a0) <= int(b1) and int(b0) <= int(a1)


def _ranges_overlap(a0: int, asz: int, b0: int, bsz: int) -> bool:
    return asz > 0 and bsz > 0 and int(a0) < int(b0) + int(bsz) and int(b0) < int(a0) + int(asz)


def _nonneg(name: str, val: int) -> int:
    if (v := int(val)) < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return v


@dataclass(frozen=True)
class BufferLifetime:
    buf_id: str
    size_bytes: int
    def_step: int
    last_use_step: int
    align_bytes: int = 256
    pinned: bool = False
    is_checkpoint: bool = False
    remat_cost_us: float = 0.0

    def __post_init__(self) -> None:
        if not self.buf_id or int(self.align_bytes) < 1 or int(self.last_use_step) < int(self.def_step):
            raise ValueError(f"Invalid BufferLifetime {self.buf_id!r}")
        _nonneg("BufferLifetime.size_bytes", self.size_bytes)

    @property
    def aligned_size_bytes(self) -> int:
        return _align_up(self.size_bytes, self.align_bytes)

    @property
    def step_span(self) -> int:
        return int(self.last_use_step) - int(self.def_step)


@dataclass(frozen=True)
class OpScratchSpec:
    scratch_id: str
    op_step: int
    size_bytes: int
    purpose: str
    align_bytes: int = 256

    def __post_init__(self) -> None:
        if not self.scratch_id or int(self.align_bytes) < 1:
            raise ValueError(f"Invalid OpScratchSpec {self.scratch_id!r}")
        _nonneg("OpScratchSpec.op_step", self.op_step)
        _nonneg("OpScratchSpec.size_bytes", self.size_bytes)

    @property
    def aligned_size_bytes(self) -> int:
        return _align_up(self.size_bytes, self.align_bytes)


@dataclass(frozen=True)
class WaveSlabLifetime:
    slab_id: str
    size_bytes: int
    publish_wave: int
    max_peer_retire_wave: int
    vc_id: int = 0
    peer_mask: int = 0

    def __post_init__(self) -> None:
        if not self.slab_id or int(self.max_peer_retire_wave) < int(self.publish_wave):
            raise ValueError(f"Invalid WaveSlabLifetime {self.slab_id!r}")
        _nonneg("WaveSlabLifetime.size_bytes", self.size_bytes)


@dataclass(frozen=True)
class ArenaSlotAssignment:
    buf_id: str
    slot_index: int
    byte_offset: int
    size_bytes: int
    start_step: int
    end_step: int


@dataclass(frozen=True)
class WaveSlabSlotAssignment:
    slab_id: str
    physical_slab_idx: int
    byte_offset: int
    publish_wave: int
    retire_horizon_wave: int


@dataclass(frozen=True)
class WaveArenaPlan:
    buffer_slots: tuple[ArenaSlotAssignment, ...]
    slab_slots: tuple[WaveSlabSlotAssignment, ...]
    peak_activation_bytes: int
    unaliased_activation_bytes: int
    num_physical_slabs: int
    slab_horizon_waves: int
    checkpoint_ids: tuple[str, ...]

    @property
    def compression_ratio(self) -> float:
        return 1.0 if self.peak_activation_bytes <= 0 else float(self.unaliased_activation_bytes) / float(self.peak_activation_bytes)

    def slot_for_buffer(self, buf_id: str) -> ArenaSlotAssignment | None:
        return next((s for s in self.buffer_slots if s.buf_id == buf_id), None)

    def slot_for_slab(self, slab_id: str) -> WaveSlabSlotAssignment | None:
        return next((s for s in self.slab_slots if s.slab_id == slab_id), None)


@dataclass(frozen=True)
class PersistentStatePort:
    port_id: str
    in_edge: str
    out_edge: str
    size_bytes: int
    align_bytes: int = 256
    is_kv_cache: bool = False
    step_cursor_edge: str | None = None

    def __post_init__(self) -> None:
        if not (self.port_id and self.in_edge and self.out_edge) or int(self.align_bytes) < 1:
            raise ValueError(f"Invalid PersistentStatePort {self.port_id!r}")
        _nonneg("PersistentStatePort.size_bytes", self.size_bytes)

    @property
    def aligned_size_bytes(self) -> int:
        return _align_up(self.size_bytes, self.align_bytes)


@dataclass(frozen=True)
class ProgramPageTableEntry:
    program_id: str
    phase_start: int
    buffer_lifetimes: tuple[BufferLifetime, ...]
    slab_lifetimes: tuple[WaveSlabLifetime, ...] = ()
    persistent_ports: tuple[PersistentStatePort, ...] = ()
    arena_plan: WaveArenaPlan | None = None

    def __post_init__(self) -> None:
        if not self.program_id:
            raise ValueError("ProgramPageTableEntry.program_id must be non-empty")
        _nonneg("ProgramPageTableEntry.phase_start", self.phase_start)

    @property
    def phase_span(self) -> int:
        return max((int(b.last_use_step) + 1 for b in self.buffer_lifetimes), default=1)

    @property
    def phase_end(self) -> int:
        return int(self.phase_start) + self.phase_span - 1


@dataclass(frozen=True)
class CooperativePageTablePlan:
    program_ids: tuple[str, ...]
    page_bytes: int
    persistent_bytes: int
    transient_peak_bytes: int
    total_page_table_bytes: int
    unaliased_transient_bytes: int
    compression_ratio: float
    persistent_offsets: dict[str, int]
    program_buffer_offsets: dict[str, dict[str, int]]
    slab_offsets: dict[str, int]
    remat_checkpoints: tuple[str, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            **{k: getattr(self, k) for k in ("page_bytes", "persistent_bytes", "transient_peak_bytes", "total_page_table_bytes", "unaliased_transient_bytes")},
            "program_ids": list(self.program_ids),
            "compression_ratio": round(float(self.compression_ratio), 4),
            "persistent_port_count": len(self.persistent_offsets),
            "persistent_offsets": dict(self.persistent_offsets),
            "program_buffer_counts": {k: len(v) for k, v in self.program_buffer_offsets.items()},
            "slab_count": len(self.slab_offsets),
            "remat_checkpoints": list(self.remat_checkpoints),
        }


@dataclass(frozen=True)
class NodePageTablePlan:
    page_table: CooperativePageTablePlan
    total_page_table_bytes: int
    total_vram_bytes: int
    memory_budget_bytes: int | None
    fits_memory_budget: bool
    slab_offsets: dict[str, int]
    align_bytes: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "page_table": self.page_table.to_summary_dict(),
            "total_page_table_bytes": int(self.total_page_table_bytes),
            "total_vram_bytes": int(self.total_vram_bytes),
            "memory_budget_bytes": self.memory_budget_bytes,
            "fits_memory_budget": bool(self.fits_memory_budget),
            "slab_offsets": dict(self.slab_offsets),
            "align_bytes": int(self.align_bytes),
        }


def _pack_order(ordered: Sequence[BufferLifetime], *, best_fit: bool) -> tuple[dict[str, tuple[int, int]], int]:
    placed: list[tuple[BufferLifetime, int, int]] = []
    assigns: dict[str, tuple[int, int]] = {}
    peak = 0
    for buf in ordered:
        sz, align = buf.aligned_size_bytes, max(1, int(buf.align_bytes))
        if sz == 0:
            assigns[buf.buf_id] = (0, 0)
            placed.append((buf, 0, 0))
            continue
        merged: list[tuple[int, int]] = []
        for lo, hi in sorted((o, o + osz) for oth, o, osz in placed if osz > 0 and _steps_overlap(buf.def_step, buf.last_use_step, oth.def_step, oth.last_use_step)):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        cur, chosen, best_w = 0, None, None
        for lo, hi in merged:
            cand = _align_up(cur, align)
            if cand + sz <= lo:
                if not best_fit:
                    chosen = cand
                    break
                if best_w is None or (lo - cand - sz, cand) < (best_w, chosen or 0):
                    best_w, chosen = lo - cand - sz, cand
            cur = max(cur, hi)
        off = _align_up(cur, align) if chosen is None else chosen
        assigns[buf.buf_id] = (off, sz)
        placed.append((buf, off, sz))
        peak = max(peak, off + sz)
    return assigns, peak


def _allocate_compute_buffers(buffers: Sequence[BufferLifetime]) -> tuple[tuple[ArenaSlotAssignment, ...], int]:
    if not buffers:
        return (), 0
    keys = (
        (lambda b: (-b.aligned_size_bytes, -b.step_span, b.def_step, b.buf_id), True),
        (lambda b: (b.def_step, -b.aligned_size_bytes, b.last_use_step, b.buf_id), False),
        (lambda b: (b.def_step, -b.aligned_size_bytes, b.last_use_step, b.buf_id), True),
        (lambda b: (-(b.aligned_size_bytes * max(1, b.step_span)), b.def_step, b.buf_id), True),
    )
    assigns, peak = min((_pack_order(sorted(buffers, key=k), best_fit=bf) for k, bf in keys), key=lambda x: x[1])
    off_idx = {o: i for i, o in enumerate(sorted({o for o, _ in assigns.values()}))}
    return tuple(
        ArenaSlotAssignment(b.buf_id, off_idx[assigns[b.buf_id][0]], assigns[b.buf_id][0], assigns[b.buf_id][1], int(b.def_step), int(b.last_use_step))
        for b in buffers
    ), peak


def _select_remat_victim(active: Sequence[BufferLifetime], slots: Sequence[ArenaSlotAssignment], peak: int) -> BufferLifetime | None:
    elig = [b for b in active if not b.pinned and not b.is_checkpoint]
    if not elig:
        return None
    live = {st: sum(b.aligned_size_bytes for b in active if int(b.def_step) <= st <= int(b.last_use_step)) for b in active for st in (int(b.def_step), int(b.last_use_step))}
    pst = {st for st, sz in live.items() if sz == max(live.values(), default=0)}
    contrib = (
        [b for b in elig if any(int(b.def_step) <= st <= int(b.last_use_step) for st in pst)]
        or [b for b in elig if b.buf_id in {s.buf_id for s in slots if s.byte_offset + s.size_bytes >= peak}]
        or elig
    )
    return min(contrib, key=lambda b: (float(b.remat_cost_us), -(b.aligned_size_bytes * max(1, b.step_span)), -b.aligned_size_bytes, b.buf_id))


def _allocate_wave_slabs(slabs: Sequence[WaveSlabLifetime], *, retire_guard_waves: int, slab_align_bytes: int = 256) -> tuple[tuple[WaveSlabSlotAssignment, ...], int, int]:
    if not slabs:
        return (), 0, 0
    guard = max(0, int(retire_guard_waves))
    free_at: list[int] = []
    max_sz: list[int] = []
    phys_of: dict[str, tuple[int, int]] = {}
    for s in sorted(slabs, key=lambda x: (int(x.publish_wave), int(x.max_peer_retire_wave), -int(x.size_bytes), x.slab_id)):
        pub, hor, sz = int(s.publish_wave), int(s.max_peer_retire_wave) + guard, _align_up(s.size_bytes, slab_align_bytes)
        nxt = max(hor, pub + 1)
        if (cands := [((0 if max_sz[i] >= sz else 1, abs(max_sz[i] - sz), i), i) for i, rdy in enumerate(free_at) if pub >= rdy]):
            idx = min(cands)[1]
            free_at[idx], max_sz[idx] = nxt, max(max_sz[idx], sz)
        else:
            idx = len(free_at)
            free_at.append(nxt)
            max_sz.append(sz)
        phys_of[s.slab_id] = (idx, hor)
    offs, cur = [], 0
    for sz in max_sz:
        offs.append(cur)
        cur += max(slab_align_bytes, sz)
    assigns = tuple(
        WaveSlabSlotAssignment(s.slab_id, phys_of[s.slab_id][0], offs[phys_of[s.slab_id][0]], int(s.publish_wave), phys_of[s.slab_id][1])
        for s in slabs
    )
    return assigns, len(max_sz), max((a.retire_horizon_wave - a.publish_wave for a in assigns), default=0)


def pass_allocate_wave_arena_slots(
    buffer_lifetimes: Sequence[BufferLifetime],
    slab_lifetimes: Sequence[WaveSlabLifetime] = (),
    *,
    retire_guard_waves: int = 1,
    max_activation_bytes: int | None = None,
) -> WaveArenaPlan:
    bufs, slabs = list(buffer_lifetimes), list(slab_lifetimes)
    if len({b.buf_id for b in bufs}) != len(bufs) or len({s.slab_id for s in slabs}) != len(slabs):
        raise ValueError("Duplicate buf_id or slab_id")
    unaliased, active, remat = sum(b.aligned_size_bytes for b in bufs), list(bufs), []
    slots, peak = _allocate_compute_buffers(active)
    if max_activation_bytes is not None:
        while peak > max(0, int(max_activation_bytes)) and (victim := _select_remat_victim(active, slots, peak)) is not None:
            remat.append(victim.buf_id)
            active = [b for b in active if b.buf_id != victim.buf_id]
            slots, peak = _allocate_compute_buffers(active)
    s_slots, n_phys, hor = _allocate_wave_slabs(slabs, retire_guard_waves=retire_guard_waves)
    return WaveArenaPlan(slots, s_slots, peak, unaliased, n_phys, hor, tuple(remat))


def verify_wave_slab_safety(
    plan: WaveArenaPlan,
    buffer_lifetimes: Sequence[BufferLifetime],
    slab_lifetimes: Sequence[WaveSlabLifetime] = (),
    *,
    retire_guard_waves: int = 1,
) -> tuple[bool, list[str]]:
    viols, guard = [], max(0, int(retire_guard_waves))
    bmap, smap, ckpts = {b.buf_id: b for b in buffer_lifetimes}, {}, set(plan.checkpoint_ids)
    for s in plan.buffer_slots:
        if s.buf_id in smap:
            viols.append(f"Duplicate ArenaSlotAssignment {s.buf_id!r}")
            continue
        smap[s.buf_id], lt = s, bmap.get(s.buf_id)
        if s.byte_offset < 0 or s.size_bytes < 0 or s.byte_offset + s.size_bytes > plan.peak_activation_bytes:
            viols.append(f"Bounds error for {s.buf_id!r}")
        if lt and (s.byte_offset % max(1, lt.align_bytes) != 0 or s.size_bytes < lt.size_bytes or s.start_step > lt.def_step or s.end_step < lt.last_use_step):
            viols.append(f"Invariant violation for {s.buf_id!r}")
    viols.extend(f"Missing/evicted buffer {lt.buf_id!r}" for lt in buffer_lifetimes if lt.buf_id not in smap and (lt.buf_id not in ckpts or lt.pinned))
    bs = list(plan.buffer_slots)
    for i, a in enumerate(bs):
        a0, a1 = (bmap[a.buf_id].def_step, bmap[a.buf_id].last_use_step) if a.buf_id in bmap else (a.start_step, a.end_step)
        for b in bs[i + 1 :]:
            b0, b1 = (bmap[b.buf_id].def_step, bmap[b.buf_id].last_use_step) if b.buf_id in bmap else (b.start_step, b.end_step)
            if _steps_overlap(a0, a1, b0, b1) and _ranges_overlap(a.byte_offset, a.size_bytes, b.byte_offset, b.size_bytes):
                viols.append(f"Compute buffer overlap {a.buf_id!r} vs {b.buf_id!r}")
    sl_map, ss_map = {s.slab_id: s for s in slab_lifetimes}, {}
    for ss in plan.slab_slots:
        if ss.slab_id in ss_map:
            viols.append(f"Duplicate WaveSlabSlotAssignment {ss.slab_id!r}")
            continue
        ss_map[ss.slab_id] = ss
        if ss.physical_slab_idx < 0 or (plan.num_physical_slabs > 0 and ss.physical_slab_idx >= plan.num_physical_slabs):
            viols.append(f"Slab {ss.slab_id!r} index out of range")
        if (sl := sl_map.get(ss.slab_id)) and ss.retire_horizon_wave < int(sl.max_peer_retire_wave) + guard:
            viols.append(f"Slab {ss.slab_id!r} retire horizon below guard")
    viols.extend(f"Missing WaveSlabSlotAssignment {sl.slab_id!r}" for sl in slab_lifetimes if sl.slab_id not in ss_map)
    ssl = list(plan.slab_slots)
    for i, sa in enumerate(ssl):
        pa, ra, sza = (int(sl_map[sa.slab_id].publish_wave), int(sl_map[sa.slab_id].max_peer_retire_wave), int(sl_map[sa.slab_id].size_bytes)) if sa.slab_id in sl_map else (int(sa.publish_wave), int(sa.retire_horizon_wave) - guard, 0)
        for sb in ssl[i + 1 :]:
            pb, rb, szb = (int(sl_map[sb.slab_id].publish_wave), int(sl_map[sb.slab_id].max_peer_retire_wave), int(sl_map[sb.slab_id].size_bytes)) if sb.slab_id in sl_map else (int(sb.publish_wave), int(sb.retire_horizon_wave) - guard, 0)
            (ep, er), lp = ((pa, ra), pb) if (pa, ra) <= (pb, rb) else ((pb, rb), pa)
            if (lp < er + guard) or (guard == 0 and lp <= ep):
                if sa.physical_slab_idx == sb.physical_slab_idx:
                    viols.append(f"Premature physical slab {sa.physical_slab_idx} reuse: {sa.slab_id!r} vs {sb.slab_id!r}")
                elif _ranges_overlap(sa.byte_offset, sza, sb.byte_offset, szb):
                    viols.append(f"Concurrent slab byte overlap {sa.slab_id!r} vs {sb.slab_id!r}")
    return (not viols, viols)


def infer_op_scratch_specs(
    op_step: int, op_id: str, lowering_isa_value: str, *, batch: int = 1, m: int = 0, n: int = 0,
    d_state: int = 0, head_dim: int = 0, q_len: int = 0, split_factor: int = 1,
    needs_gate_up_scratch: bool = False, needs_fa4_lse_scratch: bool = False,
    is_attention: bool = False, align_bytes: int = 256,
) -> tuple[OpScratchSpec, ...]:
    isa, b, sf = lowering_isa_value.strip().lower(), max(1, int(batch)), max(1, int(split_factor))
    eff_q, eff_hd = (q_len if q_len > 0 else m), (head_dim if head_dim > 0 else n)
    sr_attn = isa == "apple_air_split_reduce" and (is_attention or (m <= 0 and n <= 0 and q_len > 0 and head_dim > 0))
    split_kv = isa in ("sm120_tc_splitkv_fa", "apple_air_nax_attn") or sr_attn
    split_k = isa in ("sm120_tc_jit_splitk", "apple_air_nax_codec") or (isa == "apple_air_split_reduce" and not sr_attn)
    c2_chunk = isa in ("sm120_c2_chunked", "apple_air_c2_chunked") and sf > 1 and d_state > 0
    rules = (
        (split_k and sf > 1 and m > 0 and n > 0, "splitk_partial", b * sf * m * n * 4),
        (c2_chunk, "c2_chunk_a", b * sf * d_state * 4),
        (c2_chunk, "c2_chunk_b", b * sf * d_state * 4),
        (split_kv and sf > 1 and eff_q > 0 and eff_hd > 0, "splitkv_partial", b * sf * eff_q * eff_hd * 4),
        (split_kv and sf > 1 and eff_q > 0 and eff_hd > 0, "splitkv_lse", b * sf * eff_q * 4),
        (needs_gate_up_scratch and m > 0 and n > 0, "gate_up_scratch", b * m * n * 2),
        (needs_fa4_lse_scratch and eff_q > 0, "fa4_lse", b * eff_q * 4),
    )
    return tuple(OpScratchSpec(f"__scratch_{op_id}_{p}", int(op_step), int(sz), p, int(align_bytes)) for ok, p, sz in rules if ok)


def scratch_specs_to_lifetimes(specs: Sequence[OpScratchSpec]) -> tuple[BufferLifetime, ...]:
    return tuple(BufferLifetime(s.scratch_id, s.size_bytes, s.op_step, s.op_step, s.align_bytes, pinned=True) for s in specs if s.size_bytes > 0)


def _try_reuse_allocated_arenas(
    programs: Sequence[ProgramPageTableEntry],
    g_bufs: Sequence[BufferLifetime],
    g_slabs: Sequence[WaveSlabLifetime],
    *,
    max_activation_bytes: int | None,
    retire_guard_waves: int,
) -> WaveArenaPlan | None:
    if not g_bufs and not g_slabs:
        return WaveArenaPlan((), (), 0, 0, 0, 0, ())
    if not programs or any(p.arena_plan is None for p in programs):
        return None
    if len(programs) > 1 and (g_slabs or any(_steps_overlap(pa.phase_start, pa.phase_end, pb.phase_start, pb.phase_end) for i, pa in enumerate(programs) for pb in programs[i + 1 :])):
        return None
    raw_slots: list[ArenaSlotAssignment] = []
    raw_slabs: list[WaveSlabSlotAssignment] = []
    peak = unaliased = n_phys = hor = 0
    ckpts: list[str] = []
    for prog in programs:
        ap = prog.arena_plan
        if ap is None:
            return None
        ps = int(prog.phase_start)
        peak, unaliased = max(peak, int(ap.peak_activation_bytes)), unaliased + int(ap.unaliased_activation_bytes)
        n_phys, hor = max(n_phys, int(ap.num_physical_slabs)), max(hor, int(ap.slab_horizon_waves))
        ckpts.extend(f"{prog.program_id}::{cid}" for cid in ap.checkpoint_ids)
        raw_slots.extend(
            ArenaSlotAssignment(f"{prog.program_id}::{sl.buf_id}", sl.slot_index, int(sl.byte_offset), int(sl.size_bytes), ps + int(sl.start_step), ps + int(sl.end_step))
            for sl in ap.buffer_slots
        )
        raw_slabs.extend(
            WaveSlabSlotAssignment(f"{prog.program_id}::{ss.slab_id}", int(ss.physical_slab_idx), int(ss.byte_offset), ps + int(ss.publish_wave), ps + int(ss.retire_horizon_wave))
            for ss in ap.slab_slots
        )
    if max_activation_bytes is not None and peak > max(0, int(max_activation_bytes)):
        return None
    off_idx = {o: i for i, o in enumerate(sorted({s.byte_offset for s in raw_slots}))}
    cand = WaveArenaPlan(tuple(replace(s, slot_index=off_idx[s.byte_offset]) for s in raw_slots), tuple(raw_slabs), peak, unaliased, n_phys, hor, tuple(ckpts))
    ok, _ = verify_wave_slab_safety(cand, g_bufs, g_slabs, retire_guard_waves=retire_guard_waves)
    return cand if ok else None


def pack_cooperative_page_table(
    programs: Sequence[ProgramPageTableEntry], *, page_bytes: int = 4096, max_total_bytes: int | None = None, retire_guard_waves: int = 1
) -> CooperativePageTablePlan:
    page_sz = int(page_bytes)
    if page_sz < 256 or len({p.program_id for p in programs}) != len(programs):
        raise ValueError("Invalid page_bytes or duplicate program_id")
    p_order: list[str] = []
    p_sz: dict[str, int] = {}
    p_al: dict[str, int] = {}
    for prog in programs:
        for port in prog.persistent_ports:
            sz, al = int(port.size_bytes), max(int(port.align_bytes), 256)
            if port.port_id in p_sz and p_sz[port.port_id] != sz:
                raise ValueError(f"Conflicting size_bytes for persistent port {port.port_id!r}")
            if port.port_id not in p_sz:
                p_order.append(port.port_id)
            p_sz[port.port_id], p_al[port.port_id] = sz, max(p_al.get(port.port_id, 256), al)
    p_offs: dict[str, int] = {}
    cur = 0
    for pid in p_order:
        p_offs[pid] = off = _align_up(cur, p_al[pid])
        cur = off + _align_up(p_sz[pid], p_al[pid]) if p_sz[pid] > 0 else cur
    p_bytes = _align_up(cur, page_sz)
    g_bufs: list[BufferLifetime] = []
    b_orig: dict[str, tuple[str, str]] = {}
    g_slabs: list[WaveSlabLifetime] = []
    s_by_id: dict[str, WaveSlabLifetime] = {}
    for prog in programs:
        ps = int(prog.phase_start)
        for b in prog.buffer_lifetimes:
            gid = f"{prog.program_id}::{b.buf_id}"
            if gid in b_orig:
                raise ValueError(f"Duplicate buffer {gid!r}")
            b_orig[gid] = (prog.program_id, b.buf_id)
            g_bufs.append(replace(b, buf_id=gid, def_step=ps + int(b.def_step), last_use_step=ps + int(b.last_use_step)))
        for s in prog.slab_lifetimes:
            sh = replace(s, slab_id=f"{prog.program_id}::{s.slab_id}", publish_wave=ps + int(s.publish_wave), max_peer_retire_wave=ps + int(s.max_peer_retire_wave))
            g_slabs.append(sh)
            s_by_id[sh.slab_id] = sh
    max_act_b = max(0, int(max_total_bytes) - p_bytes) if max_total_bytes is not None else None
    arena = _try_reuse_allocated_arenas(programs, g_bufs, g_slabs, max_activation_bytes=max_act_b, retire_guard_waves=retire_guard_waves)
    if arena is None:
        arena = pass_allocate_wave_arena_slots(g_bufs, g_slabs, retire_guard_waves=retire_guard_waves, max_activation_bytes=max_act_b)
        ok, viols = verify_wave_slab_safety(arena, g_bufs, g_slabs, retire_guard_waves=retire_guard_waves)
        if not ok:
            raise RuntimeError("CooperativePageTablePlan verification failed: " + "; ".join(viols))
    pb_offs: dict[str, dict[str, int]] = {p.program_id: {} for p in programs}
    for sl in arena.buffer_slots:
        pid, orig = b_orig[sl.buf_id]
        pb_offs[pid][orig] = p_bytes + int(sl.byte_offset)
    t_peak = _align_up(arena.peak_activation_bytes, page_sz)
    s_base = p_bytes + t_peak
    s_offs = {ss.slab_id: s_base + int(ss.byte_offset) for ss in arena.slab_slots}
    s_end = max((int(ss.byte_offset) + max(256, _align_up(s_by_id[ss.slab_id].size_bytes, 256)) for ss in arena.slab_slots), default=0)
    unaliased = int(arena.unaliased_activation_bytes)
    ratio = 1.0 if (unaliased == 0 and t_peak == 0) else float(unaliased) / float(max(1, t_peak))
    return CooperativePageTablePlan(tuple(p.program_id for p in programs), page_sz, p_bytes, t_peak, s_base + _align_up(s_end, page_sz), unaliased, ratio, p_offs, pb_offs, s_offs, arena.checkpoint_ids)


def pack_node_page_table(
    programs: Sequence[ProgramPageTableEntry], *, memory_budget_bytes: int | None = None, weight_bytes: int = 0,
    kv_cache_bytes: int = 0, align: int = 256, page_bytes: int = 4096,
    retire_guard_waves: int = 1, detached_head_bytes: int = 0, fixed_runtime_bytes: int = 0,
    allow_remat: bool = False,
) -> NodePageTablePlan:
    align_i, page_sz = int(align), int(page_bytes)
    if align_i < 1 or page_sz < 256:
        raise ValueError(f"Invalid align={align} or page_bytes={page_bytes}")
    fixed_non_pt = sum(_nonneg(nm, v) for nm, v in (("weight_bytes", weight_bytes), ("kv_cache_bytes", kv_cache_bytes), ("detached_head_bytes", detached_head_bytes), ("fixed_runtime_bytes", fixed_runtime_bytes)))
    budget = _nonneg("memory_budget_bytes", memory_budget_bytes) if memory_budget_bytes is not None else None
    remat_cap = max(0, budget - fixed_non_pt) if (allow_remat and budget is not None) else None
    coop = pack_cooperative_page_table(programs, page_bytes=page_sz, max_total_bytes=remat_cap, retire_guard_waves=retire_guard_waves)
    total_vram = fixed_non_pt + coop.total_page_table_bytes
    fits = True if budget is None else total_vram <= budget
    if not fits:
        raise ValueError(f"Coupled VRAM capacity exceeded by {total_vram - (budget or 0)} bytes ({total_vram} > {budget})")
    return NodePageTablePlan(coop, coop.total_page_table_bytes, total_vram, budget, fits, dict(coop.slab_offsets), align_i)


__all__ = [
    "ArenaSlotAssignment", "BufferLifetime", "CooperativePageTablePlan",
    "NodePageTablePlan", "OpScratchSpec", "PersistentStatePort",
    "ProgramPageTableEntry", "WaveArenaPlan", "WaveSlabLifetime", "WaveSlabSlotAssignment",
    "infer_op_scratch_specs", "pack_cooperative_page_table", "pack_node_page_table",
    "pass_allocate_wave_arena_slots", "scratch_specs_to_lifetimes", "verify_wave_slab_safety",
]
