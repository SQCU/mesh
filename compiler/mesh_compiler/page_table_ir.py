# SPDX-License-Identifier: Apache-2.0
"""Unified Global Cooperative Page-Table & Wave Crossing-Slab Allocator."""

from __future__ import annotations

from .physical_types import BufferPurpose, BufferOwnership, BufferRef, BufferRole

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any


def _align_up(value: int, align: int) -> int:
    a = max(1, int(align))
    return 0 if value <= 0 else ((int(value) + a - 1) // a) * a


def _steps_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    return int(a0) <= int(b1) and int(b0) <= int(a1)


def build_happens_before_closure(
    n_steps: int,
    edges: Sequence[tuple[int, int]],
) -> dict[int, frozenset[int]]:
    """Compute exact strict transitive happens-before closure {u: frozenset(v | u ->+ v)}."""
    adj: dict[int, set[int]] = {i: set() for i in range(max(0, int(n_steps)))}
    for u, v in edges:
        ui, vi = int(u), int(v)
        if ui != vi:
            adj.setdefault(ui, set()).add(vi)
            adj.setdefault(vi, set())
    closure: dict[int, set[int]] = {u: set() for u in adj}
    for u in adj:
        stack = list(adj[u])
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj.get(cur, ()))
        closure[u] = seen
    return {u: frozenset(vs) for u, vs in closure.items()}


def _lifetimes_interfere(
    a: BufferLifetime,
    b: BufferLifetime,
    happens_before: Mapping[int, frozenset[int]] | None = None,
) -> bool:
    """Exact lifetime interference: total-order interval overlap OR partial-order non-ordering."""
    if happens_before is None:
        return _steps_overlap(a.def_step, a.last_use_step, b.def_step, b.last_use_step)
    a_steps = (int(a.def_step), *a.effective_use_steps())
    b_steps = (int(b.def_step), *b.effective_use_steps())
    a_before_b = all(int(b.def_step) in happens_before.get(s, frozenset()) for s in a_steps)
    b_before_a = all(int(a.def_step) in happens_before.get(s, frozenset()) for s in b_steps)
    return not (a_before_b or b_before_a)


def _ranges_overlap(a0: int, asz: int, b0: int, bsz: int) -> bool:
    return asz > 0 and bsz > 0 and int(a0) < int(b0) + int(bsz) and int(b0) < int(a0) + int(asz)


def _nonneg(name: str, val: int) -> int:
    if (v := int(val)) < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return v


@dataclass(frozen=True)
class BufferLifetime:
    buf_id: str | BufferRef
    size_bytes: int
    def_step: int
    last_use_step: int
    align_bytes: int = 256
    pinned: bool = False
    is_checkpoint: bool = False
    remat_cost_us: float = 0.0
    use_steps: tuple[int, ...] = ()
    role: BufferRole = BufferRole.TEMPORARY

    def __post_init__(self) -> None:
        if not self.buf_id or int(self.align_bytes) < 1 or int(self.last_use_step) < int(self.def_step):
            raise ValueError(f"Invalid BufferLifetime {self.buf_id!r}")
        if self.use_steps and any(int(u) < int(self.def_step) for u in self.use_steps):
            raise ValueError(f"BufferLifetime {self.buf_id!r} has use_step before def_step={self.def_step}")
        _nonneg("BufferLifetime.size_bytes", self.size_bytes)

    def effective_use_steps(self) -> tuple[int, ...]:
        return tuple(int(u) for u in self.use_steps) if self.use_steps else (int(self.last_use_step),)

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
    purpose: BufferPurpose
    align_bytes: int = 256

    def __post_init__(self) -> None:
        object.__setattr__(self, "purpose", BufferPurpose(self.purpose))
        if not self.scratch_id or int(self.align_bytes) < 1:
            raise ValueError(f"Invalid OpScratchSpec {self.scratch_id!r}")
        _nonneg("OpScratchSpec.op_step", self.op_step)
        _nonneg("OpScratchSpec.size_bytes", self.size_bytes)

    @property
    def aligned_size_bytes(self) -> int:
        return _align_up(self.size_bytes, self.align_bytes)


@dataclass(frozen=True)
class WaveSlabLifetime:
    slab_id: str | BufferRef
    size_bytes: int
    publish_wave: int
    max_peer_retire_wave: int
    vc_id: int = 0
    peer_mask: int = 0
    owner_op_id: str | None = None

    def qualified_id(self, program_id: str) -> BufferRef:
        symbol = self.slab_id.symbol if isinstance(self.slab_id, BufferRef) else self.slab_id
        return BufferRef(BufferOwnership.WAVE, program_id, symbol, BufferRole.SLAB)

    def __post_init__(self) -> None:
        if not self.slab_id or int(self.max_peer_retire_wave) < int(self.publish_wave):
            raise ValueError(f"Invalid WaveSlabLifetime {self.slab_id!r}")
        _nonneg("WaveSlabLifetime.size_bytes", self.size_bytes)


@dataclass(frozen=True)
class SlabOwnership:
    slab_id: str | BufferRef
    offset: int
    size_bytes: int


def bind_op_slabs(slabs: Sequence[WaveSlabLifetime], program_id: str | None,
                  offsets: Mapping[str | BufferRef, int]) -> dict[str, SlabOwnership]:
    bound: dict[str, SlabOwnership] = {}
    for slab in slabs:
        key = slab.qualified_id(program_id) if program_id is not None else slab.slab_id
        if slab.owner_op_id is not None and key in offsets:
            bound[slab.owner_op_id] = SlabOwnership(key, offsets[key], slab.size_bytes)
    return bound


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
    """Symbolic lifetime/port demands for one program projected into the global page table."""

    program_id: str
    phase_start: int
    buffer_lifetimes: tuple[BufferLifetime, ...]
    slab_lifetimes: tuple[WaveSlabLifetime, ...] = ()
    persistent_ports: tuple[PersistentStatePort, ...] = ()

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
    """Single canonical global page-table offset assignment for 1 or N cooperative programs."""

    program_ids: tuple[str, ...]
    page_bytes: int
    persistent_bytes: int
    transient_peak_bytes: int
    total_page_table_bytes: int
    unaliased_transient_bytes: int
    compression_ratio: float
    persistent_offsets: dict[str, int]
    program_role_buffer_offsets: dict[str, dict[tuple[BufferRole, str], int]]
    slab_offsets: dict[BufferRef, int]
    remat_checkpoints: tuple[BufferRef, ...]
    num_physical_slabs: int = 0
    slab_horizon_waves: int = 0

    def offsets_for_role(self, program_id: str, role: BufferRole) -> dict[str, int]:
        return {sym: off for (r, sym), off in self.program_role_buffer_offsets.get(program_id, {}).items() if r == role}

    def edge_offsets_for(self, program_id: str, user_edges: set[str] | None = None) -> dict[str, int]:
        temporary = self.offsets_for_role(program_id, BufferRole.TEMPORARY)
        user = self.offsets_for_role(program_id, BufferRole.USER_EDGE)
        for sym in temporary.keys() & user.keys():
            if user_edges is None or sym in user_edges:
                del temporary[sym]
            if user_edges is None or sym not in user_edges:
                del user[sym]
        return temporary | user

    @property
    def program_buffer_offsets(self) -> dict[str, dict[str, int]]:
        """Compatibility view for graph edges with unambiguous symbols."""
        return {pid: self.edge_offsets_for(pid) for pid in self.program_ids}

    @property
    def scratch_offsets(self) -> dict[BufferRef, int]:
        return {BufferRef(BufferOwnership.PROGRAM, pid, sym, BufferRole.SCRATCH): off
                for pid in self.program_ids for sym, off in self.scratch_for(pid).items()}

    def scratch_for(self, program_id: str) -> dict[str, int]:
        return self.offsets_for_role(program_id, BufferRole.SCRATCH)

    @property
    def peak_activation_bytes(self) -> int:
        return int(self.transient_peak_bytes)

    @property
    def unaliased_activation_bytes(self) -> int:
        return int(self.unaliased_transient_bytes)

    @property
    def checkpoint_ids(self) -> tuple[BufferRef, ...]:
        return self.remat_checkpoints

    def offset_for(self, program_id: str, buf_id: str, role: BufferRole | None = None) -> int | None:
        if role is not None:
            return self.program_role_buffer_offsets.get(program_id, {}).get((role, buf_id))
        return self.program_buffer_offsets.get(program_id, {}).get(buf_id)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            **{k: getattr(self, k) for k in ("page_bytes", "persistent_bytes", "transient_peak_bytes", "total_page_table_bytes", "unaliased_transient_bytes")},
            "program_ids": list(self.program_ids),
            "compression_ratio": round(float(self.compression_ratio), 4),
            "persistent_port_count": len(self.persistent_offsets),
            "persistent_offsets": dict(self.persistent_offsets),
            "program_buffer_counts": {k: len(v) for k, v in self.program_role_buffer_offsets.items()},
            "slab_count": len(self.slab_offsets),
            "remat_checkpoints": [(ref.program, ref.symbol) for ref in self.remat_checkpoints],
        }


@dataclass(frozen=True)
class NodePageTablePlan:
    page_table: CooperativePageTablePlan
    total_vram_bytes: int
    memory_budget_bytes: int | None
    fits_memory_budget: bool
    align_bytes: int

    @property
    def total_page_table_bytes(self) -> int:
        return int(self.page_table.total_page_table_bytes)

    @property
    def slab_offsets(self) -> dict[BufferRef, int]:
        return dict(self.page_table.slab_offsets)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "page_table": self.page_table.to_summary_dict(),
            "total_page_table_bytes": self.total_page_table_bytes,
            "total_vram_bytes": int(self.total_vram_bytes),
            "memory_budget_bytes": self.memory_budget_bytes,
            "fits_memory_budget": bool(self.fits_memory_budget),
            "slab_offsets": [(ref.program, ref.symbol, offset) for ref, offset in self.slab_offsets.items()],
            "align_bytes": int(self.align_bytes),
        }


def _pack_order(
    ordered: Sequence[BufferLifetime],
    *,
    best_fit: bool,
    happens_before: Mapping[int, frozenset[int]] | None = None,
) -> tuple[dict[str | BufferRef, tuple[int, int]], int]:
    placed: list[tuple[BufferLifetime, int, int]] = []
    assigns: dict[str | BufferRef, tuple[int, int]] = {}
    peak = 0
    for buf in ordered:
        sz, align = buf.aligned_size_bytes, max(1, int(buf.align_bytes))
        if sz == 0:
            assigns[buf.buf_id] = (0, 0)
            placed.append((buf, 0, 0))
            continue
        merged: list[tuple[int, int]] = []
        for lo, hi in sorted((o, o + osz) for oth, o, osz in placed if osz > 0 and _lifetimes_interfere(buf, oth, happens_before)):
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


def _allocate_compute_buffers(
    buffers: Sequence[BufferLifetime],
    *,
    happens_before: Mapping[int, frozenset[int]] | None = None,
) -> tuple[dict[str | BufferRef, tuple[int, int]], int]:
    if not buffers:
        return {}, 0
    keys = (
        (lambda b: (-b.aligned_size_bytes, -b.step_span, b.def_step), True),
        (lambda b: (b.def_step, -b.aligned_size_bytes, b.last_use_step), False),
        (lambda b: (b.def_step, -b.aligned_size_bytes, b.last_use_step), True),
        (lambda b: (-(b.aligned_size_bytes * max(1, b.step_span)), b.def_step), True),
    )
    return min((_pack_order(sorted(buffers, key=k), best_fit=bf, happens_before=happens_before) for k, bf in keys), key=lambda x: x[1])


def _select_remat_victim(active: Sequence[BufferLifetime], assigns: dict[str | BufferRef, tuple[int, int]], peak: int) -> BufferLifetime | None:
    elig = [b for b in active if not b.pinned and not b.is_checkpoint]
    if not elig:
        return None
    live = {st: sum(b.aligned_size_bytes for b in active if int(b.def_step) <= st <= int(b.last_use_step)) for b in active for st in (int(b.def_step), int(b.last_use_step))}
    pst = {st for st, sz in live.items() if sz == max(live.values(), default=0)}
    contrib = (
        [b for b in elig if any(int(b.def_step) <= st <= int(b.last_use_step) for st in pst)]
        or [b for b in elig if (a := assigns.get(b.buf_id)) is not None and a[0] + a[1] >= peak]
        or elig
    )
    return min(contrib, key=lambda b: (float(b.remat_cost_us), -(b.aligned_size_bytes * max(1, b.step_span)), -b.aligned_size_bytes))


def _allocate_wave_slabs(slabs: Sequence[WaveSlabLifetime], *, retire_guard_waves: int, slab_align_bytes: int = 256) -> tuple[dict[str | BufferRef, tuple[int, int, int]], int, int]:
    if not slabs:
        return {}, 0, 0
    guard = max(0, int(retire_guard_waves))
    free_at: list[int] = []
    max_sz: list[int] = []
    phys_of: dict[str | BufferRef, tuple[int, int]] = {}
    for s in sorted(slabs, key=lambda x: (int(x.publish_wave), int(x.max_peer_retire_wave), -int(x.size_bytes))):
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
    assigns = {s.slab_id: (phys_of[s.slab_id][0], offs[phys_of[s.slab_id][0]], phys_of[s.slab_id][1]) for s in slabs}
    return assigns, len(max_sz), max((hor - int(s.publish_wave) for s in slabs for _, _, hor in (assigns[s.slab_id],)), default=0)


def _verify_page_table_packing(
    buf_assigns: dict[str | BufferRef, tuple[int, int]],
    peak: int,
    buffers: Sequence[BufferLifetime],
    ckpts: set[str | BufferRef],
    slab_assigns: dict[str | BufferRef, tuple[int, int, int]],
    n_phys: int,
    slabs: Sequence[WaveSlabLifetime],
    *,
    retire_guard_waves: int,
    happens_before: Mapping[int, frozenset[int]] | None = None,
) -> tuple[bool, list[str]]:
    viols, guard = [], max(0, int(retire_guard_waves))
    bmap = {b.buf_id: b for b in buffers}
    for bid, (off, sz) in buf_assigns.items():
        if off < 0 or sz < 0 or off + sz > peak:
            viols.append(f"Bounds error for {bid!r}")
        if (lt := bmap.get(bid)) and (off % max(1, lt.align_bytes) != 0 or sz < lt.size_bytes):
            viols.append(f"Alignment/size violation for {bid!r}")
    viols.extend(f"Missing/evicted buffer {lt.buf_id!r}" for lt in buffers if lt.buf_id not in buf_assigns and (lt.buf_id not in ckpts or lt.pinned))
    placed = [(bmap[bid], off, sz) for bid, (off, sz) in buf_assigns.items() if bid in bmap]
    for i, (la, oa, sza) in enumerate(placed):
        for lb, ob, szb in placed[i + 1 :]:
            if _lifetimes_interfere(la, lb, happens_before) and _ranges_overlap(oa, sza, ob, szb):
                viols.append(f"Buffer overlap {la.buf_id!r} vs {lb.buf_id!r}")
    smap = {s.slab_id: s for s in slabs}
    for sid, (pidx, _off, hor) in slab_assigns.items():
        if pidx < 0 or (n_phys > 0 and pidx >= n_phys):
            viols.append(f"Slab {sid!r} index out of range")
        if (sl := smap.get(sid)) and hor < int(sl.max_peer_retire_wave) + guard:
            viols.append(f"Slab {sid!r} retire horizon below guard")
    viols.extend(f"Missing slab assignment {sl.slab_id!r}" for sl in slabs if sl.slab_id not in slab_assigns)
    slist = list(slab_assigns.items())
    for i, (sa_id, (pa_idx, oa, _ha)) in enumerate(slist):
        sa = smap[sa_id]
        for sb_id, (pb_idx, ob, _hb) in slist[i + 1 :]:
            sb = smap[sb_id]
            (ep, er), lp = ((int(sa.publish_wave), int(sa.max_peer_retire_wave)), int(sb.publish_wave)) if (int(sa.publish_wave), int(sa.max_peer_retire_wave)) <= (int(sb.publish_wave), int(sb.max_peer_retire_wave)) else ((int(sb.publish_wave), int(sb.max_peer_retire_wave)), int(sa.publish_wave))
            if (lp < er + guard) or (guard == 0 and lp <= ep):
                if pa_idx == pb_idx:
                    viols.append(f"Premature physical slab {pa_idx} reuse: {sa_id!r} vs {sb_id!r}")
                elif _ranges_overlap(oa, int(sa.size_bytes), ob, int(sb.size_bytes)):
                    viols.append(f"Concurrent slab byte overlap {sa_id!r} vs {sb_id!r}")
    return (not viols, viols)


def scratch_specs_to_lifetimes(specs: Sequence[OpScratchSpec]) -> tuple[BufferLifetime, ...]:
    return tuple(BufferLifetime(s.scratch_id, s.size_bytes, s.op_step, s.op_step, s.align_bytes, pinned=True, role=BufferRole.SCRATCH) for s in specs if s.size_bytes > 0)


def pack_cooperative_page_table(
    programs: Sequence[ProgramPageTableEntry],
    *,
    page_bytes: int = 4096,
    max_total_bytes: int | None = None,
    retire_guard_waves: int = 1,
    happens_before: Mapping[int, frozenset[int]] | None = None,
    strict_budget: bool = True,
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
    buffer_ids: set[BufferRef] = set()
    g_slabs: list[WaveSlabLifetime] = []
    s_by_id: dict[BufferRef, WaveSlabLifetime] = {}
    for prog in programs:
        ps = int(prog.phase_start)
        for b in prog.buffer_lifetimes:
            gid = (replace(b.buf_id, program=prog.program_id) if isinstance(b.buf_id, BufferRef) else
                   BufferRef(BufferOwnership.PROGRAM, prog.program_id, b.buf_id, b.role))
            if gid in buffer_ids:
                raise ValueError(f"Duplicate buffer {gid!r}")
            buffer_ids.add(gid)
            shifted_uses = tuple(ps + int(u) for u in b.use_steps) if b.use_steps else ()
            g_bufs.append(replace(b, buf_id=gid, def_step=ps + int(b.def_step), last_use_step=ps + int(b.last_use_step), use_steps=shifted_uses))
        for s in prog.slab_lifetimes:
            sh = replace(s, slab_id=s.qualified_id(prog.program_id), publish_wave=ps + int(s.publish_wave), max_peer_retire_wave=ps + int(s.max_peer_retire_wave))
            if sh.slab_id in s_by_id:
                raise ValueError(f"Duplicate slab {sh.slab_id!r}")
            g_slabs.append(sh)
            s_by_id[sh.slab_id] = sh
    unaliased = sum(b.aligned_size_bytes for b in g_bufs)
    guard = max(0, int(retire_guard_waves))
    # Joint spacetime arena: lower wave slabs as pinned BufferLifetimes so non-overlapping
    # compute buffers and transport slabs share arena offsets inside max_total_bytes.
    slab_lts: list[BufferLifetime] = []
    for s in g_slabs:
        pub = int(s.publish_wave)
        ret = int(s.max_peer_retire_wave)
        end_w = max(pub, ret + guard - 1) if guard > 0 else max(pub, ret)
        slab_al = max(256, page_sz)
        slab_lts.append(BufferLifetime(s.slab_id, max(slab_al, _align_up(s.size_bytes, slab_al)), pub, end_w, slab_al, pinned=True))
    all_joint = list(g_bufs) + slab_lts
    active, remat = list(all_joint), list[BufferRef]()
    joint_assigns, peak = _allocate_compute_buffers(active, happens_before=happens_before)
    max_act_b = max(0, int(max_total_bytes) - p_bytes) if max_total_bytes is not None else None
    if max_act_b is not None:
        while (_align_up(peak, page_sz) if peak > 0 else 0) > max_act_b and (victim := _select_remat_victim(active, joint_assigns, peak)) is not None:
            remat.append(victim.buf_id)
            active = [b for b in active if b.buf_id != victim.buf_id]
            joint_assigns, peak = _allocate_compute_buffers(active, happens_before=happens_before)
    buf_assigns = {bid: v for bid, v in joint_assigns.items() if bid.owner == BufferOwnership.PROGRAM}
    slab_off_to_idx: dict[int, int] = {}
    slab_assigns: dict[str | BufferRef, tuple[int, int, int]] = {}
    for s in g_slabs:
        soff, _ssz = joint_assigns[s.slab_id]
        pidx = slab_off_to_idx.setdefault(int(soff), len(slab_off_to_idx))
        slab_assigns[s.slab_id] = (pidx, int(soff), int(s.max_peer_retire_wave) + guard)
    n_phys = len(slab_off_to_idx)
    hor = max((int(s.max_peer_retire_wave) + guard - int(s.publish_wave) for s in g_slabs), default=0)
    ok, viols = _verify_page_table_packing(
        joint_assigns, peak, all_joint, set(remat), slab_assigns, n_phys, g_slabs,
        retire_guard_waves=retire_guard_waves, happens_before=happens_before,
    )
    if not ok:
        raise RuntimeError("CooperativePageTablePlan verification failed: " + "; ".join(viols))
    pb_offs: dict[str, dict[tuple[BufferRole, str], int]] = {p.program_id: {} for p in programs}
    for gid, (off, _sz) in buf_assigns.items():
        pb_offs[gid.program][gid.role, gid.symbol] = p_bytes + int(off)
    t_peak = _align_up(peak, page_sz) if peak > 0 else 0
    total_pt = p_bytes + t_peak
    if strict_budget and max_total_bytes is not None and total_pt > int(max_total_bytes):
        raise ValueError(f"CooperativePageTablePlan exceeded max_total_bytes ({total_pt} > {int(max_total_bytes)})")
    s_offs = {sid: p_bytes + int(off) for sid, (_pidx, off, _hor) in slab_assigns.items()}
    ratio = 1.0 if (unaliased == 0 and t_peak == 0) else float(unaliased) / float(max(1, t_peak))
    return CooperativePageTablePlan(tuple(p.program_id for p in programs), page_sz, p_bytes, t_peak, total_pt, unaliased, ratio, p_offs, pb_offs, s_offs, tuple(remat), n_phys, hor)


def pack_node_page_table(
    programs: Sequence[ProgramPageTableEntry], *, memory_budget_bytes: int | None = None, weight_bytes: int = 0,
    kv_cache_bytes: int = 0, align: int = 256, page_bytes: int = 4096,
    retire_guard_waves: int = 1, detached_head_bytes: int = 0, fixed_runtime_bytes: int = 0,
) -> NodePageTablePlan:
    align_i, page_sz = int(align), int(page_bytes)
    if align_i < 1 or page_sz < 256:
        raise ValueError(f"Invalid align={align} or page_bytes={page_bytes}")
    fixed_non_pt = sum(_nonneg(nm, v) for nm, v in (("weight_bytes", weight_bytes), ("kv_cache_bytes", kv_cache_bytes), ("detached_head_bytes", detached_head_bytes), ("fixed_runtime_bytes", fixed_runtime_bytes)))
    budget = _nonneg("memory_budget_bytes", memory_budget_bytes) if memory_budget_bytes is not None else None
    remat_cap = max(0, budget - fixed_non_pt) if budget is not None else None
    coop = pack_cooperative_page_table(programs, page_bytes=page_sz, max_total_bytes=remat_cap, retire_guard_waves=retire_guard_waves)
    total_vram = fixed_non_pt + coop.total_page_table_bytes
    fits = True if budget is None else total_vram <= budget
    if not fits:
        raise ValueError(f"Coupled VRAM capacity exceeded by {total_vram - (budget or 0)} bytes ({total_vram} > {budget})")
    return NodePageTablePlan(coop, total_vram, budget, fits, align_i)


__all__ = [
    "BufferLifetime", "CooperativePageTablePlan", "NodePageTablePlan",
    "OpScratchSpec", "PersistentStatePort", "ProgramPageTableEntry",
    "WaveSlabLifetime", "build_happens_before_closure", "pack_cooperative_page_table",
    "pack_node_page_table", "scratch_specs_to_lifetimes",
]
