# SPDX-License-Identifier: Apache-2.0
"""Unified Interval-Graph Page-Table, Wave Crossing-Slab & Coupled VRAM Capacity Solver."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .codec_algebra import CodecExpr
    from .compiled_plan import ScopedWorkspacePlan
    from .placement_ir import DeviceMesh
    from .tile_monoid_ir import ConcurrentTileTransferSchedule, FabricTileTransferSchedule, TileTransferGraph

_KEQV_SLOT_BYTES: dict[str, int] = {"keqv_had6_v1": 400, "keqv_bs46_v1": 304, "keqv_kalomaze_v1": 264}
_SW_SLOT_BYTES: dict[str, int] = {"sw_had6_v1": 400, "sw_had4_v1": 272}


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


def _cfg_get(pri: Any, fb: Any, *keys: str, default: Any = None) -> Any:
    for obj in (pri, fb):
        if obj is not None:
            for k in keys:
                if (v := obj.get(k) if isinstance(obj, Mapping) else getattr(obj, k, None)) is not None:
                    return v
    return default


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
            "program_ids": list(self.program_ids), "compression_ratio": round(float(self.compression_ratio), 4),
            "persistent_port_count": len(self.persistent_offsets), "persistent_offsets": dict(self.persistent_offsets),
            "program_buffer_counts": {k: len(v) for k, v in self.program_buffer_offsets.items()},
            "slab_count": len(self.slab_offsets), "remat_checkpoints": list(self.remat_checkpoints),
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
    return tuple(ArenaSlotAssignment(b.buf_id, off_idx[assigns[b.buf_id][0]], assigns[b.buf_id][0], assigns[b.buf_id][1], int(b.def_step), int(b.last_use_step)) for b in buffers), peak


def _select_remat_victim(active: Sequence[BufferLifetime], slots: Sequence[ArenaSlotAssignment], peak: int) -> BufferLifetime | None:
    elig = [b for b in active if not b.pinned and not b.is_checkpoint]
    if not elig:
        return None
    live = {st: sum(b.aligned_size_bytes for b in active if int(b.def_step) <= st <= int(b.last_use_step)) for b in active for st in (int(b.def_step), int(b.last_use_step))}
    pst = {st for st, sz in live.items() if sz == max(live.values(), default=0)}
    contrib = [b for b in elig if any(int(b.def_step) <= st <= int(b.last_use_step) for st in pst)] or [b for b in elig if b.buf_id in {s.buf_id for s in slots if s.byte_offset + s.size_bytes >= peak}] or elig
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
    assigns = tuple(WaveSlabSlotAssignment(s.slab_id, phys_of[s.slab_id][0], offs[phys_of[s.slab_id][0]], int(s.publish_wave), phys_of[s.slab_id][1]) for s in slabs)
    return assigns, len(max_sz), max((a.retire_horizon_wave - a.publish_wave for a in assigns), default=0)


def pass_allocate_wave_arena_slots(
    buffer_lifetimes: Sequence[BufferLifetime], slab_lifetimes: Sequence[WaveSlabLifetime] = (), *,
    retire_guard_waves: int = 1, max_activation_bytes: int | None = None,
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
    plan: WaveArenaPlan, buffer_lifetimes: Sequence[BufferLifetime], slab_lifetimes: Sequence[WaveSlabLifetime] = (), *, retire_guard_waves: int = 1,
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


def _peer_mask(edge: Any) -> int:
    if edge.src.node_id != edge.dst.node_id:
        return (1 << (int(edge.src.node_id) & 31)) | (1 << (int(edge.dst.node_id) & 31))
    return ((1 << (int(edge.src.device_id) & 31)) | (1 << (int(edge.dst.device_id) & 31))) if edge.src.device_id != edge.dst.device_id else 0


def _topo_waves(nodes: Sequence[Any], base_fn: Any, deps_fn: Any) -> tuple[dict[Any, int], dict[Any, int]]:
    wave: dict[Any, int] = {}

    def _w(k: Any, seen: set[Any]) -> int:
        if k in wave or k in seen:
            return wave.get(k, int(base_fn(k)))
        seen.add(k)
        wave[k] = max([int(base_fn(k))] + [_w(d, seen) + 1 for d in deps_fn(k)])
        seen.discard(k)
        return wave[k]

    for k in nodes:
        _w(k, set())
    cons = dict(wave)
    for k in nodes:
        for d in deps_fn(k):
            if d in cons:
                cons[d] = max(cons[d], wave[k])
    return wave, cons


def extract_slab_lifetimes_from_transfer_graph(graph: TileTransferGraph, *, retire_lag_waves: int = 2) -> list[WaveSlabLifetime]:
    edges = tuple(graph.edges)
    if not edges:
        return []
    by_id = {e.edge_id: e for e in edges}
    wave, cons = _topo_waves(list(by_id), lambda k: max(0, int(by_id[k].tier)), lambda k: [d for d in by_id[k].depends_on + by_id[k].stream_depends_on if d in by_id])
    lag = max(0, int(retire_lag_waves))
    vc_ctr: dict[str, int] = {}
    out: list[WaveSlabLifetime] = []
    for e in edges:
        pm, pw = _peer_mask(e), wave[e.edge_id]
        lk = e.link_id or f"n{e.src.node_id}d{e.src.device_id}_n{e.dst.node_id}d{e.dst.device_id}"
        vc = vc_ctr.get(lk, 0)
        vc_ctr[lk] = vc + 1
        out.append(WaveSlabLifetime(e.edge_id, max(64, int(e.wire_bytes)), pw, max(pw + (max(lag, 2) if pm else lag), cons[e.edge_id]), vc, pm))
    return out


def extract_slab_lifetimes_from_fabric_schedule(schedule: FabricTileTransferSchedule | ConcurrentTileTransferSchedule, *, retire_lag_waves: int = 2) -> list[WaveSlabLifetime]:
    pubs = [op for op in schedule.ops if op.kind == "tile_publish"]
    if not pubs:
        return []
    by_c: dict[str, list[int]] = {}
    emap, tmap = {}, {}
    for op in pubs:
        by_c.setdefault(op.edge.edge_id, []).append(int(op.token.chunk_id))
        emap[op.edge.edge_id], tmap[(op.edge.edge_id, int(op.token.chunk_id))] = op.edge, op.token
    wave, cons = _topo_waves(
        [(op.edge.edge_id, int(op.token.chunk_id)) for op in pubs],
        lambda k: max(0, int(emap[k[0]].tier)) + k[1],
        lambda k: [(d, dc) for d in emap[k[0]].depends_on for dc in by_c.get(d, ())] + [(sd, k[1] if (sd, k[1]) in tmap else by_c[sd][-1]) for sd in emap[k[0]].stream_depends_on if sd in by_c],
    )
    lag = max(0, int(retire_lag_waves))
    return [WaveSlabLifetime(op.token.token_id, max(64, int(op.token.wire_bytes)), wave[(op.edge.edge_id, int(op.token.chunk_id))], max(wave[(op.edge.edge_id, int(op.token.chunk_id))] + (max(lag, 2) if _peer_mask(op.edge) else lag), cons[(op.edge.edge_id, int(op.token.chunk_id))]), int(op.token.vc.vc_id), _peer_mask(op.edge)) for op in pubs]


def infer_op_scratch_specs(
    op_step: int, op_id: str, lowering_isa_value: str, *, batch: int = 1, m: int = 0, n: int = 0,
    d_state: int = 0, head_dim: int = 0, q_len: int = 0, split_factor: int = 1,
    needs_gate_up_scratch: bool = False, needs_fa4_lse_scratch: bool = False,
    is_attention: bool = False, align_bytes: int = 256,
) -> tuple[OpScratchSpec, ...]:
    isa, b, sf = lowering_isa_value.strip().lower(), max(1, int(batch)), max(1, int(split_factor))
    eff_q = q_len if q_len > 0 else m
    eff_hd = head_dim if head_dim > 0 else n
    if isa == "apple_air_split_reduce":
        if is_attention:
            split_reduce_is_attn = True
        elif m > 0 and n > 0:
            split_reduce_is_attn = False
        else:
            split_reduce_is_attn = (m <= 0 and n <= 0 and q_len > 0 and head_dim > 0)
    else:
        split_reduce_is_attn = False
    split_kv_isa = isa in ("sm120_tc_splitkv_fa", "apple_air_nax_attn") or split_reduce_is_attn
    split_k_isa = isa in ("sm120_tc_jit_splitk", "apple_air_nax_codec") or (isa == "apple_air_split_reduce" and not split_reduce_is_attn)
    rules = (
        (split_k_isa and sf > 1 and m > 0 and n > 0, "splitk_partial", b * sf * m * n * 4),
        (isa in ("sm120_c2_chunked", "apple_air_c2_chunked") and sf > 1 and d_state > 0, "c2_chunk_a", b * sf * d_state * 4),
        (isa in ("sm120_c2_chunked", "apple_air_c2_chunked") and sf > 1 and d_state > 0, "c2_chunk_b", b * sf * d_state * 4),
        (split_kv_isa and sf > 1 and eff_q > 0 and eff_hd > 0, "splitkv_partial", b * sf * eff_q * eff_hd * 4),
        (split_kv_isa and sf > 1 and eff_q > 0 and eff_hd > 0, "splitkv_lse", b * sf * eff_q * 4),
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
    if len(programs) > 1:
        if g_slabs:
            return None
        for i, pa in enumerate(programs):
            for pb in programs[i + 1 :]:
                if _steps_overlap(pa.phase_start, pa.phase_end, pb.phase_start, pb.phase_end):
                    return None
    raw_slots: list[ArenaSlotAssignment] = []
    raw_slabs: list[WaveSlabSlotAssignment] = []
    peak, unaliased, n_phys, hor = 0, 0, 0, 0
    ckpts: list[str] = []
    for prog in programs:
        ap = prog.arena_plan
        if ap is None:
            return None
        ps = int(prog.phase_start)
        peak = max(peak, int(ap.peak_activation_bytes))
        unaliased += int(ap.unaliased_activation_bytes)
        n_phys = max(n_phys, int(ap.num_physical_slabs))
        hor = max(hor, int(ap.slab_horizon_waves))
        ckpts.extend(f"{prog.program_id}::{cid}" for cid in ap.checkpoint_ids)
        for sl in ap.buffer_slots:
            raw_slots.append(
                ArenaSlotAssignment(
                    f"{prog.program_id}::{sl.buf_id}", sl.slot_index, int(sl.byte_offset),
                    int(sl.size_bytes), ps + int(sl.start_step), ps + int(sl.end_step),
                )
            )
        for ss in ap.slab_slots:
            raw_slabs.append(
                WaveSlabSlotAssignment(
                    f"{prog.program_id}::{ss.slab_id}", int(ss.physical_slab_idx), int(ss.byte_offset),
                    ps + int(ss.publish_wave), ps + int(ss.retire_horizon_wave),
                )
            )
    if max_activation_bytes is not None and peak > max(0, int(max_activation_bytes)):
        return None
    off_idx = {o: i for i, o in enumerate(sorted({s.byte_offset for s in raw_slots}))}
    norm_slots = tuple(replace(s, slot_index=off_idx[s.byte_offset]) for s in raw_slots)
    cand = WaveArenaPlan(norm_slots, tuple(raw_slabs), peak, unaliased, n_phys, hor, tuple(ckpts))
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
    p_offs, cur = {}, 0
    for pid in p_order:
        p_offs[pid] = off = _align_up(cur, p_al[pid])
        cur = off + _align_up(p_sz[pid], p_al[pid]) if p_sz[pid] > 0 else cur
    p_bytes = _align_up(cur, page_sz)
    g_bufs, b_orig, g_slabs, s_by_id = [], {}, [], {}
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
    reused = _try_reuse_allocated_arenas(programs, g_bufs, g_slabs, max_activation_bytes=max_act_b, retire_guard_waves=retire_guard_waves)
    if reused is not None:
        arena = reused
    else:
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
    return CooperativePageTablePlan(tuple(p.program_id for p in programs), page_sz, p_bytes, t_peak, s_base + _align_up(s_end, page_sz), unaliased, 1.0 if (unaliased == 0 and t_peak == 0) else float(unaliased) / float(max(1, t_peak)), p_offs, pb_offs, s_offs, arena.checkpoint_ids)


@dataclass(frozen=True)
class VramFootprintBreakdown:
    static_weight_bytes: int = 0
    kv_cache_bytes: int = 0
    persistent_state_bytes: int = 0
    workspace_arena_bytes: int = 0
    detached_head_bytes: int = 0
    fixed_runtime_bytes: int = 0

    def __post_init__(self) -> None:
        for k in ("static_weight_bytes", "kv_cache_bytes", "persistent_state_bytes", "workspace_arena_bytes", "detached_head_bytes", "fixed_runtime_bytes"):
            _nonneg(f"VramFootprintBreakdown.{k}", getattr(self, k))

    @property
    def non_kv_bytes(self) -> int:
        return int(self.static_weight_bytes) + int(self.detached_head_bytes) + int(self.persistent_state_bytes) + int(self.workspace_arena_bytes) + int(self.fixed_runtime_bytes)

    @property
    def total_bytes(self) -> int:
        return self.non_kv_bytes + int(self.kv_cache_bytes)

    def to_summary_dict(self) -> dict[str, Any]:
        return {**asdict(self), "non_kv_bytes": self.non_kv_bytes, "total_bytes": self.total_bytes}


@dataclass(frozen=True)
class VramCapacityEnvelope:
    memory_budget_bytes: int
    footprint: VramFootprintBreakdown
    fits: bool
    headroom_bytes: int
    kv_available_bytes: int
    utilization_ratio: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {"memory_budget_bytes": int(self.memory_budget_bytes), "fits": bool(self.fits), "headroom_bytes": int(self.headroom_bytes), "kv_available_bytes": int(self.kv_available_bytes), "utilization_ratio": round(float(self.utilization_ratio), 4), "footprint": self.footprint.to_summary_dict()}


def compute_coupled_vram_footprint(*, static_weight_bytes: int = 0, kv_cache_bytes: int = 0, persistent_state_bytes: int = 0, workspace_arena_bytes: int = 0, detached_head_bytes: int = 0, fixed_runtime_bytes: int = 0) -> VramFootprintBreakdown:
    return VramFootprintBreakdown(int(static_weight_bytes), int(kv_cache_bytes), int(persistent_state_bytes), int(workspace_arena_bytes), int(detached_head_bytes), int(fixed_runtime_bytes))


def check_vram_capacity_budget(footprint: VramFootprintBreakdown, memory_budget_bytes: int, *, fail_closed: bool = False) -> VramCapacityEnvelope:
    budget, total = _nonneg("memory_budget_bytes", memory_budget_bytes), footprint.total_bytes
    env = VramCapacityEnvelope(budget, footprint, total <= budget, budget - total, max(0, budget - footprint.non_kv_bytes), (float(total) / float(budget)) if budget > 0 else (0.0 if total == 0 else float("inf")))
    if fail_closed and not env.fits:
        raise ValueError(f"Coupled VRAM capacity exceeded by {total - budget} bytes ({total} > {budget})")
    return env


@dataclass(frozen=True)
class ModelWeightSpec:
    model_id: str
    dense_attn_mlp_bytes: int
    expert_moe_bytes: int
    embed_and_head_bytes: int
    non_sharded_misc_bytes: int
    num_sliding_layers: int
    num_global_layers: int
    sliding_kv_heads: int
    global_kv_heads: int
    sliding_head_dim: int
    global_head_dim: int
    sliding_window: int
    kv_block_size: int = 16
    hybrid_kv_group_count: int = 6
    activation_peak_bytes: int = int(0.99 * (1024**3))
    cudagraph_pool_bytes: int = int(3.49 * (1024**3))
    runtime_headroom_bytes: int = int(0.55 * (1024**3))
    hidden_size: int = 2816
    vocab_size: int = 262144
    num_heads: int = 16
    moe_topk: int = 8
    moe_activation: str = "gelu_tanh"
    logit_softcap: float | None = 30.0
    global_k_eq_v: bool = True

    @classmethod
    def gemma4_26b_a4b_nvfp4(cls) -> ModelWeightSpec:
        g = 1024**3
        return cls("Gemma-4-26B-A4B-NVFP4", int(1.10 * g), int(13.43 * g), int(1.38 * g), int(3.25 * g), 25, 5, 8, 2, 256, 512, 1024, runtime_headroom_bytes=int(0.42 * g))

    @classmethod
    def from_model_config(cls, config: Mapping[str, Any] | Any, *, model_id: str | None = None, weight_dtype_bytes: float = 2.0, moe_weight_dtype_bytes: float = 0.5625) -> ModelWeightSpec:
        tc = _cfg_get(config, None, "text_config")
        pri, fb = (tc, config) if tc is not None else (config, None)
        get = lambda *k, default=None: _cfg_get(pri, fb, *k, default=default)
        h, nh = int(get("hidden_size", "n_embd", "d_model", default=0)), int(get("num_attention_heads", "n_head", "num_heads", default=0))
        if h <= 0 or nh <= 0:
            raise ValueError("Model config requires positive hidden_size and num_attention_heads")
        vocab, kvh, hd = int(get("vocab_size", default=32000)), int(get("num_key_value_heads", "num_kv_heads", default=nh)), int(get("head_dim", default=max(1, h // nh)))
        g_hd, s_hd, g_kvh, s_kvh = int(get("global_head_dim", default=hd)), int(get("sliding_head_dim", default=hd)), int(get("num_global_key_value_heads", default=kvh)), int(get("num_sliding_key_value_heads", default=kvh))
        nl, sw_win, esw, egl, lt = int(get("num_hidden_layers", "n_layer", "num_layers", default=0)), int(get("sliding_window", default=0) or 0), get("num_sliding_layers"), get("num_global_layers"), get("layer_types")
        if esw is not None or egl is not None:
            n_sw, n_gl = int(esw or 0), int(egl or 0)
            nl = nl or (n_sw + n_gl)
        elif lt:
            low = [str(x).lower() for x in lt]
            nl, n_sw, n_gl = nl or len(low), sum("sliding" in x for x in low), sum(("full" in x or "global" in x) and "sliding" not in x for x in low) or (0 if any("sliding" in x for x in low) else len(low))
        elif int(get("sliding_window_pattern", default=0) or 0) > 1 and nl > 0:
            n_gl, n_sw = nl // int(get("sliding_window_pattern")), nl - nl // int(get("sliding_window_pattern"))
        elif sw_win > 0 and get("use_sliding_window") is not False and nl > 0:
            mwl = get("max_window_layers")
            n_gl, n_sw = (min(nl, int(mwl)), max(0, nl - int(mwl))) if mwl is not None else ((0, nl) if get("use_sliding_window") is True else (nl, 0))
        else:
            if nl <= 0:
                raise ValueError("Model config requires positive num_hidden_layers")
            n_sw, n_gl = 0, nl
        keqv, cap = bool(get("attention_k_eq_v", "global_k_eq_v", default=False)), get("final_logit_softcapping", "logit_softcap")
        n_exp = 0 if get("enable_moe_block") is False else int(get("num_experts", "num_local_experts", "n_routed_experts", default=0) or 0)
        is_moe, inter = n_exp > 1, int(get("intermediate_size", default=h * 4))
        attn_p = n_sw * h * (nh * s_hd * 2 + s_kvh * s_hd * 2) + n_gl * h * (nh * g_hd * 2 + g_kvh * g_hd * (1 if keqv else 2)) + max(0, nl - n_sw - n_gl) * (4 * h * h)
        if is_moe:
            fd, shi, moe_i = int(get("first_k_dense_replace", default=0) or 0), int(get("shared_expert_intermediate_size", default=0) or 0), int(get("moe_intermediate_size", default=inter))
            extra = shi if shi > 0 else (inter if get("enable_moe_block") is True and get("intermediate_size") is not None else 0)
            ffn_p, moe_p = (min(nl, fd) * inter + max(0, nl - fd) * extra) * 3 * h, max(0, nl - fd) * n_exp * 3 * h * moe_i
        else:
            ffn_p, moe_p = nl * 3 * h * inter, 0
        dense_b, moe_b, emb_b = int(round((attn_p + ffn_p) * weight_dtype_bytes)), int(round(moe_p * moe_weight_dtype_bytes)), int(round(vocab * h * weight_dtype_bytes * (1 if bool(get("tie_word_embeddings", default=True)) else 2)))
        tot_w, g, m = dense_b + moe_b + emb_b, 1024**3, 1024**2
        misc_b, sc, act = nl * (4 * h + (h * n_exp if is_moe else 0)) * 2 + min(int(1.5 * g), max(64 * m, int(0.05 * tot_w))), min(1.0, tot_w / (16.0 * g)), str(get("moe_activation", "hidden_activation", "hidden_act", default="silu"))
        return cls(str(model_id or _cfg_get(config, pri, "_name_or_path", "model_id", "model_type") or "custom_model"), dense_b, moe_b, emb_b, misc_b, n_sw, n_gl, s_kvh, g_kvh, s_hd, g_hd, sw_win if n_sw > 0 else 0, int(get("kv_block_size", default=16)), 2 if (n_sw > 0 and n_gl > 0) else 1, max(32 * m, int(0.99 * g * sc)), max(64 * m, int(3.49 * g * sc)), max(64 * m, int(0.42 * g * sc)), h, vocab, nh, max(1, int(get("top_k_experts", "num_experts_per_tok", "moe_topk", default=1) or 1)) if is_moe else 0, "gelu_tanh" if act == "gelu_pytorch_tanh" else act, float(cap) if cap is not None and float(cap) > 0.0 else None, keqv)


@dataclass(frozen=True)
class WorkloadRegime:
    name: str
    ctx_len: int
    batch_seqs: int
    query_tokens_per_seq: int = 1
    shared_prefix_frac: float = 0.0
    priority_weight: float = 1.0
    latency_sla_ms: float | None = None


@dataclass(frozen=True)
class TenancyConfig:
    tp_dense: int = 1
    ep_size: int = 1
    cp_size: int = 1
    dp_size: int = 1
    sliding_kv_codec: str | CodecExpr = "sw_had6_v1"
    global_kv_codec: str | CodecExpr = "keqv_bs46_v1"
    lm_head_codec: str | CodecExpr = "lm_head_bs_lt8_v1"
    workspace_bytes: int = 128 * 1024 * 1024
    ep_backend: str = ""
    ipc_workspace: ScopedWorkspacePlan | None = None

    def __post_init__(self) -> None:
        from .placement_ir import PlacementTypeError

        if not self.ep_backend:
            object.__setattr__(self, "ep_backend", "none" if self.ep_size == 1 else "ag_rs_bf16")
        if self.ep_backend not in (("none",) if self.ep_size == 1 else ("ag_rs_bf16", "mesh_ipc_p2p", "metal_rdma_ep")):
            raise PlacementTypeError(f"Invalid {self.ep_backend=} for {self.ep_size=}")
        if self.ipc_workspace is not None:
            if self.ep_backend not in ("mesh_ipc_p2p", "metal_rdma_ep"):
                raise PlacementTypeError("IPC/RDMA workspace requires mesh_ipc_p2p or metal_rdma_ep")
            self.ipc_workspace.validate()


def ipc_peer_workspace(max_tokens: int, ep_size: int, wire_codec: str | Any, hidden: int = 2816, top_k: int = 8, *, dispatch_wire_codec: str | Any | None = None) -> ScopedWorkspacePlan:
    from .abi_schema import wire_row_bytes
    from .codec_algebra import MemScope, codec_expr_to_wire_codec_name, effective_bpe
    from .compiled_plan import ScopedWorkspacePlan, WorkspaceSlotSpec

    def _row_b(wc: Any) -> int:
        if isinstance(wc, str):
            try:
                return int(wire_row_bytes(hidden, wc))
            except ValueError:
                return int(round(hidden * 2.0))
        bpe = effective_bpe(wc)
        try:
            return int(wire_row_bytes(hidden, codec_expr_to_wire_codec_name(wc)))
        except ValueError:
            return int((hidden * bpe + 7.0) // 8.0)

    c_row = _row_b(wire_codec)
    d_row = _row_b(wire_codec if dispatch_wire_codec is None else dispatch_wire_codec)
    peer_rows, off = max_tokens * (ep_size - 1), 0
    slots: list[WorkspaceSlotSpec] = []
    for name, stride in (("dispatch", d_row + 4 + 8 * top_k), ("combine", c_row)):
        off = _align_up(off, 256)
        slots.append(WorkspaceSlotSpec(len(slots), off, peer_rows * stride, value_names=(name,), mem_scope=MemScope.P2P_VISIBLE))
        off += peer_rows * stride
    return ScopedWorkspacePlan("ep_peer_windows", "moe", True, off, tuple(slots))


@dataclass(frozen=True)
class VRAMBreakdown:
    weights_bytes: int
    detached_head_bytes: int
    non_weight_fixed_bytes: int
    kv_required_bytes: int
    kv_available_bytes: int
    kv_bytes_per_token_per_rank: float
    max_kv_tokens_per_replica: int
    max_concurrent_seqs_per_replica: float
    fits: bool
    vram_budget_bytes: int
    total_used_bytes: int


_CANONICAL_VRAM_CODEC_KIND: dict[str, str] = {
    "keqv_bs46": "fractional_rope_kv",
    "keqv_bs46_v1": "fractional_rope_kv",
    "keqv_kalomaze": "fractional_rope_kv",
    "keqv_kalomaze_v1": "fractional_rope_kv",
    "bs46": "fractional_rope_kv",
    "kalomaze": "fractional_rope_kv",
    "blocksplit_rope": "fractional_rope_kv",
    "lm_head_bs_lt8_v1": "lm_head_block_split",
    "lm_head_bs_lt8": "lm_head_block_split",
    "lm_head_block_split": "lm_head_block_split",
    "bf16": "bf16",
    "keqv_bf16": "bf16",
    "fp32": "fp32",
    "f32": "fp32",
    "fp8": "fp8",
    "kv_fp8_v1": "fp8",
    "keqv_fp8": "fp8",
    "sw_had6": "had_wire",
    "sw_had6_v1": "had_wire",
    "sw_had4": "had_wire",
    "sw_had4_v1": "had_wire",
    "sw_k6v4": "had_wire",
    "sw_k6v4_v1": "had_wire",
    "keqv_had6": "had_wire",
    "keqv_had6_v1": "had_wire",
    "had6": "had_wire",
    "had6_pk": "had_wire",
    "had_int6_pk": "had_wire",
    "had8": "had_wire",
    "had_int8": "had_wire",
}


def _resolve_vram_codec_expr(codec: str | Any, *, head_dim: int = 512, hidden_size: int = 2816) -> CodecExpr:
    from .codec_algebra import (
        ATOM_FP8_E4M3, ATOM_FP32, ATOM_WIRE_BF16,
        BlockSplitSum, CodecAtom, DiagonalGauge, KVCacheCodec, OrthoWrap,
        RecurrentCarryCodec, ResidualCode, SparseOutlierSplit, StreamLutCode,
        SubspaceSplitSum, WireCodecExpr, infer_wire_codec_expr,
        make_fractional_rope_kv_codec, make_lm_head_block_split_codec,
    )

    if isinstance(codec, (CodecAtom, StreamLutCode, DiagonalGauge, OrthoWrap, SparseOutlierSplit, BlockSplitSum, SubspaceSplitSum, ResidualCode, RecurrentCarryCodec, KVCacheCodec, WireCodecExpr)):
        return codec
    low = str(codec).strip().lower()
    if (kind := _CANONICAL_VRAM_CODEC_KIND.get(low)) is not None:
        if kind == "fractional_rope_kv":
            return make_fractional_rope_kv_codec(head_dim)
        if kind == "lm_head_block_split":
            return make_lm_head_block_split_codec(hidden_size)
        if kind == "bf16":
            return ATOM_WIRE_BF16
        if kind == "fp32":
            return ATOM_FP32
        if kind == "fp8":
            return ATOM_FP8_E4M3
        if kind == "had_wire":
            return infer_wire_codec_expr(low, -1.0, "fwht64")
    if low.startswith("blocksplit("):
        return make_fractional_rope_kv_codec(head_dim) if "rope" in low else make_lm_head_block_split_codec(hidden_size)
    return infer_wire_codec_expr(str(codec), -1.0, "fwht64" if ("had" in low or "lut" in low) else "id")


def _detached_lm_head_bytes(lm_head_codec: str | Any, embed_b: int, hidden_size: int) -> int:
    from .codec_algebra import AtomKind, CodecAtom, WireCodecExpr, effective_bpe, unwrap_codec_transforms

    if embed_b <= 0:
        return 0
    expr = _resolve_vram_codec_expr(lm_head_codec, hidden_size=hidden_size)
    core: Any = expr.payload if isinstance(expr, WireCodecExpr) else expr
    core = unwrap_codec_transforms(core).core
    if isinstance(core, CodecAtom) and core.kind in (AtomKind.BF16, AtomKind.FP32, AtomKind.ZERO):
        return 0
    bpe = float(effective_bpe(expr))
    return int(round(float(embed_b) * (min(16.0, max(0.0, bpe)) / 16.0))) if bpe > 0.0 else 0


def _kv_extra_slot_bytes_per_head(kv_codec: str | Any, head_dim: int, *, is_keqv: bool) -> int:
    from .abi_schema import ScaleFmt
    from .codec_algebra import (
        BlockSplitSum, KVCacheCodec, RecurrentCarryCodec, ResidualCode,
        SparseOutlierSplit, StreamLutCode, WireCodecExpr, unwrap_codec_transforms,
    )

    nv = 1 if is_keqv else 2

    def _walk(e: Any) -> int:
        cur: Any = e.payload if isinstance(e, WireCodecExpr) else e
        cur = unwrap_codec_transforms(cur).core
        if isinstance(cur, StreamLutCode):
            return (4 * nv) if cur.scale_fmt == ScaleFmt.PER_ROW_FP32 else 0
        if isinstance(cur, SparseOutlierSplit):
            return _walk(cur.bulk) + _walk(cur.outlier)
        if isinstance(cur, BlockSplitSum):
            return sum(_walk(s.codec) for s in cur.strata if int(s.width) > 0)
        if isinstance(cur, ResidualCode):
            return _walk(cur.base) + _walk(cur.residual)
        if isinstance(cur, RecurrentCarryCodec):
            return _walk(cur.base) + _walk(cur.carry)
        if isinstance(cur, KVCacheCodec):
            return _walk(cur.cold)
        return 0

    return _walk(_resolve_vram_codec_expr(kv_codec, head_dim=head_dim))


def kv_slot_bytes_per_head(codec_id: str | Any, head_dim: int, *, is_keqv: bool) -> int:
    from .abi_schema import kv_slot_bytes
    from .codec_algebra import KVCacheCodec, effective_bpe
    from .placement_ir import PlacementTypeError

    if not isinstance(codec_id, str):
        nv = 2 if isinstance(codec_id, KVCacheCodec) else (1 if is_keqv else 2)
        return round(nv * head_dim * effective_bpe(codec_id) / 8.0) + _kv_extra_slot_bytes_per_head(codec_id, head_dim, is_keqv=is_keqv)
    if (fixed := (_KEQV_SLOT_BYTES if is_keqv else _SW_SLOT_BYTES).get(codec_id)) is not None:
        return fixed
    nv = 1 if is_keqv else 2
    if codec_id in ("kv_fp8_v1", "fp8", "keqv_fp8"):
        return head_dim * nv
    if codec_id in ("bf16", "keqv_bf16"):
        return head_dim * 2 * nv
    try:
        return int(kv_slot_bytes(codec_id, head_dim))
    except ValueError as exc:
        raise PlacementTypeError(f"Unknown KV codec {codec_id!r}") from exc


def compute_vram_breakdown(model: ModelWeightSpec, tenancy: TenancyConfig, mesh: DeviceMesh, regime: WorkloadRegime, *, unified_hybrid_page_sizing: bool = True) -> VRAMBreakdown:
    from .placement_ir import PlacementTypeError

    if min(tenancy.tp_dense, tenancy.ep_size, tenancy.cp_size, tenancy.dp_size) < 1:
        raise PlacementTypeError(f"All sharding factors must be >= 1, got {tenancy}")
    dense_b, expert_b, embed_b = model.dense_attn_mlp_bytes // tenancy.tp_dense, model.expert_moe_bytes // tenancy.ep_size, model.embed_and_head_bytes // tenancy.tp_dense
    detached_b = _detached_lm_head_bytes(tenancy.lm_head_codec, embed_b, model.hidden_size)
    weights_b = dense_b + expert_b + embed_b + model.non_sharded_misc_bytes
    sw_h = max(1, model.sliding_kv_heads // tenancy.tp_dense) if (model.num_sliding_layers > 0 and model.sliding_kv_heads > 0) else 0
    gl_h = max(1, model.global_kv_heads // tenancy.tp_dense) if (model.num_global_layers > 0 and model.global_kv_heads > 0) else 0
    sw_lb = sw_h * kv_slot_bytes_per_head(tenancy.sliding_kv_codec, model.sliding_head_dim, is_keqv=False) if sw_h else 0
    gl_lb = gl_h * kv_slot_bytes_per_head(tenancy.global_kv_codec, model.global_head_dim, is_keqv=model.global_k_eq_v) if gl_h else 0
    if unified_hybrid_page_sizing and model.num_sliding_layers > 0 and model.num_global_layers > 0:
        sw_lb = gl_lb = max(sw_lb, gl_lb)
    gl_extra = gl_h * _kv_extra_slot_bytes_per_head(tenancy.global_kv_codec, model.global_head_dim, is_keqv=model.global_k_eq_v) if (gl_h and isinstance(tenancy.global_kv_codec, str)) else 0
    sw_b, gl_b = model.num_sliding_layers * sw_lb, model.num_global_layers * (gl_lb + gl_extra)
    kv_tok, bs_rep = (sw_b + gl_b) / tenancy.cp_size, max(1, (regime.batch_seqs + tenancy.dp_size - 1) // tenancy.dp_size)
    ep_oh = int(2.92 * 1024**3) if (tenancy.ep_backend == "ag_rs_bf16" and tenancy.tp_dense == 1) else ((tenancy.ipc_workspace or ipc_peer_workspace(bs_rep * regime.query_tokens_per_seq, tenancy.ep_size, "bf16", hidden=model.hidden_size, top_k=model.moe_topk)).total_bytes if tenancy.ep_backend == "mesh_ipc_p2p" else 0)
    ws_b, fix_b = ep_oh + model.activation_peak_bytes + tenancy.workspace_bytes, model.cudagraph_pool_bytes + (int(0.63 * 1024**3) if tenancy.tp_dense == 1 else 0) + model.runtime_headroom_bytes
    sh_len, eff_sw = int(regime.ctx_len * max(0.0, min(1.0, regime.shared_prefix_frac))), (min(regime.ctx_len, model.sliding_window) if model.sliding_window > 0 else regime.ctx_len)
    sh_sw = max(0, sh_len - (regime.ctx_len - eff_sw))
    sh_b, seq_b = sh_sw * sw_b + sh_len * gl_b, (eff_sw - sh_sw + regime.query_tokens_per_seq) * sw_b + (regime.ctx_len - sh_len + regime.query_tokens_per_seq) * gl_b
    kv_req = (sh_b + bs_rep * seq_b + tenancy.cp_size - 1) // tenancy.cp_size
    env = check_vram_capacity_budget(compute_coupled_vram_footprint(static_weight_bytes=weights_b, detached_head_bytes=detached_b, kv_cache_bytes=kv_req, workspace_arena_bytes=ws_b, fixed_runtime_bytes=fix_b), mesh.vram_bytes_per_rank)
    return VRAMBreakdown(weights_b, detached_b, ws_b + fix_b, kv_req, env.kv_available_bytes, kv_tok, int(env.kv_available_bytes // max(1.0, kv_tok)), max(0, env.kv_available_bytes * tenancy.cp_size - sh_b) / max(1, seq_b), env.fits, mesh.vram_bytes_per_rank, env.footprint.total_bytes)


@dataclass(frozen=True)
class RingPingPongTransfer:
    weight_id: str
    dst_rank: int
    donor_rank: int
    slab_bank: int
    size_bytes: int
    prefetch_step: int
    first_use_step: int
    last_use_step: int
    link_rate_gbs: float
    transfer_us: float
    hidden_compute_us: float
    exposed_us: float

    def __post_init__(self) -> None:
        if not self.weight_id or self.slab_bank not in (0, 1) or int(self.last_use_step) < int(self.first_use_step):
            raise ValueError(f"Invalid RingPingPongTransfer {self.weight_id!r}")
        _nonneg("RingPingPongTransfer.size_bytes", self.size_bytes)


@dataclass(frozen=True)
class RingPingPongPlan:
    slab_ids: tuple[str, ...]
    slab_size_bytes: int
    num_slabs: int
    total_slab_bytes: int
    align_bytes: int
    slab_lifetimes: tuple[BufferLifetime, ...]
    transfer_wave_slabs: tuple[WaveSlabLifetime, ...]
    transfers: tuple[RingPingPongTransfer, ...]
    slab_offsets: dict[str, int]
    total_evicted_weight_bytes: int
    total_transfer_us: float
    total_hidden_compute_us: float
    total_exposed_us: float
    prefetch_lead_steps: dict[str, int]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            **{k: getattr(self, k) for k in ("slab_size_bytes", "num_slabs", "total_slab_bytes", "align_bytes", "total_evicted_weight_bytes")},
            "slab_ids": list(self.slab_ids), "transfer_count": len(self.transfers), "slab_offsets": dict(self.slab_offsets),
            "total_transfer_us": round(float(self.total_transfer_us), 3), "total_hidden_compute_us": round(float(self.total_hidden_compute_us), 3),
            "total_exposed_us": round(float(self.total_exposed_us), 3), "prefetch_lead_steps": dict(self.prefetch_lead_steps),
        }


def solve_ring_pingpong_plan(
    weight_lifetimes: Sequence[BufferLifetime] = (), *, ring_weight_slab_bytes: int = 0, phase_start: int = 0,
    phase_end: int = 0, align_bytes: int = 256, pair_bandwidth_gbs: Mapping[tuple[int, int], float] | None = None,
    rank_budget_bytes: Mapping[int, int] | None = None, fixed_overhead_bytes: Mapping[int, int] | None = None,
    target_rank: int = 0, compute_us_by_weight: Mapping[str, float] | None = None, layer_compute_us: float = 350.0,
    prefetch_lead_steps: int = 2, slab_id_prefix: str = "__ring_pingpong_slab",
) -> RingPingPongPlan:
    align, min_slab_b, p_start = int(align_bytes), _nonneg("ring_weight_slab_bytes", ring_weight_slab_bytes), _nonneg("phase_start", phase_start)
    weights = list(weight_lifetimes)
    if align < 1 or len({w.buf_id for w in weights}) != len(weights):
        raise ValueError("Invalid align_bytes or duplicate weight buf_id")
    p_end = max([p_start, int(phase_end)] + [int(w.last_use_step) for w in weights])
    lead_floor, layer_us, comp_map, bw_map, t_rank = max(1, int(prefetch_lead_steps)), max(1.0, float(layer_compute_us)), compute_us_by_weight or {}, pair_bandwidth_gbs or {}, int(target_rank)
    selected: list[tuple[BufferLifetime, int, int, float, float]] = []
    if weights and rank_budget_bytes is not None:
        ranks = sorted({t_rank, *(int(r) for r in rank_budget_bytes), *(int(r) for p in bw_map for r in p)})
        fmap, total_w = fixed_overhead_bytes or {}, sum(int(w.size_bytes) for w in weights)
        resident, used, budgets = {w.buf_id: set(ranks) for w in weights}, {r: int(fmap.get(r, 0)) + total_w for r in ranks}, {r: int(rank_budget_bytes.get(r, 1 << 62)) for r in ranks}
        for _ in range(len(ranks)):
            if all(used[r] <= budgets[r] for r in ranks):
                break
            evicted = False
            for wi, w in enumerate(weights):
                for dr in sorted(ranks, key=lambda r: (used[r] - budgets[r], 1 - ((r + wi) & 1)), reverse=True):
                    if used[dr] > budgets[dr] and dr in resident[w.buf_id] and (donors := [d for d in resident[w.buf_id] if d != dr and float(bw_map.get((d, dr), 0.0)) > 0.0]):
                        donor = max(donors, key=lambda d: (float(bw_map[(d, dr)]), budgets[d] - used[d]))
                        resident[w.buf_id].remove(dr)
                        used[dr] -= int(w.size_bytes)
                        if dr == t_rank:
                            selected.append((w, dr, donor, float(bw_map[(donor, dr)]), float(comp_map.get(w.buf_id, w.remat_cost_us or layer_us))))
                        evicted = True
                        break
            if not evicted:
                break
    elif weights and min_slab_b > 0:
        def_d, def_bw = max(((int(s), float(r)) for (s, d), r in bw_map.items() if int(d) == t_rank and float(r) > 0.0), key=lambda x: x[1], default=(-1, 32.0))
        selected = [(w, t_rank, def_d, def_bw, float(comp_map.get(w.buf_id, w.remat_cost_us or layer_us))) for w in weights]
    bank_free, transfers, wave_slabs, leads = [p_start, p_start], [], [], {}
    for w, dr, donor, bw_gbs, comp_us in sorted(selected, key=lambda x: (int(x[0].def_step), int(x[0].last_use_step), x[0].buf_id)):
        bw, x_us = max(1e-6, float(bw_gbs)), (float(w.size_bytes) / (max(1e-6, float(bw_gbs)) * 1e9)) * 1e6
        leads[w.buf_id] = lead = max(lead_floor, math.ceil(x_us / layer_us))
        bank = 0 if bank_free[0] <= bank_free[1] else 1
        pf = max(p_start, int(w.def_step) - lead, bank_free[bank])
        pf = int(w.def_step) if pf > int(w.last_use_step) else pf
        bank_free[bank] = int(w.last_use_step) + 1
        transfers.append(RingPingPongTransfer(w.buf_id, dr, donor, bank, int(w.size_bytes), pf, int(w.def_step), int(w.last_use_step), bw, x_us, min(x_us, max(0.0, comp_us)), max(0.0, x_us - max(0.0, comp_us))))
        wave_slabs.append(WaveSlabLifetime(f"{slab_id_prefix}_xfer_{w.buf_id}", max(64, int(w.size_bytes)), pf, int(w.last_use_step), bank, ((1 << (donor & 31)) | (1 << (dr & 31))) if donor >= 0 and donor != dr else 0))
    if (raw_slab := max([min_slab_b] + [t.size_bytes for t in transfers])) <= 0:
        return RingPingPongPlan((), 0, 0, 0, align, (), (), (), {}, 0, 0.0, 0.0, 0.0, {})
    slab_sz, slab_ids = _align_up(raw_slab, align), (f"{slab_id_prefix}_0", f"{slab_id_prefix}_1")
    return RingPingPongPlan(slab_ids, slab_sz, 2, 2 * slab_sz, align, tuple(BufferLifetime(sid, slab_sz, p_start, p_end, align, pinned=True) for sid in slab_ids), tuple(wave_slabs), tuple(transfers), {}, sum(t.size_bytes for t in transfers), sum(t.transfer_us for t in transfers), sum(t.hidden_compute_us for t in transfers), sum(t.exposed_us for t in transfers), leads)


@dataclass(frozen=True)
class CrossStepPageWindow:
    program_id: str
    step_offset: int
    phase_start: int
    phase_end: int
    byte_start: int
    byte_end: int
    page_start: int
    page_count: int
    overlaps_concurrent_programs: tuple[str, ...]
    ring_prefetch_lead_steps: dict[str, int]
    persistent_port_ids: tuple[str, ...]

    @property
    def page_end(self) -> int:
        return int(self.page_start) + int(self.page_count)

    @property
    def byte_span(self) -> int:
        return max(0, int(self.byte_end) - int(self.byte_start))

    def to_summary_dict(self) -> dict[str, Any]:
        return {**asdict(self), "overlaps_concurrent_programs": list(self.overlaps_concurrent_programs), "persistent_port_ids": list(self.persistent_port_ids)}


def plan_cross_step_page_windows(
    programs: Sequence[ProgramPageTableEntry], page_table: CooperativePageTablePlan, *,
    step_offsets: Mapping[str, int] | None = None, ring_pingpong_plan: RingPingPongPlan | None = None,
    pair_bandwidth_gbs: Mapping[tuple[int, int], float] | None = None, layer_compute_us: float = 350.0,
) -> tuple[CrossStepPageWindow, ...]:
    page_sz, off_map, bw_map, layer_us, progs = max(1, int(page_table.page_bytes)), step_offsets or {}, pair_bandwidth_gbs or {}, max(1.0, float(layer_compute_us)), list(programs)
    prng = {p.program_id: [(b.buf_id, int(page_table.program_buffer_offsets.get(p.program_id, {})[b.buf_id]), int(b.aligned_size_bytes), int(p.phase_start) + int(b.def_step), int(p.phase_start) + int(b.last_use_step)) for b in p.buffer_lifetimes if b.buf_id in page_table.program_buffer_offsets.get(p.program_id, {}) and b.aligned_size_bytes > 0] for p in progs}
    for i, pa in enumerate(progs):
        for pb in progs[i + 1 :]:
            if _steps_overlap(pa.phase_start, pa.phase_end, pb.phase_start, pb.phase_end):
                for ba, oa, sza, sa, ea in prng[pa.program_id]:
                    for bb, ob, szb, sb, eb in prng[pb.program_id]:
                        if _steps_overlap(sa, ea, sb, eb) and _ranges_overlap(oa, sza, ob, szb):
                            raise RuntimeError(f"CrossStepPageWindow overlap: {pa.program_id}::{ba} vs {pb.program_id}::{bb}")
    wins = []
    for p in progs:
        rng = prng[p.program_id]
        b0, b1 = min((r[1] for r in rng), default=int(page_table.persistent_bytes)), max((r[1] + r[2] for r in rng), default=int(page_table.persistent_bytes))
        leads = {tr.weight_id: max(1, math.ceil((float(tr.size_bytes) / (max(1e-6, float(bw_map.get((tr.donor_rank, tr.dst_rank), tr.link_rate_gbs))) * 1e9)) * 1e6 / layer_us)) for tr in (ring_pingpong_plan.transfers if ring_pingpong_plan else ()) if _steps_overlap(p.phase_start, p.phase_end, tr.first_use_step, tr.last_use_step)}
        wins.append(CrossStepPageWindow(p.program_id, int(off_map.get(p.program_id, 0)), int(p.phase_start), int(p.phase_end), b0, b1, b0 // page_sz, (max(0, (b1 + page_sz - 1) // page_sz - b0 // page_sz) if rng else 0), tuple(o.program_id for o in progs if o.program_id != p.program_id and _steps_overlap(p.phase_start, p.phase_end, o.phase_start, o.phase_end)), leads, tuple(pt.port_id for pt in p.persistent_ports)))
    return tuple(wins)


@dataclass(frozen=True)
class NodePageTablePlan:
    page_table: CooperativePageTablePlan
    ring_pingpong_plan: RingPingPongPlan
    cross_step_windows: tuple[CrossStepPageWindow, ...]
    vram_footprint: VramFootprintBreakdown
    capacity_envelope: VramCapacityEnvelope | None
    total_page_table_bytes: int
    slab_offsets: dict[str, int]
    align_bytes: int

    @property
    def fits_memory_budget(self) -> bool:
        return True if self.capacity_envelope is None else self.capacity_envelope.fits

    def to_summary_dict(self) -> dict[str, Any]:
        return {"page_table": self.page_table.to_summary_dict(), "ring_pingpong_plan": self.ring_pingpong_plan.to_summary_dict(), "cross_step_windows": [w.to_summary_dict() for w in self.cross_step_windows], "vram_footprint": self.vram_footprint.to_summary_dict(), "capacity_envelope": self.capacity_envelope.to_summary_dict() if self.capacity_envelope else None, "total_page_table_bytes": int(self.total_page_table_bytes), "slab_offsets": dict(self.slab_offsets), "align_bytes": int(self.align_bytes), "fits_memory_budget": self.fits_memory_budget}


def pack_node_page_table(
    programs: Sequence[ProgramPageTableEntry], *, memory_budget_bytes: int | None = None, weight_bytes: int = 0,
    kv_cache_bytes: int = 0, ring_weight_slab_bytes: int = 0, align: int = 256, page_bytes: int = 4096,
    retire_guard_waves: int = 1, detached_head_bytes: int = 0, fixed_runtime_bytes: int = 0,
    ring_weight_lifetimes: Sequence[BufferLifetime] = (), pair_bandwidth_gbs: Mapping[tuple[int, int], float] | None = None,
    rank_budget_bytes: Mapping[int, int] | None = None, target_rank: int = 0, step_offsets: Mapping[str, int] | None = None,
    layer_compute_us: float = 350.0, allow_remat: bool = False,
) -> NodePageTablePlan:
    align_i, page_sz = int(align), int(page_bytes)
    if align_i < 1 or page_sz < 256:
        raise ValueError(f"Invalid align={align} or page_bytes={page_bytes}")
    for nm, v in (("weight_bytes", weight_bytes), ("kv_cache_bytes", kv_cache_bytes), ("ring_weight_slab_bytes", ring_weight_slab_bytes), ("detached_head_bytes", detached_head_bytes), ("fixed_runtime_bytes", fixed_runtime_bytes)):
        _nonneg(nm, v)
    if memory_budget_bytes is not None:
        _nonneg("memory_budget_bytes", memory_budget_bytes)
    progs = list(programs)
    raw_ring = solve_ring_pingpong_plan(ring_weight_lifetimes, ring_weight_slab_bytes=ring_weight_slab_bytes, phase_start=min((int(p.phase_start) for p in progs), default=0), phase_end=max((int(p.phase_end) for p in progs), default=0), align_bytes=align_i, pair_bandwidth_gbs=pair_bandwidth_gbs, rank_budget_bytes=rank_budget_bytes, target_rank=target_rank, layer_compute_us=layer_compute_us)
    eff_w = max(0, int(weight_bytes) - raw_ring.total_evicted_weight_bytes)
    remat_cap = max(0, int(memory_budget_bytes) - (eff_w + int(detached_head_bytes) + int(kv_cache_bytes) + int(fixed_runtime_bytes) + (_align_up(raw_ring.total_slab_bytes, page_sz) if raw_ring.num_slabs else 0))) if (allow_remat and memory_budget_bytes is not None) else None
    coop = pack_cooperative_page_table(progs, page_bytes=page_sz, max_total_bytes=remat_cap, retire_guard_waves=retire_guard_waves)
    ring_offs, total_pt, placed_ring = {}, coop.total_page_table_bytes, raw_ring
    if raw_ring.num_slabs > 0:
        cur = _align_up(coop.total_page_table_bytes, align_i)
        for sid in raw_ring.slab_ids:
            ring_offs[sid] = off = _align_up(cur, align_i)
            cur = off + raw_ring.slab_size_bytes
        total_pt, placed_ring = _align_up(cur, page_sz), replace(raw_ring, slab_offsets=ring_offs)
    fp = compute_coupled_vram_footprint(static_weight_bytes=eff_w, detached_head_bytes=detached_head_bytes, kv_cache_bytes=kv_cache_bytes, persistent_state_bytes=coop.persistent_bytes, workspace_arena_bytes=max(0, total_pt - coop.persistent_bytes), fixed_runtime_bytes=fixed_runtime_bytes)
    env = check_vram_capacity_budget(fp, int(memory_budget_bytes), fail_closed=True) if memory_budget_bytes is not None else None
    return NodePageTablePlan(coop, placed_ring, plan_cross_step_page_windows(progs, coop, step_offsets=step_offsets, ring_pingpong_plan=placed_ring, pair_bandwidth_gbs=pair_bandwidth_gbs, layer_compute_us=layer_compute_us), fp, env, total_pt, {**coop.slab_offsets, **ring_offs}, align_i)


@dataclass(frozen=True)
class DefragCompactionEdge:
    """AOT asynchronous `/mesh0` page-table defragmentation edge scheduled before a contiguous consumer."""

    buffer_id: str
    num_pages: int
    aligned_bytes: int
    issue_wave: int
    ready_wave: int
    consumer_wave: int
    sync_event_id: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "buffer_id": self.buffer_id,
            "num_pages": int(self.num_pages),
            "aligned_bytes": int(self.aligned_bytes),
            "issue_wave": int(self.issue_wave),
            "ready_wave": int(self.ready_wave),
            "consumer_wave": int(self.consumer_wave),
            "sync_event_id": self.sync_event_id,
        }


def plan_aot_defrag_compactions(
    lifetimes: Sequence[BufferLifetime],
    *,
    contiguous_buffer_ids: Sequence[str],
    page_bytes: int = 4096,
    metal_align_bytes: int = 16384,
    total_mesh0_bytes: int | None = None,
    max_contig_fraction: float = 0.45,
) -> tuple[DefragCompactionEdge, ...]:
    """Schedule AOT asynchronous `/mesh0` compaction edges ahead of ops requiring contiguity.

    Enforces the `/mesh0` `CONTIG` peak cap (`<= 45%` of `/mesh0` capacity) at compile time
    so no runtime op ever silently escapes `/mesh0`.
    """
    req = set(contiguous_buffer_ids)
    if not req:
        return ()
    by_id = {b.buf_id: b for b in lifetimes}
    edges: list[DefragCompactionEdge] = []
    intervals: list[tuple[int, int, int]] = []
    for bid in sorted(req):
        lt = by_id.get(bid)
        if lt is None or lt.size_bytes <= 0:
            continue
        aln = _align_up(max(int(lt.size_bytes), metal_align_bytes), metal_align_bytes)
        npages = max(1, (aln + page_bytes - 1) // page_bytes)
        cons = int(lt.def_step)
        issue = max(0, cons - 1)
        edges.append(
            DefragCompactionEdge(
                buffer_id=bid,
                num_pages=npages,
                aligned_bytes=aln,
                issue_wave=issue,
                ready_wave=cons,
                consumer_wave=cons,
                sync_event_id=f"defrag_sync_{bid}_w{cons}",
            )
        )
        intervals.append((issue, max(cons, int(lt.last_use_step)), aln))
    if total_mesh0_bytes is not None and total_mesh0_bytes > 0 and intervals:
        cap = int(float(total_mesh0_bytes) * float(max_contig_fraction))
        pts: list[tuple[int, int]] = []
        for s, e, sz in intervals:
            pts.append((s, sz))
            pts.append((e + 1, -sz))
        pts.sort()
        cur = peak = 0
        for _, delta in pts:
            cur += delta
            if cur > peak:
                peak = cur
        if peak > cap:
            raise ValueError(f"AOT /mesh0 contiguous compaction peak {peak} B exceeds {max_contig_fraction:.0%} cap {cap} B")
    return tuple(edges)


__all__ = [
    "ArenaSlotAssignment", "BufferLifetime", "CooperativePageTablePlan", "CrossStepPageWindow",
    "DefragCompactionEdge", "ModelWeightSpec", "NodePageTablePlan", "OpScratchSpec", "PersistentStatePort",
    "ProgramPageTableEntry", "RingPingPongPlan", "RingPingPongTransfer", "TenancyConfig",
    "VRAMBreakdown", "VramCapacityEnvelope", "VramFootprintBreakdown", "WaveArenaPlan",
    "WaveSlabLifetime", "WaveSlabSlotAssignment", "WorkloadRegime",
    "check_vram_capacity_budget", "compute_coupled_vram_footprint", "compute_vram_breakdown",
    "extract_slab_lifetimes_from_fabric_schedule", "extract_slab_lifetimes_from_transfer_graph",
    "infer_op_scratch_specs", "ipc_peer_workspace", "kv_slot_bytes_per_head",
    "pack_cooperative_page_table", "pack_node_page_table", "pass_allocate_wave_arena_slots",
    "plan_aot_defrag_compactions", "plan_cross_step_page_windows", "scratch_specs_to_lifetimes", "solve_ring_pingpong_plan",
    "verify_wave_slab_safety",
]
