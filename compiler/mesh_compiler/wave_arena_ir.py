# SPDX-License-Identifier: Apache-2.0
"""Wave-Indexed Buffer Liveness & Crossing-Slab Aliasing Allocator.

Pure-Python compiler pass (ZERO ``numpy`` or runtime dependencies) unifying:
  1. Compute activation buffer interval-graph offset packing with alignment and
     cost-driven rematerialization checkpoint selection under memory budgets.
  2. Multi-wave RDMA / PCIe-IPC crossing-slab horizon coloring enforcing strict
     non-interference across peer retirement windows (preventing premature
     ``retire_db`` physical slab reuse races such as commit ``61e4f3260`` by
     construction).
  3. An independent safety verifier certifying zero byte-range overlaps across
     concurrently live compute buffers and zero slab reuse inside any peer
     retirement horizon.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .tile_monoid_ir import (
        ConcurrentTileTransferSchedule,
        FabricTileTransferSchedule,
        TileTransferGraph,
    )


def _align_up(value: int, align: int) -> int:
    if value <= 0:
        return 0
    a = max(1, int(align))
    return ((int(value) + a - 1) // a) * a


@dataclass(frozen=True)
class BufferLifetime:
    """Compute activation/intermediate buffer liveness interval ``[def_step, last_use_step]``."""

    buf_id: str
    size_bytes: int
    def_step: int
    last_use_step: int
    align_bytes: int = 256
    pinned: bool = False
    is_checkpoint: bool = False
    remat_cost_us: float = 0.0

    def __post_init__(self) -> None:
        if not self.buf_id:
            raise ValueError("BufferLifetime.buf_id must be non-empty")
        if int(self.size_bytes) < 0:
            raise ValueError(f"BufferLifetime.size_bytes must be >= 0, got {self.size_bytes}")
        if int(self.align_bytes) < 1:
            raise ValueError(f"BufferLifetime.align_bytes must be >= 1, got {self.align_bytes}")
        if int(self.last_use_step) < int(self.def_step):
            raise ValueError(
                f"BufferLifetime {self.buf_id!r}: last_use_step ({self.last_use_step}) "
                f"< def_step ({self.def_step})"
            )

    @property
    def aligned_size_bytes(self) -> int:
        return _align_up(self.size_bytes, self.align_bytes)

    @property
    def step_span(self) -> int:
        return int(self.last_use_step) - int(self.def_step)


@dataclass(frozen=True)
class OpScratchSpec:
    """Intra-op multi-stage scratch buffer requirement live only during ``op_step``."""

    scratch_id: str
    op_step: int
    size_bytes: int
    purpose: str
    align_bytes: int = 256

    def __post_init__(self) -> None:
        if not self.scratch_id:
            raise ValueError("OpScratchSpec.scratch_id must be non-empty")
        if int(self.op_step) < 0:
            raise ValueError(f"OpScratchSpec.op_step must be >= 0, got {self.op_step}")
        if int(self.size_bytes) < 0:
            raise ValueError(f"OpScratchSpec.size_bytes must be >= 0, got {self.size_bytes}")
        if int(self.align_bytes) < 1:
            raise ValueError(f"OpScratchSpec.align_bytes must be >= 1, got {self.align_bytes}")

    @property
    def aligned_size_bytes(self) -> int:
        return _align_up(self.size_bytes, self.align_bytes)


@dataclass(frozen=True)
class WaveSlabLifetime:
    """RDMA/IPC crossing-slab lifetime spanning ``[publish_wave, max_peer_retire_wave]``."""

    slab_id: str
    size_bytes: int
    publish_wave: int
    max_peer_retire_wave: int
    vc_id: int = 0
    peer_mask: int = 0

    def __post_init__(self) -> None:
        if not self.slab_id:
            raise ValueError("WaveSlabLifetime.slab_id must be non-empty")
        if int(self.size_bytes) < 0:
            raise ValueError(f"WaveSlabLifetime.size_bytes must be >= 0, got {self.size_bytes}")
        if int(self.max_peer_retire_wave) < int(self.publish_wave):
            raise ValueError(
                f"WaveSlabLifetime {self.slab_id!r}: max_peer_retire_wave "
                f"({self.max_peer_retire_wave}) < publish_wave ({self.publish_wave})"
            )


@dataclass(frozen=True)
class ArenaSlotAssignment:
    """Physical byte-offset assignment for one compute buffer inside the activation arena."""

    buf_id: str
    slot_index: int
    byte_offset: int
    size_bytes: int
    start_step: int
    end_step: int


@dataclass(frozen=True)
class WaveSlabSlotAssignment:
    """Physical ring-slab assignment for one crossing slab with explicit retire horizon."""

    slab_id: str
    physical_slab_idx: int
    byte_offset: int
    publish_wave: int
    retire_horizon_wave: int


@dataclass(frozen=True)
class WaveArenaPlan:
    """Unified compute-arena + multi-wave crossing-slab allocation plan."""

    buffer_slots: tuple[ArenaSlotAssignment, ...]
    slab_slots: tuple[WaveSlabSlotAssignment, ...]
    peak_activation_bytes: int
    unaliased_activation_bytes: int
    num_physical_slabs: int
    slab_horizon_waves: int
    checkpoint_ids: tuple[str, ...]

    @property
    def compression_ratio(self) -> float:
        if self.peak_activation_bytes <= 0:
            return 1.0
        return float(self.unaliased_activation_bytes) / float(self.peak_activation_bytes)

    def slot_for_buffer(self, buf_id: str) -> ArenaSlotAssignment | None:
        for slot in self.buffer_slots:
            if slot.buf_id == buf_id:
                return slot
        return None

    def slot_for_slab(self, slab_id: str) -> WaveSlabSlotAssignment | None:
        for slot in self.slab_slots:
            if slot.slab_id == slab_id:
                return slot
        return None


def _steps_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Closed-interval liveness overlap: step ``s`` reads inputs while writing outputs."""
    return int(a_start) <= int(b_end) and int(b_start) <= int(a_end)


def _ranges_overlap(a_off: int, a_sz: int, b_off: int, b_sz: int) -> bool:
    if a_sz <= 0 or b_sz <= 0:
        return False
    return int(a_off) < int(b_off) + int(b_sz) and int(b_off) < int(a_off) + int(a_sz)


def _pack_buffers_with_order(
    ordered: Sequence[BufferLifetime],
    *,
    best_fit: bool,
) -> tuple[dict[str, tuple[int, int]], int]:
    """Pack compute buffers into non-overlapping aligned byte ranges."""
    placed: list[tuple[BufferLifetime, int, int]] = []
    assignments: dict[str, tuple[int, int]] = {}
    peak = 0

    for buf in ordered:
        sz = buf.aligned_size_bytes
        align = max(1, int(buf.align_bytes))
        if sz == 0:
            assignments[buf.buf_id] = (0, 0)
            placed.append((buf, 0, 0))
            continue

        occupied: list[tuple[int, int]] = []
        for other, o_off, o_sz in placed:
            if o_sz > 0 and _steps_overlap(
                buf.def_step, buf.last_use_step, other.def_step, other.last_use_step
            ):
                occupied.append((o_off, o_off + o_sz))
        occupied.sort()

        # Merge overlapping/adjacent occupied byte spans for O(k) gap scan.
        merged: list[tuple[int, int]] = []
        for lo, hi in occupied:
            if merged and lo <= merged[-1][1]:
                if hi > merged[-1][1]:
                    merged[-1] = (merged[-1][0], hi)
            else:
                merged.append((lo, hi))

        cursor = 0
        chosen_offset: int | None = None
        best_waste: int | None = None

        for occ_lo, occ_hi in merged:
            cand = _align_up(cursor, align)
            if cand + sz <= occ_lo:
                if not best_fit:
                    chosen_offset = cand
                    break
                waste = occ_lo - (cand + sz)
                if best_waste is None or waste < best_waste or (
                    waste == best_waste and chosen_offset is not None and cand < chosen_offset
                ):
                    best_waste = waste
                    chosen_offset = cand
            if occ_hi > cursor:
                cursor = occ_hi

        if chosen_offset is None:
            chosen_offset = _align_up(cursor, align)

        assignments[buf.buf_id] = (chosen_offset, sz)
        placed.append((buf, chosen_offset, sz))
        end_byte = chosen_offset + sz
        if end_byte > peak:
            peak = end_byte

    return assignments, peak


def _allocate_compute_buffers(
    buffers: Sequence[BufferLifetime],
) -> tuple[tuple[ArenaSlotAssignment, ...], int]:
    """Run interval-graph offset packing under multiple orderings and pick minimal peak."""
    if not buffers:
        return (), 0

    order_size_desc = sorted(
        buffers,
        key=lambda b: (-b.aligned_size_bytes, -b.step_span, b.def_step, b.buf_id),
    )
    order_left_edge = sorted(
        buffers,
        key=lambda b: (b.def_step, -b.aligned_size_bytes, b.last_use_step, b.buf_id),
    )
    order_span_desc = sorted(
        buffers,
        key=lambda b: (-(b.aligned_size_bytes * max(1, b.step_span)), b.def_step, b.buf_id),
    )

    candidates = (
        _pack_buffers_with_order(order_size_desc, best_fit=True),
        _pack_buffers_with_order(order_left_edge, best_fit=False),
        _pack_buffers_with_order(order_left_edge, best_fit=True),
        _pack_buffers_with_order(order_span_desc, best_fit=True),
    )
    best_assign, best_peak = min(candidates, key=lambda item: item[1])

    unique_offsets = sorted({off for off, _ in best_assign.values()})
    offset_to_slot = {off: idx for idx, off in enumerate(unique_offsets)}

    slots = tuple(
        ArenaSlotAssignment(
            buf_id=b.buf_id,
            slot_index=offset_to_slot[best_assign[b.buf_id][0]],
            byte_offset=best_assign[b.buf_id][0],
            size_bytes=best_assign[b.buf_id][1],
            start_step=int(b.def_step),
            end_step=int(b.last_use_step),
        )
        for b in buffers
    )
    return slots, best_peak


def _select_remat_victim(
    active: Sequence[BufferLifetime],
    slots: Sequence[ArenaSlotAssignment],
    peak_bytes: int,
) -> BufferLifetime | None:
    """Select lowest-``remat_cost_us`` non-pinned intermediate contributing to peak pressure."""
    eligible = [b for b in active if not b.pinned and not b.is_checkpoint]
    if not eligible:
        return None

    # Find the step(s) with maximal live activation volume.
    steps = sorted({s for b in active for s in (int(b.def_step), int(b.last_use_step))})
    max_live = -1
    peak_steps: set[int] = set()
    for step in steps:
        live_sz = sum(
            b.aligned_size_bytes for b in active if int(b.def_step) <= step <= int(b.last_use_step)
        )
        if live_sz > max_live:
            max_live = live_sz
            peak_steps = {step}
        elif live_sz == max_live:
            peak_steps.add(step)

    by_id = {b.buf_id: b for b in eligible}
    peak_contributors = [
        b
        for b in eligible
        if any(int(b.def_step) <= st <= int(b.last_use_step) for st in peak_steps)
    ]
    if not peak_contributors:
        # Fallback to any eligible buffer touching the high-water mark, else all eligible.
        hwm_ids = {s.buf_id for s in slots if s.byte_offset + s.size_bytes >= peak_bytes}
        peak_contributors = [by_id[bid] for bid in hwm_ids if bid in by_id] or eligible

    return min(
        peak_contributors,
        key=lambda b: (
            float(b.remat_cost_us),
            -(b.aligned_size_bytes * max(1, b.step_span)),
            -b.aligned_size_bytes,
            b.buf_id,
        ),
    )


def _allocate_wave_slabs(
    slab_lifetimes: Sequence[WaveSlabLifetime],
    *,
    retire_guard_waves: int,
    slab_align_bytes: int = 256,
) -> tuple[tuple[WaveSlabSlotAssignment, ...], int, int]:
    """Exact start-wave ordered interval coloring for multi-wave RDMA/IPC crossing slabs.

    Enforces strict non-interference: two crossing slabs ``s1, s2`` (ordered by
    ``publish_wave``) may share ``physical_slab_idx`` ONLY if
    ``s2.publish_wave >= s1.max_peer_retire_wave + retire_guard_waves`` (and strictly
    later than ``s1.publish_wave`` when ``retire_guard_waves == 0``).
    """
    if not slab_lifetimes:
        return (), 0, 0

    guard = max(0, int(retire_guard_waves))
    ordered = sorted(
        slab_lifetimes,
        key=lambda s: (int(s.publish_wave), int(s.max_peer_retire_wave), -int(s.size_bytes), s.slab_id),
    )

    free_at_wave: list[int] = []
    slab_max_bytes: list[int] = []
    slab_to_phys: dict[str, tuple[int, int]] = {}

    for slab in ordered:
        pub = int(slab.publish_wave)
        retire_horizon = int(slab.max_peer_retire_wave) + guard
        min_next_pub = max(retire_horizon, pub + 1)
        sz = _align_up(slab.size_bytes, slab_align_bytes)

        # Prefer an already-retired physical slab that already fits ``sz`` (best fit),
        # otherwise the lowest-index retired physical slab.
        chosen_idx: int | None = None
        best_key: tuple[int, int, int] | None = None
        for idx, ready_wave in enumerate(free_at_wave):
            if pub >= ready_wave:
                fits = 0 if slab_max_bytes[idx] >= sz else 1
                size_diff = abs(slab_max_bytes[idx] - sz)
                cand_key = (fits, size_diff, idx)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    chosen_idx = idx

        if chosen_idx is None:
            chosen_idx = len(free_at_wave)
            free_at_wave.append(min_next_pub)
            slab_max_bytes.append(sz)
        else:
            free_at_wave[chosen_idx] = min_next_pub
            if sz > slab_max_bytes[chosen_idx]:
                slab_max_bytes[chosen_idx] = sz

        slab_to_phys[slab.slab_id] = (chosen_idx, retire_horizon)

    phys_offsets: list[int] = []
    cursor = 0
    for max_sz in slab_max_bytes:
        phys_offsets.append(cursor)
        cursor += max(slab_align_bytes, max_sz)

    assignments = tuple(
        WaveSlabSlotAssignment(
            slab_id=s.slab_id,
            physical_slab_idx=slab_to_phys[s.slab_id][0],
            byte_offset=phys_offsets[slab_to_phys[s.slab_id][0]],
            publish_wave=int(s.publish_wave),
            retire_horizon_wave=slab_to_phys[s.slab_id][1],
        )
        for s in slab_lifetimes
    )
    horizon_waves = max((a.retire_horizon_wave - a.publish_wave for a in assignments), default=0)
    return assignments, len(slab_max_bytes), horizon_waves


def pass_allocate_wave_arena_slots(
    buffer_lifetimes: Sequence[BufferLifetime],
    slab_lifetimes: Sequence[WaveSlabLifetime] = (),
    *,
    retire_guard_waves: int = 1,
    max_activation_bytes: int | None = None,
) -> WaveArenaPlan:
    """Allocate compute activation arena offsets + race-free wave crossing slabs.

    Args:
        buffer_lifetimes: Compute buffer lifetimes ``(def_step, last_use_step)``.
        slab_lifetimes: Optional crossing-slab lifetimes ``(publish_wave, max_peer_retire_wave)``.
        retire_guard_waves: Minimum wave guard between ``s1.max_peer_retire_wave`` and
            ``s2.publish_wave`` before physical slab reuse is permitted (default ``1``).
        max_activation_bytes: Optional peak activation arena cap. When exceeded, iteratively
            marks lowest-``remat_cost_us`` non-pinned intermediates for rematerialization.

    Returns:
        A verified ``WaveArenaPlan``.
    """
    buf_list = list(buffer_lifetimes)
    slab_list = list(slab_lifetimes)

    seen_bufs: set[str] = set()
    for b in buf_list:
        if b.buf_id in seen_bufs:
            raise ValueError(f"Duplicate BufferLifetime buf_id: {b.buf_id!r}")
        seen_bufs.add(b.buf_id)

    seen_slabs: set[str] = set()
    for s in slab_list:
        if s.slab_id in seen_slabs:
            raise ValueError(f"Duplicate WaveSlabLifetime slab_id: {s.slab_id!r}")
        seen_slabs.add(s.slab_id)

    unaliased_bytes = sum(b.aligned_size_bytes for b in buf_list)

    active = list(buf_list)
    remat_checkpoints: list[str] = []
    buffer_slots, peak_bytes = _allocate_compute_buffers(active)

    if max_activation_bytes is not None:
        budget = max(0, int(max_activation_bytes))
        while peak_bytes > budget:
            victim = _select_remat_victim(active, buffer_slots, peak_bytes)
            if victim is None:
                break
            remat_checkpoints.append(victim.buf_id)
            active = [b for b in active if b.buf_id != victim.buf_id]
            buffer_slots, peak_bytes = _allocate_compute_buffers(active)

    slab_slots, num_phys_slabs, slab_horizon = _allocate_wave_slabs(
        slab_list,
        retire_guard_waves=retire_guard_waves,
    )

    return WaveArenaPlan(
        buffer_slots=buffer_slots,
        slab_slots=slab_slots,
        peak_activation_bytes=peak_bytes,
        unaliased_activation_bytes=unaliased_bytes,
        num_physical_slabs=num_phys_slabs,
        slab_horizon_waves=slab_horizon,
        checkpoint_ids=tuple(remat_checkpoints),
    )


def verify_wave_slab_safety(
    plan: WaveArenaPlan,
    buffer_lifetimes: Sequence[BufferLifetime],
    slab_lifetimes: Sequence[WaveSlabLifetime] = (),
    *,
    retire_guard_waves: int = 1,
) -> tuple[bool, list[str]]:
    """Independently verify compute-arena non-overlap AND wave crossing-slab retire safety.

    Returns:
        ``(is_safe, violations)`` where ``is_safe`` is ``True`` iff ``violations`` is empty.
    """
    violations: list[str] = []
    guard = max(0, int(retire_guard_waves))

    # --- 1. Compute activation buffer arena verification ---
    buf_by_id = {b.buf_id: b for b in buffer_lifetimes}
    slot_by_buf: dict[str, ArenaSlotAssignment] = {}
    checkpoint_set = set(plan.checkpoint_ids)

    for slot in plan.buffer_slots:
        if slot.buf_id in slot_by_buf:
            violations.append(f"Duplicate ArenaSlotAssignment for buffer {slot.buf_id!r}")
            continue
        slot_by_buf[slot.buf_id] = slot
        if slot.byte_offset < 0 or slot.size_bytes < 0:
            violations.append(
                f"Negative offset/size for buffer {slot.buf_id!r}: "
                f"offset={slot.byte_offset}, size={slot.size_bytes}"
            )
        if slot.byte_offset + slot.size_bytes > plan.peak_activation_bytes:
            violations.append(
                f"Buffer {slot.buf_id!r} exceeds peak_activation_bytes: "
                f"{slot.byte_offset + slot.size_bytes} > {plan.peak_activation_bytes}"
            )
        lt = buf_by_id.get(slot.buf_id)
        if lt is not None:
            if (slot.byte_offset % max(1, lt.align_bytes)) != 0:
                violations.append(
                    f"Buffer {slot.buf_id!r} offset {slot.byte_offset} not aligned to {lt.align_bytes}"
                )
            if slot.size_bytes < lt.size_bytes:
                violations.append(
                    f"Buffer {slot.buf_id!r} assigned {slot.size_bytes}B < required {lt.size_bytes}B"
                )
            if slot.start_step > lt.def_step or slot.end_step < lt.last_use_step:
                violations.append(
                    f"Buffer {slot.buf_id!r} slot steps [{slot.start_step}, {slot.end_step}] "
                    f"do not cover lifetime [{lt.def_step}, {lt.last_use_step}]"
                )

    for lt in buffer_lifetimes:
        if lt.buf_id not in slot_by_buf:
            if lt.buf_id not in checkpoint_set:
                violations.append(
                    f"Missing ArenaSlotAssignment for non-checkpoint buffer {lt.buf_id!r}"
                )
            elif lt.pinned:
                violations.append(
                    f"Pinned buffer {lt.buf_id!r} was illegally evicted into checkpoint_ids"
                )

    slots_list = list(plan.buffer_slots)
    for i in range(len(slots_list)):
        a = slots_list[i]
        a_lt = buf_by_id.get(a.buf_id)
        a_start = a_lt.def_step if a_lt is not None else a.start_step
        a_end = a_lt.last_use_step if a_lt is not None else a.end_step
        for j in range(i + 1, len(slots_list)):
            b = slots_list[j]
            b_lt = buf_by_id.get(b.buf_id)
            b_start = b_lt.def_step if b_lt is not None else b.start_step
            b_end = b_lt.last_use_step if b_lt is not None else b.end_step
            if _steps_overlap(a_start, a_end, b_start, b_end) and _ranges_overlap(
                a.byte_offset, a.size_bytes, b.byte_offset, b.size_bytes
            ):
                violations.append(
                    f"Compute buffer byte overlap between {a.buf_id!r} "
                    f"[{a.byte_offset}, {a.byte_offset + a.size_bytes})@[{a_start},{a_end}] and "
                    f"{b.buf_id!r} [{b.byte_offset}, {b.byte_offset + b.size_bytes})@[{b_start},{b_end}]"
                )

    # --- 2. Multi-wave RDMA/IPC crossing-slab verification ---
    slab_by_id = {s.slab_id: s for s in slab_lifetimes}
    slot_by_slab: dict[str, WaveSlabSlotAssignment] = {}
    for sslot in plan.slab_slots:
        if sslot.slab_id in slot_by_slab:
            violations.append(f"Duplicate WaveSlabSlotAssignment for slab {sslot.slab_id!r}")
            continue
        slot_by_slab[sslot.slab_id] = sslot
        if sslot.physical_slab_idx < 0 or (
            plan.num_physical_slabs > 0 and sslot.physical_slab_idx >= plan.num_physical_slabs
        ):
            violations.append(
                f"Slab {sslot.slab_id!r} physical_slab_idx {sslot.physical_slab_idx} "
                f"out of range [0, {plan.num_physical_slabs})"
            )
        slt = slab_by_id.get(sslot.slab_id)
        if slt is not None:
            min_horizon = int(slt.max_peer_retire_wave) + guard
            if sslot.retire_horizon_wave < min_horizon:
                violations.append(
                    f"Slab {sslot.slab_id!r} retire_horizon_wave {sslot.retire_horizon_wave} "
                    f"< required {min_horizon} (max_peer_retire_wave={slt.max_peer_retire_wave} + guard={guard})"
                )

    for slt in slab_lifetimes:
        if slt.slab_id not in slot_by_slab:
            violations.append(f"Missing WaveSlabSlotAssignment for slab {slt.slab_id!r}")

    slab_slots_list = list(plan.slab_slots)
    for i in range(len(slab_slots_list)):
        sa = slab_slots_list[i]
        la = slab_by_id.get(sa.slab_id)
        pub_a = int(la.publish_wave) if la is not None else int(sa.publish_wave)
        ret_a = int(la.max_peer_retire_wave) if la is not None else (int(sa.retire_horizon_wave) - guard)
        sz_a = int(la.size_bytes) if la is not None else 0

        for j in range(i + 1, len(slab_slots_list)):
            sb = slab_slots_list[j]
            lb = slab_by_id.get(sb.slab_id)
            pub_b = int(lb.publish_wave) if lb is not None else int(sb.publish_wave)
            ret_b = int(lb.max_peer_retire_wave) if lb is not None else (int(sb.retire_horizon_wave) - guard)
            sz_b = int(lb.size_bytes) if lb is not None else 0

            # Order (earlier, later) by (publish_wave, max_peer_retire_wave)
            if (pub_a, ret_a) <= (pub_b, ret_b):
                e_id, e_pub, e_ret = sa.slab_id, pub_a, ret_a
                l_id, l_pub = sb.slab_id, pub_b
            else:
                e_id, e_pub, e_ret = sb.slab_id, pub_b, ret_b
                l_id, l_pub = sa.slab_id, pub_a

            required_wave = e_ret + guard
            wave_conflict = (l_pub < required_wave) or (guard == 0 and l_pub <= e_pub)

            if sa.physical_slab_idx == sb.physical_slab_idx and wave_conflict:
                violations.append(
                    f"Premature physical slab {sa.physical_slab_idx} reuse hazard: "
                    f"{l_id!r} published at wave {l_pub} before {e_id!r} retired "
                    f"(max_peer_retire_wave={e_ret}, retire_guard_waves={guard}, "
                    f"required publish_wave>={required_wave})"
                )
            elif (
                sa.physical_slab_idx != sb.physical_slab_idx
                and wave_conflict
                and _ranges_overlap(sa.byte_offset, sz_a, sb.byte_offset, sz_b)
            ):
                violations.append(
                    f"Concurrent crossing-slab byte overlap between {sa.slab_id!r} "
                    f"(phys={sa.physical_slab_idx}, off={sa.byte_offset}) and "
                    f"{sb.slab_id!r} (phys={sb.physical_slab_idx}, off={sb.byte_offset})"
                )

    return (len(violations) == 0, violations)


def extract_slab_lifetimes_from_transfer_graph(
    graph: "TileTransferGraph",
    *,
    retire_lag_waves: int = 2,
) -> list[WaveSlabLifetime]:
    """Derive ``WaveSlabLifetime`` entries from a ``TileTransferGraph``.

    Computes exact topological wave indices from ``tier``, ``depends_on``, and
    ``stream_depends_on``, derives pairwise ``peer_mask`` bits from endpoint
    placements, and extends ``max_peer_retire_wave`` across both ``retire_lag_waves``
    and any downstream dependent wave.
    """
    edges = tuple(graph.edges)
    if not edges:
        return []

    by_id = {e.edge_id: e for e in edges}
    wave_of: dict[str, int] = {}

    def _compute_wave(eid: str, visiting: set[str]) -> int:
        if eid in wave_of:
            return wave_of[eid]
        if eid in visiting:
            return int(by_id[eid].tier)
        visiting.add(eid)
        e = by_id[eid]
        w = max(0, int(e.tier))
        for dep in e.depends_on:
            if dep in by_id:
                w = max(w, _compute_wave(dep, visiting) + 1)
        for sdep in e.stream_depends_on:
            if sdep in by_id:
                w = max(w, _compute_wave(sdep, visiting) + 1)
        visiting.discard(eid)
        wave_of[eid] = w
        return w

    for e in edges:
        _compute_wave(e.edge_id, set())

    # Track latest downstream wave consuming each edge so slabs stay live through consumers.
    max_consumer_wave: dict[str, int] = {e.edge_id: wave_of[e.edge_id] for e in edges}
    for e in edges:
        ew = wave_of[e.edge_id]
        for dep in e.depends_on + e.stream_depends_on:
            if dep in max_consumer_wave and ew > max_consumer_wave[dep]:
                max_consumer_wave[dep] = ew

    lag = max(0, int(retire_lag_waves))
    vc_counter: dict[str, int] = {}
    out: list[WaveSlabLifetime] = []

    for e in edges:
        pub_w = wave_of[e.edge_id]
        if e.src.node_id != e.dst.node_id:
            pmask = (1 << (int(e.src.node_id) & 31)) | (1 << (int(e.dst.node_id) & 31))
        elif e.src.device_id != e.dst.device_id:
            pmask = (1 << (int(e.src.device_id) & 31)) | (1 << (int(e.dst.device_id) & 31))
        else:
            pmask = 0

        eff_lag = max(lag, 2) if pmask != 0 else lag
        retire_w = max(pub_w + eff_lag, max_consumer_wave[e.edge_id])

        link_key = e.link_id or f"n{e.src.node_id}d{e.src.device_id}_n{e.dst.node_id}d{e.dst.device_id}"
        vc_id = vc_counter.get(link_key, 0)
        vc_counter[link_key] = vc_id + 1

        out.append(
            WaveSlabLifetime(
                slab_id=e.edge_id,
                size_bytes=max(64, int(e.wire_bytes)),
                publish_wave=pub_w,
                max_peer_retire_wave=retire_w,
                vc_id=vc_id,
                peer_mask=pmask,
            )
        )
    return out


def extract_slab_lifetimes_from_fabric_schedule(
    schedule: "FabricTileTransferSchedule | ConcurrentTileTransferSchedule",
    *,
    retire_lag_waves: int = 2,
) -> list[WaveSlabLifetime]:
    """Derive chunk-granular ``WaveSlabLifetime``s from a compiled transfer schedule."""
    pub_ops = [op for op in schedule.ops if op.kind == "tile_publish"]
    if not pub_ops:
        return []

    lag = max(0, int(retire_lag_waves))
    # Build wave per (edge_id, chunk_id) respecting depends_on and stream_depends_on.
    by_edge_chunks: dict[str, list[int]] = {}
    edge_map = {}
    tok_map = {}
    for op in pub_ops:
        eid = op.edge.edge_id
        cid = int(op.token.chunk_id)
        by_edge_chunks.setdefault(eid, []).append(cid)
        edge_map[eid] = op.edge
        tok_map[(eid, cid)] = op.token

    unit_wave: dict[tuple[str, int], int] = {}

    def _unit_w(eid: str, cid: int, visiting: set[tuple[str, int]]) -> int:
        key = (eid, cid)
        if key in unit_wave:
            return unit_wave[key]
        if key in visiting:
            return max(0, int(edge_map[eid].tier)) + cid
        visiting.add(key)
        e = edge_map[eid]
        base_w = max(0, int(e.tier))
        for dep in e.depends_on:
            if dep in by_edge_chunks:
                for dcid in by_edge_chunks[dep]:
                    base_w = max(base_w, _unit_w(dep, dcid, visiting) + 1)
        w = base_w + cid
        for sdep in e.stream_depends_on:
            if sdep in by_edge_chunks:
                target_cid = cid if (sdep, cid) in tok_map else by_edge_chunks[sdep][-1]
                w = max(w, _unit_w(sdep, target_cid, visiting) + 1)
        visiting.discard(key)
        unit_wave[key] = w
        return w

    for op in pub_ops:
        _unit_w(op.edge.edge_id, int(op.token.chunk_id), set())

    max_consumer: dict[tuple[str, int], int] = dict(unit_wave)
    for op in pub_ops:
        e = op.edge
        cid = int(op.token.chunk_id)
        uw = unit_wave[(e.edge_id, cid)]
        for dep in e.depends_on:
            if dep in by_edge_chunks:
                for dcid in by_edge_chunks[dep]:
                    if uw > max_consumer[(dep, dcid)]:
                        max_consumer[(dep, dcid)] = uw
        for sdep in e.stream_depends_on:
            if sdep in by_edge_chunks:
                target_cid = cid if (sdep, cid) in tok_map else by_edge_chunks[sdep][-1]
                if uw > max_consumer[(sdep, target_cid)]:
                    max_consumer[(sdep, target_cid)] = uw

    out: list[WaveSlabLifetime] = []
    for op in pub_ops:
        e = op.edge
        tok = op.token
        key = (e.edge_id, int(tok.chunk_id))
        pub_w = unit_wave[key]
        if e.src.node_id != e.dst.node_id:
            pmask = (1 << (int(e.src.node_id) & 31)) | (1 << (int(e.dst.node_id) & 31))
        elif e.src.device_id != e.dst.device_id:
            pmask = (1 << (int(e.src.device_id) & 31)) | (1 << (int(e.dst.device_id) & 31))
        else:
            pmask = 0
        eff_lag = max(lag, 2) if pmask != 0 else lag
        retire_w = max(pub_w + eff_lag, max_consumer[key])
        out.append(
            WaveSlabLifetime(
                slab_id=tok.token_id,
                size_bytes=max(64, int(tok.wire_bytes)),
                publish_wave=pub_w,
                max_peer_retire_wave=retire_w,
                vc_id=int(tok.vc.vc_id),
                peer_mask=pmask,
            )
        )
    return out


def infer_op_scratch_specs(
    op_step: int,
    op_id: str,
    lowering_isa_value: str,
    *,
    batch: int = 1,
    m: int = 0,
    n: int = 0,
    d_state: int = 0,
    head_dim: int = 0,
    q_len: int = 0,
    split_factor: int = 1,
    needs_gate_up_scratch: bool = False,
    needs_fa4_lse_scratch: bool = False,
    align_bytes: int = 256,
) -> tuple[OpScratchSpec, ...]:
    """Infer intra-op multi-stage scratch buffer specs for a scheduled op."""
    isa = lowering_isa_value.strip().lower()
    b = max(1, int(batch))
    sf = max(1, int(split_factor))
    step = int(op_step)
    m_i = int(m)
    n_i = int(n)
    d_i = int(d_state)
    hd_i = int(head_dim)
    q_i = int(q_len)
    align = int(align_bytes)

    specs: list[OpScratchSpec] = []
    if isa == "sm120_tc_jit_splitk" and sf > 1 and m_i > 0 and n_i > 0:
        specs.append(
            OpScratchSpec(
                scratch_id=f"__scratch_{op_id}_splitk_partial",
                op_step=step,
                size_bytes=b * sf * m_i * n_i * 4,
                purpose="splitk_partial",
                align_bytes=align,
            )
        )
    if isa in ("sm120_c2_chunked", "apple_air_c2_chunked") and sf > 1 and d_i > 0:
        chunk_bytes = b * sf * d_i * 4
        specs.append(
            OpScratchSpec(
                scratch_id=f"__scratch_{op_id}_c2_chunk_a",
                op_step=step,
                size_bytes=chunk_bytes,
                purpose="c2_chunk_a",
                align_bytes=align,
            )
        )
        specs.append(
            OpScratchSpec(
                scratch_id=f"__scratch_{op_id}_c2_chunk_b",
                op_step=step,
                size_bytes=chunk_bytes,
                purpose="c2_chunk_b",
                align_bytes=align,
            )
        )
    if isa == "sm120_tc_splitkv_fa" and sf > 1 and q_i > 0 and hd_i > 0:
        specs.append(
            OpScratchSpec(
                scratch_id=f"__scratch_{op_id}_splitkv_partial",
                op_step=step,
                size_bytes=b * sf * q_i * hd_i * 4,
                purpose="splitkv_partial",
                align_bytes=align,
            )
        )
        specs.append(
            OpScratchSpec(
                scratch_id=f"__scratch_{op_id}_splitkv_lse",
                op_step=step,
                size_bytes=b * sf * q_i * 4,
                purpose="splitkv_lse",
                align_bytes=align,
            )
        )
    if needs_gate_up_scratch and m_i > 0 and n_i > 0:
        specs.append(
            OpScratchSpec(
                scratch_id=f"__scratch_{op_id}_gate_up",
                op_step=step,
                size_bytes=b * m_i * n_i * 2,
                purpose="gate_up_scratch",
                align_bytes=align,
            )
        )
    if needs_fa4_lse_scratch and q_i > 0:
        specs.append(
            OpScratchSpec(
                scratch_id=f"__scratch_{op_id}_fa4_lse",
                op_step=step,
                size_bytes=b * q_i * 4,
                purpose="fa4_lse",
                align_bytes=align,
            )
        )
    return tuple(specs)


def scratch_specs_to_lifetimes(
    specs: Sequence[OpScratchSpec],
) -> tuple[BufferLifetime, ...]:
    """Convert intra-op ``OpScratchSpec`` entries to pinned ``BufferLifetime``s.

    Each non-empty scratch buffer spans only ``[op_step, op_step]`` with
    ``pinned=True`` so remat budgeting never evicts intra-op scratch while
    ``_allocate_compute_buffers`` still aliases scratch across non-overlapping
    steps.
    """
    return tuple(
        BufferLifetime(
            buf_id=spec.scratch_id,
            size_bytes=spec.size_bytes,
            def_step=spec.op_step,
            last_use_step=spec.op_step,
            align_bytes=spec.align_bytes,
            pinned=True,
            is_checkpoint=False,
            remat_cost_us=0.0,
        )
        for spec in specs
        if spec.size_bytes > 0
    )


@dataclass(frozen=True)
class PersistentStatePort:
    """Loop-carried persistent state port shared across cooperating programs."""

    port_id: str
    in_edge: str
    out_edge: str
    size_bytes: int
    align_bytes: int = 256
    is_kv_cache: bool = False
    step_cursor_edge: str | None = None

    def __post_init__(self) -> None:
        if not self.port_id:
            raise ValueError("PersistentStatePort.port_id must be non-empty")
        if not self.in_edge:
            raise ValueError("PersistentStatePort.in_edge must be non-empty")
        if not self.out_edge:
            raise ValueError("PersistentStatePort.out_edge must be non-empty")
        if int(self.size_bytes) < 0:
            raise ValueError(
                f"PersistentStatePort.size_bytes must be >= 0, got {self.size_bytes}"
            )
        if int(self.align_bytes) < 1:
            raise ValueError(
                f"PersistentStatePort.align_bytes must be >= 1, got {self.align_bytes}"
            )

    @property
    def aligned_size_bytes(self) -> int:
        return _align_up(self.size_bytes, self.align_bytes)


@dataclass(frozen=True)
class ProgramPageTableEntry:
    """Single program's lifetimes and persistent ports positioned on the global phase timeline."""

    program_id: str
    phase_start: int
    buffer_lifetimes: tuple[BufferLifetime, ...]
    slab_lifetimes: tuple[WaveSlabLifetime, ...] = ()
    persistent_ports: tuple[PersistentStatePort, ...] = ()

    def __post_init__(self) -> None:
        if not self.program_id:
            raise ValueError("ProgramPageTableEntry.program_id must be non-empty")
        if int(self.phase_start) < 0:
            raise ValueError(
                f"ProgramPageTableEntry.phase_start must be >= 0, got {self.phase_start}"
            )

    @property
    def phase_span(self) -> int:
        if not self.buffer_lifetimes:
            return 1
        return max(1, max(int(b.last_use_step) for b in self.buffer_lifetimes) + 1)

    @property
    def phase_end(self) -> int:
        return int(self.phase_start) + self.phase_span - 1


@dataclass(frozen=True)
class CooperativePageTablePlan:
    """Unified page-table layout across one or more cooperating programs."""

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
            "program_ids": list(self.program_ids),
            "page_bytes": int(self.page_bytes),
            "persistent_bytes": int(self.persistent_bytes),
            "transient_peak_bytes": int(self.transient_peak_bytes),
            "total_page_table_bytes": int(self.total_page_table_bytes),
            "unaliased_transient_bytes": int(self.unaliased_transient_bytes),
            "compression_ratio": round(float(self.compression_ratio), 4),
            "persistent_port_count": len(self.persistent_offsets),
            "persistent_offsets": dict(self.persistent_offsets),
            "program_buffer_counts": {
                pid: len(offs) for pid, offs in self.program_buffer_offsets.items()
            },
            "slab_count": len(self.slab_offsets),
            "remat_checkpoints": list(self.remat_checkpoints),
        }


def pack_cooperative_page_table(
    programs: Sequence[ProgramPageTableEntry],
    *,
    page_bytes: int = 4096,
    max_total_bytes: int | None = None,
    retire_guard_waves: int = 1,
) -> CooperativePageTablePlan:
    """Pack one or more cooperating programs onto a single unified page table.

    Layout:
      ``[0, persistent_bytes)``: deduplicated loop-carried ``PersistentStatePort`` region.
      ``[persistent_bytes, persistent_bytes + transient_peak_bytes)``: cooperatively
      aliased transient activations and pinned intra-op scratch.
      ``[persistent_bytes + transient_peak_bytes, total_page_table_bytes)``: crossing slabs.
    """
    page_sz = int(page_bytes)
    if page_sz < 256:
        raise ValueError(f"page_bytes must be >= 256, got {page_bytes}")

    seen_progs: set[str] = set()
    for prog in programs:
        if prog.program_id in seen_progs:
            raise ValueError(
                f"Duplicate program_id in cooperative page table: {prog.program_id!r}"
            )
        seen_progs.add(prog.program_id)

    # Deduplicate shared persistent ports by port_id; fail closed on mismatched size_bytes.
    port_order: list[str] = []
    port_sizes: dict[str, int] = {}
    port_aligns: dict[str, int] = {}
    for prog in programs:
        for port in prog.persistent_ports:
            sz = int(port.size_bytes)
            align = max(int(port.align_bytes), 256)
            if port.port_id in port_sizes:
                if port_sizes[port.port_id] != sz:
                    raise ValueError(
                        f"Conflicting size_bytes for persistent port {port.port_id!r}: "
                        f"{port_sizes[port.port_id]} vs {sz}"
                    )
                if align > port_aligns[port.port_id]:
                    port_aligns[port.port_id] = align
            else:
                port_order.append(port.port_id)
                port_sizes[port.port_id] = sz
                port_aligns[port.port_id] = align

    persistent_offsets: dict[str, int] = {}
    cursor = 0
    for pid in port_order:
        eff_align = port_aligns[pid]
        sz = port_sizes[pid]
        off = _align_up(cursor, eff_align)
        persistent_offsets[pid] = off
        if sz > 0:
            cursor = off + _align_up(sz, eff_align)
    persistent_bytes = _align_up(cursor, page_sz)

    # Shift every program's buffer and slab lifetimes into the global phase timeline.
    global_bufs: list[BufferLifetime] = []
    buf_origin: dict[str, tuple[str, str]] = {}
    global_slabs: list[WaveSlabLifetime] = []
    global_slab_by_id: dict[str, WaveSlabLifetime] = {}

    for prog in programs:
        p_start = int(prog.phase_start)
        for b in prog.buffer_lifetimes:
            g_id = f"{prog.program_id}::{b.buf_id}"
            if g_id in buf_origin:
                raise ValueError(
                    f"Duplicate buffer {b.buf_id!r} in program {prog.program_id!r}"
                )
            buf_origin[g_id] = (prog.program_id, b.buf_id)
            global_bufs.append(
                BufferLifetime(
                    buf_id=g_id,
                    size_bytes=b.size_bytes,
                    def_step=p_start + int(b.def_step),
                    last_use_step=p_start + int(b.last_use_step),
                    align_bytes=b.align_bytes,
                    pinned=b.pinned,
                    is_checkpoint=b.is_checkpoint,
                    remat_cost_us=b.remat_cost_us,
                )
            )
        for s in prog.slab_lifetimes:
            gs_id = f"{prog.program_id}::{s.slab_id}"
            shifted = WaveSlabLifetime(
                slab_id=gs_id,
                size_bytes=s.size_bytes,
                publish_wave=p_start + int(s.publish_wave),
                max_peer_retire_wave=p_start + int(s.max_peer_retire_wave),
                vc_id=s.vc_id,
                peer_mask=s.peer_mask,
            )
            global_slabs.append(shifted)
            global_slab_by_id[gs_id] = shifted

    rem_budget: int | None = (
        max(0, int(max_total_bytes) - persistent_bytes)
        if max_total_bytes is not None
        else None
    )
    arena_plan = pass_allocate_wave_arena_slots(
        global_bufs,
        global_slabs,
        retire_guard_waves=retire_guard_waves,
        max_activation_bytes=rem_budget,
    )

    is_safe, violations = verify_wave_slab_safety(
        arena_plan,
        global_bufs,
        global_slabs,
        retire_guard_waves=retire_guard_waves,
    )
    if not is_safe:
        raise RuntimeError(
            "CooperativePageTablePlan arena verification failed: " + "; ".join(violations)
        )

    program_buffer_offsets: dict[str, dict[str, int]] = {
        prog.program_id: {} for prog in programs
    }
    global_placed: list[tuple[str, int, int, int, int]] = []
    for slot in arena_plan.buffer_slots:
        prog_id, orig_buf_id = buf_origin[slot.buf_id]
        global_off = persistent_bytes + int(slot.byte_offset)
        program_buffer_offsets[prog_id][orig_buf_id] = global_off
        global_placed.append(
            (slot.buf_id, global_off, int(slot.size_bytes), int(slot.start_step), int(slot.end_step))
        )

    transient_peak_bytes = _align_up(arena_plan.peak_activation_bytes, page_sz)
    slab_base = persistent_bytes + transient_peak_bytes
    slab_offsets: dict[str, int] = {}
    slab_raw_end = 0
    for sslot in arena_plan.slab_slots:
        slab_offsets[sslot.slab_id] = slab_base + int(sslot.byte_offset)
        slt = global_slab_by_id[sslot.slab_id]
        end_in_region = int(sslot.byte_offset) + max(256, _align_up(slt.size_bytes, 256))
        if end_in_region > slab_raw_end:
            slab_raw_end = end_in_region
    slab_total_bytes = _align_up(slab_raw_end, page_sz)
    total_page_table_bytes = persistent_bytes + transient_peak_bytes + slab_total_bytes

    # Fail-closed verification on final global page-table byte ranges.
    for pid in port_order:
        p_off = persistent_offsets[pid]
        p_sz = port_sizes[pid]
        if p_off < 0 or p_off + p_sz > persistent_bytes:
            raise RuntimeError(
                f"Persistent port {pid!r} [{p_off}, {p_off + p_sz}) outside "
                f"[0, {persistent_bytes})"
            )
    for i in range(len(global_placed)):
        id_a, off_a, sz_a, st_a, en_a = global_placed[i]
        if off_a < persistent_bytes or off_a + sz_a > slab_base:
            raise RuntimeError(
                f"Transient buffer {id_a!r} [{off_a}, {off_a + sz_a}) outside "
                f"[{persistent_bytes}, {slab_base})"
            )
        for j in range(i + 1, len(global_placed)):
            id_b, off_b, sz_b, st_b, en_b = global_placed[j]
            if _steps_overlap(st_a, en_a, st_b, en_b) and _ranges_overlap(
                off_a, sz_a, off_b, sz_b
            ):
                raise RuntimeError(
                    f"Global page-table overlap between {id_a!r} and {id_b!r}"
                )

    unaliased_transient_bytes = int(arena_plan.unaliased_activation_bytes)
    compression_ratio = (
        1.0
        if (unaliased_transient_bytes == 0 and transient_peak_bytes == 0)
        else float(unaliased_transient_bytes) / float(max(1, transient_peak_bytes))
    )

    return CooperativePageTablePlan(
        program_ids=tuple(prog.program_id for prog in programs),
        page_bytes=page_sz,
        persistent_bytes=persistent_bytes,
        transient_peak_bytes=transient_peak_bytes,
        total_page_table_bytes=total_page_table_bytes,
        unaliased_transient_bytes=unaliased_transient_bytes,
        compression_ratio=compression_ratio,
        persistent_offsets=persistent_offsets,
        program_buffer_offsets=program_buffer_offsets,
        slab_offsets=slab_offsets,
        remat_checkpoints=arena_plan.checkpoint_ids,
    )


# ============================================================================
# Coupled Node VRAM Capacity Budget, Ring Ping-Pong & Cross-Step Page Windows
# ============================================================================


@dataclass(frozen=True)
class VramFootprintBreakdown:
    """Coupled per-node HBM / unified-memory footprint decomposition.

    Every bucket is orthogonal and non-overlapping so ``total_bytes`` is the
    exact sum of static weights, detached head, hybrid paged-KV cache,
    persistent state ports, cooperative workspace arena (transient activations,
    crossing slabs, and ring ping-pong slabs), and fixed runtime overhead.
    """

    static_weight_bytes: int = 0
    kv_cache_bytes: int = 0
    persistent_state_bytes: int = 0
    workspace_arena_bytes: int = 0
    detached_head_bytes: int = 0
    fixed_runtime_bytes: int = 0

    def __post_init__(self) -> None:
        for field_name, val in (
            ("static_weight_bytes", self.static_weight_bytes),
            ("kv_cache_bytes", self.kv_cache_bytes),
            ("persistent_state_bytes", self.persistent_state_bytes),
            ("workspace_arena_bytes", self.workspace_arena_bytes),
            ("detached_head_bytes", self.detached_head_bytes),
            ("fixed_runtime_bytes", self.fixed_runtime_bytes),
        ):
            if int(val) < 0:
                raise ValueError(
                    f"VramFootprintBreakdown.{field_name} must be >= 0, got {val}"
                )

    @property
    def non_kv_bytes(self) -> int:
        return (
            int(self.static_weight_bytes)
            + int(self.detached_head_bytes)
            + int(self.persistent_state_bytes)
            + int(self.workspace_arena_bytes)
            + int(self.fixed_runtime_bytes)
        )

    @property
    def total_bytes(self) -> int:
        return self.non_kv_bytes + int(self.kv_cache_bytes)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "static_weight_bytes": int(self.static_weight_bytes),
            "detached_head_bytes": int(self.detached_head_bytes),
            "kv_cache_bytes": int(self.kv_cache_bytes),
            "persistent_state_bytes": int(self.persistent_state_bytes),
            "workspace_arena_bytes": int(self.workspace_arena_bytes),
            "fixed_runtime_bytes": int(self.fixed_runtime_bytes),
            "non_kv_bytes": self.non_kv_bytes,
            "total_bytes": self.total_bytes,
        }


@dataclass(frozen=True)
class VramCapacityEnvelope:
    """Capacity check result comparing a ``VramFootprintBreakdown`` to a node ceiling."""

    memory_budget_bytes: int
    footprint: VramFootprintBreakdown
    fits: bool
    headroom_bytes: int
    kv_available_bytes: int
    utilization_ratio: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "memory_budget_bytes": int(self.memory_budget_bytes),
            "fits": bool(self.fits),
            "headroom_bytes": int(self.headroom_bytes),
            "kv_available_bytes": int(self.kv_available_bytes),
            "utilization_ratio": round(float(self.utilization_ratio), 4),
            "footprint": self.footprint.to_summary_dict(),
        }


def compute_coupled_vram_footprint(
    *,
    static_weight_bytes: int = 0,
    kv_cache_bytes: int = 0,
    persistent_state_bytes: int = 0,
    workspace_arena_bytes: int = 0,
    detached_head_bytes: int = 0,
    fixed_runtime_bytes: int = 0,
) -> VramFootprintBreakdown:
    """Build a validated coupled per-node VRAM footprint breakdown."""
    return VramFootprintBreakdown(
        static_weight_bytes=int(static_weight_bytes),
        kv_cache_bytes=int(kv_cache_bytes),
        persistent_state_bytes=int(persistent_state_bytes),
        workspace_arena_bytes=int(workspace_arena_bytes),
        detached_head_bytes=int(detached_head_bytes),
        fixed_runtime_bytes=int(fixed_runtime_bytes),
    )


def check_vram_capacity_budget(
    footprint: VramFootprintBreakdown,
    memory_budget_bytes: int,
    *,
    fail_closed: bool = False,
) -> VramCapacityEnvelope:
    """Verify a coupled node VRAM footprint against ``memory_budget_bytes``.

    Args:
        footprint: Coupled per-node VRAM footprint breakdown.
        memory_budget_bytes: Node HBM or unified memory ceiling in bytes.
        fail_closed: When ``True``, raises ``ValueError`` if ``footprint.total_bytes``
            exceeds ``memory_budget_bytes``.

    Returns:
        A ``VramCapacityEnvelope`` summarizing feasibility, headroom, and remaining
        KV-cache budget.

    Raises:
        ValueError: If ``memory_budget_bytes < 0``, or if ``fail_closed=True`` and
            the footprint exceeds ``memory_budget_bytes``.
    """
    budget = int(memory_budget_bytes)
    if budget < 0:
        raise ValueError(
            f"memory_budget_bytes must be >= 0, got {memory_budget_bytes}"
        )
    total = footprint.total_bytes
    headroom = budget - total
    kv_avail = max(0, budget - footprint.non_kv_bytes)
    fits = total <= budget
    if budget > 0:
        util = float(total) / float(budget)
    else:
        util = 0.0 if total == 0 else float("inf")

    envelope = VramCapacityEnvelope(
        memory_budget_bytes=budget,
        footprint=footprint,
        fits=fits,
        headroom_bytes=headroom,
        kv_available_bytes=kv_avail,
        utilization_ratio=util,
    )
    if fail_closed and not fits:
        deficit = total - budget
        raise ValueError(
            f"Coupled VRAM capacity budget exceeded by {deficit} bytes "
            f"(total={total} > budget={budget}; "
            f"weights={footprint.static_weight_bytes}, "
            f"detached_head={footprint.detached_head_bytes}, "
            f"kv_cache={footprint.kv_cache_bytes}, "
            f"persistent_state={footprint.persistent_state_bytes}, "
            f"workspace_arena={footprint.workspace_arena_bytes}, "
            f"fixed_runtime={footprint.fixed_runtime_bytes})"
        )
    return envelope


@dataclass(frozen=True)
class RingPingPongTransfer:
    """Scheduled ring weight fetch mapped onto one of two ping-pong slabs."""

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
        if not self.weight_id:
            raise ValueError("RingPingPongTransfer.weight_id must be non-empty")
        if self.slab_bank not in (0, 1):
            raise ValueError(
                f"RingPingPongTransfer.slab_bank must be 0 or 1, got {self.slab_bank}"
            )
        if int(self.size_bytes) < 0:
            raise ValueError(
                f"RingPingPongTransfer.size_bytes must be >= 0, got {self.size_bytes}"
            )
        if int(self.last_use_step) < int(self.first_use_step):
            raise ValueError(
                f"RingPingPongTransfer {self.weight_id!r}: last_use_step "
                f"({self.last_use_step}) < first_use_step ({self.first_use_step})"
            )


@dataclass(frozen=True)
class RingPingPongPlan:
    """Double-buffered ring weight plan expressed as 2 slabs on the node page table."""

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
            "slab_ids": list(self.slab_ids),
            "slab_size_bytes": int(self.slab_size_bytes),
            "num_slabs": int(self.num_slabs),
            "total_slab_bytes": int(self.total_slab_bytes),
            "align_bytes": int(self.align_bytes),
            "transfer_count": len(self.transfers),
            "slab_offsets": dict(self.slab_offsets),
            "total_evicted_weight_bytes": int(self.total_evicted_weight_bytes),
            "total_transfer_us": round(float(self.total_transfer_us), 3),
            "total_hidden_compute_us": round(float(self.total_hidden_compute_us), 3),
            "total_exposed_us": round(float(self.total_exposed_us), 3),
            "prefetch_lead_steps": dict(self.prefetch_lead_steps),
        }


def solve_ring_pingpong_plan(
    weight_lifetimes: Sequence[BufferLifetime] = (),
    *,
    ring_weight_slab_bytes: int = 0,
    phase_start: int = 0,
    phase_end: int = 0,
    align_bytes: int = 256,
    pair_bandwidth_gbs: Mapping[tuple[int, int], float] | None = None,
    rank_budget_bytes: Mapping[int, int] | None = None,
    fixed_overhead_bytes: Mapping[int, int] | None = None,
    target_rank: int = 0,
    compute_us_by_weight: Mapping[str, float] | None = None,
    layer_compute_us: float = 350.0,
    prefetch_lead_steps: int = 2,
    slab_id_prefix: str = "__ring_pingpong_slab",
) -> RingPingPongPlan:
    """Solve asymmetric-topology ring weight offloading & 2-slab double-buffering.

    Expresses ring weight double-buffering directly as two pinned ``BufferLifetime``
    ping-pong slabs (bank 0 and bank 1) and per-fetch ``WaveSlabLifetime`` entries
    that pack onto the exact same unified node page table (zero separate arena).

    Args:
        weight_lifetimes: Layer weight ``BufferLifetime`` schedules on the node timeline.
        ring_weight_slab_bytes: Explicit minimum single-slab size for ring double-buffering.
        phase_start: Start step of the enclosing node schedule.
        phase_end: End step of the enclosing node schedule.
        align_bytes: Required byte alignment for each ping-pong slab.
        pair_bandwidth_gbs: Optional directed pairwise link rates ``(src_rank, dst_rank) -> GB/s``.
        rank_budget_bytes: Optional per-rank memory ceilings triggering complementary
            alternating eviction across over-budget ranks.
        fixed_overhead_bytes: Optional per-rank fixed non-weight memory usage.
        target_rank: Logical rank for which the returned ``RingPingPongPlan`` is emitted.
        compute_us_by_weight: Optional compute hiding window (microseconds) per ``buf_id``.
        layer_compute_us: Default per-layer compute window (microseconds) used to derive
            affine prefetch lead distances and hidden transfer time.
        prefetch_lead_steps: Minimum step lead ahead of ``def_step`` to issue prefetches.
        slab_id_prefix: Identifier prefix for the two ping-pong page-table slabs.

    Returns:
        A verified ``RingPingPongPlan`` ready for unified node page-table placement.
    """
    align = int(align_bytes)
    if align < 1:
        raise ValueError(f"align_bytes must be >= 1, got {align_bytes}")
    min_slab_b = int(ring_weight_slab_bytes)
    if min_slab_b < 0:
        raise ValueError(
            f"ring_weight_slab_bytes must be >= 0, got {ring_weight_slab_bytes}"
        )
    p_start = int(phase_start)
    p_end = max(p_start, int(phase_end))
    if p_start < 0:
        raise ValueError(f"phase_start must be >= 0, got {phase_start}")
    lead_floor = max(1, int(prefetch_lead_steps))
    layer_us = max(1.0, float(layer_compute_us))

    weights = list(weight_lifetimes)
    seen_w: set[str] = set()
    for w in weights:
        if w.buf_id in seen_w:
            raise ValueError(f"Duplicate weight BufferLifetime buf_id: {w.buf_id!r}")
        seen_w.add(w.buf_id)
        p_end = max(p_end, int(w.last_use_step))

    comp_map = compute_us_by_weight or {}
    bw_map = pair_bandwidth_gbs or {}
    t_rank = int(target_rank)

    # Candidate transfer records: (BufferLifetime, dst_rank, donor_rank, bw_gbs, comp_us)
    selected_raw: list[tuple[BufferLifetime, int, int, float, float]] = []

    if weights and rank_budget_bytes is not None:
        rank_set: set[int] = {int(r) for r in rank_budget_bytes}
        rank_set.add(t_rank)
        for src_r, dst_r in bw_map:
            rank_set.add(int(src_r))
            rank_set.add(int(dst_r))
        ranks = sorted(rank_set)
        fixed_map = fixed_overhead_bytes or {}
        total_w_bytes = sum(int(w.size_bytes) for w in weights)
        resident: dict[str, set[int]] = {w.buf_id: set(ranks) for w in weights}
        rank_used: dict[int, int] = {
            r: int(fixed_map.get(r, 0)) + total_w_bytes for r in ranks
        }
        budgets: dict[int, int] = {
            r: int(rank_budget_bytes.get(r, 1 << 62)) for r in ranks
        }

        if any(rank_used[r] > budgets[r] for r in ranks):
            for _round in range(len(ranks)):
                if all(rank_used[r] <= budgets[r] for r in ranks):
                    break
                evicted_any = False
                for w_idx, w in enumerate(weights):
                    ordered_ranks = sorted(
                        ranks,
                        key=lambda r: (
                            rank_used[r] - budgets[r],
                            1 if ((r + w_idx) % 2 == 0) else 0,
                        ),
                        reverse=True,
                    )
                    for dst_r in ordered_ranks:
                        if rank_used[dst_r] <= budgets[dst_r]:
                            continue
                        if dst_r not in resident[w.buf_id]:
                            continue
                        donors = [
                            d
                            for d in resident[w.buf_id]
                            if d != dst_r and float(bw_map.get((d, dst_r), 0.0)) > 0.0
                        ]
                        if not donors:
                            continue
                        donor = max(
                            donors,
                            key=lambda d: (
                                float(bw_map[(d, dst_r)]),
                                budgets[d] - rank_used[d],
                            ),
                        )
                        bw_gbs = float(bw_map[(donor, dst_r)])
                        comp_us = float(
                            comp_map.get(
                                w.buf_id,
                                w.remat_cost_us if w.remat_cost_us > 0.0 else layer_us,
                            )
                        )
                        resident[w.buf_id].remove(dst_r)
                        rank_used[dst_r] -= int(w.size_bytes)
                        if dst_r == t_rank:
                            selected_raw.append((w, dst_r, donor, bw_gbs, comp_us))
                        evicted_any = True
                        break
                if not evicted_any:
                    break
    elif weights and min_slab_b > 0:
        # Single-node ring weight streaming over the supplied weight lifetimes.
        inbound_bws = [
            (int(src_r), float(rate))
            for (src_r, dst_r), rate in bw_map.items()
            if int(dst_r) == t_rank and float(rate) > 0.0
        ]
        default_donor, default_bw = (
            max(inbound_bws, key=lambda item: item[1]) if inbound_bws else (-1, 32.0)
        )
        for w in weights:
            comp_us = float(
                comp_map.get(
                    w.buf_id,
                    w.remat_cost_us if w.remat_cost_us > 0.0 else layer_us,
                )
            )
            selected_raw.append((w, t_rank, default_donor, default_bw, comp_us))

    # Schedule selected transfers onto 2 alternating ping-pong banks with zero bank races.
    selected_raw.sort(
        key=lambda item: (
            int(item[0].def_step),
            int(item[0].last_use_step),
            item[0].buf_id,
        )
    )
    bank_free_at: list[int] = [p_start, p_start]
    transfers: list[RingPingPongTransfer] = []
    wave_slabs: list[WaveSlabLifetime] = []
    lead_by_weight: dict[str, int] = {}

    for w, dst_r, donor_r, bw_gbs, comp_us in selected_raw:
        eff_bw = max(1e-6, float(bw_gbs))
        xfer_us = (float(w.size_bytes) / (eff_bw * 1e9)) * 1e6
        hidden_us = min(xfer_us, max(0.0, comp_us))
        exposed_us = max(0.0, xfer_us - max(0.0, comp_us))
        derived_lead = max(lead_floor, math.ceil(xfer_us / layer_us))
        lead_by_weight[w.buf_id] = derived_lead

        bank = 0 if bank_free_at[0] <= bank_free_at[1] else 1
        ideal_prefetch = max(p_start, int(w.def_step) - derived_lead)
        prefetch_step = max(ideal_prefetch, bank_free_at[bank])
        # Never publish strictly after last_use_step; preserve valid WaveSlabLifetime.
        if prefetch_step > int(w.last_use_step):
            prefetch_step = int(w.def_step)
        bank_free_at[bank] = int(w.last_use_step) + 1

        transfers.append(
            RingPingPongTransfer(
                weight_id=w.buf_id,
                dst_rank=dst_r,
                donor_rank=donor_r,
                slab_bank=bank,
                size_bytes=int(w.size_bytes),
                prefetch_step=prefetch_step,
                first_use_step=int(w.def_step),
                last_use_step=int(w.last_use_step),
                link_rate_gbs=eff_bw,
                transfer_us=xfer_us,
                hidden_compute_us=hidden_us,
                exposed_us=exposed_us,
            )
        )
        pmask = (
            (1 << (donor_r & 31)) | (1 << (dst_r & 31))
            if donor_r >= 0 and donor_r != dst_r
            else 0
        )
        wave_slabs.append(
            WaveSlabLifetime(
                slab_id=f"{slab_id_prefix}_xfer_{w.buf_id}",
                size_bytes=max(64, int(w.size_bytes)),
                publish_wave=prefetch_step,
                max_peer_retire_wave=int(w.last_use_step),
                vc_id=bank,
                peer_mask=pmask,
            )
        )

    max_xfer_bytes = max((t.size_bytes for t in transfers), default=0)
    raw_slab_size = max(min_slab_b, max_xfer_bytes)
    if raw_slab_size <= 0:
        return RingPingPongPlan(
            slab_ids=(),
            slab_size_bytes=0,
            num_slabs=0,
            total_slab_bytes=0,
            align_bytes=align,
            slab_lifetimes=(),
            transfer_wave_slabs=(),
            transfers=(),
            slab_offsets={},
            total_evicted_weight_bytes=0,
            total_transfer_us=0.0,
            total_hidden_compute_us=0.0,
            total_exposed_us=0.0,
            prefetch_lead_steps={},
        )

    slab_size = _align_up(raw_slab_size, align)
    slab_ids = (f"{slab_id_prefix}_0", f"{slab_id_prefix}_1")
    slab_lifetimes = tuple(
        BufferLifetime(
            buf_id=sid,
            size_bytes=slab_size,
            def_step=p_start,
            last_use_step=p_end,
            align_bytes=align,
            pinned=True,
            is_checkpoint=False,
            remat_cost_us=0.0,
        )
        for sid in slab_ids
    )
    return RingPingPongPlan(
        slab_ids=slab_ids,
        slab_size_bytes=slab_size,
        num_slabs=2,
        total_slab_bytes=2 * slab_size,
        align_bytes=align,
        slab_lifetimes=slab_lifetimes,
        transfer_wave_slabs=tuple(wave_slabs),
        transfers=tuple(transfers),
        slab_offsets={},
        total_evicted_weight_bytes=sum(t.size_bytes for t in transfers),
        total_transfer_us=sum(t.transfer_us for t in transfers),
        total_hidden_compute_us=sum(t.hidden_compute_us for t in transfers),
        total_exposed_us=sum(t.exposed_us for t in transfers),
        prefetch_lead_steps=lead_by_weight,
    )


@dataclass(frozen=True)
class CrossStepPageWindow:
    """Polyhedral cross-step page-range window for one program on the unified page table."""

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
        return {
            "program_id": self.program_id,
            "step_offset": int(self.step_offset),
            "phase_start": int(self.phase_start),
            "phase_end": int(self.phase_end),
            "byte_start": int(self.byte_start),
            "byte_end": int(self.byte_end),
            "page_start": int(self.page_start),
            "page_count": int(self.page_count),
            "overlaps_concurrent_programs": list(self.overlaps_concurrent_programs),
            "ring_prefetch_lead_steps": dict(self.ring_prefetch_lead_steps),
            "persistent_port_ids": list(self.persistent_port_ids),
        }


def plan_cross_step_page_windows(
    programs: Sequence[ProgramPageTableEntry],
    page_table: CooperativePageTablePlan,
    *,
    step_offsets: Mapping[str, int] | None = None,
    ring_pingpong_plan: RingPingPongPlan | None = None,
    pair_bandwidth_gbs: Mapping[tuple[int, int], float] | None = None,
    layer_compute_us: float = 350.0,
) -> tuple[CrossStepPageWindow, ...]:
    """Derive cross-step page windows and affine ring prefetch leads over a page table.

    Verifies fail-closed that any two programs overlapping on the global phase timeline
    occupy strictly disjoint byte ranges inside ``page_table`` while sequential phases
    freely share the same physical pages.
    """
    page_sz = max(1, int(page_table.page_bytes))
    offsets_map = step_offsets or {}
    bw_map = pair_bandwidth_gbs or {}
    layer_us = max(1.0, float(layer_compute_us))

    # Build per-program placed buffer byte ranges for fail-closed concurrency checks.
    prog_ranges: dict[str, list[tuple[str, int, int]]] = {}
    for prog in programs:
        buf_offs = page_table.program_buffer_offsets.get(prog.program_id, {})
        ranges: list[tuple[str, int, int]] = []
        for b in prog.buffer_lifetimes:
            if b.buf_id in buf_offs:
                off = int(buf_offs[b.buf_id])
                sz = int(b.aligned_size_bytes)
                if sz > 0:
                    ranges.append((b.buf_id, off, sz))
        prog_ranges[prog.program_id] = ranges

    # Verify concurrent programs never collide on transient byte ranges.
    prog_list = list(programs)
    for i in range(len(prog_list)):
        pa = prog_list[i]
        for j in range(i + 1, len(prog_list)):
            pb = prog_list[j]
            if not _steps_overlap(pa.phase_start, pa.phase_end, pb.phase_start, pb.phase_end):
                continue
            for bid_a, off_a, sz_a in prog_ranges[pa.program_id]:
                ba = next(b for b in pa.buffer_lifetimes if b.buf_id == bid_a)
                sa = int(pa.phase_start) + int(ba.def_step)
                ea = int(pa.phase_start) + int(ba.last_use_step)
                for bid_b, off_b, sz_b in prog_ranges[pb.program_id]:
                    bb = next(b for b in pb.buffer_lifetimes if b.buf_id == bid_b)
                    sb = int(pb.phase_start) + int(bb.def_step)
                    eb = int(pb.phase_start) + int(bb.last_use_step)
                    if _steps_overlap(sa, ea, sb, eb) and _ranges_overlap(
                        off_a, sz_a, off_b, sz_b
                    ):
                        raise RuntimeError(
                            f"CrossStepPageWindow overlap between {pa.program_id}::{bid_a} "
                            f"and {pb.program_id}::{bid_b}"
                        )

    windows: list[CrossStepPageWindow] = []
    for prog in prog_list:
        ranges = prog_ranges[prog.program_id]
        if ranges:
            b_start = min(off for _, off, _ in ranges)
            b_end = max(off + sz for _, off, sz in ranges)
            p_start = b_start // page_sz
            p_end = (b_end + page_sz - 1) // page_sz
            p_count = max(0, p_end - p_start)
        else:
            b_start = int(page_table.persistent_bytes)
            b_end = b_start
            p_start = b_start // page_sz
            p_count = 0

        concurrent = tuple(
            other.program_id
            for other in prog_list
            if other.program_id != prog.program_id
            and _steps_overlap(
                prog.phase_start, prog.phase_end, other.phase_start, other.phase_end
            )
        )

        lead_map: dict[str, int] = {}
        if ring_pingpong_plan is not None:
            for tr in ring_pingpong_plan.transfers:
                if _steps_overlap(
                    prog.phase_start, prog.phase_end, tr.first_use_step, tr.last_use_step
                ):
                    bw_gbs = float(
                        bw_map.get((tr.donor_rank, tr.dst_rank), tr.link_rate_gbs)
                    )
                    eff_bw = max(1e-6, bw_gbs)
                    xfer_us = (float(tr.size_bytes) / (eff_bw * 1e9)) * 1e6
                    lead_map[tr.weight_id] = max(1, math.ceil(xfer_us / layer_us))

        windows.append(
            CrossStepPageWindow(
                program_id=prog.program_id,
                step_offset=int(offsets_map.get(prog.program_id, 0)),
                phase_start=int(prog.phase_start),
                phase_end=int(prog.phase_end),
                byte_start=b_start,
                byte_end=b_end,
                page_start=p_start,
                page_count=p_count,
                overlaps_concurrent_programs=concurrent,
                ring_prefetch_lead_steps=lead_map,
                persistent_port_ids=tuple(p.port_id for p in prog.persistent_ports),
            )
        )
    return tuple(windows)


@dataclass(frozen=True)
class NodePageTablePlan:
    """Unified single-node page-table, ring ping-pong, cross-step & VRAM capacity plan."""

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
        return {
            "page_table": self.page_table.to_summary_dict(),
            "ring_pingpong_plan": self.ring_pingpong_plan.to_summary_dict(),
            "cross_step_windows": [w.to_summary_dict() for w in self.cross_step_windows],
            "vram_footprint": self.vram_footprint.to_summary_dict(),
            "capacity_envelope": (
                self.capacity_envelope.to_summary_dict()
                if self.capacity_envelope is not None
                else None
            ),
            "total_page_table_bytes": int(self.total_page_table_bytes),
            "slab_offsets": dict(self.slab_offsets),
            "align_bytes": int(self.align_bytes),
            "fits_memory_budget": self.fits_memory_budget,
        }


def pack_node_page_table(
    programs: Sequence[ProgramPageTableEntry],
    *,
    memory_budget_bytes: int | None = None,
    weight_bytes: int = 0,
    kv_cache_bytes: int = 0,
    ring_weight_slab_bytes: int = 0,
    align: int = 256,
    page_bytes: int = 4096,
    retire_guard_waves: int = 1,
    detached_head_bytes: int = 0,
    fixed_runtime_bytes: int = 0,
    ring_weight_lifetimes: Sequence[BufferLifetime] = (),
    pair_bandwidth_gbs: Mapping[tuple[int, int], float] | None = None,
    rank_budget_bytes: Mapping[int, int] | None = None,
    target_rank: int = 0,
    step_offsets: Mapping[str, int] | None = None,
    layer_compute_us: float = 350.0,
    allow_remat: bool = False,
) -> NodePageTablePlan:
    """Pack a node's unified page table with ring ping-pong slabs and coupled VRAM check.

    Composes:
      1. ``pack_cooperative_page_table`` across all cooperating ``programs`` (shared
         persistent state ports + cooperatively aliased transient buffers + crossing slabs).
      2. Optional 2-slab ring weight ping-pong double-buffering placed directly onto the
         same unified page table (zero separate closed arena).
      3. Polyhedral ``CrossStepPageWindow`` derivation across program phases.
      4. Coupled VRAM capacity verification against ``memory_budget_bytes`` (fail-closed:
         raises ``ValueError`` if the coupled node footprint exceeds ``memory_budget_bytes``).
    """
    align_i = int(align)
    if align_i < 1:
        raise ValueError(f"align must be >= 1, got {align}")
    page_sz = int(page_bytes)
    if page_sz < 256:
        raise ValueError(f"page_bytes must be >= 256, got {page_bytes}")

    weight_b = int(weight_bytes)
    kv_b = int(kv_cache_bytes)
    ring_slab_b = int(ring_weight_slab_bytes)
    detached_b = int(detached_head_bytes)
    fixed_b = int(fixed_runtime_bytes)
    for name, val in (
        ("weight_bytes", weight_b),
        ("kv_cache_bytes", kv_b),
        ("ring_weight_slab_bytes", ring_slab_b),
        ("detached_head_bytes", detached_b),
        ("fixed_runtime_bytes", fixed_b),
    ):
        if val < 0:
            raise ValueError(f"{name} must be >= 0, got {val}")
    if memory_budget_bytes is not None and int(memory_budget_bytes) < 0:
        raise ValueError(
            f"memory_budget_bytes must be >= 0, got {memory_budget_bytes}"
        )

    prog_list = list(programs)
    global_phase_start = (
        min(int(p.phase_start) for p in prog_list) if prog_list else 0
    )
    global_phase_end = max(int(p.phase_end) for p in prog_list) if prog_list else 0

    raw_ring_plan = solve_ring_pingpong_plan(
        ring_weight_lifetimes,
        ring_weight_slab_bytes=ring_slab_b,
        phase_start=global_phase_start,
        phase_end=global_phase_end,
        align_bytes=align_i,
        pair_bandwidth_gbs=pair_bandwidth_gbs,
        rank_budget_bytes=rank_budget_bytes,
        target_rank=target_rank,
        layer_compute_us=layer_compute_us,
    )

    effective_weight_b = max(0, weight_b - raw_ring_plan.total_evicted_weight_bytes)

    remat_cap: int | None = None
    if allow_remat and memory_budget_bytes is not None:
        ring_reserve = (
            _align_up(raw_ring_plan.total_slab_bytes, page_sz)
            if raw_ring_plan.num_slabs > 0
            else 0
        )
        non_coop = effective_weight_b + detached_b + kv_b + fixed_b + ring_reserve
        remat_cap = max(0, int(memory_budget_bytes) - non_coop)

    coop_plan = pack_cooperative_page_table(
        prog_list,
        page_bytes=page_sz,
        max_total_bytes=remat_cap,
        retire_guard_waves=retire_guard_waves,
    )

    # Place the 2 ring ping-pong slabs onto the EXACT SAME unified node page table.
    ring_slab_offsets: dict[str, int] = {}
    if raw_ring_plan.num_slabs > 0:
        cursor = _align_up(coop_plan.total_page_table_bytes, align_i)
        for sid in raw_ring_plan.slab_ids:
            off = _align_up(cursor, align_i)
            ring_slab_offsets[sid] = off
            cursor = off + raw_ring_plan.slab_size_bytes
        total_node_pt_bytes = _align_up(cursor, page_sz)

        # Fail-closed verification that the 2 ring slabs are aligned, in-bounds, and disjoint.
        placed_ring_ranges: list[tuple[str, int, int]] = []
        for sid in raw_ring_plan.slab_ids:
            r_off = ring_slab_offsets[sid]
            r_sz = raw_ring_plan.slab_size_bytes
            if (r_off % align_i) != 0:
                raise RuntimeError(
                    f"Ring ping-pong slab {sid!r} offset {r_off} not aligned to {align_i}"
                )
            if r_off < coop_plan.total_page_table_bytes or r_off + r_sz > total_node_pt_bytes:
                raise RuntimeError(
                    f"Ring ping-pong slab {sid!r} [{r_off}, {r_off + r_sz}) outside "
                    f"[{coop_plan.total_page_table_bytes}, {total_node_pt_bytes})"
                )
            for other_id, o_off, o_sz in placed_ring_ranges:
                if _ranges_overlap(r_off, r_sz, o_off, o_sz):
                    raise RuntimeError(
                        f"Ring ping-pong slab overlap between {sid!r} and {other_id!r}"
                    )
            placed_ring_ranges.append((sid, r_off, r_sz))

        placed_ring_plan = RingPingPongPlan(
            slab_ids=raw_ring_plan.slab_ids,
            slab_size_bytes=raw_ring_plan.slab_size_bytes,
            num_slabs=raw_ring_plan.num_slabs,
            total_slab_bytes=raw_ring_plan.total_slab_bytes,
            align_bytes=raw_ring_plan.align_bytes,
            slab_lifetimes=raw_ring_plan.slab_lifetimes,
            transfer_wave_slabs=raw_ring_plan.transfer_wave_slabs,
            transfers=raw_ring_plan.transfers,
            slab_offsets=ring_slab_offsets,
            total_evicted_weight_bytes=raw_ring_plan.total_evicted_weight_bytes,
            total_transfer_us=raw_ring_plan.total_transfer_us,
            total_hidden_compute_us=raw_ring_plan.total_hidden_compute_us,
            total_exposed_us=raw_ring_plan.total_exposed_us,
            prefetch_lead_steps=raw_ring_plan.prefetch_lead_steps,
        )
    else:
        total_node_pt_bytes = coop_plan.total_page_table_bytes
        placed_ring_plan = raw_ring_plan

    unified_slab_offsets: dict[str, int] = dict(coop_plan.slab_offsets)
    unified_slab_offsets.update(ring_slab_offsets)

    persistent_state_b = int(coop_plan.persistent_bytes)
    workspace_arena_b = max(0, int(total_node_pt_bytes) - persistent_state_b)
    footprint = compute_coupled_vram_footprint(
        static_weight_bytes=effective_weight_b,
        detached_head_bytes=detached_b,
        kv_cache_bytes=kv_b,
        persistent_state_bytes=persistent_state_b,
        workspace_arena_bytes=workspace_arena_b,
        fixed_runtime_bytes=fixed_b,
    )
    envelope: VramCapacityEnvelope | None = (
        check_vram_capacity_budget(
            footprint,
            int(memory_budget_bytes),
            fail_closed=True,
        )
        if memory_budget_bytes is not None
        else None
    )

    cross_step_windows = plan_cross_step_page_windows(
        prog_list,
        coop_plan,
        step_offsets=step_offsets,
        ring_pingpong_plan=placed_ring_plan,
        pair_bandwidth_gbs=pair_bandwidth_gbs,
        layer_compute_us=layer_compute_us,
    )

    return NodePageTablePlan(
        page_table=coop_plan,
        ring_pingpong_plan=placed_ring_plan,
        cross_step_windows=cross_step_windows,
        vram_footprint=footprint,
        capacity_envelope=envelope,
        total_page_table_bytes=total_node_pt_bytes,
        slab_offsets=unified_slab_offsets,
        align_bytes=align_i,
    )


__all__ = [
    "ArenaSlotAssignment",
    "BufferLifetime",
    "CooperativePageTablePlan",
    "CrossStepPageWindow",
    "NodePageTablePlan",
    "OpScratchSpec",
    "PersistentStatePort",
    "ProgramPageTableEntry",
    "RingPingPongPlan",
    "RingPingPongTransfer",
    "VramCapacityEnvelope",
    "VramFootprintBreakdown",
    "WaveArenaPlan",
    "WaveSlabLifetime",
    "WaveSlabSlotAssignment",
    "check_vram_capacity_budget",
    "compute_coupled_vram_footprint",
    "extract_slab_lifetimes_from_fabric_schedule",
    "extract_slab_lifetimes_from_transfer_graph",
    "infer_op_scratch_specs",
    "pack_cooperative_page_table",
    "pack_node_page_table",
    "pass_allocate_wave_arena_slots",
    "plan_cross_step_page_windows",
    "scratch_specs_to_lifetimes",
    "solve_ring_pingpong_plan",
    "verify_wave_slab_safety",
]
