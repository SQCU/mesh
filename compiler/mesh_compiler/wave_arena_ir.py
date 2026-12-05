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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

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


__all__ = [
    "ArenaSlotAssignment",
    "BufferLifetime",
    "CooperativePageTablePlan",
    "OpScratchSpec",
    "PersistentStatePort",
    "ProgramPageTableEntry",
    "WaveArenaPlan",
    "WaveSlabLifetime",
    "WaveSlabSlotAssignment",
    "extract_slab_lifetimes_from_fabric_schedule",
    "extract_slab_lifetimes_from_transfer_graph",
    "infer_op_scratch_specs",
    "pack_cooperative_page_table",
    "pass_allocate_wave_arena_slots",
    "scratch_specs_to_lifetimes",
    "verify_wave_slab_safety",
]
