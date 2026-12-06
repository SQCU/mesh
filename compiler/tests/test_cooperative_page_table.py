# SPDX-License-Identifier: Apache-2.0
"""Unit tests for cooperative page-table packing, VRAM feasibility, and ring ping-pong schedules."""

from __future__ import annotations

import pytest

from mesh_compiler.hardware_model import DmaDriverCaps
from mesh_compiler.page_table_solver import solve_ring_weight_pingpong
from mesh_compiler.topology import DirectedLink, TopologyGraph
from mesh_compiler.wave_arena_ir import (
    BufferLifetime,
    PersistentStatePort,
    ProgramPageTableEntry,
    pack_cooperative_page_table,
    pack_node_page_table,
    solve_ring_pingpong_plan,
)


def _intervals_overlap(s0: int, e0: int, s1: int, e1: int) -> bool:
    return not (e0 < s1 or e1 < s0)


def _byte_ranges_overlap(off0: int, sz0: int, off1: int, sz1: int) -> bool:
    return not (off0 + sz0 <= off1 or off1 + sz1 <= off0)


def test_pack_node_page_table_zero_overlap_and_vram_feasibility() -> None:
    """pack_node_page_table yields zero live byte-range overlaps and enforces VRAM budget."""
    mib = 1024 * 1024
    lifetimes = (
        BufferLifetime("act_a", 2 * mib, def_step=0, last_use_step=3, align_bytes=4096),
        BufferLifetime("act_b", 3 * mib, def_step=1, last_use_step=4, align_bytes=4096),
        BufferLifetime("act_c", 2 * mib, def_step=2, last_use_step=5, align_bytes=4096),
        # Non-overlapping with act_a; eligible to alias act_a's freed slab.
        BufferLifetime("act_d", 2 * mib, def_step=4, last_use_step=6, align_bytes=4096),
        BufferLifetime("act_e", 1 * mib, def_step=5, last_use_step=7, align_bytes=4096),
    )
    persistent = (
        PersistentStatePort("kv_state_slot", "kv_in", "kv_out", size_bytes=4 * mib, align_bytes=4096),
    )
    prog = ProgramPageTableEntry(
        program_id="decode_step",
        phase_start=0,
        buffer_lifetimes=lifetimes,
        persistent_ports=persistent,
    )

    plan = pack_node_page_table(
        [prog],
        memory_budget_bytes=512 * mib,
        weight_bytes=128 * mib,
        kv_cache_bytes=64 * mib,
        page_bytes=4096,
    )
    assert plan.fits_memory_budget is True
    assert plan.capacity_envelope is not None
    assert plan.capacity_envelope.fits is True

    offsets = plan.page_table.program_buffer_offsets["decode_step"]
    # Every pair of simultaneously live buffers must occupy strictly disjoint byte ranges.
    for i, bi in enumerate(lifetimes):
        off_i = offsets[bi.buf_id]
        assert off_i >= plan.page_table.persistent_bytes
        for bj in lifetimes[i + 1 :]:
            if _intervals_overlap(bi.def_step, bi.last_use_step, bj.def_step, bj.last_use_step):
                off_j = offsets[bj.buf_id]
                assert not _byte_ranges_overlap(
                    off_i, bi.aligned_size_bytes, off_j, bj.aligned_size_bytes
                ), (
                    f"Live buffers {bi.buf_id} [{off_i}, {off_i + bi.aligned_size_bytes}) and "
                    f"{bj.buf_id} [{off_j}, {off_j + bj.aligned_size_bytes}) overlapped"
                )

    # Tight VRAM budget smaller than weights + KV + page table must fail closed.
    with pytest.raises(ValueError):
        pack_node_page_table(
            [prog],
            memory_budget_bytes=100 * mib,
            weight_bytes=128 * mib,
            kv_cache_bytes=64 * mib,
            page_bytes=4096,
        )


def test_pack_cooperative_page_table_multi_program_aliasing() -> None:
    """Sequential programs cooperatively alias transient slabs while preserving persistent ports."""
    mib = 1024 * 1024
    shared_weight_port = PersistentStatePort(
        port_id="shared_weights_port",
        in_edge="w_in",
        out_edge="w_out",
        size_bytes=8 * mib,
        align_bytes=4096,
    )
    prefill = ProgramPageTableEntry(
        program_id="prefill",
        phase_start=0,
        buffer_lifetimes=(
            BufferLifetime("p_qkv", 4 * mib, def_step=0, last_use_step=2, align_bytes=4096),
            BufferLifetime("p_ffn", 4 * mib, def_step=1, last_use_step=3, align_bytes=4096),
        ),
        persistent_ports=(shared_weight_port,),
    )
    decode = ProgramPageTableEntry(
        program_id="decode",
        phase_start=5,
        buffer_lifetimes=(
            BufferLifetime("d_qkv", 4 * mib, def_step=0, last_use_step=2, align_bytes=4096),
            BufferLifetime("d_ffn", 4 * mib, def_step=1, last_use_step=3, align_bytes=4096),
        ),
        persistent_ports=(shared_weight_port,),
    )

    plan = pack_cooperative_page_table([prefill, decode], page_bytes=4096)
    # Persistent port is deduplicated once at the base of the page table.
    assert set(plan.persistent_offsets.keys()) == {"shared_weights_port"}
    pers_off = plan.persistent_offsets["shared_weights_port"]
    assert pers_off == 0
    assert plan.persistent_bytes >= 8 * mib

    # Sequential phases reuse the transient slab instead of summing both peaks (8 MiB + 8 MiB).
    assert plan.transient_peak_bytes <= 8 * mib
    p_offs = plan.program_buffer_offsets["prefill"]
    d_offs = plan.program_buffer_offsets["decode"]
    assert all(off >= plan.persistent_bytes for off in p_offs.values())
    assert all(off >= plan.persistent_bytes for off in d_offs.values())

    # Confirm actual physical transient reuse between sequential programs.
    reused = any(
        _byte_ranges_overlap(p_offs[bp.buf_id], bp.aligned_size_bytes, d_offs[bd.buf_id], bd.aligned_size_bytes)
        for bp in prefill.buffer_lifetimes
        for bd in decode.buffer_lifetimes
    )
    assert reused, "Expected decode transient slabs to reuse prefill transient byte range"

    # Concurrent programs with overlapping phases must NOT alias transient buffers.
    decode_concurrent = ProgramPageTableEntry(
        program_id="decode_concurrent",
        phase_start=1,
        buffer_lifetimes=decode.buffer_lifetimes,
        persistent_ports=(shared_weight_port,),
    )
    conc_plan = pack_cooperative_page_table([prefill, decode_concurrent], page_bytes=4096)
    assert conc_plan.transient_peak_bytes >= 16 * mib
    cp_offs = conc_plan.program_buffer_offsets["prefill"]
    cd_offs = conc_plan.program_buffer_offsets["decode_concurrent"]
    for bp in prefill.buffer_lifetimes:
        for bd in decode_concurrent.buffer_lifetimes:
            if _intervals_overlap(
                prefill.phase_start + bp.def_step,
                prefill.phase_start + bp.last_use_step,
                decode_concurrent.phase_start + bd.def_step,
                decode_concurrent.phase_start + bd.last_use_step,
            ):
                assert not _byte_ranges_overlap(
                    cp_offs[bp.buf_id], bp.aligned_size_bytes, cd_offs[bd.buf_id], bd.aligned_size_bytes
                )


def test_ring_weight_pingpong_schedule_invariants() -> None:
    """Ring weight ping-pong alternates 2 slab banks with zero bank races and valid margins."""
    mib = 1024 * 1024
    weights = tuple(
        BufferLifetime(
            buf_id=f"layer_{i}_w",
            size_bytes=4 * mib,
            def_step=i * 2,
            last_use_step=i * 2 + 1,
            align_bytes=4096,
            remat_cost_us=300.0,
        )
        for i in range(6)
    )
    pp_plan = solve_ring_pingpong_plan(
        weights,
        ring_weight_slab_bytes=4 * mib,
        phase_start=0,
        phase_end=12,
        pair_bandwidth_gbs={(1, 0): 32.0, (0, 1): 32.0},
        target_rank=0,
        layer_compute_us=300.0,
    )
    assert pp_plan.num_slabs == 2
    assert len(pp_plan.slab_ids) == 2
    assert len(pp_plan.transfers) == 6

    banks = [t.slab_bank for t in pp_plan.transfers]
    assert banks == [0, 1, 0, 1, 0, 1]

    last_retire_by_bank: dict[int, int] = {}
    for tr in pp_plan.transfers:
        assert tr.transfer_us >= 0.0
        assert tr.hidden_compute_us >= 0.0
        assert tr.exposed_us >= 0.0
        assert tr.transfer_us == pytest.approx(tr.hidden_compute_us + tr.exposed_us, rel=1e-6)
        assert tr.prefetch_step <= tr.last_use_step
        if tr.slab_bank in last_retire_by_bank:
            assert tr.prefetch_step >= last_retire_by_bank[tr.slab_bank] + 1
        last_retire_by_bank[tr.slab_bank] = tr.last_use_step

    # Cross-check multi-rank complementary ping-pong in page_table_solver.
    topo = TopologyGraph(
        nodes=(0, 1),
        links=[
            DirectedLink(0, 1, 3, 32.0, 2.0),
            DirectedLink(1, 0, 3, 32.0, 2.0),
        ],
    )
    schedule = [(f"w_{i}", 4 * mib, i * 2 + 2, i * 2 + 3, 300.0) for i in range(4)]
    transfers_by_rank = solve_ring_weight_pingpong(
        topo,
        rank_to_node={0: 0, 1: 1},
        weight_schedule=schedule,
        ram_budget_bytes={0: 8 * mib, 1: 8 * mib},
        dma_caps=DmaDriverCaps.default_mesh0(),
    )
    assert len(transfers_by_rank[0]) > 0
    assert len(transfers_by_rank[1]) > 0
    for r_transfers in transfers_by_rank.values():
        for tr in r_transfers:
            assert tr.exposed_us >= 0.0
            assert tr.transfer_us >= 0.0
            assert tr.hidden_compute_us >= 0.0
            assert tr.prefetch_op <= tr.first_use_op
            assert tr.donor_rank != tr.dst_rank
