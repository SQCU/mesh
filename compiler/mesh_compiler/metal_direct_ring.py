# SPDX-License-Identifier: Apache-2.0
"""Waitless GPU-Initiated `/mesh0` DIRECT_RING + Tile-Streaming Transport Runtime.

Drives ``libmesh.dylib`` directly from ``CompiledMetalSolvedGraph`` with:
- Zero-copy Metal views over `/mesh0` `W[0..entries-1]`, banked `P[0..N-1]`, and `direct_rings`.
- Live ``mesh_switch_query_dma_caps`` analytical row-strip solver (`direct-nhi` vs `ibv`).
- Static pinned `/mesh0` `DESC` chains per strip across `kGenSlots = 4` pipelined generations.
- Zero CPU transfer worker threads, zero mid-graph `commit_and_wait`, zero `memmove`.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from dataclasses import dataclass
import hashlib
import struct
from typing import Any

_MESH_PAGE_BYTES = 4096
_MTL_PAGE_ALIGN = 16384
_MESH_PAGE_NONE = 0xFFFFFFFF
_MESH_PORTS = 8
_K_GEN_SLOTS = 4
_MAX_ROW_STRIPS = 16


class _MeshHdrPrefix(ctypes.Structure):
    _fields_ = (
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("pgsz", ctypes.c_uint32),
        ("block", ctypes.c_uint32),
        ("entries", ctypes.c_uint32),
        ("node", ctypes.c_uint32),
        ("streams", ctypes.c_uint32),
        ("clients", ctypes.c_uint32),
        ("table_off", ctypes.c_uint64),
        ("arena_off", ctypes.c_uint64),
        ("ring_off", ctypes.c_uint64),
        ("pool_off", ctypes.c_uint64),
        ("bridge_off", ctypes.c_uint64),
        ("stream_off", ctypes.c_uint64),
        ("client_off", ctypes.c_uint64),
        ("data_off", ctypes.c_uint64),
        ("length", ctypes.c_uint64),
        ("boot", ctypes.c_uint64),
        ("bridge_pid", ctypes.c_uint64),
        ("serial", ctypes.c_uint64),
        ("attached", ctypes.c_uint64),
        ("map", ctypes.c_uint64),
        ("map_off", ctypes.c_uint64),
        ("map_version", ctypes.c_uint64),
        ("flat_pages", ctypes.c_uint64),
    )


class _MeshXfer(ctypes.Structure):
    _fields_ = (
        ("src_page", ctypes.c_uint32),
        ("bytes", ctypes.c_uint32),
        ("dst_node", ctypes.c_uint32),
        ("dst_index", ctypes.c_uint32),
    )


class _MeshDirectRingInfo(ctypes.Structure):
    _fields_ = (
        ("ring_id", ctypes.c_int),
        ("num_slots", ctypes.c_uint32),
        ("num_ports", ctypes.c_uint32),
        ("base_ptr", ctypes.c_void_p),
        ("map_bytes", ctypes.c_size_t),
        ("gpu_ring_u64_off", ctypes.c_uint32),
        ("port_u64_off", ctypes.c_uint32 * _MESH_PORTS),
    )


class _MeshDmaCaps(ctypes.Structure):
    _fields_ = (
        ("page_bytes", ctypes.c_uint32),
        ("bulk_stride_pages", ctypes.c_uint32),
        ("direct_ring_slots", ctypes.c_uint32),
        ("gpu_ring_slots", ctypes.c_uint32),
        ("gen_slots", ctypes.c_uint32),
        ("desc_flush_entries", ctypes.c_uint32),
        ("max_wrs_per_desc", ctypes.c_uint32),
        ("lane_wr_depth", ctypes.c_uint32),
        ("max_row_strips", ctypes.c_uint32),
        ("hop_alpha_us", ctypes.c_float),
        ("doorbell_alpha_us", ctypes.c_float),
        ("db_gather_alpha_us", ctypes.c_float),
        ("gpu_cores", ctypes.c_uint32),
        ("gpu_sram_bytes", ctypes.c_uint32),
    )


@dataclass(frozen=True)
class LiveMeshDmaCaps:
    page_bytes: int
    bulk_stride_pages: int
    direct_ring_slots: int
    gpu_ring_slots: int
    gen_slots: int
    lane_wr_depth: int
    max_row_strips: int
    hop_alpha_us: float
    doorbell_alpha_us: float
    db_gather_alpha_us: float
    is_direct_nhi: bool


@dataclass
class _GenStripPlan:
    # Each entry is (port_idx_or_neg1_for_gpu_ring, desc_head_page)
    pushes: tuple[tuple[int, int], ...]


@dataclass
class DirectRingCrossing:
    crossing_id: int
    op_id: str
    fused_producer_op_id: str | None
    xfer_bytes: int
    total_elems: int
    dtype_str: str
    monoid_kind: str
    pages_per_frame: int
    strip_count: int
    expected_tgs_per_strip: int
    row_tiles_per_strip: int
    n_peers: int
    tx_bufs: tuple[Any, ...]
    pub_cfg_bufs: tuple[Any, ...]
    pub_done_bufs: tuple[Any, ...]
    land_idx_bufs: tuple[Any, ...]
    await_cfg_bufs: tuple[Any, ...]
    # [g][s] -> _GenStripPlan
    strip_plans: tuple[tuple[_GenStripPlan, ...], ...]
    local_land_indices: tuple[tuple[int, ...], ...]
    desc_pages_per_gen: tuple[tuple[int, ...], ...]
    pinned_src_per_gen: tuple[tuple[int, ...], ...]


def _bind_mesh0_ring_symbols(lib: ctypes.CDLL, ctx_ptr_ty: Any) -> None:
    vp, u32, u64, ci, cs = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int, ctypes.c_size_t
    lib.mesh_direct_ring_acquire.argtypes = [ctx_ptr_ty, ctypes.POINTER(_MeshDirectRingInfo)]
    lib.mesh_direct_ring_acquire.restype = ci
    lib.mesh_direct_ring_release.argtypes = [ctx_ptr_ty, ci, u64, ctypes.POINTER(u64), u32]
    lib.mesh_direct_ring_release.restype = None
    lib.mesh_static_direct_build_ex.argtypes = [
        ctx_ptr_ty, ctypes.POINTER(_MeshXfer), u32, ci,
        ctypes.POINTER(u32), u32, ctypes.POINTER(u32),
        ctypes.POINTER(u32), u32, ctypes.POINTER(u32),
    ]
    lib.mesh_static_direct_build_ex.restype = ci
    lib.mesh_static_desc_free.argtypes = [ctx_ptr_ty, ctypes.POINTER(u32), u32, ctypes.POINTER(u32), u32]
    lib.mesh_static_desc_free.restype = None
    lib.mesh_switch_query_dma_caps.argtypes = [ctx_ptr_ty, u32, u32, u32, u32, ctypes.POINTER(_MeshDmaCaps)]
    lib.mesh_switch_query_dma_caps.restype = None
    lib.mesh_alloc.argtypes = [ctx_ptr_ty, u32, ci, ctypes.POINTER(u32), ctypes.POINTER(u32)]
    lib.mesh_alloc.restype = ci
    lib.mesh_clear_indices.argtypes = [ctx_ptr_ty, ctypes.POINTER(u32), u32]
    lib.mesh_clear_indices.restype = None
    lib.mesh_free_indices.argtypes = [ctx_ptr_ty, ctypes.POINTER(u32), u32]
    lib.mesh_free_indices.restype = None
    lib.mesh_coord_open.argtypes = [ctx_ptr_ty, ci, ci, ctypes.c_char_p, u32]
    lib.mesh_coord_open.restype = vp
    lib.mesh_coord_node.argtypes = [vp, ci]
    lib.mesh_coord_node.restype = u32
    lib.mesh_coord_allgather.argtypes = [vp, vp, vp, cs, u32]
    lib.mesh_coord_allgather.restype = ci
    lib.mesh_coord_barrier.argtypes = [vp, u32]
    lib.mesh_coord_barrier.restype = ci
    lib.mesh_coord_close.argtypes = [vp]
    lib.mesh_coord_close.restype = None


def _align_nocopy_region(ptr: int, nbytes: int) -> tuple[int, int, int]:
    aligned_ptr = ptr & ~(_MTL_PAGE_ALIGN - 1)
    bias = ptr - aligned_ptr
    map_len = ((bias + nbytes + _MTL_PAGE_ALIGN - 1) // _MTL_PAGE_ALIGN) * _MTL_PAGE_ALIGN
    return aligned_ptr, bias, map_len


def _derive_comm_id(rank_count: int, graph_sig: str) -> str:
    h = hashlib.sha256(f"mesh_solved_w{rank_count}:{graph_sig}".encode("utf-8")).hexdigest()[:12]
    return f"msg_{h}"


class Mesh0DirectRingSession:
    """Zero-copy `/mesh0` direct-ring transport session for a compiled multi-rank graph."""

    def __init__(
        self,
        device: Any,
        *,
        rank: int,
        world_size: int,
        comm_id: str | None = None,
        graph_sig: str = "",
        gpu_cores: int = 32,
        gen_slots: int = _K_GEN_SLOTS,
        timeout_ms: int = 30000,
    ) -> None:
        if device._mesh0 is None or not device._mesh0._attached:
            raise RuntimeError("Mesh0DirectRingSession requires an attached /mesh0 MetalDevice")
        self._device = device
        self._alloc = device._mesh0
        self._lib = self._alloc._lib
        self._ctx = self._alloc._ctx
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.gen_slots = max(2, int(gen_slots))
        self.timeout_ms = int(timeout_ms)
        self._closed = False
        self._coord: int = 0
        self._ring_acquired = False
        self._port_prod = [0] * _MESH_PORTS
        self._gpu_prod = 0
        self.crossings: list[DirectRingCrossing] = []
        self._nocopy_views: list[Any] = []

        _bind_mesh0_ring_symbols(self._lib, ctypes.POINTER(type(self._ctx)))

        hdr = _MeshHdrPrefix.from_address(int(self._ctx.M))
        self.self_node = int(hdr.node)
        self.table_entries = int(hdr.entries)
        self.flat_pages = int(hdr.flat_pages)
        m_base = int(self._ctx.M)

        # 1. Acquire per-port GPU-direct ring + legacy relay gpu_ring.
        ri = _MeshDirectRingInfo()
        rc = int(self._lib.mesh_direct_ring_acquire(ctypes.byref(self._ctx), ctypes.byref(ri)))
        if rc != 0:
            raise RuntimeError(f"mesh_direct_ring_acquire failed rc={rc}")
        self._ring_acquired = True
        self._ring_info = ri
        self.ring_id = int(ri.ring_id)
        self.num_slots = int(ri.num_slots)
        self.num_ports = int(ri.num_ports)
        self.gpu_ring_u64_off = int(ri.gpu_ring_u64_off)
        self.port_u64_off = tuple(int(ri.port_u64_off[p]) for p in range(_MESH_PORTS))

        # 2. Query live hardware DMA driver capabilities (Direct-NHI vs ibv).
        raw_caps = _MeshDmaCaps()
        self._lib.mesh_switch_query_dma_caps(ctypes.byref(self._ctx), self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps))
        self.caps = LiveMeshDmaCaps(
            page_bytes=int(raw_caps.page_bytes) or _MESH_PAGE_BYTES,
            bulk_stride_pages=int(raw_caps.bulk_stride_pages) or 8,
            direct_ring_slots=int(raw_caps.direct_ring_slots) or 1024,
            gpu_ring_slots=int(raw_caps.gpu_ring_slots) or 1024,
            gen_slots=int(raw_caps.gen_slots) or self.gen_slots,
            lane_wr_depth=int(raw_caps.lane_wr_depth) or 64,
            max_row_strips=int(raw_caps.max_row_strips) or _MAX_ROW_STRIPS,
            hop_alpha_us=float(raw_caps.hop_alpha_us),
            doorbell_alpha_us=float(raw_caps.doorbell_alpha_us),
            db_gather_alpha_us=float(raw_caps.db_gather_alpha_us),
            is_direct_nhi=float(raw_caps.doorbell_alpha_us) < 0.05,
        )

        # 3. Create zero-copy Metal views over /mesh0 W table, banked P arena, and direct_rings.
        self.gpu_ring_buf, self.gpu_ring_bias = self._wrap_nocopy(int(ri.base_ptr), int(ri.map_bytes))
        self.table_buf, self.table_bias = self._wrap_nocopy(m_base + int(hdr.table_off), self.table_entries * 8)

        max_buf_len = int(device.max_buffer_length)
        rec_ws = int(getattr(device, "recommended_max_working_set_size", max_buf_len))
        max_bank_pages = max(4, ((max_buf_len - _MTL_PAGE_ALIGN) // _MESH_PAGE_BYTES) & ~3)
        self.bank_pages = min(self.flat_pages, max_bank_pages)
        data_base = m_base + int(hdr.data_off)
        self.arena0_buf, self.arena0_bias = self._wrap_nocopy(data_base, self.bank_pages * _MESH_PAGE_BYTES)
        total_arena_bytes = self.flat_pages * _MESH_PAGE_BYTES
        # Only bind a second arena bank when total /mesh0 fits inside IOGPU recommendedMaxWorkingSetSize
        # with headroom for weights/activations; otherwise bank 0 covers ports 0..5 (up to 75% of RAM).
        if self.flat_pages > self.bank_pages and total_arena_bytes + (4 << 30) <= rec_ws:
            rem_pages = min(self.flat_pages - self.bank_pages, max_bank_pages)
            self.arena1_buf, self.arena1_bias = self._wrap_nocopy(data_base + self.bank_pages * _MESH_PAGE_BYTES, rem_pages * _MESH_PAGE_BYTES)
        else:
            self.arena1_buf, self.arena1_bias = self.arena0_buf, self.arena0_bias

        # 4. Open rendezvous coordinator across all world_size ranks.
        cid = (comm_id or _derive_comm_id(self.world_size, graph_sig)).encode("utf-8")
        c_ptr = int(self._lib.mesh_coord_open(ctypes.byref(self._ctx), self.rank, self.world_size, cid, self.timeout_ms) or 0)
        if not c_ptr:
            self.close()
            raise RuntimeError(f"mesh_coord_open failed (rank={self.rank}, world_size={self.world_size}, comm={cid!r})")
        self._coord = c_ptr
        self.rank_nodes = tuple(int(self._lib.mesh_coord_node(self._coord, r)) for r in range(self.world_size))
        self.peer_ranks = tuple(r for r in range(self.world_size) if r != self.rank)
        self.peer_nodes = tuple(self.rank_nodes[r] for r in self.peer_ranks)

    def _wrap_nocopy(self, ptr: int, nbytes: int) -> tuple[Any, int]:
        aligned_ptr, bias, map_len = _align_nocopy_region(ptr, nbytes)
        buf = self._device.wrap_nocopy_view(aligned_ptr, map_len)
        self._nocopy_views.append(buf)
        return buf, bias

    def solve_strip_count(
        self,
        pages_per_frame: int,
        grid_x: int,
        *,
        can_strip: bool,
        forced_strips: int | None = None,
    ) -> int:
        """Exact analytical row-strip solver driven by live `mesh_switch_query_dma_caps`."""
        ppf = max(1, int(pages_per_frame))
        gx = max(1, int(grid_x))
        if not can_strip or ppf < 16 or gx < 2:
            return 1
        n_peers = max(1, len(self.peer_ranks))
        bulk = self.caps.bulk_stride_pages
        max_s = min(self.caps.max_row_strips, gx)
        ring_cap = max(1, self.caps.direct_ring_slots // (2 * self.gen_slots * max(1, n_peers)))
        valid: list[int] = []
        for s in range(1, max_s + 1):
            if s > ring_cap:
                break
            if (gx % s) != 0 or (ppf % s) != 0:
                continue
            if s > 1 and ((ppf // s) % bulk) != 0:
                continue
            valid.append(s)
        if not valid:
            return 1
        if forced_strips is not None:
            fs = int(forced_strips)
            if fs in valid:
                return fs
            return max((s for s in valid if s <= fs), default=1)
        # Minimize marginal overlap tail: doorbell_alpha_us * S + wire_payload_us / S.
        # Under Direct-NHI (0.015 us doorbell) this naturally selects deeper streaming than ibv (0.190 us).
        wire_bw_gbps = 8.0 if self.caps.hop_alpha_us < 2.5 else 4.0
        payload_us = (ppf * self.caps.page_bytes) / (wire_bw_gbps * 1e3)
        best_s = 1
        best_cost = self.caps.doorbell_alpha_us + payload_us
        for s in valid:
            cost = self.caps.doorbell_alpha_us * float(s) + (payload_us / float(s))
            if cost < best_cost:
                best_cost = cost
                best_s = s
        return best_s

    def _alloc_table_indices(self, count: int) -> tuple[int, ...]:
        arr = (ctypes.c_uint32 * count)()
        rc = int(self._lib.mesh_alloc(ctypes.byref(self._ctx), count, 0, arr, None))
        if rc != 0:
            raise MemoryError(f"mesh_alloc({count} landing indices) failed rc={rc}")
        return tuple(int(arr[i]) for i in range(count))

    def _allgather_u32(self, local_vals: Sequence[int]) -> list[tuple[int, ...]]:
        n = len(local_vals)
        send_buf = (ctypes.c_uint32 * n)(*(int(v) for v in local_vals))
        recv_buf = (ctypes.c_uint32 * (self.world_size * n))()
        rc = int(self._lib.mesh_coord_allgather(self._coord, send_buf, recv_buf, n * 4, self.timeout_ms))
        if rc != 0:
            raise RuntimeError(f"mesh_coord_allgather failed rc={rc}")
        return [tuple(int(recv_buf[r * n + i]) for i in range(n)) for r in range(self.world_size)]

    def register_crossing(
        self,
        *,
        op_id: str,
        fused_producer_op_id: str | None,
        xfer_bytes: int,
        total_elems: int,
        dtype_str: str,
        monoid_kind: str,
        grid_x: int,
        grid_y: int,
        can_strip: bool,
        forced_strips: int | None = None,
    ) -> DirectRingCrossing:
        ppf = max(1, (int(xfer_bytes) + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)
        n_peers = len(self.peer_ranks)
        strip_count = self.solve_strip_count(ppf, grid_x, can_strip=can_strip, forced_strips=forced_strips)
        row_tiles_per_strip = max(1, int(grid_x) // strip_count)
        expected_tgs_per_strip = row_tiles_per_strip * max(1, int(grid_y))
        pages_per_strip = ppf // strip_count

        # 1. Allocate kGenSlots TX buffers (16 KiB-aligned contiguous /mesh0 runs) and RX landing indices.
        tx_bufs = tuple(self._device.alloc_buffer(ppf * _MESH_PAGE_BYTES) for _ in range(self.gen_slots))
        local_land: list[tuple[int, ...]] = []
        # Flat layout for allgather per rank: [gen0_peer0..peer_{P-1}, gen1_...] -> total gen_slots * n_peers * ppf u32s.
        flat_local: list[int] = []
        for _g in range(self.gen_slots):
            idxs = self._alloc_table_indices(n_peers * ppf)
            local_land.append(idxs)
            flat_local.extend(idxs)

        all_land = self._allgather_u32(flat_local)
        # Rank r stores incoming data from peer rank s at slot index peer_pos(r, s) * ppf + pg.
        def _remote_land_idx(dst_rank: int, src_rank: int, g: int, pg: int) -> int:
            dst_peers = [rr for rr in range(self.world_size) if rr != dst_rank]
            p_pos = dst_peers.index(src_rank)
            return all_land[dst_rank][g * (n_peers * ppf) + p_pos * ppf + pg]

        # 2. Pre-build static /mesh0 DESC chains for each (gen, strip).
        strip_plans_all: list[tuple[_GenStripPlan, ...]] = []
        desc_pages_per_gen: list[tuple[int, ...]] = []
        pinned_src_per_gen: list[tuple[int, ...]] = []
        pub_cfg_bufs: list[Any] = []
        pub_done_bufs: list[Any] = []
        land_idx_bufs: list[Any] = []
        await_cfg_bufs: list[Any] = []

        for g in range(self.gen_slots):
            src_p0 = tx_bufs[g].mesh0_base_page
            if src_p0 is None:
                raise RuntimeError("TX buffer for DIRECT_RING crossing is not /mesh0-backed")
            g_descs: list[int] = []
            g_plans: list[_GenStripPlan] = []
            total_pushes = 0
            for s in range(strip_count):
                pg0 = s * pages_per_strip
                pg1 = ppf if (s == strip_count - 1) else (pg0 + pages_per_strip)
                # Group in 8-page chunks across all peers so mesh_static_direct_build_ex emits BULK8 + SAME_DATA!
                xfers_list: list[_MeshXfer] = []
                cur = pg0
                while cur + 8 <= pg1:
                    for pr, pn in zip(self.peer_ranks, self.peer_nodes):
                        for k in range(8):
                            pg = cur + k
                            rem_b = min(_MESH_PAGE_BYTES, max(0, int(xfer_bytes) - pg * _MESH_PAGE_BYTES))
                            xfers_list.append(_MeshXfer(src_p0 + pg, rem_b or _MESH_PAGE_BYTES, pn, _remote_land_idx(pr, self.rank, g, pg)))
                    cur += 8
                while cur < pg1:
                    rem_b = min(_MESH_PAGE_BYTES, max(0, int(xfer_bytes) - cur * _MESH_PAGE_BYTES))
                    for pr, pn in zip(self.peer_ranks, self.peer_nodes):
                        xfers_list.append(_MeshXfer(src_p0 + cur, rem_b or _MESH_PAGE_BYTES, pn, _remote_land_idx(pr, self.rank, g, cur)))
                    cur += 1

                cnt = len(xfers_list)
                x_arr = (_MeshXfer * cnt)(*xfers_list)
                port_heads = (ctypes.c_uint32 * _MESH_PORTS)()
                tail_head = ctypes.c_uint32(_MESH_PAGE_NONE)
                max_desc = max(16, cnt * 2)
                d_pages = (ctypes.c_uint32 * max_desc)()
                d_cnt = ctypes.c_uint32(0)
                rc = int(
                    self._lib.mesh_static_direct_build_ex(
                        ctypes.byref(self._ctx), x_arr, cnt, 1,
                        port_heads, _MESH_PORTS, ctypes.byref(tail_head),
                        d_pages, max_desc, ctypes.byref(d_cnt),
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"mesh_static_direct_build_ex failed rc={rc} (op={op_id!r}, g={g}, s={s})")
                g_descs.extend(int(d_pages[k]) for k in range(int(d_cnt.value)))
                pushes: list[tuple[int, int]] = []
                for p in range(self.num_ports):
                    hd = int(port_heads[p])
                    if hd != _MESH_PAGE_NONE:
                        pushes.append((p, hd))
                if int(tail_head.value) != _MESH_PAGE_NONE:
                    pushes.append((-1, int(tail_head.value)))
                if not pushes:
                    raise RuntimeError(f"mesh_static_direct_build_ex produced 0 port pushes for op={op_id!r}")
                g_plans.append(_GenStripPlan(tuple(pushes)))
                total_pushes += len(pushes)

            strip_plans_all.append(tuple(g_plans))
            desc_pages_per_gen.append(tuple(g_descs))
            pinned_src_per_gen.append(tuple(src_p0 + pg for pg in range(ppf)))

            # Allocate /mesh0-backed GPU control buffers for generation g.
            cfg_u32s = 4 + 2 * strip_count + 3 * total_pushes
            pc_buf = self._device.alloc_buffer(max(256, cfg_u32s * 4))
            pd_buf = self._device.alloc_buffer(max(256, strip_count * 64))
            li_buf = self._device.alloc_buffer(max(256, n_peers * ppf * 4))
            li_buf.copy_from_bytes(struct.pack(f"<{len(local_land[g])}I", *local_land[g]))
            ac_buf = self._device.alloc_buffer(256)
            pub_cfg_bufs.append(pc_buf)
            pub_done_bufs.append(pd_buf)
            land_idx_bufs.append(li_buf)
            await_cfg_bufs.append(ac_buf)

        crossing = DirectRingCrossing(
            crossing_id=len(self.crossings),
            op_id=op_id,
            fused_producer_op_id=fused_producer_op_id,
            xfer_bytes=int(xfer_bytes),
            total_elems=int(total_elems),
            dtype_str=dtype_str,
            monoid_kind=monoid_kind,
            pages_per_frame=ppf,
            strip_count=strip_count,
            expected_tgs_per_strip=expected_tgs_per_strip,
            row_tiles_per_strip=row_tiles_per_strip,
            n_peers=n_peers,
            tx_bufs=tx_bufs,
            pub_cfg_bufs=tuple(pub_cfg_bufs),
            pub_done_bufs=tuple(pub_done_bufs),
            land_idx_bufs=tuple(land_idx_bufs),
            await_cfg_bufs=tuple(await_cfg_bufs),
            strip_plans=tuple(strip_plans_all),
            local_land_indices=tuple(local_land),
            desc_pages_per_gen=tuple(desc_pages_per_gen),
            pinned_src_per_gen=tuple(pinned_src_per_gen),
        )
        self.crossings.append(crossing)
        return crossing

    def barrier(self) -> None:
        if self._coord:
            rc = int(self._lib.mesh_coord_barrier(self._coord, self.timeout_ms))
            if rc != 0:
                raise RuntimeError(f"mesh_coord_barrier failed rc={rc}")

    def prepare_step(self, step_gen: int) -> int:
        """Advance ring slots & populate per-generation `pub_cfg` and `await_cfg` for `step_gen`."""
        g_slot = int(step_gen) % self.gen_slots
        n_c = max(1, len(self.crossings))
        mask = self.num_slots - 1
        for cr in self.crossings:
            wire_epoch = 0x8000 | ((int(step_gen) * n_c + cr.crossing_id) & 0x7FFF)
            total_qwords = (cr.xfer_bytes + 7) // 8
            words: list[int] = [cr.strip_count, cr.expected_tgs_per_strip, cr.row_tiles_per_strip, total_qwords]
            hdr_len = 4 + 2 * cr.strip_count
            words.extend([0] * (2 * cr.strip_count))
            w_off = hdr_len
            for s, sp in enumerate(cr.strip_plans[g_slot]):
                words[4 + 2 * s] = w_off
                words[5 + 2 * s] = len(sp.pushes)
                for port_idx, desc_head in sp.pushes:
                    if port_idx >= 0:
                        sl = self._port_prod[port_idx] & mask
                        self._port_prod[port_idx] += 1
                        r_off = self.port_u64_off[port_idx] + sl
                    else:
                        sl = self._gpu_prod & mask
                        self._gpu_prod += 1
                        r_off = self.gpu_ring_u64_off + sl
                    words.extend((r_off, desc_head + 1, wire_epoch))
                    w_off += 3
            cr.pub_cfg_bufs[g_slot].copy_from_bytes(struct.pack(f"<{len(words)}I", *words))
            cr.await_cfg_bufs[g_slot].copy_from_bytes(
                struct.pack("<5I", wire_epoch, cr.total_elems, cr.n_peers, cr.pages_per_frame, self.bank_pages)
            )
        return g_slot

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ring_acquired:
            p_arr = (ctypes.c_uint64 * _MESH_PORTS)(*(int(x) for x in self._port_prod))
            self._lib.mesh_direct_ring_release(ctypes.byref(self._ctx), self.ring_id, int(self._gpu_prod), p_arr, self.num_ports)
            self._ring_acquired = False
        for cr in self.crossings:
            for g in range(self.gen_slots):
                dp = cr.desc_pages_per_gen[g]
                sp = cr.pinned_src_per_gen[g]
                if dp or sp:
                    dp_a = (ctypes.c_uint32 * max(1, len(dp)))(*dp) if dp else None
                    sp_a = (ctypes.c_uint32 * max(1, len(sp)))(*sp) if sp else None
                    self._lib.mesh_static_desc_free(ctypes.byref(self._ctx), dp_a, len(dp), sp_a, len(sp))
                li = cr.local_land_indices[g]
                if li:
                    li_a = (ctypes.c_uint32 * len(li))(*li)
                    self._lib.mesh_clear_indices(ctypes.byref(self._ctx), li_a, len(li))
                    self._lib.mesh_free_indices(ctypes.byref(self._ctx), li_a, len(li))
            for bgroup in (cr.tx_bufs, cr.pub_cfg_bufs, cr.pub_done_bufs, cr.land_idx_bufs, cr.await_cfg_bufs):
                for b in bgroup:
                    b.close()
        self.crossings.clear()
        for v in self._nocopy_views:
            v.close()
        self._nocopy_views.clear()
        if self._coord:
            self._lib.mesh_coord_close(self._coord)
            self._coord = 0


__all__ = [
    "DirectRingCrossing",
    "LiveMeshDmaCaps",
    "Mesh0DirectRingSession",
]
