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

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _emit_air_pub_epilogue_ir,
    compile_air_metallib,
)
from .air_target import AirCapability, resolve_air_capability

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
    if hasattr(lib, "mesh_switch_query_dma_caps_for_peers"):
        lib.mesh_switch_query_dma_caps_for_peers.argtypes = [
            ctx_ptr_ty, ctypes.POINTER(u32), u32, u32, u32, u32, u32, ctypes.POINTER(_MeshDmaCaps),
        ]
        lib.mesh_switch_query_dma_caps_for_peers.restype = None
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
        total_crossings: int = 1,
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
        self.total_crossings = max(1, int(total_crossings))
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

        # 2. Open rendezvous coordinator across all world_size ranks first so peer_nodes are known.
        cid = (comm_id or _derive_comm_id(self.world_size, graph_sig)).encode("utf-8")
        c_ptr = int(self._lib.mesh_coord_open(ctypes.byref(self._ctx), self.rank, self.world_size, cid, self.timeout_ms) or 0)
        if not c_ptr:
            self.close()
            raise RuntimeError(f"mesh_coord_open failed (rank={self.rank}, world_size={self.world_size}, comm={cid!r})")
        self._coord = c_ptr
        self.rank_nodes = tuple(int(self._lib.mesh_coord_node(self._coord, r)) for r in range(self.world_size))
        self.peer_ranks = tuple(r for r in range(self.world_size) if r != self.rank)
        self.peer_nodes = tuple(self.rank_nodes[r] for r in self.peer_ranks)

        # 3. Query live hardware DMA driver capabilities scoped to active peer_nodes (Direct-NHI vs ibv).
        raw_caps = _MeshDmaCaps()
        if self.peer_nodes and hasattr(self._lib, "mesh_switch_query_dma_caps_for_peers"):
            pn_arr = (ctypes.c_uint32 * len(self.peer_nodes))(*(int(x) for x in self.peer_nodes))
            self._lib.mesh_switch_query_dma_caps_for_peers(
                ctypes.byref(self._ctx), pn_arr, len(self.peer_nodes),
                self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps),
            )
        else:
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

        # 4. Create zero-copy Metal views over /mesh0 W table, 1 GiB page-table extents, and direct_rings.
        self.gpu_ring_buf, self.gpu_ring_bias = self._wrap_nocopy(int(ri.base_ptr), int(ri.map_bytes))
        self.table_buf, self.table_bias = self._wrap_nocopy(m_base + int(hdr.table_off), self.table_entries * 8)
        self._extents, self.extent_va_buf, self.extent_resources = self._device.ensure_mesh0_extents()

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
        ring_cap = max(1, (self.caps.direct_ring_slots - 1) // (2 * self.gen_slots * self.total_crossings * max(1, n_peers)))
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
        wire_bw_gbps = 9.4 if (self.caps.hop_alpha_us < 2.5 or (not self.caps.is_direct_nhi and self.caps.hop_alpha_us < 4.6)) else 3.8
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
                struct.pack("<4I", wire_epoch, cr.total_elems, cr.n_peers, cr.pages_per_frame)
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


def compile_mesh0_direct_transfer_metallib(
    cap: AirCapability | None = None,
    *,
    dtype: str = "bf16",
    monoid_kind: str = "c0_sum",
    local_cached: bool = False,
    validate: bool = True,
) -> tuple[bytes, tuple[str, str]]:
    """Compile pure-AIR64 waitless `/mesh0` DIRECT_RING stage-kick + page-streaming await-fold kernels."""
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    is_f32 = str(dtype).strip().lower() in ("f32", "fp32", "float32")
    mk = str(monoid_kind).strip().lower()
    if mk not in ("c0_sum", "c0_max", "c0_min", "overwrite"):
        raise ValueError(f"Unsupported /mesh0 direct await-fold monoid_kind={monoid_kind!r}")
    out_ty = "float" if is_f32 else "bfloat"
    tag = f"{'f32' if is_f32 else 'bf16'}_{mk}{'_lc' if local_cached else ''}"
    kick_name = f"air_mesh0_direct_stage_kick_{tag}"
    fold_name = f"air_mesh0_await_fold_{tag}"

    # 1. Stage-and-kick: coalesced 32-lane system-coherent copy + strip DIRECT_RING doorbell.
    k_args = (
        ("buf_r", "i64", "SRC"),
        ("buf_rw", "i64", "TX"),
        ("buf_rw", "i64", "pub_ring"),
        ("buf_rw", "i32", "pub_done"),
        ("buf_r", "i32", "pub_cfg"),
        ("tid", "", "tid"),
        ("group_u1", "", "group"),
    )
    ir_kick = f"""
define void @{kick_name}(i64 addrspace(1)* nocapture noundef readonly %SRC, i64 addrspace(1)* noundef %TX, i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* nocapture noundef readonly %pub_cfg, i32 noundef %tid, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %tqp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 3
  %tqw = load i32, i32 addrspace(1)* %tqp, align 4
  %pg64 = zext i32 %group to i64
  %pg_qw = shl nuw i64 %pg64, 9
  %tqw64 = zext i32 %tqw to i64
  br label %st_h
st_h:
  %it = phi i32 [ 0, %entry ], [ %it_n, %st_l ]
  %it_ok = icmp ult i32 %it, 16
  br i1 %it_ok, label %st_b, label %st_x
st_b:
  %it5 = shl nuw i32 %it, 5
  %qin = or i32 %it5, %tid
  %q64 = zext i32 %qin to i64
  %qidx = add nuw i64 %pg_qw, %q64
  %qok = icmp ult i64 %qidx, %tqw64
  br i1 %qok, label %st_cp, label %st_l
st_cp:
  %sp = getelementptr inbounds i64, i64 addrspace(1)* %SRC, i64 %qidx
  %sv = load i64, i64 addrspace(1)* %sp, align 8
  %dp = getelementptr inbounds i64, i64 addrspace(1)* %TX, i64 %qidx
  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %sv, i64 addrspace(1)* noundef align 8 %dp) #9
  br label %st_l
st_l:
  %it_n = add nuw i32 %it, 1
  br label %st_h
st_x:
{_emit_air_pub_epilogue_ir('%group', pfx='skpub')}  ret void
}}
"""
    sp_kick = AirKernelSpec(kick_name, "air_dyn", 32, k_args)

    # 2. Page-streaming in-GPU W[land_idx] spin-await + hoisted 1 GiB extent-table VA + monoid fold.
    # TABLE MUST be buf_rw; LOCAL_IN uses cached buf_r when pointing at normal GPU-written SRC.
    local_in_arg_kind = "buf_r" if local_cached else "buf_rw"
    local_in_param = "i64 addrspace(1)* nocapture noundef readonly %LOCAL_IN" if local_cached else "i64 addrspace(1)* noundef %LOCAL_IN"
    local_in_load = "  %lw = load i64, i64 addrspace(1)* %lp, align 8" if local_cached else "  %lw = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %lp) #9"
    f_args = (
        ("buf_rw", "i64", "TABLE"),
        ("buf_r", "i64", "EXTENT_VA"),
        (local_in_arg_kind, "i64", "LOCAL_IN"),
        ("buf_w", out_ty, "OUT"),
        ("buf_r", "i32", "LAND_IDXS"),
        ("buf_r", "i32", "CFG"),
        ("lane", "", "lane"),
        ("group_u1", "", "group"),
    )
    tg_sym = f"@tg_{fold_name}_rva"
    n_el = 2 if is_f32 else 4

    def _unpack(w_var: str, pfx: str) -> tuple[str, tuple[str, ...]]:
        ls: list[str] = []
        vs: list[str] = []
        if is_f32:
            for k in (0, 1):
                if k == 0:
                    sh = w_var
                else:
                    sh = f"%{pfx}_s{k}"
                    ls.append(f"  {sh} = lshr i64 {w_var}, 32")
                ls.append(f"  %{pfx}_u{k} = trunc i64 {sh} to i32")
                ls.append(f"  %{pfx}_f{k} = bitcast i32 %{pfx}_u{k} to float")
                vs.append(f"%{pfx}_f{k}")
        else:
            for k in (0, 1, 2, 3):
                if k == 0:
                    sh = w_var
                else:
                    sh = f"%{pfx}_s{k}"
                    ls.append(f"  {sh} = lshr i64 {w_var}, {k * 16}")
                ls.append(f"  %{pfx}_u{k} = trunc i64 {sh} to i16")
                ls.append(f"  %{pfx}_b{k} = bitcast i16 %{pfx}_u{k} to bfloat")
                ls.append(f"  %{pfx}_f{k} = fpext bfloat %{pfx}_b{k} to float")
                vs.append(f"%{pfx}_f{k}")
        return "\n".join(ls), tuple(vs)

    def _comb(a: str, b: str, dst: str) -> str:
        if mk == "c0_sum":
            return f"  {dst} = fadd fast float {a}, {b}"
        if mk == "c0_max":
            return f"  {dst} = call fast float @air.fast_fmax.f32(float {a}, float {b}) #11"
        if mk == "c0_min":
            return f"  {dst}_lt = fcmp fast olt float {a}, {b}\n  {dst} = select i1 {dst}_lt, float {a}, float {b}"
        return f"  {dst} = fadd fast float {b}, 0.000000e+00"

    lu_ir, lv = _unpack("%lw", "lv")
    ru_ir, rv = _unpack("%rw", "rv")
    phis_pf = "\n".join(f"  %pa{k} = phi float [ {lv[k]}, %fl_b ], [ %cb{k}, %pf_l ]" for k in range(n_el))
    comb_ir = "\n".join(_comb(f"%pa{k}", rv[k], f"%cb{k}") for k in range(n_el))
    if is_f32:
        pack_fast = (
            "  %pf0 = bitcast float %pa0 to i32\n"
            "  %pf1 = bitcast float %pa1 to i32\n"
            "  %pz0 = zext i32 %pf0 to i64\n"
            "  %pz1 = zext i32 %pf1 to i64\n"
            "  %ps1 = shl nuw i64 %pz1, 32\n"
            "  %pw = or i64 %pz0, %ps1\n"
            "  %op64 = bitcast float addrspace(1)* %OUT to i64 addrspace(1)*\n"
            "  %opw = getelementptr inbounds i64, i64 addrspace(1)* %op64, i64 %lqw\n"
            "  store i64 %pw, i64 addrspace(1)* %opw, align 8\n"
        )
    else:
        pack_fast = (
            "  %pb0 = fptrunc float %pa0 to bfloat\n"
            "  %pb1 = fptrunc float %pa1 to bfloat\n"
            "  %pb2 = fptrunc float %pa2 to bfloat\n"
            "  %pb3 = fptrunc float %pa3 to bfloat\n"
            "  %pu0 = bitcast bfloat %pb0 to i16\n"
            "  %pu1 = bitcast bfloat %pb1 to i16\n"
            "  %pu2 = bitcast bfloat %pb2 to i16\n"
            "  %pu3 = bitcast bfloat %pb3 to i16\n"
            "  %pz0 = zext i16 %pu0 to i64\n"
            "  %pz1 = zext i16 %pu1 to i64\n"
            "  %pz2 = zext i16 %pu2 to i64\n"
            "  %pz3 = zext i16 %pu3 to i64\n"
            "  %ps1 = shl nuw i64 %pz1, 16\n"
            "  %ps2 = shl nuw i64 %pz2, 32\n"
            "  %ps3 = shl nuw i64 %pz3, 48\n"
            "  %po01 = or i64 %pz0, %ps1\n"
            "  %po23 = or i64 %ps2, %ps3\n"
            "  %pw = or i64 %po01, %po23\n"
            "  %op64 = bitcast bfloat addrspace(1)* %OUT to i64 addrspace(1)*\n"
            "  %opw = getelementptr inbounds i64, i64 addrspace(1)* %op64, i64 %lqw\n"
            "  store i64 %pw, i64 addrspace(1)* %opw, align 8\n"
        )
    store_blocks: list[str] = [
        f"  %eb_end = add nuw i64 %eb, {n_el}\n"
        f"  %wo_full = icmp ule i64 %eb_end, %tel64\n"
        f"  br i1 %wo_full, label %wo_fast, label %wo_slow\n"
        f"wo_fast:\n{pack_fast}  br label %wo_done\n"
        f"wo_slow:"
    ]
    for k in range(n_el):
        eidx = "%eb" if k == 0 else f"%ei{k}"
        eidx_def = "" if k == 0 else f"  {eidx} = add nuw i64 %eb, {k}\n"
        if is_f32:
            st_op = f"  %op{k} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 {eidx}\n  store float %pa{k}, float addrspace(1)* %op{k}, align 4"
        else:
            st_op = f"  %ob{k} = fptrunc float %pa{k} to bfloat\n  %op{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 {eidx}\n  store bfloat %ob{k}, bfloat addrspace(1)* %op{k}, align 2"
        store_blocks.append(
            f"{eidx_def}  %eok{k} = icmp ult i64 {eidx}, %tel64\n"
            f"  br i1 %eok{k}, label %wo{k}_t, label %wo{k}_e\n"
            f"wo{k}_t:\n{st_op}\n  br label %wo{k}_e\nwo{k}_e:"
        )
    store_blocks.append("  br label %wo_done\nwo_done:")
    stores_ir = "\n".join(store_blocks)

    ir_fold = f"""
{tg_sym} = internal addrspace(3) global [32 x i64] undef, align 16
define void @{fold_name}(i64 addrspace(1)* noundef %TABLE, i64 addrspace(1)* nocapture noundef readonly %EXTENT_VA, {local_in_param}, {out_ty} addrspace(1)* nocapture noundef writeonly %OUT, i32 addrspace(1)* nocapture noundef readonly %LAND_IDXS, i32 addrspace(1)* nocapture noundef readonly %CFG, i32 noundef %lane, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %c0p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 0
  %exp_ep = load i32, i32 addrspace(1)* %c0p, align 4
  %c1p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 1
  %tot_el = load i32, i32 addrspace(1)* %c1p, align 4
  %c2p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 2
  %n_peers = load i32, i32 addrspace(1)* %c2p, align 4
  %c3p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 3
  %ppf = load i32, i32 addrspace(1)* %c3p, align 4
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %aw_h, label %aw_sync
aw_h:
  %ap = phi i32 [ 0, %entry ], [ %ap_n, %aw_l ]
  %ap_ok = icmp ult i32 %ap, %n_peers
  br i1 %ap_ok, label %aw_b, label %aw_sync
aw_b:
  %pm = mul nuw i32 %ap, %ppf
  %lo = add nuw i32 %pm, %group
  %lo64 = zext i32 %lo to i64
  %lip = getelementptr inbounds i32, i32 addrspace(1)* %LAND_IDXS, i64 %lo64
  %lidx = load i32, i32 addrspace(1)* %lip, align 4
  %li64 = zext i32 %lidx to i64
  %tp = getelementptr inbounds i64, i64 addrspace(1)* %TABLE, i64 %li64
  br label %spin_h
spin_h:
  %sp = phi i32 [ 0, %aw_b ], [ %sp_n, %spin_st ]
  %wv = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %tp) #9
  %wlo = trunc i64 %wv to i32
  %wsh = lshr i64 %wv, 48
  %wep = trunc i64 %wsh to i32
  %nz = icmp ne i32 %wlo, 0
  %nf = icmp ne i32 %wlo, -1
  %lok = and i1 %nz, %nf
  %eok = icmp eq i32 %wep, %exp_ep
  %hit = and i1 %lok, %eok
  br i1 %hit, label %spin_hit, label %spin_c
spin_c:
  %spm = and i32 %sp, 3
  %spf = icmp eq i32 %spm, 0
  br i1 %spf, label %spin_fn, label %spin_st
spin_fn:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %spin_st
spin_st:
  %sp_n = add nuw i32 %sp, 1
  %sp_more = icmp ult i32 %sp_n, 33554432
  br i1 %sp_more, label %spin_h, label %spin_hit
spin_hit:
  %pp = sub i32 %wlo, 1
  %rext = lshr i32 %pp, 18
  %rext64 = zext i32 %rext to i64
  %rvap = getelementptr inbounds i64, i64 addrspace(1)* %EXTENT_VA, i64 %rext64
  %rbase = load i64, i64 addrspace(1)* %rvap, align 8
  %rpe = and i32 %pp, 262143
  %rpe64 = zext i32 %rpe to i64
  %rpb = shl nuw i64 %rpe64, 12
  %rpva = add i64 %rbase, %rpb
  %ap64 = zext i32 %ap to i64
  %tgp = getelementptr inbounds [32 x i64], [32 x i64] addrspace(3)* {tg_sym}, i64 0, i64 %ap64
  store i64 %rpva, i64 addrspace(3)* %tgp, align 8
  br label %aw_l
aw_l:
  %ap_n = add nuw i32 %ap, 1
  br label %aw_h
aw_sync:
  call void @air.wg.barrier(i32 2, i32 1) #15
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %fpg64 = zext i32 %group to i64
  %fpg_qw = shl nuw i64 %fpg64, 9
  %tel64 = zext i32 %tot_el to i64
  br label %fl_h
fl_h:
  %it = phi i32 [ 0, %aw_sync ], [ %it_n, %fl_l ]
  %it_ok = icmp ult i32 %it, 16
  br i1 %it_ok, label %fl_b, label %fl_x
fl_b:
  %fi5 = shl nuw i32 %it, 5
  %fqin = or i32 %fi5, %lane
  %fq64 = zext i32 %fqin to i64
  %lqw = add nuw i64 %fpg_qw, %fq64
  %lp = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %lqw
{local_in_load}
{lu_ir}
  br label %pf_h
pf_h:
  %fp = phi i32 [ 0, %fl_b ], [ %fp_n, %pf_l ]
{phis_pf}
  %fp_ok = icmp ult i32 %fp, %n_peers
  br i1 %fp_ok, label %pf_b, label %pf_x
pf_b:
  %fp64 = zext i32 %fp to i64
  %ftgp = getelementptr inbounds [32 x i64], [32 x i64] addrspace(3)* {tg_sym}, i64 0, i64 %fp64
  %rpva_l = load i64, i64 addrspace(3)* %ftgp, align 8
  %rqwb = shl nuw i64 %fq64, 3
  %rva = add i64 %rpva_l, %rqwb
  %rap = inttoptr i64 %rva to i64 addrspace(1)*
  %rw = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %rap) #9
{ru_ir}
{comb_ir}
  br label %pf_l
pf_l:
  %fp_n = add nuw i32 %fp, 1
  br label %pf_h
pf_x:
  %eb = shl nuw i64 %lqw, {1 if is_f32 else 2}
{stores_ir}
  br label %fl_l
fl_l:
  %it_n = add nuw i32 %it, 1
  br label %fl_h
fl_x:
  ret void
}}
"""
    sp_fold = AirKernelSpec(fold_name, "air_dyn", 32, f_args)
    mb = AirModuleBuilder(resolved, module_name=f"mesh0_direct_xfer_{tag}")
    mb._register(sp_kick, ir_kick)
    mb._register(sp_fold, ir_fold)
    return compile_air_metallib(mb.build_ir(), resolved, validate=validate), (kick_name, fold_name)


__all__ = [
    "DirectRingCrossing",
    "LiveMeshDmaCaps",
    "Mesh0DirectRingSession",
    "compile_mesh0_direct_transfer_metallib",
]
