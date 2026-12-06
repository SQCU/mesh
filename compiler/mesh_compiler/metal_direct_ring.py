# SPDX-License-Identifier: Apache-2.0
"""Waitless GPU-Initiated `/mesh0` AOT Static-Schedule Direct-NHI Transport Runtime (SPEC-09).

Primary path (1-hop Direct-NHI peers with `MESH_CABLE_AOT_NHI`):
- Dedicated AOT NHI channel (`HopID 16/17`) per canonical cable sorted by 64-bit `wire_id`.
- Fixed AOT `/mesh0` `tx_buf[g]` and `rx_buf[g][peer]` buffers bound directly as Metal buffers.
- Zero `DESC` packets, zero dynamic RX `mesh_page_alloc_run`, zero `W[land_idx]`, zero `EXTENT_VA`
  chasing, zero CPU RX hop in the critical path (GPU polls DMA-written 64 B epoch trailer in SLC).
- Zero runtime cost-model re-solvers: strip counts follow deterministic AOT structural rules.

Fallback path (non-NHI `ibv` / multi-hop relayed peers):
- Switches cleanly over `mesh-flow` `direct_rings` / `W[land_idx]` without breaking reachability.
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
_AOT_TRAILER_BYTES = 64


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


class _MeshAotTxOp(ctypes.Structure):
    _fields_ = (
        ("src_page", ctypes.c_uint32),
        ("n_pages", ctypes.c_uint32),
        ("tail_page", ctypes.c_uint32),
        ("tail_off", ctypes.c_uint32),
    )


class _MeshAotRxOp(ctypes.Structure):
    _fields_ = (
        ("dst_page", ctypes.c_uint32),
        ("n_pages", ctypes.c_uint32),
        ("tail_page", ctypes.c_uint32),
        ("tail_off", ctypes.c_uint32),
    )


class _MeshAotRingInfo(ctypes.Structure):
    _fields_ = (
        ("num_slots", ctypes.c_uint32),
        ("num_ports", ctypes.c_uint32),
        ("base_ptr", ctypes.c_void_p),
        ("map_bytes", ctypes.c_size_t),
        ("port_kick_u64_off", ctypes.c_uint32 * _MESH_PORTS),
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
    is_aot_nhi: bool = False


@dataclass
class _GenStripPlan:
    # AOT mode: (port_idx, tx_op_idx); legacy mode: (port_idx_or_neg1, desc_head_page)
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
    is_aot_nhi: bool
    tx_bufs: tuple[Any, ...]
    pub_cfg_bufs: tuple[Any, ...]
    pub_done_bufs: tuple[Any, ...]
    await_cfg_bufs: tuple[Any, ...]
    strip_plans: tuple[tuple[_GenStripPlan, ...], ...]
    # AOT static-destination fields (zero W[land_idx], zero EXTENT_VA, zero DESC)
    rx_bufs: tuple[tuple[Any, ...], ...] = ()
    tx_trailer_bufs: tuple[Any, ...] = ()
    rx_trailer_bufs: tuple[Any, ...] = ()
    page_slot_buf: Any = None
    slots_per_peer: int = 1
    # Legacy switched-fallback fields (ibv / multi-hop only)
    land_idx_bufs: tuple[Any, ...] = ()
    local_land_indices: tuple[tuple[int, ...], ...] = ()
    desc_pages_per_gen: tuple[tuple[int, ...], ...] = ()
    pinned_src_per_gen: tuple[tuple[int, ...], ...] = ()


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
    if hasattr(lib, "mesh_aot_query_peer_ports"):
        lib.mesh_aot_query_peer_ports.argtypes = [ctx_ptr_ty, u32, ctypes.POINTER(u32), ctypes.POINTER(u64), u32]
        lib.mesh_aot_query_peer_ports.restype = ci
        lib.mesh_aot_acquire_ports.argtypes = [ctx_ptr_ty, ctypes.POINTER(u32), u32, ctypes.POINTER(_MeshAotRingInfo)]
        lib.mesh_aot_acquire_ports.restype = ci
        lib.mesh_aot_unbind_ports.argtypes = [ctx_ptr_ty, ctypes.POINTER(u32), u32, ctypes.POINTER(u32)]
        lib.mesh_aot_unbind_ports.restype = ci
        lib.mesh_aot_flush_ports.argtypes = [ctx_ptr_ty, ctypes.POINTER(u32), ctypes.POINTER(u32), u32]
        lib.mesh_aot_flush_ports.restype = ci
        lib.mesh_aot_arm_port.argtypes = [
            ctx_ptr_ty, u32, ctypes.POINTER(_MeshAotTxOp), u32, ctypes.POINTER(_MeshAotRxOp), u32,
        ]
        lib.mesh_aot_arm_port.restype = ci
        lib.mesh_aot_release_ports.argtypes = [ctx_ptr_ty, ctypes.POINTER(u32), u32]
        lib.mesh_aot_release_ports.restype = None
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


def _aot_strip_count(
    pages_per_frame: int,
    grid_x: int,
    *,
    can_strip: bool,
    n_cables: int,
    gen_slots: int,
    total_crossings: int,
    n_peers: int,
    ring_slots: int,
    max_row_strips: int,
    forced_strips: int | None = None,
) -> int:
    """Deterministic AOT structural strip count (SPEC-09: zero runtime cost-model re-solvers)."""
    ppf = max(1, int(pages_per_frame))
    gx = max(1, int(grid_x))
    if not can_strip or ppf < 16 or gx < 2:
        return 1
    max_s = min(int(max_row_strips), gx)
    ring_cap = max(1, (int(ring_slots) - 1) // (2 * max(1, int(gen_slots)) * max(1, int(total_crossings)) * max(1, int(n_peers))))
    min_pages_per_strip = max(8, 4 * max(1, int(n_cables)))
    valid: list[int] = [1]
    for s in range(2, max_s + 1):
        if s > ring_cap:
            break
        if (gx % s) == 0 and (ppf % s) == 0 and (ppf // s) >= min_pages_per_strip:
            valid.append(s)
    if forced_strips is not None:
        fs = int(forced_strips)
        if fs in valid:
            return fs
        return max((s for s in valid if s <= fs), default=1)
    return valid[-1]


def _partition_strip_pages(pg0: int, pg1: int, n_cables: int, crossing_id: int) -> list[tuple[int, int, int]]:
    """Partition [pg0, pg1) into contiguous (cable_idx, start_pg, n_pages) slices."""
    n = pg1 - pg0
    if n <= 0:
        return []
    if n_cables <= 1 or n <= 4:
        return [(crossing_id % max(1, n_cables), pg0, n)]
    k = min(n_cables, n)
    base, rem = divmod(n, k)
    out: list[tuple[int, int, int]] = []
    cur = pg0
    for c in range(k):
        cnt = base + (1 if c < rem else 0)
        out.append((c, cur, cnt))
        cur += cnt
    return out


class Mesh0DirectRingSession:
    """Zero-copy `/mesh0` AOT Static-Schedule Direct-NHI session (with switched fallback for ibv)."""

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
        self._aot_acquired = False
        self._aot_armed = False
        self.aot_nhi = False
        self._port_prod = [0] * _MESH_PORTS
        self._gpu_prod = 0
        self.crossings: list[DirectRingCrossing] = []
        self._nocopy_views: list[Any] = []
        self._peer_aot_ports: list[tuple[int, ...]] = []
        self._all_aot_ports: tuple[int, ...] = ()
        self._port_tx_ops: dict[int, list[_MeshAotTxOp]] = {}
        self._port_rx_ops_by_gen: dict[int, list[list[_MeshAotRxOp]]] = {}
        self._extents: Any = None
        self.extent_va_buf: Any = None
        self.extent_resources: tuple[Any, ...] = ()
        self.table_buf: Any = None
        self.table_bias: int = 0

        _bind_mesh0_ring_symbols(self._lib, ctypes.POINTER(type(self._ctx)))

        hdr = _MeshHdrPrefix.from_address(int(self._ctx.M))
        self.self_node = int(hdr.node)
        self.table_entries = int(hdr.entries)
        self.flat_pages = int(hdr.flat_pages)
        m_base = int(self._ctx.M)

        # 1. Open rendezvous coordinator across all world_size ranks so peer_nodes are known.
        cid = (comm_id or _derive_comm_id(self.world_size, graph_sig)).encode("utf-8")
        c_ptr = int(self._lib.mesh_coord_open(ctypes.byref(self._ctx), self.rank, self.world_size, cid, self.timeout_ms) or 0)
        if not c_ptr:
            self.close()
            raise RuntimeError(f"mesh_coord_open failed (rank={self.rank}, world_size={self.world_size}, comm={cid!r})")
        self._coord = c_ptr
        self.rank_nodes = tuple(int(self._lib.mesh_coord_node(self._coord, r)) for r in range(self.world_size))
        self.peer_ranks = tuple(r for r in range(self.world_size) if r != self.rank)
        self.peer_nodes = tuple(self.rank_nodes[r] for r in self.peer_ranks)

        # 2. Query live hardware DMA driver capabilities scoped to active peer_nodes.
        raw_caps = _MeshDmaCaps()
        if self.peer_nodes and hasattr(self._lib, "mesh_switch_query_dma_caps_for_peers"):
            pn_arr = (ctypes.c_uint32 * len(self.peer_nodes))(*(int(x) for x in self.peer_nodes))
            self._lib.mesh_switch_query_dma_caps_for_peers(
                ctypes.byref(self._ctx), pn_arr, len(self.peer_nodes),
                self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps),
            )
        else:
            self._lib.mesh_switch_query_dma_caps(ctypes.byref(self._ctx), self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps))

        # 3. Negotiate SPEC-09 AOT Static-Schedule Direct-NHI consensus across all ranks.
        local_aot_ok = 0
        cand_peer_ports: list[tuple[int, ...]] = []
        cand_all_ports: list[int] = []
        if self.peer_nodes and hasattr(self._lib, "mesh_aot_query_peer_ports"):
            ok = True
            seen_p: set[int] = set()
            for pn in self.peer_nodes:
                p_arr = (ctypes.c_uint32 * _MESH_PORTS)()
                w_arr = (ctypes.c_uint64 * _MESH_PORTS)()
                np_found = int(self._lib.mesh_aot_query_peer_ports(ctypes.byref(self._ctx), int(pn), p_arr, w_arr, _MESH_PORTS))
                if np_found <= 0:
                    ok = False
                    break
                p_tup = tuple(int(p_arr[i]) for i in range(np_found))
                cand_peer_ports.append(p_tup)
                for p in p_tup:
                    if p not in seen_p:
                        seen_p.add(p)
                        cand_all_ports.append(p)
            if ok and cand_all_ports:
                local_aot_ok = 1

        all_ok = self._allgather_u32([local_aot_ok])
        consensus_aot = all(v[0] == 1 for v in all_ok)
        if consensus_aot:
            ri = _MeshAotRingInfo()
            pa = (ctypes.c_uint32 * len(cand_all_ports))(*cand_all_ports)
            rc = int(self._lib.mesh_aot_acquire_ports(ctypes.byref(self._ctx), pa, len(cand_all_ports), ctypes.byref(ri)))
            acq_ok = self._allgather_u32([1 if rc == 0 else 0])
            if all(v[0] == 1 for v in acq_ok):
                self._aot_acquired = True
                self.aot_nhi = True
                self._peer_aot_ports = cand_peer_ports
                self._all_aot_ports = tuple(cand_all_ports)
                self.num_slots = int(ri.num_slots)
                self.num_ports = int(ri.num_ports)
                self.gpu_ring_u64_off = 0
                self.port_u64_off = tuple(int(ri.port_kick_u64_off[p]) for p in range(_MESH_PORTS))
                self.gpu_ring_buf, self.gpu_ring_bias = self._wrap_nocopy(int(ri.base_ptr), int(ri.map_bytes))
                for p in self._all_aot_ports:
                    self._port_tx_ops[p] = []
                    self._port_rx_ops_by_gen[p] = [[] for _ in range(self.gen_slots)]
            elif rc == 0:
                self._lib.mesh_aot_release_ports(ctypes.byref(self._ctx), pa, len(cand_all_ports))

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
            is_direct_nhi=float(raw_caps.doorbell_alpha_us) < 0.05 or self.aot_nhi,
            is_aot_nhi=self.aot_nhi,
        )

        # 4. Only acquire switched legacy rings / W[land_idx] / EXTENT_VA on non-AOT fallback (ibv / relay).
        if not self.aot_nhi:
            ri_leg = _MeshDirectRingInfo()
            rc = int(self._lib.mesh_direct_ring_acquire(ctypes.byref(self._ctx), ctypes.byref(ri_leg)))
            if rc != 0:
                self.close()
                raise RuntimeError(f"mesh_direct_ring_acquire failed rc={rc}")
            self._ring_acquired = True
            self.ring_id = int(ri_leg.ring_id)
            self.num_slots = int(ri_leg.num_slots)
            self.num_ports = int(ri_leg.num_ports)
            self.gpu_ring_u64_off = int(ri_leg.gpu_ring_u64_off)
            self.port_u64_off = tuple(int(ri_leg.port_u64_off[p]) for p in range(_MESH_PORTS))
            self.gpu_ring_buf, self.gpu_ring_bias = self._wrap_nocopy(int(ri_leg.base_ptr), int(ri_leg.map_bytes))
            self.table_buf, self.table_bias = self._wrap_nocopy(m_base + int(hdr.table_off), self.table_entries * 8)
            self._extents, self.extent_va_buf, self.extent_resources = self._device.ensure_mesh0_extents()

    def _wrap_nocopy(self, ptr: int, nbytes: int) -> tuple[Any, int]:
        aligned_ptr, bias, map_len = _align_nocopy_region(ptr, nbytes)
        buf = self._device.wrap_nocopy_view(aligned_ptr, map_len)
        self._nocopy_views.append(buf)
        return buf, bias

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

    def _drain_aot_ports(self) -> None:
        """Synchronized full-duplex hardware RX ring drain across all acquired AOT NHI ports (SPEC-09 Sec 6)."""
        if not self._aot_acquired or not self._all_aot_ports:
            return
        n_p = len(self._all_aot_ports)
        pa = (ctypes.c_uint32 * n_p)(*self._all_aot_ports)
        rx_armed_arr = (ctypes.c_uint32 * n_p)()
        rc = int(self._lib.mesh_aot_unbind_ports(ctypes.byref(self._ctx), pa, n_p, rx_armed_arr))
        if rc != 0:
            raise RuntimeError(f"mesh_aot_unbind_ports failed rc={rc}")
        # Exchange armed RX descriptor counts indexed by [target_rank * _MESH_PORTS + canonical_cable_idx].
        flat = [0] * (self.world_size * _MESH_PORTS)
        port_to_armed = {self._all_aot_ports[i]: int(rx_armed_arr[i]) for i in range(n_p)}
        for p_idx, pr in enumerate(self.peer_ranks):
            for c_idx, port in enumerate(self._peer_aot_ports[p_idx]):
                flat[pr * _MESH_PORTS + c_idx] = port_to_armed[port]
        all_flat = self._allgather_u32(flat)
        peer_armed = [0] * n_p
        port_pos = {p: i for i, p in enumerate(self._all_aot_ports)}
        for p_idx, pr in enumerate(self.peer_ranks):
            for c_idx, port in enumerate(self._peer_aot_ports[p_idx]):
                peer_armed[port_pos[port]] = int(all_flat[pr][self.rank * _MESH_PORTS + c_idx])
        if any(peer_armed) or any(int(rx_armed_arr[i]) for i in range(n_p)):
            p_arr = (ctypes.c_uint32 * n_p)(*peer_armed)
            rc = int(self._lib.mesh_aot_flush_ports(ctypes.byref(self._ctx), pa, p_arr, n_p))
            if rc != 0:
                raise RuntimeError(f"mesh_aot_flush_ports failed rc={rc}")
        self._aot_armed = False
        self.barrier()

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
        n_cables = min((len(ps) for ps in self._peer_aot_ports), default=1) if self.aot_nhi else 1
        strip_count = _aot_strip_count(
            ppf, grid_x,
            can_strip=can_strip,
            n_cables=n_cables,
            gen_slots=self.gen_slots,
            total_crossings=self.total_crossings,
            n_peers=n_peers,
            ring_slots=self.num_slots,
            max_row_strips=self.caps.max_row_strips,
            forced_strips=forced_strips,
        )
        row_tiles_per_strip = max(1, int(grid_x) // strip_count)
        expected_tgs_per_strip = row_tiles_per_strip * max(1, int(grid_y))
        pages_per_strip = ppf // strip_count
        cr_id = len(self.crossings)

        tx_bufs = tuple(self._device.alloc_buffer(ppf * _MESH_PAGE_BYTES) for _ in range(self.gen_slots))

        if self.aot_nhi:
            return self._register_crossing_aot(
                cr_id=cr_id, op_id=op_id, fused_producer_op_id=fused_producer_op_id,
                xfer_bytes=int(xfer_bytes), total_elems=int(total_elems),
                dtype_str=dtype_str, monoid_kind=monoid_kind,
                ppf=ppf, strip_count=strip_count, pages_per_strip=pages_per_strip,
                expected_tgs_per_strip=expected_tgs_per_strip, row_tiles_per_strip=row_tiles_per_strip,
                n_peers=n_peers, tx_bufs=tx_bufs,
            )

        return self._register_crossing_legacy(
            cr_id=cr_id, op_id=op_id, fused_producer_op_id=fused_producer_op_id,
            xfer_bytes=int(xfer_bytes), total_elems=int(total_elems),
            dtype_str=dtype_str, monoid_kind=monoid_kind,
            ppf=ppf, strip_count=strip_count, pages_per_strip=pages_per_strip,
            expected_tgs_per_strip=expected_tgs_per_strip, row_tiles_per_strip=row_tiles_per_strip,
            n_peers=n_peers, tx_bufs=tx_bufs,
        )

    def _register_crossing_aot(
        self,
        *,
        cr_id: int,
        op_id: str,
        fused_producer_op_id: str | None,
        xfer_bytes: int,
        total_elems: int,
        dtype_str: str,
        monoid_kind: str,
        ppf: int,
        strip_count: int,
        pages_per_strip: int,
        expected_tgs_per_strip: int,
        row_tiles_per_strip: int,
        n_peers: int,
        tx_bufs: tuple[Any, ...],
    ) -> DirectRingCrossing:
        # Allocate fixed /mesh0 RX landing buffers + 64B-strided epoch trailers (zero W[land_idx], zero DESC).
        rx_bufs: list[tuple[Any, ...]] = []
        tx_trailer_bufs: list[Any] = []
        rx_trailer_bufs: list[Any] = []
        pub_cfg_bufs: list[Any] = []
        pub_done_bufs: list[Any] = []
        await_cfg_bufs: list[Any] = []
        strip_plans_all: list[tuple[_GenStripPlan, ...]] = []

        # Build canonical per-strip cable partitions (identical across all peers with same cable count).
        max_cables = max(len(ps) for ps in self._peer_aot_ports)
        slots_per_peer = 0
        strip_slices_by_peer: list[list[list[tuple[int, int, int, int]]]] = [[] for _ in range(n_peers)]
        page_slot_map = [0] * ppf
        for p_idx in range(n_peers):
            nc = len(self._peer_aot_ports[p_idx])
            slot_cur = 0
            for s in range(strip_count):
                pg0 = s * pages_per_strip
                pg1 = ppf if (s == strip_count - 1) else (pg0 + pages_per_strip)
                slices = _partition_strip_pages(pg0, pg1, nc, cr_id)
                s_entries: list[tuple[int, int, int, int]] = []
                for cab_idx, spg, npg in slices:
                    s_entries.append((cab_idx, spg, npg, slot_cur))
                    if p_idx == 0:
                        for pg in range(spg, spg + npg):
                            page_slot_map[pg] = slot_cur
                    slot_cur += 1
                strip_slices_by_peer[p_idx].append(s_entries)
            if slot_cur > slots_per_peer:
                slots_per_peer = slot_cur

        # Verify uniform slot indexing across peers (true for homogeneous cliques; pad slot stride otherwise).
        total_rx_trailer_bytes = max(_MESH_PAGE_BYTES, ((n_peers * slots_per_peer * _AOT_TRAILER_BYTES + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES) * _MESH_PAGE_BYTES)
        page_slot_buf = self._device.alloc_buffer(max(256, ppf * 4))
        page_slot_buf.copy_from_bytes(struct.pack(f"<{ppf}I", *page_slot_map))

        for g in range(self.gen_slots):
            tx_p0 = tx_bufs[g].mesh0_base_page
            if tx_p0 is None:
                raise RuntimeError("AOT TX buffer is not /mesh0-backed")
            tx_tr = self._device.alloc_buffer(_MESH_PAGE_BYTES)
            tx_tr.copy_from_bytes(b"\x00" * 64)
            rx_tr = self._device.alloc_buffer(total_rx_trailer_bytes)
            rx_tr.copy_from_bytes(b"\x00" * total_rx_trailer_bytes)
            tx_tr_p0 = tx_tr.mesh0_base_page
            rx_tr_p0 = rx_tr.mesh0_base_page
            if tx_tr_p0 is None or rx_tr_p0 is None:
                raise RuntimeError("AOT trailer buffer is not /mesh0-backed")

            g_rx_peers = tuple(self._device.alloc_buffer(ppf * _MESH_PAGE_BYTES) for _ in range(n_peers))
            g_plans: list[_GenStripPlan] = []
            total_pushes = 0

            for s in range(strip_count):
                pushes: list[tuple[int, int]] = []
                for p_idx in range(n_peers):
                    rx_p0 = g_rx_peers[p_idx].mesh0_base_page
                    if rx_p0 is None:
                        raise RuntimeError("AOT RX buffer is not /mesh0-backed")
                    ports_p = self._peer_aot_ports[p_idx]
                    for cab_idx, spg, npg, slot_id in strip_slices_by_peer[p_idx][s]:
                        port = ports_p[cab_idx]
                        tx_list = self._port_tx_ops[port]
                        tx_op_idx = len(tx_list)
                        tx_list.append(_MeshAotTxOp(tx_p0 + spg, npg, tx_tr_p0, 0))
                        rx_byte_off = (p_idx * slots_per_peer + slot_id) * _AOT_TRAILER_BYTES
                        rx_tpg = rx_tr_p0 + (rx_byte_off // _MESH_PAGE_BYTES)
                        rx_toff = rx_byte_off % _MESH_PAGE_BYTES
                        self._port_rx_ops_by_gen[port][g].append(_MeshAotRxOp(rx_p0 + spg, npg, rx_tpg, rx_toff))
                        pushes.append((port, tx_op_idx))
                g_plans.append(_GenStripPlan(tuple(pushes)))
                total_pushes += len(pushes)

            rx_bufs.append(g_rx_peers)
            tx_trailer_bufs.append(tx_tr)
            rx_trailer_bufs.append(rx_tr)
            strip_plans_all.append(tuple(g_plans))
            cfg_u32s = 4 + 2 * strip_count + 3 * total_pushes
            pub_cfg_bufs.append(self._device.alloc_buffer(max(256, cfg_u32s * 4)))
            pub_done_bufs.append(self._device.alloc_buffer(max(256, strip_count * 64)))
            await_cfg_bufs.append(self._device.alloc_buffer(256))

        crossing = DirectRingCrossing(
            crossing_id=cr_id,
            op_id=op_id,
            fused_producer_op_id=fused_producer_op_id,
            xfer_bytes=xfer_bytes,
            total_elems=total_elems,
            dtype_str=dtype_str,
            monoid_kind=monoid_kind,
            pages_per_frame=ppf,
            strip_count=strip_count,
            expected_tgs_per_strip=expected_tgs_per_strip,
            row_tiles_per_strip=row_tiles_per_strip,
            n_peers=n_peers,
            is_aot_nhi=True,
            tx_bufs=tx_bufs,
            pub_cfg_bufs=tuple(pub_cfg_bufs),
            pub_done_bufs=tuple(pub_done_bufs),
            await_cfg_bufs=tuple(await_cfg_bufs),
            strip_plans=tuple(strip_plans_all),
            rx_bufs=tuple(rx_bufs),
            tx_trailer_bufs=tuple(tx_trailer_bufs),
            rx_trailer_bufs=tuple(rx_trailer_bufs),
            page_slot_buf=page_slot_buf,
            slots_per_peer=slots_per_peer,
        )
        self.crossings.append(crossing)
        return crossing

    def _register_crossing_legacy(
        self,
        *,
        cr_id: int,
        op_id: str,
        fused_producer_op_id: str | None,
        xfer_bytes: int,
        total_elems: int,
        dtype_str: str,
        monoid_kind: str,
        ppf: int,
        strip_count: int,
        pages_per_strip: int,
        expected_tgs_per_strip: int,
        row_tiles_per_strip: int,
        n_peers: int,
        tx_bufs: tuple[Any, ...],
    ) -> DirectRingCrossing:
        local_land: list[tuple[int, ...]] = []
        flat_local: list[int] = []
        for _g in range(self.gen_slots):
            idxs = self._alloc_table_indices(n_peers * ppf)
            local_land.append(idxs)
            flat_local.extend(idxs)
        all_land = self._allgather_u32(flat_local)

        def _remote_land_idx(dst_rank: int, src_rank: int, g: int, pg: int) -> int:
            dst_peers = [rr for rr in range(self.world_size) if rr != dst_rank]
            p_pos = dst_peers.index(src_rank)
            return all_land[dst_rank][g * (n_peers * ppf) + p_pos * ppf + pg]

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
                xfers_list: list[_MeshXfer] = []
                cur = pg0
                while cur + 8 <= pg1:
                    for pr, pn in zip(self.peer_ranks, self.peer_nodes):
                        for k in range(8):
                            pg = cur + k
                            rem_b = min(_MESH_PAGE_BYTES, max(0, xfer_bytes - pg * _MESH_PAGE_BYTES))
                            xfers_list.append(_MeshXfer(src_p0 + pg, rem_b or _MESH_PAGE_BYTES, pn, _remote_land_idx(pr, self.rank, g, pg)))
                    cur += 8
                while cur < pg1:
                    rem_b = min(_MESH_PAGE_BYTES, max(0, xfer_bytes - cur * _MESH_PAGE_BYTES))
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
            cfg_u32s = 4 + 2 * strip_count + 3 * total_pushes
            pub_cfg_bufs.append(self._device.alloc_buffer(max(256, cfg_u32s * 4)))
            pub_done_bufs.append(self._device.alloc_buffer(max(256, strip_count * 64)))
            li_buf = self._device.alloc_buffer(max(256, n_peers * ppf * 4))
            li_buf.copy_from_bytes(struct.pack(f"<{len(local_land[g])}I", *local_land[g]))
            land_idx_bufs.append(li_buf)
            await_cfg_bufs.append(self._device.alloc_buffer(256))

        crossing = DirectRingCrossing(
            crossing_id=cr_id,
            op_id=op_id,
            fused_producer_op_id=fused_producer_op_id,
            xfer_bytes=xfer_bytes,
            total_elems=total_elems,
            dtype_str=dtype_str,
            monoid_kind=monoid_kind,
            pages_per_frame=ppf,
            strip_count=strip_count,
            expected_tgs_per_strip=expected_tgs_per_strip,
            row_tiles_per_strip=row_tiles_per_strip,
            n_peers=n_peers,
            is_aot_nhi=False,
            tx_bufs=tx_bufs,
            pub_cfg_bufs=tuple(pub_cfg_bufs),
            pub_done_bufs=tuple(pub_done_bufs),
            await_cfg_bufs=tuple(await_cfg_bufs),
            strip_plans=tuple(strip_plans_all),
            land_idx_bufs=tuple(land_idx_bufs),
            local_land_indices=tuple(local_land),
            desc_pages_per_gen=tuple(desc_pages_per_gen),
            pinned_src_per_gen=tuple(pinned_src_per_gen),
        )
        self.crossings.append(crossing)
        return crossing

    def finalize(self) -> None:
        """Drain any prior AOT RX state, arm the compiled static TX/RX schedules, and barrier."""
        if self.aot_nhi and self._all_aot_ports:
            self._drain_aot_ports()
            for port in self._all_aot_ports:
                tx_ops = self._port_tx_ops[port]
                # Flatten cyclic RX ops strictly by generation order: [gen 0 all crossings, gen 1 ..., gen G-1].
                rx_ops: list[_MeshAotRxOp] = []
                for g in range(self.gen_slots):
                    rx_ops.extend(self._port_rx_ops_by_gen[port][g])
                tx_arr = (_MeshAotTxOp * max(1, len(tx_ops)))(*tx_ops) if tx_ops else None
                rx_arr = (_MeshAotRxOp * max(1, len(rx_ops)))(*rx_ops) if rx_ops else None
                rc = int(self._lib.mesh_aot_arm_port(
                    ctypes.byref(self._ctx), int(port), tx_arr, len(tx_ops), rx_arr, len(rx_ops),
                ))
                if rc != 0:
                    raise RuntimeError(f"mesh_aot_arm_port(port={port}, tx={len(tx_ops)}, rx={len(rx_ops)}) failed rc={rc}")
            self._aot_armed = True
        self.barrier()

    def barrier(self) -> None:
        if self._coord:
            rc = int(self._lib.mesh_coord_barrier(self._coord, self.timeout_ms))
            if rc != 0:
                raise RuntimeError(f"mesh_coord_barrier failed rc={rc}")

    def prepare_step(self, step_gen: int) -> int:
        """Advance ring slots & populate per-generation `pub_cfg`, `tx_trailer`, and `await_cfg`."""
        g_slot = int(step_gen) % self.gen_slots
        n_c = max(1, len(self.crossings))
        mask = self.num_slots - 1
        for cr in self.crossings:
            total_qwords = (cr.xfer_bytes + 7) // 8
            words: list[int] = [cr.strip_count, cr.expected_tgs_per_strip, cr.row_tiles_per_strip, total_qwords]
            hdr_len = 4 + 2 * cr.strip_count
            words.extend([0] * (2 * cr.strip_count))
            w_off = hdr_len
            if cr.is_aot_nhi:
                epoch64 = int(step_gen) * n_c + cr.crossing_id + 1
                cr.tx_trailer_bufs[g_slot].copy_from_bytes(struct.pack("<Q", epoch64))
                for s, sp in enumerate(cr.strip_plans[g_slot]):
                    words[4 + 2 * s] = w_off
                    words[5 + 2 * s] = len(sp.pushes)
                    for port_idx, tx_op_idx in sp.pushes:
                        sl = self._port_prod[port_idx] & mask
                        self._port_prod[port_idx] += 1
                        r_off = self.port_u64_off[port_idx] + sl
                        words.extend((r_off, tx_op_idx + 1, 0))
                        w_off += 3
                cr.pub_cfg_bufs[g_slot].copy_from_bytes(struct.pack(f"<{len(words)}I", *words))
                cr.await_cfg_bufs[g_slot].copy_from_bytes(
                    struct.pack(
                        "<5I",
                        epoch64 & 0xFFFFFFFF,
                        (epoch64 >> 32) & 0xFFFFFFFF,
                        cr.total_elems,
                        cr.n_peers,
                        cr.slots_per_peer,
                    )
                )
            else:
                wire_epoch = 0x8000 | ((int(step_gen) * n_c + cr.crossing_id) & 0x7FFF)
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
        if self._aot_acquired:
            try:
                if self._aot_armed and self._coord:
                    self.barrier()
                    self._drain_aot_ports()
            finally:
                pa = (ctypes.c_uint32 * len(self._all_aot_ports))(*self._all_aot_ports)
                self._lib.mesh_aot_release_ports(ctypes.byref(self._ctx), pa, len(self._all_aot_ports))
                self._aot_acquired = False
        if self._ring_acquired:
            p_arr = (ctypes.c_uint64 * _MESH_PORTS)(*(int(x) for x in self._port_prod))
            self._lib.mesh_direct_ring_release(ctypes.byref(self._ctx), self.ring_id, int(self._gpu_prod), p_arr, self.num_ports)
            self._ring_acquired = False
        for cr in self.crossings:
            if not cr.is_aot_nhi:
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
            for bgroup in (cr.tx_bufs, cr.pub_cfg_bufs, cr.pub_done_bufs, cr.land_idx_bufs, cr.await_cfg_bufs, cr.tx_trailer_bufs, cr.rx_trailer_bufs):
                for b in bgroup:
                    b.close()
            for rgrp in cr.rx_bufs:
                for b in rgrp:
                    b.close()
            if cr.page_slot_buf is not None:
                cr.page_slot_buf.close()
        self.crossings.clear()
        for v in self._nocopy_views:
            v.close()
        self._nocopy_views.clear()
        if self._coord:
            self._lib.mesh_coord_close(self._coord)
            self._coord = 0


def _emit_unpack_ir(w_var: str, pfx: str, is_f32: bool) -> tuple[str, tuple[str, ...]]:
    ls: list[str] = []
    vs: list[str] = []
    if is_f32:
        for k in (0, 1):
            sh = w_var if k == 0 else f"%{pfx}_s{k}"
            if k:
                ls.append(f"  {sh} = lshr i64 {w_var}, 32")
            ls.append(f"  %{pfx}_u{k} = trunc i64 {sh} to i32")
            ls.append(f"  %{pfx}_f{k} = bitcast i32 %{pfx}_u{k} to float")
            vs.append(f"%{pfx}_f{k}")
    else:
        for k in (0, 1, 2, 3):
            sh = w_var if k == 0 else f"%{pfx}_s{k}"
            if k:
                ls.append(f"  {sh} = lshr i64 {w_var}, {k * 16}")
            ls.append(f"  %{pfx}_u{k} = trunc i64 {sh} to i16")
            ls.append(f"  %{pfx}_b{k} = bitcast i16 %{pfx}_u{k} to bfloat")
            ls.append(f"  %{pfx}_f{k} = fpext bfloat %{pfx}_b{k} to float")
            vs.append(f"%{pfx}_f{k}")
    return "\n".join(ls), tuple(vs)


def _emit_comb_ir(a: str, b: str, dst: str, mk: str) -> str:
    if mk == "c0_sum":
        return f"  {dst} = fadd fast float {a}, {b}"
    if mk == "c0_max":
        return f"  {dst} = call fast float @air.fast_fmax.f32(float {a}, float {b}) #11"
    if mk == "c0_min":
        return f"  {dst}_lt = fcmp fast olt float {a}, {b}\n  {dst} = select i1 {dst}_lt, float {a}, float {b}"
    return f"  {dst} = fadd fast float {b}, 0.000000e+00"


def _emit_pack_store_ir(is_f32: bool, out_ty: str, *, coherent_out: bool = False) -> str:
    n_el = 2 if is_f32 else 4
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
            + (
                "  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %pw, i64 addrspace(1)* noundef align 8 %opw) #9\n"
                if coherent_out else "  store i64 %pw, i64 addrspace(1)* %opw, align 8\n"
            )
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
            + (
                "  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %pw, i64 addrspace(1)* noundef align 8 %opw) #9\n"
                if coherent_out else "  store i64 %pw, i64 addrspace(1)* %opw, align 8\n"
            )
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
            if coherent_out:
                st_op = (
                    f"  %op{k} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 {eidx}\n"
                    f"  %opi{k} = bitcast float addrspace(1)* %op{k} to i32 addrspace(1)*\n"
                    f"  %ovi{k} = bitcast float %pa{k} to i32\n"
                    f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %ovi{k}, i32 addrspace(1)* noundef align 4 %opi{k}) #9"
                )
            else:
                st_op = f"  %op{k} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 {eidx}\n  store float %pa{k}, float addrspace(1)* %op{k}, align 4"
        else:
            if coherent_out:
                st_op = (
                    f"  %ob{k} = fptrunc float %pa{k} to bfloat\n"
                    f"  %obi{k} = bitcast bfloat %ob{k} to i16\n"
                    f"  %op{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 {eidx}\n"
                    f"  %opi{k} = bitcast bfloat addrspace(1)* %op{k} to i16 addrspace(1)*\n"
                    f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %obi{k}, i16 addrspace(1)* noundef align 2 %opi{k}) #9"
                )
            else:
                st_op = f"  %ob{k} = fptrunc float %pa{k} to bfloat\n  %op{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 {eidx}\n  store bfloat %ob{k}, bfloat addrspace(1)* %op{k}, align 2"
        store_blocks.append(
            f"{eidx_def}  %eok{k} = icmp ult i64 {eidx}, %tel64\n"
            f"  br i1 %eok{k}, label %wo{k}_t, label %wo{k}_e\n"
            f"wo{k}_t:\n{st_op}\n  br label %wo{k}_e\nwo{k}_e:"
        )
    store_blocks.append("  br label %wo_done\nwo_done:")
    return "\n".join(store_blocks)


def compile_mesh0_aot_nhi_metallib(
    cap: AirCapability | None = None,
    *,
    dtype: str = "bf16",
    monoid_kind: str = "c0_sum",
    n_peers: int = 1,
    local_cached: bool = False,
    chain_pub: bool = False,
    validate: bool = True,
) -> tuple[bytes, tuple[str, str]]:
    """Compile zero-indirection SPEC-09 AOT NHI stage-kick + direct-buffer trailer-polling await-fold."""
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    is_f32 = str(dtype).strip().lower() in ("f32", "fp32", "float32")
    mk = str(monoid_kind).strip().lower()
    if mk not in ("c0_sum", "c0_max", "c0_min", "overwrite"):
        raise ValueError(f"Unsupported AOT NHI await-fold monoid_kind={monoid_kind!r}")
    np_int = max(1, int(n_peers))
    if np_int > 8:
        raise ValueError(f"compile_mesh0_aot_nhi_metallib supports up to 8 direct peer buffers, got {np_int}")
    out_ty = "float" if is_f32 else "bfloat"
    tag = f"aot_{'f32' if is_f32 else 'bf16'}_{mk}_p{np_int}{'_lc' if local_cached else ''}{'_cp' if chain_pub else ''}"
    kick_name = f"air_mesh0_aot_stage_kick_{tag}"
    fold_name = f"air_mesh0_aot_await_fold_{tag}"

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
{_emit_air_pub_epilogue_ir('%group', pfx='akpub')}  ret void
}}
"""
    sp_kick = AirKernelSpec(kick_name, "air_dyn", 32, k_args)

    # Direct-buffer AOT await-fold: ZERO W[land_idx], ZERO EXTENT_VA, ZERO inttoptr, ZERO CPU RX hop!
    local_in_kind = "buf_r" if local_cached else "buf_rw"
    local_in_param = "i64 addrspace(1)* nocapture noundef readonly %LOCAL_IN" if local_cached else "i64 addrspace(1)* noundef %LOCAL_IN"
    local_in_load = "  %lw = load i64, i64 addrspace(1)* %lp, align 8" if local_cached else "  %lw = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %lp) #9"
    out_kind = "buf_rw" if chain_pub else "buf_w"
    out_param = f"{out_ty} addrspace(1)* noundef %OUT" if chain_pub else f"{out_ty} addrspace(1)* nocapture noundef writeonly %OUT"

    f_args_list: list[tuple[str, str, str]] = [
        ("buf_rw", "i64", "RX_TRAILERS"),
        (local_in_kind, "i64", "LOCAL_IN"),
        (out_kind, out_ty, "OUT"),
        ("buf_r", "i32", "PAGE_SLOT"),
        ("buf_r", "i32", "CFG"),
    ]
    f_params: list[str] = [
        "i64 addrspace(1)* noundef %RX_TRAILERS",
        local_in_param,
        out_param,
        "i32 addrspace(1)* nocapture noundef readonly %PAGE_SLOT",
        "i32 addrspace(1)* nocapture noundef readonly %CFG",
    ]
    for p in range(np_int):
        f_args_list.append(("buf_rw", "i64", f"RX_DATA_{p}"))
        f_params.append(f"i64 addrspace(1)* noundef %RX_DATA_{p}")
    if chain_pub:
        f_args_list.extend([
            ("buf_rw", "i64", "pub_ring"),
            ("buf_rw", "i32", "pub_done"),
            ("buf_r", "i32", "pub_cfg"),
        ])
        f_params.extend([
            "i64 addrspace(1)* noundef %pub_ring",
            "i32 addrspace(1)* noundef %pub_done",
            "i32 addrspace(1)* nocapture noundef readonly %pub_cfg",
        ])
    f_args_list.extend([("tid", "", "tid"), ("group_u1", "", "group")])
    f_params.extend(["i32 noundef %tid", "i32 noundef %group"])

    n_el = 2 if is_f32 else 4
    lu_ir, lv = _emit_unpack_ir("%lw", "lv", is_f32)
    peer_fold_blocks: list[str] = []
    cur_vars = lv
    for p in range(np_int):
        ru_ir, rv = _emit_unpack_ir(f"%rw_{p}", f"rv{p}", is_f32)
        next_vars = tuple(f"%pa{k}" if p == np_int - 1 else f"%acc_{p}_{k}" for k in range(n_el))
        comb = "\n".join(_emit_comb_ir(cur_vars[k], rv[k], next_vars[k], mk) for k in range(n_el))
        peer_fold_blocks.append(
            f"  %rp_{p} = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_{p}, i64 %lqw\n"
            f"  %rw_{p} = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %rp_{p}) #9\n"
            f"{ru_ir}\n{comb}"
        )
        cur_vars = next_vars
    peers_ir = "\n".join(peer_fold_blocks)
    stores_ir = _emit_pack_store_ir(is_f32, out_ty, coherent_out=chain_pub)
    chain_ir = _emit_air_pub_epilogue_ir("%group", pfx="afpub") if chain_pub else ""

    ir_fold = f"""
define void @{fold_name}({", ".join(f_params)}) local_unnamed_addr #0 {{
entry:
  %c0p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 0
  %ep_lo = load i32, i32 addrspace(1)* %c0p, align 4
  %c1p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 1
  %ep_hi = load i32, i32 addrspace(1)* %c1p, align 4
  %c2p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 2
  %tot_el = load i32, i32 addrspace(1)* %c2p, align 4
  %c3p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 3
  %n_peers = load i32, i32 addrspace(1)* %c3p, align 4
  %c4p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 4
  %spp = load i32, i32 addrspace(1)* %c4p, align 4
  %eplo64 = zext i32 %ep_lo to i64
  %ephi64 = zext i32 %ep_hi to i64
  %ephish = shl nuw i64 %ephi64, 32
  %exp_ep = or i64 %eplo64, %ephish
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %aw_init, label %aw_sync
aw_init:
  %g64 = zext i32 %group to i64
  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %g64
  %sl_id = load i32, i32 addrspace(1)* %psp, align 4
  br label %aw_h
aw_h:
  %ap = phi i32 [ 0, %aw_init ], [ %ap_n, %aw_l ]
  %ap_ok = icmp ult i32 %ap, %n_peers
  br i1 %ap_ok, label %aw_b, label %aw_sync
aw_b:
  %pm = mul nuw i32 %ap, %spp
  %tslot = add nuw i32 %pm, %sl_id
  %ts64 = zext i32 %tslot to i64
  %tq64 = shl nuw i64 %ts64, 3
  %tp = getelementptr inbounds i64, i64 addrspace(1)* %RX_TRAILERS, i64 %tq64
  br label %spin_h
spin_h:
  %sp = phi i32 [ 0, %aw_b ], [ %sp_n, %spin_st ]
  %tv = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %tp) #9
  %hit = icmp eq i64 %tv, %exp_ep
  br i1 %hit, label %aw_l, label %spin_c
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
  br i1 %sp_more, label %spin_h, label %aw_l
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
  %fqin = or i32 %fi5, %tid
  %fq64 = zext i32 %fqin to i64
  %lqw = add nuw i64 %fpg_qw, %fq64
  %lp = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %lqw
{local_in_load}
{lu_ir}
{peers_ir}
  %eb = shl nuw i64 %lqw, {1 if is_f32 else 2}
{stores_ir}
  br label %fl_l
fl_l:
  %it_n = add nuw i32 %it, 1
  br label %fl_h
fl_x:
{chain_ir}  ret void
}}
"""
    sp_fold = AirKernelSpec(fold_name, "air_dyn", 32, tuple(f_args_list))
    mb = AirModuleBuilder(resolved, module_name=f"mesh0_aot_nhi_{tag}")
    mb._register(sp_kick, ir_kick)
    mb._register(sp_fold, ir_fold)
    return compile_air_metallib(mb.build_ir(), resolved, validate=validate), (kick_name, fold_name)


def compile_mesh0_direct_transfer_metallib(
    cap: AirCapability | None = None,
    *,
    dtype: str = "bf16",
    monoid_kind: str = "c0_sum",
    local_cached: bool = False,
    validate: bool = True,
) -> tuple[bytes, tuple[str, str]]:
    """Compile fallback `/mesh0` switched DIRECT_RING stage-kick + W[land_idx] await-fold (ibv / relay only)."""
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
    lu_ir, lv = _emit_unpack_ir("%lw", "lv", is_f32)
    ru_ir, rv = _emit_unpack_ir("%rw", "rv", is_f32)
    phis_pf = "\n".join(f"  %pa{k} = phi float [ {lv[k]}, %fl_b ], [ %cb{k}, %pf_l ]" for k in range(n_el))
    comb_ir = "\n".join(_emit_comb_ir(f"%pa{k}", rv[k], f"%cb{k}", mk) for k in range(n_el))
    stores_ir = _emit_pack_store_ir(is_f32, out_ty, coherent_out=False)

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


def build_transfer_bindings(
    session: Mesh0DirectRingSession,
    crossing: DirectRingCrossing,
    *,
    in_buf: Any,
    in_off: int,
    out_buf: Any,
    out_off: int,
    local_cached: bool,
    chain_pub: bool,
) -> tuple[tuple[tuple[tuple[int, Any, int], ...], ...], tuple[tuple[tuple[int, Any, int], ...], ...]]:
    """Build per-generation `(kick_gen, fold_gen)` buffer-binding tables for a compiled crossing."""
    kick_gen = tuple(
        (
            (0, in_buf, in_off),
            (1, crossing.tx_bufs[g], 0),
            (2, session.gpu_ring_buf, session.gpu_ring_bias),
            (3, crossing.pub_done_bufs[g], 0),
            (4, crossing.pub_cfg_bufs[g], 0),
        )
        for g in range(session.gen_slots)
    )
    if crossing.is_aot_nhi:
        fold_list: list[tuple[tuple[int, Any, int], ...]] = []
        for g in range(session.gen_slots):
            fb: list[tuple[int, Any, int]] = [
                (0, crossing.rx_trailer_bufs[g], 0),
                (1, in_buf, in_off) if local_cached else (1, crossing.tx_bufs[g], 0),
                (2, out_buf, out_off),
                (3, crossing.page_slot_buf, 0),
                (4, crossing.await_cfg_bufs[g], 0),
            ]
            for p_i in range(crossing.n_peers):
                fb.append((5 + p_i, crossing.rx_bufs[g][p_i], 0))
            if chain_pub:
                pb = 5 + crossing.n_peers
                fb.extend((
                    (pb, session.gpu_ring_buf, session.gpu_ring_bias),
                    (pb + 1, crossing.pub_done_bufs[g], 0),
                    (pb + 2, crossing.pub_cfg_bufs[g], 0),
                ))
            fold_list.append(tuple(fb))
        return kick_gen, tuple(fold_list)
    fold_gen = tuple(
        (
            (0, session.table_buf, session.table_bias),
            (1, session.extent_va_buf, 0),
            (2, in_buf, in_off) if local_cached else (2, crossing.tx_bufs[g], 0),
            (3, out_buf, out_off),
            (4, crossing.land_idx_bufs[g], 0),
            (5, crossing.await_cfg_bufs[g], 0),
        )
        for g in range(session.gen_slots)
    )
    return kick_gen, fold_gen


__all__ = [
    "DirectRingCrossing",
    "LiveMeshDmaCaps",
    "Mesh0DirectRingSession",
    "build_transfer_bindings",
    "compile_mesh0_aot_nhi_metallib",
    "compile_mesh0_direct_transfer_metallib",
]
