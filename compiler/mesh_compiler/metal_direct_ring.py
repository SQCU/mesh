# SPDX-License-Identifier: Apache-2.0
"""Singular AOT Static-Schedule Edge-DMA Runtime & AIR Lowerer (SPEC-09).

This is the ONLY compiled networking implementation in the codebase. It lowers ALL compiled
collectives (`allreduce`, `reducescatter`, `allgather`, `all_to_all`, `broadcast`, `p2p`)
across ALL world sizes (2..32 ranks), ALL topologies (1-hop direct + multi-hop relay), and
ALL transports (`direct-nhi` HopID 16/17 + `ibv` dedicated AOT UC QP) onto the singular
`mesh_aot_*` static TX/RX descriptor schedule:
- Zero `DESC` packets, zero dynamic RX `mesh_page_alloc_run`, zero `W[land_idx]`,
  zero `EXTENT_VA` page chasing, zero CPU RX hop in the critical path.
- Fixed `/mesh0` per-generation TX/RX landing buffers and 64 B-strided hardware-DMA epoch trailers.
- Canonical cable ordering by 64-bit `wire_id` so TX and RX descriptors match across parallel cables.
"""

from __future__ import annotations

from collections import deque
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
_MESH_PORTS = 8
_K_GEN_SLOTS = 4
_MAX_ROW_STRIPS = 16
_AOT_TRAILER_BYTES = 64
_AOT_NO_RELAY = 0xFFFF

_VALID_COLLECTIVES = frozenset({"allreduce", "reducescatter", "allgather", "all_to_all", "broadcast", "p2p"})
_REDUCE_COLLECTIVES = frozenset({"allreduce", "reducescatter"})
_GATHER_COLLECTIVES = frozenset({"allgather", "all_to_all"})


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


class _MeshAotTxOp(ctypes.Structure):
    _fields_ = (
        ("src_page", ctypes.c_uint32),
        ("n_pages", ctypes.c_uint16),
        ("tail_off", ctypes.c_uint16),
        ("tail_page", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    )


class _MeshAotRxOp(ctypes.Structure):
    _fields_ = (
        ("dst_page", ctypes.c_uint32),
        ("n_pages", ctypes.c_uint16),
        ("tail_off", ctypes.c_uint16),
        ("tail_page", ctypes.c_uint32),
        ("relay_port", ctypes.c_uint16),
        ("relay_tx_op", ctypes.c_uint16),
    )


assert ctypes.sizeof(_MeshAotTxOp) == 16
assert ctypes.sizeof(_MeshAotRxOp) == 16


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
    is_aot_nhi: bool = True


@dataclass
class _GenStripPlan:
    pushes: tuple[tuple[int, int], ...]  # (port_idx, tx_op_idx)


@dataclass
class DirectRingCrossing:
    crossing_id: int
    op_id: str
    collective_kind: str
    fused_producer_op_id: str | None
    in_bytes: int
    out_bytes: int
    xfer_bytes: int
    shard_bytes: int
    total_elems: int
    dtype_str: str
    monoid_kind: str
    await_mode: str  # "reduce" | "gather" | "copy_rx" | "copy_local"
    sharded_tx: bool
    has_tx: bool
    tx_pages: int
    rx_pages_per_peer: int
    pages_per_frame: int
    strip_count: int
    expected_tgs_per_strip: int
    row_tiles_per_strip: int
    n_peers: int  # number of active RX peers for this rank
    slots_per_peer: int
    tx_bufs: tuple[Any, ...]
    rx_bufs: tuple[tuple[Any, ...], ...]
    rx_peer_va_bufs: tuple[Any, ...]
    tx_trailer_bufs: tuple[Any, ...]
    rx_trailer_bufs: tuple[Any, ...]
    pub_cfg_bufs: tuple[Any, ...]
    pub_done_bufs: tuple[Any, ...]
    await_cfg_bufs: tuple[Any, ...]
    page_slot_buf: Any
    strip_plans: tuple[tuple[_GenStripPlan, ...], ...]
    relay_bufs: tuple[Any, ...] = ()
    is_aot_nhi: bool = True


def _bind_mesh0_aot_symbols(lib: ctypes.CDLL, ctx_ptr_ty: Any) -> None:
    vp, u32, u64, ci, cs = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int, ctypes.c_size_t
    lib.mesh_switch_query_dma_caps.argtypes = [ctx_ptr_ty, u32, u32, u32, u32, ctypes.POINTER(_MeshDmaCaps)]
    lib.mesh_switch_query_dma_caps.restype = None
    if hasattr(lib, "mesh_switch_query_dma_caps_for_peers"):
        lib.mesh_switch_query_dma_caps_for_peers.argtypes = [
            ctx_ptr_ty, ctypes.POINTER(u32), u32, u32, u32, u32, u32, ctypes.POINTER(_MeshDmaCaps),
        ]
        lib.mesh_switch_query_dma_caps_for_peers.restype = None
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
        if (gx % s) == 0 and (ppf % s) == 0 and (ppf // s) >= min_pages_per_strip and ((ppf // s) % 4) == 0:
            valid.append(s)
    if forced_strips is not None:
        fs = int(forced_strips)
        if fs in valid:
            return fs
        return max((s for s in valid if s <= fs), default=1)
    return valid[-1]


def _partition_strip_pages(pg0: int, pg1: int, n_cables: int, crossing_id: int) -> list[tuple[int, int, int]]:
    """Partition [pg0, pg1) into contiguous (cable_idx, start_pg, n_pages) slices.

    Preserves 4-page (16 KiB) alignment whenever n >= 4 so ibv 4-page WRs never cross
    a 1 GiB (262144-page) MR extent boundary on either TX or RX.
    """
    n = pg1 - pg0
    if n <= 0:
        return []
    nc = max(1, int(n_cables))
    if nc == 1 or n <= 4:
        return [(crossing_id % nc, pg0, n)]
    # Small power-of-two sub-block partition when every slice stays inside one 4-page (16 KiB) block
    if n < 4 * nc and (pg0 & 3) == 0 and (n % nc) == 0 and (4 % (n // nc)) == 0:
        step = n // nc
        return [(c, pg0 + c * step, step) for c in range(nc)]
    # 4-page (16 KiB) block-aligned slicing across up to nc cables
    n_blocks = (n + 3) // 4
    k = min(nc, n_blocks)
    base_b, rem_b = divmod(n_blocks, k)
    out: list[tuple[int, int, int]] = []
    cur = pg0
    for c in range(k):
        cnt = min(pg1 - cur, (base_b + (1 if c < rem_b else 0)) * 4)
        if cnt <= 0:
            break
        out.append((c, cur, cnt))
        cur += cnt
    return out


def _shortest_path(adj: Sequence[Sequence[int]], src: int, dst: int) -> tuple[int, ...]:
    """Deterministic BFS shortest rank path from src to dst over live AOT adjacency matrix."""
    if src == dst:
        return (src,)
    n = len(adj)
    prev = [-1] * n
    prev[src] = src
    q: deque[int] = deque([src])
    while q:
        u = q.popleft()
        for v in range(n):
            if v != u and adj[u][v] > 0 and prev[v] < 0:
                prev[v] = u
                if v == dst:
                    path: list[int] = [dst]
                    cur = dst
                    while cur != src:
                        cur = prev[cur]
                        path.append(cur)
                    path.reverse()
                    return tuple(path)
                q.append(v)
    raise RuntimeError(f"No AOT fabric path from rank {src} to rank {dst} (adj={adj})")


class Mesh0AotSession:
    """Singular zero-copy `/mesh0` AOT Static-Schedule Edge-DMA session (direct-nhi + ibv + relay)."""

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
            raise RuntimeError("Mesh0AotSession requires an attached /mesh0 MetalDevice")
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
        self._aot_acquired = False
        self._aot_armed = False
        self.aot_nhi = True
        self._port_prod = [0] * _MESH_PORTS
        self.crossings: list[DirectRingCrossing] = []
        self._nocopy_views: list[Any] = []
        self._rank_direct_ports: dict[int, tuple[int, ...]] = {}
        self._all_aot_ports: tuple[int, ...] = ()
        self._port_tx_ops_by_gen: dict[int, list[list[_MeshAotTxOp]]] = {}
        self._port_rx_ops_by_gen: dict[int, list[list[_MeshAotRxOp]]] = {}
        self._rx_resident_bufs: list[Any] = []
        self._rx_resident_cache: tuple[Any, int] | None = None

        _bind_mesh0_aot_symbols(self._lib, ctypes.POINTER(type(self._ctx)))

        hdr = _MeshHdrPrefix.from_address(int(self._ctx.M))
        self.self_node = int(hdr.node)
        self.flat_pages = int(hdr.flat_pages)

        # 1. Open rendezvous coordinator across all world_size ranks.
        cid = (comm_id or _derive_comm_id(self.world_size, graph_sig)).encode("utf-8")
        c_ptr = int(self._lib.mesh_coord_open(ctypes.byref(self._ctx), self.rank, self.world_size, cid, self.timeout_ms) or 0)
        if not c_ptr:
            self.close()
            raise RuntimeError(f"mesh_coord_open failed (rank={self.rank}, world_size={self.world_size}, comm={cid!r})")
        self._coord = c_ptr
        self.rank_nodes = tuple(int(self._lib.mesh_coord_node(self._coord, r)) for r in range(self.world_size))
        self.peer_ranks = tuple(r for r in range(self.world_size) if r != self.rank)
        self.peer_nodes = tuple(self.rank_nodes[r] for r in self.peer_ranks)

        # 2. Query live hardware DMA capabilities scoped to active peer_nodes.
        raw_caps = _MeshDmaCaps()
        if self.peer_nodes and hasattr(self._lib, "mesh_switch_query_dma_caps_for_peers"):
            pn_arr = (ctypes.c_uint32 * len(self.peer_nodes))(*(int(x) for x in self.peer_nodes))
            self._lib.mesh_switch_query_dma_caps_for_peers(
                ctypes.byref(self._ctx), pn_arr, len(self.peer_nodes),
                self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps),
            )
        else:
            self._lib.mesh_switch_query_dma_caps(ctypes.byref(self._ctx), self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps))

        # 3. Discover every direct AOT port (direct-nhi OR ibv) to every peer rank and build global topology.
        local_adj = [0] * self.world_size
        cand_all_ports: list[int] = []
        seen_p: set[int] = set()
        for r in range(self.world_size):
            if r == self.rank:
                continue
            p_arr = (ctypes.c_uint32 * _MESH_PORTS)()
            w_arr = (ctypes.c_uint64 * _MESH_PORTS)()
            np_found = int(self._lib.mesh_aot_query_peer_ports(ctypes.byref(self._ctx), int(self.rank_nodes[r]), p_arr, w_arr, _MESH_PORTS))
            if np_found > 0:
                p_tup = tuple(int(p_arr[i]) for i in range(np_found))
                self._rank_direct_ports[r] = p_tup
                local_adj[r] = np_found
                for p in p_tup:
                    if p not in seen_p:
                        seen_p.add(p)
                        cand_all_ports.append(p)

        self._adj: list[tuple[int, ...]] = self._allgather_u32(local_adj)
        # Validate every rank is reachable in the AOT graph.
        for s in range(self.world_size):
            for d in range(self.world_size):
                if s != d:
                    _shortest_path(self._adj, s, d)

        if not cand_all_ports:
            self.close()
            raise RuntimeError(
                f"Rank {self.rank} (node {self.self_node}) has 0 live MESH_CABLE_AOT ports to peers {self.peer_nodes}. "
                "Reload mesh-flow so every direct-nhi / ibv link exposes its AOT channel."
            )

        ri = _MeshAotRingInfo()
        pa = (ctypes.c_uint32 * len(cand_all_ports))(*cand_all_ports)
        rc = int(self._lib.mesh_aot_acquire_ports(ctypes.byref(self._ctx), pa, len(cand_all_ports), ctypes.byref(ri)))
        acq_ok = self._allgather_u32([1 if rc == 0 else 0])
        if not all(v[0] == 1 for v in acq_ok):
            if rc == 0:
                self._lib.mesh_aot_release_ports(ctypes.byref(self._ctx), pa, len(cand_all_ports))
            self.close()
            raise RuntimeError(f"mesh_aot_acquire_ports failed across ranks (local rc={rc}, all={acq_ok})")

        self._aot_acquired = True
        self._all_aot_ports = tuple(cand_all_ports)
        self.num_slots = int(ri.num_slots)
        self.num_ports = int(ri.num_ports)
        self.port_u64_off = tuple(int(ri.port_kick_u64_off[p]) for p in range(_MESH_PORTS))
        self.gpu_ring_buf, self.gpu_ring_bias = self._wrap_nocopy(int(ri.base_ptr), int(ri.map_bytes))
        for p in self._all_aot_ports:
            self._port_tx_ops_by_gen[p] = [[] for _ in range(self.gen_slots)]
            self._port_rx_ops_by_gen[p] = [[] for _ in range(self.gen_slots)]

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
            is_aot_nhi=True,
        )

    @property
    def rx_resident_resources(self) -> tuple[Any, int] | None:
        """Minimal Metal residency list for RX buffers (non-None ONLY when world_size >= 3 uses RX_PEER_VA)."""
        if not self._rx_resident_bufs:
            return None
        if self._rx_resident_cache is None:
            arr = (ctypes.c_void_p * len(self._rx_resident_bufs))(*(int(b.handle) for b in self._rx_resident_bufs))
            self._rx_resident_cache = (arr, len(self._rx_resident_bufs))
        return self._rx_resident_cache

    def _wrap_nocopy(self, ptr: int, nbytes: int) -> tuple[Any, int]:
        aligned_ptr, bias, map_len = _align_nocopy_region(ptr, nbytes)
        buf = self._device.wrap_nocopy_view(aligned_ptr, map_len)
        self._nocopy_views.append(buf)
        return buf, bias

    def _allgather_u32(self, local_vals: Sequence[int]) -> list[tuple[int, ...]]:
        n = len(local_vals)
        send_buf = (ctypes.c_uint32 * n)(*(int(v) for v in local_vals))
        recv_buf = (ctypes.c_uint32 * (self.world_size * n))()
        rc = int(self._lib.mesh_coord_allgather(self._coord, send_buf, recv_buf, n * 4, self.timeout_ms))
        if rc != 0:
            raise RuntimeError(f"mesh_coord_allgather failed rc={rc}")
        return [tuple(int(recv_buf[r * n + i]) for i in range(n)) for r in range(self.world_size)]

    def _drain_aot_ports(self) -> None:
        """Synchronized full-duplex hardware RX ring drain across all acquired AOT ports (SPEC-09 Sec 6)."""
        if not self._aot_acquired or not self._all_aot_ports:
            return
        n_p = len(self._all_aot_ports)
        pa = (ctypes.c_uint32 * n_p)(*self._all_aot_ports)
        rx_armed_arr = (ctypes.c_uint32 * n_p)()
        rc = int(self._lib.mesh_aot_unbind_ports(ctypes.byref(self._ctx), pa, n_p, rx_armed_arr))
        if rc != 0:
            raise RuntimeError(f"mesh_aot_unbind_ports failed rc={rc}")
        flat = [0] * (self.world_size * _MESH_PORTS)
        port_to_armed = {self._all_aot_ports[i]: int(rx_armed_arr[i]) for i in range(n_p)}
        for pr, ports_p in self._rank_direct_ports.items():
            for c_idx, port in enumerate(ports_p):
                flat[pr * _MESH_PORTS + c_idx] = port_to_armed[port]
        all_flat = self._allgather_u32(flat)
        peer_armed = [0] * n_p
        port_pos = {p: i for i, p in enumerate(self._all_aot_ports)}
        for pr, ports_p in self._rank_direct_ports.items():
            for c_idx, port in enumerate(ports_p):
                peer_armed[port_pos[port]] = int(all_flat[pr][self.rank * _MESH_PORTS + c_idx])
        if any(peer_armed) or any(int(rx_armed_arr[i]) for i in range(n_p)):
            p_arr = (ctypes.c_uint32 * n_p)(*peer_armed)
            rc = int(self._lib.mesh_aot_flush_ports(ctypes.byref(self._ctx), pa, p_arr, n_p))
            if rc != 0:
                raise RuntimeError(f"mesh_aot_flush_ports failed rc={rc}")
        self._aot_armed = False
        self.barrier()

    def _path_cables(self, path: tuple[int, ...]) -> int:
        return min(self._adj[path[i]][path[i + 1]] for i in range(len(path) - 1))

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
        collective_kind: str = "allreduce",
        in_bytes: int | None = None,
        out_bytes: int | None = None,
        root_rank: int = 0,
        src_rank: int = 0,
        dst_rank: int = 1,
        forced_strips: int | None = None,
    ) -> DirectRingCrossing:
        ck = str(collective_kind).strip().lower()
        if ck not in _VALID_COLLECTIVES:
            raise ValueError(f"Unsupported collective_kind={collective_kind!r}")
        w = self.world_size
        in_b = int(in_bytes) if in_bytes is not None else int(xfer_bytes)
        out_b = int(out_bytes) if out_bytes is not None else int(xfer_bytes)

        # Determine canonical per-transfer shard geometry and global (src, dst) flow pairs.
        if ck == "allreduce":
            shard_bytes = min(in_b, out_b)
            shard_pages = max(1, (shard_bytes + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)
            tx_pages = shard_pages
            sharded_tx = False
            flows = [(s, d, 0) for s in range(w) for d in range(w) if s != d]
            await_mode = "reduce"
            rx_src_ranks = [s for s in range(w) if s != self.rank]
        elif ck == "reducescatter":
            shard_bytes = out_b
            if in_b < w * shard_bytes:
                shard_bytes = in_b // w
            shard_pages = max(1, (shard_bytes + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)
            tx_pages = w * shard_pages
            sharded_tx = (shard_bytes % _MESH_PAGE_BYTES) != 0
            flows = [(s, d, d * shard_pages) for s in range(w) for d in range(w) if s != d]
            await_mode = "reduce"
            rx_src_ranks = [s for s in range(w) if s != self.rank]
        elif ck == "allgather":
            shard_bytes = in_b
            if out_b < w * shard_bytes:
                shard_bytes = out_b // w
            shard_pages = max(1, (shard_bytes + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)
            tx_pages = shard_pages
            sharded_tx = False
            flows = [(s, d, 0) for s in range(w) for d in range(w) if s != d]
            await_mode = "gather"
            rx_src_ranks = [s for s in range(w) if s != self.rank]
        elif ck == "all_to_all":
            shard_bytes = min(in_b, out_b) // w
            shard_pages = max(1, (shard_bytes + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)
            tx_pages = w * shard_pages
            sharded_tx = (shard_bytes % _MESH_PAGE_BYTES) != 0
            flows = [(s, d, d * shard_pages) for s in range(w) for d in range(w) if s != d]
            await_mode = "gather"
            rx_src_ranks = [s for s in range(w) if s != self.rank]
        elif ck == "broadcast":
            rr = int(root_rank) % w
            shard_bytes = min(in_b, out_b)
            shard_pages = max(1, (shard_bytes + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)
            tx_pages = shard_pages
            sharded_tx = False
            flows = [(rr, d, 0) for d in range(w) if d != rr]
            await_mode = "copy_local" if self.rank == rr else "copy_rx"
            rx_src_ranks = [] if self.rank == rr else [rr]
        else:  # p2p
            sr = int(src_rank) % w
            dr = int(dst_rank) % w
            shard_bytes = min(in_b, out_b)
            shard_pages = max(1, (shard_bytes + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)
            tx_pages = shard_pages
            sharded_tx = False
            flows = [] if sr == dr else [(sr, dr, 0)]
            await_mode = "copy_rx" if (self.rank == dr and sr != dr) else "copy_local"
            rx_src_ranks = [sr] if (self.rank == dr and sr != dr) else []

        # Strip count (strip pipelining applies to 1-hop allreduce/broadcast/p2p with fused producer).
        eff_can_strip = can_strip and (fused_producer_op_id is not None) and (ck in ("allreduce", "broadcast", "p2p"))
        min_flow_cables = min((self._path_cables(_shortest_path(self._adj, s, d)) for s, d, _ in flows), default=1)
        eff_grid_x = int(grid_x) if fused_producer_op_id is not None else tx_pages
        eff_grid_y = int(grid_y) if fused_producer_op_id is not None else 1
        strip_count = _aot_strip_count(
            shard_pages, eff_grid_x,
            can_strip=eff_can_strip,
            n_cables=min_flow_cables,
            gen_slots=self.gen_slots,
            total_crossings=self.total_crossings,
            n_peers=max(1, len(rx_src_ranks)),
            ring_slots=self.num_slots,
            max_row_strips=self.caps.max_row_strips,
            forced_strips=forced_strips,
        )
        row_tiles_per_strip = max(1, eff_grid_x // strip_count)
        expected_tgs_per_strip = row_tiles_per_strip * max(1, eff_grid_y)
        pages_per_strip = shard_pages // strip_count
        cr_id = len(self.crossings)

        has_tx = any(s == self.rank for s, _d, _so in flows)
        n_rx_peers = len(rx_src_ranks)
        rx_rank_to_slot = {sr: idx for idx, sr in enumerate(rx_src_ranks)}

        # Compute deterministic per-flow cable partitions so sender, relay, and receiver agree identically.
        # 2D page_slot_map[p_idx * shard_pages + pg] supports arbitrary heterogeneous cable counts per peer.
        flow_plans: list[tuple[int, int, int, tuple[int, ...], list[list[tuple[int, int, int, int]]]]] = []
        slots_per_peer = 1
        page_slot_map = [0] * (max(1, n_rx_peers) * shard_pages)
        for s_r, d_r, src_pg_base in flows:
            path = _shortest_path(self._adj, s_r, d_r)
            nc = self._path_cables(path)
            slot_cur = 0
            per_strip: list[list[tuple[int, int, int, int]]] = []
            for st in range(strip_count):
                pg0 = st * pages_per_strip
                pg1 = shard_pages if (st == strip_count - 1) else (pg0 + pages_per_strip)
                slices = _partition_strip_pages(pg0, pg1, nc, cr_id)
                s_ent: list[tuple[int, int, int, int]] = []
                for cab_idx, spg, npg in slices:
                    s_ent.append((cab_idx, spg, npg, slot_cur))
                    if d_r == self.rank:
                        p_slot = rx_rank_to_slot[s_r]
                        for pg in range(spg, spg + npg):
                            page_slot_map[p_slot * shard_pages + pg] = slot_cur
                    slot_cur += 1
                per_strip.append(s_ent)
            if d_r == self.rank and slot_cur > slots_per_peer:
                slots_per_peer = slot_cur
            flow_plans.append((s_r, d_r, src_pg_base, path, per_strip))

        page_slot_buf = self._device.alloc_buffer(max(256, len(page_slot_map) * 4))
        page_slot_buf.copy_from_bytes(struct.pack(f"<{len(page_slot_map)}I", *page_slot_map))

        tx_bufs = tuple(self._device.alloc_buffer(tx_pages * _MESH_PAGE_BYTES) for _ in range(self.gen_slots))
        total_rx_trailer_bytes = max(
            _MESH_PAGE_BYTES,
            ((max(1, n_rx_peers) * slots_per_peer * _AOT_TRAILER_BYTES + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES) * _MESH_PAGE_BYTES,
        )

        rx_bufs: list[tuple[Any, ...]] = []
        rx_peer_va_bufs: list[Any] = []
        tx_trailer_bufs: list[Any] = []
        rx_trailer_bufs: list[Any] = []
        pub_cfg_bufs: list[Any] = []
        pub_done_bufs: list[Any] = []
        await_cfg_bufs: list[Any] = []
        strip_plans_all: list[tuple[_GenStripPlan, ...]] = []
        relay_bufs_all: list[Any] = []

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

            g_rx_peers = tuple(self._device.alloc_buffer(shard_pages * _MESH_PAGE_BYTES) for _ in range(n_rx_peers))
            if n_rx_peers >= 2:
                va_buf = self._device.alloc_buffer(max(256, n_rx_peers * 8))
                va_buf.copy_from_bytes(struct.pack(f"<{n_rx_peers}Q", *(int(b.gpu_address) for b in g_rx_peers)))
                rx_peer_va_bufs.append(va_buf)
                self._rx_resident_bufs.extend(g_rx_peers)
                self._rx_resident_cache = None

            strip_pushes: list[list[tuple[int, int]]] = [[] for _ in range(strip_count)]
            # Pass 1 (TX on outgoing edge u -> v): sorted canonically by (hop_pos=pos_of_u, s_r, d_r, st, cab_idx).
            tx_events: list[tuple[int, int, int, int, int, int, int, int, tuple[int, ...], bool]] = []
            rx_events: list[tuple[int, int, int, int, int, int, int, int, tuple[int, ...], bool]] = []
            for s_r, d_r, src_pg_base, path, per_strip in flow_plans:
                if self.rank not in path:
                    continue
                pos = path.index(self.rank)
                is_src = (pos == 0)
                is_dst = (pos == len(path) - 1)
                is_relay = (not is_src and not is_dst)
                for st in range(strip_count):
                    for cab_idx, spg, npg, slot_id in per_strip[st]:
                        if is_src or is_relay:
                            tx_events.append((pos, s_r, d_r, st, cab_idx, src_pg_base, spg, npg, path, is_relay))
                        if is_dst or is_relay:
                            rx_events.append((pos - 1, s_r, d_r, st, cab_idx, slot_id, spg, npg, path, is_relay))
            tx_events.sort(key=lambda e: (e[0], e[1], e[2], e[3], e[4]))
            rx_events.sort(key=lambda e: (e[0], e[1], e[2], e[3], e[4]))

            relay_stg: dict[tuple[int, int, int, int], tuple[int, int, int, int, int]] = {}
            for pos, s_r, d_r, st, cab_idx, src_pg_base, spg, npg, path, is_relay in tx_events:
                nxt = path[pos + 1]
                out_port = self._rank_direct_ports[nxt][cab_idx]
                tx_list = self._port_tx_ops_by_gen[out_port][g]
                local_tx_idx = len(tx_list)
                if not is_relay:
                    tx_list.append(_MeshAotTxOp(tx_p0 + src_pg_base + spg, npg, 0, tx_tr_p0, 0))
                    strip_pushes[st].append((out_port, local_tx_idx))
                else:
                    stg_buf = self._device.alloc_buffer((npg + 1) * _MESH_PAGE_BYTES)
                    relay_bufs_all.append(stg_buf)
                    stg_p0 = stg_buf.mesh0_base_page
                    if stg_p0 is None:
                        raise RuntimeError("AOT relay buffer is not /mesh0-backed")
                    stg_tpg = stg_p0 + npg
                    tx_list.append(_MeshAotTxOp(stg_p0, npg, 0, stg_tpg, 0))
                    relay_stg[(s_r, d_r, st, cab_idx)] = (stg_p0, npg, stg_tpg, out_port, local_tx_idx)

            # Pass 2 (RX on incoming edge u -> v): sorted by (pos_of_v - 1 == pos_of_u, s_r, d_r, st, cab_idx).
            for in_hop, s_r, d_r, st, cab_idx, slot_id, spg, npg, path, is_relay in rx_events:
                prv = path[in_hop]
                in_port = self._rank_direct_ports[prv][cab_idx]
                if not is_relay:
                    p_idx = rx_rank_to_slot[s_r]
                    rx_p0 = g_rx_peers[p_idx].mesh0_base_page
                    if rx_p0 is None:
                        raise RuntimeError("AOT RX buffer is not /mesh0-backed")
                    rx_byte_off = (p_idx * slots_per_peer + slot_id) * _AOT_TRAILER_BYTES
                    rx_tpg = rx_tr_p0 + (rx_byte_off // _MESH_PAGE_BYTES)
                    rx_toff = rx_byte_off % _MESH_PAGE_BYTES
                    self._port_rx_ops_by_gen[in_port][g].append(
                        _MeshAotRxOp(rx_p0 + spg, npg, rx_toff, rx_tpg, _AOT_NO_RELAY, 0)
                    )
                else:
                    stg_p0, r_npg, stg_tpg, out_port, local_tx_idx = relay_stg[(s_r, d_r, st, cab_idx)]
                    self._port_rx_ops_by_gen[in_port][g].append(
                        _MeshAotRxOp(stg_p0, r_npg, 0, stg_tpg, out_port, local_tx_idx)
                    )

            g_plans = tuple(_GenStripPlan(tuple(ps)) for ps in strip_pushes)
            total_pushes = sum(len(sp.pushes) for sp in g_plans)
            rx_bufs.append(g_rx_peers)
            tx_trailer_bufs.append(tx_tr)
            rx_trailer_bufs.append(rx_tr)
            strip_plans_all.append(g_plans)
            cfg_u32s = 6 + 2 * strip_count + 3 * total_pushes
            pub_cfg_bufs.append(self._device.alloc_buffer(max(256, cfg_u32s * 4)))
            pub_done_bufs.append(self._device.alloc_buffer(max(256, strip_count * 64)))
            await_cfg_bufs.append(self._device.alloc_buffer(256))

        crossing = DirectRingCrossing(
            crossing_id=cr_id,
            op_id=op_id,
            collective_kind=ck,
            fused_producer_op_id=fused_producer_op_id,
            in_bytes=in_b,
            out_bytes=out_b,
            xfer_bytes=shard_bytes,
            shard_bytes=shard_bytes,
            total_elems=int(total_elems),
            dtype_str=dtype_str,
            monoid_kind=monoid_kind,
            await_mode=await_mode,
            sharded_tx=sharded_tx,
            has_tx=has_tx,
            tx_pages=tx_pages,
            rx_pages_per_peer=shard_pages,
            pages_per_frame=shard_pages,
            strip_count=strip_count,
            expected_tgs_per_strip=expected_tgs_per_strip,
            row_tiles_per_strip=row_tiles_per_strip,
            n_peers=n_rx_peers,
            slots_per_peer=slots_per_peer,
            tx_bufs=tx_bufs,
            rx_bufs=tuple(rx_bufs),
            rx_peer_va_bufs=tuple(rx_peer_va_bufs),
            tx_trailer_bufs=tuple(tx_trailer_bufs),
            rx_trailer_bufs=tuple(rx_trailer_bufs),
            pub_cfg_bufs=tuple(pub_cfg_bufs),
            pub_done_bufs=tuple(pub_done_bufs),
            await_cfg_bufs=tuple(await_cfg_bufs),
            page_slot_buf=page_slot_buf,
            strip_plans=tuple(strip_plans_all),
            relay_bufs=tuple(relay_bufs_all),
        )
        self.crossings.append(crossing)
        return crossing

    def finalize(self) -> None:
        """Flatten per-generation TX/RX schedules 1-to-1, drain prior RX state, arm, and barrier."""
        if self._all_aot_ports:
            # Compute per-(port, gen) flat TX op base offsets so tx_ops[k] == peer.rx_ops[k] across all crossings & gens.
            tx_gen_base: dict[int, list[int]] = {}
            flat_tx: dict[int, list[_MeshAotTxOp]] = {}
            for port in self._all_aot_ports:
                bases: list[int] = []
                f_tx: list[_MeshAotTxOp] = []
                for g in range(self.gen_slots):
                    bases.append(len(f_tx))
                    f_tx.extend(self._port_tx_ops_by_gen[port][g])
                tx_gen_base[port] = bases
                flat_tx[port] = f_tx
            # Remap local crossing GPU pushes from (port, local_idx) to (port, flat_tx_idx).
            for cr in self.crossings:
                new_plans: list[tuple[_GenStripPlan, ...]] = []
                for g, g_strips in enumerate(cr.strip_plans):
                    new_plans.append(
                        tuple(
                            _GenStripPlan(tuple((p, tx_gen_base[p][g] + l_idx) for p, l_idx in sp.pushes))
                            for sp in g_strips
                        )
                    )
                cr.strip_plans = tuple(new_plans)
            self._drain_aot_ports()
            for port in self._all_aot_ports:
                tx_ops = flat_tx[port]
                rx_ops: list[_MeshAotRxOp] = []
                for g in range(self.gen_slots):
                    for rop in self._port_rx_ops_by_gen[port][g]:
                        if rop.relay_port < _MESH_PORTS:
                            rx_ops.append(
                                _MeshAotRxOp(
                                    rop.dst_page, rop.n_pages, rop.tail_off, rop.tail_page,
                                    rop.relay_port, tx_gen_base[rop.relay_port][g] + rop.relay_tx_op,
                                )
                            )
                        else:
                            rx_ops.append(rop)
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
        """Advance kick slots & populate per-generation `pub_cfg`, `tx_trailer`, and `await_cfg`."""
        g_slot = int(step_gen) % self.gen_slots
        n_c = max(1, len(self.crossings))
        mask = self.num_slots - 1
        for cr in self.crossings:
            epoch64 = int(step_gen) * n_c + cr.crossing_id + 1
            cr.tx_trailer_bufs[g_slot].copy_from_bytes(struct.pack("<Q", epoch64))
            total_qwords = (cr.in_bytes + 7) // 8
            # pub_cfg layout: [0]=n_strips, [1]=expected_tgs, [2]=row_tiles_per_strip, [3]=total_qwords,
            # [4..4+2*S-1]=(off,cnt) per strip, followed by 3-u32 push tuples; when sharded_tx, we pack
            # shard_pages and shard_bytes in await_cfg / extra tail or dedicated fields via stage_kick.
            # Keep [0..3] and [4..4+2*S-1] exact for _emit_air_pub_epilogue_ir!
            words: list[int] = [cr.strip_count, cr.expected_tgs_per_strip, cr.row_tiles_per_strip, total_qwords]
            hdr_len = 4 + 2 * cr.strip_count
            words.extend([0] * (2 * cr.strip_count))
            w_off = hdr_len
            for s, sp in enumerate(cr.strip_plans[g_slot]):
                words[4 + 2 * s] = w_off
                words[5 + 2 * s] = len(sp.pushes)
                for port_idx, tx_op_idx in sp.pushes:
                    sl = self._port_prod[port_idx] & mask
                    self._port_prod[port_idx] += 1
                    r_off = self.port_u64_off[port_idx] + sl
                    words.extend((r_off, tx_op_idx + 1, 0))
                    w_off += 3
            if cr.sharded_tx:
                words.extend((cr.pages_per_frame, cr.shard_bytes))
            cr.pub_cfg_bufs[g_slot].copy_from_bytes(struct.pack(f"<{len(words)}I", *words))
            cr.await_cfg_bufs[g_slot].copy_from_bytes(
                struct.pack(
                    "<8I",
                    epoch64 & 0xFFFFFFFF,
                    (epoch64 >> 32) & 0xFFFFFFFF,
                    cr.total_elems,
                    cr.n_peers,
                    cr.slots_per_peer,
                    cr.pages_per_frame,
                    cr.shard_bytes,
                    self.rank,
                )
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
        for cr in self.crossings:
            for bgroup in (
                cr.tx_bufs, cr.rx_peer_va_bufs, cr.tx_trailer_bufs, cr.rx_trailer_bufs,
                cr.pub_cfg_bufs, cr.pub_done_bufs, cr.await_cfg_bufs, cr.relay_bufs,
            ):
                for b in bgroup:
                    b.close()
            for rgrp in cr.rx_bufs:
                for b in rgrp:
                    b.close()
            if cr.page_slot_buf is not None:
                cr.page_slot_buf.close()
        self.crossings.clear()
        self._rx_resident_bufs.clear()
        self._rx_resident_cache = None
        for v in self._nocopy_views:
            v.close()
        self._nocopy_views.clear()
        if self._coord:
            self._lib.mesh_coord_close(self._coord)
            self._coord = 0


Mesh0DirectRingSession = Mesh0AotSession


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


def _emit_stage_kick_ir(kick_name: str, *, sharded_tx: bool) -> tuple[AirKernelSpec, str]:
    if not sharded_tx:
        k_args = (
            ("buf_r", "i64", "SRC"),
            ("buf_rw", "i64", "TX"),
            ("buf_rw", "i64", "pub_ring"),
            ("buf_rw", "i32", "pub_done"),
            ("buf_r", "i32", "pub_cfg"),
            ("tid", "", "tid"),
            ("group_u1", "", "group"),
        )
        ir = f"""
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
        return AirKernelSpec(kick_name, "air_dyn", 32, k_args), ir

    # Sharded stage_kick: scatters tightly-packed shards from SRC (stride = shard_bytes)
    # into page-aligned slots in TX (stride = shard_pages * 4096) before firing AOT kicks.
    k_args = (
        ("buf_r", "i16", "SRC"),
        ("buf_rw", "i16", "TX"),
        ("buf_rw", "i64", "pub_ring"),
        ("buf_rw", "i32", "pub_done"),
        ("buf_r", "i32", "pub_cfg"),
        ("buf_r", "i32", "await_cfg"),
        ("tid", "", "tid"),
        ("group_u1", "", "group"),
    )
    ir = f"""
define void @{kick_name}(i16 addrspace(1)* nocapture noundef readonly %SRC, i16 addrspace(1)* noundef %TX, i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* nocapture noundef readonly %pub_cfg, i32 addrspace(1)* nocapture noundef readonly %await_cfg, i32 noundef %tid, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %spp_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 5
  %sh_pg = load i32, i32 addrspace(1)* %spp_p, align 4
  %shb_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 6
  %sh_b = load i32, i32 addrspace(1)* %shb_p, align 4
  %sh_h = lshr i32 %sh_b, 1
  %sh_id = udiv i32 %group, %sh_pg
  %pg_in = urem i32 %group, %sh_pg
  %sh_id64 = zext i32 %sh_id to i64
  %sh_h64 = zext i32 %sh_h to i64
  %pg_in64 = zext i32 %pg_in to i64
  %src_sh_base = mul nuw i64 %sh_id64, %sh_h64
  %pg_in_h = shl nuw i64 %pg_in64, 11
  %g64 = zext i32 %group to i64
  %dst_pg_h = shl nuw i64 %g64, 11
  br label %st_h
st_h:
  %it = phi i32 [ 0, %entry ], [ %it_n, %st_l ]
  %it_ok = icmp ult i32 %it, 64
  br i1 %it_ok, label %st_b, label %st_x
st_b:
  %it5 = shl nuw i32 %it, 5
  %hin = or i32 %it5, %tid
  %h64 = zext i32 %hin to i64
  %off_in_sh = add nuw i64 %pg_in_h, %h64
  %hok = icmp ult i64 %off_in_sh, %sh_h64
  br i1 %hok, label %st_cp, label %st_l
st_cp:
  %sidx = add nuw i64 %src_sh_base, %off_in_sh
  %sp = getelementptr inbounds i16, i16 addrspace(1)* %SRC, i64 %sidx
  %sv = load i16, i16 addrspace(1)* %sp, align 2
  %didx = add nuw i64 %dst_pg_h, %h64
  %dp = getelementptr inbounds i16, i16 addrspace(1)* %TX, i64 %didx
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %sv, i16 addrspace(1)* noundef align 2 %dp) #9
  br label %st_l
st_l:
  %it_n = add nuw i32 %it, 1
  br label %st_h
st_x:
{_emit_air_pub_epilogue_ir('%group', pfx='akpub')}  ret void
}}
"""
    return AirKernelSpec(kick_name, "air_dyn", 32, k_args), ir


def compile_mesh0_aot_collective_metallib(
    cap: AirCapability | None = None,
    *,
    dtype: str = "bf16",
    monoid_kind: str = "c0_sum",
    await_mode: str = "reduce",
    n_peers: int = 1,
    local_cached: bool = False,
    sharded_tx: bool = False,
    chain_pub: bool = False,
    validate: bool = True,
) -> tuple[bytes, tuple[str, str]]:
    """Compile the singular SPEC-09 AOT stage-kick + await kernel for ALL collectives & world sizes (2..32)."""
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    is_f32 = str(dtype).strip().lower() in ("f32", "fp32", "float32")
    mk = str(monoid_kind).strip().lower()
    if mk not in ("c0_sum", "c0_max", "c0_min", "overwrite"):
        raise ValueError(f"Unsupported AOT monoid_kind={monoid_kind!r}")
    if await_mode not in ("reduce", "gather", "copy_rx", "copy_local"):
        raise ValueError(f"Unsupported AOT await_mode={await_mode!r}")
    np_int = max(0, int(n_peers))
    multi_peer = np_int >= 2
    out_ty = "float" if is_f32 else "bfloat"
    tag = (
        f"aot_{await_mode}_{'f32' if is_f32 else 'bf16'}_{mk}"
        f"_{'mp' if multi_peer else f'p{np_int}'}"
        f"{'_lc' if local_cached else ''}{'_stx' if sharded_tx else ''}{'_cp' if chain_pub else ''}"
    )
    kick_name = f"air_mesh0_aot_stage_kick_{tag}"
    fold_name = f"air_mesh0_aot_await_{tag}"

    sp_kick, ir_kick = _emit_stage_kick_ir(kick_name, sharded_tx=sharded_tx)

    local_in_kind = "buf_r" if local_cached else "buf_rw"
    local_in_param = "i64 addrspace(1)* nocapture noundef readonly %LOCAL_IN" if local_cached else "i64 addrspace(1)* noundef %LOCAL_IN"
    local_in_load = (
        "  %lw = load i64, i64 addrspace(1)* %lp, align 8"
        if local_cached
        else "  %lw = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %lp) #9"
    )
    out_kind = "buf_rw" if chain_pub else "buf_w"
    out_param = f"{out_ty} addrspace(1)* noundef %OUT" if chain_pub else f"{out_ty} addrspace(1)* nocapture noundef writeonly %OUT"

    # Uniform slot 0..5 ABI (slot 5 is RX_DATA_0 for 1 peer, RX_PEER_VA for 2..31 peers, or dummy for 0 peers).
    rx_slot_name = "RX_PEER_VA" if multi_peer else "RX_DATA_0"
    rx_slot_kind = "buf_r" if multi_peer else "buf_rw"
    rx_slot_param = (
        "i64 addrspace(1)* nocapture noundef readonly %RX_PEER_VA"
        if multi_peer
        else "i64 addrspace(1)* noundef %RX_DATA_0"
    )
    f_args_list: list[tuple[str, str, str]] = [
        ("buf_rw", "i64", "RX_TRAILERS"),
        (local_in_kind, "i64", "LOCAL_IN"),
        (out_kind, out_ty, "OUT"),
        ("buf_r", "i32", "PAGE_SLOT"),
        ("buf_r", "i32", "CFG"),
        (rx_slot_kind, "i64", rx_slot_name),
    ]
    f_params: list[str] = [
        "i64 addrspace(1)* noundef %RX_TRAILERS",
        local_in_param,
        out_param,
        "i32 addrspace(1)* nocapture noundef readonly %PAGE_SLOT",
        "i32 addrspace(1)* nocapture noundef readonly %CFG",
        rx_slot_param,
    ]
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
    chain_ir = _emit_air_pub_epilogue_ir("%group", pfx="afpub") if chain_pub else ""

    if await_mode == "reduce":
        n_el = 2 if is_f32 else 4
        lu_ir, lv = _emit_unpack_ir("%lw", "lv", is_f32)
        stores_ir = _emit_pack_store_ir(is_f32, out_ty, coherent_out=chain_pub)
        if not multi_peer:
            ru_ir, rv = _emit_unpack_ir("%rw_0", "rv0", is_f32)
            comb = "\n".join(_emit_comb_ir(lv[k], rv[k], f"%pa{k}", mk) for k in range(n_el))
            fold_body = (
                f"  %rp_0 = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %lqw\n"
                f"  %rw_0 = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %rp_0) #9\n"
                f"{ru_ir}\n{comb}\n"
            )
        else:
            ru_ir, rv = _emit_unpack_ir("%rw", "rv", is_f32)
            phis = "\n".join(f"  %pa{k} = phi float [ {lv[k]}, %fl_b ], [ %cb{k}, %pf_l ]" for k in range(n_el))
            comb = "\n".join(_emit_comb_ir(f"%pa{k}", rv[k], f"%cb{k}", mk) for k in range(n_el))
            fold_body = (
                "  %lqwb = shl nuw i64 %lqw, 3\n"
                "  br label %pf_h\n"
                "pf_h:\n"
                "  %fp = phi i32 [ 0, %fl_b ], [ %fp_n, %pf_l ]\n"
                f"{phis}\n"
                "  %fp_ok = icmp ult i32 %fp, %n_peers\n"
                "  br i1 %fp_ok, label %pf_b, label %pf_x\n"
                "pf_b:\n"
                "  %fp64 = zext i32 %fp to i64\n"
                "  %vap = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 %fp64\n"
                "  %pbase = load i64, i64 addrspace(1)* %vap, align 8\n"
                "  %rva = add i64 %pbase, %lqwb\n"
                "  %rap = inttoptr i64 %rva to i64 addrspace(1)*\n"
                "  %rw = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %rap) #9\n"
                f"{ru_ir}\n{comb}\n"
                "  br label %pf_l\n"
                "pf_l:\n"
                "  %fp_n = add nuw i32 %fp, 1\n"
                "  br label %pf_h\n"
                "pf_x:\n"
            )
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
  %c5p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 5
  %sh_pg = load i32, i32 addrspace(1)* %c5p, align 4
  %eplo64 = zext i32 %ep_lo to i64
  %ephi64 = zext i32 %ep_hi to i64
  %ephish = shl nuw i64 %ephi64, 32
  %exp_ep = or i64 %eplo64, %ephish
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %aw_h, label %aw_sync
aw_h:
  %ap = phi i32 [ 0, %entry ], [ %ap_n, %aw_l ]
  %ap_ok = icmp ult i32 %ap, %n_peers
  br i1 %ap_ok, label %aw_b, label %aw_sync
aw_b:
  %ps_base = mul nuw i32 %ap, %sh_pg
  %ps_idx = add nuw i32 %ps_base, %group
  %ps64 = zext i32 %ps_idx to i64
  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %ps64
  %sl_id = load i32, i32 addrspace(1)* %psp, align 4
  %pm = mul nuw i32 %ap, %spp
  %tslot = add nuw i32 %pm, %sl_id
  %ts64 = zext i32 %tslot to i64
  %tq64 = shl nuw i64 %ts64, 3
  %tp = getelementptr inbounds i64, i64 addrspace(1)* %RX_TRAILERS, i64 %tq64
  br label %spin_h
spin_h:
  %sp = phi i32 [ 0, %aw_b ], [ %sp_n, %spin_st ]
  %tv = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %tp) #9
  %hit = icmp uge i64 %tv, %exp_ep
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
{fold_body}  %eb = shl nuw i64 %lqw, {1 if is_f32 else 2}
{stores_ir}
  br label %fl_l
fl_l:
  %it_n = add nuw i32 %it, 1
  br label %fl_h
fl_x:
{chain_ir}  ret void
}}
"""
    elif await_mode == "gather":
        # Zero-ALU gather for allgather & all_to_all: grid = (world_size * shard_pages, 1, 1).
        # Handles arbitrary even byte shard sizes via i16 coherent copy (and fast i64 when 8B-aligned).
        rx_load_64 = (
            "  %rp64 = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %src_qw\n"
            "  %rv64 = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %rp64) #9"
            if not multi_peer
            else (
                "  %p64_a = zext i32 %p_idx to i64\n"
                "  %vap_a = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 %p64_a\n"
                "  %pbase_a = load i64, i64 addrspace(1)* %vap_a, align 8\n"
                "  %sqwb = shl nuw i64 %src_qw, 3\n"
                "  %rva_a = add i64 %pbase_a, %sqwb\n"
                "  %rp64 = inttoptr i64 %rva_a to i64 addrspace(1)*\n"
                "  %rv64 = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %rp64) #9"
            )
        )
        rx_load_16 = (
            "  %rx16_b = bitcast i64 addrspace(1)* %RX_DATA_0 to i16 addrspace(1)*\n"
            "  %rp16 = getelementptr inbounds i16, i16 addrspace(1)* %rx16_b, i64 %src_h\n"
            "  %rv16 = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %rp16) #9"
            if not multi_peer
            else (
                "  %p64_b = zext i32 %p_idx to i64\n"
                "  %vap_b = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 %p64_b\n"
                "  %pbase_b = load i64, i64 addrspace(1)* %vap_b, align 8\n"
                "  %shb = shl nuw i64 %src_h, 1\n"
                "  %rva_b = add i64 %pbase_b, %shb\n"
                "  %rp16 = inttoptr i64 %rva_b to i16 addrspace(1)*\n"
                "  %rv16 = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %rp16) #9"
            )
        )
        loc_load_64 = (
            "  %lv64 = load i64, i64 addrspace(1)* %lp64, align 8"
            if local_cached
            else "  %lv64 = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %lp64) #9"
        )
        loc_load_16 = (
            "  %lv16 = load i16, i16 addrspace(1)* %lp16, align 2"
            if local_cached
            else "  %lv16 = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %lp16) #9"
        )
        st64_op = (
            "  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %val64, i64 addrspace(1)* noundef align 8 %dp64) #9"
            if chain_pub else "  store i64 %val64, i64 addrspace(1)* %dp64, align 8"
        )
        st16_op = (
            "  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %val16, i16 addrspace(1)* noundef align 2 %dp16) #9"
            if chain_pub else "  store i16 %val16, i16 addrspace(1)* %dp16, align 2"
        )
        ir_fold = f"""
define void @{fold_name}({", ".join(f_params)}) local_unnamed_addr #0 {{
entry:
  %c0p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 0
  %ep_lo = load i32, i32 addrspace(1)* %c0p, align 4
  %c1p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 1
  %ep_hi = load i32, i32 addrspace(1)* %c1p, align 4
  %c4p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 4
  %spp = load i32, i32 addrspace(1)* %c4p, align 4
  %c5p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 5
  %sh_pg = load i32, i32 addrspace(1)* %c5p, align 4
  %c6p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 6
  %sh_b = load i32, i32 addrspace(1)* %c6p, align 4
  %c7p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 7
  %self_r = load i32, i32 addrspace(1)* %c7p, align 4
  %eplo64 = zext i32 %ep_lo to i64
  %ephi64 = zext i32 %ep_hi to i64
  %ephish = shl nuw i64 %ephi64, 32
  %exp_ep = or i64 %eplo64, %ephish
  %src_r = udiv i32 %group, %sh_pg
  %pg_in = urem i32 %group, %sh_pg
  %is_self = icmp eq i32 %src_r, %self_r
  %gt_self = icmp ugt i32 %src_r, %self_r
  %sub1 = zext i1 %gt_self to i32
  %p_idx = sub i32 %src_r, %sub1
  %is0 = icmp eq i32 %tid, 0
  %need_aw = xor i1 %is_self, true
  %do_aw = and i1 %is0, %need_aw
  br i1 %do_aw, label %aw_init, label %aw_sync
aw_init:
  %ps_base = mul nuw i32 %p_idx, %sh_pg
  %ps_idx = add nuw i32 %ps_base, %pg_in
  %pgi64 = zext i32 %ps_idx to i64
  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %pgi64
  %sl_id = load i32, i32 addrspace(1)* %psp, align 4
  %pm = mul nuw i32 %p_idx, %spp
  %tslot = add nuw i32 %pm, %sl_id
  %ts64 = zext i32 %tslot to i64
  %tq64 = shl nuw i64 %ts64, 3
  %tp = getelementptr inbounds i64, i64 addrspace(1)* %RX_TRAILERS, i64 %tq64
  br label %spin_h
spin_h:
  %sp = phi i32 [ 0, %aw_init ], [ %sp_n, %spin_st ]
  %tv = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %tp) #9
  %hit = icmp uge i64 %tv, %exp_ep
  br i1 %hit, label %aw_sync, label %spin_c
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
  br i1 %sp_more, label %spin_h, label %aw_sync
aw_sync:
  call void @air.wg.barrier(i32 2, i32 1) #15
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %sh_m8 = and i32 %sh_b, 7
  %use_64 = icmp eq i32 %sh_m8, 0
  %sr64 = zext i32 %src_r to i64
  %pgi64_c = zext i32 %pg_in to i64
  br i1 %use_64, label %cp64_init, label %cp16_init
cp64_init:
  %sh_qw = lshr i32 %sh_b, 3
  %sh_qw64 = zext i32 %sh_qw to i64
  %dst_sh_qw = mul nuw i64 %sr64, %sh_qw64
  %pg_qw = shl nuw i64 %pgi64_c, 9
  %out64 = bitcast {out_ty} addrspace(1)* %OUT to i64 addrspace(1)*
  br label %cp64_h
cp64_h:
  %it6 = phi i32 [ 0, %cp64_init ], [ %it6_n, %cp64_l ]
  %ok6 = icmp ult i32 %it6, 16
  br i1 %ok6, label %cp64_b, label %done_all
cp64_b:
  %it6s = shl nuw i32 %it6, 5
  %q6 = or i32 %it6s, %tid
  %q6_64 = zext i32 %q6 to i64
  %src_qw = add nuw i64 %pg_qw, %q6_64
  %in_sh6 = icmp ult i64 %src_qw, %sh_qw64
  br i1 %in_sh6, label %cp64_go, label %cp64_l
cp64_go:
  br i1 %is_self, label %cp64_loc, label %cp64_rx
cp64_loc:
  %lp64 = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %src_qw
{loc_load_64}
  br label %cp64_st
cp64_rx:
{rx_load_64}
  br label %cp64_st
cp64_st:
  %val64 = phi i64 [ %lv64, %cp64_loc ], [ %rv64, %cp64_rx ]
  %dqw = add nuw i64 %dst_sh_qw, %src_qw
  %dp64 = getelementptr inbounds i64, i64 addrspace(1)* %out64, i64 %dqw
{st64_op}
  br label %cp64_l
cp64_l:
  %it6_n = add nuw i32 %it6, 1
  br label %cp64_h
cp16_init:
  %sh_h = lshr i32 %sh_b, 1
  %sh_h64 = zext i32 %sh_h to i64
  %dst_sh_h = mul nuw i64 %sr64, %sh_h64
  %pg_h = shl nuw i64 %pgi64_c, 11
  %out16 = bitcast {out_ty} addrspace(1)* %OUT to i16 addrspace(1)*
  %loc16 = bitcast i64 addrspace(1)* %LOCAL_IN to i16 addrspace(1)*
  br label %cp16_h
cp16_h:
  %it2 = phi i32 [ 0, %cp16_init ], [ %it2_n, %cp16_l ]
  %ok2 = icmp ult i32 %it2, 64
  br i1 %ok2, label %cp16_b, label %done_all
cp16_b:
  %it2s = shl nuw i32 %it2, 5
  %q2 = or i32 %it2s, %tid
  %q2_64 = zext i32 %q2 to i64
  %src_h = add nuw i64 %pg_h, %q2_64
  %in_sh2 = icmp ult i64 %src_h, %sh_h64
  br i1 %in_sh2, label %cp16_go, label %cp16_l
cp16_go:
  br i1 %is_self, label %cp16_loc, label %cp16_rx
cp16_loc:
  %lp16 = getelementptr inbounds i16, i16 addrspace(1)* %loc16, i64 %src_h
{loc_load_16}
  br label %cp16_st
cp16_rx:
{rx_load_16}
  br label %cp16_st
cp16_st:
  %val16 = phi i16 [ %lv16, %cp16_loc ], [ %rv16, %cp16_rx ]
  %dh = add nuw i64 %dst_sh_h, %src_h
  %dp16 = getelementptr inbounds i16, i16 addrspace(1)* %out16, i64 %dh
{st16_op}
  br label %cp16_l
cp16_l:
  %it2_n = add nuw i32 %it2, 1
  br label %cp16_h
done_all:
{chain_ir}  ret void
}}
"""
    else:
        # copy_rx (broadcast receiver / p2p receiver) or copy_local (broadcast root / p2p sender)
        is_rx = await_mode == "copy_rx"
        aw_section = (
            """  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %aw_init, label %aw_sync
aw_init:
  %g64 = zext i32 %group to i64
  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %g64
  %sl_id = load i32, i32 addrspace(1)* %psp, align 4
  %ts64 = zext i32 %sl_id to i64
  %tq64 = shl nuw i64 %ts64, 3
  %tp = getelementptr inbounds i64, i64 addrspace(1)* %RX_TRAILERS, i64 %tq64
  br label %spin_h
spin_h:
  %sp = phi i32 [ 0, %aw_init ], [ %sp_n, %spin_st ]
  %tv = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %tp) #9
  %hit = icmp uge i64 %tv, %exp_ep
  br i1 %hit, label %aw_sync, label %spin_c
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
  br i1 %sp_more, label %spin_h, label %aw_sync
aw_sync:
  call void @air.wg.barrier(i32 2, i32 1) #15
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9"""
            if is_rx
            else "  br label %aw_sync\naw_sync:"
        )
        src_ptr_ir = (
            "  %sp64 = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %lqw\n"
            "  %sv64 = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %sp64) #9"
            if is_rx
            else (
                "  %sp64 = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %lqw\n"
                + (
                    "  %sv64 = load i64, i64 addrspace(1)* %sp64, align 8"
                    if local_cached
                    else "  %sv64 = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %sp64) #9"
                )
            )
        )
        src_ptr16_ir = (
            "  %s16b = bitcast i64 addrspace(1)* %RX_DATA_0 to i16 addrspace(1)*\n"
            "  %sp16 = getelementptr inbounds i16, i16 addrspace(1)* %s16b, i64 %lh\n"
            "  %sv16 = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %sp16) #9"
            if is_rx
            else (
                "  %s16b = bitcast i64 addrspace(1)* %LOCAL_IN to i16 addrspace(1)*\n"
                "  %sp16 = getelementptr inbounds i16, i16 addrspace(1)* %s16b, i64 %lh\n"
                + (
                    "  %sv16 = load i16, i16 addrspace(1)* %sp16, align 2"
                    if local_cached
                    else "  %sv16 = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %sp16) #9"
                )
            )
        )
        st64_op = (
            "  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %sv64, i64 addrspace(1)* noundef align 8 %dp64) #9"
            if chain_pub else "  store i64 %sv64, i64 addrspace(1)* %dp64, align 8"
        )
        st16_op = (
            "  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %sv16, i16 addrspace(1)* noundef align 2 %dp16) #9"
            if chain_pub else "  store i16 %sv16, i16 addrspace(1)* %dp16, align 2"
        )
        ir_fold = f"""
define void @{fold_name}({", ".join(f_params)}) local_unnamed_addr #0 {{
entry:
  %c0p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 0
  %ep_lo = load i32, i32 addrspace(1)* %c0p, align 4
  %c1p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 1
  %ep_hi = load i32, i32 addrspace(1)* %c1p, align 4
  %c6p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 6
  %tot_b = load i32, i32 addrspace(1)* %c6p, align 4
  %eplo64 = zext i32 %ep_lo to i64
  %ephi64 = zext i32 %ep_hi to i64
  %ephish = shl nuw i64 %ephi64, 32
  %exp_ep = or i64 %eplo64, %ephish
{aw_section}
  %bm8 = and i32 %tot_b, 7
  %use_64 = icmp eq i32 %bm8, 0
  %fpg64 = zext i32 %group to i64
  br i1 %use_64, label %cp64_init, label %cp16_init
cp64_init:
  %tot_qw = lshr i32 %tot_b, 3
  %tot_qw64 = zext i32 %tot_qw to i64
  %pg_qw = shl nuw i64 %fpg64, 9
  %out64 = bitcast {out_ty} addrspace(1)* %OUT to i64 addrspace(1)*
  br label %cp64_h
cp64_h:
  %it6 = phi i32 [ 0, %cp64_init ], [ %it6_n, %cp64_l ]
  %ok6 = icmp ult i32 %it6, 16
  br i1 %ok6, label %cp64_b, label %done_all
cp64_b:
  %it6s = shl nuw i32 %it6, 5
  %q6 = or i32 %it6s, %tid
  %q6_64 = zext i32 %q6 to i64
  %lqw = add nuw i64 %pg_qw, %q6_64
  %in6 = icmp ult i64 %lqw, %tot_qw64
  br i1 %in6, label %cp64_go, label %cp64_l
cp64_go:
{src_ptr_ir}
  %dp64 = getelementptr inbounds i64, i64 addrspace(1)* %out64, i64 %lqw
{st64_op}
  br label %cp64_l
cp64_l:
  %it6_n = add nuw i32 %it6, 1
  br label %cp64_h
cp16_init:
  %tot_h = lshr i32 %tot_b, 1
  %tot_h64 = zext i32 %tot_h to i64
  %pg_h = shl nuw i64 %fpg64, 11
  %out16 = bitcast {out_ty} addrspace(1)* %OUT to i16 addrspace(1)*
  br label %cp16_h
cp16_h:
  %it2 = phi i32 [ 0, %cp16_init ], [ %it2_n, %cp16_l ]
  %ok2 = icmp ult i32 %it2, 64
  br i1 %ok2, label %cp16_b, label %done_all
cp16_b:
  %it2s = shl nuw i32 %it2, 5
  %q2 = or i32 %it2s, %tid
  %q2_64 = zext i32 %q2 to i64
  %lh = add nuw i64 %pg_h, %q2_64
  %in2 = icmp ult i64 %lh, %tot_h64
  br i1 %in2, label %cp16_go, label %cp16_l
cp16_go:
{src_ptr16_ir}
  %dp16 = getelementptr inbounds i16, i16 addrspace(1)* %out16, i64 %lh
{st16_op}
  br label %cp16_l
cp16_l:
  %it2_n = add nuw i32 %it2, 1
  br label %cp16_h
done_all:
{chain_ir}  ret void
}}
"""

    sp_fold = AirKernelSpec(fold_name, "air_dyn", 32, tuple(f_args_list))
    mb = AirModuleBuilder(resolved, module_name=f"mesh0_aot_{tag}")
    mb._register(sp_kick, ir_kick)
    mb._register(sp_fold, ir_fold)
    return compile_air_metallib(mb.build_ir(), resolved, validate=validate), (kick_name, fold_name)


def build_transfer_bindings(
    session: Mesh0AotSession,
    crossing: DirectRingCrossing,
    *,
    in_buf: Any,
    in_off: int,
    out_buf: Any,
    out_off: int,
    local_cached: bool,
    chain_pub: bool,
) -> tuple[tuple[tuple[tuple[int, Any, int], ...], ...], tuple[tuple[tuple[int, Any, int], ...], ...]]:
    """Build per-generation `(kick_gen, fold_gen)` buffer-binding tables for the singular AOT primitive."""
    kick_list: list[tuple[tuple[int, Any, int], ...]] = []
    fold_list: list[tuple[tuple[int, Any, int], ...]] = []
    # Local shard offset inside in_buf / tx_buf for sharded collectives (reducescatter / all_to_all).
    is_sharded_in = crossing.collective_kind in ("reducescatter", "all_to_all")
    local_in_byte_off = (session.rank * crossing.shard_bytes) if is_sharded_in else 0
    local_tx_byte_off = (session.rank * crossing.pages_per_frame * _MESH_PAGE_BYTES) if is_sharded_in else 0
    use_in_direct = local_cached and ((in_off + local_in_byte_off) % 8 == 0)

    for g in range(session.gen_slots):
        kb: list[tuple[int, Any, int]] = [
            (0, in_buf, in_off),
            (1, crossing.tx_bufs[g], 0),
            (2, session.gpu_ring_buf, session.gpu_ring_bias),
            (3, crossing.pub_done_bufs[g], 0),
            (4, crossing.pub_cfg_bufs[g], 0),
        ]
        if crossing.sharded_tx:
            kb.append((5, crossing.await_cfg_bufs[g], 0))
        kick_list.append(tuple(kb))

        if crossing.n_peers >= 2:
            rx_slot = (5, crossing.rx_peer_va_bufs[g], 0)
        elif crossing.n_peers == 1:
            rx_slot = (5, crossing.rx_bufs[g][0], 0)
        else:
            rx_slot = (5, crossing.tx_bufs[g], 0)

        fb: list[tuple[int, Any, int]] = [
            (0, crossing.rx_trailer_bufs[g], 0),
            (1, in_buf, in_off + local_in_byte_off) if use_in_direct else (1, crossing.tx_bufs[g], local_tx_byte_off),
            (2, out_buf, out_off),
            (3, crossing.page_slot_buf, 0),
            (4, crossing.await_cfg_bufs[g], 0),
            rx_slot,
        ]
        if chain_pub:
            fb.extend((
                (6, session.gpu_ring_buf, session.gpu_ring_bias),
                (7, crossing.pub_done_bufs[g], 0),
                (8, crossing.pub_cfg_bufs[g], 0),
            ))
        fold_list.append(tuple(fb))
    return tuple(kick_list), tuple(fold_list)


__all__ = [
    "DirectRingCrossing",
    "LiveMeshDmaCaps",
    "Mesh0AotSession",
    "Mesh0DirectRingSession",
    "build_transfer_bindings",
    "compile_mesh0_aot_collective_metallib",
]
