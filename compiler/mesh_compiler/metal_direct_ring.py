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

from collections.abc import Sequence
import ctypes
from dataclasses import dataclass
import hashlib
import struct
from typing import Any

from .abi_schema import MESH_PAGE_BYTES as _MESH_PAGE_BYTES, WIRE_CODEC_PAGE_SPEC
from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _emit_air_pub_epilogue_ir,
    _emit_fwht64_ssa,
    _emit_rad_sign_hoist,
    compile_air_metallib,
)
from .air_target import AirCapability, resolve_air_capability

_MTL_PAGE_ALIGN = 16384
_MESH_PORTS = 8
_K_GEN_SLOTS = 4
_MAX_ROW_STRIPS = 16
_AOT_TRAILER_BYTES = 64
_AOT_NO_RELAY = 0xFFFF
_RAD_SIGN_MASK = 0x9669699669969669


def wire_codec_pages_for_elems(n_elems: int, wire_codec: str, *, elem_bytes: int = 2) -> int:
    wc = str(wire_codec or "bf16").strip().lower()
    if wc in ("had8", "had6_pk"):
        bpp = WIRE_CODEC_PAGE_SPEC[wc][0]
        n_blks = max(1, (max(1, int(n_elems)) + 63) // 64)
        return max(1, (n_blks + bpp - 1) // bpp)
    return max(1, (max(1, int(n_elems)) * max(1, int(elem_bytes)) + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)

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
    wire_codec: str = "bf16"
    sync_contract: Any = None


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
            is_direct_nhi=True,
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

    def build_live_fabric(self, node_arch: Any = None) -> tuple[Any, Any, tuple[int, ...]]:
        """Build the authoritative live ``(InterconnectFabric, DmaDriverCaps, rank_nodes)`` from live ``/mesh0``."""
        from .bridge import probe_live_mesh0_stat
        from .fabric_flow_ir import InterconnectFabric, InterconnectLink, SyncDomain, TransferMechanism
        from .hardware_model import DmaDriverCaps, resolve_node_arch_from_model, resolve_transport_profile

        live_caps = DmaDriverCaps(
            page_bytes=int(self.caps.page_bytes),
            bulk_stride_pages=int(self.caps.bulk_stride_pages),
            direct_ring_slots=int(self.num_slots),
            gpu_ring_slots=int(self.num_slots),
            gen_slots=int(self.gen_slots),
            lane_wr_depth=int(self.caps.lane_wr_depth),
            max_row_strips=int(self.caps.max_row_strips),
            hop_alpha_us=max(0.1, float(self.caps.hop_alpha_us)),
            doorbell_alpha_us=max(0.001, float(self.caps.doorbell_alpha_us)),
            db_gather_alpha_us=max(0.5, float(self.caps.db_gather_alpha_us)),
        )
        stat = probe_live_mesh0_stat()
        pair_meta: dict[tuple[int, int], tuple[int, str]] = {}
        if isinstance(stat, dict) and stat.get("up"):
            for e in ((stat.get("map") or {}).get("links") or ()):
                if isinstance(e, (list, tuple)) and len(e) >= 2:
                    a, b = int(e[0]), int(e[1])
                    bps = int(e[2]) if (len(e) > 2 and e[2] is not None and float(e[2]) > 0.0) else 40_000_000_000
                    tr = str(e[3]).strip().lower() if (len(e) > 3 and e[3] is not None and str(e[3]).strip()) else ("direct-nhi" if self.caps.is_direct_nhi else "ibv")
                    pair_meta[(min(a, b), max(a, b))] = (bps, tr)
        default_tr = "direct-nhi" if self.caps.is_direct_nhi else "ibv"
        default_bps = 80_000_000_000 if any(v[0] >= 60_000_000_000 for v in pair_meta.values()) else 40_000_000_000
        links: list[InterconnectLink] = []
        lid = 0
        for u in range(self.world_size):
            for v in range(u + 1, self.world_size):
                nc = min(int(self._adj[u][v]), int(self._adj[v][u]))
                if nc <= 0:
                    continue
                nu, nv = int(self.rank_nodes[u]), int(self.rank_nodes[v])
                bps, tr = pair_meta.get((min(nu, nv), max(nu, nv)), (default_bps, default_tr))
                prof = resolve_transport_profile(bps, tr)
                bw, lat = float(prof.rate_gbs), max(0.1, float(prof.latency_us))
                for ci in range(nc):
                    links.append(InterconnectLink(f"aot_c{ci:02d}_n{nu}_to_n{nv}_{lid}", tr, bw, lat, True, 8, nu, nv, 0, 0, bw, bw, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT))
                    links.append(InterconnectLink(f"aot_c{ci:02d}_n{nv}_to_n{nu}_{lid}", tr, bw, lat, True, 8, nv, nu, 0, 0, bw, bw, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT))
                    lid += 1
        arches: dict[int, Any] = {}
        if isinstance(stat, dict) and stat.get("up"):
            for nd_info in ((stat.get("map") or {}).get("nodes") or ()):
                if isinstance(nd_info, dict) and "id" in nd_info:
                    nid_i = int(nd_info["id"])
                    mdl = str(nd_info.get("model") or "")
                    if mdl:
                        arches[nid_i] = resolve_node_arch_from_model(mdl, fallback=node_arch)
        if node_arch is not None:
            for nid in self.rank_nodes:
                arches.setdefault(int(nid), node_arch)
        return InterconnectFabric("live_mesh0_aot", tuple(links), dma_caps=live_caps, node_arches=arches), live_caps, self.rank_nodes

    def register_crossing(
        self,
        *,
        op_id: str,
        stage_plan: Any,
        fused_producer_op_id: str | None,
        total_elems: int,
        dtype_str: str,
        monoid_kind: str,
        grid_x: int,
        grid_y: int,
        in_bytes: int | None = None,
        out_bytes: int | None = None,
        participants: Sequence[int] | None = None,
    ) -> DirectRingCrossing:
        """Pure branchless transducer lowering an upstream-solved ``CollectiveStagePlan`` to static AOT edge ops."""
        if stage_plan is None or not hasattr(stage_plan, "flow_slices"):
            raise TypeError(
                f"Mesh0AotSession.register_crossing({op_id!r}) requires an upstream-solved CollectiveStagePlan; "
                f"got {type(stage_plan).__name__}"
            )
        if participants:
            pt = tuple(int(x) for x in participants)
            if len(pt) != self.world_size:
                raise RuntimeError(f"Solved plan participants len={len(pt)} != live world_size={self.world_size}")
            if set(pt) == set(self.rank_nodes) and pt != self.rank_nodes:
                raise RuntimeError(f"Solved plan participants {pt} != live rendezvous rank_nodes {self.rank_nodes}")

        ck = str(stage_plan.collective_kind).strip().lower()
        if ck not in _VALID_COLLECTIVES:
            raise ValueError(f"Unsupported collective_kind={ck!r}")
        wc = str(getattr(stage_plan, "wire_codec", "") or "").strip().lower()
        if wc not in WIRE_CODEC_PAGE_SPEC:
            raise ValueError(f"Unsupported solved wire_codec={wc!r} for {op_id!r}; supported={sorted(WIRE_CODEC_PAGE_SPEC)}")
        role = str(stage_plan.role).strip().lower()
        shard_bytes = max(1, int(stage_plan.shard_bytes))
        shard_pages = max(1, int(stage_plan.shard_pages))
        tx_pages = max(1, int(stage_plan.tx_pages))
        in_b = int(in_bytes) if in_bytes is not None else shard_bytes
        out_b = int(out_bytes) if out_bytes is not None else shard_bytes
        sharded_tx = (ck in ("reducescatter", "all_to_all")) and (wc in ("had8", "had6_pk") or (shard_bytes % _MESH_PAGE_BYTES) != 0)
        strip_count = max(1, int(stage_plan.strip_count))
        flow_slices = tuple(stage_plan.flow_slices)

        rx_src_ranks = sorted({int(sl.src_rank) for sl in flow_slices if int(sl.dst_rank) == self.rank})
        has_tx = any(int(sl.src_rank) == self.rank for sl in flow_slices)
        if role == "all_gather" or int(stage_plan.skip_own_add) == 2:
            await_mode = "copy_rx" if rx_src_ranks else "noop"
        elif role in ("reduce_scatter", "cut_exchange"):
            await_mode = "reduce" if rx_src_ranks else ("copy_local" if int(stage_plan.own_stage_idx) < 0 else "noop")
        elif ck in ("allreduce", "reducescatter"):
            await_mode = "reduce" if rx_src_ranks else "copy_local"
        elif ck in ("allgather", "all_to_all"):
            await_mode = "gather"
        else:
            await_mode = "copy_rx" if rx_src_ranks else "copy_local"

        eff_grid_x = int(grid_x) if fused_producer_op_id is not None else tx_pages
        eff_grid_y = int(grid_y) if fused_producer_op_id is not None else 1
        row_tiles_per_strip = max(1, eff_grid_x // strip_count)
        expected_tgs_per_strip = row_tiles_per_strip * max(1, eff_grid_y)
        cr_id = len(self.crossings)

        n_rx_peers = len(rx_src_ranks)
        rx_rank_to_slot = {sr: idx for idx, sr in enumerate(rx_src_ranks)}

        slots_per_peer = 1
        page_slot_map = [0] * (max(1, n_rx_peers) * shard_pages)
        for sl in flow_slices:
            if int(sl.dst_rank) == self.rank:
                p_slot = rx_rank_to_slot[int(sl.src_rank)]
                sid = int(sl.slot_id)
                if sid + 1 > slots_per_peer:
                    slots_per_peer = sid + 1
                for pg in range(int(sl.page_start), int(sl.page_start) + int(sl.page_count)):
                    if pg < shard_pages:
                        page_slot_map[p_slot * shard_pages + pg] = sid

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
            # Canonical 1-to-1 per-edge TX/RX order: (hop_pos, s_r, d_r, st, slot_id) is identical on u and v.
            tx_events: list[tuple[int, int, int, int, int, int, int, int, int, int, bool]] = []
            rx_events: list[tuple[int, int, int, int, int, int, int, int, int, bool]] = []
            for sl in flow_slices:
                path = sl.path_ranks
                if self.rank not in path:
                    continue
                pos = path.index(self.rank)
                is_src = (pos == 0)
                is_dst = (pos == len(path) - 1)
                is_relay = (not is_src and not is_dst)
                s_r, d_r, st, sid = int(sl.src_rank), int(sl.dst_rank), int(sl.strip_idx), int(sl.slot_id)
                spg, npg, spb = int(sl.page_start), int(sl.page_count), int(sl.src_page_base)
                if is_src or is_relay:
                    nxt = int(path[pos + 1])
                    out_ports = self._rank_direct_ports.get(nxt, ())
                    if not out_ports:
                        raise RuntimeError(f"Solved path hop {self.rank}->{nxt} has 0 live AOT ports")
                    out_cab = int(sl.cable_indices[pos]) % len(out_ports)
                    tx_events.append((pos, s_r, d_r, st, sid, nxt, out_cab, spb, spg, npg, is_relay))
                if is_dst or is_relay:
                    prv = int(path[pos - 1])
                    in_ports = self._rank_direct_ports.get(prv, ())
                    if not in_ports:
                        raise RuntimeError(f"Solved path hop {prv}->{self.rank} has 0 live AOT ports")
                    in_cab = int(sl.cable_indices[pos - 1]) % len(in_ports)
                    rx_events.append((pos - 1, s_r, d_r, st, sid, prv, in_cab, spg, npg, is_relay))
            tx_events.sort(key=lambda e: (e[0], e[1], e[2], e[3], e[4]))
            rx_events.sort(key=lambda e: (e[0], e[1], e[2], e[3], e[4]))

            relay_stg: dict[tuple[int, int, int, int], tuple[int, int, int, int, int]] = {}
            for _pos, s_r, d_r, st, sid, nxt, out_cab, spb, spg, npg, is_relay in tx_events:
                out_port = self._rank_direct_ports[nxt][out_cab]
                tx_list = self._port_tx_ops_by_gen[out_port][g]
                local_tx_idx = len(tx_list)
                if not is_relay:
                    tx_list.append(_MeshAotTxOp(tx_p0 + spb + spg, npg, 0, tx_tr_p0, 0))
                    strip_pushes[st].append((out_port, local_tx_idx))
                else:
                    stg_buf = self._device.alloc_buffer((npg + 1) * _MESH_PAGE_BYTES)
                    relay_bufs_all.append(stg_buf)
                    stg_p0 = stg_buf.mesh0_base_page
                    if stg_p0 is None:
                        raise RuntimeError("AOT relay buffer is not /mesh0-backed")
                    stg_tpg = stg_p0 + npg
                    tx_list.append(_MeshAotTxOp(stg_p0, npg, 0, stg_tpg, 0))
                    relay_stg[(s_r, d_r, st, sid)] = (stg_p0, npg, stg_tpg, out_port, local_tx_idx)

            for _in_hop, s_r, d_r, st, sid, prv, in_cab, spg, npg, is_relay in rx_events:
                in_port = self._rank_direct_ports[prv][in_cab]
                if not is_relay:
                    p_idx = rx_rank_to_slot[s_r]
                    rx_p0 = g_rx_peers[p_idx].mesh0_base_page
                    if rx_p0 is None:
                        raise RuntimeError("AOT RX buffer is not /mesh0-backed")
                    rx_byte_off = (p_idx * slots_per_peer + sid) * _AOT_TRAILER_BYTES
                    rx_tpg = rx_tr_p0 + (rx_byte_off // _MESH_PAGE_BYTES)
                    rx_toff = rx_byte_off % _MESH_PAGE_BYTES
                    self._port_rx_ops_by_gen[in_port][g].append(
                        _MeshAotRxOp(rx_p0 + spg, npg, rx_toff, rx_tpg, _AOT_NO_RELAY, 0)
                    )
                else:
                    stg_p0, r_npg, stg_tpg, out_port, local_tx_idx = relay_stg[(s_r, d_r, st, sid)]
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
            wire_codec=wc,
            sync_contract=getattr(stage_plan, "sync_contract", None),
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
            total_qwords = cr.total_elems if cr.wire_codec in ("had8", "had6_pk") else (cr.in_bytes + 7) // 8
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


def _emit_had_pack_block_ir(
    codec: str, z0: str, z1: str, dst_i16: str, dst_i32: str, b_var: str, pfx: str,
) -> str:
    """Emit register-resident HAD8 or HAD6_PK block pack derived from ``WIRE_CODEC_PAGE_SPEC``."""
    sc_base = WIRE_CODEC_PAGE_SPEC[codec][2] // 4
    if codec == "had8":
        q_pos, q_neg = "1.270000e+02", "-1.270000e+02"
        body = f"""  %{pfx}_q0 = call i8 @air.convert.s.i8.f.f32(float %{pfx}_c0) #4
  %{pfx}_q1 = call i8 @air.convert.s.i8.f.f32(float %{pfx}_c1) #4
  %{pfx}_u0 = zext i8 %{pfx}_q0 to i32
  %{pfx}_u1 = zext i8 %{pfx}_q1 to i32
  %{pfx}_u1s = shl nuw i32 %{pfx}_u1, 8
  %{pfx}_pk = or i32 %{pfx}_u0, %{pfx}_u1s
  %{pfx}_pn = or i32 %{pfx}_pk, 1065353216
  %{pfx}_pf = bitcast i32 %{pfx}_pn to float
  %{pfx}_pxf = call fast float @air.simd_shuffle_xor.f32(float %{pfx}_pf, i16 1) #15
  %{pfx}_pxi = bitcast float %{pfx}_pxf to i32
  %{pfx}_px16 = and i32 %{pfx}_pxi, 65535
  %{pfx}_pxhi = shl nuw i32 %{pfx}_px16, 16
  %{pfx}_w32 = or i32 %{pfx}_pk, %{pfx}_pxhi
  %{pfx}_evn = and i32 %lane, 1
  %{pfx}_do32 = icmp eq i32 %{pfx}_evn, 0
  br i1 %{pfx}_do32, label %{pfx}_wst, label %{pfx}_wdn
{pfx}_wst:
  %{pfx}_b16 = shl nuw i32 {b_var}, 4
  %{pfx}_l2 = lshr i32 %lane, 1
  %{pfx}_o32 = add nuw i32 %{pfx}_b16, %{pfx}_l2
  %{pfx}_o32_64 = zext i32 %{pfx}_o32 to i64
  %{pfx}_dp32 = getelementptr inbounds i32, i32 addrspace(1)* {dst_i32}, i64 %{pfx}_o32_64
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %{pfx}_w32, i32 addrspace(1)* noundef align 4 %{pfx}_dp32) #9
  br label %{pfx}_wdn
{pfx}_wdn:
"""
    else:  # had6_pk
        q_pos, q_neg = "3.100000e+01", "-3.100000e+01"
        body = f"""  %{pfx}_f0 = fadd fast float %{pfx}_c0, 3.100000e+01
  %{pfx}_f1 = fadd fast float %{pfx}_c1, 3.100000e+01
  %{pfx}_i0 = fptosi float %{pfx}_f0 to i32
  %{pfx}_i1 = fptosi float %{pfx}_f1 to i32
  %{pfx}_u0 = and i32 %{pfx}_i0, 63
  %{pfx}_u1 = and i32 %{pfx}_i1, 63
  %{pfx}_u1s = shl nuw i32 %{pfx}_u1, 6
  %{pfx}_p = or i32 %{pfx}_u0, %{pfx}_u1s
  %{pfx}_pn = or i32 %{pfx}_p, 1065353216
  %{pfx}_pf = bitcast i32 %{pfx}_pn to float
  %{pfx}_px1f = call fast float @air.simd_shuffle_xor.f32(float %{pfx}_pf, i16 1) #15
  %{pfx}_px3f = call fast float @air.simd_shuffle_xor.f32(float %{pfx}_px1f, i16 2) #15
  %{pfx}_px1i = bitcast float %{pfx}_px1f to i32
  %{pfx}_px3i = bitcast float %{pfx}_px3f to i32
  %{pfx}_px1 = and i32 %{pfx}_px1i, 4095
  %{pfx}_px3 = and i32 %{pfx}_px3i, 4095
  %{pfx}_q = and i32 %lane, 3
  %{pfx}_g = lshr i32 %lane, 2
  %{pfx}_p1lo = and i32 %{pfx}_px1, 15
  %{pfx}_p1los = shl nuw i32 %{pfx}_p1lo, 12
  %{pfx}_h0 = or i32 %{pfx}_p, %{pfx}_p1los
  %{pfx}_pm4 = lshr i32 %{pfx}_p, 4
  %{pfx}_p3lo = and i32 %{pfx}_px3, 255
  %{pfx}_p3los = shl nuw i32 %{pfx}_p3lo, 8
  %{pfx}_h1 = or i32 %{pfx}_pm4, %{pfx}_p3los
  %{pfx}_pm8 = lshr i32 %{pfx}_p, 8
  %{pfx}_p1s4 = shl nuw i32 %{pfx}_px1, 4
  %{pfx}_h2 = or i32 %{pfx}_pm8, %{pfx}_p1s4
  %{pfx}_is0 = icmp eq i32 %{pfx}_q, 0
  %{pfx}_is1 = icmp eq i32 %{pfx}_q, 1
  %{pfx}_h12 = select i1 %{pfx}_is1, i32 %{pfx}_h1, i32 %{pfx}_h2
  %{pfx}_hv32 = select i1 %{pfx}_is0, i32 %{pfx}_h0, i32 %{pfx}_h12
  %{pfx}_hv16 = trunc i32 %{pfx}_hv32 to i16
  %{pfx}_wr = icmp ult i32 %{pfx}_q, 3
  br i1 %{pfx}_wr, label %{pfx}_wst, label %{pfx}_wdn
{pfx}_wst:
  %{pfx}_b24 = mul nuw i32 {b_var}, 24
  %{pfx}_g3 = mul nuw i32 %{pfx}_g, 3
  %{pfx}_bg = add nuw i32 %{pfx}_b24, %{pfx}_g3
  %{pfx}_o16 = add nuw i32 %{pfx}_bg, %{pfx}_q
  %{pfx}_o16_64 = zext i32 %{pfx}_o16 to i64
  %{pfx}_dp16 = getelementptr inbounds i16, i16 addrspace(1)* {dst_i16}, i64 %{pfx}_o16_64
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %{pfx}_hv16, i16 addrspace(1)* noundef align 2 %{pfx}_dp16) #9
  br label %{pfx}_wdn
{pfx}_wdn:
"""
    return f"""  %{pfx}_ab0 = call fast float @air.fast_fabs.f32(float {z0}) #4
  %{pfx}_ab1 = call fast float @air.fast_fabs.f32(float {z1}) #4
  %{pfx}_abm = call fast float @air.fast_fmax.f32(float %{pfx}_ab0, float %{pfx}_ab1) #4
  %{pfx}_bmax = call fast float @air.simd_max.f32(float %{pfx}_abm) #15
  %{pfx}_sc = fdiv fast float %{pfx}_bmax, {q_pos}
  %{pfx}_nz = fcmp fast ogt float %{pfx}_bmax, 0x3D70000000000000
  %{pfx}_invr = fdiv fast float {q_pos}, %{pfx}_bmax
  %{pfx}_inv = select i1 %{pfx}_nz, float %{pfx}_invr, float 0.000000e+00
  %{pfx}_s0 = fmul fast float {z0}, %{pfx}_inv
  %{pfx}_s1 = fmul fast float {z1}, %{pfx}_inv
  %{pfx}_r0 = call fast float @air.fast_rint.f32(float %{pfx}_s0) #4
  %{pfx}_r1 = call fast float @air.fast_rint.f32(float %{pfx}_s1) #4
  %{pfx}_c0 = call fast float @air.fast_clamp.f32(float %{pfx}_r0, float {q_neg}, float {q_pos}) #4
  %{pfx}_c1 = call fast float @air.fast_clamp.f32(float %{pfx}_r1, float {q_neg}, float {q_pos}) #4
{body}  %{pfx}_t0 = icmp eq i32 %lane, 0
  br i1 %{pfx}_t0, label %{pfx}_scw, label %{pfx}_scd
{pfx}_scw:
  %{pfx}_sco = add nuw i32 {sc_base}, {b_var}
  %{pfx}_sco64 = zext i32 %{pfx}_sco to i64
  %{pfx}_scp = getelementptr inbounds i32, i32 addrspace(1)* {dst_i32}, i64 %{pfx}_sco64
  %{pfx}_sci = bitcast float %{pfx}_sc to i32
  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %{pfx}_sci, i32 addrspace(1)* noundef align 4 %{pfx}_scp) #9
  br label %{pfx}_scd
{pfx}_scd:
"""


def _emit_had_unpack_block_ir(
    codec: str, src_i16: str, src_i32: str, b_var: str, pfx: str, *, coherent: bool = True,
) -> tuple[str, str, str]:
    """Emit register-resident HAD8 or HAD6_PK block unpack -> (ir, f32_v0, f32_v1) in Hadamard space."""
    sc_base = WIRE_CODEC_PAGE_SPEC[codec][2] // 4
    ld32_sc = (
        f"call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %{pfx}_scp) #9"
        if coherent else f"load i32, i32 addrspace(1)* %{pfx}_scp, align 4"
    )
    sc_ir = f"""  %{pfx}_is0s = icmp eq i32 %lane, 0
  br i1 %{pfx}_is0s, label %{pfx}_scl, label %{pfx}_scz
{pfx}_scl:
  %{pfx}_sco = add nuw i32 {sc_base}, {b_var}
  %{pfx}_sco64 = zext i32 %{pfx}_sco to i64
  %{pfx}_scp = getelementptr inbounds i32, i32 addrspace(1)* {src_i32}, i64 %{pfx}_sco64
  %{pfx}_sci = {ld32_sc}
  %{pfx}_scf0 = bitcast i32 %{pfx}_sci to float
  br label %{pfx}_scm
{pfx}_scz:
  br label %{pfx}_scm
{pfx}_scm:
  %{pfx}_sc_in = phi float [ %{pfx}_scf0, %{pfx}_scl ], [ 0.000000e+00, %{pfx}_scz ]
  %{pfx}_sc = call fast float @air.simd_max.f32(float %{pfx}_sc_in) #15
"""
    if codec == "had8":
        ld32_d = (
            f"call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %{pfx}_sp32) #9"
            if coherent else f"load i32, i32 addrspace(1)* %{pfx}_sp32, align 4"
        )
        ir = f"""{sc_ir}  %{pfx}_evn = and i32 %lane, 1
  %{pfx}_do32 = icmp eq i32 %{pfx}_evn, 0
  br i1 %{pfx}_do32, label %{pfx}_ld, label %{pfx}_ldz
{pfx}_ld:
  %{pfx}_b16 = shl nuw i32 {b_var}, 4
  %{pfx}_l2 = lshr i32 %lane, 1
  %{pfx}_o32 = add nuw i32 %{pfx}_b16, %{pfx}_l2
  %{pfx}_o32_64 = zext i32 %{pfx}_o32 to i64
  %{pfx}_sp32 = getelementptr inbounds i32, i32 addrspace(1)* {src_i32}, i64 %{pfx}_o32_64
  %{pfx}_w32 = {ld32_d}
  %{pfx}_wlo = and i32 %{pfx}_w32, 65535
  %{pfx}_whi = lshr i32 %{pfx}_w32, 16
  br label %{pfx}_ldm
{pfx}_ldz:
  br label %{pfx}_ldm
{pfx}_ldm:
  %{pfx}_lo = phi i32 [ %{pfx}_wlo, %{pfx}_ld ], [ 0, %{pfx}_ldz ]
  %{pfx}_hi = phi i32 [ %{pfx}_whi, %{pfx}_ld ], [ 0, %{pfx}_ldz ]
  %{pfx}_hn = or i32 %{pfx}_hi, 1065353216
  %{pfx}_hf = bitcast i32 %{pfx}_hn to float
  %{pfx}_hxf = call fast float @air.simd_shuffle_xor.f32(float %{pfx}_hf, i16 1) #15
  %{pfx}_hxi = bitcast float %{pfx}_hxf to i32
  %{pfx}_hx = and i32 %{pfx}_hxi, 65535
  %{pfx}_pk32 = select i1 %{pfx}_do32, i32 %{pfx}_lo, i32 %{pfx}_hx
  %{pfx}_pk = trunc i32 %{pfx}_pk32 to i16
  %{pfx}_lo8 = trunc i16 %{pfx}_pk to i8
  %{pfx}_hi16 = ashr i16 %{pfx}_pk, 8
  %{pfx}_hi8 = trunc i16 %{pfx}_hi16 to i8
  %{pfx}_f0 = sitofp i8 %{pfx}_lo8 to float
  %{pfx}_f1 = sitofp i8 %{pfx}_hi8 to float
  %{pfx}_v0 = fmul fast float %{pfx}_f0, %{pfx}_sc
  %{pfx}_v1 = fmul fast float %{pfx}_f1, %{pfx}_sc
"""
        return ir, f"%{pfx}_v0", f"%{pfx}_v1"
    ld16_d = (
        f"call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %{pfx}_sp16) #9"
        if coherent else f"load i16, i16 addrspace(1)* %{pfx}_sp16, align 2"
    )
    ir = f"""{sc_ir}  %{pfx}_q = and i32 %lane, 3
  %{pfx}_g = lshr i32 %lane, 2
  %{pfx}_rd = icmp ult i32 %{pfx}_q, 3
  br i1 %{pfx}_rd, label %{pfx}_rdo, label %{pfx}_rdz
{pfx}_rdo:
  %{pfx}_b24 = mul nuw i32 {b_var}, 24
  %{pfx}_g3 = mul nuw i32 %{pfx}_g, 3
  %{pfx}_bg = add nuw i32 %{pfx}_b24, %{pfx}_g3
  %{pfx}_o16 = add nuw i32 %{pfx}_bg, %{pfx}_q
  %{pfx}_o16_64 = zext i32 %{pfx}_o16 to i64
  %{pfx}_sp16 = getelementptr inbounds i16, i16 addrspace(1)* {src_i16}, i64 %{pfx}_o16_64
  %{pfx}_h16 = {ld16_d}
  %{pfx}_h32 = zext i16 %{pfx}_h16 to i32
  br label %{pfx}_rdm
{pfx}_rdz:
  br label %{pfx}_rdm
{pfx}_rdm:
  %{pfx}_hv = phi i32 [ %{pfx}_h32, %{pfx}_rdo ], [ 0, %{pfx}_rdz ]
  %{pfx}_hn = or i32 %{pfx}_hv, 1065353216
  %{pfx}_hf = bitcast i32 %{pfx}_hn to float
  %{pfx}_hx1f = call fast float @air.simd_shuffle_xor.f32(float %{pfx}_hf, i16 1) #15
  %{pfx}_hx3f = call fast float @air.simd_shuffle_xor.f32(float %{pfx}_hx1f, i16 2) #15
  %{pfx}_hx1i = bitcast float %{pfx}_hx1f to i32
  %{pfx}_hx3i = bitcast float %{pfx}_hx3f to i32
  %{pfx}_hx1 = and i32 %{pfx}_hx1i, 65535
  %{pfx}_hx3 = and i32 %{pfx}_hx3i, 65535
  %{pfx}_p0 = and i32 %{pfx}_hv, 4095
  %{pfx}_p1a = lshr i32 %{pfx}_hx1, 12
  %{pfx}_p1b = and i32 %{pfx}_hv, 255
  %{pfx}_p1bs = shl nuw i32 %{pfx}_p1b, 4
  %{pfx}_p1 = or i32 %{pfx}_p1a, %{pfx}_p1bs
  %{pfx}_p2a = lshr i32 %{pfx}_hx3, 8
  %{pfx}_p2b = and i32 %{pfx}_hv, 15
  %{pfx}_p2bs = shl nuw i32 %{pfx}_p2b, 8
  %{pfx}_p2 = or i32 %{pfx}_p2a, %{pfx}_p2bs
  %{pfx}_p3 = lshr i32 %{pfx}_hx1, 4
  %{pfx}_is0 = icmp eq i32 %{pfx}_q, 0
  %{pfx}_is1 = icmp eq i32 %{pfx}_q, 1
  %{pfx}_is2 = icmp eq i32 %{pfx}_q, 2
  %{pfx}_p23 = select i1 %{pfx}_is2, i32 %{pfx}_p2, i32 %{pfx}_p3
  %{pfx}_p123 = select i1 %{pfx}_is1, i32 %{pfx}_p1, i32 %{pfx}_p23
  %{pfx}_pv = select i1 %{pfx}_is0, i32 %{pfx}_p0, i32 %{pfx}_p123
  %{pfx}_u0 = and i32 %{pfx}_pv, 63
  %{pfx}_u1s = lshr i32 %{pfx}_pv, 6
  %{pfx}_u1 = and i32 %{pfx}_u1s, 63
  %{pfx}_q0 = sub nsw i32 %{pfx}_u0, 31
  %{pfx}_q1 = sub nsw i32 %{pfx}_u1, 31
  %{pfx}_f0 = sitofp i32 %{pfx}_q0 to float
  %{pfx}_f1 = sitofp i32 %{pfx}_q1 to float
  %{pfx}_v0 = fmul fast float %{pfx}_f0, %{pfx}_sc
  %{pfx}_v1 = fmul fast float %{pfx}_f1, %{pfx}_sc
"""
    return ir, f"%{pfx}_v0", f"%{pfx}_v1"


def _emit_compressed_stage_kick_ir(
    kick_name: str, *, wire_codec: str, sharded_tx: bool, sync_contract: Any = None,
) -> tuple[AirKernelSpec, str]:
    bpp = WIRE_CODEC_PAGE_SPEC[wire_codec][0]
    fw_ir, za, zb = _emit_fwht64_ssa("%a0", "%a1", "%lane", "kfw", apply_sign=True)
    pk_ir = _emit_had_pack_block_ir(wire_codec, za, zb, "%tx_p16", "%tx_p32", "%b", "kpk")
    rad_ir = _emit_rad_sign_hoist(_RAD_SIGN_MASK)
    if not sharded_tx:
        k_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", "bfloat", "SRC"),
            ("buf_rw", "i64", "TX"),
            ("buf_rw", "i64", "pub_ring"),
            ("buf_rw", "i32", "pub_done"),
            ("buf_r", "i32", "pub_cfg"),
            ("tid", "", "tid"),
            ("group_u1", "", "group"),
        )
        sig = f"bfloat addrspace(1)* nocapture noundef readonly %SRC, i64 addrspace(1)* noundef %TX, i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* nocapture noundef readonly %pub_cfg, i32 noundef %tid, i32 noundef %group"
        base_calc = f"""  %telp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 3
  %tot_el = load i32, i32 addrspace(1)* %telp, align 4
  %tot_el64 = zext i32 %tot_el to i64
  %pg64 = zext i32 %group to i64
  %src_sh_base = add nuw i64 0, 0
  %blk_pg_base = mul nuw i64 %pg64, {bpp}
"""
    else:
        k_args = (
            ("buf_r", "bfloat", "SRC"),
            ("buf_rw", "i64", "TX"),
            ("buf_rw", "i64", "pub_ring"),
            ("buf_rw", "i32", "pub_done"),
            ("buf_r", "i32", "pub_cfg"),
            ("buf_r", "i32", "await_cfg"),
            ("tid", "", "tid"),
            ("group_u1", "", "group"),
        )
        sig = f"bfloat addrspace(1)* nocapture noundef readonly %SRC, i64 addrspace(1)* noundef %TX, i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* nocapture noundef readonly %pub_cfg, i32 addrspace(1)* nocapture noundef readonly %await_cfg, i32 noundef %tid, i32 noundef %group"
        base_calc = f"""  %spp_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 5
  %sh_pg = load i32, i32 addrspace(1)* %spp_p, align 4
  %shb_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 6
  %sh_b = load i32, i32 addrspace(1)* %shb_p, align 4
  %tot_el = lshr i32 %sh_b, 1
  %tot_el64 = zext i32 %tot_el to i64
  %sh_id = udiv i32 %group, %sh_pg
  %pg_in = urem i32 %group, %sh_pg
  %sh_id64 = zext i32 %sh_id to i64
  %pg_in64 = zext i32 %pg_in to i64
  %pg64 = zext i32 %group to i64
  %src_sh_base = mul nuw i64 %sh_id64, %tot_el64
  %blk_pg_base = mul nuw i64 %pg_in64, {bpp}
"""
    ir = f"""
define void @{kick_name}({sig}) local_unnamed_addr #0 {{
entry:
  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %lane2 = shl nuw i32 %lane, 1
  %lane2_64 = zext i32 %lane2 to i64
{rad_ir}
{base_calc}  %tx_pg_off64 = shl nuw i64 %pg64, 9
  %tx_p64 = getelementptr inbounds i64, i64 addrspace(1)* %TX, i64 %tx_pg_off64
  %tx_p16 = bitcast i64 addrspace(1)* %tx_p64 to i16 addrspace(1)*
  %tx_p32 = bitcast i64 addrspace(1)* %tx_p64 to i32 addrspace(1)*
  br label %bh
bh:
  %b = phi i32 [ %sg, %entry ], [ %bn, %bl ]
  %bok = icmp ult i32 %b, {bpp}
  br i1 %bok, label %bb, label %bx
bb:
  %b64 = zext i32 %b to i64
  %gblk = add nuw i64 %blk_pg_base, %b64
  %ebase = shl nuw i64 %gblk, 6
  %e0 = add nuw i64 %ebase, %lane2_64
  %e1 = or i64 %e0, 1
  %ok0 = icmp ult i64 %e0, %tot_el64
  %ok1 = icmp ult i64 %e1, %tot_el64
  %any_ok = icmp ult i64 %ebase, %tot_el64
  br i1 %any_ok, label %ld0, label %bx
ld0:
  br i1 %ok0, label %ld0_t, label %ld0_f
ld0_t:
  %sidx0 = add nuw i64 %src_sh_base, %e0
  %sp0 = getelementptr inbounds bfloat, bfloat addrspace(1)* %SRC, i64 %sidx0
  %sb0 = load bfloat, bfloat addrspace(1)* %sp0, align 2
  %sf0 = fpext bfloat %sb0 to float
  br label %ld0_m
ld0_f:
  br label %ld0_m
ld0_m:
  %a0 = phi float [ %sf0, %ld0_t ], [ 0.000000e+00, %ld0_f ]
  br i1 %ok1, label %ld1_t, label %ld1_f
ld1_t:
  %sidx1 = add nuw i64 %src_sh_base, %e1
  %sp1 = getelementptr inbounds bfloat, bfloat addrspace(1)* %SRC, i64 %sidx1
  %sb1 = load bfloat, bfloat addrspace(1)* %sp1, align 2
  %sf1 = fpext bfloat %sb1 to float
  br label %ld1_m
ld1_f:
  br label %ld1_m
ld1_m:
  %a1 = phi float [ %sf1, %ld1_t ], [ 0.000000e+00, %ld1_f ]
{fw_ir}
{pk_ir}  br label %bl
bl:
  %bn = add nuw i32 %b, 8
  br label %bh
bx:
{_emit_air_pub_epilogue_ir('%group', pfx='akpub', sync_contract=sync_contract)}  ret void
}}
"""
    return AirKernelSpec(kick_name, "air_dyn", 256, k_args), ir


def _emit_stage_kick_ir(kick_name: str, *, sharded_tx: bool, sync_contract: Any = None) -> tuple[AirKernelSpec, str]:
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
{_emit_air_pub_epilogue_ir('%group', pfx='akpub', sync_contract=sync_contract)}  ret void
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
{_emit_air_pub_epilogue_ir('%group', pfx='akpub', sync_contract=sync_contract)}  ret void
}}
"""
    return AirKernelSpec(kick_name, "air_dyn", 32, k_args), ir


def _emit_cfg_epoch_ir(fields: Sequence[tuple[int, str]]) -> str:
    lines = []
    for idx, var in ((0, "ep_lo"), (1, "ep_hi"), *fields):
        lines.append(f"  %c{idx}p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 {idx}")
        lines.append(f"  %{var} = load i32, i32 addrspace(1)* %c{idx}p, align 4")
    lines.extend((
        "  %eplo64 = zext i32 %ep_lo to i64",
        "  %ephi64 = zext i32 %ep_hi to i64",
        "  %ephish = shl nuw i64 %ephi64, 32",
        "  %exp_ep = or i64 %eplo64, %ephish",
    ))
    return "\n".join(lines) + "\n"


def _emit_trailer_spin_ir(*, mode: str, bounded: bool, barrier_order: str = "wg_then_fence") -> str:
    spin_tail = (
        "  %sp_n = add nuw i32 %sp, 1\n"
        + ("  %sp_more = icmp ult i32 %sp_n, 33554432\n  br i1 %sp_more, label %spin_h, label %aw_done\n" if bounded else "  br label %spin_h\n")
    )
    if mode == "all_peers":
        hdr = (
            "  %is0 = icmp eq i32 %tid, 0\n  br i1 %is0, label %aw_h, label %aw_sync\n"
            "aw_h:\n  %ap = phi i32 [ 0, %entry ], [ %ap_n, %aw_done ]\n"
            "  %ap_ok = icmp ult i32 %ap, %n_peers\n  br i1 %ap_ok, label %aw_b, label %aw_sync\n"
            "aw_b:\n  %ps_base = mul nuw i32 %ap, %sh_pg\n  %ps_idx = add nuw i32 %ps_base, %group\n"
            "  %ps64 = zext i32 %ps_idx to i64\n  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %ps64\n"
            "  %sl_id = load i32, i32 addrspace(1)* %psp, align 4\n"
            "  %pm = mul nuw i32 %ap, %spp\n  %tslot = add nuw i32 %pm, %sl_id\n"
            "  %ts64 = zext i32 %tslot to i64\n"
        )
        done_blk = "aw_done:\n  %ap_n = add nuw i32 %ap, 1\n  br label %aw_h\n"
    elif mode == "gather_peer":
        hdr = (
            "  %is0 = icmp eq i32 %tid, 0\n  %need_aw = xor i1 %is_self, true\n  %do_aw = and i1 %is0, %need_aw\n"
            "  br i1 %do_aw, label %aw_b, label %aw_sync\n"
            "aw_b:\n  %ps_base = mul nuw i32 %p_idx, %sh_pg\n  %ps_idx = add nuw i32 %ps_base, %pg_in\n"
            "  %pgi64 = zext i32 %ps_idx to i64\n  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %pgi64\n"
            "  %sl_id = load i32, i32 addrspace(1)* %psp, align 4\n"
            "  %pm = mul nuw i32 %p_idx, %spp\n  %tslot = add nuw i32 %pm, %sl_id\n"
            "  %ts64 = zext i32 %tslot to i64\n"
        )
        done_blk = "aw_done:\n  br label %aw_sync\n"
    else:
        hdr = (
            "  %is0 = icmp eq i32 %tid, 0\n  br i1 %is0, label %aw_b, label %aw_sync\n"
            "aw_b:\n  %ps64 = zext i32 %group to i64\n  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %ps64\n"
            "  %sl_id = load i32, i32 addrspace(1)* %psp, align 4\n  %ts64 = zext i32 %sl_id to i64\n"
        )
        done_blk = "aw_done:\n  br label %aw_sync\n"
    bar = (
        "  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n  call void @air.wg.barrier(i32 1, i32 2) #15\n"
        if barrier_order == "fence_then_wg"
        else "  call void @air.wg.barrier(i32 2, i32 1) #15\n  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
    )
    return (
        f"{hdr}  %tq64 = shl nuw i64 %ts64, 3\n"
        "  %tp = getelementptr inbounds i64, i64 addrspace(1)* %RX_TRAILERS, i64 %tq64\n  br label %spin_h\n"
        "spin_h:\n  %sp = phi i32 [ 0, %aw_b ], [ %sp_n, %spin_st ]\n"
        "  %tv = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %tp) #9\n"
        "  %hit = icmp uge i64 %tv, %exp_ep\n  br i1 %hit, label %aw_done, label %spin_c\n"
        "spin_c:\n  %spm = and i32 %sp, 3\n  %spf = icmp eq i32 %spm, 0\n  br i1 %spf, label %spin_fn, label %spin_st\n"
        "spin_fn:\n  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n  br label %spin_st\n"
        f"spin_st:\n{spin_tail}{done_blk}aw_sync:\n{bar}"
    )


def _emit_fold_abi_signature(
    out_ty: str, *, local_cached: bool, multi_peer: bool, chain_pub: bool,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    li_k = "buf_r" if local_cached else "buf_rw"
    li_p = "i64 addrspace(1)* nocapture noundef readonly %LOCAL_IN" if local_cached else "i64 addrspace(1)* noundef %LOCAL_IN"
    o_k = "buf_rw" if chain_pub else "buf_w"
    o_p = f"{out_ty} addrspace(1)* noundef %OUT" if chain_pub else f"{out_ty} addrspace(1)* nocapture noundef writeonly %OUT"
    rx_nm, rx_k = ("RX_PEER_VA", "buf_r") if multi_peer else ("RX_DATA_0", "buf_rw")
    rx_p = f"i64 addrspace(1)* {'nocapture noundef readonly ' if multi_peer else 'noundef '}%{rx_nm}"
    args: list[tuple[str, str, str]] = [
        ("buf_rw", "i64", "RX_TRAILERS"), (li_k, "i64", "LOCAL_IN"), (o_k, out_ty, "OUT"),
        ("buf_r", "i32", "PAGE_SLOT"), ("buf_r", "i32", "CFG"), (rx_k, "i64", rx_nm),
    ]
    params: list[str] = [
        "i64 addrspace(1)* noundef %RX_TRAILERS", li_p, o_p,
        "i32 addrspace(1)* nocapture noundef readonly %PAGE_SLOT",
        "i32 addrspace(1)* nocapture noundef readonly %CFG", rx_p,
    ]
    if chain_pub:
        args.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
        params.extend(["i64 addrspace(1)* noundef %pub_ring", "i32 addrspace(1)* noundef %pub_done", "i32 addrspace(1)* nocapture noundef readonly %pub_cfg"])
    args.extend([("tid", "", "tid"), ("group_u1", "", "group")])
    params.extend(["i32 noundef %tid", "i32 noundef %group"])
    return args, params


def _emit_bfloat_guarded_store_pair(iz0: str, iz1: str) -> str:
    return (
        f"  %ov0 = fmul fast float {iz0}, %rs0\n  %ov1 = fmul fast float {iz1}, %rs1\n"
        "  br i1 %ok0, label %st0_t, label %st0_e\nst0_t:\n  %ob0 = fptrunc float %ov0 to bfloat\n"
        "  %op0 = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 %e0\n"
        "  store bfloat %ob0, bfloat addrspace(1)* %op0, align 2\n  br label %st0_e\nst0_e:\n"
        "  br i1 %ok1, label %st1_t, label %st1_e\nst1_t:\n  %ob1 = fptrunc float %ov1 to bfloat\n"
        "  %op1 = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 %e1\n"
        "  store bfloat %ob1, bfloat addrspace(1)* %op1, align 2\n  br label %st1_e\nst1_e:\n"
    )


def _emit_dual_width_copy_ir(
    *, out_ty: str, is_gather: bool, is_rx: bool, local_cached: bool, multi_peer: bool, chain_pub: bool,
) -> str:
    def _coh(w: int, ptr: str, dst: str, cached: bool) -> str:
        al = w // 8
        return f"  {dst} = load i{w}, i{w} addrspace(1)* {ptr}, align {al}" if cached else f"  {dst} = call i{w} @air.load.system_coherent.volatile.i{w}.p1i{w}(i{w} addrspace(1)* noundef align {al} {ptr}) #9"

    def _st(w: int, val: str, ptr: str) -> str:
        al = w // 8
        return f"  call void @air.store.system_coherent.volatile.i{w}.p1i{w}(i{w} {val}, i{w} addrspace(1)* noundef align {al} {ptr}) #9" if chain_pub else f"  store i{w} {val}, i{w} addrspace(1)* {ptr}, align {al}"

    def _rx_ld(w: int, idx: str, dst: str, sfx: str) -> str:
        sh = 3 if w == 64 else 1
        if not multi_peer:
            bc = "" if w == 64 else f"  %rx16_{sfx} = bitcast i64 addrspace(1)* %RX_DATA_0 to i16 addrspace(1)*\n"
            base = "%RX_DATA_0" if w == 64 else f"%rx16_{sfx}"
            return f"{bc}  %rp{w}_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {base}, i64 {idx}\n{_coh(w, f'%rp{w}_{sfx}', dst, False)}"
        return (
            f"  %p64_{sfx} = zext i32 %p_idx to i64\n  %vap_{sfx} = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 %p64_{sfx}\n"
            f"  %pbase_{sfx} = load i64, i64 addrspace(1)* %vap_{sfx}, align 8\n  %sb_{sfx} = shl nuw i64 {idx}, {sh}\n"
            f"  %rva_{sfx} = add i64 %pbase_{sfx}, %sb_{sfx}\n  %rp{w}_{sfx} = inttoptr i64 %rva_{sfx} to i{w} addrspace(1)*\n"
            f"{_coh(w, f'%rp{w}_{sfx}', dst, False)}"
        )

    blocks = []
    for w, n_it, sh_b_shift, pg_shift, sfx in ((64, 16, 3, 9, "6"), (16, 64, 1, 11, "2")):
        idx_v, lim_v, dst_i, out_p = f"%src_{sfx}", f"%lim_{sfx}", f"%dst_{sfx}", f"%out_{sfx}"
        bc_loc = "" if w == 64 else f"  %loc16_{sfx} = bitcast i64 addrspace(1)* %LOCAL_IN to i16 addrspace(1)*\n"
        loc_base = "%LOCAL_IN" if w == 64 else f"%loc16_{sfx}"
        if is_gather:
            init_off, pg_src = f"  %dsh_{sfx} = mul nuw i64 %sr64, {lim_v}\n", "%pgi64_c"
            load_body = (
                f"  br i1 %is_self, label %cp{w}_loc, label %cp{w}_rx\n"
                f"cp{w}_loc:\n  %lp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {loc_base}, i64 {idx_v}\n{_coh(w, f'%lp_{sfx}', f'%lv_{sfx}', local_cached)}\n  br label %cp{w}_st\n"
                f"cp{w}_rx:\n{_rx_ld(w, idx_v, f'%rv_{sfx}', sfx)}\n  br label %cp{w}_st\n"
                f"cp{w}_st:\n  %val_{sfx} = phi i{w} [ %lv_{sfx}, %cp{w}_loc ], [ %rv_{sfx}, %cp{w}_rx ]\n"
                f"  {dst_i} = add nuw i64 %dsh_{sfx}, {idx_v}\n"
            )
        else:
            init_off, pg_src = "", "%fpg64"
            ld_ir = _rx_ld(w, idx_v, f"%val_{sfx}", sfx) if is_rx else f"  %lp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {loc_base}, i64 {idx_v}\n{_coh(w, f'%lp_{sfx}', f'%val_{sfx}', local_cached)}"
            load_body = f"{ld_ir}\n  {dst_i} = add nuw i64 {idx_v}, 0\n"
        blocks.append(
            f"cp{w}_init:\n  %shn_{sfx} = lshr i32 %tot_b, {sh_b_shift}\n  {lim_v} = zext i32 %shn_{sfx} to i64\n"
            f"{init_off}  %pg_{sfx} = shl nuw i64 {pg_src}, {pg_shift}\n"
            f"  {out_p} = bitcast {out_ty} addrspace(1)* %OUT to i{w} addrspace(1)*\n{bc_loc}  br label %cp{w}_h\n"
            f"cp{w}_h:\n  %it_{sfx} = phi i32 [ 0, %cp{w}_init ], [ %itn_{sfx}, %cp{w}_l ]\n"
            f"  %ok_{sfx} = icmp ult i32 %it_{sfx}, {n_it}\n  br i1 %ok_{sfx}, label %cp{w}_b, label %done_all\n"
            f"cp{w}_b:\n  %its_{sfx} = shl nuw i32 %it_{sfx}, 5\n  %q_{sfx} = or i32 %its_{sfx}, %tid\n"
            f"  %q64_{sfx} = zext i32 %q_{sfx} to i64\n  {idx_v} = add nuw i64 %pg_{sfx}, %q64_{sfx}\n"
            f"  %in_{sfx} = icmp ult i64 {idx_v}, {lim_v}\n  br i1 %in_{sfx}, label %cp{w}_go, label %cp{w}_l\n"
            f"cp{w}_go:\n{load_body}  %dp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {out_p}, i64 {dst_i}\n"
            f"{_st(w, f'%val_{sfx}', f'%dp_{sfx}')}\n  br label %cp{w}_l\n"
            f"cp{w}_l:\n  %itn_{sfx} = add nuw i32 %it_{sfx}, 1\n  br label %cp{w}_h\n"
        )
    return "".join(blocks)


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
    wire_codec: str = "bf16",
    sync_contract: Any = None,
    validate: bool = True,
) -> tuple[bytes, tuple[str, str]]:
    """Compile the singular SPEC-09 AOT stage-kick + await kernel for ALL collectives, codecs & world sizes (2..32)."""
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    is_f32 = str(dtype).strip().lower() in ("f32", "fp32", "float32")
    mk = str(monoid_kind).strip().lower()
    if mk not in ("c0_sum", "c0_max", "c0_min", "overwrite"):
        raise ValueError(f"Unsupported AOT monoid_kind={monoid_kind!r}")
    if await_mode not in ("reduce", "gather", "copy_rx", "copy_local"):
        raise ValueError(f"Unsupported AOT await_mode={await_mode!r}")
    wc = str(wire_codec or "bf16").strip().lower()
    if wc not in WIRE_CODEC_PAGE_SPEC:
        raise ValueError(f"Unsupported AOT wire_codec={wire_codec!r}")
    if is_f32 or (await_mode == "reduce" and mk != "c0_sum") or await_mode in ("gather", "copy_local"):
        wc = "bf16"
    np_int = max(0, int(n_peers))
    multi_peer = np_int >= 2
    out_ty = "float" if is_f32 else "bfloat"
    tag = (
        f"aot_{await_mode}_{'f32' if is_f32 else 'bf16'}_{mk}_{wc}"
        f"_{'mp' if multi_peer else f'p{np_int}'}"
        f"{'_lc' if local_cached else ''}{'_stx' if sharded_tx else ''}{'_cp' if chain_pub else ''}"
    )
    kick_name, fold_name = f"air_mesh0_aot_stage_kick_{tag}", f"air_mesh0_aot_await_{tag}"
    chain_ir = _emit_air_pub_epilogue_ir("%group", pfx="afpub", sync_contract=sync_contract) if chain_pub else ""

    if wc in ("had8", "had6_pk"):
        bpp = WIRE_CODEC_PAGE_SPEC[wc][0]
        sp_kick, ir_kick = _emit_compressed_stage_kick_ir(kick_name, wire_codec=wc, sharded_tx=sharded_tx, sync_contract=sync_contract)
        f_args_c, f_params_c = _emit_fold_abi_signature("i64" if chain_pub else "bfloat", local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub)
        rad_ir = _emit_rad_sign_hoist(_RAD_SIGN_MASK)
        if await_mode == "reduce":
            if local_cached:
                lfw_ir, l0_v, l1_v = _emit_fwht64_ssa("%la0", "%la1", "%lane", "lfw", apply_sign=True)
                loc_init_ir = (
                    "  %loc_bf = bitcast i64 addrspace(1)* %LOCAL_IN to bfloat addrspace(1)*\n"
                    + "".join(
                        f"  br i1 %ok{k}, label %lld{k}_t, label %lld{k}_f\nlld{k}_t:\n"
                        f"  %lsp{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %loc_bf, i64 %e{k}\n"
                        f"  %lsb{k} = load bfloat, bfloat addrspace(1)* %lsp{k}, align 2\n  %lsf{k} = fpext bfloat %lsb{k} to float\n"
                        f"  br label %lld{k}_m\nlld{k}_f:\n  br label %lld{k}_m\nlld{k}_m:\n"
                        f"  %la{k} = phi float [ %lsf{k}, %lld{k}_t ], [ 0.000000e+00, %lld{k}_f ]\n" for k in (0, 1)
                    ) + f"{lfw_ir}\n"
                )
            else:
                loc_init_ir, l0_v, l1_v = _emit_had_unpack_block_ir(wc, "%loc_p16", "%loc_p32", "%b", "lu", coherent=False)
            if not multi_peer:
                ru_ir, r0_v, r1_v = _emit_had_unpack_block_ir(wc, "%rx0_p16", "%rx0_p32", "%b", "ru0", coherent=True)
                peer_fold_ir = f"{ru_ir}  %sum0 = fadd fast float {l0_v}, {r0_v}\n  %sum1 = fadd fast float {l1_v}, {r1_v}\n"
                rx_ptr_setup = "  %rx0_p64 = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %pg_qoff\n  %rx0_p16 = bitcast i64 addrspace(1)* %rx0_p64 to i16 addrspace(1)*\n  %rx0_p32 = bitcast i64 addrspace(1)* %rx0_p64 to i32 addrspace(1)*\n"
            else:
                ru_ir, r0_v, r1_v = _emit_had_unpack_block_ir(wc, "%rxp_p16", "%rxp_p32", "%b", "rup", coherent=True)
                peer_fold_ir = (
                    f"  br label %pf_h\npf_h:\n  %fp = phi i32 [ 0, %loc_dn ], [ %fp_n, %pf_l ]\n"
                    f"  %sum0 = phi float [ {l0_v}, %loc_dn ], [ %n0, %pf_l ]\n  %sum1 = phi float [ {l1_v}, %loc_dn ], [ %n1, %pf_l ]\n"
                    "  %fp_ok = icmp ult i32 %fp, %n_peers\n  br i1 %fp_ok, label %pf_b, label %pf_x\npf_b:\n"
                    "  %fp64 = zext i32 %fp to i64\n  %vap = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 %fp64\n"
                    "  %pbase = load i64, i64 addrspace(1)* %vap, align 8\n  %rva = add i64 %pbase, %pg_boff\n"
                    "  %rxp_p16 = inttoptr i64 %rva to i16 addrspace(1)*\n  %rxp_p32 = inttoptr i64 %rva to i32 addrspace(1)*\n"
                    f"{ru_ir}  %n0 = fadd fast float %sum0, {r0_v}\n  %n1 = fadd fast float %sum1, {r1_v}\n  br label %pf_l\npf_l:\n"
                    "  %fp_n = add nuw i32 %fp, 1\n  br label %pf_h\npf_x:\n"
                )
                rx_ptr_setup = ""
            if chain_pub:
                out_write_ir = _emit_had_pack_block_ir(wc, "%sum0", "%sum1", "%out_p16", "%out_p32", "%b", "cpk")
                out_ptr_setup = "  %out_p64 = getelementptr inbounds i64, i64 addrspace(1)* %OUT, i64 %pg_qoff\n  %out_p16 = bitcast i64 addrspace(1)* %out_p64 to i16 addrspace(1)*\n  %out_p32 = bitcast i64 addrspace(1)* %out_p64 to i32 addrspace(1)*\n"
            else:
                ifw_ir, iz0, iz1 = _emit_fwht64_ssa("%sum0", "%sum1", "%lane", "ifw", apply_sign=False)
                out_write_ir, out_ptr_setup = f"{ifw_ir}\n{_emit_bfloat_guarded_store_pair(iz0, iz1)}", ""
            cfg_ir = _emit_cfg_epoch_ir(((2, "tot_el"), (3, "n_peers"), (4, "spp"), (5, "sh_pg")))
            spin_ir = _emit_trailer_spin_ir(mode="all_peers", bounded=False, barrier_order="fence_then_wg")
            ptr_setup = (
                "  %pg_qoff = shl nuw i64 %pg64, 9\n  %pg_boff = shl nuw i64 %pg64, 12\n"
                "  %loc_p64 = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %pg_qoff\n"
                "  %loc_p16 = bitcast i64 addrspace(1)* %loc_p64 to i16 addrspace(1)*\n"
                f"  %loc_p32 = bitcast i64 addrspace(1)* %loc_p64 to i32 addrspace(1)*\n{rx_ptr_setup}{out_ptr_setup}"
            )
            blk_body = f"{loc_init_ir}  br label %loc_dn\nloc_dn:\n{peer_fold_ir}{out_write_ir}"
        else:
            ru_ir, r0_v, r1_v = _emit_had_unpack_block_ir(wc, "%rx0_p16", "%rx0_p32", "%b", "ru0", coherent=True)
            ifw_ir, iz0, iz1 = _emit_fwht64_ssa(r0_v, r1_v, "%lane", "ifw", apply_sign=False)
            cfg_ir = _emit_cfg_epoch_ir(((2, "tot_el"),))
            spin_ir = _emit_trailer_spin_ir(mode="single_rx", bounded=False, barrier_order="fence_then_wg")
            ptr_setup = (
                "  %pg_boff = shl nuw i64 %pg64, 12\n  %pbase = load i64, i64 addrspace(1)* %RX_PEER_VA, align 8\n"
                "  %rva = add i64 %pbase, %pg_boff\n  %rx0_p16 = inttoptr i64 %rva to i16 addrspace(1)*\n  %rx0_p32 = inttoptr i64 %rva to i32 addrspace(1)*\n"
                if multi_peer else
                "  %pg_qoff = shl nuw i64 %pg64, 9\n  %rx0_p64 = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %pg_qoff\n"
                "  %rx0_p16 = bitcast i64 addrspace(1)* %rx0_p64 to i16 addrspace(1)*\n  %rx0_p32 = bitcast i64 addrspace(1)* %rx0_p64 to i32 addrspace(1)*\n"
            )
            blk_body = f"{ru_ir}{ifw_ir}\n{_emit_bfloat_guarded_store_pair(iz0, iz1)}"
        ir_fold = (
            f"\ndefine void @{fold_name}({', '.join(f_params_c)}) local_unnamed_addr #0 {{\nentry:\n"
            "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n  %lane2_64 = zext i32 %lane2 to i64\n"
            f"{rad_ir}\n{cfg_ir}{spin_ir}  %pg64 = zext i32 %group to i64\n  %blk_pg_base = mul nuw i64 %pg64, {bpp}\n"
            f"  %tot_el64 = zext i32 %tot_el to i64\n{ptr_setup}  br label %bh\n"
            f"bh:\n  %b = phi i32 [ %sg, %aw_sync ], [ %bn, %bl ]\n  %bok = icmp ult i32 %b, {bpp}\n  br i1 %bok, label %bb, label %bx\n"
            "bb:\n  %b64 = zext i32 %b to i64\n  %gblk = add nuw i64 %blk_pg_base, %b64\n  %ebase = shl nuw i64 %gblk, 6\n"
            "  %e0 = add nuw i64 %ebase, %lane2_64\n  %e1 = or i64 %e0, 1\n"
            "  %ok0 = icmp ult i64 %e0, %tot_el64\n  %ok1 = icmp ult i64 %e1, %tot_el64\n  %any_ok = icmp ult i64 %ebase, %tot_el64\n"
            f"  br i1 %any_ok, label %do_b, label %bx\ndo_b:\n{blk_body}  br label %bl\nbl:\n  %bn = add nuw i32 %b, 8\n  br label %bh\nbx:\n{chain_ir}  ret void\n}}\n"
        )
        sp_fold = AirKernelSpec(fold_name, "air_dyn", 256, tuple(f_args_c))
        mb = AirModuleBuilder(resolved, module_name=f"mesh0_aot_{tag}")
        mb._register(sp_kick, ir_kick)
        mb._register(sp_fold, ir_fold)
        return compile_air_metallib(mb.build_ir(), resolved, validate=validate), (kick_name, fold_name)

    sp_kick, ir_kick = _emit_stage_kick_ir(kick_name, sharded_tx=sharded_tx, sync_contract=sync_contract)
    f_args_list, f_params = _emit_fold_abi_signature(out_ty, local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub)

    if await_mode == "reduce":
        n_el = 2 if is_f32 else 4
        local_in_load = "  %lw = load i64, i64 addrspace(1)* %lp, align 8" if local_cached else "  %lw = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %lp) #9"
        lu_ir, lv = _emit_unpack_ir("%lw", "lv", is_f32)
        stores_ir = _emit_pack_store_ir(is_f32, out_ty, coherent_out=chain_pub)
        if not multi_peer:
            ru_ir, rv = _emit_unpack_ir("%rw_0", "rv0", is_f32)
            comb = "\n".join(_emit_comb_ir(lv[k], rv[k], f"%pa{k}", mk) for k in range(n_el))
            fold_body = f"  %rp_0 = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %lqw\n  %rw_0 = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %rp_0) #9\n{ru_ir}\n{comb}\n"
        else:
            ru_ir, rv = _emit_unpack_ir("%rw", "rv", is_f32)
            phis = "\n".join(f"  %pa{k} = phi float [ {lv[k]}, %fl_b ], [ %cb{k}, %pf_l ]" for k in range(n_el))
            comb = "\n".join(_emit_comb_ir(f"%pa{k}", rv[k], f"%cb{k}", mk) for k in range(n_el))
            fold_body = (
                f"  %lqwb = shl nuw i64 %lqw, 3\n  br label %pf_h\npf_h:\n  %fp = phi i32 [ 0, %fl_b ], [ %fp_n, %pf_l ]\n{phis}\n"
                "  %fp_ok = icmp ult i32 %fp, %n_peers\n  br i1 %fp_ok, label %pf_b, label %pf_x\npf_b:\n"
                "  %fp64 = zext i32 %fp to i64\n  %vap = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 %fp64\n"
                "  %pbase = load i64, i64 addrspace(1)* %vap, align 8\n  %rva = add i64 %pbase, %lqwb\n"
                "  %rap = inttoptr i64 %rva to i64 addrspace(1)*\n  %rw = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %rap) #9\n"
                f"{ru_ir}\n{comb}\n  br label %pf_l\npf_l:\n  %fp_n = add nuw i32 %fp, 1\n  br label %pf_h\npf_x:\n"
            )
        ir_fold = (
            f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
            f"{_emit_cfg_epoch_ir(((2, 'tot_el'), (3, 'n_peers'), (4, 'spp'), (5, 'sh_pg')))}"
            f"{_emit_trailer_spin_ir(mode='all_peers', bounded=True)}"
            "  %fpg64 = zext i32 %group to i64\n  %fpg_qw = shl nuw i64 %fpg64, 9\n  %tel64 = zext i32 %tot_el to i64\n  br label %fl_h\n"
            "fl_h:\n  %it = phi i32 [ 0, %aw_sync ], [ %it_n, %fl_l ]\n  %it_ok = icmp ult i32 %it, 16\n  br i1 %it_ok, label %fl_b, label %fl_x\n"
            "fl_b:\n  %fi5 = shl nuw i32 %it, 5\n  %fqin = or i32 %fi5, %tid\n  %fq64 = zext i32 %fqin to i64\n"
            f"  %lqw = add nuw i64 %fpg_qw, %fq64\n  %lp = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %lqw\n{local_in_load}\n{lu_ir}\n{fold_body}"
            f"  %eb = shl nuw i64 %lqw, {1 if is_f32 else 2}\n{stores_ir}\n  br label %fl_l\nfl_l:\n  %it_n = add nuw i32 %it, 1\n  br label %fl_h\nfl_x:\n{chain_ir}  ret void\n}}\n"
        )
    elif await_mode == "gather":
        ir_fold = (
            f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
            f"{_emit_cfg_epoch_ir(((4, 'spp'), (5, 'sh_pg'), (6, 'tot_b'), (7, 'self_r')))}"
            "  %src_r = udiv i32 %group, %sh_pg\n  %pg_in = urem i32 %group, %sh_pg\n"
            "  %is_self = icmp eq i32 %src_r, %self_r\n  %gt_self = icmp ugt i32 %src_r, %self_r\n"
            "  %sub1 = zext i1 %gt_self to i32\n  %p_idx = sub i32 %src_r, %sub1\n"
            f"{_emit_trailer_spin_ir(mode='gather_peer', bounded=True)}"
            "  %sh_m8 = and i32 %tot_b, 7\n  %use_64 = icmp eq i32 %sh_m8, 0\n"
            "  %sr64 = zext i32 %src_r to i64\n  %pgi64_c = zext i32 %pg_in to i64\n  br i1 %use_64, label %cp64_init, label %cp16_init\n"
            f"{_emit_dual_width_copy_ir(out_ty=out_ty, is_gather=True, is_rx=False, local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub)}"
            f"done_all:\n{chain_ir}  ret void\n}}\n"
        )
    else:
        is_rx = await_mode == "copy_rx"
        aw_sec = _emit_trailer_spin_ir(mode="single_rx", bounded=True) if is_rx else "  br label %aw_sync\naw_sync:\n"
        ir_fold = (
            f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
            f"{_emit_cfg_epoch_ir(((6, 'tot_b'),))}{aw_sec}"
            "  %bm8 = and i32 %tot_b, 7\n  %use_64 = icmp eq i32 %bm8, 0\n  %fpg64 = zext i32 %group to i64\n  br i1 %use_64, label %cp64_init, label %cp16_init\n"
            f"{_emit_dual_width_copy_ir(out_ty=out_ty, is_gather=False, is_rx=is_rx, local_cached=local_cached, multi_peer=False, chain_pub=chain_pub)}"
            f"done_all:\n{chain_ir}  ret void\n}}\n"
        )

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
    local_in_buf: Any = None,
    local_in_off: int | None = None,
) -> tuple[tuple[tuple[tuple[int, Any, int], ...], ...], tuple[tuple[tuple[int, Any, int], ...], ...]]:
    """Build per-generation `(kick_gen, fold_gen)` buffer-binding tables for the singular AOT primitive."""
    kick_list: list[tuple[tuple[int, Any, int], ...]] = []
    fold_list: list[tuple[tuple[int, Any, int], ...]] = []
    is_sharded_in = crossing.collective_kind in ("reducescatter", "all_to_all")
    local_in_byte_off = (session.rank * crossing.shard_bytes) if is_sharded_in else 0
    local_tx_byte_off = (session.rank * crossing.pages_per_frame * _MESH_PAGE_BYTES) if is_sharded_in else 0
    loc_b = in_buf if local_in_buf is None else local_in_buf
    loc_o = (in_off + local_in_byte_off) if local_in_off is None else int(local_in_off)
    align_req = 2 if crossing.wire_codec in ("had8", "had6_pk") else 8
    use_in_direct = local_cached and ((loc_o % align_req) == 0)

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
            (1, loc_b, loc_o) if use_in_direct else (1, crossing.tx_bufs[g], local_tx_byte_off),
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
    "WIRE_CODEC_PAGE_SPEC",
    "build_transfer_bindings",
    "compile_mesh0_aot_collective_metallib",
    "wire_codec_pages_for_elems",
]
