# SPDX-License-Identifier: Apache-2.0
"""Singular AOT Static-Schedule Edge-DMA Runtime & AIR Lowerer (SPEC-09).

Lowers all compiled collectives (`allreduce`, `reducescatter`, `allgather`, `all_to_all`,
`broadcast`, `p2p`) across world sizes (2..32), topologies (1-hop + relay), and transports
(`direct-nhi` + `ibv`) onto the singular `mesh_aot_*` static TX/RX descriptor schedule.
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
from .basis_gauge_types import RAD_FWHT64_BASIS

_RAD_SIGN_MASK = (~int(RAD_FWHT64_BASIS.rad_sign_mask)) & ((1 << 64) - 1)
_VALID_COLLECTIVES = frozenset({"allreduce", "reducescatter", "allgather", "all_to_all", "broadcast", "p2p"})
_REDUCE_COLLECTIVES = frozenset({"allreduce", "reducescatter"})
_GATHER_COLLECTIVES = frozenset({"allgather", "all_to_all"})


def wire_codec_pages_for_elems(n_elems: int, wire_codec: str, *, elem_bytes: int = 2) -> int:
    wc = str(wire_codec or "bf16").strip().lower()
    if wc in ("had8", "had6_pk"):
        bpp = WIRE_CODEC_PAGE_SPEC[wc][0]
        return max(1, (max(1, (max(1, int(n_elems)) + 63) // 64) + bpp - 1) // bpp)
    return max(1, (max(1, int(n_elems)) * max(1, int(elem_bytes)) + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)


_u16, _u32, _u64, _f32, _vp, _ci, _cs = (
    ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t,
)


class _MeshHdrPrefix(ctypes.Structure):
    _fields_ = tuple((n, _u32) for n in ("magic", "version", "pgsz", "block", "entries", "node", "streams", "clients")) + tuple(
        (n, _u64) for n in (
            "table_off", "arena_off", "ring_off", "pool_off", "bridge_off", "stream_off", "client_off", "data_off",
            "length", "boot", "bridge_pid", "serial", "attached", "map", "map_off", "map_version", "flat_pages",
        )
    )


class _MeshAotTxOp(ctypes.Structure):
    _fields_ = (("src_page", _u32), ("n_pages", _u16), ("tail_off", _u16), ("tail_page", _u32), ("flags", _u32))


class _MeshAotRxOp(ctypes.Structure):
    _fields_ = (("dst_page", _u32), ("n_pages", _u16), ("tail_off", _u16), ("tail_page", _u32), ("relay_port", _u16), ("relay_tx_op", _u16))


assert ctypes.sizeof(_MeshAotTxOp) == 16 and ctypes.sizeof(_MeshAotRxOp) == 16


class _MeshAotRingInfo(ctypes.Structure):
    _fields_ = (("num_slots", _u32), ("num_ports", _u32), ("base_ptr", _vp), ("map_bytes", _cs), ("port_kick_u64_off", _u32 * _MESH_PORTS))


class _MeshDmaCaps(ctypes.Structure):
    _fields_ = (
        tuple((n, _u32) for n in ("page_bytes", "bulk_stride_pages", "direct_ring_slots", "gpu_ring_slots", "gen_slots", "desc_flush_entries", "max_wrs_per_desc", "lane_wr_depth", "max_row_strips"))
        + (("hop_alpha_us", _f32), ("doorbell_alpha_us", _f32), ("db_gather_alpha_us", _f32), ("gpu_cores", _u32), ("gpu_sram_bytes", _u32))
    )


@dataclass(frozen=True)
class LiveMeshDmaCaps:
    page_bytes: int; bulk_stride_pages: int; direct_ring_slots: int; gpu_ring_slots: int; gen_slots: int
    lane_wr_depth: int; max_row_strips: int; hop_alpha_us: float; doorbell_alpha_us: float; db_gather_alpha_us: float
    is_direct_nhi: bool; is_aot_nhi: bool = True

@dataclass
class _GenStripPlan:
    pushes: tuple[tuple[int, int], ...]  # (port_idx, tx_op_idx)

@dataclass
class DirectRingCrossing:
    crossing_id: int; op_id: str; collective_kind: str; fused_producer_op_id: str | None
    in_bytes: int; out_bytes: int; xfer_bytes: int; shard_bytes: int; total_elems: int
    dtype_str: str; monoid_kind: str; await_mode: str; sharded_tx: bool; has_tx: bool
    tx_pages: int; rx_pages_per_peer: int; pages_per_frame: int; strip_count: int
    expected_tgs_per_strip: int; row_tiles_per_strip: int; n_peers: int; slots_per_peer: int
    tx_bufs: tuple[Any, ...]; rx_bufs: tuple[tuple[Any, ...], ...]; rx_peer_va_bufs: tuple[Any, ...]
    tx_trailer_bufs: tuple[Any, ...]; rx_trailer_bufs: tuple[Any, ...]; pub_cfg_bufs: tuple[Any, ...]
    pub_done_bufs: tuple[Any, ...]; await_cfg_bufs: tuple[Any, ...]; page_slot_buf: Any
    strip_plans: tuple[tuple[_GenStripPlan, ...], ...]; relay_bufs: tuple[Any, ...] = ()
    is_aot_nhi: bool = True; wire_codec: str = "bf16"; sync_contract: Any = None


def _bind_mesh0_aot_symbols(lib: ctypes.CDLL, ctx_ptr_ty: Any) -> None:
    P = ctypes.POINTER
    pu32, pu64, pdma, pri = P(_u32), P(_u64), P(_MeshDmaCaps), P(_MeshAotRingInfo)
    specs: tuple[tuple[str, list[Any], Any, bool], ...] = (
        ("mesh_switch_query_dma_caps", [ctx_ptr_ty, _u32, _u32, _u32, _u32, pdma], None, False),
        ("mesh_switch_query_dma_caps_for_peers", [ctx_ptr_ty, pu32, _u32, _u32, _u32, _u32, _u32, pdma], None, True),
        ("mesh_aot_query_peer_ports", [ctx_ptr_ty, _u32, pu32, pu64, _u32], _ci, False),
        ("mesh_aot_acquire_ports", [ctx_ptr_ty, pu32, _u32, pri], _ci, False),
        ("mesh_aot_unbind_ports", [ctx_ptr_ty, pu32, _u32, pu32], _ci, False),
        ("mesh_aot_flush_ports", [ctx_ptr_ty, pu32, pu32, _u32], _ci, False),
        ("mesh_aot_arm_port", [ctx_ptr_ty, _u32, P(_MeshAotTxOp), _u32, P(_MeshAotRxOp), _u32], _ci, False),
        ("mesh_aot_release_ports", [ctx_ptr_ty, pu32, _u32], None, False),
        ("mesh_coord_open", [ctx_ptr_ty, _ci, _ci, ctypes.c_char_p, _u32], _vp, False),
        ("mesh_coord_node", [_vp, _ci], _u32, False),
        ("mesh_coord_allgather", [_vp, _vp, _vp, _cs, _u32], _ci, False),
        ("mesh_coord_barrier", [_vp, _u32], _ci, False),
        ("mesh_coord_close", [_vp], None, False),
    )
    for name, args, res, opt in specs:
        if not opt or hasattr(lib, name):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, res


def _align_nocopy_region(ptr: int, nbytes: int) -> tuple[int, int, int]:
    aligned = ptr & ~(_MTL_PAGE_ALIGN - 1)
    bias = ptr - aligned
    return aligned, bias, ((bias + nbytes + _MTL_PAGE_ALIGN - 1) // _MTL_PAGE_ALIGN) * _MTL_PAGE_ALIGN


def _derive_comm_id(rank_count: int, graph_sig: str) -> str:
    return f"msg_{hashlib.sha256(f'mesh_solved_w{rank_count}:{graph_sig}'.encode('utf-8')).hexdigest()[:12]}"


def _require_page(buf: Any, label: str) -> int:
    p0 = buf.mesh0_base_page
    if p0 is None:
        raise RuntimeError(f"AOT {label} buffer is not /mesh0-backed")
    return int(p0)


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
        self._device, self._alloc = device, device._mesh0
        self._lib, self._ctx = self._alloc._lib, self._alloc._ctx
        self.rank, self.world_size = int(rank), int(world_size)
        self.gen_slots, self.total_crossings, self.timeout_ms = max(2, int(gen_slots)), max(1, int(total_crossings)), int(timeout_ms)
        self._closed = self._aot_acquired = self._aot_armed = False
        self._coord, self.aot_nhi = 0, True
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
        self.self_node, self.flat_pages = int(hdr.node), int(hdr.flat_pages)
        ctx_ref = ctypes.byref(self._ctx)

        cid = (comm_id or _derive_comm_id(self.world_size, graph_sig)).encode("utf-8")
        c_ptr = int(self._lib.mesh_coord_open(ctx_ref, self.rank, self.world_size, cid, self.timeout_ms) or 0)
        if not c_ptr:
            self.close()
            raise RuntimeError(f"mesh_coord_open failed (rank={self.rank}, world_size={self.world_size}, comm={cid!r})")
        self._coord = c_ptr
        self.rank_nodes = tuple(int(self._lib.mesh_coord_node(self._coord, r)) for r in range(self.world_size))
        self.peer_ranks = tuple(r for r in range(self.world_size) if r != self.rank)
        self.peer_nodes = tuple(self.rank_nodes[r] for r in self.peer_ranks)

        raw_caps = _MeshDmaCaps()
        if self.peer_nodes and hasattr(self._lib, "mesh_switch_query_dma_caps_for_peers"):
            pn_arr = (_u32 * len(self.peer_nodes))(*(int(x) for x in self.peer_nodes))
            self._lib.mesh_switch_query_dma_caps_for_peers(ctx_ref, pn_arr, len(self.peer_nodes), self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps))
        else:
            self._lib.mesh_switch_query_dma_caps(ctx_ref, self.gen_slots, _MAX_ROW_STRIPS, int(gpu_cores), 32768, ctypes.byref(raw_caps))

        local_adj, cand_all_ports, seen_p = [0] * self.world_size, [], set()
        for r in self.peer_ranks:
            p_arr, w_arr = (_u32 * _MESH_PORTS)(), (_u64 * _MESH_PORTS)()
            np_found = int(self._lib.mesh_aot_query_peer_ports(ctx_ref, int(self.rank_nodes[r]), p_arr, w_arr, _MESH_PORTS))
            if np_found > 0:
                p_tup = tuple(int(p_arr[i]) for i in range(np_found))
                self._rank_direct_ports[r], local_adj[r] = p_tup, np_found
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

        ri, pa = _MeshAotRingInfo(), (_u32 * len(cand_all_ports))(*cand_all_ports)
        rc = int(self._lib.mesh_aot_acquire_ports(ctx_ref, pa, len(cand_all_ports), ctypes.byref(ri)))
        acq_ok = self._allgather_u32([1 if rc == 0 else 0])
        if not all(v[0] == 1 for v in acq_ok):
            if rc == 0:
                self._lib.mesh_aot_release_ports(ctx_ref, pa, len(cand_all_ports))
            self.close()
            raise RuntimeError(f"mesh_aot_acquire_ports failed across ranks (local rc={rc}, all={acq_ok})")

        self._aot_acquired = True
        self._all_aot_ports = tuple(cand_all_ports)
        self.num_slots, self.num_ports = int(ri.num_slots), int(ri.num_ports)
        self.port_u64_off = tuple(int(ri.port_kick_u64_off[p]) for p in range(_MESH_PORTS))
        self.gpu_ring_buf, self.gpu_ring_bias = self._wrap_nocopy(int(ri.base_ptr), int(ri.map_bytes))
        for p in self._all_aot_ports:
            self._port_tx_ops_by_gen[p] = [[] for _ in range(self.gen_slots)]
            self._port_rx_ops_by_gen[p] = [[] for _ in range(self.gen_slots)]

        self.caps = LiveMeshDmaCaps(
            int(raw_caps.page_bytes) or _MESH_PAGE_BYTES, int(raw_caps.bulk_stride_pages) or 8,
            int(raw_caps.direct_ring_slots) or 1024, int(raw_caps.gpu_ring_slots) or 1024,
            int(raw_caps.gen_slots) or self.gen_slots, int(raw_caps.lane_wr_depth) or 64,
            int(raw_caps.max_row_strips) or _MAX_ROW_STRIPS, float(raw_caps.hop_alpha_us),
            float(raw_caps.doorbell_alpha_us), float(raw_caps.db_gather_alpha_us), True, True,
        )

    @property
    def rx_resident_resources(self) -> tuple[Any, int] | None:
        if not self._rx_resident_bufs:
            return None
        if self._rx_resident_cache is None:
            self._rx_resident_cache = ((_vp * len(self._rx_resident_bufs))(*(int(b.handle) for b in self._rx_resident_bufs)), len(self._rx_resident_bufs))
        return self._rx_resident_cache

    def _wrap_nocopy(self, ptr: int, nbytes: int) -> tuple[Any, int]:
        aligned_ptr, bias, map_len = _align_nocopy_region(ptr, nbytes)
        buf = self._device.wrap_nocopy_view(aligned_ptr, map_len)
        self._nocopy_views.append(buf)
        return buf, bias

    def _allgather_u32(self, local_vals: Sequence[int]) -> list[tuple[int, ...]]:
        n = len(local_vals)
        send_buf, recv_buf = (_u32 * n)(*(int(v) for v in local_vals)), (_u32 * (self.world_size * n))()
        rc = int(self._lib.mesh_coord_allgather(self._coord, send_buf, recv_buf, n * 4, self.timeout_ms))
        if rc != 0:
            raise RuntimeError(f"mesh_coord_allgather failed rc={rc}")
        return [tuple(int(recv_buf[r * n + i]) for i in range(n)) for r in range(self.world_size)]

    def _drain_aot_ports(self) -> None:
        if not self._aot_acquired or not self._all_aot_ports:
            return
        n_p = len(self._all_aot_ports)
        pa, rx_armed_arr = (_u32 * n_p)(*self._all_aot_ports), (_u32 * n_p)()
        if (rc := int(self._lib.mesh_aot_unbind_ports(ctypes.byref(self._ctx), pa, n_p, rx_armed_arr))) != 0:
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
            if (rc := int(self._lib.mesh_aot_flush_ports(ctypes.byref(self._ctx), pa, (_u32 * n_p)(*peer_armed), n_p))) != 0:
                raise RuntimeError(f"mesh_aot_flush_ports failed rc={rc}")
        self._aot_armed = False
        self.barrier()

    def build_live_fabric(self, node_arch: Any = None) -> tuple[Any, Any, tuple[int, ...]]:
        """Build the authoritative live ``(InterconnectFabric, DmaDriverCaps, rank_nodes)`` from live ``/mesh0``."""
        from .bridge import probe_live_mesh0_stat
        from .fabric_flow_ir import InterconnectFabric, InterconnectLink, SyncDomain, TransferMechanism
        from .hardware_model import DmaDriverCaps, resolve_node_arch_from_model, resolve_transport_profile

        c = self.caps
        live_caps = DmaDriverCaps(
            int(c.page_bytes), int(c.bulk_stride_pages), int(self.num_slots), int(self.num_slots), int(self.gen_slots),
            int(c.lane_wr_depth), int(c.max_row_strips), max(0.1, float(c.hop_alpha_us)),
            max(0.001, float(c.doorbell_alpha_us)), max(0.5, float(c.db_gather_alpha_us)),
        )
        stat = probe_live_mesh0_stat()
        smap = (stat.get("map") or {}) if (isinstance(stat, dict) and stat.get("up")) else {}
        default_tr = "direct-nhi" if c.is_direct_nhi else "ibv"
        pair_meta: dict[tuple[int, int], tuple[int, str]] = {}
        for e in (smap.get("links") or ()):
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                a, b = int(e[0]), int(e[1])
                bps = int(e[2]) if (len(e) > 2 and e[2] is not None and float(e[2]) > 0.0) else 40_000_000_000
                tr = str(e[3]).strip().lower() if (len(e) > 3 and e[3] is not None and str(e[3]).strip()) else default_tr
                pair_meta[(min(a, b), max(a, b))] = (bps, tr)
        default_bps = 80_000_000_000 if any(v[0] >= 60_000_000_000 for v in pair_meta.values()) else 40_000_000_000
        links, lid = [], 0
        for u in range(self.world_size):
            for v in range(u + 1, self.world_size):
                if (nc := min(int(self._adj[u][v]), int(self._adj[v][u]))) <= 0:
                    continue
                nu, nv = int(self.rank_nodes[u]), int(self.rank_nodes[v])
                bps, tr = pair_meta.get((min(nu, nv), max(nu, nv)), (default_bps, default_tr))
                prof = resolve_transport_profile(bps, tr)
                bw, lat = float(prof.rate_gbs), max(0.1, float(prof.latency_us))
                for ci in range(nc):
                    for s_n, d_n in ((nu, nv), (nv, nu)):
                        links.append(InterconnectLink(f"aot_c{ci:02d}_n{s_n}_to_n{d_n}_{lid}", tr, bw, lat, True, 8, s_n, d_n, 0, 0, bw, bw, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT))
                    lid += 1
        arches: dict[int, Any] = {
            int(nd["id"]): resolve_node_arch_from_model(str(nd["model"]), fallback=node_arch)
            for nd in (smap.get("nodes") or ()) if isinstance(nd, dict) and "id" in nd and str(nd.get("model") or "")
        }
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
            raise TypeError(f"Mesh0AotSession.register_crossing({op_id!r}) requires an upstream-solved CollectiveStagePlan; got {type(stage_plan).__name__}")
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
        shard_bytes, shard_pages, tx_pages = max(1, int(stage_plan.shard_bytes)), max(1, int(stage_plan.shard_pages)), max(1, int(stage_plan.tx_pages))
        in_b = shard_bytes if in_bytes is None else int(in_bytes)
        out_b = shard_bytes if out_bytes is None else int(out_bytes)
        sharded_tx = (ck in ("reducescatter", "all_to_all")) and (wc in ("had8", "had6_pk") or (shard_bytes % _MESH_PAGE_BYTES) != 0)
        strip_count, flow_slices = max(1, int(stage_plan.strip_count)), tuple(stage_plan.flow_slices)

        rx_src_ranks = sorted({int(sl.src_rank) for sl in flow_slices if int(sl.dst_rank) == self.rank})
        has_tx = any(int(sl.src_rank) == self.rank for sl in flow_slices)
        if role == "all_gather" or int(stage_plan.skip_own_add) == 2:
            await_mode = "copy_rx" if rx_src_ranks else "noop"
        elif role in ("reduce_scatter", "cut_exchange"):
            await_mode = "reduce" if rx_src_ranks else ("copy_local" if int(stage_plan.own_stage_idx) < 0 else "noop")
        elif ck in _REDUCE_COLLECTIVES:
            await_mode = "reduce" if rx_src_ranks else "copy_local"
        elif ck in _GATHER_COLLECTIVES:
            await_mode = "gather"
        else:
            await_mode = "copy_rx" if rx_src_ranks else "copy_local"

        eff_gx = int(grid_x) if fused_producer_op_id is not None else tx_pages
        eff_gy = int(grid_y) if fused_producer_op_id is not None else 1
        row_tiles_per_strip = max(1, eff_gx // strip_count)
        expected_tgs_per_strip = row_tiles_per_strip * max(1, eff_gy)

        n_rx_peers = len(rx_src_ranks)
        rx_rank_to_slot = {sr: idx for idx, sr in enumerate(rx_src_ranks)}
        slots_per_peer, page_slot_map = 1, [0] * (max(1, n_rx_peers) * shard_pages)
        for sl in flow_slices:
            if int(sl.dst_rank) == self.rank:
                p_slot, sid = rx_rank_to_slot[int(sl.src_rank)], int(sl.slot_id)
                slots_per_peer = max(slots_per_peer, sid + 1)
                for pg in range(int(sl.page_start), min(shard_pages, int(sl.page_start) + int(sl.page_count))):
                    page_slot_map[p_slot * shard_pages + pg] = sid

        page_slot_buf = self._device.alloc_buffer(max(256, len(page_slot_map) * 4))
        page_slot_buf.copy_from_bytes(struct.pack(f"<{len(page_slot_map)}I", *page_slot_map))
        tx_bufs = tuple(self._device.alloc_buffer(tx_pages * _MESH_PAGE_BYTES) for _ in range(self.gen_slots))
        total_rx_trailer_bytes = max(_MESH_PAGE_BYTES, ((max(1, n_rx_peers) * slots_per_peer * _AOT_TRAILER_BYTES + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES) * _MESH_PAGE_BYTES)

        rx_bufs, rx_peer_va_bufs, tx_trailer_bufs, rx_trailer_bufs = [], [], [], []
        pub_cfg_bufs, pub_done_bufs, await_cfg_bufs, strip_plans_all, relay_bufs_all = [], [], [], [], []

        for g in range(self.gen_slots):
            tx_p0 = _require_page(tx_bufs[g], "TX")
            tx_tr = self._device.alloc_buffer(_MESH_PAGE_BYTES)
            tx_tr.copy_from_bytes(b"\x00" * 64)
            rx_tr = self._device.alloc_buffer(total_rx_trailer_bytes)
            rx_tr.copy_from_bytes(b"\x00" * total_rx_trailer_bytes)
            tx_tr_p0, rx_tr_p0 = _require_page(tx_tr, "trailer"), _require_page(rx_tr, "trailer")

            g_rx_peers = tuple(self._device.alloc_buffer(shard_pages * _MESH_PAGE_BYTES) for _ in range(n_rx_peers))
            if n_rx_peers >= 2:
                va_buf = self._device.alloc_buffer(max(256, n_rx_peers * 8))
                va_buf.copy_from_bytes(struct.pack(f"<{n_rx_peers}Q", *(int(b.gpu_address) for b in g_rx_peers)))
                rx_peer_va_bufs.append(va_buf)
                self._rx_resident_bufs.extend(g_rx_peers)
                self._rx_resident_cache = None

            strip_pushes: list[list[tuple[int, int]]] = [[] for _ in range(strip_count)]
            tx_events, rx_events = [], []
            for sl in flow_slices:
                path = sl.path_ranks
                if self.rank not in path:
                    continue
                pos = path.index(self.rank)
                is_src, is_dst = (pos == 0), (pos == len(path) - 1)
                is_relay = not is_src and not is_dst
                s_r, d_r, st, sid = int(sl.src_rank), int(sl.dst_rank), int(sl.strip_idx), int(sl.slot_id)
                spg, npg, spb = int(sl.page_start), int(sl.page_count), int(sl.src_page_base)
                if is_src or is_relay:
                    nxt = int(path[pos + 1])
                    if not (out_ports := self._rank_direct_ports.get(nxt, ())):
                        raise RuntimeError(f"Solved path hop {self.rank}->{nxt} has 0 live AOT ports")
                    tx_events.append((pos, s_r, d_r, st, sid, nxt, int(sl.cable_indices[pos]) % len(out_ports), spb, spg, npg, is_relay))
                if is_dst or is_relay:
                    prv = int(path[pos - 1])
                    if not (in_ports := self._rank_direct_ports.get(prv, ())):
                        raise RuntimeError(f"Solved path hop {prv}->{self.rank} has 0 live AOT ports")
                    rx_events.append((pos - 1, s_r, d_r, st, sid, prv, int(sl.cable_indices[pos - 1]) % len(in_ports), spg, npg, is_relay))
            tx_events.sort(key=lambda e: e[:5])
            rx_events.sort(key=lambda e: e[:5])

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
                    stg_p0 = _require_page(stg_buf, "relay")
                    tx_list.append(_MeshAotTxOp(stg_p0, npg, 0, stg_p0 + npg, 0))
                    relay_stg[(s_r, d_r, st, sid)] = (stg_p0, npg, stg_p0 + npg, out_port, local_tx_idx)

            for _in_hop, s_r, d_r, st, sid, prv, in_cab, spg, npg, is_relay in rx_events:
                in_port = self._rank_direct_ports[prv][in_cab]
                if not is_relay:
                    p_idx = rx_rank_to_slot[s_r]
                    rx_p0 = _require_page(g_rx_peers[p_idx], "RX")
                    rx_byte_off = (p_idx * slots_per_peer + sid) * _AOT_TRAILER_BYTES
                    self._port_rx_ops_by_gen[in_port][g].append(
                        _MeshAotRxOp(rx_p0 + spg, npg, rx_byte_off % _MESH_PAGE_BYTES, rx_tr_p0 + rx_byte_off // _MESH_PAGE_BYTES, _AOT_NO_RELAY, 0)
                    )
                else:
                    stg_p0, r_npg, stg_tpg, out_port, local_tx_idx = relay_stg[(s_r, d_r, st, sid)]
                    self._port_rx_ops_by_gen[in_port][g].append(_MeshAotRxOp(stg_p0, r_npg, 0, stg_tpg, out_port, local_tx_idx))

            g_plans = tuple(_GenStripPlan(tuple(ps)) for ps in strip_pushes)
            rx_bufs.append(g_rx_peers)
            tx_trailer_bufs.append(tx_tr)
            rx_trailer_bufs.append(rx_tr)
            strip_plans_all.append(g_plans)
            pub_cfg_bufs.append(self._device.alloc_buffer(max(256, (6 + 2 * strip_count + 3 * sum(len(sp.pushes) for sp in g_plans)) * 4)))
            pub_done_bufs.append(self._device.alloc_buffer(max(256, strip_count * 64)))
            await_cfg_bufs.append(self._device.alloc_buffer(256))

        crossing = DirectRingCrossing(
            len(self.crossings), op_id, ck, fused_producer_op_id, in_b, out_b, shard_bytes, shard_bytes, int(total_elems),
            dtype_str, monoid_kind, await_mode, sharded_tx, has_tx, tx_pages, shard_pages, shard_pages, strip_count,
            expected_tgs_per_strip, row_tiles_per_strip, n_rx_peers, slots_per_peer, tx_bufs, tuple(rx_bufs),
            tuple(rx_peer_va_bufs), tuple(tx_trailer_bufs), tuple(rx_trailer_bufs), tuple(pub_cfg_bufs),
            tuple(pub_done_bufs), tuple(await_cfg_bufs), page_slot_buf, tuple(strip_plans_all), tuple(relay_bufs_all),
            True, wc, getattr(stage_plan, "sync_contract", None),
        )
        self.crossings.append(crossing)
        return crossing

    def finalize(self) -> None:
        """Flatten per-generation TX/RX schedules 1-to-1, drain prior RX state, arm, and barrier."""
        if self._all_aot_ports:
            tx_gen_base: dict[int, list[int]] = {}
            flat_tx: dict[int, list[_MeshAotTxOp]] = {}
            for port in self._all_aot_ports:
                bases, f_tx = [], []
                for g in range(self.gen_slots):
                    bases.append(len(f_tx))
                    f_tx.extend(self._port_tx_ops_by_gen[port][g])
                tx_gen_base[port], flat_tx[port] = bases, f_tx
            for cr in self.crossings:
                cr.strip_plans = tuple(
                    tuple(_GenStripPlan(tuple((p, tx_gen_base[p][g] + l_idx) for p, l_idx in sp.pushes)) for sp in g_strips)
                    for g, g_strips in enumerate(cr.strip_plans)
                )
            self._drain_aot_ports()
            for port in self._all_aot_ports:
                tx_ops = flat_tx[port]
                rx_ops = [
                    _MeshAotRxOp(r.dst_page, r.n_pages, r.tail_off, r.tail_page, r.relay_port, tx_gen_base[r.relay_port][g] + r.relay_tx_op)
                    if r.relay_port < _MESH_PORTS else r
                    for g in range(self.gen_slots) for r in self._port_rx_ops_by_gen[port][g]
                ]
                tx_arr = (_MeshAotTxOp * max(1, len(tx_ops)))(*tx_ops) if tx_ops else None
                rx_arr = (_MeshAotRxOp * max(1, len(rx_ops)))(*rx_ops) if rx_ops else None
                if (rc := int(self._lib.mesh_aot_arm_port(ctypes.byref(self._ctx), int(port), tx_arr, len(tx_ops), rx_arr, len(rx_ops)))) != 0:
                    raise RuntimeError(f"mesh_aot_arm_port(port={port}, tx={len(tx_ops)}, rx={len(rx_ops)}) failed rc={rc}")
            self._aot_armed = True
        self.barrier()

    def barrier(self) -> None:
        if self._coord and (rc := int(self._lib.mesh_coord_barrier(self._coord, self.timeout_ms))) != 0:
            raise RuntimeError(f"mesh_coord_barrier failed rc={rc}")

    def prepare_step(self, step_gen: int) -> int:
        """Advance kick slots & populate per-generation `pub_cfg`, `tx_trailer`, and `await_cfg`."""
        g_slot, n_c, mask = int(step_gen) % self.gen_slots, max(1, len(self.crossings)), self.num_slots - 1
        for cr in self.crossings:
            epoch64 = int(step_gen) * n_c + cr.crossing_id + 1
            cr.tx_trailer_bufs[g_slot].copy_from_bytes(struct.pack("<Q", epoch64))
            total_qwords = cr.total_elems if cr.wire_codec in ("had8", "had6_pk") else (cr.in_bytes + 7) // 8
            words = [cr.strip_count, cr.expected_tgs_per_strip, cr.row_tiles_per_strip, total_qwords] + [0] * (2 * cr.strip_count)
            w_off = len(words)
            for s, sp in enumerate(cr.strip_plans[g_slot]):
                words[4 + 2 * s], words[5 + 2 * s] = w_off, len(sp.pushes)
                for port_idx, tx_op_idx in sp.pushes:
                    sl = self._port_prod[port_idx] & mask
                    self._port_prod[port_idx] += 1
                    words.extend((self.port_u64_off[port_idx] + sl, tx_op_idx + 1, 0))
                    w_off += 3
            if cr.sharded_tx:
                words.extend((cr.pages_per_frame, cr.shard_bytes))
            cr.pub_cfg_bufs[g_slot].copy_from_bytes(struct.pack(f"<{len(words)}I", *words))
            cr.await_cfg_bufs[g_slot].copy_from_bytes(
                struct.pack("<8I", epoch64 & 0xFFFFFFFF, (epoch64 >> 32) & 0xFFFFFFFF, cr.total_elems, cr.n_peers, cr.slots_per_peer, cr.pages_per_frame, cr.shard_bytes, self.rank)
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
                self._lib.mesh_aot_release_ports(ctypes.byref(self._ctx), (_u32 * len(self._all_aot_ports))(*self._all_aot_ports), len(self._all_aot_ports))
                self._aot_acquired = False
        for cr in self.crossings:
            for bgroup in (cr.tx_bufs, cr.rx_peer_va_bufs, cr.tx_trailer_bufs, cr.rx_trailer_bufs, cr.pub_cfg_bufs, cr.pub_done_bufs, cr.await_cfg_bufs, cr.relay_bufs, *cr.rx_bufs):
                for b in bgroup:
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


def _air_ld(w: int, ptr: str, coherent: bool) -> str:
    al = w // 8
    return f"call i{w} @air.load.system_coherent.volatile.i{w}.p1i{w}(i{w} addrspace(1)* noundef align {al} {ptr}) #9" if coherent else f"load i{w}, i{w} addrspace(1)* {ptr}, align {al}"


def _air_st(w: int, val: str, ptr: str, coherent: bool) -> str:
    al = w // 8
    return f"call void @air.store.system_coherent.volatile.i{w}.p1i{w}(i{w} {val}, i{w} addrspace(1)* noundef align {al} {ptr}) #9" if coherent else f"store i{w} {val}, i{w} addrspace(1)* {ptr}, align {al}"


def _emit_unpack_ir(w_var: str, pfx: str, is_f32: bool) -> tuple[str, tuple[str, ...]]:
    ls, vs = [], []
    n, bits, ity = (2, 32, "i32") if is_f32 else (4, 16, "i16")
    for k in range(n):
        sh = w_var if k == 0 else f"%{pfx}_s{k}"
        if k:
            ls.append(f"  {sh} = lshr i64 {w_var}, {k * bits}")
        ls.append(f"  %{pfx}_u{k} = trunc i64 {sh} to {ity}")
        if is_f32:
            ls.append(f"  %{pfx}_f{k} = bitcast i32 %{pfx}_u{k} to float")
        else:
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
    st64 = f"  {_air_st(64, '%pw', '%opw', coherent_out)}\n"
    if is_f32:
        pack_fast = (
            "  %pf0 = bitcast float %pa0 to i32\n  %pf1 = bitcast float %pa1 to i32\n"
            "  %pz0 = zext i32 %pf0 to i64\n  %pz1 = zext i32 %pf1 to i64\n"
            "  %ps1 = shl nuw i64 %pz1, 32\n  %pw = or i64 %pz0, %ps1\n"
            f"  %op64 = bitcast float addrspace(1)* %OUT to i64 addrspace(1)*\n  %opw = getelementptr inbounds i64, i64 addrspace(1)* %op64, i64 %lqw\n{st64}"
        )
    else:
        pack_fast = (
            "".join(f"  %pb{k} = fptrunc float %pa{k} to bfloat\n" for k in range(4))
            + "".join(f"  %pu{k} = bitcast bfloat %pb{k} to i16\n" for k in range(4))
            + "".join(f"  %pz{k} = zext i16 %pu{k} to i64\n" for k in range(4))
            + "  %ps1 = shl nuw i64 %pz1, 16\n  %ps2 = shl nuw i64 %pz2, 32\n  %ps3 = shl nuw i64 %pz3, 48\n"
            + "  %po01 = or i64 %pz0, %ps1\n  %po23 = or i64 %ps2, %ps3\n  %pw = or i64 %po01, %po23\n"
            + f"  %op64 = bitcast bfloat addrspace(1)* %OUT to i64 addrspace(1)*\n  %opw = getelementptr inbounds i64, i64 addrspace(1)* %op64, i64 %lqw\n{st64}"
        )
    blocks = [
        f"  %eb_end = add nuw i64 %eb, {n_el}\n  %wo_full = icmp ule i64 %eb_end, %tel64\n"
        f"  br i1 %wo_full, label %wo_fast, label %wo_slow\nwo_fast:\n{pack_fast}  br label %wo_done\nwo_slow:"
    ]
    for k in range(n_el):
        eidx = "%eb" if k == 0 else f"%ei{k}"
        edef = "" if k == 0 else f"  {eidx} = add nuw i64 %eb, {k}\n"
        if is_f32:
            st_op = (
                f"  %op{k} = getelementptr inbounds float, float addrspace(1)* %OUT, i64 {eidx}\n"
                + (
                    f"  %opi{k} = bitcast float addrspace(1)* %op{k} to i32 addrspace(1)*\n  %ovi{k} = bitcast float %pa{k} to i32\n  {_air_st(32, f'%ovi{k}', f'%opi{k}', True)}"
                    if coherent_out else f"  store float %pa{k}, float addrspace(1)* %op{k}, align 4"
                )
            )
        else:
            st_op = (
                f"  %ob{k} = fptrunc float %pa{k} to bfloat\n"
                + (
                    f"  %obi{k} = bitcast bfloat %ob{k} to i16\n  %op{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 {eidx}\n"
                    f"  %opi{k} = bitcast bfloat addrspace(1)* %op{k} to i16 addrspace(1)*\n  {_air_st(16, f'%obi{k}', f'%opi{k}', True)}"
                    if coherent_out else f"  %op{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 {eidx}\n  store bfloat %ob{k}, bfloat addrspace(1)* %op{k}, align 2"
                )
            )
        blocks.append(f"{edef}  %eok{k} = icmp ult i64 {eidx}, %tel64\n  br i1 %eok{k}, label %wo{k}_t, label %wo{k}_e\nwo{k}_t:\n{st_op}\n  br label %wo{k}_e\nwo{k}_e:")
    blocks.append("  br label %wo_done\nwo_done:")
    return "\n".join(blocks)


def _emit_had_pack_block_ir(codec: str, z0: str, z1: str, dst_i16: str, dst_i32: str, b_var: str, pfx: str, *, lane_var: str = "%lane") -> str:
    """Emit register-resident HAD8 or HAD6_PK block pack derived from ``WIRE_CODEC_PAGE_SPEC``."""
    sc_base, p = WIRE_CODEC_PAGE_SPEC[codec][2] // 4, f"%{pfx}"
    if codec == "had8":
        q_pos, q_neg = "1.270000e+02", "-1.270000e+02"
        body = (
            f"  {p}_q0 = call i8 @air.convert.s.i8.f.f32(float {p}_c0) #4\n  {p}_q1 = call i8 @air.convert.s.i8.f.f32(float {p}_c1) #4\n"
            f"  {p}_u0 = zext i8 {p}_q0 to i32\n  {p}_u1 = zext i8 {p}_q1 to i32\n  {p}_u1s = shl nuw i32 {p}_u1, 8\n"
            f"  {p}_pk = or i32 {p}_u0, {p}_u1s\n  {p}_pn = or i32 {p}_pk, 1065353216\n  {p}_pf = bitcast i32 {p}_pn to float\n"
            f"  {p}_pxf = call fast float @air.simd_shuffle_xor.f32(float {p}_pf, i16 1) #15\n  {p}_pxi = bitcast float {p}_pxf to i32\n"
            f"  {p}_px16 = and i32 {p}_pxi, 65535\n  {p}_pxhi = shl nuw i32 {p}_px16, 16\n  {p}_w32 = or i32 {p}_pk, {p}_pxhi\n"
            f"  {p}_evn = and i32 {lane_var}, 1\n  {p}_do32 = icmp eq i32 {p}_evn, 0\n  br i1 {p}_do32, label {p}_wst, label {p}_wdn\n"
            f"{pfx}_wst:\n  {p}_b16 = shl nuw i32 {b_var}, 4\n  {p}_l2 = lshr i32 {lane_var}, 1\n  {p}_o32 = add nuw i32 {p}_b16, {p}_l2\n"
            f"  {p}_o32_64 = zext i32 {p}_o32 to i64\n  {p}_dp32 = getelementptr inbounds i32, i32 addrspace(1)* {dst_i32}, i64 {p}_o32_64\n"
            f"  {_air_st(32, f'{p}_w32', f'{p}_dp32', True)}\n  br label {p}_wdn\n{pfx}_wdn:\n"
        )
    else:
        q_pos, q_neg = "3.100000e+01", "-3.100000e+01"
        body = (
            f"  {p}_f0 = fadd fast float {p}_c0, 3.100000e+01\n  {p}_f1 = fadd fast float {p}_c1, 3.100000e+01\n"
            f"  {p}_i0 = fptosi float {p}_f0 to i32\n  {p}_i1 = fptosi float {p}_f1 to i32\n"
            f"  {p}_u0 = and i32 {p}_i0, 63\n  {p}_u1 = and i32 {p}_i1, 63\n  {p}_u1s = shl nuw i32 {p}_u1, 6\n"
            f"  {p}_p = or i32 {p}_u0, {p}_u1s\n  {p}_pn = or i32 {p}_p, 1065353216\n  {p}_pf = bitcast i32 {p}_pn to float\n"
            f"  {p}_px1f = call fast float @air.simd_shuffle_xor.f32(float {p}_pf, i16 1) #15\n"
            f"  {p}_px3f = call fast float @air.simd_shuffle_xor.f32(float {p}_px1f, i16 2) #15\n"
            f"  {p}_px1i = bitcast float {p}_px1f to i32\n  {p}_px3i = bitcast float {p}_px3f to i32\n"
            f"  {p}_px1 = and i32 {p}_px1i, 4095\n  {p}_px3 = and i32 {p}_px3i, 4095\n  {p}_q = and i32 {lane_var}, 3\n  {p}_g = lshr i32 {lane_var}, 2\n"
            f"  {p}_p1lo = and i32 {p}_px1, 15\n  {p}_p1los = shl nuw i32 {p}_p1lo, 12\n  {p}_h0 = or i32 {p}_p, {p}_p1los\n"
            f"  {p}_pm4 = lshr i32 {p}_p, 4\n  {p}_p3lo = and i32 {p}_px3, 255\n  {p}_p3los = shl nuw i32 {p}_p3lo, 8\n  {p}_h1 = or i32 {p}_pm4, {p}_p3los\n"
            f"  {p}_pm8 = lshr i32 {p}_p, 8\n  {p}_p1s4 = shl nuw i32 {p}_px1, 4\n  {p}_h2 = or i32 {p}_pm8, {p}_p1s4\n"
            f"  {p}_is0 = icmp eq i32 {p}_q, 0\n  {p}_is1 = icmp eq i32 {p}_q, 1\n"
            f"  {p}_h12 = select i1 {p}_is1, i32 {p}_h1, i32 {p}_h2\n  {p}_hv32 = select i1 {p}_is0, i32 {p}_h0, i32 {p}_h12\n"
            f"  {p}_hv16 = trunc i32 {p}_hv32 to i16\n  {p}_wr = icmp ult i32 {p}_q, 3\n  br i1 {p}_wr, label {p}_wst, label {p}_wdn\n"
            f"{pfx}_wst:\n  {p}_b24 = mul nuw i32 {b_var}, 24\n  {p}_g3 = mul nuw i32 {p}_g, 3\n"
            f"  {p}_bg = add nuw i32 {p}_b24, {p}_g3\n  {p}_o16 = add nuw i32 {p}_bg, {p}_q\n  {p}_o16_64 = zext i32 {p}_o16 to i64\n"
            f"  {p}_dp16 = getelementptr inbounds i16, i16 addrspace(1)* {dst_i16}, i64 {p}_o16_64\n"
            f"  {_air_st(16, f'{p}_hv16', f'{p}_dp16', True)}\n  br label {p}_wdn\n{pfx}_wdn:\n"
        )
    return (
        f"  {p}_ab0 = call fast float @air.fast_fabs.f32(float {z0}) #4\n  {p}_ab1 = call fast float @air.fast_fabs.f32(float {z1}) #4\n"
        f"  {p}_abm = call fast float @air.fast_fmax.f32(float {p}_ab0, float {p}_ab1) #4\n  {p}_bmax = call fast float @air.simd_max.f32(float {p}_abm) #15\n"
        f"  {p}_sc = fdiv fast float {p}_bmax, {q_pos}\n  {p}_nz = fcmp fast ogt float {p}_bmax, 0x3D70000000000000\n"
        f"  {p}_invr = fdiv fast float {q_pos}, {p}_bmax\n  {p}_inv = select i1 {p}_nz, float {p}_invr, float 0.000000e+00\n"
        f"  {p}_s0 = fmul fast float {z0}, {p}_inv\n  {p}_s1 = fmul fast float {z1}, {p}_inv\n"
        f"  {p}_r0 = call fast float @air.fast_rint.f32(float {p}_s0) #4\n  {p}_r1 = call fast float @air.fast_rint.f32(float {p}_s1) #4\n"
        f"  {p}_c0 = call fast float @air.fast_clamp.f32(float {p}_r0, float {q_neg}, float {q_pos}) #4\n"
        f"  {p}_c1 = call fast float @air.fast_clamp.f32(float {p}_r1, float {q_neg}, float {q_pos}) #4\n{body}"
        f"  {p}_t0 = icmp eq i32 {lane_var}, 0\n  br i1 {p}_t0, label {p}_scw, label {p}_scd\n{pfx}_scw:\n"
        f"  {p}_sco = add nuw i32 {sc_base}, {b_var}\n  {p}_sco64 = zext i32 {p}_sco to i64\n"
        f"  {p}_scp = getelementptr inbounds i32, i32 addrspace(1)* {dst_i32}, i64 {p}_sco64\n"
        f"  {p}_sci = bitcast float {p}_sc to i32\n  {_air_st(32, f'{p}_sci', f'{p}_scp', True)}\n  br label {p}_scd\n{pfx}_scd:\n"
    )


def _emit_pub_had_flush_ir(
    BM: int,
    BN: int,
    N: int,
    max_wg: int,
    wire_codec: str,
    sm_base_ptr: str,
    out_buf: str,
    *,
    pfx: str = "vp_had",
    row_base: str = "%row0",
    col_base: str = "%col0",
    sync_contract: Any = None,
    ext_m: Any = None,
    ext_n: Any = None,
    pred: bool = False,
    strided_f32: bool = False,
    row_tg_var: str = "%gx",
    out_buf_ty: str = "bfloat",
    rad_sign_mask: int | None = None,
    emit_pub_epilogue: bool = True,
) -> str:
    """Flush a TG-staged ``[BM x BN]`` BF16 tile directly as ``had8`` / ``had6_pk`` wire pages into ``out_buf`` + publish epilogue."""
    wc = str(wire_codec or "").strip().lower()
    if wc not in ("had8", "had6_pk"):
        raise ValueError(f"_emit_pub_had_flush_ir requires wire_codec in ('had8', 'had6_pk'), got {wire_codec!r}")
    if BM <= 0 or BN <= 0 or (BN % 64) != 0 or N <= 0 or (N % 64) != 0:
        raise ValueError(f"_emit_pub_had_flush_ir requires BM>0, BN%64==0, N%64==0; got BM={BM}, BN={BN}, N={N}")
    if max_wg < 32 or (max_wg % 32) != 0:
        raise ValueError(f"_emit_pub_had_flush_ir requires max_wg to be a positive multiple of 32, got {max_wg}")
    nsg = max_wg // 32
    bpp = WIRE_CODEC_PAGE_SPEC[wc][0]
    n_col_blks, n_row_blks = BN // 64, N // 64
    n_tile_blks = BM * n_col_blks
    eff_mask = _RAD_SIGN_MASK if rad_sign_mask is None else (int(rad_sign_mask) & ((1 << 64) - 1))
    p = f"%{pfx}"
    tx_cast = "" if out_buf_ty == "i64" else f"  {p}_tx64 = bitcast {out_buf_ty} addrspace(1)* {out_buf} to i64 addrspace(1)*\n"
    tx64_var = out_buf if out_buf_ty == "i64" else f"{p}_tx64"
    if n_col_blks == 1:
        lr_calc = f"  {p}_lr = add nuw i32 {p}_bi, 0\n  {p}_lc = add nuw i32 0, 0\n"
    else:
        lr_calc = f"  {p}_lr = udiv i32 {p}_bi, {n_col_blks}\n  {p}_lcb = urem i32 {p}_bi, {n_col_blks}\n  {p}_lc = shl nuw i32 {p}_lcb, 6\n"
    if pred and ext_m is not None and ext_n is not None:
        pguard = (
            f"  {p}_rok = icmp ult i32 {p}_lr, {ext_m}\n  {p}_cok = icmp ult i32 {p}_lc, {ext_n}\n"
            f"  {p}_ok = and i1 {p}_rok, {p}_cok\n  br i1 {p}_ok, label %{pfx}_go, label %{pfx}_latch\n{pfx}_go:\n"
        )
    else:
        pguard = ""
    if strided_f32:
        ld_ir = (
            f"  {p}_fp = getelementptr inbounds float, float addrspace(3)* {sm_base_ptr}, i64 {p}_si0_64\n"
            f"  {p}_ip2 = bitcast float addrspace(3)* {p}_fp to <2 x i32> addrspace(3)*\n"
            f"  {p}_v32 = load <2 x i32>, <2 x i32> addrspace(3)* {p}_ip2, align 8\n"
            f"  {p}_v16 = trunc <2 x i32> {p}_v32 to <2 x i16>\n"
            f"  {p}_v2 = bitcast <2 x i16> {p}_v16 to <2 x bfloat>\n"
        )
    else:
        ld_ir = (
            f"  {p}_bp = getelementptr inbounds bfloat, bfloat addrspace(3)* {sm_base_ptr}, i64 {p}_si0_64\n"
            f"  {p}_p2 = bitcast bfloat addrspace(3)* {p}_bp to <2 x bfloat> addrspace(3)*\n"
            f"  {p}_v2 = load <2 x bfloat>, <2 x bfloat> addrspace(3)* {p}_p2, align 4\n"
        )
    if pred and ext_n is not None:
        cguard = (
            f"  {p}_c1 = or i32 {p}_c0, 1\n"
            f"  {p}_c0ok = icmp ult i32 {p}_c0, {ext_n}\n  {p}_c1ok = icmp ult i32 {p}_c1, {ext_n}\n"
            f"  {p}_g0 = select i1 {p}_c0ok, float {p}_f0, float 0.000000e+00\n"
            f"  {p}_g1 = select i1 {p}_c1ok, float {p}_f1, float 0.000000e+00\n"
        )
        g0_v, g1_v = f"{p}_g0", f"{p}_g1"
    else:
        cguard, g0_v, g1_v = "", f"{p}_f0", f"{p}_f1"
    fw_ir, za, zb = _emit_fwht64_ssa(f"{p}_as", f"{p}_bs", f"{p}_lane", f"{pfx}_fw", apply_sign=False)
    pk_ir = _emit_had_pack_block_ir(wc, za, zb, f"{p}_p16", f"{p}_p32", f"{p}_b", f"{pfx}_pk", lane_var=f"{p}_lane")
    ep_ir = _emit_air_pub_epilogue_ir(row_tg_var, pfx=f"{pfx}_pub", sync_contract=sync_contract) if emit_pub_epilogue else ""
    return (
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %{pfx}_pre\n{pfx}_pre:\n"
        f"  {p}_sg = lshr i32 %tid, 5\n  {p}_lane = and i32 %tid, 31\n  {p}_lane2 = shl nuw i32 {p}_lane, 1\n"
        f"  {p}_j0_64 = zext i32 {p}_lane2 to i64\n  {p}_j1_64 = or i64 {p}_j0_64, 1\n"
        f"  {p}_rb0 = lshr i64 {eff_mask}, {p}_j0_64\n  {p}_rp0 = and i64 {p}_rb0, 1\n  {p}_rc0 = icmp ne i64 {p}_rp0, 0\n"
        f"  {p}_rs0 = select i1 {p}_rc0, float 1.000000e+00, float -1.000000e+00\n"
        f"  {p}_rb1 = lshr i64 {eff_mask}, {p}_j1_64\n  {p}_rp1 = and i64 {p}_rb1, 1\n  {p}_rc1 = icmp ne i64 {p}_rp1, 0\n"
        f"  {p}_rs1 = select i1 {p}_rc1, float 1.000000e+00, float -1.000000e+00\n{tx_cast}  br label %{pfx}_hdr\n"
        f"{pfx}_hdr:\n  {p}_bi = phi i32 [ {p}_sg, %{pfx}_pre ], [ {p}_bn, %{pfx}_latch ]\n"
        f"  {p}_bok = icmp ult i32 {p}_bi, {n_tile_blks}\n  br i1 {p}_bok, label %{pfx}_body, label %{pfx}_done\n"
        f"{pfx}_body:\n{lr_calc}{pguard}"
        f"  {p}_c0 = add nuw i32 {p}_lc, {p}_lane2\n  {p}_rm = mul nuw i32 {p}_lr, {BN}\n"
        f"  {p}_si0 = add nuw i32 {p}_rm, {p}_c0\n  {p}_si0_64 = zext i32 {p}_si0 to i64\n{ld_ir}"
        f"  {p}_b0 = extractelement <2 x bfloat> {p}_v2, i64 0\n  {p}_b1 = extractelement <2 x bfloat> {p}_v2, i64 1\n"
        f"  {p}_f0 = fpext bfloat {p}_b0 to float\n  {p}_f1 = fpext bfloat {p}_b1 to float\n{cguard}"
        f"  {p}_as = fmul fast float {g0_v}, {p}_rs0\n  {p}_bs = fmul fast float {g1_v}, {p}_rs1\n{fw_ir}\n"
        f"  {p}_gr = add nuw i32 {row_base}, {p}_lr\n  {p}_gc = add nuw i32 {col_base}, {p}_lc\n"
        f"  {p}_gr64 = zext i32 {p}_gr to i64\n  {p}_gcb = lshr i32 {p}_gc, 6\n  {p}_gcb64 = zext i32 {p}_gcb to i64\n"
        f"  {p}_grm = mul nuw i64 {p}_gr64, {n_row_blks}\n  {p}_gblk = add nuw i64 {p}_grm, {p}_gcb64\n"
        f"  {p}_pg = udiv i64 {p}_gblk, {bpp}\n  {p}_rem = urem i64 {p}_gblk, {bpp}\n  {p}_b = trunc i64 {p}_rem to i32\n"
        f"  {p}_pgoff = shl nuw i64 {p}_pg, 9\n"
        f"  {p}_p64 = getelementptr inbounds i64, i64 addrspace(1)* {tx64_var}, i64 {p}_pgoff\n"
        f"  {p}_p16 = bitcast i64 addrspace(1)* {p}_p64 to i16 addrspace(1)*\n"
        f"  {p}_p32 = bitcast i64 addrspace(1)* {p}_p64 to i32 addrspace(1)*\n{pk_ir}  br label %{pfx}_latch\n"
        f"{pfx}_latch:\n  {p}_bn = add nuw i32 {p}_bi, {nsg}\n  br label %{pfx}_hdr\n{pfx}_done:\n{ep_ir}"
    )


def _emit_had_unpack_block_ir(codec: str, src_i16: str, src_i32: str, b_var: str, pfx: str, *, coherent: bool = True) -> tuple[str, str, str]:
    """Emit register-resident HAD8 or HAD6_PK block unpack -> (ir, f32_v0, f32_v1) in Hadamard space."""
    sc_base, p = WIRE_CODEC_PAGE_SPEC[codec][2] // 4, f"%{pfx}"
    sc_ir = (
        f"  {p}_is0s = icmp eq i32 %lane, 0\n  br i1 {p}_is0s, label {p}_scl, label {p}_scz\n{pfx}_scl:\n"
        f"  {p}_sco = add nuw i32 {sc_base}, {b_var}\n  {p}_sco64 = zext i32 {p}_sco to i64\n"
        f"  {p}_scp = getelementptr inbounds i32, i32 addrspace(1)* {src_i32}, i64 {p}_sco64\n"
        f"  {p}_sci = {_air_ld(32, f'{p}_scp', coherent)}\n  {p}_scf0 = bitcast i32 {p}_sci to float\n  br label {p}_scm\n"
        f"{pfx}_scz:\n  br label {p}_scm\n{pfx}_scm:\n"
        f"  {p}_sc_in = phi float [ {p}_scf0, {p}_scl ], [ 0.000000e+00, {p}_scz ]\n  {p}_sc = call fast float @air.simd_max.f32(float {p}_sc_in) #15\n"
    )
    if codec == "had8":
        ir = (
            f"{sc_ir}  {p}_evn = and i32 %lane, 1\n  {p}_do32 = icmp eq i32 {p}_evn, 0\n  br i1 {p}_do32, label {p}_ld, label {p}_ldz\n"
            f"{pfx}_ld:\n  {p}_b16 = shl nuw i32 {b_var}, 4\n  {p}_l2 = lshr i32 %lane, 1\n  {p}_o32 = add nuw i32 {p}_b16, {p}_l2\n"
            f"  {p}_o32_64 = zext i32 {p}_o32 to i64\n  {p}_sp32 = getelementptr inbounds i32, i32 addrspace(1)* {src_i32}, i64 {p}_o32_64\n"
            f"  {p}_w32 = {_air_ld(32, f'{p}_sp32', coherent)}\n  {p}_wlo = and i32 {p}_w32, 65535\n  {p}_whi = lshr i32 {p}_w32, 16\n  br label {p}_ldm\n"
            f"{pfx}_ldz:\n  br label {p}_ldm\n{pfx}_ldm:\n"
            f"  {p}_lo = phi i32 [ {p}_wlo, {p}_ld ], [ 0, {p}_ldz ]\n  {p}_hi = phi i32 [ {p}_whi, {p}_ld ], [ 0, {p}_ldz ]\n"
            f"  {p}_hn = or i32 {p}_hi, 1065353216\n  {p}_hf = bitcast i32 {p}_hn to float\n"
            f"  {p}_hxf = call fast float @air.simd_shuffle_xor.f32(float {p}_hf, i16 1) #15\n  {p}_hxi = bitcast float {p}_hxf to i32\n"
            f"  {p}_hx = and i32 {p}_hxi, 65535\n  {p}_pk32 = select i1 {p}_do32, i32 {p}_lo, i32 {p}_hx\n"
            f"  {p}_pk = trunc i32 {p}_pk32 to i16\n  {p}_lo8 = trunc i16 {p}_pk to i8\n  {p}_hi16 = ashr i16 {p}_pk, 8\n  {p}_hi8 = trunc i16 {p}_hi16 to i8\n"
            f"  {p}_f0 = sitofp i8 {p}_lo8 to float\n  {p}_f1 = sitofp i8 {p}_hi8 to float\n"
            f"  {p}_v0 = fmul fast float {p}_f0, {p}_sc\n  {p}_v1 = fmul fast float {p}_f1, {p}_sc\n"
        )
        return ir, f"{p}_v0", f"{p}_v1"
    ir = (
        f"{sc_ir}  {p}_q = and i32 %lane, 3\n  {p}_g = lshr i32 %lane, 2\n  {p}_rd = icmp ult i32 {p}_q, 3\n  br i1 {p}_rd, label {p}_rdo, label {p}_rdz\n"
        f"{pfx}_rdo:\n  {p}_b24 = mul nuw i32 {b_var}, 24\n  {p}_g3 = mul nuw i32 {p}_g, 3\n  {p}_bg = add nuw i32 {p}_b24, {p}_g3\n"
        f"  {p}_o16 = add nuw i32 {p}_bg, {p}_q\n  {p}_o16_64 = zext i32 {p}_o16 to i64\n"
        f"  {p}_sp16 = getelementptr inbounds i16, i16 addrspace(1)* {src_i16}, i64 {p}_o16_64\n"
        f"  {p}_h16 = {_air_ld(16, f'{p}_sp16', coherent)}\n  {p}_h32 = zext i16 {p}_h16 to i32\n  br label {p}_rdm\n"
        f"{pfx}_rdz:\n  br label {p}_rdm\n{pfx}_rdm:\n  {p}_hv = phi i32 [ {p}_h32, {p}_rdo ], [ 0, {p}_rdz ]\n"
        f"  {p}_hn = or i32 {p}_hv, 1065353216\n  {p}_hf = bitcast i32 {p}_hn to float\n"
        f"  {p}_hx1f = call fast float @air.simd_shuffle_xor.f32(float {p}_hf, i16 1) #15\n"
        f"  {p}_hx3f = call fast float @air.simd_shuffle_xor.f32(float {p}_hx1f, i16 2) #15\n"
        f"  {p}_hx1i = bitcast float {p}_hx1f to i32\n  {p}_hx3i = bitcast float {p}_hx3f to i32\n"
        f"  {p}_hx1 = and i32 {p}_hx1i, 65535\n  {p}_hx3 = and i32 {p}_hx3i, 65535\n  {p}_p0 = and i32 {p}_hv, 4095\n"
        f"  {p}_p1a = lshr i32 {p}_hx1, 12\n  {p}_p1b = and i32 {p}_hv, 255\n  {p}_p1bs = shl nuw i32 {p}_p1b, 4\n  {p}_p1 = or i32 {p}_p1a, {p}_p1bs\n"
        f"  {p}_p2a = lshr i32 {p}_hx3, 8\n  {p}_p2b = and i32 {p}_hv, 15\n  {p}_p2bs = shl nuw i32 {p}_p2b, 8\n  {p}_p2 = or i32 {p}_p2a, {p}_p2bs\n"
        f"  {p}_p3 = lshr i32 {p}_hx1, 4\n  {p}_is0 = icmp eq i32 {p}_q, 0\n  {p}_is1 = icmp eq i32 {p}_q, 1\n  {p}_is2 = icmp eq i32 {p}_q, 2\n"
        f"  {p}_p23 = select i1 {p}_is2, i32 {p}_p2, i32 {p}_p3\n  {p}_p123 = select i1 {p}_is1, i32 {p}_p1, i32 {p}_p23\n  {p}_pv = select i1 {p}_is0, i32 {p}_p0, i32 {p}_p123\n"
        f"  {p}_u0 = and i32 {p}_pv, 63\n  {p}_u1s = lshr i32 {p}_pv, 6\n  {p}_u1 = and i32 {p}_u1s, 63\n"
        f"  {p}_q0 = sub nsw i32 {p}_u0, 31\n  {p}_q1 = sub nsw i32 {p}_u1, 31\n  {p}_f0 = sitofp i32 {p}_q0 to float\n  {p}_f1 = sitofp i32 {p}_q1 to float\n"
        f"  {p}_v0 = fmul fast float {p}_f0, {p}_sc\n  {p}_v1 = fmul fast float {p}_f1, {p}_sc\n"
    )
    return ir, f"{p}_v0", f"{p}_v1"


def _stage_kick_abi(src_ty: str, tx_ty: str, sharded_tx: bool) -> tuple[tuple[tuple[str, str, str], ...], str]:
    args: list[tuple[str, str, str]] = [
        ("buf_r", src_ty, "SRC"), ("buf_rw", tx_ty, "TX"), ("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg"),
    ]
    params = [
        f"{src_ty} addrspace(1)* nocapture noundef readonly %SRC", f"{tx_ty} addrspace(1)* noundef %TX",
        "i64 addrspace(1)* noundef %pub_ring", "i32 addrspace(1)* noundef %pub_done", "i32 addrspace(1)* nocapture noundef readonly %pub_cfg",
    ]
    if sharded_tx:
        args.append(("buf_r", "i32", "await_cfg"))
        params.append("i32 addrspace(1)* nocapture noundef readonly %await_cfg")
    args.extend((("tid", "", "tid"), ("group_u1", "", "group")))
    params.extend(("i32 noundef %tid", "i32 noundef %group"))
    return tuple(args), ", ".join(params)


def _emit_compressed_stage_kick_ir(kick_name: str, *, wire_codec: str, sharded_tx: bool, sync_contract: Any = None, rad_sign_mask: int | None = None) -> tuple[AirKernelSpec, str]:
    bpp = WIRE_CODEC_PAGE_SPEC[wire_codec][0]
    eff_mask = _RAD_SIGN_MASK if rad_sign_mask is None else (int(rad_sign_mask) & ((1 << 64) - 1))
    fw_ir, za, zb = _emit_fwht64_ssa("%a0", "%a1", "%lane", "kfw", apply_sign=True)
    pk_ir = _emit_had_pack_block_ir(wire_codec, za, zb, "%tx_p16", "%tx_p32", "%b", "kpk")
    k_args, sig = _stage_kick_abi("bfloat", "i64", sharded_tx)
    base_calc = (
        "  %spp_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 5\n  %sh_pg = load i32, i32 addrspace(1)* %spp_p, align 4\n"
        "  %shb_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 6\n  %sh_b = load i32, i32 addrspace(1)* %shb_p, align 4\n"
        "  %tot_el = lshr i32 %sh_b, 1\n  %tot_el64 = zext i32 %tot_el to i64\n  %sh_id = udiv i32 %group, %sh_pg\n  %pg_in = urem i32 %group, %sh_pg\n"
        "  %sh_id64 = zext i32 %sh_id to i64\n  %pg_in64 = zext i32 %pg_in to i64\n  %pg64 = zext i32 %group to i64\n"
        f"  %src_sh_base = mul nuw i64 %sh_id64, %tot_el64\n  %blk_pg_base = mul nuw i64 %pg_in64, {bpp}\n"
        if sharded_tx else
        "  %telp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 3\n  %tot_el = load i32, i32 addrspace(1)* %telp, align 4\n"
        f"  %tot_el64 = zext i32 %tot_el to i64\n  %pg64 = zext i32 %group to i64\n  %src_sh_base = add nuw i64 0, 0\n  %blk_pg_base = mul nuw i64 %pg64, {bpp}\n"
    )
    lds = "".join(
        f"  br i1 %ok{k}, label %ld{k}_t, label %ld{k}_f\nld{k}_t:\n  %sidx{k} = add nuw i64 %src_sh_base, %e{k}\n"
        f"  %sp{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %SRC, i64 %sidx{k}\n  %sb{k} = load bfloat, bfloat addrspace(1)* %sp{k}, align 2\n"
        f"  %sf{k} = fpext bfloat %sb{k} to float\n  br label %ld{k}_m\nld{k}_f:\n  br label %ld{k}_m\nld{k}_m:\n"
        f"  %a{k} = phi float [ %sf{k}, %ld{k}_t ], [ 0.000000e+00, %ld{k}_f ]\n" for k in (0, 1)
    )
    ir = (
        f"\ndefine void @{kick_name}({sig}) local_unnamed_addr #0 {{\nentry:\n"
        "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n  %lane2_64 = zext i32 %lane2 to i64\n"
        f"{_emit_rad_sign_hoist(eff_mask)}\n{base_calc}  %tx_pg_off64 = shl nuw i64 %pg64, 9\n"
        "  %tx_p64 = getelementptr inbounds i64, i64 addrspace(1)* %TX, i64 %tx_pg_off64\n"
        "  %tx_p16 = bitcast i64 addrspace(1)* %tx_p64 to i16 addrspace(1)*\n  %tx_p32 = bitcast i64 addrspace(1)* %tx_p64 to i32 addrspace(1)*\n  br label %bh\n"
        f"bh:\n  %b = phi i32 [ %sg, %entry ], [ %bn, %bl ]\n  %bok = icmp ult i32 %b, {bpp}\n  br i1 %bok, label %bb, label %bx\n"
        "bb:\n  %b64 = zext i32 %b to i64\n  %gblk = add nuw i64 %blk_pg_base, %b64\n  %ebase = shl nuw i64 %gblk, 6\n"
        "  %e0 = add nuw i64 %ebase, %lane2_64\n  %e1 = or i64 %e0, 1\n"
        "  %ok0 = icmp ult i64 %e0, %tot_el64\n  %ok1 = icmp ult i64 %e1, %tot_el64\n  %any_ok = icmp ult i64 %ebase, %tot_el64\n"
        f"  br i1 %any_ok, label %ld0, label %bx\nld0:\n{lds}{fw_ir}\n{pk_ir}  br label %bl\n"
        f"bl:\n  %bn = add nuw i32 %b, 8\n  br label %bh\nbx:\n{_emit_air_pub_epilogue_ir('%group', pfx='akpub', sync_contract=sync_contract)}  ret void\n}}\n"
    )
    return AirKernelSpec(kick_name, "air_dyn", 256, k_args), ir


def _emit_stage_kick_ir(kick_name: str, *, sharded_tx: bool, sync_contract: Any = None) -> tuple[AirKernelSpec, str]:
    ty = "i16" if sharded_tx else "i64"
    k_args, sig = _stage_kick_abi(ty, ty, sharded_tx)
    if not sharded_tx:
        body = (
            "  %tqp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 3\n  %tqw = load i32, i32 addrspace(1)* %tqp, align 4\n"
            "  %pg64 = zext i32 %group to i64\n  %pg_qw = shl nuw i64 %pg64, 9\n  %tqw64 = zext i32 %tqw to i64\n  br label %st_h\n"
            "st_h:\n  %it = phi i32 [ 0, %entry ], [ %it_n, %st_l ]\n  %it_ok = icmp ult i32 %it, 16\n  br i1 %it_ok, label %st_b, label %st_x\n"
            "st_b:\n  %it5 = shl nuw i32 %it, 5\n  %qin = or i32 %it5, %tid\n  %q64 = zext i32 %qin to i64\n"
            "  %qidx = add nuw i64 %pg_qw, %q64\n  %qok = icmp ult i64 %qidx, %tqw64\n  br i1 %qok, label %st_cp, label %st_l\n"
            "st_cp:\n  %sp = getelementptr inbounds i64, i64 addrspace(1)* %SRC, i64 %qidx\n  %sv = load i64, i64 addrspace(1)* %sp, align 8\n"
            f"  %dp = getelementptr inbounds i64, i64 addrspace(1)* %TX, i64 %qidx\n  {_air_st(64, '%sv', '%dp', True)}\n  br label %st_l\n"
        )
    else:
        body = (
            "  %spp_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 5\n  %sh_pg = load i32, i32 addrspace(1)* %spp_p, align 4\n"
            "  %shb_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 6\n  %sh_b = load i32, i32 addrspace(1)* %shb_p, align 4\n"
            "  %sh_h = lshr i32 %sh_b, 1\n  %sh_id = udiv i32 %group, %sh_pg\n  %pg_in = urem i32 %group, %sh_pg\n"
            "  %sh_id64 = zext i32 %sh_id to i64\n  %sh_h64 = zext i32 %sh_h to i64\n  %pg_in64 = zext i32 %pg_in to i64\n"
            "  %src_sh_base = mul nuw i64 %sh_id64, %sh_h64\n  %pg_in_h = shl nuw i64 %pg_in64, 11\n"
            "  %g64 = zext i32 %group to i64\n  %dst_pg_h = shl nuw i64 %g64, 11\n  br label %st_h\n"
            "st_h:\n  %it = phi i32 [ 0, %entry ], [ %it_n, %st_l ]\n  %it_ok = icmp ult i32 %it, 64\n  br i1 %it_ok, label %st_b, label %st_x\n"
            "st_b:\n  %it5 = shl nuw i32 %it, 5\n  %hin = or i32 %it5, %tid\n  %h64 = zext i32 %hin to i64\n"
            "  %off_in_sh = add nuw i64 %pg_in_h, %h64\n  %hok = icmp ult i64 %off_in_sh, %sh_h64\n  br i1 %hok, label %st_cp, label %st_l\n"
            "st_cp:\n  %sidx = add nuw i64 %src_sh_base, %off_in_sh\n  %sp = getelementptr inbounds i16, i16 addrspace(1)* %SRC, i64 %sidx\n"
            "  %sv = load i16, i16 addrspace(1)* %sp, align 2\n  %didx = add nuw i64 %dst_pg_h, %h64\n"
            f"  %dp = getelementptr inbounds i16, i16 addrspace(1)* %TX, i64 %didx\n  {_air_st(16, '%sv', '%dp', True)}\n  br label %st_l\n"
        )
    ir = f"\ndefine void @{kick_name}({sig}) local_unnamed_addr #0 {{\nentry:\n{body}st_l:\n  %it_n = add nuw i32 %it, 1\n  br label %st_h\nst_x:\n{_emit_air_pub_epilogue_ir('%group', pfx='akpub', sync_contract=sync_contract)}  ret void\n}}\n"
    return AirKernelSpec(kick_name, "air_dyn", 32, k_args), ir


def _emit_cfg_epoch_ir(fields: Sequence[tuple[int, str]]) -> str:
    lines = [
        s for idx, var in ((0, "ep_lo"), (1, "ep_hi"), *fields)
        for s in (f"  %c{idx}p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 {idx}", f"  %{var} = load i32, i32 addrspace(1)* %c{idx}p, align 4")
    ]
    lines.extend(("  %eplo64 = zext i32 %ep_lo to i64", "  %ephi64 = zext i32 %ep_hi to i64", "  %ephish = shl nuw i64 %ephi64, 32", "  %exp_ep = or i64 %eplo64, %ephish"))
    return "\n".join(lines) + "\n"


def _emit_trailer_spin_ir(*, mode: str, bounded: bool, barrier_order: str = "wg_then_fence") -> str:
    spin_tail = "  %sp_n = add nuw i32 %sp, 1\n" + ("  %sp_more = icmp ult i32 %sp_n, 33554432\n  br i1 %sp_more, label %spin_h, label %aw_done\n" if bounded else "  br label %spin_h\n")
    if mode == "all_peers":
        hdr = (
            "  %is0 = icmp eq i32 %tid, 0\n  br i1 %is0, label %aw_h, label %aw_sync\n"
            "aw_h:\n  %ap = phi i32 [ 0, %entry ], [ %ap_n, %aw_done ]\n  %ap_ok = icmp ult i32 %ap, %n_peers\n  br i1 %ap_ok, label %aw_b, label %aw_sync\n"
            "aw_b:\n  %ps_base = mul nuw i32 %ap, %sh_pg\n  %ps_idx = add nuw i32 %ps_base, %group\n  %ps64 = zext i32 %ps_idx to i64\n"
            "  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %ps64\n  %sl_id = load i32, i32 addrspace(1)* %psp, align 4\n"
            "  %pm = mul nuw i32 %ap, %spp\n  %tslot = add nuw i32 %pm, %sl_id\n  %ts64 = zext i32 %tslot to i64\n"
        )
        done_blk = "aw_done:\n  %ap_n = add nuw i32 %ap, 1\n  br label %aw_h\n"
    elif mode == "gather_peer":
        hdr = (
            "  %is0 = icmp eq i32 %tid, 0\n  %need_aw = xor i1 %is_self, true\n  %do_aw = and i1 %is0, %need_aw\n  br i1 %do_aw, label %aw_b, label %aw_sync\n"
            "aw_b:\n  %ps_base = mul nuw i32 %p_idx, %sh_pg\n  %ps_idx = add nuw i32 %ps_base, %pg_in\n  %pgi64 = zext i32 %ps_idx to i64\n"
            "  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %pgi64\n  %sl_id = load i32, i32 addrspace(1)* %psp, align 4\n"
            "  %pm = mul nuw i32 %p_idx, %spp\n  %tslot = add nuw i32 %pm, %sl_id\n  %ts64 = zext i32 %tslot to i64\n"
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
        if barrier_order == "fence_then_wg" else
        "  call void @air.wg.barrier(i32 2, i32 1) #15\n  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
    )
    return (
        f"{hdr}  %tq64 = shl nuw i64 %ts64, 3\n  %tp = getelementptr inbounds i64, i64 addrspace(1)* %RX_TRAILERS, i64 %tq64\n  br label %spin_h\n"
        f"spin_h:\n  %sp = phi i32 [ 0, %aw_b ], [ %sp_n, %spin_st ]\n  %tv = {_air_ld(64, '%tp', True)}\n"
        "  %hit = icmp uge i64 %tv, %exp_ep\n  br i1 %hit, label %aw_done, label %spin_c\n"
        "spin_c:\n  %spm = and i32 %sp, 3\n  %spf = icmp eq i32 %spm, 0\n  br i1 %spf, label %spin_fn, label %spin_st\n"
        f"spin_fn:\n  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n  br label %spin_st\nspin_st:\n{spin_tail}{done_blk}aw_sync:\n{bar}"
    )


def _emit_fold_abi_signature(out_ty: str, *, local_cached: bool, multi_peer: bool, chain_pub: bool, has_out_scale: bool = False) -> tuple[list[tuple[str, str, str]], list[str]]:
    rx_nm, rx_k = ("RX_PEER_VA", "buf_r") if multi_peer else ("RX_DATA_0", "buf_rw")
    args: list[tuple[str, str, str]] = [
        ("buf_rw", "i64", "RX_TRAILERS"), ("buf_r" if local_cached else "buf_rw", "i64", "LOCAL_IN"),
        ("buf_rw" if chain_pub else "buf_w", out_ty, "OUT"), ("buf_r", "i32", "PAGE_SLOT"), ("buf_r", "i32", "CFG"), (rx_k, "i64", rx_nm),
    ]
    params: list[str] = [
        "i64 addrspace(1)* noundef %RX_TRAILERS",
        f"i64 addrspace(1)* {'nocapture noundef readonly ' if local_cached else 'noundef '}%LOCAL_IN",
        f"{out_ty} addrspace(1)* {'noundef ' if chain_pub else 'nocapture noundef writeonly '}%OUT",
        "i32 addrspace(1)* nocapture noundef readonly %PAGE_SLOT", "i32 addrspace(1)* nocapture noundef readonly %CFG",
        f"i64 addrspace(1)* {'nocapture noundef readonly ' if multi_peer else 'noundef '}%{rx_nm}",
    ]
    if chain_pub:
        args.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
        params.extend(["i64 addrspace(1)* noundef %pub_ring", "i32 addrspace(1)* noundef %pub_done", "i32 addrspace(1)* nocapture noundef readonly %pub_cfg"])
    if has_out_scale:
        args.append(("buf_w", "float", "OUT_SCALE"))
        params.append("float addrspace(1)* nocapture noundef writeonly %OUT_SCALE")
    args.extend([("tid", "", "tid"), ("group_u1", "", "group")])
    params.extend(["i32 noundef %tid", "i32 noundef %group"])
    return args, params


def _emit_bfloat_guarded_store_pair(iz0: str, iz1: str, *, apply_sign: bool = True) -> str:
    pre = f"  %ov0 = fmul fast float {iz0}, %rs0\n  %ov1 = fmul fast float {iz1}, %rs1\n" if apply_sign else ""
    v0, v1 = ("%ov0", "%ov1") if apply_sign else (iz0, iz1)
    return pre + "".join(
        f"  br i1 %ok{k}, label %st{k}_t, label %st{k}_e\nst{k}_t:\n  %ob{k} = fptrunc float {v0 if k == 0 else v1} to bfloat\n"
        f"  %op{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 %e{k}\n  store bfloat %ob{k}, bfloat addrspace(1)* %op{k}, align 2\n  br label %st{k}_e\nst{k}_e:\n"
        for k in (0, 1)
    )


def _emit_fwht64_i8_guarded_store_pair(z0: str, z1: str, pfx: str = "fwq") -> str:
    """Zero-IFWHT64 exit: quantize reduced frequency-domain block ``(z0, z1)`` directly to ``(OUT: i8, OUT_SCALE: f32)``."""
    p = f"%{pfx}"
    stores = "".join(
        f"  br i1 %ok{k}, label %{pfx}_st{k}_t, label %{pfx}_st{k}_e\n{pfx}_st{k}_t:\n"
        f"  {p}_op{k} = getelementptr inbounds i8, i8 addrspace(1)* %OUT, i64 %e{k}\n"
        f"  store i8 {p}_q{k}, i8 addrspace(1)* {p}_op{k}, align 1\n  br label %{pfx}_st{k}_e\n{pfx}_st{k}_e:\n"
        for k in (0, 1)
    )
    return (
        f"  {p}_ab0 = call fast float @air.fast_fabs.f32(float {z0}) #4\n  {p}_ab1 = call fast float @air.fast_fabs.f32(float {z1}) #4\n"
        f"  {p}_abm = call fast float @air.fast_fmax.f32(float {p}_ab0, float {p}_ab1) #4\n  {p}_bmax = call fast float @air.simd_max.f32(float {p}_abm) #15\n"
        f"  {p}_sc = fdiv fast float {p}_bmax, 1.270000e+02\n  {p}_nz = fcmp fast ogt float {p}_bmax, 0x3D70000000000000\n"
        f"  {p}_invr = fdiv fast float 1.270000e+02, {p}_bmax\n  {p}_inv = select i1 {p}_nz, float {p}_invr, float 0.000000e+00\n"
        f"  {p}_s0 = fmul fast float {z0}, {p}_inv\n  {p}_s1 = fmul fast float {z1}, {p}_inv\n"
        f"  {p}_r0 = call fast float @air.fast_rint.f32(float {p}_s0) #4\n  {p}_r1 = call fast float @air.fast_rint.f32(float {p}_s1) #4\n"
        f"  {p}_c0 = call fast float @air.fast_clamp.f32(float {p}_r0, float -1.270000e+02, float 1.270000e+02) #4\n"
        f"  {p}_c1 = call fast float @air.fast_clamp.f32(float {p}_r1, float -1.270000e+02, float 1.270000e+02) #4\n"
        f"  {p}_q0 = call i8 @air.convert.s.i8.f.f32(float {p}_c0) #4\n  {p}_q1 = call i8 @air.convert.s.i8.f.f32(float {p}_c1) #4\n{stores}"
        f"  {p}_l0 = icmp eq i32 %lane, 0\n  br i1 {p}_l0, label %{pfx}_scw, label %{pfx}_scd\n{pfx}_scw:\n"
        f"  {p}_scp = getelementptr inbounds float, float addrspace(1)* %OUT_SCALE, i64 %gblk\n"
        f"  store float {p}_sc, float addrspace(1)* {p}_scp, align 4\n  br label %{pfx}_scd\n{pfx}_scd:\n"
    )


def _emit_dual_width_copy_ir(*, out_ty: str, is_gather: bool, is_rx: bool, local_cached: bool, multi_peer: bool, chain_pub: bool) -> str:
    def _rx_ld(w: int, idx: str, dst: str, sfx: str) -> str:
        if not multi_peer:
            bc = "" if w == 64 else f"  %rx16_{sfx} = bitcast i64 addrspace(1)* %RX_DATA_0 to i16 addrspace(1)*\n"
            base = "%RX_DATA_0" if w == 64 else f"%rx16_{sfx}"
            return f"{bc}  %rp{w}_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {base}, i64 {idx}\n  {dst} = {_air_ld(w, f'%rp{w}_{sfx}', True)}"
        return (
            f"  %p64_{sfx} = zext i32 %p_idx to i64\n  %vap_{sfx} = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 %p64_{sfx}\n"
            f"  %pbase_{sfx} = load i64, i64 addrspace(1)* %vap_{sfx}, align 8\n  %sb_{sfx} = shl nuw i64 {idx}, {3 if w == 64 else 1}\n"
            f"  %rva_{sfx} = add i64 %pbase_{sfx}, %sb_{sfx}\n  %rp{w}_{sfx} = inttoptr i64 %rva_{sfx} to i{w} addrspace(1)*\n  {dst} = {_air_ld(w, f'%rp{w}_{sfx}', True)}"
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
                f"cp{w}_loc:\n  %lp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {loc_base}, i64 {idx_v}\n  %lv_{sfx} = {_air_ld(w, f'%lp_{sfx}', not local_cached)}\n  br label %cp{w}_st\n"
                f"cp{w}_rx:\n{_rx_ld(w, idx_v, f'%rv_{sfx}', sfx)}\n  br label %cp{w}_st\n"
                f"cp{w}_st:\n  %val_{sfx} = phi i{w} [ %lv_{sfx}, %cp{w}_loc ], [ %rv_{sfx}, %cp{w}_rx ]\n  {dst_i} = add nuw i64 %dsh_{sfx}, {idx_v}\n"
            )
        else:
            init_off, pg_src = "", "%fpg64"
            ld_ir = _rx_ld(w, idx_v, f"%val_{sfx}", sfx) if is_rx else f"  %lp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {loc_base}, i64 {idx_v}\n  %val_{sfx} = {_air_ld(w, f'%lp_{sfx}', not local_cached)}"
            load_body = f"{ld_ir}\n  {dst_i} = add nuw i64 {idx_v}, 0\n"
        blocks.append(
            f"cp{w}_init:\n  %shn_{sfx} = lshr i32 %tot_b, {sh_b_shift}\n  {lim_v} = zext i32 %shn_{sfx} to i64\n"
            f"{init_off}  %pg_{sfx} = shl nuw i64 {pg_src}, {pg_shift}\n  {out_p} = bitcast {out_ty} addrspace(1)* %OUT to i{w} addrspace(1)*\n{bc_loc}  br label %cp{w}_h\n"
            f"cp{w}_h:\n  %it_{sfx} = phi i32 [ 0, %cp{w}_init ], [ %itn_{sfx}, %cp{w}_l ]\n  %ok_{sfx} = icmp ult i32 %it_{sfx}, {n_it}\n  br i1 %ok_{sfx}, label %cp{w}_b, label %done_all\n"
            f"cp{w}_b:\n  %its_{sfx} = shl nuw i32 %it_{sfx}, 5\n  %q_{sfx} = or i32 %its_{sfx}, %tid\n  %q64_{sfx} = zext i32 %q_{sfx} to i64\n"
            f"  {idx_v} = add nuw i64 %pg_{sfx}, %q64_{sfx}\n  %in_{sfx} = icmp ult i64 {idx_v}, {lim_v}\n  br i1 %in_{sfx}, label %cp{w}_go, label %cp{w}_l\n"
            f"cp{w}_go:\n{load_body}  %dp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {out_p}, i64 {dst_i}\n  {_air_st(w, f'%val_{sfx}', f'%dp_{sfx}', chain_pub)}\n  br label %cp{w}_l\n"
            f"cp{w}_l:\n  %itn_{sfx} = add nuw i32 %it_{sfx}, 1\n  br label %cp{w}_h\n"
        )
    return "".join(blocks)


def compile_mesh0_aot_collective_metallib(
    cap: AirCapability | None = None, *, dtype: str = "bf16", monoid_kind: str = "c0_sum",
    await_mode: str = "reduce", n_peers: int = 1, local_cached: bool = False, sharded_tx: bool = False,
    chain_pub: bool = False, wire_codec: str = "bf16", out_basis: str = "id", rad_sign_mask: int | None = None,
    sync_contract: Any = None, validate: bool = True,
) -> tuple[bytes, tuple[str, str]]:
    """Compile the singular SPEC-09 AOT stage-kick + await kernel for ALL collectives, codecs & world sizes (2..32)."""
    if (resolved := cap or resolve_air_capability()) is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    is_f32 = str(dtype).strip().lower() in ("f32", "fp32", "float32")
    mk, wc = str(monoid_kind).strip().lower(), str(wire_codec or "bf16").strip().lower()
    ob = str(out_basis or "id").strip().lower()
    if mk not in ("c0_sum", "c0_max", "c0_min", "overwrite"):
        raise ValueError(f"Unsupported AOT monoid_kind={monoid_kind!r}")
    if await_mode not in ("reduce", "gather", "copy_rx", "copy_local"):
        raise ValueError(f"Unsupported AOT await_mode={await_mode!r}")
    if wc not in WIRE_CODEC_PAGE_SPEC:
        raise ValueError(f"Unsupported AOT wire_codec={wire_codec!r}")
    if ob not in ("id", "fwht64_i8", "fwht64_bf16"):
        raise ValueError(f"Unsupported AOT out_basis={out_basis!r}; expected 'id', 'fwht64_i8', or 'fwht64_bf16'")
    if is_f32 or (await_mode == "reduce" and mk != "c0_sum") or await_mode in ("gather", "copy_local"):
        wc = "bf16"
    is_fwht64_i8, is_fwht64_bf16 = ob == "fwht64_i8", ob == "fwht64_bf16"
    is_fwht64_exit = is_fwht64_i8 or is_fwht64_bf16
    if is_fwht64_exit and (wc not in ("had8", "had6_pk") or chain_pub):
        raise ValueError(f"AOT out_basis={ob!r} requires compressed wire_codec in ('had8', 'had6_pk') and chain_pub=False; got wire_codec={wc!r}, chain_pub={chain_pub}")
    eff_rad_mask = _RAD_SIGN_MASK if rad_sign_mask is None else (int(rad_sign_mask) & ((1 << 64) - 1))
    np_int = max(0, int(n_peers))
    multi_peer, out_ty = np_int >= 2, ("float" if is_f32 else "bfloat")
    ob_tag = "_fwht64i8" if is_fwht64_i8 else ("_fwht64bf16" if is_fwht64_bf16 else "")
    tag = f"aot_{await_mode}_{'f32' if is_f32 else 'bf16'}_{mk}_{wc}_{'mp' if multi_peer else f'p{np_int}'}{'_lc' if local_cached else ''}{'_stx' if sharded_tx else ''}{'_cp' if chain_pub else ''}{ob_tag}"
    kick_name, fold_name = f"air_mesh0_aot_stage_kick_{tag}", f"air_mesh0_aot_await_{tag}"
    chain_ir = _emit_air_pub_epilogue_ir("%group", pfx="afpub", sync_contract=sync_contract) if chain_pub else ""

    if wc in ("had8", "had6_pk"):
        bpp = WIRE_CODEC_PAGE_SPEC[wc][0]
        sp_kick, ir_kick = _emit_compressed_stage_kick_ir(kick_name, wire_codec=wc, sharded_tx=sharded_tx, sync_contract=sync_contract, rad_sign_mask=eff_rad_mask)
        fold_out_ty = "i64" if chain_pub else ("i8" if is_fwht64_i8 else "bfloat")
        f_args, f_params = _emit_fold_abi_signature(fold_out_ty, local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub, has_out_scale=is_fwht64_i8)
        if await_mode == "reduce":
            if local_cached:
                lfw_ir, l0_v, l1_v = _emit_fwht64_ssa("%la0", "%la1", "%lane", "lfw", apply_sign=True)
                loc_init_ir = (
                    "  %loc_bf = bitcast i64 addrspace(1)* %LOCAL_IN to bfloat addrspace(1)*\n"
                    + "".join(
                        f"  br i1 %ok{k}, label %lld{k}_t, label %lld{k}_f\nlld{k}_t:\n"
                        f"  %lsp{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %loc_bf, i64 %e{k}\n"
                        f"  %lsb{k} = load bfloat, bfloat addrspace(1)* %lsp{k}, align 2\n  %lsf{k} = fpext bfloat %lsb{k} to float\n"
                        f"  br label %lld{k}_m\nlld{k}_f:\n  br label %lld{k}_m\nlld{k}_m:\n  %la{k} = phi float [ %lsf{k}, %lld{k}_t ], [ 0.000000e+00, %lld{k}_f ]\n" for k in (0, 1)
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
                    f"{ru_ir}  %n0 = fadd fast float %sum0, {r0_v}\n  %n1 = fadd fast float %sum1, {r1_v}\n  br label %pf_l\npf_l:\n  %fp_n = add nuw i32 %fp, 1\n  br label %pf_h\npf_x:\n"
                )
                rx_ptr_setup = ""
            if chain_pub:
                out_write_ir = _emit_had_pack_block_ir(wc, "%sum0", "%sum1", "%out_p16", "%out_p32", "%b", "cpk")
                out_ptr_setup = "  %out_p64 = getelementptr inbounds i64, i64 addrspace(1)* %OUT, i64 %pg_qoff\n  %out_p16 = bitcast i64 addrspace(1)* %out_p64 to i16 addrspace(1)*\n  %out_p32 = bitcast i64 addrspace(1)* %out_p64 to i32 addrspace(1)*\n"
            elif is_fwht64_i8:
                out_write_ir, out_ptr_setup = _emit_fwht64_i8_guarded_store_pair("%sum0", "%sum1", "fwq"), ""
            elif is_fwht64_bf16:
                out_write_ir, out_ptr_setup = _emit_bfloat_guarded_store_pair("%sum0", "%sum1", apply_sign=False), ""
            else:
                ifw_ir, iz0, iz1 = _emit_fwht64_ssa("%sum0", "%sum1", "%lane", "ifw", apply_sign=False)
                out_write_ir, out_ptr_setup = f"{ifw_ir}\n{_emit_bfloat_guarded_store_pair(iz0, iz1)}", ""
            cfg_ir = _emit_cfg_epoch_ir(((2, "tot_el"), (3, "n_peers"), (4, "spp"), (5, "sh_pg")))
            spin_ir = _emit_trailer_spin_ir(mode="all_peers", bounded=False, barrier_order="fence_then_wg")
            ptr_setup = (
                "  %pg_qoff = shl nuw i64 %pg64, 9\n  %pg_boff = shl nuw i64 %pg64, 12\n"
                "  %loc_p64 = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %pg_qoff\n"
                f"  %loc_p16 = bitcast i64 addrspace(1)* %loc_p64 to i16 addrspace(1)*\n  %loc_p32 = bitcast i64 addrspace(1)* %loc_p64 to i32 addrspace(1)*\n{rx_ptr_setup}{out_ptr_setup}"
            )
            blk_body = f"{loc_init_ir}  br label %loc_dn\nloc_dn:\n{peer_fold_ir}{out_write_ir}"
        else:
            ru_ir, r0_v, r1_v = _emit_had_unpack_block_ir(wc, "%rx0_p16", "%rx0_p32", "%b", "ru0", coherent=True)
            cfg_ir, spin_ir = _emit_cfg_epoch_ir(((2, "tot_el"),)), _emit_trailer_spin_ir(mode="single_rx", bounded=False, barrier_order="fence_then_wg")
            ptr_setup = (
                "  %pg_boff = shl nuw i64 %pg64, 12\n  %pbase = load i64, i64 addrspace(1)* %RX_PEER_VA, align 8\n"
                "  %rva = add i64 %pbase, %pg_boff\n  %rx0_p16 = inttoptr i64 %rva to i16 addrspace(1)*\n  %rx0_p32 = inttoptr i64 %rva to i32 addrspace(1)*\n"
                if multi_peer else
                "  %pg_qoff = shl nuw i64 %pg64, 9\n  %rx0_p64 = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %pg_qoff\n"
                "  %rx0_p16 = bitcast i64 addrspace(1)* %rx0_p64 to i16 addrspace(1)*\n  %rx0_p32 = bitcast i64 addrspace(1)* %rx0_p64 to i32 addrspace(1)*\n"
            )
            if is_fwht64_i8:
                blk_body = f"{ru_ir}{_emit_fwht64_i8_guarded_store_pair(r0_v, r1_v, 'fwq')}"
            elif is_fwht64_bf16:
                blk_body = f"{ru_ir}{_emit_bfloat_guarded_store_pair(r0_v, r1_v, apply_sign=False)}"
            else:
                ifw_ir, iz0, iz1 = _emit_fwht64_ssa(r0_v, r1_v, "%lane", "ifw", apply_sign=False)
                blk_body = f"{ru_ir}{ifw_ir}\n{_emit_bfloat_guarded_store_pair(iz0, iz1)}"
        rad_hoist_ir = "" if (is_fwht64_exit and not local_cached) else f"{_emit_rad_sign_hoist(eff_rad_mask)}\n"
        ir_fold = (
            f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
            "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n  %lane2_64 = zext i32 %lane2 to i64\n"
            f"{rad_hoist_ir}{cfg_ir}{spin_ir}  %pg64 = zext i32 %group to i64\n  %blk_pg_base = mul nuw i64 %pg64, {bpp}\n"
            f"  %tot_el64 = zext i32 %tot_el to i64\n{ptr_setup}  br label %bh\n"
            f"bh:\n  %b = phi i32 [ %sg, %aw_sync ], [ %bn, %bl ]\n  %bok = icmp ult i32 %b, {bpp}\n  br i1 %bok, label %bb, label %bx\n"
            "bb:\n  %b64 = zext i32 %b to i64\n  %gblk = add nuw i64 %blk_pg_base, %b64\n  %ebase = shl nuw i64 %gblk, 6\n"
            "  %e0 = add nuw i64 %ebase, %lane2_64\n  %e1 = or i64 %e0, 1\n  %ok0 = icmp ult i64 %e0, %tot_el64\n  %ok1 = icmp ult i64 %e1, %tot_el64\n"
            f"  %any_ok = icmp ult i64 %ebase, %tot_el64\n  br i1 %any_ok, label %do_b, label %bx\ndo_b:\n{blk_body}  br label %bl\n"
            f"bl:\n  %bn = add nuw i32 %b, 8\n  br label %bh\nbx:\n{chain_ir}  ret void\n}}\n"
        )
        fold_threads = 256
    else:
        sp_kick, ir_kick = _emit_stage_kick_ir(kick_name, sharded_tx=sharded_tx, sync_contract=sync_contract)
        f_args, f_params = _emit_fold_abi_signature(out_ty, local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub)
        if await_mode == "reduce":
            n_el = 2 if is_f32 else 4
            lu_ir, lv = _emit_unpack_ir("%lw", "lv", is_f32)
            stores_ir = _emit_pack_store_ir(is_f32, out_ty, coherent_out=chain_pub)
            if not multi_peer:
                ru_ir, rv = _emit_unpack_ir("%rw_0", "rv0", is_f32)
                comb = "\n".join(_emit_comb_ir(lv[k], rv[k], f"%pa{k}", mk) for k in range(n_el))
                fold_body = f"  %rp_0 = getelementptr inbounds i64, i64 addrspace(1)* %RX_DATA_0, i64 %lqw\n  %rw_0 = {_air_ld(64, '%rp_0', True)}\n{ru_ir}\n{comb}\n"
            else:
                ru_ir, rv = _emit_unpack_ir("%rw", "rv", is_f32)
                phis = "\n".join(f"  %pa{k} = phi float [ {lv[k]}, %fl_b ], [ %cb{k}, %pf_l ]" for k in range(n_el))
                comb = "\n".join(_emit_comb_ir(f"%pa{k}", rv[k], f"%cb{k}", mk) for k in range(n_el))
                fold_body = (
                    f"  %lqwb = shl nuw i64 %lqw, 3\n  br label %pf_h\npf_h:\n  %fp = phi i32 [ 0, %fl_b ], [ %fp_n, %pf_l ]\n{phis}\n"
                    "  %fp_ok = icmp ult i32 %fp, %n_peers\n  br i1 %fp_ok, label %pf_b, label %pf_x\npf_b:\n"
                    "  %fp64 = zext i32 %fp to i64\n  %vap = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 %fp64\n"
                    "  %pbase = load i64, i64 addrspace(1)* %vap, align 8\n  %rva = add i64 %pbase, %lqwb\n"
                    f"  %rap = inttoptr i64 %rva to i64 addrspace(1)*\n  %rw = {_air_ld(64, '%rap', True)}\n{ru_ir}\n{comb}\n  br label %pf_l\npf_l:\n  %fp_n = add nuw i32 %fp, 1\n  br label %pf_h\npf_x:\n"
                )
            ir_fold = (
                f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
                f"{_emit_cfg_epoch_ir(((2, 'tot_el'), (3, 'n_peers'), (4, 'spp'), (5, 'sh_pg')))}{_emit_trailer_spin_ir(mode='all_peers', bounded=True)}"
                "  %fpg64 = zext i32 %group to i64\n  %fpg_qw = shl nuw i64 %fpg64, 9\n  %tel64 = zext i32 %tot_el to i64\n  br label %fl_h\n"
                "fl_h:\n  %it = phi i32 [ 0, %aw_sync ], [ %it_n, %fl_l ]\n  %it_ok = icmp ult i32 %it, 16\n  br i1 %it_ok, label %fl_b, label %fl_x\n"
                "fl_b:\n  %fi5 = shl nuw i32 %it, 5\n  %fqin = or i32 %fi5, %tid\n  %fq64 = zext i32 %fqin to i64\n"
                f"  %lqw = add nuw i64 %fpg_qw, %fq64\n  %lp = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %lqw\n  %lw = {_air_ld(64, '%lp', not local_cached)}\n{lu_ir}\n{fold_body}"
                f"  %eb = shl nuw i64 %lqw, {1 if is_f32 else 2}\n{stores_ir}\n  br label %fl_l\nfl_l:\n  %it_n = add nuw i32 %it, 1\n  br label %fl_h\nfl_x:\n{chain_ir}  ret void\n}}\n"
            )
        elif await_mode == "gather":
            ir_fold = (
                f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
                f"{_emit_cfg_epoch_ir(((4, 'spp'), (5, 'sh_pg'), (6, 'tot_b'), (7, 'self_r')))}"
                "  %src_r = udiv i32 %group, %sh_pg\n  %pg_in = urem i32 %group, %sh_pg\n  %is_self = icmp eq i32 %src_r, %self_r\n"
                "  %gt_self = icmp ugt i32 %src_r, %self_r\n  %sub1 = zext i1 %gt_self to i32\n  %p_idx = sub i32 %src_r, %sub1\n"
                f"{_emit_trailer_spin_ir(mode='gather_peer', bounded=True)}  %sh_m8 = and i32 %tot_b, 7\n  %use_64 = icmp eq i32 %sh_m8, 0\n"
                "  %sr64 = zext i32 %src_r to i64\n  %pgi64_c = zext i32 %pg_in to i64\n  br i1 %use_64, label %cp64_init, label %cp16_init\n"
                f"{_emit_dual_width_copy_ir(out_ty=out_ty, is_gather=True, is_rx=False, local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub)}done_all:\n{chain_ir}  ret void\n}}\n"
            )
        else:
            is_rx = await_mode == "copy_rx"
            aw_sec = _emit_trailer_spin_ir(mode="single_rx", bounded=True) if is_rx else "  br label %aw_sync\naw_sync:\n"
            ir_fold = (
                f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n{_emit_cfg_epoch_ir(((6, 'tot_b'),))}{aw_sec}"
                "  %bm8 = and i32 %tot_b, 7\n  %use_64 = icmp eq i32 %bm8, 0\n  %fpg64 = zext i32 %group to i64\n  br i1 %use_64, label %cp64_init, label %cp16_init\n"
                f"{_emit_dual_width_copy_ir(out_ty=out_ty, is_gather=False, is_rx=is_rx, local_cached=local_cached, multi_peer=False, chain_pub=chain_pub)}done_all:\n{chain_ir}  ret void\n}}\n"
            )
        fold_threads = 32

    mb = AirModuleBuilder(resolved, module_name=f"mesh0_aot_{tag}")
    mb._register(sp_kick, ir_kick)
    mb._register(AirKernelSpec(fold_name, "air_dyn", fold_threads, tuple(f_args)), ir_fold)
    return compile_air_metallib(mb.build_ir(), resolved, validate=validate), (kick_name, fold_name)


def build_transfer_bindings(
    session: Mesh0AotSession, crossing: DirectRingCrossing, *, in_buf: Any, in_off: int, out_buf: Any,
    out_off: int, local_cached: bool, chain_pub: bool, local_in_buf: Any = None, local_in_off: int | None = None,
    out_scale_buf: Any = None, out_scale_off: int = 0,
) -> tuple[tuple[tuple[tuple[int, Any, int], ...], ...], tuple[tuple[tuple[int, Any, int], ...], ...]]:
    """Build per-generation `(kick_gen, fold_gen)` buffer-binding tables for the singular AOT primitive."""
    is_sharded = crossing.collective_kind in ("reducescatter", "all_to_all")
    loc_b = in_buf if local_in_buf is None else local_in_buf
    loc_o = (in_off + (session.rank * crossing.shard_bytes if is_sharded else 0)) if local_in_off is None else int(local_in_off)
    loc_tx_off = (session.rank * crossing.pages_per_frame * _MESH_PAGE_BYTES) if is_sharded else 0
    use_in_direct = local_cached and (loc_o % (2 if crossing.wire_codec in ("had8", "had6_pk") else 8) == 0)

    kick_list, fold_list = [], []
    for g in range(session.gen_slots):
        kb = [(0, in_buf, in_off), (1, crossing.tx_bufs[g], 0), (2, session.gpu_ring_buf, session.gpu_ring_bias), (3, crossing.pub_done_bufs[g], 0), (4, crossing.pub_cfg_bufs[g], 0)]
        if crossing.sharded_tx:
            kb.append((5, crossing.await_cfg_bufs[g], 0))
        kick_list.append(tuple(kb))
        rx_buf = crossing.rx_peer_va_bufs[g] if crossing.n_peers >= 2 else (crossing.rx_bufs[g][0] if crossing.n_peers == 1 else crossing.tx_bufs[g])
        fb = [
            (0, crossing.rx_trailer_bufs[g], 0),
            (1, loc_b, loc_o) if use_in_direct else (1, crossing.tx_bufs[g], loc_tx_off),
            (2, out_buf, out_off), (3, crossing.page_slot_buf, 0), (4, crossing.await_cfg_bufs[g], 0), (5, rx_buf, 0),
        ]
        if chain_pub:
            fb.extend(((6, session.gpu_ring_buf, session.gpu_ring_bias), (7, crossing.pub_done_bufs[g], 0), (8, crossing.pub_cfg_bufs[g], 0)))
        if out_scale_buf is not None:
            fb.append((len(fb), out_scale_buf, int(out_scale_off)))
        fold_list.append(tuple(fb))
    return tuple(kick_list), tuple(fold_list)


__all__ = [
    "DirectRingCrossing", "LiveMeshDmaCaps", "Mesh0AotSession", "Mesh0DirectRingSession",
    "WIRE_CODEC_PAGE_SPEC", "_emit_pub_had_flush_ir", "build_transfer_bindings",
    "compile_mesh0_aot_collective_metallib", "wire_codec_pages_for_elems",
]
