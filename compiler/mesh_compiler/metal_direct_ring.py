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

from .abi_schema import MESH_PAGE_BYTES as _MESH_PAGE_BYTES, WIRE_CODEC_PAGE_SPEC, is_compressed_wire_codec, resolve_wire_page_spec
from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _emit_air_pub_epilogue_ir,
    _emit_fwht64_ssa,
    _emit_rad_sign_hoist,
    compile_air_metallib,
)
from .hardware_model import AirCapability
from .wave_arena_ir import CooperativePageTablePlan, PersistentStatePort, ProgramPageTableEntry, pack_cooperative_page_table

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
    if is_compressed_wire_codec(wc):
        bpp = resolve_wire_page_spec(wc)[0]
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
    slab_buf: Any = None; page_table_plan: CooperativePageTablePlan | None = None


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
            page_bytes=int(c.page_bytes), bulk_stride_pages=int(c.bulk_stride_pages),
            direct_ring_slots=int(self.num_slots), gpu_ring_slots=int(self.num_slots), gen_slots=int(self.gen_slots),
            lane_wr_depth=int(c.lane_wr_depth), max_row_strips=int(c.max_row_strips),
            hop_alpha_us=max(0.1, float(c.hop_alpha_us)),
            doorbell_alpha_us=max(0.001, float(c.doorbell_alpha_us)),
            db_gather_alpha_us=max(0.5, float(c.db_gather_alpha_us)),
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
        arches: dict[int, Any] = {}
        for src_list in ((stat.get("nodes") if isinstance(stat, dict) else ()), (smap.get("nodes") or ())):
            for nd in (src_list or ()):
                if isinstance(nd, dict) and str(nd.get("model") or ""):
                    nid = nd.get("node") if "node" in nd else nd.get("id")
                    if nid is not None:
                        arches[int(nid)] = resolve_node_arch_from_model(str(nd["model"]))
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
        if wc not in ("bf16", "fp32") and not is_compressed_wire_codec(wc):
            raise ValueError(f"Unsupported solved wire_codec={wc!r} for {op_id!r}")
        role = str(stage_plan.role).strip().lower()
        shard_bytes, shard_pages, tx_pages = max(1, int(stage_plan.shard_bytes)), max(1, int(stage_plan.shard_pages)), max(1, int(stage_plan.tx_pages))
        in_b = shard_bytes if in_bytes is None else int(in_bytes)
        out_b = shard_bytes if out_bytes is None else int(out_bytes)
        sharded_tx = (ck in ("reducescatter", "all_to_all")) and (is_compressed_wire_codec(wc) or (shard_bytes % _MESH_PAGE_BYTES) != 0)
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

        # Pack ALL crossing buffers (DMA TX/RX/trailers/relay + GPU control) into ONE cooperative page-table slab.
        page_slot_sz = max(256, len(page_slot_map) * 4)
        total_rx_trailer_bytes = max(_MESH_PAGE_BYTES, ((max(1, n_rx_peers) * slots_per_peer * _AOT_TRAILER_BYTES + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES) * _MESH_PAGE_BYTES)
        n_non_relay_tx = sum(1 for e in tx_events if not e[10])
        pub_cfg_sz = max(256, (6 + 2 * strip_count + 3 * n_non_relay_tx) * 4)
        pub_done_sz = max(256, strip_count * 64)
        va_sz = max(256, n_rx_peers * 8)
        def _port(pid: str, sz: int, al: int) -> PersistentStatePort:
            return PersistentStatePort(pid, pid, pid, sz, align_bytes=al)

        ports: list[PersistentStatePort] = [_port("page_slot", page_slot_sz, 256)]
        for g in range(self.gen_slots):
            ports.extend((
                _port(f"tx_{g}", tx_pages * _MESH_PAGE_BYTES, _MESH_PAGE_BYTES),
                _port(f"tx_tr_{g}", _MESH_PAGE_BYTES, _MESH_PAGE_BYTES),
                _port(f"rx_tr_{g}", total_rx_trailer_bytes, _MESH_PAGE_BYTES),
            ))
            for p_idx in range(n_rx_peers):
                ports.append(_port(f"rx_{g}_{p_idx}", shard_pages * _MESH_PAGE_BYTES, _MESH_PAGE_BYTES))
            if n_rx_peers >= 2:
                ports.append(_port(f"rx_va_{g}", va_sz, 256))
            for r_idx, ev in enumerate(tx_events):
                if ev[10]:
                    ports.append(_port(f"relay_{g}_{r_idx}", (ev[9] + 1) * _MESH_PAGE_BYTES, _MESH_PAGE_BYTES))
            ports.extend((
                _port(f"pub_cfg_{g}", pub_cfg_sz, 256),
                _port(f"pub_done_{g}", pub_done_sz, 256),
                _port(f"await_cfg_{g}", 256, 256),
            ))
        pt_plan = pack_cooperative_page_table(
            (ProgramPageTableEntry(f"crossing_{len(self.crossings)}_{op_id}", 0, (), (), tuple(ports)),),
            page_bytes=_MESH_PAGE_BYTES,
        )
        slab_buf = self._device.alloc_buffer(pt_plan.total_page_table_bytes)
        po = pt_plan.persistent_offsets

        def _slice(pid: str, sz: int) -> Any:
            return slab_buf.slice(po[pid], sz)

        page_slot_buf = _slice("page_slot", page_slot_sz)
        page_slot_buf.copy_from_bytes(struct.pack(f"<{len(page_slot_map)}I", *page_slot_map))
        tx_bufs = tuple(_slice(f"tx_{g}", tx_pages * _MESH_PAGE_BYTES) for g in range(self.gen_slots))
        if n_rx_peers >= 2:
            self._rx_resident_bufs.append(slab_buf)
            self._rx_resident_cache = None

        rx_bufs, rx_peer_va_bufs, tx_trailer_bufs, rx_trailer_bufs = [], [], [], []
        pub_cfg_bufs, pub_done_bufs, await_cfg_bufs, strip_plans_all, relay_bufs_all = [], [], [], [], []

        for g in range(self.gen_slots):
            tx_p0 = _require_page(tx_bufs[g], "TX")
            tx_tr = _slice(f"tx_tr_{g}", _MESH_PAGE_BYTES)
            rx_tr = _slice(f"rx_tr_{g}", total_rx_trailer_bytes)
            tx_tr_p0, rx_tr_p0 = _require_page(tx_tr, "trailer"), _require_page(rx_tr, "trailer")

            g_rx_peers = tuple(_slice(f"rx_{g}_{p_idx}", shard_pages * _MESH_PAGE_BYTES) for p_idx in range(n_rx_peers))
            if n_rx_peers >= 2:
                va_buf = _slice(f"rx_va_{g}", va_sz)
                va_buf.copy_from_bytes(struct.pack(f"<{n_rx_peers}Q", *(int(b.gpu_address) for b in g_rx_peers)))
                rx_peer_va_bufs.append(va_buf)

            strip_pushes: list[list[tuple[int, int]]] = [[] for _ in range(strip_count)]
            relay_stg: dict[tuple[int, int, int, int], tuple[int, int, int, int, int]] = {}
            for r_idx, (_pos, s_r, d_r, st, sid, nxt, out_cab, spb, spg, npg, is_relay) in enumerate(tx_events):
                out_port = self._rank_direct_ports[nxt][out_cab]
                tx_list = self._port_tx_ops_by_gen[out_port][g]
                local_tx_idx = len(tx_list)
                if not is_relay:
                    tx_list.append(_MeshAotTxOp(tx_p0 + spb + spg, npg, 0, tx_tr_p0, 0))
                    strip_pushes[st].append((out_port, local_tx_idx))
                else:
                    stg_buf = _slice(f"relay_{g}_{r_idx}", (npg + 1) * _MESH_PAGE_BYTES)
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
            pub_cfg_bufs.append(_slice(f"pub_cfg_{g}", pub_cfg_sz))
            pub_done_bufs.append(_slice(f"pub_done_{g}", pub_done_sz))
            await_cfg_bufs.append(_slice(f"await_cfg_{g}", 256))

        crossing = DirectRingCrossing(
            len(self.crossings), op_id, ck, fused_producer_op_id, in_b, out_b, shard_bytes, shard_bytes, int(total_elems),
            dtype_str, monoid_kind, await_mode, sharded_tx, has_tx, tx_pages, shard_pages, shard_pages, strip_count,
            expected_tgs_per_strip, row_tiles_per_strip, n_rx_peers, slots_per_peer, tx_bufs, tuple(rx_bufs),
            tuple(rx_peer_va_bufs), tuple(tx_trailer_bufs), tuple(rx_trailer_bufs), tuple(pub_cfg_bufs),
            tuple(pub_done_bufs), tuple(await_cfg_bufs), page_slot_buf, tuple(strip_plans_all), tuple(relay_bufs_all),
            True, wc, getattr(stage_plan, "sync_contract", None), slab_buf, pt_plan,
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
            total_qwords = cr.total_elems if is_compressed_wire_codec(cr.wire_codec) else (cr.in_bytes + 7) // 8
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
            pps_aw = max(1, cr.pages_per_frame // max(1, cr.strip_count))
            bps_aw = max(1, ((cr.total_elems + 63) // 64) // max(1, cr.strip_count))
            cr.await_cfg_bufs[g_slot].copy_from_bytes(
                struct.pack("<10I", epoch64 & 0xFFFFFFFF, (epoch64 >> 32) & 0xFFFFFFFF, cr.total_elems, cr.n_peers, cr.slots_per_peer, cr.pages_per_frame, cr.shard_bytes, self.rank, pps_aw, bps_aw)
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
            if cr.slab_buf is not None:
                cr.slab_buf.close()
        self.crossings.clear()
        self._rx_resident_bufs.clear()
        self._rx_resident_cache = None
        for v in self._nocopy_views:
            v.close()
        self._nocopy_views.clear()
        if self._coord:
            self._lib.mesh_coord_close(self._coord)
            self._coord = 0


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
    n_el, bits, ity, al = (2, 32, "i32", 4) if is_f32 else (4, 16, "i16", 2)
    conv = (
        "".join(f"  %pu{k} = bitcast float %pa{k} to i32\n" for k in range(2))
        if is_f32 else
        "".join(f"  %pb{k} = fptrunc float %pa{k} to bfloat\n  %pu{k} = bitcast bfloat %pb{k} to i16\n" for k in range(4))
    )
    zexts = "".join(f"  %pz{k} = zext {ity} %pu{k} to i64\n" + (f"  %ps{k} = shl nuw i64 %pz{k}, {k * bits}\n" if k else "") for k in range(n_el))
    ors = "  %pw = or i64 %pz0, %ps1\n" if is_f32 else "  %po01 = or i64 %pz0, %ps1\n  %po23 = or i64 %ps2, %ps3\n  %pw = or i64 %po01, %po23\n"
    pack_fast = (
        f"{conv}{zexts}{ors}  %op64 = bitcast {out_ty} addrspace(1)* %OUT to i64 addrspace(1)*\n"
        f"  %opw = getelementptr inbounds i64, i64 addrspace(1)* %op64, i64 %lqw\n  {_air_st(64, '%pw', '%opw', coherent_out)}\n"
    )
    blocks = [f"  %eb_end = add nuw i64 %eb, {n_el}\n  %wo_full = icmp ule i64 %eb_end, %tel64\n  br i1 %wo_full, label %wo_fast, label %wo_slow\nwo_fast:\n{pack_fast}  br label %wo_done\nwo_slow:"]
    for k in range(n_el):
        eidx, edef = ("%eb", "") if k == 0 else (f"%ei{k}", f"  %ei{k} = add nuw i64 %eb, {k}\n")
        val_ir, v = ("", f"%pa{k}") if is_f32 else (f"  %ob{k} = fptrunc float %pa{k} to bfloat\n", f"%ob{k}")
        gep = f"  %op{k} = getelementptr inbounds {out_ty}, {out_ty} addrspace(1)* %OUT, i64 {eidx}\n"
        st = (
            f"  %opi{k} = bitcast {out_ty} addrspace(1)* %op{k} to {ity} addrspace(1)*\n  %ovi{k} = bitcast {out_ty} {v} to {ity}\n  {_air_st(bits, f'%ovi{k}', f'%opi{k}', True)}"
            if coherent_out else f"  store {out_ty} {v}, {out_ty} addrspace(1)* %op{k}, align {al}"
        )
        blocks.append(f"{edef}  %eok{k} = icmp ult i64 {eidx}, %tel64\n  br i1 %eok{k}, label %wo{k}_t, label %wo{k}_e\nwo{k}_t:\n{val_ir}{gep}{st}\n  br label %wo{k}_e\nwo{k}_e:")
    return "\n".join(blocks) + "\n  br label %wo_done\nwo_done:"


def _wire_codec_has_fwht(wire_codec: str) -> bool:
    from .codec_algebra import infer_wire_codec_expr, unwrap_codec_transforms
    return any(b.is_hadamard for b in unwrap_codec_transforms(infer_wire_codec_expr(wire_codec)).ortho_bases)


def _emit_codec_page_stream_ptrs(stream_specs: tuple[tuple[str, str, int, int, int], ...], page_i8: str, b_var: str, pfx: str) -> tuple[str, dict[str, str], dict[str, str]]:
    p, ptrs, bmap, bty = f"%{pfx}", [f"  %{pfx}_b64 = zext i32 {b_var} to i64"], {}, {}
    for nm, _dt, bb, off, _al in stream_specs:
        ptrs.append(f"  {p}_mo_{nm} = mul nuw i64 {p}_b64, {bb}\n  {p}_bo_{nm} = add nuw i64 {p}_mo_{nm}, {off}\n  {p}_sp_{nm} = getelementptr inbounds i8, i8 addrspace(1)* {page_i8}, i64 {p}_bo_{nm}")
        bmap[nm], bty[nm] = f"{p}_sp_{nm}", "i8"
    return "\n".join(ptrs) + "\n", bmap, bty


def _emit_codec_page_op_ir(wire_codec: str, direction: str, page_i8: str, b_var: str, pfx: str, *, in_pair: tuple[str, str] | None = None, lane_var: str = "%lane", coherent: bool = True) -> str:
    from .codec_algebra import infer_wire_codec_expr
    from .codec_micro_ir import codec_page_layout, emit_codec_air_ssa, lower_codec_expr
    expr = infer_wire_codec_expr(wire_codec)
    lay = codec_page_layout(expr, page_bytes=_MESH_PAGE_BYTES)
    prog = lower_codec_expr(expr, direction=direction, skip_fwht=True, wire_page_mode=True)
    ptr_ir, bmap, bty = _emit_codec_page_stream_ptrs(lay.stream_specs, page_i8, b_var, pfx)
    return ptr_ir + emit_codec_air_ssa(prog, pfx, coherent=coherent, lane_var=lane_var, in_pair=in_pair, buf_map=bmap, buf_types=bty)


def _emit_peer_va_ptr(peer_i32: str | None, byte_off: str, dst_ty: str, pfx: str) -> tuple[str, str]:
    p = f"%{pfx}"
    if peer_i32 is None:
        return f"  {p}_pb = load i64, i64 addrspace(1)* %RX_PEER_VA, align 8\n  {p}_va = add i64 {p}_pb, {byte_off}\n  {p}_pt = inttoptr i64 {p}_va to {dst_ty} addrspace(1)*\n", f"{p}_pt"
    return (
        f"  {p}_p64 = zext i32 {peer_i32} to i64\n  {p}_vap = getelementptr inbounds i64, i64 addrspace(1)* %RX_PEER_VA, i64 {p}_p64\n"
        f"  {p}_pb = load i64, i64 addrspace(1)* {p}_vap, align 8\n  {p}_va = add i64 {p}_pb, {byte_off}\n  {p}_pt = inttoptr i64 {p}_va to {dst_ty} addrspace(1)*\n"
    ), f"{p}_pt"


def _emit_page_i8_ptr(base_i64: str, qoff: str, pfx: str) -> tuple[str, str]:
    return f"  %{pfx}_p64 = getelementptr inbounds i64, i64 addrspace(1)* {base_i64}, i64 {qoff}\n  %{pfx}_p8 = bitcast i64 addrspace(1)* %{pfx}_p64 to i8 addrspace(1)*\n", f"%{pfx}_p8"


def _emit_bfloat_guarded_load_pair(buf_bf: str, out_pfx: str, lbl_pfx: str, *, base_off: str | None = None) -> str:
    return "".join(
        f"  br i1 %ok{k}, label %{lbl_pfx}{k}_t, label %{lbl_pfx}{k}_f\n{lbl_pfx}{k}_t:\n"
        + (f"  %{lbl_pfx}_i{k} = add nuw i64 {base_off}, %e{k}\n" if base_off else "")
        + f"  %{lbl_pfx}_p{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* {buf_bf}, i64 {f'%{lbl_pfx}_i{k}' if base_off else f'%e{k}'}\n"
        f"  %{lbl_pfx}_b{k} = load bfloat, bfloat addrspace(1)* %{lbl_pfx}_p{k}, align 2\n  %{lbl_pfx}_f{k} = fpext bfloat %{lbl_pfx}_b{k} to float\n"
        f"  br label %{lbl_pfx}{k}_m\n{lbl_pfx}{k}_f:\n  br label %{lbl_pfx}{k}_m\n{lbl_pfx}{k}_m:\n"
        f"  %{out_pfx}{k} = phi float [ %{lbl_pfx}_f{k}, %{lbl_pfx}{k}_t ], [ 0.000000e+00, %{lbl_pfx}{k}_f ]\n"
        for k in (0, 1)
    )


def _emit_pub_had_flush_ir(
    BM: int, BN: int, N: int, max_wg: int, wire_codec: str, sm_base_ptr: str, out_buf: str, *,
    pfx: str = "vp_had", row_base: str = "%row0", col_base: str = "%col0", sync_contract: Any = None,
    ext_m: Any = None, ext_n: Any = None, pred: bool = False, strided_f32: bool = False,
    row_tg_var: str = "%gx", out_buf_ty: str = "bfloat", rad_sign_mask: int | None = None, emit_pub_epilogue: bool = True,
) -> str:
    """Flush a TG-staged ``[BM x BN]`` BF16 tile directly as compressed ``CodecExpr`` wire pages + publish epilogue."""
    wc = str(wire_codec or "").strip().lower()
    if not is_compressed_wire_codec(wc):
        raise ValueError(f"_emit_pub_had_flush_ir requires a compressed wire_codec, got {wire_codec!r}")
    if BM <= 0 or BN <= 0 or (BN % 64) != 0 or N <= 0 or (N % 64) != 0:
        raise ValueError(f"_emit_pub_had_flush_ir requires BM>0, BN%64==0, N%64==0; got BM={BM}, BN={BN}, N={N}")
    if max_wg < 32 or (max_wg % 32) != 0:
        raise ValueError(f"_emit_pub_had_flush_ir requires max_wg to be a positive multiple of 32, got {max_wg}")
    nsg, bpp, has_fwht = max_wg // 32, resolve_wire_page_spec(wc)[0], _wire_codec_has_fwht(wc)
    n_col_blks, n_row_blks = BN // 64, N // 64
    eff_mask = _RAD_SIGN_MASK if rad_sign_mask is None else (int(rad_sign_mask) & ((1 << 64) - 1))
    p = f"%{pfx}"
    tx_cast, tx64_var = ("", out_buf) if out_buf_ty == "i64" else (f"  {p}_tx64 = bitcast {out_buf_ty} addrspace(1)* {out_buf} to i64 addrspace(1)*\n", f"{p}_tx64")
    lr_calc = (f"  {p}_lr = add nuw i32 {p}_bi, 0\n  {p}_lc = add nuw i32 0, 0\n" if n_col_blks == 1
               else f"  {p}_lr = udiv i32 {p}_bi, {n_col_blks}\n  {p}_lcb = urem i32 {p}_bi, {n_col_blks}\n  {p}_lc = shl nuw i32 {p}_lcb, 6\n")
    pguard = (f"  {p}_rok = icmp ult i32 {p}_lr, {ext_m}\n  {p}_cok = icmp ult i32 {p}_lc, {ext_n}\n  {p}_ok = and i1 {p}_rok, {p}_cok\n  br i1 {p}_ok, label %{pfx}_go, label %{pfx}_latch\n{pfx}_go:\n"
              if (pred and ext_m is not None and ext_n is not None) else "")
    ld_ir = (
        f"  {p}_fp = getelementptr inbounds float, float addrspace(3)* {sm_base_ptr}, i64 {p}_si0_64\n  {p}_ip2 = bitcast float addrspace(3)* {p}_fp to <2 x i32> addrspace(3)*\n"
        f"  {p}_v32 = load <2 x i32>, <2 x i32> addrspace(3)* {p}_ip2, align 8\n  {p}_v16 = trunc <2 x i32> {p}_v32 to <2 x i16>\n  {p}_v2 = bitcast <2 x i16> {p}_v16 to <2 x bfloat>\n"
        if strided_f32 else
        f"  {p}_bp = getelementptr inbounds bfloat, bfloat addrspace(3)* {sm_base_ptr}, i64 {p}_si0_64\n  {p}_p2 = bitcast bfloat addrspace(3)* {p}_bp to <2 x bfloat> addrspace(3)*\n  {p}_v2 = load <2 x bfloat>, <2 x bfloat> addrspace(3)* {p}_p2, align 4\n"
    )
    cguard, g0_v, g1_v = (
        (f"  {p}_c1 = or i32 {p}_c0, 1\n  {p}_c0ok = icmp ult i32 {p}_c0, {ext_n}\n  {p}_c1ok = icmp ult i32 {p}_c1, {ext_n}\n"
         f"  {p}_g0 = select i1 {p}_c0ok, float {p}_f0, float 0.000000e+00\n  {p}_g1 = select i1 {p}_c1ok, float {p}_f1, float 0.000000e+00\n", f"{p}_g0", f"{p}_g1")
        if (pred and ext_n is not None) else ("", f"{p}_f0", f"{p}_f1")
    )
    if has_fwht:
        fw_ir, za, zb = _emit_fwht64_ssa(f"{p}_as", f"{p}_bs", f"{p}_lane", f"{pfx}_fw", apply_sign=False)
        sign_apply_ir = f"  {p}_as = fmul fast float {g0_v}, {p}_rs0\n  {p}_bs = fmul fast float {g1_v}, {p}_rs1\n{fw_ir}\n"
    else:
        sign_apply_ir, za, zb = "", g0_v, g1_v
    rs_ir = "".join(f"  {p}_rb{k} = lshr i64 {eff_mask}, {p}_j{k}_64\n  {p}_rp{k} = and i64 {p}_rb{k}, 1\n  {p}_rc{k} = icmp ne i64 {p}_rp{k}, 0\n  {p}_rs{k} = select i1 {p}_rc{k}, float 1.000000e+00, float -1.000000e+00\n" for k in (0, 1))
    pg_ir, p8 = _emit_page_i8_ptr(tx64_var, f"{p}_pgoff", f"{pfx}_pg")
    pk_ir = _emit_codec_page_op_ir(wc, "encode", p8, f"{p}_b", f"{pfx}_pk", in_pair=(za, zb), lane_var=f"{p}_lane", coherent=True)
    ep_ir = _emit_air_pub_epilogue_ir(row_tg_var, pfx=f"{pfx}_pub", sync_contract=sync_contract) if emit_pub_epilogue else ""
    strip_setup_ir = (
        f"  {p}_c0p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 0\n"
        f"  {p}_ns = load i32, i32 addrspace(1)* {p}_c0p, align 4\n"
        f"  {p}_c2p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 2\n"
        f"  {p}_rpsr = load i32, i32 addrspace(1)* {p}_c2p, align 4\n"
        f"  {p}_ms = icmp ugt i32 {p}_ns, 1\n"
        f"  {p}_rps = select i1 {p}_ms, i32 {p}_rpsr, i32 1\n"
        f"  {p}_sid = udiv i32 {row_tg_var}, {p}_rps\n"
        f"  {p}_gxin = urem i32 {row_tg_var}, {p}_rps\n"
        f"  {p}_srows = mul nuw i32 {p}_rps, {BM}\n"
        f"  {p}_sblks = mul nuw i32 {p}_srows, {n_row_blks}\n"
        f"  {p}_sblkp = add nuw i32 {p}_sblks, {bpp - 1}\n"
        f"  {p}_pps = udiv i32 {p}_sblkp, {bpp}\n"
        f"  {p}_sid64 = zext i32 {p}_sid to i64\n"
        f"  {p}_pps64 = zext i32 {p}_pps to i64\n"
        f"  {p}_pgbm = mul nuw i64 {p}_sid64, {p}_pps64\n"
        f"  {p}_pgb = select i1 {p}_ms, i64 {p}_pgbm, i64 0\n"
        f"  {p}_rbm = mul nuw i32 {p}_gxin, {BM}\n"
        f"  {p}_rbe = select i1 {p}_ms, i32 {p}_rbm, i32 {row_base}\n"
        if emit_pub_epilogue else
        f"  {p}_pgb = add nuw i64 0, 0\n  {p}_rbe = add nuw i32 {row_base}, 0\n"
    )
    return (
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %{pfx}_pre\n{pfx}_pre:\n"
        f"  {p}_sg = lshr i32 %tid, 5\n  {p}_lane = and i32 %tid, 31\n  {p}_lane2 = shl nuw i32 {p}_lane, 1\n  {p}_j0_64 = zext i32 {p}_lane2 to i64\n  {p}_j1_64 = or i64 {p}_j0_64, 1\n"
        f"{rs_ir}{tx_cast}{strip_setup_ir}  br label %{pfx}_hdr\n{pfx}_hdr:\n  {p}_bi = phi i32 [ {p}_sg, %{pfx}_pre ], [ {p}_bn, %{pfx}_latch ]\n"
        f"  {p}_bok = icmp ult i32 {p}_bi, {BM * n_col_blks}\n  br i1 {p}_bok, label %{pfx}_body, label %{pfx}_done\n{pfx}_body:\n{lr_calc}{pguard}"
        f"  {p}_c0 = add nuw i32 {p}_lc, {p}_lane2\n  {p}_rm = mul nuw i32 {p}_lr, {BN}\n  {p}_si0 = add nuw i32 {p}_rm, {p}_c0\n  {p}_si0_64 = zext i32 {p}_si0 to i64\n{ld_ir}"
        f"  {p}_b0 = extractelement <2 x bfloat> {p}_v2, i64 0\n  {p}_b1 = extractelement <2 x bfloat> {p}_v2, i64 1\n  {p}_f0 = fpext bfloat {p}_b0 to float\n  {p}_f1 = fpext bfloat {p}_b1 to float\n{cguard}{sign_apply_ir}"
        f"  {p}_gr = add nuw i32 {p}_rbe, {p}_lr\n  {p}_gc = add nuw i32 {col_base}, {p}_lc\n  {p}_gr64 = zext i32 {p}_gr to i64\n  {p}_gcb = lshr i32 {p}_gc, 6\n  {p}_gcb64 = zext i32 {p}_gcb to i64\n"
        f"  {p}_grm = mul nuw i64 {p}_gr64, {n_row_blks}\n  {p}_gblk = add nuw i64 {p}_grm, {p}_gcb64\n  {p}_pgi = udiv i64 {p}_gblk, {bpp}\n  {p}_pg = add nuw i64 {p}_pgb, {p}_pgi\n  {p}_rem = urem i64 {p}_gblk, {bpp}\n  {p}_b = trunc i64 {p}_rem to i32\n"
        f"  {p}_pgoff = shl nuw i64 {p}_pg, 9\n{pg_ir}{pk_ir}  br label %{pfx}_latch\n{pfx}_latch:\n  {p}_bn = add nuw i32 {p}_bi, {nsg}\n  br label %{pfx}_hdr\n{pfx}_done:\n{ep_ir}"
    )


def _stage_kick_abi(src_ty: str, tx_ty: str, sharded_tx: bool) -> tuple[tuple[tuple[str, str, str], ...], str]:
    args: list[tuple[str, str, str]] = [("buf_r", src_ty, "SRC"), ("buf_rw", tx_ty, "TX"), ("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")]
    params = [f"{src_ty} addrspace(1)* nocapture noundef readonly %SRC", f"{tx_ty} addrspace(1)* noundef %TX", "i64 addrspace(1)* noundef %pub_ring", "i32 addrspace(1)* noundef %pub_done", "i32 addrspace(1)* nocapture noundef readonly %pub_cfg"]
    if sharded_tx:
        args.append(("buf_r", "i32", "await_cfg"))
        params.append("i32 addrspace(1)* nocapture noundef readonly %await_cfg")
    return tuple(args + [("tid", "", "tid"), ("group_u1", "", "group")]), ", ".join(params + ["i32 noundef %tid", "i32 noundef %group"])


def _emit_compressed_blk_kernel(name: str, sig: str, pre_ir: str, body_ir: str, bpp: int, entry_lbl: str, epilogue_ir: str) -> str:
    return (
        f"\ndefine void @{name}({sig}) local_unnamed_addr #0 {{\nentry:\n"
        "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n  %lane2_64 = zext i32 %lane2 to i64\n"
        f"{pre_ir}  br label %bh\nbh:\n  %b = phi i32 [ %sg, %{entry_lbl} ], [ %bn, %bl ]\n  %bok = icmp ult i32 %b, {bpp}\n  br i1 %bok, label %bb, label %bx\n"
        "bb:\n  %b64 = zext i32 %b to i64\n  %gblk = add nuw i64 %blk_pg_base, %b64\n  %ebase = shl nuw i64 %gblk, 6\n"
        "  %e0 = add nuw i64 %ebase, %lane2_64\n  %e1 = or i64 %e0, 1\n  %ok0 = icmp ult i64 %e0, %tot_el64\n  %ok1 = icmp ult i64 %e1, %tot_el64\n"
        f"  %any_ok = icmp ult i64 %ebase, %tot_el64\n  br i1 %any_ok, label %do_b, label %bx\ndo_b:\n{body_ir}  br label %bl\n"
        f"bl:\n  %bn = add nuw i32 %b, 8\n  br label %bh\nbx:\n{epilogue_ir}  ret void\n}}\n"
    )


def _emit_compressed_stage_kick_ir(kick_name: str, *, wire_codec: str, sharded_tx: bool, sync_contract: Any = None, rad_sign_mask: int | None = None) -> tuple[AirKernelSpec, str]:
    bpp, has_fwht = resolve_wire_page_spec(wire_codec)[0], _wire_codec_has_fwht(wire_codec)
    eff_mask = _RAD_SIGN_MASK if rad_sign_mask is None else (int(rad_sign_mask) & ((1 << 64) - 1))
    fw_ir, za, zb = _emit_fwht64_ssa("%a0", "%a1", "%lane", "kfw", apply_sign=True) if has_fwht else ("", "%a0", "%a1")
    rad_ir = f"{_emit_rad_sign_hoist(eff_mask)}\n" if has_fwht else ""
    tx_ir, tx_p8 = _emit_page_i8_ptr("%TX", "%tx_pg_off64", "tx")
    pk_ir = _emit_codec_page_op_ir(wire_codec, "encode", tx_p8, "%b", "kpk", in_pair=(za, zb), coherent=True)
    k_args, sig = _stage_kick_abi("bfloat", "i64", sharded_tx)
    base_calc = (
        "  %spp_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 5\n  %sh_pg = load i32, i32 addrspace(1)* %spp_p, align 4\n"
        "  %shb_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 6\n  %sh_b = load i32, i32 addrspace(1)* %shb_p, align 4\n"
        "  %tot_el = lshr i32 %sh_b, 1\n  %tot_el64 = zext i32 %tot_el to i64\n  %sh_id = udiv i32 %group, %sh_pg\n  %pg_in = urem i32 %group, %sh_pg\n"
        f"  %sh_id64 = zext i32 %sh_id to i64\n  %pg_in64 = zext i32 %pg_in to i64\n  %pg64 = zext i32 %group to i64\n  %src_sh_base = mul nuw i64 %sh_id64, %tot_el64\n  %blk_pg_base = mul nuw i64 %pg_in64, {bpp}\n"
        if sharded_tx else
        f"  %telp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 3\n  %tot_el = load i32, i32 addrspace(1)* %telp, align 4\n  %tot_el64 = zext i32 %tot_el to i64\n  %pg64 = zext i32 %group to i64\n  %src_sh_base = add nuw i64 0, 0\n  %blk_pg_base = mul nuw i64 %pg64, {bpp}\n"
    )
    pre_ir = f"{rad_ir}{base_calc}  %tx_pg_off64 = shl nuw i64 %pg64, 9\n{tx_ir}"
    body_ir = f"{_emit_bfloat_guarded_load_pair('%SRC', 'a', 'ld', base_off='%src_sh_base')}{fw_ir}\n{pk_ir}"
    return AirKernelSpec(kick_name, "air_dyn", 256, k_args), _emit_compressed_blk_kernel(kick_name, sig, pre_ir, body_ir, bpp, "entry", _emit_air_pub_epilogue_ir("%group", pfx="akpub", sync_contract=sync_contract))


def _emit_stage_kick_ir(kick_name: str, *, sharded_tx: bool, sync_contract: Any = None) -> tuple[AirKernelSpec, str]:
    bits, n_it, al = (16, 64, 2) if sharded_tx else (64, 16, 8)
    ty = f"i{bits}"
    k_args, sig = _stage_kick_abi(ty, ty, sharded_tx)
    if sharded_tx:
        setup = (
            "  %spp_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 5\n  %sh_pg = load i32, i32 addrspace(1)* %spp_p, align 4\n"
            "  %shb_p = getelementptr inbounds i32, i32 addrspace(1)* %await_cfg, i64 6\n  %sh_b = load i32, i32 addrspace(1)* %shb_p, align 4\n"
            "  %lim = lshr i32 %sh_b, 1\n  %sh_id = udiv i32 %group, %sh_pg\n  %pg_in = urem i32 %group, %sh_pg\n"
            "  %sh_id64 = zext i32 %sh_id to i64\n  %lim64 = zext i32 %lim to i64\n  %pg_in64 = zext i32 %pg_in to i64\n  %g64 = zext i32 %group to i64\n"
            "  %src_base = mul nuw i64 %sh_id64, %lim64\n  %pg_off = shl nuw i64 %pg_in64, 11\n  %dst_base = shl nuw i64 %g64, 11\n"
        )
        idx_calc = "  %sidx = add nuw i64 %src_base, %chk_idx\n  %didx = add nuw i64 %dst_base, %u64\n"
    else:
        setup = "  %tqp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 3\n  %lim = load i32, i32 addrspace(1)* %tqp, align 4\n  %pg64 = zext i32 %group to i64\n  %pg_off = shl nuw i64 %pg64, 9\n  %lim64 = zext i32 %lim to i64\n"
        idx_calc = "  %sidx = add nuw i64 %chk_idx, 0\n  %didx = add nuw i64 %chk_idx, 0\n"
    ir = (
        f"\ndefine void @{kick_name}({sig}) local_unnamed_addr #0 {{\nentry:\n{setup}  br label %st_h\n"
        f"st_h:\n  %it = phi i32 [ 0, %entry ], [ %it_n, %st_l ]\n  %it_ok = icmp ult i32 %it, {n_it}\n  br i1 %it_ok, label %st_b, label %st_x\n"
        "st_b:\n  %it5 = shl nuw i32 %it, 5\n  %uin = or i32 %it5, %tid\n  %u64 = zext i32 %uin to i64\n"
        "  %chk_idx = add nuw i64 %pg_off, %u64\n  %ok = icmp ult i64 %chk_idx, %lim64\n  br i1 %ok, label %st_cp, label %st_l\n"
        f"st_cp:\n{idx_calc}  %sp = getelementptr inbounds {ty}, {ty} addrspace(1)* %SRC, i64 %sidx\n  %sv = load {ty}, {ty} addrspace(1)* %sp, align {al}\n"
        f"  %dp = getelementptr inbounds {ty}, {ty} addrspace(1)* %TX, i64 %didx\n  {_air_st(bits, '%sv', '%dp', True)}\n  br label %st_l\n"
        f"st_l:\n  %it_n = add nuw i32 %it, 1\n  br label %st_h\nst_x:\n{_emit_air_pub_epilogue_ir('%group', pfx='akpub', sync_contract=sync_contract)}  ret void\n}}\n"
    )
    return AirKernelSpec(kick_name, "air_dyn", 32, k_args), ir


def _emit_cfg_epoch_ir(fields: Sequence[tuple[int, str]]) -> str:
    lines = [s for idx, var in ((0, "ep_lo"), (1, "ep_hi"), *fields) for s in (f"  %c{idx}p = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 {idx}", f"  %{var} = load i32, i32 addrspace(1)* %c{idx}p, align 4")]
    return "\n".join(lines + ["  %eplo64 = zext i32 %ep_lo to i64", "  %ephi64 = zext i32 %ep_hi to i64", "  %ephish = shl nuw i64 %ephi64, 32", "  %exp_ep = or i64 %eplo64, %ephish"]) + "\n"


def _emit_trailer_spin_ir(*, mode: str, bounded: bool, barrier_order: str = "wg_then_fence") -> str:
    spin_tail = "  %sp_n = add nuw i32 %sp, 1\n" + ("  %sp_more = icmp ult i32 %sp_n, 33554432\n  br i1 %sp_more, label %spin_h, label %aw_done\n" if bounded else "  br label %spin_h\n")
    if mode in ("all_peers", "gather_peer"):
        p_var, g_var = ("%ap", "%group") if mode == "all_peers" else ("%p_idx", "%pg_in")
        pre = ("  %is0 = icmp eq i32 %tid, 0\n  br i1 %is0, label %aw_h, label %aw_sync\naw_h:\n  %ap = phi i32 [ 0, %entry ], [ %ap_n, %aw_done ]\n  %ap_ok = icmp ult i32 %ap, %n_peers\n  br i1 %ap_ok, label %aw_b, label %aw_sync\n"
               if mode == "all_peers" else "  %is0 = icmp eq i32 %tid, 0\n  %need_aw = xor i1 %is_self, true\n  %do_aw = and i1 %is0, %need_aw\n  br i1 %do_aw, label %aw_b, label %aw_sync\n")
        hdr = f"{pre}aw_b:\n  %ps_base = mul nuw i32 {p_var}, %sh_pg\n  %ps_idx = add nuw i32 %ps_base, {g_var}\n  %ps64 = zext i32 %ps_idx to i64\n  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %ps64\n  %sl_id = load i32, i32 addrspace(1)* %psp, align 4\n  %pm = mul nuw i32 {p_var}, %spp\n  %tslot = add nuw i32 %pm, %sl_id\n  %ts64 = zext i32 %tslot to i64\n"
        done_blk = "aw_done:\n  %ap_n = add nuw i32 %ap, 1\n  br label %aw_h\n" if mode == "all_peers" else "aw_done:\n  br label %aw_sync\n"
    else:
        hdr = "  %is0 = icmp eq i32 %tid, 0\n  br i1 %is0, label %aw_b, label %aw_sync\naw_b:\n  %ps64 = zext i32 %group to i64\n  %psp = getelementptr inbounds i32, i32 addrspace(1)* %PAGE_SLOT, i64 %ps64\n  %sl_id = load i32, i32 addrspace(1)* %psp, align 4\n  %ts64 = zext i32 %sl_id to i64\n"
        done_blk = "aw_done:\n  br label %aw_sync\n"
    bar = "  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n  call void @air.wg.barrier(i32 1, i32 2) #15\n" if barrier_order == "fence_then_wg" else "  call void @air.wg.barrier(i32 2, i32 1) #15\n  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
    return (
        f"{hdr}  %tq64 = shl nuw i64 %ts64, 3\n  %tp = getelementptr inbounds i64, i64 addrspace(1)* %RX_TRAILERS, i64 %tq64\n  br label %spin_h\n"
        f"spin_h:\n  %sp = phi i32 [ 0, %aw_b ], [ %sp_n, %spin_st ]\n  %tv = {_air_ld(64, '%tp', True)}\n  %hit = icmp uge i64 %tv, %exp_ep\n  br i1 %hit, label %aw_done, label %spin_c\n"
        f"spin_c:\n  %spm = and i32 %sp, 3\n  %spf = icmp eq i32 %spm, 0\n  br i1 %spf, label %spin_fn, label %spin_st\n"
        f"spin_fn:\n  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n  br label %spin_st\nspin_st:\n{spin_tail}{done_blk}aw_sync:\n{bar}"
    )


def _emit_fold_abi_signature(out_ty: str, *, local_cached: bool, multi_peer: bool, chain_pub: bool, has_out_scale: bool = False) -> tuple[list[tuple[str, str, str]], list[str]]:
    rx_nm, rx_k = ("RX_PEER_VA", "buf_r") if multi_peer else ("RX_DATA_0", "buf_rw")
    args = [("buf_rw", "i64", "RX_TRAILERS"), ("buf_r" if local_cached else "buf_rw", "i64", "LOCAL_IN"), ("buf_rw" if chain_pub else "buf_w", out_ty, "OUT"), ("buf_r", "i32", "PAGE_SLOT"), ("buf_r", "i32", "CFG"), (rx_k, "i64", rx_nm)]
    params = ["i64 addrspace(1)* noundef %RX_TRAILERS", f"i64 addrspace(1)* {'nocapture noundef readonly ' if local_cached else 'noundef '}%LOCAL_IN", f"{out_ty} addrspace(1)* {'noundef ' if chain_pub else 'nocapture noundef writeonly '}%OUT", "i32 addrspace(1)* nocapture noundef readonly %PAGE_SLOT", "i32 addrspace(1)* nocapture noundef readonly %CFG", f"i64 addrspace(1)* {'nocapture noundef readonly ' if multi_peer else 'noundef '}%{rx_nm}"]
    if chain_pub:
        args.extend((("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")))
        params.extend(("i64 addrspace(1)* noundef %pub_ring", "i32 addrspace(1)* noundef %pub_done", "i32 addrspace(1)* nocapture noundef readonly %pub_cfg"))
    if has_out_scale:
        args.append(("buf_w", "float", "OUT_SCALE"))
        params.append("float addrspace(1)* nocapture noundef writeonly %OUT_SCALE")
    return args + [("tid", "", "tid"), ("group_u1", "", "group")], params + ["i32 noundef %tid", "i32 noundef %group"]


def _emit_bfloat_guarded_store_pair(iz0: str, iz1: str, *, apply_sign: bool = True) -> str:
    pre = f"  %ov0 = fmul fast float {iz0}, %rs0\n  %ov1 = fmul fast float {iz1}, %rs1\n" if apply_sign else ""
    vs = ("%ov0", "%ov1") if apply_sign else (iz0, iz1)
    return pre + "".join(f"  br i1 %ok{k}, label %st{k}_t, label %st{k}_e\nst{k}_t:\n  %ob{k} = fptrunc float {vs[k]} to bfloat\n  %op{k} = getelementptr inbounds bfloat, bfloat addrspace(1)* %OUT, i64 %e{k}\n  store bfloat %ob{k}, bfloat addrspace(1)* %op{k}, align 2\n  br label %st{k}_e\nst{k}_e:\n" for k in (0, 1))


def _emit_fwht64_i8_guarded_store_pair(z0: str, z1: str, pfx: str = "fwq") -> str:
    p = f"%{pfx}"
    stores = "".join(f"  br i1 %ok{k}, label %{pfx}_st{k}_t, label %{pfx}_st{k}_e\n{pfx}_st{k}_t:\n  {p}_op{k} = getelementptr inbounds i8, i8 addrspace(1)* %OUT, i64 %e{k}\n  store i8 {p}_q{k}, i8 addrspace(1)* {p}_op{k}, align 1\n  br label %{pfx}_st{k}_e\n{pfx}_st{k}_e:\n" for k in (0, 1))
    return (
        f"  {p}_ab0 = call fast float @air.fast_fabs.f32(float {z0}) #4\n  {p}_ab1 = call fast float @air.fast_fabs.f32(float {z1}) #4\n"
        f"  {p}_abm = call fast float @air.fast_fmax.f32(float {p}_ab0, float {p}_ab1) #4\n  {p}_bmax = call fast float @air.simd_max.f32(float {p}_abm) #15\n"
        f"  {p}_sc = fdiv fast float {p}_bmax, 1.270000e+02\n  {p}_nz = fcmp fast ogt float {p}_bmax, 0x3D70000000000000\n"
        f"  {p}_invr = fdiv fast float 1.270000e+02, {p}_bmax\n  {p}_inv = select i1 {p}_nz, float {p}_invr, float 0.000000e+00\n"
        f"  {p}_s0 = fmul fast float {z0}, {p}_inv\n  {p}_s1 = fmul fast float {z1}, {p}_inv\n"
        f"  {p}_r0 = call fast float @air.fast_rint.f32(float {p}_s0) #4\n  {p}_r1 = call fast float @air.fast_rint.f32(float {p}_s1) #4\n"
        f"  {p}_c0 = call fast float @air.fast_clamp.f32(float {p}_r0, float -1.270000e+02, float 1.270000e+02) #4\n  {p}_c1 = call fast float @air.fast_clamp.f32(float {p}_r1, float -1.270000e+02, float 1.270000e+02) #4\n"
        f"  {p}_q0 = call i8 @air.convert.s.i8.f.f32(float {p}_c0) #4\n  {p}_q1 = call i8 @air.convert.s.i8.f.f32(float {p}_c1) #4\n{stores}"
        f"  {p}_l0 = icmp eq i32 %lane, 0\n  br i1 {p}_l0, label %{pfx}_scw, label %{pfx}_scd\n{pfx}_scw:\n  {p}_scp = getelementptr inbounds float, float addrspace(1)* %OUT_SCALE, i64 %gblk\n  store float {p}_sc, float addrspace(1)* {p}_scp, align 4\n  br label %{pfx}_scd\n{pfx}_scd:\n"
    )


def _emit_dual_width_copy_ir(*, out_ty: str, is_gather: bool, is_rx: bool, local_cached: bool, multi_peer: bool, chain_pub: bool) -> str:
    def _rx_ld(w: int, idx: str, dst: str, sfx: str) -> str:
        if not multi_peer:
            bc, base = ("", "%RX_DATA_0") if w == 64 else (f"  %rx16_{sfx} = bitcast i64 addrspace(1)* %RX_DATA_0 to i16 addrspace(1)*\n", f"%rx16_{sfx}")
            return f"{bc}  %rp{w}_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {base}, i64 {idx}\n  {dst} = {_air_ld(w, f'%rp{w}_{sfx}', True)}"
        va_ir, va_p = _emit_peer_va_ptr("%p_idx", f"%sb_{sfx}", f"i{w}", f"cp{w}_{sfx}")
        return f"  %sb_{sfx} = shl nuw i64 {idx}, {3 if w == 64 else 1}\n{va_ir}  {dst} = {_air_ld(w, va_p, True)}"

    blocks = []
    for w, n_it, sh_b_shift, pg_shift, sfx in ((64, 16, 3, 9, "6"), (16, 64, 1, 11, "2")):
        idx_v, lim_v, dst_i, out_p = f"%src_{sfx}", f"%lim_{sfx}", f"%dst_{sfx}", f"%out_{sfx}"
        bc_loc, loc_base = ("", "%LOCAL_IN") if w == 64 else (f"  %loc16_{sfx} = bitcast i64 addrspace(1)* %LOCAL_IN to i16 addrspace(1)*\n", f"%loc16_{sfx}")
        if is_gather:
            init_off, pg_src = f"  %dsh_{sfx} = mul nuw i64 %sr64, {lim_v}\n", "%pgi64_c"
            load_body = (
                f"  br i1 %is_self, label %cp{w}_loc, label %cp{w}_rx\ncp{w}_loc:\n  %lp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {loc_base}, i64 {idx_v}\n"
                f"  %lv_{sfx} = {_air_ld(w, f'%lp_{sfx}', not local_cached)}\n  br label %cp{w}_st\ncp{w}_rx:\n{_rx_ld(w, idx_v, f'%rv_{sfx}', sfx)}\n  br label %cp{w}_st\n"
                f"cp{w}_st:\n  %val_{sfx} = phi i{w} [ %lv_{sfx}, %cp{w}_loc ], [ %rv_{sfx}, %cp{w}_rx ]\n  {dst_i} = add nuw i64 %dsh_{sfx}, {idx_v}\n"
            )
        else:
            init_off, pg_src = "", "%fpg64"
            ld_ir = _rx_ld(w, idx_v, f"%val_{sfx}", sfx) if is_rx else f"  %lp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {loc_base}, i64 {idx_v}\n  %val_{sfx} = {_air_ld(w, f'%lp_{sfx}', not local_cached)}"
            load_body = f"{ld_ir}\n  {dst_i} = add nuw i64 {idx_v}, 0\n"
        blocks.append(
            f"cp{w}_init:\n  %shn_{sfx} = lshr i32 %tot_b, {sh_b_shift}\n  {lim_v} = zext i32 %shn_{sfx} to i64\n{init_off}  %pg_{sfx} = shl nuw i64 {pg_src}, {pg_shift}\n"
            f"  {out_p} = bitcast {out_ty} addrspace(1)* %OUT to i{w} addrspace(1)*\n{bc_loc}  br label %cp{w}_h\n"
            f"cp{w}_h:\n  %it_{sfx} = phi i32 [ 0, %cp{w}_init ], [ %itn_{sfx}, %cp{w}_l ]\n  %ok_{sfx} = icmp ult i32 %it_{sfx}, {n_it}\n  br i1 %ok_{sfx}, label %cp{w}_b, label %done_all\n"
            f"cp{w}_b:\n  %its_{sfx} = shl nuw i32 %it_{sfx}, 5\n  %q_{sfx} = or i32 %its_{sfx}, %tid\n  %q64_{sfx} = zext i32 %q_{sfx} to i64\n  {idx_v} = add nuw i64 %pg_{sfx}, %q64_{sfx}\n  %in_{sfx} = icmp ult i64 {idx_v}, {lim_v}\n  br i1 %in_{sfx}, label %cp{w}_go, label %cp{w}_l\n"
            f"cp{w}_go:\n{load_body}  %dp_{sfx} = getelementptr inbounds i{w}, i{w} addrspace(1)* {out_p}, i64 {dst_i}\n  {_air_st(w, f'%val_{sfx}', f'%dp_{sfx}', chain_pub)}\n  br label %cp{w}_l\ncp{w}_l:\n  %itn_{sfx} = add nuw i32 %it_{sfx}, 1\n  br label %cp{w}_h\n"
        )
    return "".join(blocks)


def compile_mesh0_aot_collective_metallib(
    cap: AirCapability, *, dtype: str = "bf16", monoid_kind: str = "c0_sum",
    await_mode: str = "reduce", n_peers: int = 1, local_cached: bool = False, sharded_tx: bool = False,
    chain_pub: bool = False, wire_codec: str = "bf16", out_basis: str = "id", rad_sign_mask: int | None = None,
    sync_contract: Any = None, validate: bool = True,
) -> tuple[bytes, tuple[str, str]]:
    """Compile the singular SPEC-09 AOT stage-kick + await kernel for ALL collectives, codecs & world sizes (2..32)."""
    if not isinstance(cap, AirCapability):
        raise TypeError(f"compile_mesh0_aot_collective_metallib requires an explicit AirCapability operand; got {type(cap).__name__}")
    is_f32, mk, wc, ob = str(dtype).strip().lower() in ("f32", "fp32", "float32"), str(monoid_kind).strip().lower(), str(wire_codec or "bf16").strip().lower(), str(out_basis or "id").strip().lower()
    if mk not in ("c0_sum", "c0_max", "c0_min", "overwrite"): raise ValueError(f"Unsupported AOT monoid_kind={monoid_kind!r}")
    if await_mode not in ("reduce", "gather", "copy_rx", "copy_local"): raise ValueError(f"Unsupported AOT await_mode={await_mode!r}")
    if wc not in ("bf16", "fp32") and not is_compressed_wire_codec(wc): raise ValueError(f"Unsupported AOT wire_codec={wire_codec!r}")
    if ob not in ("id", "fwht64_i8", "fwht64_bf16"): raise ValueError(f"Unsupported AOT out_basis={out_basis!r}; expected 'id', 'fwht64_i8', or 'fwht64_bf16'")
    if is_f32 or (await_mode == "reduce" and mk != "c0_sum") or await_mode in ("gather", "copy_local"): wc = "bf16"
    is_comp = is_compressed_wire_codec(wc)
    has_fwht = _wire_codec_has_fwht(wc) if is_comp else False
    is_fwht64_i8, is_fwht64_bf16 = ob == "fwht64_i8", ob == "fwht64_bf16"
    if (is_fwht64_i8 or is_fwht64_bf16) and (not is_comp or not has_fwht or chain_pub):
        raise ValueError(f"AOT out_basis={ob!r} requires Hadamard compressed wire_codec and chain_pub=False; got wire_codec={wc!r}, chain_pub={chain_pub}")
    eff_rad_mask, np_int = (_RAD_SIGN_MASK if rad_sign_mask is None else (int(rad_sign_mask) & ((1 << 64) - 1))), max(0, int(n_peers))
    multi_peer, out_ty = np_int >= 2, ("float" if is_f32 else "bfloat")
    ob_tag = "_fwht64i8" if is_fwht64_i8 else ("_fwht64bf16" if is_fwht64_bf16 else "")
    tag = f"aot_{await_mode}_{'f32' if is_f32 else 'bf16'}_{mk}_{wc}_{'mp' if multi_peer else f'p{np_int}'}{'_lc' if local_cached else ''}{'_stx' if sharded_tx else ''}{'_cp' if chain_pub else ''}{ob_tag}"
    kick_name, fold_name = f"air_mesh0_aot_stage_kick_{tag}", f"air_mesh0_aot_await_{tag}"
    chain_ir = _emit_air_pub_epilogue_ir("%group", pfx="afpub", sync_contract=sync_contract) if chain_pub else ""

    def _comp_exit(v0: str, v1: str) -> str:
        if is_fwht64_i8: return _emit_fwht64_i8_guarded_store_pair(v0, v1, "fwq")
        if is_fwht64_bf16 or not has_fwht: return _emit_bfloat_guarded_store_pair(v0, v1, apply_sign=False)
        ifw_ir, iz0, iz1 = _emit_fwht64_ssa(v0, v1, "%lane", "ifw", apply_sign=False)
        return f"{ifw_ir}\n{_emit_bfloat_guarded_store_pair(iz0, iz1)}"

    if is_comp:
        bpp = resolve_wire_page_spec(wc)[0]
        sp_kick, ir_kick = _emit_compressed_stage_kick_ir(kick_name, wire_codec=wc, sharded_tx=sharded_tx, sync_contract=sync_contract, rad_sign_mask=eff_rad_mask)
        f_args, f_params = _emit_fold_abi_signature("i64" if chain_pub else ("i8" if is_fwht64_i8 else "bfloat"), local_cached=local_cached, multi_peer=multi_peer, chain_pub=chain_pub, has_out_scale=is_fwht64_i8)
        if await_mode == "reduce":
            loc_ir, loc_p8 = _emit_page_i8_ptr("%LOCAL_IN", "%pg_qoff", "loc")
            if local_cached:
                lfw_ir, l0_v, l1_v = _emit_fwht64_ssa("%la0", "%la1", "%lane", "lfw", apply_sign=True) if has_fwht else ("", "%la0", "%la1")
                loc_init_ir = f"  %loc_bf = bitcast i64 addrspace(1)* %LOCAL_IN to bfloat addrspace(1)*\n{_emit_bfloat_guarded_load_pair('%loc_bf', 'la', 'lld')}{lfw_ir}\n"
            else:
                loc_init_ir, l0_v, l1_v = _emit_codec_page_op_ir(wc, "decode", loc_p8, "%b", "lu", coherent=False), "%lu_out_a", "%lu_out_b"
            if not multi_peer:
                rx_ptr_setup, rx0_p8 = _emit_page_i8_ptr("%RX_DATA_0", "%pg_qoff", "rx0")
                ru_ir = _emit_codec_page_op_ir(wc, "decode", rx0_p8, "%b", "ru0", coherent=True)
                peer_fold_ir = f"{ru_ir}  %sum0 = fadd fast float {l0_v}, %ru0_out_a\n  %sum1 = fadd fast float {l1_v}, %ru0_out_b\n"
            else:
                va_ir, rxp_p8 = _emit_peer_va_ptr("%fp", "%pg_boff", "i8", "mp")
                ru_ir = _emit_codec_page_op_ir(wc, "decode", rxp_p8, "%b", "rup", coherent=True)
                peer_fold_ir = (
                    f"  br label %pf_h\npf_h:\n  %fp = phi i32 [ 0, %loc_dn ], [ %fp_n, %pf_l ]\n  %sum0 = phi float [ {l0_v}, %loc_dn ], [ %n0, %pf_l ]\n  %sum1 = phi float [ {l1_v}, %loc_dn ], [ %n1, %pf_l ]\n"
                    f"  %fp_ok = icmp ult i32 %fp, %n_peers\n  br i1 %fp_ok, label %pf_b, label %pf_x\npf_b:\n{va_ir}{ru_ir}  %n0 = fadd fast float %sum0, %rup_out_a\n  %n1 = fadd fast float %sum1, %rup_out_b\n  br label %pf_l\npf_l:\n  %fp_n = add nuw i32 %fp, 1\n  br label %pf_h\npf_x:\n"
                )
                rx_ptr_setup = ""
            out_ptr_setup, out_write_ir = ((_emit_page_i8_ptr("%OUT", "%pg_qoff", "out")[0], _emit_codec_page_op_ir(wc, "encode", "%out_p8", "%b", "cpk", in_pair=("%sum0", "%sum1"), coherent=True)) if chain_pub else ("", _comp_exit("%sum0", "%sum1")))
            cfg_ir, spin_ir = _emit_cfg_epoch_ir(((2, "tot_el"), (3, "n_peers"), (4, "spp"), (5, "sh_pg"), (8, "pps"), (9, "bps"))), _emit_trailer_spin_ir(mode="all_peers", bounded=False, barrier_order="fence_then_wg")
            ptr_setup = f"  %pg_qoff = shl nuw i64 %pg64, 9\n  %pg_boff = shl nuw i64 %pg64, 12\n{loc_ir}{rx_ptr_setup}{out_ptr_setup}"
            blk_body = f"{loc_init_ir}  br label %loc_dn\nloc_dn:\n{peer_fold_ir}{out_write_ir}"
        else:
            cfg_ir, spin_ir = _emit_cfg_epoch_ir(((2, "tot_el"), (8, "pps"), (9, "bps"))), _emit_trailer_spin_ir(mode="single_rx", bounded=False, barrier_order="fence_then_wg")
            if multi_peer:
                va_ir, rx0_p8 = _emit_peer_va_ptr(None, "%pg_boff", "i8", "srx")
                ptr_setup = f"  %pg_boff = shl nuw i64 %pg64, 12\n{va_ir}"
            else:
                rx_ir, rx0_p8 = _emit_page_i8_ptr("%RX_DATA_0", "%pg_qoff", "rx0")
                ptr_setup = f"  %pg_qoff = shl nuw i64 %pg64, 9\n{rx_ir}"
            blk_body = _emit_codec_page_op_ir(wc, "decode", rx0_p8, "%b", "ru0", coherent=True) + _comp_exit("%ru0_out_a", "%ru0_out_b")
        rad_hoist_ir = "" if ((not has_fwht) or ((is_fwht64_i8 or is_fwht64_bf16) and not local_cached)) else f"{_emit_rad_sign_hoist(eff_rad_mask)}\n"
        strip_map_ir = (
            f"  %pps_ok = icmp ugt i32 %pps, 0\n  %pps_s = select i1 %pps_ok, i32 %pps, i32 1\n"
            f"  %s_id = udiv i32 %group, %pps_s\n  %pg_ins = urem i32 %group, %pps_s\n"
            f"  %s_id64 = zext i32 %s_id to i64\n  %pg_ins64 = zext i32 %pg_ins to i64\n  %bps64 = zext i32 %bps to i64\n"
            f"  %s_bbase = mul nuw i64 %s_id64, %bps64\n  %pg_bins = mul nuw i64 %pg_ins64, {bpp}\n"
            f"  %blk_pg_base = add nuw i64 %s_bbase, %pg_bins\n"
            f"  %s_blim = add nuw i64 %s_bbase, %bps64\n  %s_elim = shl nuw i64 %s_blim, 6\n"
            f"  %tot_el_r = zext i32 %tot_el to i64\n  %use_sl = icmp ult i64 %s_elim, %tot_el_r\n"
            f"  %tot_el64 = select i1 %use_sl, i64 %s_elim, i64 %tot_el_r\n"
        )
        pre_ir = f"{rad_hoist_ir}{cfg_ir}{spin_ir}  %pg64 = zext i32 %group to i64\n{strip_map_ir}{ptr_setup}"
        ir_fold, fold_threads = _emit_compressed_blk_kernel(fold_name, ", ".join(f_params), pre_ir, blk_body, bpp, "aw_sync", chain_ir), 256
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
                va_ir, rap = _emit_peer_va_ptr("%fp", "%lqwb", "i64", "rva")
                phis = "\n".join(f"  %pa{k} = phi float [ {lv[k]}, %fl_b ], [ %cb{k}, %pf_l ]" for k in range(n_el))
                comb = "\n".join(_emit_comb_ir(f"%pa{k}", rv[k], f"%cb{k}", mk) for k in range(n_el))
                fold_body = f"  %lqwb = shl nuw i64 %lqw, 3\n  br label %pf_h\npf_h:\n  %fp = phi i32 [ 0, %fl_b ], [ %fp_n, %pf_l ]\n{phis}\n  %fp_ok = icmp ult i32 %fp, %n_peers\n  br i1 %fp_ok, label %pf_b, label %pf_x\npf_b:\n{va_ir}  %rw = {_air_ld(64, rap, True)}\n{ru_ir}\n{comb}\n  br label %pf_l\npf_l:\n  %fp_n = add nuw i32 %fp, 1\n  br label %pf_h\npf_x:\n"
            ir_fold = (
                f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n"
                f"{_emit_cfg_epoch_ir(((2, 'tot_el'), (3, 'n_peers'), (4, 'spp'), (5, 'sh_pg')))}{_emit_trailer_spin_ir(mode='all_peers', bounded=True)}"
                "  %fpg64 = zext i32 %group to i64\n  %fpg_qw = shl nuw i64 %fpg64, 9\n  %tel64 = zext i32 %tot_el to i64\n  br label %fl_h\n"
                "fl_h:\n  %it = phi i32 [ 0, %aw_sync ], [ %it_n, %fl_l ]\n  %it_ok = icmp ult i32 %it, 16\n  br i1 %it_ok, label %fl_b, label %fl_x\n"
                f"fl_b:\n  %fi5 = shl nuw i32 %it, 5\n  %fqin = or i32 %fi5, %tid\n  %fq64 = zext i32 %fqin to i64\n  %lqw = add nuw i64 %fpg_qw, %fq64\n  %lp = getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 %lqw\n  %lw = {_air_ld(64, '%lp', not local_cached)}\n{lu_ir}\n{fold_body}  %eb = shl nuw i64 %lqw, {1 if is_f32 else 2}\n{stores_ir}\n  br label %fl_l\nfl_l:\n  %it_n = add nuw i32 %it, 1\n  br label %fl_h\nfl_x:\n{chain_ir}  ret void\n}}\n"
            )
        elif await_mode == "gather":
            ir_fold = (
                f"\ndefine void @{fold_name}({', '.join(f_params)}) local_unnamed_addr #0 {{\nentry:\n{_emit_cfg_epoch_ir(((4, 'spp'), (5, 'sh_pg'), (6, 'tot_b'), (7, 'self_r')))}"
                "  %src_r = udiv i32 %group, %sh_pg\n  %pg_in = urem i32 %group, %sh_pg\n  %is_self = icmp eq i32 %src_r, %self_r\n  %gt_self = icmp ugt i32 %src_r, %self_r\n  %sub1 = zext i1 %gt_self to i32\n  %p_idx = sub i32 %src_r, %sub1\n"
                f"{_emit_trailer_spin_ir(mode='gather_peer', bounded=True)}  %sh_m8 = and i32 %tot_b, 7\n  %use_64 = icmp eq i32 %sh_m8, 0\n  %sr64 = zext i32 %src_r to i64\n  %pgi64_c = zext i32 %pg_in to i64\n  br i1 %use_64, label %cp64_init, label %cp16_init\n"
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

    mb = AirModuleBuilder(cap, module_name=f"mesh0_aot_{tag}")
    mb._register(sp_kick, ir_kick)
    mb._register(AirKernelSpec(fold_name, "air_dyn", fold_threads, tuple(f_args)), ir_fold)
    return compile_air_metallib(mb.build_ir(), cap, validate=validate), (kick_name, fold_name)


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
    use_in_direct = local_cached and (loc_o % (2 if is_compressed_wire_codec(crossing.wire_codec) else 8) == 0)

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
    "DirectRingCrossing", "LiveMeshDmaCaps", "Mesh0AotSession",
    "WIRE_CODEC_PAGE_SPEC", "_emit_pub_had_flush_ir", "build_transfer_bindings",
    "compile_mesh0_aot_collective_metallib", "wire_codec_pages_for_elems",
]
