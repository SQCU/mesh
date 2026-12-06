# SPDX-License-Identifier: Apache-2.0
"""Direct zero-copy ``/mesh0`` flat page-table DMA bridge client (``libmesh.dylib``)."""

from __future__ import annotations

import ctypes as C
import pathlib
import torch

from .algebra import RED_NONE, complete_tag, leaf_tag, red_alg

MESH_PAGE_BYTES = 4096
MESH_PAGE_NONE = 0xFFFFFFFF


class MeshCtx(C.Structure):
    _fields_ = [("M", C.c_void_p), ("len", C.c_size_t), ("fd", C.c_int)]
class MeshEntryInfo(C.Structure):
    _fields_ = [("page", C.c_uint32), ("bytes", C.c_uint32), ("data", C.c_void_p)]
class MeshXfer(C.Structure):
    _fields_ = [("src_page", C.c_uint32), ("bytes", C.c_uint32), ("dst_node", C.c_uint32), ("dst_index", C.c_uint32)]
class MeshRedXfer(C.Structure):
    _fields_ = [("src_page", C.c_uint32), ("bytes", C.c_uint32), ("dst_node", C.c_uint32), ("dst_index", C.c_uint32), ("op", C.c_uint8), ("pad", C.c_uint8), ("tag", C.c_uint16)]
class MeshReach(C.Structure):
    _fields_ = [("node", C.c_uint32), ("padding", C.c_uint32), ("bandwidth", C.c_uint64)]
class MeshLinkMap(C.Structure):
    _fields_ = [("kind", C.c_uint32), ("nodes", C.c_uint32), ("links", C.c_uint32), ("link", C.POINTER(C.c_uint32 * 2)), ("bandwidth", C.POINTER(C.c_uint64))]


_P_CTX, _P_U32 = C.POINTER(MeshCtx), C.POINTER(C.c_uint32)
_LIBMESH_SIGS = (
    ("mesh_attach", [_P_CTX], C.c_int, True),
    ("mesh_detach", [_P_CTX], C.c_int, True),
    ("mesh_alloc", [_P_CTX, C.c_uint32, C.c_int, _P_U32, _P_U32], C.c_int, True),
    ("mesh_alloc_contiguous", [_P_CTX, C.c_uint32, _P_U32, C.POINTER(C.c_void_p)], C.c_int, True),
    ("mesh_write", [_P_CTX, C.POINTER(MeshXfer), C.c_uint32], C.c_int, True),
    ("mesh_reduce_write", [_P_CTX, C.POINTER(MeshRedXfer), C.c_uint32], C.c_int, True),
    ("mesh_entry", [_P_CTX, C.c_uint32, C.POINTER(MeshEntryInfo)], C.c_int, True),
    ("mesh_entry_red", [_P_CTX, C.c_uint32, C.POINTER(MeshEntryInfo), C.POINTER(C.c_uint16)], C.c_int, True),
    ("mesh_clear_indices", [_P_CTX, _P_U32, C.c_uint32], None, True),
    ("mesh_free_indices", [_P_CTX, _P_U32, C.c_uint32], None, True),
    ("mesh_page_ptr", [_P_CTX, C.c_uint32], C.c_void_p, True),
    ("mesh_release", [_P_CTX, C.c_uint32], None, True),
    ("mesh_nodes_reached", [C.c_void_p, C.POINTER(MeshReach), C.c_uint32], C.c_uint32, True),
    ("mesh_map", [_P_U32, C.POINTER(MeshLinkMap)], C.c_int, False),
    ("mesh_map_serial", [C.POINTER(C.c_uint64)], C.c_int, False),
)


def load_libmesh(path: str | pathlib.Path | None = None) -> C.CDLL:
    if path is None:
        active = pathlib.Path.home() / ".cache" / "mesh" / "active-source"
        base = pathlib.Path(active.read_text().strip()) if active.exists() else pathlib.Path(__file__).parents[2]
        path = base / "rdma" / "libmesh.dylib"
    lib = C.CDLL(str(path))
    for name, argtypes, restype, required in _LIBMESH_SIGS:
        if required or hasattr(lib, name):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype
    return lib


class FlatBridge:
    """Zero-copy Python/PyTorch client over ``/mesh0`` flat page-table and reduction verbs."""

    def __init__(self, lib_path: str | pathlib.Path | None = None) -> None:
        self.lib = load_libmesh(lib_path)
        self.ctx = MeshCtx()
        if rc := self.lib.mesh_attach(C.byref(self.ctx)):
            raise OSError(rc, f"mesh_attach failed: {rc}")
        # rdma/mesh.h layout: hdr.node @ 20, hdr.data_off @ 88, hdr.length @ 96, hdr.map @ 136
        self.node = int(C.c_uint32.from_address(self.ctx.M + 20).value)
        self.data_off = int(C.c_uint64.from_address(self.ctx.M + 88).value)
        self.length = int(C.c_uint64.from_address(self.ctx.M + 96).value)

    def map_serial(self) -> int: return int(C.c_uint64.from_address(self.ctx.M + 136).value)

    def reached(self) -> list[tuple[int, float]]:
        buf = (MeshReach * 32)()
        return [(int(buf[i].node), float(buf[i].bandwidth) / 8e9) for i in range(int(self.lib.mesh_nodes_reached(self.ctx.M, buf, 32)))]

    def live_dma_caps(self):
        from .hardware_model import DmaDriverCaps
        return DmaDriverCaps.from_live_mesh0()

    def _stat_pair_hints(self) -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], float]]:
        pair_tr: dict[tuple[int, int], str] = {}
        pair_bps: dict[tuple[int, int], float] = {}
        try:
            from .bridge import probe_live_mesh0_stat

            stat = probe_live_mesh0_stat()
        except (ImportError, OSError, ValueError):
            return pair_tr, pair_bps
        if not (isinstance(stat, dict) and stat.get("up")):
            return pair_tr, pair_bps
        local_nid = int(stat.get("node", self.node))
        for pr in stat.get("peers") or ():
            if isinstance(pr, dict) and (pnode := int(pr.get("node", 0))) > 0:
                pair = (min(local_nid, pnode), max(local_nid, pnode))
                if tr := str(pr.get("transport") or "").strip().lower():
                    pair_tr[pair] = tr
                if (pbw := pr.get("bandwidth")) is not None and float(pbw) > 0.0:
                    pair_bps[pair] = float(pbw)
        for e in ((stat.get("map") or {}).get("links") or ()) if isinstance(stat.get("map"), dict) else ():
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                pair = (min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1])))
                if len(e) >= 3 and e[2] is not None and float(e[2]) > 0.0:
                    pair_bps.setdefault(pair, float(e[2]))
                if len(e) >= 4 and e[3] is not None and str(e[3]).strip():
                    pair_tr[pair] = str(e[3]).strip().lower()
        return pair_tr, pair_bps

    def live_topology(self):
        from .hardware_model import resolve_transport_profile
        from .topology import DirectedLink, TopologyGraph

        serial = self.map_serial()
        pair_tr, pair_bps = self._stat_pair_hints()
        if hasattr(self.lib, "mesh_map"):
            nodes_arr, links_arr, bw_arr = (C.c_uint32 * 64)(), ((C.c_uint32 * 2) * 512)(), (C.c_uint64 * 512)()
            lmap = MeshLinkMap(0, 64, 512, links_arr, bw_arr)
            if (n := int(self.lib.mesh_map(nodes_arr, C.byref(lmap)))) > 0:
                node_ids = tuple(int(nodes_arr[i]) for i in range(n))
                agg: dict[tuple[int, int], list] = {}
                for k in range(int(lmap.links)):
                    u, v = node_ids[int(links_arr[k][0])], node_ids[int(links_arr[k][1])]
                    pair = (min(u, v), max(u, v))
                    bw_bps = float(bw_arr[k]) if bw_arr[k] else pair_bps.get(pair, 0.0)
                    if bw_bps <= 0.0:
                        raise ValueError(f"live_topology: mesh_map reported zero bandwidth for link ({u}, {v})")
                    prof = resolve_transport_profile(bw_bps, pair_tr.get(pair, "ibv"))
                    gbs, lat = float(prof.rate_gbs), max(0.1, float(prof.eff_hop_alpha_us))
                    for a, b in ((u, v), (v, u)):
                        slot = agg.setdefault((a, b), [0, 0.0, lat])
                        slot[0], slot[1], slot[2] = slot[0] + 1, slot[1] + gbs, min(slot[2], lat)
                return serial, TopologyGraph(node_ids, [DirectedLink(u, v, c, r, lat) for (u, v), (c, r, lat) in sorted(agg.items())])

        rlist = self.reached()
        node_ids = tuple(sorted({self.node, *(nid for nid, _ in rlist)}))
        dlinks = []
        for dst, bw in rlist:
            if dst == self.node:
                continue
            pair = (min(self.node, dst), max(self.node, dst))
            bw_bps = (bw * 8e9) if bw > 0.0 else pair_bps.get(pair, 0.0)
            if bw_bps <= 0.0:
                raise ValueError(f"live_topology: reached() reported zero bandwidth for peer {dst}")
            prof = resolve_transport_profile(bw_bps, pair_tr.get(pair, "ibv"))
            dlinks.append(DirectedLink(self.node, dst, 1, float(prof.rate_gbs), max(0.1, float(prof.eff_hop_alpha_us))))
        return serial, TopologyGraph(node_ids, dlinks)

    def arena_view(self) -> tuple[int, int, torch.Tensor]:
        aligned = (self.ctx.M + self.data_off + 16383) & ~16383
        nbytes = ((self.ctx.M + self.length - aligned) // 16384) * 16384
        return aligned, nbytes, torch.frombuffer((C.c_byte * nbytes).from_address(aligned), dtype=torch.uint8)

    def close(self) -> None:
        if self.ctx.M:
            self.lib.mesh_detach(C.byref(self.ctx))
            self.ctx.M = None

    def alloc_contiguous_view(self, nbytes: int, dtype: torch.dtype = torch.float32, *, metal_align: bool = True):
        npages = (nbytes + MESH_PAGE_BYTES - 1) // MESH_PAGE_BYTES
        alloc_pages = ((npages + 3) & ~3) + (4 if metal_align else 0)
        base = C.c_void_p()
        if rc := self.lib.mesh_alloc_contiguous(C.byref(self.ctx), alloc_pages, None, C.byref(base)):
            raise OSError(rc, f"mesh_alloc_contiguous({alloc_pages}) failed: {rc}")
        raw, origin = base.value, self.ctx.M + self.data_off
        aligned = (raw + 16383) & ~16383 if metal_align else raw
        tensor = torch.frombuffer((C.c_byte * (npages * MESH_PAGE_BYTES)).from_address(aligned), dtype=dtype, count=nbytes // dtype.itemsize)
        return int((raw - origin) // MESH_PAGE_BYTES), int((aligned - origin) // MESH_PAGE_BYTES), int(alloc_pages), tensor

    def alloc_indices(self, count: int) -> list[int]:
        arr = (C.c_uint32 * count)()
        if rc := self.lib.mesh_alloc(C.byref(self.ctx), count, 0, arr, None):
            raise OSError(rc, f"mesh_alloc({count}) failed: {rc}")
        return [int(arr[i]) for i in range(count)]

    def release_run(self, p0: int, npages: int) -> None:
        for k in range(npages): self.lib.mesh_release(C.byref(self.ctx), p0 + k)
    def free_indices(self, indices: list[int]) -> None:
        self.lib.mesh_free_indices(C.byref(self.ctx), (C.c_uint32 * len(indices))(*indices), len(indices))
    def clear_indices(self, indices: list[int]) -> None:
        self.lib.mesh_clear_indices(C.byref(self.ctx), (C.c_uint32 * len(indices))(*indices), len(indices))

    def build_reduce_xfers(self, src_p0: int, nbytes: int, dst_node: int, dst_indices: list[int], op: int, tag: int):
        arr = (MeshRedXfer * len(dst_indices))()
        for k, dst_idx in enumerate(dst_indices):
            arr[k] = MeshRedXfer(src_p0 + k, min(MESH_PAGE_BYTES, nbytes - k * MESH_PAGE_BYTES), dst_node, dst_idx, op, 0, tag)
        return arr

    def reduce_write(self, xfers, count: int | None = None) -> None:
        n, off = (len(xfers) if count is None else count), 0
        while off < n:
            chunk = min(240, n - off)
            ptr = C.cast(C.addressof(xfers) + off * C.sizeof(MeshRedXfer), C.POINTER(MeshRedXfer))
            while (rc := self.lib.mesh_reduce_write(C.byref(self.ctx), ptr, chunk)) != 0:
                if rc != 12:
                    raise OSError(rc, f"mesh_reduce_write failed: {rc}")
            off += chunk

    def wait_reduced_views(self, indices: list[int], done_tag: int, dtype: torch.dtype = torch.float32) -> list[torch.Tensor]:
        info, tag, views = MeshEntryInfo(), C.c_uint16(0), []
        for idx in indices:
            while True:
                self.lib.mesh_entry_red(C.byref(self.ctx), idx, C.byref(info), C.byref(tag))
                if info.data and int(tag.value) == done_tag:
                    break
            views.append(torch.frombuffer((C.c_byte * info.bytes).from_address(info.data), dtype=dtype, count=info.bytes // dtype.itemsize))
        return views


def compile_flat_reduce_plan(
    declarations, topo=None, rank_index: int = 0, world_size: int = 1, *, phase_time_s: float = 0.0, tiles: int = 1, coalesce_group: int | None = None
):
    """Lower AOT ``Declarations.reductions`` into parametric ``PhaseStrategy`` ``FlatBridge`` descriptors."""
    from .topology import PhaseStrategy, select_phase_strategy, switch_aligned_order

    records, ranks, max_bytes, first_op = [], (), 0, RED_NONE
    for red in getattr(declarations, "reductions", ()):
        op = red.op
        first_op = op if first_op == RED_NONE else first_op
        ranks = ranks or tuple(red.sources)
        max_bytes = max(max_bytes, red.bytes)
        records.append({
            "group": red.group, "src": red.sources[rank_index] if rank_index < len(red.sources) else red.sources[0],
            "dst": red.destination, "op": op, "alg": red_alg(op), "tag": leaf_tag(op, rank_index),
            "done_tag": complete_tag(op, len(red.sources)), "bytes": red.bytes, "shared_value": red.shared_value, "block": red.group,
        })
    if topo is None or not records:
        return records
    strategy = (
        PhaseStrategy(coalesce_group, tiles, first_op) if coalesce_group is not None
        else select_phase_strategy(topo, ranks, max_bytes, phase_time_s, first_op, tiles=tiles) if phase_time_s > 0.0
        else PhaseStrategy(len(ranks), tiles, first_op)
    )
    ordered = switch_aligned_order(records, topo, ranks=ranks, strategy=strategy)
    for rec in ordered:
        rec["coalesce_group"], rec["tiles"] = strategy.coalesce_group, strategy.tiles
    return ordered


__all__ = [
    "FlatBridge", "MESH_PAGE_BYTES", "MESH_PAGE_NONE", "MeshCtx", "MeshEntryInfo",
    "MeshLinkMap", "MeshReach", "MeshRedXfer", "MeshXfer", "compile_flat_reduce_plan", "load_libmesh",
]
