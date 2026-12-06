# SPDX-License-Identifier: Apache-2.0
"""Thin typed ``/mesh0`` transport client and flat-page publication bridge."""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import itertools, json, shutil, subprocess, weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .flat_bridge import MESH_PAGE_BYTES, FlatBridge, compile_flat_reduce_plan
from .hardware_model import ClusterGraph, NodeArch
from .topology import PhaseStrategy, TopologyGraph, select_phase_strategy

if TYPE_CHECKING:
    import torch

PUBLISHED = itertools.count(1)


@dataclass(frozen=True)
class FlatPlanning:
    bridge: FlatBridge
    nodes: tuple[int, ...]
    self_index: int
    topology: TopologyGraph
    group: int
    program_mask: int
    map_serial: int = 0

    def cluster_graph(self, node_skus: dict[Any, Any] | None = None, *, default_sku: str | NodeArch = "m5_ultra") -> ClusterGraph:
        return ClusterGraph.from_live_topology(self.topology, node_skus=node_skus, default_sku=default_sku)


def planning(lib_path: str | Path | None = None, *, group: int = 0, program_nodes: tuple[int, ...] | None = None) -> FlatPlanning:
    """Inspect live ``/mesh0`` multi-hop topology and membership without copying state."""
    fb = FlatBridge(lib_path)
    serial, topo = fb.live_topology()
    nodes = tuple(topo.nodes)
    mask = sum(1 << int(n) for n in program_nodes) if program_nodes is not None else sum(1 << i for i in range(len(nodes)))
    return FlatPlanning(fb, nodes, nodes.index(fb.node) if fb.node in nodes else 0, topo, int(group), mask, map_serial=int(serial))


def probe_live_mesh0_stat() -> dict[str, Any] | None:
    """Probe the live ``mesh-stat`` binary for ``/mesh0`` status JSON."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        candidates = (
            shutil.which("mesh-stat"),
            str(repo_root / "rdma" / ".build" / "mesh-stat"),
            str(repo_root / "rdma" / "mesh-stat"),
            str(Path.home() / "mesh" / "bin" / "mesh-stat"),
            "/usr/local/bin/mesh-stat",
        )
        stat_bin = next((c for c in candidates if c and Path(c).exists()), None)
        if stat_bin is None:
            return None
        proc = subprocess.run([stat_bin], capture_output=True, text=True, timeout=0.5)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            if isinstance(data, dict):
                return data
    except (OSError, ValueError, TimeoutError, subprocess.SubprocessError):
        return None
    return None


def live_cluster_graph(node_skus: dict[Any, Any] | None = None, *, default_sku: str | NodeArch = "m5_ultra", lib_path: str | Path | None = None) -> tuple[int, ClusterGraph]:
    fb = FlatBridge(lib_path)
    try:
        return ClusterGraph.from_flat_bridge(fb, node_skus=node_skus, default_sku=default_sku)
    finally:
        fb.close()


class _FlatMapping:
    __slots__ = ("bridge", "allocations", "indices", "release", "__weakref__")

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self.bridge = FlatBridge(lib_path)
        self.allocations: list[tuple[int, int]] = []
        self.indices: list[list[int]] = []
        self.release = weakref.finalize(self, _retired_flat, self.bridge, self.allocations, self.indices)


def _retired_flat(fb: FlatBridge, allocations: list[tuple[int, int]], indices: list[list[int]]) -> None:
    for idx_list in indices:
        if idx_list:
            fb.free_indices(idx_list)
    for raw_p0, npages in allocations:
        fb.release_run(raw_p0, npages)
    fb.close()


class Published:
    """Zero-copy ``/mesh0`` publication owner over ``FlatBridge``."""

    def __init__(
        self, source: Any, group: int, mapping: _FlatMapping, *, topo: TopologyGraph | None = None,
        rank_index: int = 0, world_size: int = 1, phase_time_s: float = 0.0, tiles: int = 1, coalesce_group: int | None = None,
    ) -> None:
        self.source, self.group, self.mapping, self.bridge = source, int(group), mapping, mapping.bridge
        self.context, self.node = C.addressof(self.bridge.ctx), self.bridge.node
        self.arena_addr, self.arena_bytes, self.arena = self.bridge.arena_view()
        strat = getattr(source, "strategy", None)
        eff_g = coalesce_group if coalesce_group is not None else getattr(strat, "coalesce_group", None)
        self.reduce_plan: Any = (
            compile_flat_reduce_plan(source, topo=topo, rank_index=rank_index, world_size=world_size, phase_time_s=phase_time_s, tiles=getattr(strat, "tiles", tiles), coalesce_group=eff_g)
            if hasattr(source, "reductions") else []
        )

    def alloc_shard(self, nbytes: int, dtype: torch.dtype | None = None) -> tuple[int, torch.Tensor]:
        import torch
        raw_p0, p0, raw_npages, view = self.bridge.alloc_contiguous_view(nbytes, torch.float32 if dtype is None else dtype, metal_align=True)
        self.mapping.allocations.append((raw_p0, raw_npages))
        return int(p0), view

    def alloc_landing(self, npages: int) -> list[int]:
        idx = self.bridge.alloc_indices(npages)
        self.mapping.indices.append(idx)
        return idx

    def reduce_write(self, xfers: Any, count: int | None = None) -> None:
        self.bridge.reduce_write(xfers, count)

    def wait_reduced(self, indices: list[int], done_tag: int, dtype: torch.dtype | None = None) -> list[torch.Tensor]:
        import torch
        return list(self.bridge.wait_reduced_views(indices, done_tag, torch.float32 if dtype is None else dtype))


FlatPublished = Published


class MeshTransportClient:
    """Unified typed transport facade over ``flat_bridge.py`` and live ``/mesh0`` probes."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self.lib_path = lib_path

    def live_stats(self) -> dict[str, Any] | None:
        return probe_live_mesh0_stat()

    @staticmethod
    def _stats_up(stats: dict[str, Any] | None) -> bool:
        return isinstance(stats, dict) and bool(stats.get("up"))

    def is_mesh0_up(self) -> bool:
        return self._stats_up(self.live_stats())

    def flat_page_bridge(self, lib_path: str | Path | None = None) -> FlatBridge:
        return FlatBridge(self.lib_path if lib_path is None else lib_path)

    def describe_rank(self, rank: int, world_size: int) -> dict[str, Any]:
        r, ws = int(rank), int(world_size)
        if ws < 1 or not (0 <= r < ws):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        stats = self.live_stats()
        up = self._stats_up(stats)
        mode = "local_single_rank" if ws == 1 else ("mesh0_flat_page" if up else "mesh0_uninitialized")
        return {"rank": r, "world_size": ws, "transport": mode, "mesh0_up": up, "page_bytes": MESH_PAGE_BYTES, "lib_path": str(self.lib_path) if self.lib_path is not None else None, "stats": stats}


__all__ = [
    "FlatBridge", "FlatPlanning", "FlatPublished", "MeshTransportClient",
    "PhaseStrategy", "Published", "live_cluster_graph", "planning", "probe_live_mesh0_stat", "select_phase_strategy",
]
