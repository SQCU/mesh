# Subsumed flat-page algebraic bridge interface (replaces legacy mesh_plan_program_install / mesh_section / mesh_order).
# Exposes the exact planning(), Published, prepare() surface consumed by runtime.py and native.py directly over
# /mesh0 flat page tables, zero-copy MetalBufferBorrow views, and algebraic in-switch reductions (flat_bridge.py).
from __future__ import annotations

from dataclasses import dataclass
import ctypes as C
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import TYPE_CHECKING, Any
import weakref

from torch.export.graph_signature import InputKind

if TYPE_CHECKING:
    import torch

from .flat_bridge import (
    MESH_PAGE_BYTES,
    FlatBridge,
    PhaseExecutor,
    compile_flat_reduce_plan,
)
from .hardware_model import ClusterGraph, NodeArch
from .topology import PhaseStrategy, TopologyGraph, select_phase_strategy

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

    def cluster_graph(
        self,
        node_skus: dict[Any, Any] | None = None,
        *,
        default_sku: str | NodeArch = "m5_ultra",
    ) -> ClusterGraph:
        """Bind this live ``/mesh0`` ``mesh_map`` snapshot to declarative ``NodeArch``s."""
        return ClusterGraph.from_live_topology(
            self.topology, node_skus=node_skus, default_sku=default_sku
        )


def planning(lib_path: str | Path | None = None) -> FlatPlanning:
    """Inspect live /mesh0 full multi-hop topology (mesh_map) and membership without copying shared state."""
    fb = FlatBridge(lib_path)
    serial, topo = fb.live_topology()
    nodes = tuple(topo.nodes)
    group = int(os.environ.get("MESH_GROUP", "0"))
    mask = sum(1 << int(n) for n in os.environ["MESH_PROGRAM"].split(",")) if "MESH_PROGRAM" in os.environ else (
        sum(1 << i for i in range(len(nodes)))
    )
    self_idx = nodes.index(fb.node) if fb.node in nodes else 0
    return FlatPlanning(fb, nodes, self_idx, topo, group, mask, map_serial=int(serial))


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


def live_cluster_graph(
    node_skus: dict[Any, Any] | None = None,
    *,
    default_sku: str | NodeArch = "m5_ultra",
    lib_path: str | Path | None = None,
) -> tuple[int, ClusterGraph]:
    """Read live ``/mesh0`` ``mesh_map`` into a ``ClusterGraph`` (closing the bridge cleanly)."""
    fb = FlatBridge(lib_path)
    try:
        return ClusterGraph.from_flat_bridge(fb, node_skus=node_skus, default_sku=default_sku)
    finally:
        fb.close()


class _FlatMapping:
    __slots__ = ("bridge", "allocations", "indices", "release", "__weakref__")

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self.bridge: FlatBridge = FlatBridge(lib_path)
        self.allocations: list[tuple[int, int]] = []
        self.indices: list[list[int]] = []
        self.release: weakref.finalize = weakref.finalize(
            self, _retired_flat, self.bridge, self.allocations, self.indices
        )


def _retired_flat(
    fb: FlatBridge, allocations: list[tuple[int, int]], indices: list[list[int]]
) -> None:
    for idx_list in indices:
        if idx_list:
            fb.free_indices(idx_list)
    for raw_p0, npages in allocations:
        fb.release_run(raw_p0, npages)
    fb.close()


class Published:
    """Zero-copy /mesh0 publication owner for native.py and runtime.py (subsumes legacy PlanBinding Published)."""

    def __init__(
        self,
        source: Any,
        group: int,
        mapping: _FlatMapping,
        *,
        topo: TopologyGraph | None = None,
        rank_index: int = 0,
        world_size: int = 1,
        phase_time_s: float = 0.0,
        tiles: int = 1,
        coalesce_group: int | None = None,
    ) -> None:
        self.source: Any = source
        self.group: int = group
        self.mapping: _FlatMapping = mapping
        self.bridge: FlatBridge = mapping.bridge
        self.context: int = C.addressof(self.bridge.ctx)
        self.node: int = self.bridge.node
        self.arena_addr: int
        self.arena_bytes: int
        self.arena: Any
        self.arena_addr, self.arena_bytes, self.arena = self.bridge.arena_view()
        from .schedule import published_program  # type: ignore[import-not-found]
        self.solution: Any = published_program(self, source)
        self.binding: Any = None
        self.function: Any
        self.planned: Any
        self.base: int | None
        if self.solution is not None and hasattr(self.solution, "functions"):
            self.function = self.solution.functions
            self.planned = self.solution.planned
            self.base = C.cast(self.solution.offsets.items, C.c_void_p).value
        else:
            self.function = self.planned = self.base = None
        eff_g = coalesce_group if coalesce_group is not None else (
            source.strategy.coalesce_group if getattr(source, "strategy", None) is not None else None
        )
        eff_tiles = source.strategy.tiles if getattr(source, "strategy", None) is not None else tiles
        self.reduce_plan: Any = (
            compile_flat_reduce_plan(
                source, topo=topo, rank_index=rank_index, world_size=world_size,
                phase_time_s=phase_time_s, tiles=eff_tiles, coalesce_group=eff_g,
            )
            if hasattr(source, "reductions") else []
        )

    def bound(self, owned: Any, M: Any) -> Any:
        from .native import planned_buffer  # type: ignore[import-not-found]
        return planned_buffer(self, owned, M)

    def alloc_shard(
        self, nbytes: int, dtype: torch.dtype | None = None
    ) -> tuple[int, torch.Tensor]:
        import torch
        dt = torch.float32 if dtype is None else dtype
        raw_p0, p0, raw_npages, view = self.bridge.alloc_contiguous_view(nbytes, dt, metal_align=True)
        self.mapping.allocations.append((raw_p0, raw_npages))
        return int(p0), view

    def alloc_landing(self, npages: int) -> list[int]:
        idx: list[int] = self.bridge.alloc_indices(npages)
        self.mapping.indices.append(idx)
        return idx

    def reduce_write(self, xfers: Any, count: int | None = None) -> None:
        self.bridge.reduce_write(xfers, count)

    def wait_reduced(
        self,
        indices: list[int],
        done_tag: int,
        dtype: torch.dtype | None = None,
    ) -> list[torch.Tensor]:
        import torch
        return list(
            self.bridge.wait_reduced_views(
                indices, done_tag, torch.float32 if dtype is None else dtype
            )
        )


FlatPublished = Published


def prepare(
    scheduled: Any,
    entry: Any = None,
    *,
    topo: TopologyGraph | None = None,
    phase_time_s: float = 0.0,
    tiles: int = 1,
    coalesce_group: int | None = None,
    lib_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Prepare a scheduled program directly on the live flat-page algebraic bridge (zero legacy PlanBinding)."""
    constants = {
        name: tensor for name, (_, tensor) in scheduled.exported.state.items()
        if scheduled.exported.state_kinds[name] == InputKind.CONSTANT_TENSOR
    }
    if scheduled.plan is None and not getattr(scheduled, "reductions", ()):
        key = scheduled.output_processor if entry is None else entry
        return key, scheduled.functions[key].prepare(None, constants)
    mapping = _FlatMapping(lib_path)
    try:
        node = mapping.bridge.node
        (key,) = (
            [group for group in scheduled.functions if scheduled.machines[group] == node]
            if entry is None else (entry,)
        )
        ordered_groups = list(scheduled.functions)
        rank_index = ordered_groups.index(key)
        group_id = (int(os.environ.get("MESH_GROUP", "0")) << 32) + next(PUBLISHED)
        published = Published(
            scheduled.plan if scheduled.plan is not None else scheduled,
            group_id, mapping, topo=topo, rank_index=rank_index, world_size=len(ordered_groups),
            phase_time_s=phase_time_s, tiles=tiles, coalesce_group=coalesce_group,
        )
        return key, scheduled.functions[key].prepare(published, constants)
    except BaseException:
        mapping.release()
        raise


class MeshTransportClient:
    """Unified transport facade over ``flat_bridge.py`` and live ``/mesh0`` status probes."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self.lib_path: str | Path | None = lib_path

    def live_stats(self) -> dict[str, Any] | None:
        """Return live ``/mesh0`` JSON stats from ``mesh-stat``, or ``None`` if unavailable."""
        return probe_live_mesh0_stat()

    @staticmethod
    def _stats_up(stats: dict[str, Any] | None) -> bool:
        return isinstance(stats, dict) and bool(stats.get("up"))

    def is_mesh0_up(self) -> bool:
        """Return ``True`` iff the live ``/mesh0`` kernel transport reports ``up``."""
        return self._stats_up(self.live_stats())

    def flat_page_bridge(self, lib_path: str | Path | None = None) -> FlatBridge:
        """Attach and return a live ``FlatBridge`` over ``/mesh0`` flat page tables."""
        eff_path = self.lib_path if lib_path is None else lib_path
        return FlatBridge(eff_path)

    def describe_rank(self, rank: int, world_size: int) -> dict[str, Any]:
        """Describe transport readiness and addressing for ``(rank, world_size)``."""
        r, ws = int(rank), int(world_size)
        if ws < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not (0 <= r < ws):
            raise ValueError(f"rank must satisfy 0 <= rank < {ws}, got {rank}")
        stats = self.live_stats()
        up = self._stats_up(stats)
        if ws == 1:
            mode = "local_single_rank"
        elif up:
            mode = "mesh0_flat_page"
        else:
            mode = "mesh0_uninitialized"
        return {
            "rank": r,
            "world_size": ws,
            "transport": mode,
            "mesh0_up": up,
            "page_bytes": MESH_PAGE_BYTES,
            "lib_path": str(self.lib_path) if self.lib_path is not None else None,
            "stats": stats,
        }


__all__ = [
    "FlatBridge",
    "FlatPlanning",
    "FlatPublished",
    "MeshTransportClient",
    "PhaseExecutor",
    "PhaseStrategy",
    "Published",
    "live_cluster_graph",
    "planning",
    "prepare",
    "probe_live_mesh0_stat",
    "select_phase_strategy",
]
