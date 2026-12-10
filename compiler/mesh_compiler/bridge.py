# SPDX-License-Identifier: Apache-2.0
"""Thin typed ``/mesh0`` live-status probe and transport client facade."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

MESH_PAGE_BYTES: int = 4096


def probe_live_mesh0_stat() -> dict[str, Any] | None:
    """Probe the live ``mesh-stat`` binary for ``/mesh0`` status JSON."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        candidates = (
            shutil.which("mesh-stat"),
            str(repo_root / "rdma" / ".build" / "mesh-stat"),
            str(repo_root / "rdma" / "mesh-stat"),
            str(Path.home() / "mesh" / "rdma" / ".build" / "mesh-stat"),
            str(Path.home() / "mesh" / "rdma" / "mesh-stat"),
            str(Path.home() / "mesh" / "bin" / "mesh-stat"),
            "/usr/local/bin/mesh-stat",
        )
        stat_bin = next((c for c in candidates if c and Path(c).exists()), None)
        if stat_bin is None:
            return None
        proc = subprocess.run([stat_bin], capture_output=True, text=True, timeout=2.0)
        if proc.returncode == 0 and proc.stdout.strip():
            for ln in reversed(proc.stdout.strip().splitlines()):
                s = ln.strip()
                if s.startswith("{"):
                    data = json.loads(s)
                    if isinstance(data, dict):
                        return data
    except (OSError, ValueError, TimeoutError, subprocess.SubprocessError):
        return None
    return None


class MeshTransportClient:
    """Typed transport status facade over live ``/mesh0`` probes."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self.lib_path = lib_path

    def live_stats(self) -> dict[str, Any] | None:
        return probe_live_mesh0_stat()

    @staticmethod
    def _stats_up(stats: dict[str, Any] | None) -> bool:
        return isinstance(stats, dict) and bool(stats.get("up"))

    def is_mesh0_up(self) -> bool:
        return self._stats_up(self.live_stats())

    def describe_rank(self, rank: int, world_size: int) -> dict[str, Any]:
        r, ws = int(rank), int(world_size)
        if ws < 1 or not (0 <= r < ws):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        stats = self.live_stats()
        up = self._stats_up(stats)
        mode = "local_single_rank" if ws == 1 else ("mesh0_flat_page" if up else "mesh0_uninitialized")
        return {
            "rank": r,
            "world_size": ws,
            "transport": mode,
            "mesh0_up": up,
            "page_bytes": MESH_PAGE_BYTES,
            "lib_path": str(self.lib_path) if self.lib_path is not None else None,
            "stats": stats,
        }


__all__ = ["MESH_PAGE_BYTES", "MeshTransportClient", "probe_live_mesh0_stat"]
