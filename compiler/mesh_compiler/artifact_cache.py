# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified content-addressed L1/L2 binary artifact cache for ``mesh_compiler``.

Pure Python stdlib module (zero ``torch``, zero ``subprocess``, zero ``numpy``)
providing deterministic SHA-256 artifact keying, thread-safe L1 in-memory
lookup, and optional L2 disk persistence with atomic sibling-file replacement.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import tempfile
import threading

_SAFE_NAMESPACE_RE: re.Pattern[str] = re.compile(r"[^0-9A-Za-z._-]+")


def sha256_hex(data: bytes | str) -> str:
    """Return the lowercase SHA-256 hex digest of ``data``."""
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    return hashlib.sha256(raw).hexdigest()


def _sanitize_namespace(namespace: str) -> str:
    cleaned = _SAFE_NAMESPACE_RE.sub("_", namespace.strip()).strip("._-")
    if not cleaned:
        return "default"
    return cleaned


def _normalize_ext(ext: str) -> str:
    if not ext:
        return ""
    if "/" in ext or "\\" in ext or ".." in ext:
        raise ValueError(f"ArtifactKey ext must not contain path separators: {ext!r}")
    return ext if ext.startswith(".") else f".{ext}"


@dataclass(frozen=True)
class ArtifactKey:
    """Content-addressed key uniquely identifying a compiled binary artifact."""

    target_arch: str
    ir_hash: str
    toolchain_hash: str
    artifact_kind: str = "bin"
    ext: str = ".bin"

    def __post_init__(self) -> None:
        _normalize_ext(self.ext)

    @property
    def digest(self) -> str:
        """Deterministic SHA-256 hex digest across all canonical key fields."""
        norm_ext = _normalize_ext(self.ext)
        hasher = hashlib.sha256()
        for part in (
            self.target_arch,
            self.ir_hash,
            self.toolchain_hash,
            self.artifact_kind,
            norm_ext,
        ):
            encoded = part.encode("utf-8")
            hasher.update(f"{len(encoded)}:".encode("ascii"))
            hasher.update(encoded)
            hasher.update(b"\x00")
        return hasher.hexdigest()

    @property
    def filename(self) -> str:
        """Content-addressed filename ``<sha256><ext>`` for L2 disk storage."""
        norm_ext = _normalize_ext(self.ext)
        return f"{self.digest}{norm_ext}" if norm_ext else self.digest


@dataclass(frozen=True)
class ArtifactCacheStats:
    """Immutable snapshot of ``ArtifactCache`` hit/miss/write counters."""

    mem_hits: int
    disk_hits: int
    misses: int
    writes: int

    def to_dict(self) -> dict[str, int]:
        """Serialize cache counters as a plain dict."""
        return {
            "mem_hits": self.mem_hits,
            "disk_hits": self.disk_hits,
            "misses": self.misses,
            "writes": self.writes,
        }


def _write_disk_atomic(dest: Path, payload: bytes) -> Path:
    """Atomically write ``payload`` to ``dest`` via a sibling file + ``os.replace``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, staging_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".part",
        dir=str(dest.parent),
    )
    staging_path = Path(staging_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
        os.replace(staging_path, dest)
    except OSError:
        try:
            staging_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dest


class ArtifactCache:
    """Thread-safe L1 (in-memory) + optional L2 (content-addressed disk) artifact cache."""

    def __init__(
        self,
        namespace: str = "default",
        *,
        cache_dir: str | Path | None = None,
        enable_disk: bool = True,
        max_mem_entries: int | None = None,
    ) -> None:
        self._namespace: str = _sanitize_namespace(namespace)
        if enable_disk:
            self._cache_dir: Path | None = (
                Path(cache_dir).expanduser()
                if cache_dir is not None
                else Path.home() / ".cache" / "mesh_compiler" / self._namespace
            )
        else:
            self._cache_dir = None
        if max_mem_entries is not None and max_mem_entries < 0:
            raise ValueError(
                f"max_mem_entries must be >= 0 or None, got {max_mem_entries}"
            )
        self._max_mem_entries: int | None = max_mem_entries
        self._lock = threading.Lock()
        self._mem: dict[str, bytes] = {}
        self._mem_hits: int = 0
        self._disk_hits: int = 0
        self._misses: int = 0
        self._writes: int = 0

    @property
    def namespace(self) -> str:
        """Sanitized cache namespace identifier."""
        return self._namespace

    @property
    def cache_dir(self) -> Path | None:
        """L2 disk cache directory, or ``None`` when disk caching is disabled."""
        return self._cache_dir

    def path_for(self, key: ArtifactKey) -> Path | None:
        """Return the L2 disk path for ``key``, or ``None`` when disk is disabled."""
        if self._cache_dir is None:
            return None
        return self._cache_dir / key.filename

    def _store_mem_locked(self, digest: str, payload: bytes) -> None:
        if self._max_mem_entries == 0:
            return
        if digest in self._mem:
            del self._mem[digest]
        elif (
            self._max_mem_entries is not None
            and len(self._mem) >= self._max_mem_entries
        ):
            oldest = next(iter(self._mem))
            del self._mem[oldest]
        self._mem[digest] = payload

    def get(self, key: ArtifactKey) -> bytes | None:
        """Lookup ``key`` in L1 memory, then L2 disk (promoting disk hits into L1)."""
        digest = key.digest
        with self._lock:
            cached = self._mem.get(digest)
            if cached is not None:
                self._mem_hits += 1
                return cached
            if self._cache_dir is not None:
                disk_path = self._cache_dir / key.filename
                try:
                    data = disk_path.read_bytes()
                except FileNotFoundError:
                    data = None
                if data is not None:
                    self._store_mem_locked(digest, data)
                    self._disk_hits += 1
                    return data
            self._misses += 1
            return None

    def put(self, key: ArtifactKey, payload: bytes) -> Path | None:
        """Store ``payload`` in L1 memory and atomically in L2 disk (if enabled)."""
        data = bytes(payload)
        digest = key.digest
        with self._lock:
            disk_path: Path | None = None
            if self._cache_dir is not None:
                disk_path = _write_disk_atomic(self._cache_dir / key.filename, data)
            self._store_mem_locked(digest, data)
            self._writes += 1
            return disk_path

    def get_or_build(
        self,
        key: ArtifactKey,
        builder: Callable[[], bytes],
    ) -> bytes:
        """Return cached bytes for ``key`` or invoke ``builder`` and cache the result."""
        existing = self.get(key)
        if existing is not None:
            return existing
        built = bytes(builder())
        self.put(key, built)
        return built

    def stats(self) -> ArtifactCacheStats:
        """Return an immutable snapshot of cache counters."""
        with self._lock:
            return ArtifactCacheStats(
                mem_hits=self._mem_hits,
                disk_hits=self._disk_hits,
                misses=self._misses,
                writes=self._writes,
            )

    def clear(
        self,
        *,
        include_disk: bool = False,
        reset_stats: bool = False,
    ) -> None:
        """Clear L1 memory entries, and optionally purge L2 disk files or counters."""
        with self._lock:
            self._mem.clear()
            if (
                include_disk
                and self._cache_dir is not None
                and self._cache_dir.is_dir()
            ):
                for entry in self._cache_dir.iterdir():
                    if entry.is_file():
                        try:
                            entry.unlink()
                        except FileNotFoundError:
                            pass
            if reset_stats:
                self._mem_hits = 0
                self._disk_hits = 0
                self._misses = 0
                self._writes = 0


__all__ = [
    "ArtifactCache",
    "ArtifactCacheStats",
    "ArtifactKey",
    "sha256_hex",
]
