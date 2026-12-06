# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Apple Silicon Metal / Darwin FFI facade for ``mesh_compiler``.

Centralizes native library discovery and thread-safe cached ``ctypes.CDLL``
loading for both project-built Metal/RDMA dylibs and macOS system frameworks
(``Metal``, ``Foundation``, ``libobjc.A.dylib``, ``libSystem.B.dylib``).
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import os
from pathlib import Path
import threading

_FFI_LOCK = threading.Lock()
_DYLIB_CACHE: dict[Path, ctypes.CDLL] = {}
_FRAMEWORK_CACHE: dict[str, ctypes.CDLL] = {}

_KNOWN_APPLE_FRAMEWORKS: dict[str, str] = {
    "Metal": "/System/Library/Frameworks/Metal.framework/Metal",
    "Foundation": "/System/Library/Frameworks/Foundation.framework/Foundation",
    "CoreFoundation": "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation",
    "Accelerate": "/System/Library/Frameworks/Accelerate.framework/Accelerate",
    "MetalPerformanceShaders": (
        "/System/Library/Frameworks/MetalPerformanceShaders.framework/"
        "MetalPerformanceShaders"
    ),
    "libobjc.A.dylib": "/usr/lib/libobjc.A.dylib",
    "objc": "/usr/lib/libobjc.A.dylib",
    "libSystem.B.dylib": "/usr/lib/libSystem.B.dylib",
    "System": "/usr/lib/libSystem.B.dylib",
}


def _default_search_dirs() -> tuple[Path, ...]:
    repo_root = Path(__file__).resolve().parents[2]
    return (
        repo_root / "rdma" / ".build",
        repo_root / "rdma",
        repo_root / "compiler" / "mesh_compiler" / "csrc",
        Path("/usr/local/mesh/lib"),
    )


def find_metal_library(
    env_var: str,
    filenames: Sequence[str],
    *,
    extra_dirs: Sequence[Path] = (),
) -> Path | None:
    """Locate a Metal/Darwin native library via env override or standard search dirs.

    Search precedence:
      1. ``os.environ[env_var]`` (exact file path, or directory containing ``filenames``)
      2. Explicit file paths passed directly in ``filenames``
      3. ``extra_dirs`` followed by repo ``rdma/.build``, ``rdma``,
         ``compiler/mesh_compiler/csrc``, and ``/usr/local/mesh/lib``
    """
    candidates: list[Path] = []

    if env_var:
        raw_env = os.environ.get(env_var, "").strip()
        if raw_env:
            env_path = Path(raw_env).expanduser()
            if env_path.is_file():
                return env_path.resolve()
            if env_path.is_dir():
                for name in filenames:
                    candidates.append(env_path / name)

    for name in filenames:
        p = Path(name).expanduser()
        if p.is_absolute():
            candidates.append(p)

    search_dirs: list[Path] = [Path(d).expanduser() for d in extra_dirs]
    search_dirs.extend(_default_search_dirs())

    seen_dirs: set[Path] = set()
    for directory in search_dirs:
        if directory in seen_dirs:
            continue
        seen_dirs.add(directory)
        for name in filenames:
            p = Path(name)
            if not p.is_absolute():
                candidates.append(directory / p)

    seen_files: set[Path] = set()
    for cand in candidates:
        if cand in seen_files:
            continue
        seen_files.add(cand)
        if cand.is_file():
            return cand.resolve()
    return None


def load_metal_dylib(
    env_var: str,
    filenames: Sequence[str],
    *,
    extra_dirs: Sequence[Path] = (),
) -> ctypes.CDLL:
    """Locate and thread-safely load a Metal/Darwin ``ctypes.CDLL`` cached by resolved path.

    Fails closed with ``FileNotFoundError`` if no library matches, or ``OSError``
    if ``dlopen`` fails.
    """
    chosen = find_metal_library(env_var, filenames, extra_dirs=extra_dirs)
    if chosen is None:
        searched = ", ".join(str(d) for d in (*extra_dirs, *_default_search_dirs()))
        names_str = ", ".join(filenames)
        raise FileNotFoundError(
            f"Could not locate Metal dylib [{names_str}] "
            f"(env={env_var!r}, searched={searched})"
        )
    resolved = chosen.resolve()
    with _FFI_LOCK:
        cached = _DYLIB_CACHE.get(resolved)
        if cached is not None:
            return cached
        loaded = ctypes.CDLL(str(resolved))
        _DYLIB_CACHE[resolved] = loaded
        return loaded


def _resolve_apple_framework_path(framework_name: str) -> str:
    name = framework_name.strip()
    if not name:
        raise ValueError("framework_name must be a non-empty string")
    known = _KNOWN_APPLE_FRAMEWORKS.get(name)
    if known is not None:
        return known
    if name.startswith("/"):
        return name
    if name.endswith(".dylib"):
        return f"/usr/lib/{name}"
    if name.endswith(".framework"):
        stem = name[: -len(".framework")]
        if not stem or "/" in stem or ".." in stem:
            raise ValueError(f"Invalid Apple framework name: {framework_name!r}")
        return f"/System/Library/Frameworks/{stem}.framework/{stem}"
    if "/" in name or ".." in name:
        raise ValueError(f"Invalid Apple framework name: {framework_name!r}")
    return f"/System/Library/Frameworks/{name}.framework/{name}"


def load_apple_framework(framework_name: str) -> ctypes.CDLL:
    """Load and cache a macOS system framework or Darwin runtime dylib via ``ctypes.CDLL``.

    Supports ``"Metal"``, ``"Foundation"``, ``"libobjc.A.dylib"``,
    ``"libSystem.B.dylib"``, and any standard macOS framework name.
    Fails closed with ``OSError`` if unavailable.
    """
    target_path = _resolve_apple_framework_path(framework_name)
    with _FFI_LOCK:
        cached = _FRAMEWORK_CACHE.get(target_path)
        if cached is not None:
            return cached
        loaded = ctypes.CDLL(target_path)
        _FRAMEWORK_CACHE[target_path] = loaded
        return loaded


def clear_metal_ffi_cache() -> None:
    """Clear all cached Metal dylib and Apple framework ``ctypes.CDLL`` handles."""
    with _FFI_LOCK:
        _DYLIB_CACHE.clear()
        _FRAMEWORK_CACHE.clear()


__all__ = [
    "clear_metal_ffi_cache",
    "find_metal_library",
    "load_apple_framework",
    "load_metal_dylib",
]
