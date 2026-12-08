# SPDX-License-Identifier: Apache-2.0
"""Interpreter-level and static AST guard forbidding `numpy` in `mesh` and `metal-microbench`."""

from __future__ import annotations

import ast
import builtins
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Iterable

_GUARD_LOCK = threading.RLock()
_GUARD_INSTALLED = False
_ORIG_IMPORT: Any = None
_META_FINDER: Any = None

_PROTECTED_PATH_MARKERS = ("/mesh/", "/dox/mesh/", "/metal-microbench/", "/sillytavern-fork/")
_PROTECTED_ROOT_SUFFIXES = ("/mesh", "/dox/mesh", "/metal-microbench", "/sillytavern-fork")
_EXEMPT_LIBRARY_MARKERS = ("/site-packages/", "/dist-packages/", "/lib/python3.", "/Library/Frameworks/Python.framework/", "/opt/homebrew/Cellar/python", "<frozen ")
_SELF_GUARD_BASENAMES = frozenset({"no_numpy_guard.py", "mesh-no-numpy-guard.py", "dtype_lint.py", "eager_guard.py"})


class NumpyForbiddenError(ImportError):
    """Raised whenever code in `mesh` or `metal-microbench` attempts to import or use `numpy`."""


def _normalize_path(raw: str) -> str:
    if not raw or raw.startswith("<"):
        return raw
    try:
        return os.path.realpath(raw).replace("\\", "/")
    except OSError:
        return raw.replace("\\", "/")


def _path_in_protected_namespace(path: str) -> bool:
    if not path:
        return False
    norm = _normalize_path(path)
    return any(m in norm for m in _PROTECTED_PATH_MARKERS) or any(norm.endswith(s) for s in _PROTECTED_ROOT_SUFFIXES)


def _is_exempt_third_party(filename: str) -> bool:
    if not filename:
        return False
    norm = filename.replace("\\", "/")
    return norm.startswith("<frozen ") or any(m in norm for m in _EXEMPT_LIBRARY_MARKERS)


def _cwd_in_protected_namespace() -> bool:
    try:
        return _path_in_protected_namespace(os.getcwd())
    except OSError:
        return False


def _is_numpy_name(name: str) -> bool:
    return name == "numpy" or name.startswith("numpy.")


def _find_caller_frame_info() -> tuple[str, bool]:
    try:
        frame: Any = sys._getframe(2)
    except ValueError:
        return ("<unknown>", _cwd_in_protected_namespace())
    first_non_internal = ""
    while frame is not None:
        fn = frame.f_code.co_filename or ""
        norm_fn = fn.replace("\\", "/")
        if os.path.basename(fn) in _SELF_GUARD_BASENAMES or fn.startswith("<frozen importlib") or "/importlib/" in norm_fn or norm_fn.endswith("/importlib/__init__.py"):
            frame = frame.f_back
            continue
        if not first_non_internal:
            first_non_internal = fn
            if _is_exempt_third_party(fn):
                return (fn, False)
            if _path_in_protected_namespace(fn):
                return (fn, True)
            if fn in ("<string>", "<stdin>", "<module>", "") or fn.startswith(("/tmp/", "/private/tmp/")):
                if _cwd_in_protected_namespace() or _path_in_protected_namespace(sys.argv[0] if sys.argv else ""):
                    return (fn, True)
        elif _path_in_protected_namespace(fn):
            return (first_non_internal or fn, True)
        frame = frame.f_back
    return (first_non_internal or ("<cwd>" if _cwd_in_protected_namespace() else "<unknown>"), _cwd_in_protected_namespace())


def _format_error(target: str, caller: str) -> str:
    return (
        f"[mesh/metal-microbench NO-NUMPY GUARD] Forbidden `{target}` from `{caller}`. "
        "`numpy` is prohibited across `mesh` and `metal-microbench`; use DLPack or native C/Metal/RDMA / stdlib."
    )


class _NoNumpyMetaPathFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if _is_numpy_name(fullname):
            caller, block = _find_caller_frame_info()
            if block:
                raise NumpyForbiddenError(_format_error(f"import {fullname}", caller))
        return None


def _guarded_import(name: str, globals: dict[str, Any] | None = None, locals: Any = None, fromlist: tuple[str, ...] = (), level: int = 0) -> Any:
    if level == 0 and _is_numpy_name(name):
        caller = str(globals.get("__file__", "") or "") if isinstance(globals, dict) else ""
        if not (caller and _is_exempt_third_party(caller)):
            stack_caller, block = _find_caller_frame_info()
            if block or (caller and _path_in_protected_namespace(caller)):
                raise NumpyForbiddenError(_format_error(f"import {name}", caller or stack_caller))
    assert _ORIG_IMPORT is not None
    return _ORIG_IMPORT(name, globals, locals, fromlist, level)


def install_no_numpy_guard() -> bool:
    """Install both `sys.meta_path[0]` finder and `builtins.__import__` hook (idempotent)."""
    global _GUARD_INSTALLED, _ORIG_IMPORT, _META_FINDER
    with _GUARD_LOCK:
        if _GUARD_INSTALLED:
            return False
        _META_FINDER = _NoNumpyMetaPathFinder()
        sys.meta_path.insert(0, _META_FINDER)
        _ORIG_IMPORT = builtins.__import__
        builtins.__import__ = _guarded_import
        _GUARD_INSTALLED = True
        return True


def lint_no_numpy_source(source: str, filename: str = "<string>") -> list[tuple[int, int, str, str]]:
    """Unconditional AST check forbidding any `numpy` import, dynamic import, or `.numpy()` / `.npz` usage."""
    if os.path.basename(filename) in _SELF_GUARD_BASENAMES:
        return []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return []
    findings: list[tuple[int, int, str, str]] = []
    numpy_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_numpy_name(alias.name):
                    numpy_aliases.add(alias.asname or alias.name.split(".")[0])
                    findings.append((node.lineno, node.col_offset, "forbidden_numpy_import", _format_error(f"import {alias.name}", filename)))
        elif isinstance(node, ast.ImportFrom) and _is_numpy_name(node.module or ""):
            for alias in node.names:
                numpy_aliases.add(alias.asname or alias.name)
            findings.append((node.lineno, node.col_offset, "forbidden_numpy_import", _format_error(f"from {node.module} import ...", filename)))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and _is_numpy_name(node.args[0].value):
                    findings.append((node.lineno, node.col_offset, "forbidden_numpy_dynamic_import", _format_error(f"__import__({node.args[0].value!r})", filename)))
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in ("import_module", "find_spec") and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and _is_numpy_name(node.args[0].value):
                    findings.append((node.lineno, node.col_offset, "forbidden_numpy_dynamic_import", _format_error(f"{attr}({node.args[0].value!r})", filename)))
                elif attr in ("numpy", "from_numpy", "asnumpy"):
                    findings.append((node.lineno, node.col_offset, "forbidden_numpy_bridge", _format_error(f".{attr}()", filename)))
                elif attr in ("savez", "savez_compressed"):
                    findings.append((node.lineno, node.col_offset, "forbidden_npz_io", _format_error(f".{attr}()", filename)))
                elif isinstance(node.func.value, ast.Name) and node.func.value.id in (numpy_aliases | {"numpy"}):
                    findings.append((node.lineno, node.col_offset, "forbidden_numpy_call", _format_error(f"{node.func.value.id}.{attr}()", filename)))
    findings.sort(key=lambda x: (x[0], x[1], x[2]))
    return findings


_SHELL_NUMPY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("import_numpy", re.compile(r"(^|[\s;:'\"(])import\s+numpy(\s|\.|,|;|$|['\")])")),
    ("from_numpy", re.compile(r"(^|[\s;:'\"(])from\s+numpy(\.[A-Za-z0-9_]+)?\s+import\b")),
    ("dynamic_import_numpy", re.compile(r"(__import__|import_module|find_spec)\s*\(\s*['\"]numpy(\.|['\"])")),
    ("numpy_pkg_install", re.compile(r"\b(pip|pip3|uv\s+pip|uv\s+add)\b[^\n;|&]*\bnumpy\b")),
    ("torch_numpy_bridge", re.compile(r"\.(numpy|from_numpy|asnumpy)\s*\(")),
)


def lint_shell_command_no_numpy(command: str) -> list[tuple[str, str]]:
    """Detect attempts to import, execute, or install `numpy` via shell commands or inline scripts."""
    if not command:
        return []
    stripped = command.strip()
    if re.match(r"^(git\s+)?(grep|rg|ag|ack|sed\s+-n|ls|cat|head|tail)\b", stripped) and "python" not in stripped and "<<" not in stripped:
        return []
    return [(kind, m.group(0).strip()) for kind, pat in _SHELL_NUMPY_PATTERNS if (m := pat.search(command))]


def lint_no_numpy_paths(
    paths: Iterable[str | Path], *,
    skip_dirs: frozenset[str] = frozenset({".venv", ".git", "__pycache__", "node_modules", "build", ".build"}),
) -> list[tuple[str, int, int, str, str]]:
    """Walk Python files under `paths` and report every `numpy` violation."""
    out: list[tuple[str, int, int, str, str]] = []
    for raw in paths:
        p = Path(raw)
        for fp in ([p] if p.is_file() else sorted(p.rglob("*.py"))):
            if any(part in skip_dirs for part in fp.parts) or fp.name in _SELF_GUARD_BASENAMES:
                continue
            try:
                src = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            out.extend((str(fp), ln, col, kind, msg) for ln, col, kind, msg in lint_no_numpy_source(src, str(fp)))
    return out


def _main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m mesh_compiler.no_numpy_guard <path> [<path> ...]", file=sys.stderr)
        return 2
    findings = lint_no_numpy_paths(args)
    for fn, ln, col, kind, msg in findings:
        print(f"{fn}:{ln}:{col}: [{kind}] {msg}", file=sys.stderr)
    if findings:
        print(f"no_numpy_guard: {len(findings)} forbidden numpy violation(s) found.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
