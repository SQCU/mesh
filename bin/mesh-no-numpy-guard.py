#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Higher-level PreToolUse & CLI gate forbidding `numpy` across `mesh` and `metal-microbench`.

Modes:
  --hook            Claude Code / agent PreToolUse hook (reads JSON on stdin, exits 2 to block).
  --check <paths>   Static AST audit over Python files/directories (exits 1 on violation).
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
_GUARD_PATH = _REPO_ROOT / "compiler" / "mesh_compiler" / "no_numpy_guard.py"
_SPEC = importlib.util.spec_from_file_location("_mesh_no_numpy_guard", str(_GUARD_PATH))
assert _SPEC is not None and _SPEC.loader is not None
_GUARD_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GUARD_MOD)

lint_no_numpy_paths = _GUARD_MOD.lint_no_numpy_paths
lint_no_numpy_source = _GUARD_MOD.lint_no_numpy_source
lint_shell_command_no_numpy = _GUARD_MOD.lint_shell_command_no_numpy


def _block_message(context: str, details: list[str]) -> None:
    lines = [
        f"BLOCKED by mesh/metal-microbench no-numpy guard ({context}):",
        "",
        "numpy is a dynamic-allocation host DSL prohibited anywhere in the `mesh` or",
        "`metal-microbench` namespaces (including ephemeral /tmp scripts, measurements,",
        "benchmarks, verifiers, and deployments). Do not route around this by writing",
        "numpy scripts in another directory or inline via `python -c`.",
        "",
        "Use instead:",
        "  - Cross-language zero-copy tensor exchange: DLPack (`__dlpack__` / `__dlpack_device__`)",
        "  - Native hardware benchmarks / verifiers: C/Metal/RDMA (`libmesh-graph.dylib`) or",
        "    Python stdlib (`ctypes`, `array`, `struct`, `memoryview`).",
        "",
        "Violations:",
    ]
    lines.extend(f"  - {d}" for d in details[:12])
    sys.stderr.write("\n".join(lines) + "\n")


def _handle_hook() -> int:
    raw = sys.stdin.read()
    if not raw.strip():
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return 0

    tool_name = str(payload.get("tool_name", "") or "")
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        return 0

    if tool_name in ("Bash", "run_command"):
        cmd = str(tool_input.get("command") or tool_input.get("CommandLine") or "")
        hits = lint_shell_command_no_numpy(cmd)
        if hits:
            _block_message(tool_name, [f"[{k}] {snippet}" for k, snippet in hits])
            return 2
        return 0

    if tool_name in ("Write", "Edit", "MultiEdit", "write_file", "edit_file"):
        path = str(
            tool_input.get("file_path")
            or tool_input.get("path")
            or tool_input.get("Path")
            or "<edited>"
        )
        if os.path.basename(path) in (
            "no_numpy_guard.py",
            "mesh-no-numpy-guard.py",
            "dtype_lint.py",
            "eager_guard.py",
        ):
            return 0
        texts: list[str] = []
        for key in ("content", "Content", "new_string", "Replacement"):
            val = tool_input.get(key)
            if isinstance(val, str) and val:
                texts.append(val)
        for edits_key in ("edits", "Edits"):
            edits = tool_input.get(edits_key)
            if isinstance(edits, list):
                for item in edits:
                    if isinstance(item, dict):
                        for k in ("new_string", "Replacement"):
                            v = item.get(k)
                            if isinstance(v, str) and v:
                                texts.append(v)

        details: list[str] = []
        is_py = path.endswith(".py")
        for text in texts:
            if is_py:
                ast_hits = lint_no_numpy_source(text, path)
                if ast_hits:
                    for line, col, kind, _ in ast_hits:
                        details.append(f"{path}:{line}:{col} [{kind}]")
                    continue
            # Also catch partial-file Edit fragments and shell scripts
            shell_hits = lint_shell_command_no_numpy(text)
            for kind, snip in shell_hits:
                details.append(f"{path} [{kind}] {snip}")

        if details:
            _block_message(f"{tool_name} -> {path}", details)
            return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--hook":
        return _handle_hook()
    if args and args[0] == "--check":
        targets = args[1:] or [str(_REPO_ROOT / "compiler")]
        findings = lint_no_numpy_paths(targets)
        for fn, line, col, kind, _ in findings:
            sys.stderr.write(f"{fn}:{line}:{col}: [{kind}] forbidden numpy usage\n")
        if findings:
            sys.stderr.write(f"mesh-no-numpy-guard: {len(findings)} violation(s) found.\n")
            return 1
        return 0
    sys.stderr.write("usage: mesh-no-numpy-guard.py [--hook | --check <paths...>]\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
