# SPDX-License-Identifier: Apache-2.0
"""Static AST & FX-Graph Linter for Hand-Tuned Dtype Casts Under `mesh_compiler`.

When a program imports `mesh_compiler`, dtype selection (storage codec, wire codec,
and native hardware execution codomain) is solved jointly from distortion bounds
(`min_snr_db`, `max_kl`, `WorkloadContract`), async encode/decode slack, register
unpack amortization, and physical memory capacity — NOT hand-tuned Python casts.

Manual `.to(torch.float16)` / `.bfloat16()` / `autocast` / hardcoded `weight_codec`
strings in caller Python source may be elided or overridden during IR lowering.
This linter detects them both statically (AST CLI) and dynamically (FX graph lift)
and emits non-blocking `MeshCompilerDtypeWarning` guidance.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any, Iterable
import warnings


class MeshCompilerDtypeWarning(UserWarning):
    """Advisory warning emitted when hand-tuned dtype casts appear in `mesh_compiler` user code."""


@dataclass(frozen=True)
class DtypeLintFinding:
    filename: str
    line: int
    col: int
    kind: str
    snippet: str
    message: str


_FLOAT_DTYPE_ATTRS = frozenset(
    {
        "float16",
        "half",
        "bfloat16",
        "float32",
        "float",
        "float64",
        "double",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
    }
)

_CAST_METHODS = frozenset({"half", "bfloat16", "float", "double"})

_MANUAL_CODEC_KWARGS = frozenset({"weight_codec", "mtp_codec", "kv_codec", "act_codec"})


def _imports_mesh_compiler(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "mesh_compiler" in alias.name:
                    return True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "mesh_compiler" in mod:
                return True
    return False


def _is_torch_float_dtype_expr(expr: ast.AST) -> str | None:
    if isinstance(expr, ast.Attribute) and expr.attr in _FLOAT_DTYPE_ATTRS:
        if isinstance(expr.value, ast.Name) and expr.value.id in ("torch", "t"):
            return f"{expr.value.id}.{expr.attr}"
    return None


def lint_python_source(source: str, filename: str = "<string>") -> list[DtypeLintFinding]:
    """Statically lint Python source that imports `mesh_compiler` for hand-tuned dtype casts."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return []
    if not _imports_mesh_compiler(tree):
        return []

    findings: list[DtypeLintFinding] = []
    lines = source.splitlines()

    def _snip(lineno: int) -> str:
        if 1 <= lineno <= len(lines):
            return lines[lineno - 1].strip()
        return ""

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        # 1. Method calls: x.half(), x.bfloat16(), x.float(), x.to(torch.bfloat16 / dtype=...)
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in _CAST_METHODS and not node.args and not node.keywords:
                findings.append(
                    DtypeLintFinding(
                        filename=filename,
                        line=node.lineno,
                        col=node.col_offset,
                        kind="manual_dtype_method",
                        snippet=_snip(node.lineno),
                        message=(
                            f"Hand-tuned `.{attr}()` cast in `mesh_compiler` user code: "
                            "mesh_compiler solves storage/execution codomains jointly from "
                            "distortion & latency bounds and may NOT respect manual Python casts. "
                            "Specify `min_snr_db` / `max_kl` / `WorkloadContract` instead."
                        ),
                    )
                )
            elif attr == "to":
                dt_hit: str | None = None
                for arg in node.args:
                    dt_hit = _is_torch_float_dtype_expr(arg)
                    if dt_hit:
                        break
                if dt_hit is None:
                    for kw in node.keywords:
                        if kw.arg == "dtype":
                            dt_hit = _is_torch_float_dtype_expr(kw.value)
                            if dt_hit:
                                break
                if dt_hit is not None:
                    findings.append(
                        DtypeLintFinding(
                            filename=filename,
                            line=node.lineno,
                            col=node.col_offset,
                            kind="manual_to_dtype",
                            snippet=_snip(node.lineno),
                            message=(
                                f"Hand-tuned `.to({dt_hit})` cast in `mesh_compiler` user code: "
                                "mesh_compiler's closed-form solver selects optimal codecs & native "
                                "execution types per hardware target and may elide or override manual "
                                "Python dtype casts during IR lowering."
                            ),
                        )
                    )
            elif attr == "autocast":
                findings.append(
                    DtypeLintFinding(
                        filename=filename,
                        line=node.lineno,
                        col=node.col_offset,
                        kind="manual_autocast",
                        snippet=_snip(node.lineno),
                        message=(
                            "Manual `autocast(...)` in `mesh_compiler` user code: "
                            "mesh_compiler lowers typed FX graphs via its own SNR/roofline solver "
                            "and does not honor imperative Python autocast scopes."
                        ),
                    )
                )

        # 2. Hardcoded manual codec strings (e.g. weight_codec="nvfp4" / "bf16") instead of "auto" + SNR bound
        for kw in node.keywords:
            if kw.arg in _MANUAL_CODEC_KWARGS and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                val = kw.value.value.strip().lower()
                if val and val != "auto":
                    findings.append(
                        DtypeLintFinding(
                            filename=filename,
                            line=kw.lineno,
                            col=kw.col_offset,
                            kind="manual_codec_override",
                            snippet=_snip(kw.lineno),
                            message=(
                                f"Manual `{kw.arg}={kw.value.value!r}` override in `mesh_compiler` user code: "
                                "prefer `weight_codec='auto'` with distortion bounds (`min_snr_db`, `max_kl`) "
                                "so `select_as5_codec` picks the Pareto-optimal storage & native execution "
                                "type for the target hardware and wired-memory budget."
                            ),
                        )
                    )

    findings.sort(key=lambda f: (f.line, f.col))
    return findings


def lint_paths(paths: Iterable[str | Path], *, include_internal: bool = False) -> list[DtypeLintFinding]:
    """Walk files/directories and collect all `DtypeLintFinding`s."""
    out: list[DtypeLintFinding] = []
    for raw in paths:
        p = Path(raw)
        files = [p] if p.is_file() else sorted(p.rglob("*.py"))
        for fp in files:
            if not include_internal and "mesh_compiler" in fp.parts:
                continue
            try:
                src = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            out.extend(lint_python_source(src, str(fp)))
    return out


def lint_fx_manual_dtype_casts(exported_program: Any, *, emit_warning: bool = True) -> int:
    """Detect interior floating-point-to-floating-point casts in an exported FX graph.

    Emits a single non-blocking `MeshCompilerDtypeWarning` reminding callers that
    `mesh_compiler` solves storage/execution dtypes jointly from distortion & roofline
    constraints and may elide or override manual Python dtype casts during lowering.
    """
    if os.environ.get("MESH_NO_DTYPE_LINT", "0") == "1":
        return 0
    graph = getattr(exported_program, "graph", None)
    if graph is None:
        return 0
    cast_targets = {
        "aten._to_copy.default",
        "aten.to.dtype",
        "prims.convert_element_type.default",
    }
    interior_float_casts = 0
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        tgt = str(node.target)
        if tgt not in cast_targets:
            continue
        if not node.args:
            continue
        src_val = node.args[0].meta.get("val") if hasattr(node.args[0], "meta") else None
        dst_val = node.meta.get("val") if hasattr(node, "meta") else None
        src_dt = getattr(src_val, "dtype", None)
        dst_dt = getattr(dst_val, "dtype", None)
        if src_dt is None or dst_dt is None or src_dt == dst_dt:
            continue
        if getattr(src_dt, "is_floating_point", False) and getattr(dst_dt, "is_floating_point", False):
            # Ignore casts immediately feeding a softmax/norm or final graph output
            users = list(node.users.keys())
            if any(u.op == "output" for u in users):
                continue
            interior_float_casts += 1

    if interior_float_casts > 0 and emit_warning:
        warnings.warn(
            f"[mesh_compiler] Detected {interior_float_casts} interior float dtype cast(s) in FX graph. "
            "Do not hand-tune dtype casts in Python when targeting mesh_compiler: the closed-form "
            "distortion/roofline solver (`select_as5_codec` / `solve_as5_block_split`) owns storage "
            "and native execution codomains and may elide or override manual Python dtype casts. "
            "Declare `min_snr_db` / `max_kl` / `WorkloadContract` instead "
            "(silence with MESH_NO_DTYPE_LINT=1).",
            MeshCompilerDtypeWarning,
            stacklevel=3,
        )
    return interior_float_casts


def _main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Lint Python files importing mesh_compiler for hand-tuned dtype casts."
    )
    ap.add_argument("paths", nargs="+", help="Python files or directories to lint.")
    ap.add_argument(
        "--include-internal",
        action="store_true",
        help="Also lint files inside mesh_compiler/ itself.",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any findings are reported.",
    )
    args = ap.parse_args(argv)
    findings = lint_paths(args.paths, include_internal=args.include_internal)
    for f in findings:
        print(f"{f.filename}:{f.line}:{f.col}: [{f.kind}] {f.message}")
        if f.snippet:
            print(f"    {f.snippet}")
    if not findings:
        print("mesh_compiler.dtype_lint: OK (0 hand-tuned dtype casts found)")
    return 1 if (args.strict and findings) else 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
