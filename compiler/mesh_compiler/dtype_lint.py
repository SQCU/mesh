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
import io
import os
from pathlib import Path
import re
import sys
import tokenize
from typing import Any, Iterable
import warnings


class MeshCompilerDtypeWarning(UserWarning):
    """Advisory warning emitted when hand-tuned dtype casts appear in `mesh_compiler` user code."""


class DtypeLintError(ValueError):
    """Raised when strict dtype linting detects uncertified dtype violations."""

    def __init__(self, message: str, findings: Iterable[DtypeLintFinding] = ()) -> None:
        super().__init__(message)
        self.findings: tuple[DtypeLintFinding, ...] = tuple(findings)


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


def lint_python_source(
    source: str,
    filename: str = "<string>",
    *,
    strict: bool = False,
) -> list[DtypeLintFinding]:
    """Statically lint Python source that imports `mesh_compiler` for hand-tuned dtype casts."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return []
    imports_mc = _imports_mesh_compiler(tree)
    findings: list[DtypeLintFinding] = []
    if not imports_mc:
        if strict:
            findings.extend(lint_native_or_ir_source(source, filename, strict=True))
        return findings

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

    if strict:
        findings.extend(lint_native_or_ir_source(source, filename, strict=True))

    findings.sort(key=lambda f: (f.line, f.col))
    return findings


def lint_paths(
    paths: Iterable[str | Path],
    *,
    include_internal: bool = False,
    strict: bool = False,
) -> list[DtypeLintFinding]:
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
            out.extend(lint_python_source(src, str(fp), strict=strict))
    return out


_NATIVE_AND_IR_EXTENSIONS = frozenset({".cu", ".cuh", ".h", ".mm", ".metal", ".py"})

_ALLOW_RE = re.compile(r"mesh-dtype-allow\s*:\s*\S+")
_PTX_F16_COMPUTE_RE = re.compile(r"\.f16\.f16\b|\bmma\.sync\.[^\n\"']*\.f16\b")
_NATIVE_HALF_RE = re.compile(r"\b(__half2|__half|half2|__hfma2|__hmul2|__hadd2)\b")
_TENSOR_ATOM_FP16_RE = re.compile(r"\bTensorAtom\.FP16\b")
_TORCH_FP16_RE = re.compile(r"\btorch\.float16\b|\btorch\.half\b")

_ADMITTED_ABI_TOKENS_RE = re.compile(
    r"\b("
    r"ScaleFmt\.BLK64_FP16(?:_ZP)?|"
    r"SparseDtype\.FP16|"
    r"ExecCodomain\.MPP_F16|"
    r"MPP_F16(?:_CODECS)?|"
    r"MG_DTYPE_F16|"
    r"MG_WIRE_WRITE_F16|"
    r"BLK64_FP16(?:_ZP)?"
    r")\b"
)

_SCALE_TRAILER_CONTEXT_RE = re.compile(
    r"(?i)\b("
    r"w_scale|scales_raw|scales|scale_f16|blk_scale|scale_trailer|trailer|"
    r"blk64_fp16|w_min|sc\.to\(torch\.float16\)|scale_ptr|d_scale|s_f16"
    r")\b"
)

_SM120_EP_IPC_SCALE_RE = re.compile(
    r"(?i)(scale|trailer|hdr|meta|sf_|w_s\b|s_ptr|inv_s)"
)


def _strip_line_comment(line: str, is_python: bool) -> str:
    if is_python:
        # Preserve string contents (e.g. inline PTX) while stripping trailing # comments
        in_sq = in_dq = False
        esc = False
        for i, ch in enumerate(line):
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "#" and not in_sq and not in_dq:
                return line[:i]
        return line
    idx = line.find("//")
    if idx != -1:
        return line[:idx]
    return line


def _is_comment_only(stripped: str, is_python: bool) -> bool:
    if not stripped:
        return True
    if is_python:
        return stripped.startswith("#")
    return (
        stripped.startswith("//")
        or stripped.startswith("/*")
        or stripped.startswith("*")
        or stripped.startswith("*/")
    )


def _is_admitted_f16_line(
    line: str,
    code_part: str,
    filename: str,
    *,
    is_python: bool,
    is_ptx_compute: bool,
) -> bool:
    # Explicit inline annotation `# mesh-dtype-allow: <reason>` or `// mesh-dtype-allow: <reason>`
    if _ALLOW_RE.search(line):
        return True
    # Hard PTX `.f16.f16` compute bypasses are NEVER auto-admitted by scale heuristics.
    if is_ptx_compute:
        return False
    # Admitted ABI / Apple NAX unpack / scale-format enum references
    if _ADMITTED_ABI_TOKENS_RE.search(code_part):
        return True
    # Scale trailer storage / conversion lines (e.g. block-64 FP16 scales, sm120_ep_ipc.cu trailers)
    if _SCALE_TRAILER_CONTEXT_RE.search(code_part):
        return True
    if Path(filename).name == "sm120_ep_ipc.cu" and _SM120_EP_IPC_SCALE_RE.search(code_part):
        return True
    # Python SparseDtype.FP16 unpacking / packing branch context
    if is_python and "sparse" in code_part.lower() and "float16" in code_part:
        return True
    return False


def _python_code_lines_without_strings(source: str) -> dict[int, str]:
    """Reconstruct per-line Python code with comments & string literals blanked out."""
    by_line: dict[int, list[str]] = {}
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):
        return {i: line for i, line in enumerate(source.splitlines(), start=1)}
    for tok in tokens:
        if tok.type in (tokenize.STRING, tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER):
            continue
        by_line.setdefault(tok.start[0], []).append(tok.string)
    return {ln: " ".join(parts) for ln, parts in by_line.items()}


def lint_native_or_ir_source(
    source: str,
    filename: str = "<string>",
    *,
    strict: bool = True,
) -> list[DtypeLintFinding]:
    """Scan a single native (`.cu`/`.cuh`/`.h`/`.mm`/`.metal`) or Python IR file for f16 compute bypasses."""
    ext = Path(filename).suffix.lower()
    is_python = ext == ".py" or (ext == "" and filename == "<string>")
    py_code_lines = _python_code_lines_without_strings(source) if is_python else {}
    findings: list[DtypeLintFinding] = []
    in_block_comment = False
    prev_admitted_branch = False

    for lineno, raw_line in enumerate(source.splitlines(), start=1):
        stripped = raw_line.strip()
        if not is_python:
            if in_block_comment:
                if "*/" in stripped:
                    in_block_comment = False
                continue
            if stripped.startswith("/*") and "*/" not in stripped:
                in_block_comment = True
                continue
        if _is_comment_only(stripped, is_python):
            continue

        code_part = _strip_line_comment(raw_line, is_python)
        # For Python AST/token checks (TensorAtom.FP16, torch.float16), ignore docstrings/string messages,
        # while still checking raw code_part (including string literals) for inline PTX `.f16.f16`!
        non_str_code = py_code_lines.get(lineno, "") if is_python else code_part
        # Normalize spaced dot tokens from tokenize ("torch . float16" -> "torch.float16")
        norm_code = non_str_code.replace(" . ", ".") if is_python else code_part
        cur_admitted_branch = bool(_ADMITTED_ABI_TOKENS_RE.search(norm_code))

        # 1. Hard PTX .f16.f16 compute bypasses (flagged in both native and Python PTX emitters)
        m_ptx = _PTX_F16_COMPUTE_RE.search(code_part)
        if m_ptx and not _is_admitted_f16_line(
            raw_line, code_part, filename, is_python=is_python, is_ptx_compute=True
        ):
            # Ignore regex definition lines in linter code itself
            if not (is_python and stripped.startswith("_") and "re.compile" in stripped):
                findings.append(
                    DtypeLintFinding(
                        filename=filename,
                        line=lineno,
                        col=m_ptx.start(),
                        kind="non_library_f16_ptx_compute",
                        snippet=stripped,
                        message=(
                            f"Uncertified non-library PTX f16 compute `{m_ptx.group(0)}`: "
                            "use strictly library BF16/FP8_E4M3/INT8/NVFP4 with FP32 accumulation "
                            "(or annotate with `mesh-dtype-allow: <reason>`)."
                        ),
                    )
                )
                prev_admitted_branch = cur_admitted_branch
                continue

        # 2. IR TensorAtom.FP16 usage (Python & headers)
        m_ta = _TENSOR_ATOM_FP16_RE.search(norm_code)
        if m_ta and not _is_admitted_f16_line(
            raw_line, norm_code, filename, is_python=is_python, is_ptx_compute=False
        ):
            findings.append(
                DtypeLintFinding(
                    filename=filename,
                    line=lineno,
                    col=m_ta.start(),
                    kind="non_library_f16_ir_atom",
                    snippet=stripped,
                    message=(
                        "Uncertified non-library `TensorAtom.FP16` compute atom: "
                        "use library `BF16` / `FP8_E4M3` / `INT8_SYM` / `NVFP4_E2M1` + `FP32` accum."
                    ),
                )
            )
            prev_admitted_branch = cur_admitted_branch
            continue

        if not strict:
            prev_admitted_branch = cur_admitted_branch
            continue

        # 3. Native C/CUDA/Metal __half / __half2 / half2 compute paths
        if not is_python:
            m_half = _NATIVE_HALF_RE.search(code_part)
            if m_half and not (
                prev_admitted_branch
                or _is_admitted_f16_line(
                    raw_line, code_part, filename, is_python=False, is_ptx_compute=False
                )
            ):
                findings.append(
                    DtypeLintFinding(
                        filename=filename,
                        line=lineno,
                        col=m_half.start(),
                        kind="non_library_f16_native_compute",
                        snippet=stripped,
                        message=(
                            f"Uncertified native f16 compute token `{m_half.group(0)}`: "
                            "FP16 is restricted to admitted scale/ABI trailers or Apple MPP_F16 NAX "
                            "unpack targets (annotate exceptions with `// mesh-dtype-allow: <reason>`)."
                        ),
                    )
                )
        else:
            # 4. Python torch.float16 / torch.half compute paths
            m_tf16 = _TORCH_FP16_RE.search(norm_code)
            if m_tf16 and not (
                prev_admitted_branch
                or _is_admitted_f16_line(
                    raw_line, norm_code, filename, is_python=True, is_ptx_compute=False
                )
            ):
                findings.append(
                    DtypeLintFinding(
                        filename=filename,
                        line=lineno,
                        col=m_tf16.start(),
                        kind="non_library_f16_python_compute",
                        snippet=stripped,
                        message=(
                            f"Uncertified `{m_tf16.group(0)}` compute path in Python/IR: "
                            "use library BF16/FP8/FP32 or annotate admitted ABI/scale-trailer usage "
                            "with `# mesh-dtype-allow: <reason>`."
                        ),
                    )
                )
        prev_admitted_branch = cur_admitted_branch

    return findings


def lint_native_and_ir_dtypes(
    paths: Iterable[str | Path],
    *,
    strict: bool = True,
    fail_on_findings: bool = False,
) -> list[DtypeLintFinding]:
    """Scan `.cu`, `.cuh`, `.h`, `.mm`, `.metal`, and `.py` files (including `mesh_compiler/`)
    for uncertified non-library `f16` compute bypasses while admitting ABI/scale-trailer
    and Apple `MPP_F16` NAX unpack exceptions.
    """
    out: list[DtypeLintFinding] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            files = [p] if p.suffix.lower() in _NATIVE_AND_IR_EXTENSIONS else []
        elif p.is_dir():
            files = sorted(
                fp
                for fp in p.rglob("*")
                if fp.is_file() and fp.suffix.lower() in _NATIVE_AND_IR_EXTENSIONS
            )
        else:
            files = []
        for fp in files:
            try:
                src = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            out.extend(lint_native_or_ir_source(src, str(fp), strict=strict))

    out.sort(key=lambda f: (f.filename, f.line, f.col))
    if fail_on_findings and out:
        raise DtypeLintError(
            f"Found {len(out)} uncertified non-library f16 compute violation(s)",
            out,
        )
    return out


def lint_fx_manual_dtype_casts(
    exported_program: Any,
    *,
    emit_warning: bool = True,
    strict: bool = False,
) -> int:
    """Detect interior floating-point-to-floating-point casts in an exported FX graph.

    Emits a single non-blocking `MeshCompilerDtypeWarning` reminding callers that
    `mesh_compiler` solves storage/execution dtypes jointly from distortion & roofline
    constraints and may elide or override manual Python dtype casts during lowering.
    """
    if os.environ.get("MESH_NO_DTYPE_LINT", "0") == "1" and not strict:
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

    if interior_float_casts > 0:
        msg = (
            f"[mesh_compiler] Detected {interior_float_casts} interior float dtype cast(s) in FX graph. "
            "Do not hand-tune dtype casts in Python when targeting mesh_compiler: the closed-form "
            "distortion/roofline solver (`select_as5_codec` / `solve_as5_block_split`) owns storage "
            "and native execution codomains and may elide or override manual Python dtype casts. "
            "Declare `min_snr_db` / `max_kl` / `WorkloadContract` instead "
            "(silence with MESH_NO_DTYPE_LINT=1)."
        )
        if strict:
            raise DtypeLintError(msg)
        if emit_warning:
            warnings.warn(msg, MeshCompilerDtypeWarning, stacklevel=3)
    return interior_float_casts


_NAIVE_COMPILER_DTYPE_ATTRS = frozenset(
    {
        "bfloat16",
        "float16",
        "half",
        "float32",
        "float",
        "float64",
        "double",
    }
)

_TENSOR_ALLOC_FUNCS = frozenset(
    {
        "empty",
        "empty_like",
        "empty_strided",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "full",
        "full_like",
        "randn",
        "randn_like",
        "rand",
        "rand_like",
        "tensor",
        "as_tensor",
        "arange",
        "linspace",
        "new_empty",
        "new_zeros",
        "new_ones",
        "new_full",
    }
)

# Single canonical type-authority boundary files permitted to reference naive PyTorch float dtypes.
_TYPE_AUTHORITY_EXEMPT_FILES = frozenset(
    {
        "multi_dtype_guard.py",
        "codec_registry.py",
        "dtype_lint.py",
    }
)


def _naive_torch_dtype_in_expr(expr: ast.AST) -> str | None:
    if isinstance(expr, ast.Attribute) and expr.attr in _NAIVE_COMPILER_DTYPE_ATTRS:
        if isinstance(expr.value, ast.Name) and expr.value.id in ("torch", "t"):
            return f"{expr.value.id}.{expr.attr}"
    return None


def forbid_compiler_bf16_declarations(
    source: str,
    filename: str = "<string>",
) -> list[DtypeLintFinding]:
    """AST rule forbidding inlined ``torch.bfloat16``/``float16``/``float32``/``float64``
    tensor allocations and casts inside compiler lowering/emitter files outside the single
    type-authority boundary.
    """
    if Path(filename).name in _TYPE_AUTHORITY_EXEMPT_FILES:
        return []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return []

    lines = source.splitlines()

    def _snip(lineno: int) -> str:
        if 1 <= lineno <= len(lines):
            return lines[lineno - 1].strip()
        return ""

    findings: list[DtypeLintFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        # 1. Method casts: x.bfloat16(), x.half(), x.float(), x.double(), x.to(torch.bfloat16)
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in _CAST_METHODS and not node.args and not node.keywords:
                findings.append(
                    DtypeLintFinding(
                        filename=filename,
                        line=node.lineno,
                        col=node.col_offset,
                        kind="forbid_compiler_bf16_declarations",
                        snippet=_snip(node.lineno),
                        message=(
                            f"Forbidden inlined `.{attr}()` cast in compiler lowering/emitter code: "
                            "all tensor dtypes must flow from the single multi-dtype-per-tensor "
                            "type authority (`multi_dtype_guard` / `codec_algebra` / `codec_optimizer`)."
                        ),
                    )
                )
                continue

            if attr in ("to", "type"):
                dt_hit: str | None = None
                for arg in node.args:
                    dt_hit = _naive_torch_dtype_in_expr(arg)
                    if dt_hit:
                        break
                if dt_hit is None:
                    for kw in node.keywords:
                        if kw.arg == "dtype":
                            dt_hit = _naive_torch_dtype_in_expr(kw.value)
                            if dt_hit:
                                break
                if dt_hit is not None:
                    findings.append(
                        DtypeLintFinding(
                            filename=filename,
                            line=node.lineno,
                            col=node.col_offset,
                            kind="forbid_compiler_bf16_declarations",
                            snippet=_snip(node.lineno),
                            message=(
                                f"Forbidden inlined `.{attr}({dt_hit})` in compiler lowering/emitter code: "
                                "dense naive PyTorch float tensors are forbidden; emit certified "
                                "multi-dtype-per-tensor packed buffers (`uint8`/`uint32` + scales)."
                            ),
                        )
                    )
                    continue

            # 2. Tensor allocations: torch.empty/zeros/ones/full/randn/tensor(..., dtype=torch.bfloat16|float16|float32)
            if attr in _TENSOR_ALLOC_FUNCS:
                dt_hit = None
                for kw in node.keywords:
                    if kw.arg == "dtype":
                        dt_hit = _naive_torch_dtype_in_expr(kw.value)
                        if dt_hit:
                            break
                if dt_hit is None:
                    for arg in node.args:
                        dt_hit = _naive_torch_dtype_in_expr(arg)
                        if dt_hit:
                            break
                if dt_hit is not None:
                    findings.append(
                        DtypeLintFinding(
                            filename=filename,
                            line=node.lineno,
                            col=node.col_offset,
                            kind="forbid_compiler_bf16_declarations",
                            snippet=_snip(node.lineno),
                            message=(
                                f"Forbidden naive float tensor allocation `{attr}(..., dtype={dt_hit})` "
                                "inside compiler lowering/emitter code: allocate packed multi-dtype "
                                "buffers via `MultiDtypePackedBuffer` instead."
                            ),
                        )
                    )
                    continue

        # 3. Any other call passing an explicit `dtype=torch.bfloat16/float16/float32/float64` kwarg
        for kw in node.keywords:
            if kw.arg == "dtype":
                dt_hit = _naive_torch_dtype_in_expr(kw.value)
                if dt_hit is not None:
                    findings.append(
                        DtypeLintFinding(
                            filename=filename,
                            line=kw.lineno,
                            col=kw.col_offset,
                            kind="forbid_compiler_bf16_declarations",
                            snippet=_snip(kw.lineno),
                            message=(
                                f"Forbidden inlined `dtype={dt_hit}` declaration in compiler lowering/emitter code: "
                                "consolidate all dtype authority in `multi_dtype_guard` / `codec_algebra`."
                            ),
                        )
                    )
                    break

    findings.sort(key=lambda f: (f.line, f.col))
    return findings


def lint_compiler_no_naive_dtypes(
    paths: str | Path | Iterable[str | Path],
    *,
    fail_on_findings: bool = False,
) -> list[DtypeLintFinding]:
    """Lint compiler lowering/emitter Python files for forbidden inlined naive PyTorch float declarations."""
    path_list = [paths] if isinstance(paths, (str, Path)) else list(paths)
    out: list[DtypeLintFinding] = []
    for raw in path_list:
        p = Path(raw)
        if p.is_file():
            files = [p] if p.suffix.lower() == ".py" else []
        elif p.is_dir():
            files = sorted(fp for fp in p.rglob("*.py") if fp.is_file())
        else:
            files = []
        for fp in files:
            try:
                src = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            out.extend(forbid_compiler_bf16_declarations(src, str(fp)))

    out.sort(key=lambda f: (f.filename, f.line, f.col))
    if fail_on_findings and out:
        raise DtypeLintError(
            f"Found {len(out)} forbidden naive PyTorch dtype declaration(s) in compiler code",
            out,
        )
    return out


def _main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Lint Python/IR and native files for hand-tuned, non-library f16, or naive compiler dtype declarations."
    )
    ap.add_argument("paths", nargs="+", help="Files or directories to lint.")
    ap.add_argument(
        "--include-internal",
        action="store_true",
        help="Also lint files inside mesh_compiler/ itself.",
    )
    ap.add_argument(
        "--native",
        action="store_true",
        help="Run native + IR non-library f16 linter across .cu/.cuh/.h/.mm/.metal/.py files.",
    )
    ap.add_argument(
        "--no-naive-dtypes",
        action="store_true",
        help="Forbid inlined torch.bfloat16/float16/float32 tensor allocations and casts in compiler code.",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any findings are reported.",
    )
    args = ap.parse_args(argv)
    if args.no_naive_dtypes:
        findings = lint_compiler_no_naive_dtypes(args.paths)
    elif args.native:
        findings = lint_native_and_ir_dtypes(args.paths, strict=True)
    else:
        findings = lint_paths(
            args.paths, include_internal=args.include_internal, strict=args.strict
        )
    for f in findings:
        print(f"{f.filename}:{f.line}:{f.col}: [{f.kind}] {f.message}")
        if f.snippet:
            print(f"    {f.snippet}")
    if not findings:
        print("mesh_compiler.dtype_lint: OK (0 dtype violations found)")
    return 1 if (args.strict and findings) else 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
