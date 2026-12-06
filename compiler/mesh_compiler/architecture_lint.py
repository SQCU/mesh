# SPDX-License-Identifier: Apache-2.0
"""Architectural Regression Linter for ``mesh_compiler`` and ``rdma/``.

Pure-Python stdlib static & dispatch-closure verifier (zero ``numpy``, zero
``torch``, zero ``subprocess``) enforcing 20 architectural invariants split
into two tiers:

- **Tier 1 (``hard_zero``)**: zero-tolerance architectural invariants
  (no ``numpy`` imports, no raw ``SasserProgram`` cubins outside
  ``sm120_vreg_ir.py``, single FX lifter, no hardcoded SKU/bandwidth magic
  outside ``hardware_model.py``, no hardcoded SM-count magic outside
  ``hardware_model.py``, no ``/tmp`` paths, C/Python ``MG_OP_*`` ABI
  parity, hardware-free core IR modules, closed ``LoweringISA`` dispatch,
  zero direct emitter bypasses, zero manual ``CodecExpr`` unwrap loops,
  no opt-in solver shadow flags, zero SM120 eager PyTorch compute
  fallbacks, no silent broad ``except`` handlers in pure solver and
  transducer core modules, zero duplicate top-level public class names,
  dtype hygiene in pure solver and transducer core modules, zero backend
  imports in core IR modules, no hidden policy ``os.environ`` overrides,
  and zero retired legacy modules).
- **Tier 2 (``ratchet``)**: monotonic shrinking per-file ceilings (monolith
  LoC caps).

Run standalone from the repository root::

    PYTHONPATH=compiler python -m mesh_compiler.architecture_lint
    PYTHONPATH=compiler python -m mesh_compiler.architecture_lint --json
    PYTHONPATH=compiler python -m mesh_compiler.architecture_lint --strict-ratchets
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from .dtype_lint import lint_native_or_ir_source, lint_python_source

# ============================================================================
# Public Constants, Allowlists, and Ratchet Baselines
# ============================================================================

TIER_HARD_ZERO: str = "hard_zero"
TIER_RATCHET: str = "ratchet"

CORE_HW_FREE_MODULES: frozenset[str] = frozenset(
    {
        "abi_schema.py",
        "architecture_lint.py",
        "basis_gauge_types.py",
        "codec_algebra.py",
        "codec_micro_ir.py",
        "codec_registry.py",
        "contract_ir.py",
        "graph_lowering_dp.py",
        "hardware_model.py",
        "numerics_ir.py",
        "tile_graph_ad.py",
        "tile_monoid_ir.py",
        "vreg_verifier.py",
        "wave_arena_ir.py",
    }
)

RAW_SASSER_ALLOWLIST: frozenset[str] = frozenset({"sm120_vreg_ir.py"})

SINGLE_FX_LIFTER_ALLOWLIST: frozenset[str] = frozenset({"fx_lower.py"})

SKU_MAGIC_ALLOWLIST: frozenset[str] = frozenset(
    {"hardware_model.py", "ir_oracle.py", "architecture_lint.py"}
)

SKU_MAGIC_FLOATS: frozenset[float] = frozenset({1792.0, 546.0})

SKU_MAGIC_COMPARE_STRINGS: frozenset[str] = frozenset(
    {"rtx_5090", "sm120_rtx5090"}
)

SM_COUNT_MAGIC_INTS: frozenset[int] = frozenset({170, 340})

SM_COUNT_MAGIC_ALLOWLIST: frozenset[str] = frozenset(
    {"hardware_model.py", "ir_oracle.py", "architecture_lint.py"}
)

SOLVER_CORE_NO_SILENT_EXCEPT_MODULES: tuple[str, ...] = (
    "tile_monoid_ir.py",
    "graph_lowering_dp.py",
    "wave_arena_ir.py",
    "solver_dispatch.py",
    "metal_solved_exec.py",
    "tile_graph_ad.py",
    "bisim_rewrites.py",
    "fx_lower.py",
    "codec_algebra.py",
    "contract_ir.py",
    "hardware_model.py",
    "air_target.py",
    "artifact_cache.py",
    "metal_ffi.py",
    "sm120_nvrtc_runtime.py",
    "agcache_compiled.py",
)

RETIRED_LEGACY_MODULES: tuple[str, ...] = (
    "sm120_pareto_registry.py",
    "metal_cross_pollinate.py",
    "sm120_draft_backend.py",
)

BROAD_EXCEPTION_NAMES: frozenset[str] = frozenset({"Exception", "BaseException"})

TMP_PATH_ALLOWLIST: frozenset[str] = frozenset(
    {"eager_guard.py", "no_numpy_guard.py", "architecture_lint.py"}
)

MG_OP_DEF_ALLOWLIST: frozenset[str] = frozenset(
    {"numerics_ir.py", "abi_schema.py"}
)

RDMA_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".mm", ".metal"}
)

CSRC_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh", ".mm", ".metal", ".py"}
)

BACKEND_MODULE_PREFIXES: tuple[str, ...] = (
    "sm120_",
    "air_",
    "metal_",
    "fx_cuda",
    "cuda_",
)
BACKEND_MODULE_EXACT: frozenset[str] = frozenset({"fx_metal"})

DIRECT_EMITTER_FUNCTIONS: frozenset[str] = frozenset(
    {
        "lower_tc_gemm_to_sm120_cuda",
        "lower_tc_splitk_gemm_to_sm120_cuda",
        "lower_tc_fa_to_sm120_cuda",
        "lower_tile_monoid_to_sm120_cuda",
        "lower_chunked_affine_scan_to_sm120_cuda",
        "compile_tile_monoid_to_air_metallib",
        "compile_split_reduction_air_metallib",
        "compile_chunked_affine_scan_air_metallib",
    }
)

DIRECT_EMITTER_ALLOWLIST: frozenset[str] = frozenset(
    {
        "solver_dispatch.py",
        "sm120_tc_jit.py",
        "sm120_jit_codegen.py",
        "tile_air_lowering.py",
        "ir_oracle.py",
    }
)

EAGER_TORCH_COMPUTE_OPS: frozenset[str] = frozenset(
    {
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "einsum",
        "linear",
        "scaled_dot_product_attention",
        "gelu",
        "silu",
        "softmax",
        "layer_norm",
        "rms_norm",
        "conv1d",
        "conv2d",
    }
)

CODEC_UNWRAP_ALLOWLIST: frozenset[str] = frozenset(
    {"codec_algebra.py", "codec_micro_ir.py", "codec_optimizer.py"}
)

FORBIDDEN_OPT_IN_SOLVER_FLAGS: frozenset[str] = frozenset(
    {
        "use_solved_tile_graph",
        "use_solver_dispatch",
        "enable_graph_lowering_dp",
    }
)

OPT_IN_SOLVER_FLAG_ALLOWLIST: frozenset[str] = frozenset(
    {"architecture_lint.py", "ir_oracle.py"}
)

ALLOWED_LOCATOR_ENV_VARS: frozenset[str] = frozenset(
    {
        "DEVELOPER_DIR",
        "MESH_AIR_DEVELOPER_DIR",
        "MESH_GRAPH_LIB",
        "MESH_GROUP",
        "MESH_PROGRAM",
        "INKLING2_SPEC_LIB",
        "SM120_EP_IPC_LIB",
        "SM120_FA4_OPS_LIB",
        "SM120_CONTRACT_OPS_LIB",
        "SM120_DRAFT_KERNELS_LIB",
        "SM120_CUDART_LIB",
        "SM120_CUDA_LIB",
        "SM120_NVRTC_LIB",
        "TMPDIR",
        "HOME",
        "PATH",
        "CUDA_VISIBLE_DEVICES",
        "METAL_DEVICE_WRAPPER_TYPE",
    }
)

POLICY_ENV_VAR_EXCLUDED_MODULES: frozenset[str] = frozenset({"fx_metal.py"})

# Tier 2 monotonic ratchet ceilings (filename -> max allowed LoC; unlisted = default cap).
MONOLITH_LOC_DEFAULT_CEILING: int = 3500
MONOLITH_LOC_SLACK_MARGIN: int = 300
MONOLITH_LOC_BASELINES: dict[str, int] = {
    "fx_metal.py": 10100,
    "air_emitter.py": 9500,
    "numerics_ir.py": 7700,
    "inkling2_draft.py": 7700,
    "tile_air_lowering.py": 4900,
    "codec_micro_ir.py": 4700,
    "tile_monoid_ir.py": 4400,
    "sm120_vreg_ir.py": 4200,
    "sm120_ep_ipc.py": 4200,
    "sm120_runtime.py": 4100,
    "sm120_tc_jit.py": 4100,
    "sm120_backend.py": 4000,
}

# ============================================================================
# Report Dataclasses
# ============================================================================


@dataclass(frozen=True)
class LintViolation:
    """Single architectural lint violation at a specific file and line."""

    rule: str
    tier: str
    path: str
    lineno: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "tier": self.tier,
            "path": self.path,
            "lineno": self.lineno,
            "message": self.message,
        }


@dataclass(frozen=True)
class RuleReport:
    """Per-rule execution result with violations and optional ratchet slack."""

    rule: str
    tier: str
    ok: bool
    checked: int
    violations: tuple[LintViolation, ...]
    ratchet_slack: tuple[str, ...] = ()
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "tier": self.tier,
            "ok": self.ok,
            "checked": self.checked,
            "violations": [v.to_dict() for v in self.violations],
            "ratchet_slack": list(self.ratchet_slack),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ArchitectureLintReport:
    """Aggregate report across all 20 architectural regression gates."""

    ok: bool
    rules: tuple[RuleReport, ...]
    elapsed_ms: float

    @property
    def violation_count(self) -> int:
        return sum(len(r.violations) for r in self.rules)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.rules if r.ok)

    @property
    def failed_rules(self) -> tuple[RuleReport, ...]:
        return tuple(r for r in self.rules if not r.ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "passed": self.passed_count,
            "total_rules": len(self.rules),
            "violation_count": self.violation_count,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "rules": [r.to_dict() for r in self.rules],
        }

    def format_table(self) -> str:
        """Render a concise human-readable rule-by-rule summary table."""
        lines: list[str] = [
            (
                f"Architecture Lint: "
                f"{'PASS' if self.ok else 'FAIL'} "
                f"({self.passed_count}/{len(self.rules)} rules passed, "
                f"{self.violation_count} violations, {self.elapsed_ms:.1f} ms)"
            ),
            "",
            f"{'Rule':<40} {'Tier':<10} {'Status':<6} {'Checked':>7} {'Viol':>5}  Detail",
            "-" * 96,
        ]
        for rep in self.rules:
            status = "PASS" if rep.ok else "FAIL"
            lines.append(
                f"{rep.rule:<40} {rep.tier:<10} {status:<6} "
                f"{rep.checked:>7} {len(rep.violations):>5}  {rep.detail}"
            )
            for v in rep.violations:
                loc = f"{v.path}:{v.lineno}" if v.lineno > 0 else v.path
                lines.append(f"    [!] {loc} — {v.message}")
            for slack in rep.ratchet_slack:
                lines.append(f"    [~] slack: {slack}")
        return "\n".join(lines)


# ============================================================================
# Lazy-AST Module Cache & Low-Level Scanning Helpers
# ============================================================================


class _ModuleEntry:
    """Cached source text and on-demand AST for a single Python module."""

    __slots__ = ("path", "rel_path", "name", "source", "_tree", "_docstring_ids")

    def __init__(self, path: Path, repo_root: Path) -> None:
        self.path: Path = path
        self.rel_path: str = _rel_posix(path, repo_root)
        self.name: str = path.name
        self.source: str = path.read_text(encoding="utf-8")
        self._tree: ast.Module | None = None
        self._docstring_ids: frozenset[int] | None = None

    @property
    def line_count(self) -> int:
        if not self.source:
            return 0
        return self.source.count("\n") + (0 if self.source.endswith("\n") else 1)

    @property
    def tree(self) -> ast.Module:
        if self._tree is None:
            self._tree = ast.parse(self.source, filename=self.rel_path)
        return self._tree

    @property
    def docstring_node_ids(self) -> frozenset[int]:
        if self._docstring_ids is None:
            ids: set[int] = set()
            for node in ast.walk(self.tree):
                if isinstance(
                    node,
                    (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                ):
                    if node.body and isinstance(node.body[0], ast.Expr):
                        val = node.body[0].value
                        if isinstance(val, ast.Constant) and isinstance(val.value, str):
                            ids.add(id(val))
            self._docstring_ids = frozenset(ids)
        return self._docstring_ids


def _rel_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def default_repo_root() -> Path:
    """Resolve the repository root containing ``compiler/`` and ``rdma/``."""
    return Path(__file__).resolve().parents[2]


def _load_python_modules(repo_root: Path) -> list[_ModuleEntry]:
    mc_dir = repo_root / "compiler" / "mesh_compiler"
    if not mc_dir.is_dir():
        return []
    return [_ModuleEntry(p, repo_root) for p in sorted(mc_dir.glob("*.py"))]


_C_COMMENT_RE: re.Pattern[str] = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_C_STRING_RE: re.Pattern[str] = re.compile(r'"(?:[^"\\]|\\.)*"')
_MG_OP_C_RE: re.Pattern[str] = re.compile(r"\b(MG_OP_[A-Z0-9_]+)\s*=\s*(\d+)\b")
_NUMPY_IMPORT_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"(?:^|[;\s])(?:from\s+numpy\b|import\s+(?:\\\s*\n\s*|[^\n#])*\bnumpy\b)",
    re.MULTILINE,
)
_SASSER_CALL_PREFILTER_RE: re.Pattern[str] = re.compile(r"\bSasserProgram\s*\(")
_FX_LIFTER_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"\bnode\.op\s*==\s*[\"']call_function[\"']|"
    r"[\"']call_function[\"']\s*==\s*node\.op\b"
)
_SKU_MAGIC_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"(?:\b1792\.0\b|\b546\.0\b|"
    r"\bsku_id\s*(?:==|\bin\b)|(?:==|\bin\b)\s*[\w.]*sku_id\b|"
    r"(?:==|!=)\s*[\"'](?:rtx_5090|sm120_rtx5090)[\"']|"
    r"[\"'](?:rtx_5090|sm120_rtx5090)[\"']\s*(?:==|!=))"
)
_SM_COUNT_MAGIC_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"(?<![0-9a-fA-FxX_])(?:170|340)(?![0-9a-fA-F_])"
)
_TOP_LEVEL_MG_OP_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"^(?:MG_OP_|SM120_GRAPH_OP_)[A-Z0-9_]*\s*(?::[^=\n]+)?=\s*[+-]?\d+",
    re.MULTILINE,
)
_CORE_TORCH_SUBPROC_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"(?:\b(?:import|from)\s+(?:\\\s*\n\s*|[^\n#])*\b(?:torch|subprocess)\b|"
    r"\bsubprocess\.|\b(?:__import__|import_module)\s*\()"
)
_BACKEND_IMPORT_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"\b(?:import|from)\s+(?:[^\n#]*\([^)]*\)|[^\n#]*)"
    r"(?:sm120_|air_|metal_|fx_metal|fx_cuda|cuda_)",
    re.DOTALL,
)
_DIRECT_EMITTER_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"\b(?:" + "|".join(sorted(DIRECT_EMITTER_FUNCTIONS)) + r")\s*\("
)
_EAGER_TORCH_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"\.(?:" + "|".join(sorted(EAGER_TORCH_COMPUTE_OPS)) + r")\s*\("
)
_CODEC_UNWRAP_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"\bwhile\b[^\n]*\bisinstance\s*\("
)
_ENV_VAR_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"\b(?:environ|getenv)\b"
)


def _strip_c_comments_preserve_lines(text: str) -> str:
    def _blank(match: re.Match[str]) -> str:
        s = match.group(0)
        return "\n" * s.count("\n")

    return _C_COMMENT_RE.sub(_blank, text)


def _dotted_chain(node: ast.expr) -> str | None:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return ".".join(parts)
    return None


def _is_raw_int_literal(node: ast.expr | None) -> int | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        val = node.operand.value
        return -val if isinstance(node.op, ast.USub) else val
    return None


def _is_backend_module(mod_name: str) -> bool:
    for seg in mod_name.split("."):
        if not seg:
            continue
        if seg in BACKEND_MODULE_EXACT or seg.startswith(BACKEND_MODULE_PREFIXES):
            return True
    return False


def _has_tmp_segment(literal: str) -> bool:
    return literal == "/tmp" or literal.startswith("/tmp/") or "/tmp/" in literal


def _collect_type_names(node: ast.expr) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


# ============================================================================
# Tier 1 — Hard-Zero Gates (Rules 1-19)
# ============================================================================


def _check_zero_numpy_imports(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule = "zero_numpy_imports"
    violations: list[LintViolation] = []
    for mod in modules:
        if "numpy" not in mod.source:
            continue
        if _NUMPY_IMPORT_PREFILTER_RE.search(mod.source) is None:
            continue
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "numpy" or alias.name.startswith("numpy."):
                        violations.append(
                            LintViolation(
                                rule=rule,
                                tier=TIER_HARD_ZERO,
                                path=mod.rel_path,
                                lineno=node.lineno,
                                message=f"forbidden import '{alias.name}'",
                            )
                        )
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                if node.module and (
                    node.module == "numpy" or node.module.startswith("numpy.")
                ):
                    violations.append(
                        LintViolation(
                            rule=rule,
                            tier=TIER_HARD_ZERO,
                            path=mod.rel_path,
                            lineno=node.lineno,
                            message=f"forbidden 'from {node.module} import ...'",
                        )
                    )
    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=len(modules),
        violations=tuple(violations),
        detail="0 numpy imports across compiler/mesh_compiler/*.py",
    )


def _check_zero_raw_sasser_cubins(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule = "zero_raw_sasser_cubins"
    violations: list[LintViolation] = []
    checked = 0
    for mod in modules:
        if mod.name in RAW_SASSER_ALLOWLIST:
            continue
        checked += 1
        if "SasserProgram" not in mod.source:
            continue
        if _SASSER_CALL_PREFILTER_RE.search(mod.source) is None:
            continue
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Call):
                fn = node.func
                callee: str | None = None
                if isinstance(fn, ast.Name):
                    callee = fn.id
                elif isinstance(fn, ast.Attribute):
                    callee = fn.attr
                if callee == "SasserProgram":
                    violations.append(
                        LintViolation(
                            rule=rule,
                            tier=TIER_HARD_ZERO,
                            path=mod.rel_path,
                            lineno=node.lineno,
                            message=(
                                "direct SasserProgram(...) call outside "
                                "sm120_vreg_ir.py; migrate to VRegProgram"
                            ),
                        )
                    )
    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail="0 raw SasserProgram(...) calls outside sm120_vreg_ir.py",
    )


def _is_node_op_attr(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "node"
        and expr.attr == "op"
    )


def _check_single_fx_lifter(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule = "single_fx_lifter"
    violations: list[LintViolation] = []
    checked = 0
    for mod in modules:
        if mod.name in SINGLE_FX_LIFTER_ALLOWLIST:
            continue
        checked += 1
        if "call_function" not in mod.source:
            continue
        if _FX_LIFTER_PREFILTER_RE.search(mod.source) is None:
            continue
        for node in ast.walk(mod.tree):
            if not isinstance(node, ast.Compare):
                continue
            if len(node.ops) != 1 or not isinstance(node.ops[0], ast.Eq):
                continue
            if len(node.comparators) != 1:
                continue
            lhs = node.left
            rhs = node.comparators[0]
            matched = (
                _is_node_op_attr(lhs)
                and isinstance(rhs, ast.Constant)
                and rhs.value == "call_function"
            ) or (
                _is_node_op_attr(rhs)
                and isinstance(lhs, ast.Constant)
                and lhs.value == "call_function"
            )
            if matched:
                violations.append(
                    LintViolation(
                        rule=rule,
                        tier=TIER_HARD_ZERO,
                        path=mod.rel_path,
                        lineno=node.lineno,
                        message=(
                            "duplicate FX lifter comparison "
                            "node.op == 'call_function' outside fx_lower.py"
                        ),
                    )
                )
    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail="single FX lifter (node.op == 'call_function' only in fx_lower.py)",
    )


def _is_sku_id_expr(expr: ast.expr) -> bool:
    return (isinstance(expr, ast.Attribute) and expr.attr == "sku_id") or (
        isinstance(expr, ast.Name) and expr.id == "sku_id"
    )


def _check_no_sku_magic(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule = "no_sku_magic_outside_hardware_model"
    violations: list[LintViolation] = []
    checked = 0
    for mod in modules:
        if mod.name in SKU_MAGIC_ALLOWLIST:
            continue
        checked += 1
        src = mod.source
        if (
            "1792.0" not in src
            and "546.0" not in src
            and "sku_id" not in src
            and "rtx_5090" not in src
        ):
            continue
        if _SKU_MAGIC_PREFILTER_RE.search(src) is None:
            continue
        for node in ast.walk(mod.tree):
            if (
                isinstance(node, ast.Constant)
                and type(node.value) is float
                and node.value in SKU_MAGIC_FLOATS
            ):
                violations.append(
                    LintViolation(
                        rule=rule,
                        tier=TIER_HARD_ZERO,
                        path=mod.rel_path,
                        lineno=node.lineno,
                        message=(
                            f"hardcoded SKU peak-BW magic literal {node.value!r} "
                            "outside hardware_model.py"
                        ),
                    )
                )
            elif isinstance(node, ast.Compare):
                operands: list[ast.expr] = [node.left, *node.comparators]
                for idx, op in enumerate(node.ops):
                    lhs = operands[idx]
                    rhs = operands[idx + 1]
                    if isinstance(op, (ast.Eq, ast.In)):
                        if _is_sku_id_expr(lhs) or _is_sku_id_expr(rhs):
                            violations.append(
                                LintViolation(
                                    rule=rule,
                                    tier=TIER_HARD_ZERO,
                                    path=mod.rel_path,
                                    lineno=node.lineno,
                                    message=(
                                        "imperative sku_id equality/membership "
                                        "check outside hardware_model.py"
                                    ),
                                )
                            )
                            break
                    if isinstance(op, (ast.Eq, ast.NotEq)):
                        for side in (lhs, rhs):
                            if (
                                isinstance(side, ast.Constant)
                                and isinstance(side.value, str)
                                and side.value in SKU_MAGIC_COMPARE_STRINGS
                            ):
                                violations.append(
                                    LintViolation(
                                        rule=rule,
                                        tier=TIER_HARD_ZERO,
                                        path=mod.rel_path,
                                        lineno=node.lineno,
                                        message=(
                                            f"hardcoded SKU comparison against "
                                            f"{side.value!r} outside hardware_model.py"
                                        ),
                                    )
                                )
                                break
    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail="0 hardcoded SKU/BW magic checks outside hardware_model.py",
    )


def _extract_decimal_sm_magic_ints(
    expr: ast.expr,
    source: str,
) -> list[tuple[int, int]]:
    if (
        isinstance(expr, ast.Constant)
        and type(expr.value) is int
        and expr.value in SM_COUNT_MAGIC_INTS
    ):
        seg = ast.get_source_segment(source, expr)
        if seg is not None and seg.replace("_", "") not in {"170", "340"}:
            return []
        return [(expr.lineno, expr.value)]
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _extract_decimal_sm_magic_ints(expr.operand, source)
    if isinstance(expr, ast.BinOp) and isinstance(
        expr.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div)
    ):
        return _extract_decimal_sm_magic_ints(
            expr.left, source
        ) + _extract_decimal_sm_magic_ints(expr.right, source)
    return []


def _check_no_sm_count_magic(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule = "no_sm_count_magic_outside_hardware_model"
    violations: list[LintViolation] = []
    checked = 0
    for mod in modules:
        if (
            mod.name in SM_COUNT_MAGIC_ALLOWLIST
            or mod.name.startswith("test_")
            or mod.name.endswith("_test.py")
        ):
            continue
        checked += 1
        src = mod.source
        if "170" not in src and "340" not in src:
            continue
        if _SM_COUNT_MAGIC_PREFILTER_RE.search(src) is None:
            continue
        seen: set[tuple[int, int]] = set()
        file_hits: list[tuple[int, int, str]] = []
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Compare):
                operands: list[ast.expr] = [node.left, *node.comparators]
                for idx, op in enumerate(node.ops):
                    if not isinstance(op, (ast.GtE, ast.LtE, ast.Gt, ast.Lt, ast.Eq)):
                        continue
                    for side in (operands[idx], operands[idx + 1]):
                        for lineno, val in _extract_decimal_sm_magic_ints(side, src):
                            if (lineno, val) not in seen:
                                seen.add((lineno, val))
                                file_hits.append((lineno, val, "numeric comparison"))
            elif isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.FloorDiv, ast.Div)
            ):
                for side in (node.left, node.right):
                    for lineno, val in _extract_decimal_sm_magic_ints(side, src):
                        if (lineno, val) not in seen:
                            seen.add((lineno, val))
                            file_hits.append(
                                (lineno, val, "division/ceiling expression")
                            )
        for lineno, val, ctx in sorted(file_hits):
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=mod.rel_path,
                    lineno=lineno,
                    message=(
                        f"hardcoded RTX 5090 SM-count literal {val} in {ctx} "
                        "outside hardware_model.py"
                    ),
                )
            )
    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail="0 hardcoded RTX 5090 SM-count literals (170/340) outside hardware_model.py",
    )


def _scan_c_file_for_tmp(path: Path, repo_root: Path, rule: str) -> list[LintViolation]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if "/tmp" not in text:
        return []
    cleaned = _strip_c_comments_preserve_lines(text)
    if "/tmp" not in cleaned:
        return []
    violations: list[LintViolation] = []
    rel = _rel_posix(path, repo_root)
    for match in _C_STRING_RE.finditer(cleaned):
        inner = match.group(0)[1:-1]
        if _has_tmp_segment(inner):
            lineno = cleaned.count("\n", 0, match.start()) + 1
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=rel,
                    lineno=lineno,
                    message=f"hardcoded /tmp path literal {match.group(0)}",
                )
            )
    return violations


def _check_no_tmp_paths(
    modules: Sequence[_ModuleEntry],
    repo_root: Path,
) -> RuleReport:
    rule = "no_tmp_paths"
    violations: list[LintViolation] = []
    checked = 0

    for mod in modules:
        if mod.name in TMP_PATH_ALLOWLIST:
            continue
        checked += 1
        if "/tmp" not in mod.source:
            continue
        doc_ids = mod.docstring_node_ids
        for node in ast.walk(mod.tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_ids
                and _has_tmp_segment(node.value)
            ):
                violations.append(
                    LintViolation(
                        rule=rule,
                        tier=TIER_HARD_ZERO,
                        path=mod.rel_path,
                        lineno=node.lineno,
                        message=f"hardcoded /tmp string literal {node.value!r}",
                    )
                )

    csrc_dir = repo_root / "compiler" / "mesh_compiler" / "csrc"
    if csrc_dir.is_dir():
        for p in sorted(csrc_dir.rglob("*")):
            if p.is_file() and p.suffix in CSRC_SOURCE_EXTENSIONS:
                checked += 1
                violations.extend(_scan_c_file_for_tmp(p, repo_root, rule))

    rdma_dir = repo_root / "rdma"
    if rdma_dir.is_dir():
        for p in sorted(rdma_dir.iterdir()):
            if p.is_file() and p.suffix in RDMA_SOURCE_EXTENSIONS:
                checked += 1
                violations.extend(_scan_c_file_for_tmp(p, repo_root, rule))

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail="0 hardcoded /tmp literals across mesh_compiler/, csrc/, and rdma/",
    )


def _extract_top_level_op_ints(
    mod: _ModuleEntry,
    prefixes: tuple[str, ...],
) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    for stmt in mod.tree.body:
        if isinstance(stmt, ast.Assign):
            val = _is_raw_int_literal(stmt.value)
            if val is None:
                continue
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id.startswith(prefixes):
                    out.append((target.id, val, stmt.lineno))
        elif isinstance(stmt, ast.AnnAssign):
            if not isinstance(stmt.target, ast.Name):
                continue
            if not stmt.target.id.startswith(prefixes):
                continue
            val = _is_raw_int_literal(stmt.value)
            if val is not None:
                out.append((stmt.target.id, val, stmt.lineno))
    return out


def _check_mg_op_abi_parity(
    modules: Sequence[_ModuleEntry],
    repo_root: Path,
) -> RuleReport:
    rule = "mg_op_c_python_abi_parity"
    violations: list[LintViolation] = []
    header_path = repo_root / "rdma" / "mesh-graph.h"
    by_name: dict[str, _ModuleEntry] = {m.name: m for m in modules}

    c_ops: dict[str, int] = {}
    if not header_path.is_file():
        violations.append(
            LintViolation(
                rule=rule,
                tier=TIER_HARD_ZERO,
                path="rdma/mesh-graph.h",
                lineno=0,
                message="missing C ABI header rdma/mesh-graph.h",
            )
        )
    else:
        cleaned_h = _strip_c_comments_preserve_lines(
            header_path.read_text(encoding="utf-8", errors="ignore")
        )
        for m in _MG_OP_C_RE.finditer(cleaned_h):
            c_ops[m.group(1)] = int(m.group(2))

    py_ops: dict[str, tuple[int, int]] = {}
    numerics_mod = by_name.get("numerics_ir.py")
    if numerics_mod is None:
        violations.append(
            LintViolation(
                rule=rule,
                tier=TIER_HARD_ZERO,
                path="compiler/mesh_compiler/numerics_ir.py",
                lineno=0,
                message="missing canonical opcode module numerics_ir.py",
            )
        )
    else:
        for op_name, val, lineno in _extract_top_level_op_ints(
            numerics_mod, ("MG_OP_",)
        ):
            py_ops[op_name] = (val, lineno)

    shared = sorted(set(c_ops.keys()) & set(py_ops.keys()))
    for key in shared:
        c_val = c_ops[key]
        py_val, py_line = py_ops[key]
        if c_val != py_val:
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path="compiler/mesh_compiler/numerics_ir.py",
                    lineno=py_line,
                    message=(
                        f"ABI mismatch for {key}: rdma/mesh-graph.h={c_val} "
                        f"vs numerics_ir.py={py_val}"
                    ),
                )
            )

    checked_files = 0
    for mod in modules:
        if mod.name in MG_OP_DEF_ALLOWLIST:
            continue
        checked_files += 1
        if "MG_OP_" not in mod.source and "SM120_GRAPH_OP_" not in mod.source:
            continue
        if _TOP_LEVEL_MG_OP_PREFILTER_RE.search(mod.source) is None:
            continue
        redefs = _extract_top_level_op_ints(
            mod, ("MG_OP_", "SM120_GRAPH_OP_")
        )
        for op_name, val, lineno in redefs:
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=mod.rel_path,
                    lineno=lineno,
                    message=(
                        f"raw top-level ABI opcode literal {op_name} = {val} "
                        "outside numerics_ir.py/abi_schema.py; import canonically"
                    ),
                )
            )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=len(shared) + checked_files,
        violations=tuple(violations),
        detail=(
            f"{len(shared)} shared MG_OP_* keys verified against "
            f"rdma/mesh-graph.h ({len(c_ops)} C / {len(py_ops)} Py)"
        ),
    )


def _check_core_ir_no_torch_or_subprocess(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "core_ir_no_torch_or_subprocess"
    violations: list[LintViolation] = []
    by_name: dict[str, _ModuleEntry] = {m.name: m for m in modules}
    forbidden_roots = frozenset({"torch", "subprocess"})

    for fname in sorted(CORE_HW_FREE_MODULES):
        mod = by_name.get(fname)
        if mod is None:
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=f"compiler/mesh_compiler/{fname}",
                    lineno=0,
                    message="expected CORE_HW_FREE_MODULES file is missing",
                )
            )
            continue
        if "torch" not in mod.source and "subprocess" not in mod.source:
            continue
        if _CORE_TORCH_SUBPROC_PREFILTER_RE.search(mod.source) is None:
            continue
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in forbidden_roots:
                        violations.append(
                            LintViolation(
                                rule=rule,
                                tier=TIER_HARD_ZERO,
                                path=mod.rel_path,
                                lineno=node.lineno,
                                message=(
                                    f"forbidden '{alias.name}' import in "
                                    "hardware-free core IR module"
                                ),
                            )
                        )
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                if node.module:
                    root = node.module.split(".")[0]
                    if root in forbidden_roots:
                        violations.append(
                            LintViolation(
                                rule=rule,
                                tier=TIER_HARD_ZERO,
                                path=mod.rel_path,
                                lineno=node.lineno,
                                message=(
                                    f"forbidden 'from {node.module} import ...' "
                                    "in hardware-free core IR module"
                                ),
                            )
                        )
            elif isinstance(node, ast.Call):
                chain = _dotted_chain(node.func)
                if chain is not None and chain.startswith("subprocess."):
                    violations.append(
                        LintViolation(
                            rule=rule,
                            tier=TIER_HARD_ZERO,
                            path=mod.rel_path,
                            lineno=node.lineno,
                            message=(
                                f"forbidden '{chain}(...)' call in "
                                "hardware-free core IR module"
                            ),
                        )
                    )
                elif chain in {"__import__", "importlib.import_module"} and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        if arg0.value.split(".")[0] in forbidden_roots:
                            violations.append(
                                LintViolation(
                                    rule=rule,
                                    tier=TIER_HARD_ZERO,
                                    path=mod.rel_path,
                                    lineno=node.lineno,
                                    message=(
                                        f"forbidden dynamic import of {arg0.value!r} "
                                        "in hardware-free core IR module"
                                    ),
                                )
                            )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=len(CORE_HW_FREE_MODULES),
        violations=tuple(violations),
        detail=(
            f"0 torch/subprocess imports across {len(CORE_HW_FREE_MODULES)} "
            "hardware-free core IR modules"
        ),
    )


def _check_closed_lowering_isa_dispatch(
    modules: Sequence[_ModuleEntry],
    *,
    check_dispatch_closure: bool,
) -> RuleReport:
    rule = "closed_lowering_isa_dispatch"
    violations: list[LintViolation] = []

    if check_dispatch_closure:
        from .solver_dispatch import EMITTERS
        from .tile_monoid_ir import LoweringISA

        expected = set(LoweringISA)
        emitters_map: Mapping[Any, Any] = EMITTERS
        actual = set(emitters_map.keys())
        for missing_isa in sorted(expected - actual, key=lambda x: x.value):
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path="compiler/mesh_compiler/solver_dispatch.py",
                    lineno=0,
                    message=f"runtime EMITTERS missing {missing_isa!r}",
                )
            )
        for extra_isa in sorted(actual - expected, key=lambda x: str(x)):
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path="compiler/mesh_compiler/solver_dispatch.py",
                    lineno=0,
                    message=f"runtime EMITTERS has unexpected key {extra_isa!r}",
                )
            )
        for isa_key, fn in emitters_map.items():
            if not callable(fn):
                violations.append(
                    LintViolation(
                        rule=rule,
                        tier=TIER_HARD_ZERO,
                        path="compiler/mesh_compiler/solver_dispatch.py",
                        lineno=0,
                        message=f"EMITTERS[{isa_key!r}] is not callable",
                    )
                )
        return RuleReport(
            rule=rule,
            tier=TIER_HARD_ZERO,
            ok=len(violations) == 0,
            checked=len(expected),
            violations=tuple(violations),
            detail=f"{len(expected)}/{len(actual)} LoweringISA emitters closed & callable",
        )

    # Static AST fallback when check_dispatch_closure=False.
    by_name: dict[str, _ModuleEntry] = {m.name: m for m in modules}
    isa_members: set[str] = set()
    tile_mod = by_name.get("tile_monoid_ir.py")
    if tile_mod is not None:
        for stmt in tile_mod.tree.body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == "LoweringISA":
                for body_stmt in stmt.body:
                    if isinstance(body_stmt, ast.Assign):
                        for t in body_stmt.targets:
                            if isinstance(t, ast.Name) and t.id.isupper():
                                isa_members.add(t.id)

    emitter_keys: set[str] = set()
    disp_mod = by_name.get("solver_dispatch.py")
    if disp_mod is not None:
        for stmt in disp_mod.tree.body:
            val_expr: ast.expr | None = None
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "EMITTERS" for t in stmt.targets
            ):
                val_expr = stmt.value
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == "EMITTERS"
            ):
                val_expr = stmt.value
            if isinstance(val_expr, ast.Dict):
                for key_expr in val_expr.keys:
                    if (
                        isinstance(key_expr, ast.Attribute)
                        and isinstance(key_expr.value, ast.Name)
                        and key_expr.value.id == "LoweringISA"
                    ):
                        emitter_keys.add(key_expr.attr)

    for missing in sorted(isa_members - emitter_keys):
        violations.append(
            LintViolation(
                rule=rule,
                tier=TIER_HARD_ZERO,
                path="compiler/mesh_compiler/solver_dispatch.py",
                lineno=0,
                message=f"static EMITTERS missing LoweringISA.{missing}",
            )
        )
    for extra in sorted(emitter_keys - isa_members):
        violations.append(
            LintViolation(
                rule=rule,
                tier=TIER_HARD_ZERO,
                path="compiler/mesh_compiler/solver_dispatch.py",
                lineno=0,
                message=f"static EMITTERS has unknown LoweringISA.{extra}",
            )
        )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=len(isa_members),
        violations=tuple(violations),
        detail=f"{len(isa_members)} LoweringISA entries statically verified",
    )


def _check_zero_direct_emitter_bypasses(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "zero_direct_emitter_bypasses"
    violations: list[LintViolation] = []
    checked = 0

    for mod in modules:
        if mod.name in DIRECT_EMITTER_ALLOWLIST:
            continue
        checked += 1
        if (
            "to_sm120_cuda" not in mod.source
            and "air_metallib" not in mod.source
        ):
            continue
        if _DIRECT_EMITTER_PREFILTER_RE.search(mod.source) is None:
            continue
        file_hits: list[tuple[int, str]] = []
        for node in ast.walk(mod.tree):
            if not isinstance(node, ast.Call):
                continue
            callee: str | None = None
            if isinstance(node.func, ast.Name):
                callee = node.func.id
            elif isinstance(node.func, ast.Attribute):
                callee = node.func.attr
            if callee is not None and callee in DIRECT_EMITTER_FUNCTIONS:
                file_hits.append((node.lineno, callee))
        for lineno, callee in sorted(file_hits):
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=mod.rel_path,
                    lineno=lineno,
                    message=(
                        f"direct emitter bypass '{callee}(...)' outside "
                        "solver_dispatch.py"
                    ),
                )
            )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail="0 direct emitter bypasses outside solver_dispatch.py",
    )


def _check_zero_codec_unwrap_loops(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "zero_codec_unwrap_loops"
    violations: list[LintViolation] = []
    checked = 0
    unwrap_pair = frozenset({"DiagonalGauge", "OrthoWrap"})

    for mod in modules:
        if mod.name in CODEC_UNWRAP_ALLOWLIST:
            continue
        checked += 1
        if (
            "while " not in mod.source
            or "isinstance" not in mod.source
            or "DiagonalGauge" not in mod.source
            or "OrthoWrap" not in mod.source
            or _CODEC_UNWRAP_PREFILTER_RE.search(mod.source) is None
        ):
            continue
        hit_lines: list[int] = []
        for node in ast.walk(mod.tree):
            if not isinstance(node, ast.While):
                continue
            for sub in ast.walk(node.test):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "isinstance"
                    and len(sub.args) >= 2
                ):
                    if unwrap_pair <= _collect_type_names(sub.args[1]):
                        hit_lines.append(node.lineno)
                        break
        for lineno in sorted(hit_lines):
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=mod.rel_path,
                    lineno=lineno,
                    message=(
                        "manual while isinstance(..., (DiagonalGauge, OrthoWrap)) "
                        "unwrap loop outside codec core"
                    ),
                )
            )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail="0 manual DiagonalGauge/OrthoWrap unwrap loops outside codec core",
    )


def _check_no_opt_in_solver_flags(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "no_opt_in_solver_flags"
    violations: list[LintViolation] = []
    checked = 0

    for mod in modules:
        if mod.name in OPT_IN_SOLVER_FLAG_ALLOWLIST:
            continue
        checked += 1
        if not any(flag in mod.source for flag in FORBIDDEN_OPT_IN_SOLVER_FLAGS):
            continue
        doc_ids = mod.docstring_node_ids
        seen: set[tuple[int, str]] = set()
        file_hits: list[tuple[int, str, str]] = []
        for node in ast.walk(mod.tree):
            flag_name: str | None = None
            kind: str = ""
            lineno: int = 0
            if isinstance(node, ast.arg) and node.arg in FORBIDDEN_OPT_IN_SOLVER_FLAGS:
                flag_name = node.arg
                kind = "parameter"
                lineno = node.lineno
            elif (
                isinstance(node, ast.keyword)
                and node.arg is not None
                and node.arg in FORBIDDEN_OPT_IN_SOLVER_FLAGS
            ):
                flag_name = node.arg
                kind = "keyword argument"
                lineno = node.lineno
            elif (
                isinstance(node, ast.Attribute)
                and node.attr in FORBIDDEN_OPT_IN_SOLVER_FLAGS
            ):
                flag_name = node.attr
                kind = "attribute"
                lineno = node.lineno
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_OPT_IN_SOLVER_FLAGS:
                flag_name = node.id
                kind = "identifier"
                lineno = node.lineno
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_ids
                and node.value in FORBIDDEN_OPT_IN_SOLVER_FLAGS
            ):
                flag_name = node.value
                kind = "string flag"
                lineno = node.lineno
            if flag_name is not None and (lineno, flag_name) not in seen:
                seen.add((lineno, flag_name))
                file_hits.append((lineno, flag_name, kind))
        for lineno, flag_name, kind in sorted(file_hits):
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=mod.rel_path,
                    lineno=lineno,
                    message=(
                        f"forbidden opt-in solver shadow flag {kind} {flag_name!r}; "
                        "SolvedTileGraph and solver_dispatch must be unconditional"
                    ),
                )
            )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail=(
            "0 opt-in solver shadow flags "
            f"({', '.join(sorted(FORBIDDEN_OPT_IN_SOLVER_FLAGS))})"
        ),
    )


def _broad_except_label(exc_type: ast.expr | None) -> str | None:
    if exc_type is None:
        return "bare except:"
    if isinstance(exc_type, ast.Name) and exc_type.id in BROAD_EXCEPTION_NAMES:
        return f"except {exc_type.id}"
    if isinstance(exc_type, ast.Attribute) and exc_type.attr in BROAD_EXCEPTION_NAMES:
        return f"except {exc_type.attr}"
    if isinstance(exc_type, ast.Tuple):
        for elt in exc_type.elts:
            label = _broad_except_label(elt)
            if label is not None:
                return label
    return None


def _analyze_stmt_flow(stmt: ast.stmt, loop_depth: int) -> tuple[bool, bool]:
    """Return ``(can_fallthrough, can_escape_without_raise)`` for ``stmt``."""
    if isinstance(stmt, ast.Raise):
        return (False, False)
    if isinstance(stmt, ast.Return):
        return (False, True)
    if isinstance(stmt, (ast.Break, ast.Continue)):
        return (False, loop_depth == 0)
    if isinstance(stmt, ast.If):
        then_ft, then_esc = _analyze_block_flow(stmt.body, loop_depth)
        else_ft, else_esc = (
            _analyze_block_flow(stmt.orelse, loop_depth)
            if stmt.orelse
            else (True, False)
        )
        return (then_ft or else_ft, then_esc or else_esc)
    if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
        _, body_esc = _analyze_block_flow(stmt.body, loop_depth + 1)
        _, else_esc = _analyze_block_flow(stmt.orelse, loop_depth)
        return (True, body_esc or else_esc)
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return _analyze_block_flow(stmt.body, loop_depth)
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        try_ft, try_esc = _analyze_block_flow(stmt.body, loop_depth)
        if stmt.orelse:
            else_ft, else_esc = _analyze_block_flow(stmt.orelse, loop_depth)
            normal_ft = try_ft and else_ft
            normal_esc = try_esc or (try_ft and else_esc)
        else:
            normal_ft = try_ft
            normal_esc = try_esc
        pre_ft = normal_ft
        pre_esc = normal_esc
        for handler in stmt.handlers:
            h_ft, h_esc = _analyze_block_flow(handler.body, loop_depth)
            pre_ft = pre_ft or h_ft
            pre_esc = pre_esc or h_esc
        if stmt.finalbody:
            fin_ft, fin_esc = _analyze_block_flow(stmt.finalbody, loop_depth)
            if not fin_ft:
                return (False, fin_esc)
            return (pre_ft, pre_esc or fin_esc)
        return (pre_ft, pre_esc)
    if isinstance(stmt, ast.Match):
        has_wildcard = False
        any_ft = False
        any_esc = False
        for case in stmt.cases:
            if (
                case.guard is None
                and isinstance(case.pattern, ast.MatchAs)
                and case.pattern.pattern is None
            ):
                has_wildcard = True
            c_ft, c_esc = _analyze_block_flow(case.body, loop_depth)
            any_ft = any_ft or c_ft
            any_esc = any_esc or c_esc
        return ((not has_wildcard) or any_ft, any_esc)
    return (True, False)


def _analyze_block_flow(
    stmts: Sequence[ast.stmt],
    loop_depth: int,
) -> tuple[bool, bool]:
    can_escape = False
    for stmt in stmts:
        fallthrough, stmt_escape = _analyze_stmt_flow(stmt, loop_depth)
        can_escape = can_escape or stmt_escape
        if not fallthrough:
            return (False, can_escape)
    return (True, can_escape)


def _handler_always_raises(body: Sequence[ast.stmt]) -> bool:
    can_fallthrough, can_escape = _analyze_block_flow(body, loop_depth=0)
    return (not can_fallthrough) and (not can_escape)


def _visit_for_silent_excepts(
    node: ast.AST,
    enclosing_fn: str | None,
    hits: list[tuple[int, str]],
) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for stmt in node.body:
            _visit_for_silent_excepts(stmt, node.name, hits)
        return
    if isinstance(node, ast.ExceptHandler):
        broad_label = _broad_except_label(node.type)
        if (
            broad_label is not None
            and enclosing_fn != "__del__"
            and not _handler_always_raises(node.body)
        ):
            hits.append((node.lineno, broad_label))
        for stmt in node.body:
            _visit_for_silent_excepts(stmt, enclosing_fn, hits)
        return
    for child in ast.iter_child_nodes(node):
        _visit_for_silent_excepts(child, enclosing_fn, hits)


def _check_no_silent_except_in_solvers(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "no_silent_except_in_solvers"
    violations: list[LintViolation] = []
    by_name: dict[str, _ModuleEntry] = {m.name: m for m in modules}

    for fname in SOLVER_CORE_NO_SILENT_EXCEPT_MODULES:
        mod = by_name.get(fname)
        if mod is None:
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=f"compiler/mesh_compiler/{fname}",
                    lineno=0,
                    message="expected SOLVER_CORE_NO_SILENT_EXCEPT_MODULES file is missing",
                )
            )
            continue
        if "except" not in mod.source:
            continue
        file_hits: list[tuple[int, str]] = []
        _visit_for_silent_excepts(mod.tree, None, file_hits)
        for lineno, label in sorted(file_hits):
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=mod.rel_path,
                    lineno=lineno,
                    message=(
                        f"silent broad '{label}' handler in solver/transducer core "
                        "(catch a specific exception or re-raise on every path)"
                    ),
                )
            )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=len(SOLVER_CORE_NO_SILENT_EXCEPT_MODULES),
        violations=tuple(violations),
        detail=(
            "0 silent broad except handlers across "
            f"{len(SOLVER_CORE_NO_SILENT_EXCEPT_MODULES)} core solver/transducer modules"
        ),
    )


def _check_zero_duplicate_core_class_names(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "zero_duplicate_core_class_names"
    violations: list[LintViolation] = []
    class_defs: dict[str, list[tuple[str, int]]] = {}
    checked = 0

    for mod in modules:
        if mod.name.startswith("test_") or mod.name.endswith("_test.py"):
            continue
        checked += 1
        for stmt in mod.tree.body:
            if isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
                class_defs.setdefault(stmt.name, []).append((mod.rel_path, stmt.lineno))

    for cls_name in sorted(class_defs):
        locs = sorted(class_defs[cls_name])
        unique_paths = {rel_path for rel_path, _ in locs}
        if len(unique_paths) <= 1:
            continue
        first_path, first_line = locs[0]
        for dup_path, dup_line in locs[1:]:
            if dup_path == first_path:
                continue
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=dup_path,
                    lineno=dup_line,
                    message=(
                        f"duplicate top-level public class '{cls_name}' "
                        f"(also defined at {first_path}:{first_line})"
                    ),
                )
            )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail=(
            f"0 duplicate top-level public class names across {checked} modules "
            f"({len(class_defs)} unique classes)"
        ),
    )


def _check_dtype_hygiene_in_solvers(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "dtype_hygiene_in_solvers"
    violations: list[LintViolation] = []
    by_name: dict[str, _ModuleEntry] = {m.name: m for m in modules}

    for fname in SOLVER_CORE_NO_SILENT_EXCEPT_MODULES:
        mod = by_name.get(fname)
        if mod is None:
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=f"compiler/mesh_compiler/{fname}",
                    lineno=0,
                    message="expected SOLVER_CORE_NO_SILENT_EXCEPT_MODULES file is missing",
                )
            )
            continue
        findings = lint_python_source(
            mod.source,
            mod.rel_path,
            strict=False,
            require_mesh_compiler_import=False,
        )
        findings.extend(
            lint_native_or_ir_source(
                mod.source,
                mod.rel_path,
                strict=False,
            )
        )
        seen: set[tuple[int, int, str]] = set()
        for f in sorted(findings, key=lambda item: (item.line, item.col, item.kind)):
            key = (f.line, f.col, f.kind)
            if key in seen:
                continue
            seen.add(key)
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=mod.rel_path,
                    lineno=f.line,
                    message=f"[{f.kind}] {f.message}",
                )
            )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=len(SOLVER_CORE_NO_SILENT_EXCEPT_MODULES),
        violations=tuple(violations),
        detail=(
            "0 hand-tuned dtype casts or uncertified f16 compute bypasses across "
            f"{len(SOLVER_CORE_NO_SILENT_EXCEPT_MODULES)} core solver/transducer modules"
        ),
    )


def _check_zero_core_ir_backend_imports(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "zero_core_ir_backend_imports"
    by_name: dict[str, _ModuleEntry] = {m.name: m for m in modules}
    target_names = sorted(CORE_HW_FREE_MODULES - {"vreg_verifier.py"})
    violations: list[LintViolation] = []

    for fname in target_names:
        mod = by_name.get(fname)
        if mod is None:
            continue
        if _BACKEND_IMPORT_PREFILTER_RE.search(mod.source) is None:
            continue
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_backend_module(alias.name):
                        violations.append(
                            LintViolation(
                                rule=rule,
                                tier=TIER_HARD_ZERO,
                                path=mod.rel_path,
                                lineno=node.lineno,
                                message=(
                                    f"forbidden backend import '{alias.name}' "
                                    "in hardware-free core IR module"
                                ),
                            )
                        )
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                if mod_name and _is_backend_module(mod_name):
                    violations.append(
                        LintViolation(
                            rule=rule,
                            tier=TIER_HARD_ZERO,
                            path=mod.rel_path,
                            lineno=node.lineno,
                            message=(
                                f"forbidden backend import '{mod_name}' "
                                "in hardware-free core IR module"
                            ),
                        )
                    )
                elif not mod_name:
                    for alias in node.names:
                        if _is_backend_module(alias.name):
                            violations.append(
                                LintViolation(
                                    rule=rule,
                                    tier=TIER_HARD_ZERO,
                                    path=mod.rel_path,
                                    lineno=node.lineno,
                                    message=(
                                        f"forbidden backend import '{alias.name}' "
                                        "in hardware-free core IR module"
                                    ),
                                )
                            )

    violations.sort(key=lambda v: (v.path, v.lineno, v.message))
    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=len(target_names),
        violations=tuple(violations),
        detail=(
            f"0 backend imports across {len(target_names)} core IR modules "
            f"(observed={len(violations)}, ceiling=0)"
        ),
    )


def _extract_env_call_literal_key(node: ast.Call) -> str | None:
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(
        node.args[0].value, str
    ):
        return node.args[0].value
    for kw in node.keywords:
        if (
            kw.arg == "key"
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            return kw.value.value
    return None


def _is_environ_ref(node: ast.expr) -> bool:
    chain = _dotted_chain(node)
    return chain in ("os.environ", "environ")


def _check_no_policy_env_var_overrides(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "no_policy_env_var_overrides"
    violations: list[LintViolation] = []
    checked = 0

    for mod in modules:
        if (
            mod.name in POLICY_ENV_VAR_EXCLUDED_MODULES
            or mod.name.startswith("test_")
            or mod.name.endswith("_test.py")
        ):
            continue
        checked += 1
        if _ENV_VAR_PREFILTER_RE.search(mod.source) is None:
            continue
        for node in ast.walk(mod.tree):
            env_key: str | None = None
            kind = ""
            lineno = 0
            if isinstance(node, ast.Call):
                fn = node.func
                chain = _dotted_chain(fn)
                if chain in ("os.getenv", "getenv"):
                    env_key = _extract_env_call_literal_key(node)
                    kind = f"{chain}(...)"
                    lineno = node.lineno
                elif (
                    isinstance(fn, ast.Attribute)
                    and fn.attr in ("get", "pop", "setdefault")
                    and _is_environ_ref(fn.value)
                ):
                    env_key = _extract_env_call_literal_key(node)
                    kind = f"os.environ.{fn.attr}(...)"
                    lineno = node.lineno
            elif isinstance(node, ast.Subscript) and _is_environ_ref(node.value):
                if isinstance(node.slice, ast.Constant) and isinstance(
                    node.slice.value, str
                ):
                    env_key = node.slice.value
                    kind = "os.environ[...]"
                    lineno = node.lineno
            elif isinstance(node, ast.Compare):
                if (
                    isinstance(node.left, ast.Constant)
                    and isinstance(node.left.value, str)
                    and any(
                        isinstance(op, (ast.In, ast.NotIn)) and _is_environ_ref(comp)
                        for op, comp in zip(node.ops, node.comparators)
                    )
                ):
                    env_key = node.left.value
                    kind = "'...' in os.environ"
                    lineno = node.lineno

            if env_key is not None and env_key not in ALLOWED_LOCATOR_ENV_VARS:
                violations.append(
                    LintViolation(
                        rule=rule,
                        tier=TIER_HARD_ZERO,
                        path=mod.rel_path,
                        lineno=lineno,
                        message=(
                            f"forbidden policy env var '{env_key}' read via {kind} "
                            "(use explicit solver/API parameter; only path/toolchain/"
                            "rank-group locators are allowlisted)"
                        ),
                    )
                )

    violations.sort(key=lambda v: (v.path, v.lineno, v.message))
    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=checked,
        violations=tuple(violations),
        detail=(
            f"0 policy env-var overrides across {checked} modules "
            f"({len(ALLOWED_LOCATOR_ENV_VARS)} locator keys allowlisted)"
        ),
    )


def _check_zero_retired_legacy_modules(repo_root: Path) -> RuleReport:
    rule = "zero_retired_legacy_modules"
    mc_dir = repo_root / "compiler" / "mesh_compiler"
    violations: list[LintViolation] = []

    for fname in RETIRED_LEGACY_MODULES:
        candidate = mc_dir / fname
        if candidate.exists():
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_HARD_ZERO,
                    path=f"compiler/mesh_compiler/{fname}",
                    lineno=0,
                    message=(
                        f"retired legacy module '{fname}' must not reappear "
                        "in compiler/mesh_compiler/"
                    ),
                )
            )

    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=len(violations) == 0,
        checked=len(RETIRED_LEGACY_MODULES),
        violations=tuple(violations),
        detail=(
            f"0 retired legacy modules present "
            f"({', '.join(RETIRED_LEGACY_MODULES)})"
        ),
    )


# ============================================================================
# Tier 2 — Monotonic Ratchet Gates (Rule 20)
# ============================================================================


def _check_zero_sm120_eager_fallbacks(
    modules: Sequence[_ModuleEntry],
) -> RuleReport:
    rule = "zero_sm120_eager_fallbacks"
    sm120_mods = [m for m in modules if m.name.startswith("sm120_")]
    violations: list[LintViolation] = []

    for mod in sm120_mods:
        if _EAGER_TORCH_PREFILTER_RE.search(mod.source) is None:
            continue
        for node in ast.walk(mod.tree):
            if not isinstance(node, ast.Call) or not isinstance(
                node.func, ast.Attribute
            ):
                continue
            if node.func.attr not in EAGER_TORCH_COMPUTE_OPS:
                continue
            chain = _dotted_chain(node.func)
            if chain is not None and (
                chain.startswith("torch.")
                or chain.startswith("F.")
                or chain.startswith("nn.functional.")
            ):
                violations.append(
                    LintViolation(
                        rule=rule,
                        tier=TIER_HARD_ZERO,
                        path=mod.rel_path,
                        lineno=node.lineno,
                        message=f"Forbidden eager PyTorch compute call '{chain}' in SM120 module",
                    )
                )

    violations.sort(key=lambda v: (v.path, v.lineno, v.message))
    return RuleReport(
        rule=rule,
        tier=TIER_HARD_ZERO,
        ok=not violations,
        checked=len(sm120_mods),
        violations=tuple(violations),
        detail="0 eager PyTorch compute ops across all sm120_*.py modules",
    )


def _check_monolith_loc_ratchet(
    modules: Sequence[_ModuleEntry],
    *,
    strict_ratchets: bool,
) -> RuleReport:
    rule = "monolith_loc_ratchet"
    violations: list[LintViolation] = []
    slack: list[str] = []
    max_loc = 0
    max_file = ""

    for mod in modules:
        loc = mod.line_count
        if loc > max_loc:
            max_loc = loc
            max_file = mod.name
        ceiling = MONOLITH_LOC_BASELINES.get(mod.name, MONOLITH_LOC_DEFAULT_CEILING)
        if loc > ceiling:
            violations.append(
                LintViolation(
                    rule=rule,
                    tier=TIER_RATCHET,
                    path=mod.rel_path,
                    lineno=loc,
                    message=(
                        f"module grew to {loc} LoC, exceeding ceiling={ceiling} LoC"
                    ),
                )
            )
        elif mod.name in MONOLITH_LOC_BASELINES and (
            loc <= MONOLITH_LOC_DEFAULT_CEILING
            or loc < ceiling - MONOLITH_LOC_SLACK_MARGIN
        ):
            note = (
                f"{mod.name}: {loc}/{ceiling} LoC "
                f"(can tighten ceiling by {ceiling - loc} LoC)"
            )
            slack.append(note)
            if strict_ratchets:
                violations.append(
                    LintViolation(
                        rule=rule,
                        tier=TIER_RATCHET,
                        path=mod.rel_path,
                        lineno=loc,
                        message=(
                            f"monolith LoC slack under --strict-ratchets: "
                            f"{loc} LoC < ceiling {ceiling} LoC"
                        ),
                    )
                )

    return RuleReport(
        rule=rule,
        tier=TIER_RATCHET,
        ok=len(violations) == 0,
        checked=len(modules),
        violations=tuple(violations),
        ratchet_slack=tuple(slack),
        detail=(
            f"default cap={MONOLITH_LOC_DEFAULT_CEILING} LoC, "
            f"{len(MONOLITH_LOC_BASELINES)} capped monoliths "
            f"(largest={max_file}:{max_loc} LoC)"
        ),
    )


# ============================================================================
# Public Entry Point & CLI
# ============================================================================


def run_architecture_lint(
    *,
    repo_root: Path | None = None,
    strict_ratchets: bool = False,
    check_dispatch_closure: bool = True,
) -> ArchitectureLintReport:
    """Run all 20 architectural regression rules and return a frozen report."""
    t0 = time.perf_counter()
    root = (repo_root or default_repo_root()).resolve()
    modules = _load_python_modules(root)

    rules: tuple[RuleReport, ...] = (
        # Tier 1: Hard-Zero Gates (19 rules)
        _check_zero_numpy_imports(modules),
        _check_zero_raw_sasser_cubins(modules),
        _check_single_fx_lifter(modules),
        _check_no_sku_magic(modules),
        _check_no_sm_count_magic(modules),
        _check_no_tmp_paths(modules, root),
        _check_mg_op_abi_parity(modules, root),
        _check_core_ir_no_torch_or_subprocess(modules),
        _check_closed_lowering_isa_dispatch(
            modules,
            check_dispatch_closure=check_dispatch_closure,
        ),
        _check_zero_direct_emitter_bypasses(modules),
        _check_zero_codec_unwrap_loops(modules),
        _check_no_opt_in_solver_flags(modules),
        _check_zero_sm120_eager_fallbacks(modules),
        _check_no_silent_except_in_solvers(modules),
        _check_zero_duplicate_core_class_names(modules),
        _check_dtype_hygiene_in_solvers(modules),
        _check_zero_core_ir_backend_imports(modules),
        _check_no_policy_env_var_overrides(modules),
        _check_zero_retired_legacy_modules(root),
        # Tier 2: Monotonic Ratchet Gates (1 rule)
        _check_monolith_loc_ratchet(
            modules,
            strict_ratchets=strict_ratchets,
        ),
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ArchitectureLintReport(
        ok=all(r.ok for r in rules),
        rules=rules,
        elapsed_ms=elapsed_ms,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m mesh_compiler.architecture_lint``."""
    parser = argparse.ArgumentParser(
        prog="mesh_compiler.architecture_lint",
        description="Architectural regression linter for mesh_compiler and rdma/.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to auto-detected repo root).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON report to stdout.",
    )
    parser.add_argument(
        "--strict-ratchets",
        action="store_true",
        help="Fail when any Tier-2 ratchet is strictly below its ceiling.",
    )
    parser.add_argument(
        "--no-dispatch-closure",
        action="store_true",
        help="Skip dynamic LoweringISA/EMITTERS import (run static AST check only).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_architecture_lint(
        repo_root=args.repo_root,
        strict_ratchets=bool(args.strict_ratchets),
        check_dispatch_closure=not bool(args.no_dispatch_closure),
    )
    if args.emit_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_table())
    return 0 if report.ok else 1


__all__ = [
    "ALLOWED_LOCATOR_ENV_VARS",
    "ArchitectureLintReport",
    "BACKEND_MODULE_EXACT",
    "BACKEND_MODULE_PREFIXES",
    "BROAD_EXCEPTION_NAMES",
    "CODEC_UNWRAP_ALLOWLIST",
    "CORE_HW_FREE_MODULES",
    "CSRC_SOURCE_EXTENSIONS",
    "DIRECT_EMITTER_ALLOWLIST",
    "DIRECT_EMITTER_FUNCTIONS",
    "EAGER_TORCH_COMPUTE_OPS",
    "FORBIDDEN_OPT_IN_SOLVER_FLAGS",
    "LintViolation",
    "MG_OP_DEF_ALLOWLIST",
    "MONOLITH_LOC_BASELINES",
    "MONOLITH_LOC_DEFAULT_CEILING",
    "MONOLITH_LOC_SLACK_MARGIN",
    "OPT_IN_SOLVER_FLAG_ALLOWLIST",
    "POLICY_ENV_VAR_EXCLUDED_MODULES",
    "RAW_SASSER_ALLOWLIST",
    "RDMA_SOURCE_EXTENSIONS",
    "RETIRED_LEGACY_MODULES",
    "RuleReport",
    "SINGLE_FX_LIFTER_ALLOWLIST",
    "SKU_MAGIC_ALLOWLIST",
    "SKU_MAGIC_COMPARE_STRINGS",
    "SKU_MAGIC_FLOATS",
    "SM_COUNT_MAGIC_ALLOWLIST",
    "SM_COUNT_MAGIC_INTS",
    "SOLVER_CORE_NO_SILENT_EXCEPT_MODULES",
    "TIER_HARD_ZERO",
    "TIER_RATCHET",
    "TMP_PATH_ALLOWLIST",
    "default_repo_root",
    "main",
    "run_architecture_lint",
]


if __name__ == "__main__":
    raise SystemExit(main())
