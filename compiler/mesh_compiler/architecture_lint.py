# SPDX-License-Identifier: Apache-2.0
"""Architectural Regression Linter for ``mesh_compiler`` and ``rdma/``.

Pure-Python stdlib static & dispatch-closure verifier (zero ``numpy``, zero
``torch``, zero ``subprocess``) enforcing 21 Tier-1 ``hard_zero`` invariants
(including self-contained AST dtype hygiene folded from retired ``dtype_lint.py``)
and 1 Tier-2 monotonic LoC ratchet (2,000 LoC cap).
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
import time
import tokenize
from typing import Any

# ============================================================================
# Public Constants, Allowlists, and Ratchet Baselines
# ============================================================================

TIER_HARD_ZERO: str = "hard_zero"
TIER_RATCHET: str = "ratchet"

CORE_HW_FREE_MODULES: frozenset[str] = frozenset({
    "abi_schema.py", "architecture_lint.py", "basis_gauge_types.py",
    "codec_algebra.py", "codec_micro_ir.py", "contract_ir.py",
    "graph_lowering_dp.py", "hardware_model.py", "numerics_ir.py",
    "tile_graph_ad.py", "tile_monoid_ir.py", "vreg_verifier.py", "wave_arena_ir.py",
})
RAW_SASSER_ALLOWLIST: frozenset[str] = frozenset({"sm120_vreg_ir.py"})
SINGLE_FX_LIFTER_ALLOWLIST: frozenset[str] = frozenset({"fx_lower.py"})
SKU_MAGIC_ALLOWLIST: frozenset[str] = frozenset({"hardware_model.py", "ir_oracle.py", "architecture_lint.py"})
SKU_MAGIC_FLOATS: frozenset[float] = frozenset({1792.0, 546.0})
SKU_MAGIC_COMPARE_STRINGS: frozenset[str] = frozenset({"rtx_5090", "sm120_rtx5090"})
SM_COUNT_MAGIC_INTS: frozenset[int] = frozenset({170, 340})
SM_COUNT_MAGIC_ALLOWLIST: frozenset[str] = frozenset({"hardware_model.py", "ir_oracle.py", "architecture_lint.py"})

SOLVER_CORE_NO_SILENT_EXCEPT_MODULES: tuple[str, ...] = (
    "tile_monoid_ir.py", "graph_lowering_dp.py", "wave_arena_ir.py", "solver_dispatch.py",
    "metal_solved_exec.py", "tile_graph_ad.py", "bisim_rewrites.py", "fx_lower.py",
    "codec_algebra.py", "contract_ir.py", "hardware_model.py", "air_target.py",
    "artifact_cache.py", "metal_ffi.py", "sm120_nvrtc_runtime.py",
)
RETIRED_LEGACY_MODULES: tuple[str, ...] = (
    "sm120_pareto_registry.py", "metal_cross_pollinate.py", "sm120_draft_backend.py",
    "tile_algebra.py", "codec.py", "fx_einsum_desugar.py", "codec_registry.py",
    "adjoint_tape.py", "vram_capacity.py", "fx_cuda_sass.py", "sm120_runtime.py",
    "sm120_glue_sass.py", "sm120_block_split_sass.py", "sm120_keqv_attn_sass.py",
    "sm120_lm_head_sass.py", "sm120_cp_softmax.py", "sm120_kernels.py", "metal_lm_head.py",
    "parallel_call.py", "weight_stream.py", "page_table_solver.py", "push_mode_solver.py",
    "dtype_lint.py",
    "inkling2_draft.py", "inkling2_compiled.py", "inkling2_mesh.py", "inkling2_bwd.py",
    "factorized_draft_compiled.py", "saguaro_metal.py", "agcache_compiled.py",
    "adaptive_k.py", "split_kv_bwd.py", "literal_graph_cov.py",
)

BROAD_EXCEPTION_NAMES: frozenset[str] = frozenset({"Exception", "BaseException"})
TMP_PATH_ALLOWLIST: frozenset[str] = frozenset({"eager_guard.py", "no_numpy_guard.py", "architecture_lint.py"})
MG_OP_DEF_ALLOWLIST: frozenset[str] = frozenset({"numerics_ir.py", "abi_schema.py"})
RDMA_SOURCE_EXTENSIONS: frozenset[str] = frozenset({".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".mm", ".metal"})
CSRC_SOURCE_EXTENSIONS: frozenset[str] = frozenset({".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh", ".mm", ".metal", ".py"})
BACKEND_MODULE_PREFIXES: tuple[str, ...] = ("sm120_", "air_", "metal_", "fx_cuda", "cuda_")
BACKEND_MODULE_EXACT: frozenset[str] = frozenset({"fx_metal"})
DIRECT_EMITTER_FUNCTIONS: frozenset[str] = frozenset({
    "lower_tc_gemm_to_sm120_cuda", "lower_tc_splitk_gemm_to_sm120_cuda", "lower_tc_fa_to_sm120_cuda",
    "lower_tile_monoid_to_sm120_cuda", "lower_chunked_affine_scan_to_sm120_cuda",
    "compile_tile_monoid_to_air_metallib", "compile_split_reduction_air_metallib",
    "compile_chunked_affine_scan_air_metallib",
})
DIRECT_EMITTER_ALLOWLIST: frozenset[str] = frozenset({
    "solver_dispatch.py", "sm120_tc_jit.py", "sm120_jit_codegen.py", "tile_air_lowering.py", "ir_oracle.py",
})
EAGER_TORCH_COMPUTE_OPS: frozenset[str] = frozenset({
    "matmul", "mm", "bmm", "addmm", "einsum", "linear", "scaled_dot_product_attention",
    "gelu", "silu", "softmax", "layer_norm", "rms_norm", "conv1d", "conv2d",
})
CODEC_UNWRAP_ALLOWLIST: frozenset[str] = frozenset({"codec_algebra.py", "codec_micro_ir.py", "codec_optimizer.py"})
FORBIDDEN_OPT_IN_SOLVER_FLAGS: frozenset[str] = frozenset({
    "use_solved_tile_graph", "use_solver_dispatch", "enable_graph_lowering_dp",
})
OPT_IN_SOLVER_FLAG_ALLOWLIST: frozenset[str] = frozenset({"architecture_lint.py", "ir_oracle.py"})
ALLOWED_LOCATOR_ENV_VARS: frozenset[str] = frozenset({
    "DEVELOPER_DIR", "MESH_AIR_DEVELOPER_DIR", "MESH_LIB", "MESH_GROUP", "MESH_PROGRAM",
    "SM120_EP_IPC_LIB", "SM120_FA4_OPS_LIB", "SM120_CONTRACT_OPS_LIB",
    "SM120_OPS_LIB", "SM120_DRAFT_KERNELS_LIB", "SM120_CUDART_LIB", "SM120_CUDA_LIB",
    "SM120_NVRTC_LIB", "TMPDIR", "HOME", "PATH", "CUDA_VISIBLE_DEVICES", "METAL_DEVICE_WRAPPER_TYPE",
})
POLICY_ENV_VAR_EXCLUDED_MODULES: frozenset[str] = frozenset()
FORBIDDEN_COMBINATORIAL_CODEC_SYMBOLS: frozenset[str] = frozenset({
    "StorageCodec", "STORAGE_CODEC_STRUCTURES", "CODEC_DEFINITIONS",
    "ExecCodomain", "IMPLEMENTATION_PROFILES", "_WIRE_STRUCTURES", "CODEC_HAD_INT6_PK",
})
COMBINATORIAL_CODEC_ALLOWLIST: frozenset[str] = frozenset({"architecture_lint.py"})
HOST_SYNC_COLLECTIVE_MODULES: frozenset[str] = frozenset({"metal_solved_exec.py", "sm120_backend.py"})
FORBIDDEN_HOST_SYNC_CALLS: frozenset[str] = frozenset({"commit_and_wait", "memmove"})
_TRANSFER_DISPATCH_FN_TOKENS: tuple[str, ...] = (
    "transfer", "collective", "allreduce", "xfer", "tile_publish", "tile_await_fold",
)

MONOLITH_LOC_DEFAULT_CEILING: int = 2000
MONOLITH_LOC_SLACK_MARGIN: int = 300
MONOLITH_LOC_BASELINES: dict[str, int] = {}

# ============================================================================
# Report Dataclasses & Module Cache
# ============================================================================


@dataclass(frozen=True)
class LintViolation:
    rule: str; tier: str; path: str; lineno: int; message: str
    def to_dict(self) -> dict[str, Any]: return {"rule": self.rule, "tier": self.tier, "path": self.path, "lineno": self.lineno, "message": self.message}


@dataclass(frozen=True)
class RuleReport:
    rule: str; tier: str; ok: bool; checked: int; violations: tuple[LintViolation, ...]
    ratchet_slack: tuple[str, ...] = (); detail: str = ""
    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "tier": self.tier, "ok": self.ok, "checked": self.checked, "violations": [v.to_dict() for v in self.violations], "ratchet_slack": list(self.ratchet_slack), "detail": self.detail}


@dataclass(frozen=True)
class ArchitectureLintReport:
    ok: bool; rules: tuple[RuleReport, ...]; elapsed_ms: float
    @property
    def violation_count(self) -> int: return sum(len(r.violations) for r in self.rules)
    @property
    def passed_count(self) -> int: return sum(1 for r in self.rules if r.ok)
    @property
    def failed_rules(self) -> tuple[RuleReport, ...]: return tuple(r for r in self.rules if not r.ok)
    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "passed": self.passed_count, "total_rules": len(self.rules), "violation_count": self.violation_count, "elapsed_ms": round(self.elapsed_ms, 2), "rules": [r.to_dict() for r in self.rules]}
    def format_table(self) -> str:
        lines = [f"Architecture Lint: {'PASS' if self.ok else 'FAIL'} ({self.passed_count}/{len(self.rules)} rules passed, {self.violation_count} violations, {self.elapsed_ms:.1f} ms)", "", f"{'Rule':<40} {'Tier':<10} {'Status':<6} {'Checked':>7} {'Viol':>5}  Detail", "-" * 96]
        for rep in self.rules:
            lines.append(f"{rep.rule:<40} {rep.tier:<10} {'PASS' if rep.ok else 'FAIL':<6} {rep.checked:>7} {len(rep.violations):>5}  {rep.detail}")
            lines.extend(f"    [!] {f'{v.path}:{v.lineno}' if v.lineno > 0 else v.path} — {v.message}" for v in rep.violations)
            lines.extend(f"    [~] slack: {s}" for s in rep.ratchet_slack)
        return "\n".join(lines)


def _rel_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class _ModuleEntry:
    __slots__ = ("path", "rel_path", "name", "source", "_tree", "_doc_ids")

    def __init__(self, path: Path, repo_root: Path) -> None:
        self.path, self.rel_path, self.name = path, _rel_posix(path, repo_root), path.name
        self.source = path.read_text(encoding="utf-8")
        self._tree: ast.Module | None = None
        self._doc_ids: frozenset[int] | None = None

    @property
    def line_count(self) -> int:
        return 0 if not self.source else self.source.count("\n") + (0 if self.source.endswith("\n") else 1)

    @property
    def tree(self) -> ast.Module:
        if self._tree is None:
            self._tree = ast.parse(self.source, filename=self.rel_path)
        return self._tree

    @property
    def docstring_node_ids(self) -> frozenset[int]:
        if self._doc_ids is None:
            self._doc_ids = frozenset(
                id(n.body[0].value)
                for n in ast.walk(self.tree)
                if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and n.body and isinstance(n.body[0], ast.Expr)
                and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str)
            )
        return self._doc_ids


_TMP_ROOT = "/" + "tmp"
_TMP_PREFIX = _TMP_ROOT + "/"
_C_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_C_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*"')
_MG_OP_C_RE = re.compile(r"\b(MG_OP_[A-Z0-9_]+)\s*=\s*(\d+)\b")
_SM_COUNT_RE = re.compile(r"(?<![0-9a-fA-FxX_])(?:170|340)(?![0-9a-fA-F_])")
_BACKEND_IMPORT_RE = re.compile(r"\b(?:import|from)\s+(?:[^\n#]*\([^)]*\)|[^\n#]*)(?:sm120_|air_|metal_|fx_metal|fx_cuda|cuda_)", re.DOTALL)
_DIRECT_EMITTER_RE = re.compile(r"\b(?:" + "|".join(sorted(DIRECT_EMITTER_FUNCTIONS)) + r")\s*\(")
_EAGER_TORCH_RE = re.compile(r"\.(?:" + "|".join(sorted(EAGER_TORCH_COMPUTE_OPS)) + r")\s*\(")

_v = lambda rule, path, ln, msg, tier=TIER_HARD_ZERO: LintViolation(rule, tier, path, ln, msg)
_report = lambda rule, chk, viols, detail, tier=TIER_HARD_ZERO, slack=(): RuleReport(rule, tier, not viols, chk, tuple(viols), tuple(slack), detail)
_strip_c_comments = lambda text: _C_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
_is_backend_mod = lambda name: any(s and (s in BACKEND_MODULE_EXACT or s.startswith(BACKEND_MODULE_PREFIXES)) for s in name.split("."))
_has_tmp_segment = lambda lit: lit == _TMP_ROOT or lit.startswith(_TMP_PREFIX) or _TMP_PREFIX in lit
_is_test_mod = lambda name: name.startswith("test_") or name.endswith("_test.py")


def _dotted_chain(node: ast.expr) -> str | None:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    return ".".join(reversed([*parts, cur.id])) if isinstance(cur, ast.Name) else None


def _raw_int(node: ast.expr | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)) and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int:
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    return None


def _scan_modules(rule: str, modules: Sequence[_ModuleEntry], *, include: Callable[[_ModuleEntry], bool], prefilter: Callable[[str], bool], collect: Callable[[_ModuleEntry], list[tuple[int, str]]], detail: str) -> RuleReport:
    viols: list[LintViolation] = []
    checked = 0
    for mod in modules:
        if include(mod):
            checked += 1
            if prefilter(mod.source):
                viols.extend(_v(rule, mod.rel_path, ln, msg) for ln, msg in sorted(collect(mod)))
    return _report(rule, checked, viols, detail)


# ============================================================================
# Folded Self-Contained AST & Token Dtype Hygiene Checker (from dtype_lint.py)
# ============================================================================

_FLOAT_DTYPE_ATTRS = frozenset({
    "float16", "half", "bfloat16", "float32", "float", "float64", "double",
    "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz",
})
_CAST_METHODS = frozenset({"half", "bfloat16", "float", "double"})
_MANUAL_CODEC_KWARGS = frozenset({"weight_codec", "mtp_codec", "kv_codec", "act_codec"})
_ALLOW_DTYPE_RE = re.compile(r"mesh-dtype-allow\s*:\s*\S+")
_PTX_F16_RE = re.compile(r"\.f16\.f16\b|\bmma\.sync\.[^\n\"']*\.f16\b")
_TA_FP16_RE = re.compile(r"\bTensorAtom\.FP16\b")
_ADMITTED_ABI_RE = re.compile(r"\b(?:ScaleFmt\.BLK64_FP16(?:_ZP)?|SparseDtype\.FP16|MPP_F16(?:_CODECS)?|MG_DTYPE_F16|MG_WIRE_WRITE_F16|BLK64_FP16(?:_ZP)?)\b")
_SCALE_CTX_RE = re.compile(r"(?i)\b(?:w_scale|scales_raw|scales|scale_f16|blk_scale|scale_trailer|trailer|blk64_fp16|w_min|scale_ptr|d_scale|s_f16)\b")


def _strip_py_comment(line: str) -> str:
    in_sq = in_dq = esc = False
    for i, ch in enumerate(line):
        if esc:
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq:
            return line[:i]
    return line


def _lint_dtype_hygiene(mod: _ModuleEntry) -> list[tuple[int, int, str, str]]:
    """Folded AST + token dtype hygiene check for core solver/transducer modules."""
    hits: list[tuple[int, int, str, str]] = []
    for node in ast.walk(mod.tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in _CAST_METHODS and not node.args and not node.keywords:
                hits.append((node.lineno, node.col_offset, "manual_dtype_method", f"hand-tuned `.{attr}()` cast; declare distortion/contract bounds instead"))
            elif attr == "to":
                for arg in [*node.args, *(kw.value for kw in node.keywords if kw.arg == "dtype")]:
                    if isinstance(arg, ast.Attribute) and arg.attr in _FLOAT_DTYPE_ATTRS and isinstance(arg.value, ast.Name) and arg.value.id in ("torch", "t"):
                        hits.append((node.lineno, node.col_offset, "manual_to_dtype", f"hand-tuned `.to({arg.value.id}.{arg.attr})` cast"))
                        break
            elif attr == "autocast":
                hits.append((node.lineno, node.col_offset, "manual_autocast", "manual `autocast(...)` in solver/transducer core"))
        for kw in node.keywords:
            if kw.arg in _MANUAL_CODEC_KWARGS and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and (v := kw.value.value.strip().lower()) and v != "auto":
                hits.append((kw.lineno, kw.col_offset, "manual_codec_override", f"hardcoded `{kw.arg}={kw.value.value!r}` override; prefer 'auto'"))

    non_str: dict[int, list[str]] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(mod.source).readline):
            if tok.type not in (tokenize.STRING, tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER):
                non_str.setdefault(tok.start[0], []).append(tok.string)
    except (tokenize.TokenError, IndentationError):
        non_str = {i: [ln] for i, ln in enumerate(mod.source.splitlines(), start=1)}

    for ln, raw in enumerate(mod.source.splitlines(), start=1):
        st = raw.strip()
        if not st or st.startswith("#"):
            continue
        allow = bool(_ALLOW_DTYPE_RE.search(raw))
        if (mp := _PTX_F16_RE.search(_strip_py_comment(raw))) and not allow and not (st.startswith("_") and "re.compile" in st):
            hits.append((ln, mp.start(), "non_library_f16_ptx_compute", f"uncertified PTX f16 compute `{mp.group(0)}`"))
            continue
        norm = " ".join(non_str.get(ln, ())).replace(" . ", ".")
        if (mt := _TA_FP16_RE.search(norm)) and not allow and not _ADMITTED_ABI_RE.search(norm) and not _SCALE_CTX_RE.search(norm):
            hits.append((ln, mt.start(), "non_library_f16_ir_atom", "uncertified non-library `TensorAtom.FP16` compute atom"))
    return sorted(set(hits))


# ============================================================================
# Tier 1 AST Visitors & Specialized Gates (Rules 1-19)
# ============================================================================


def _vis_numpy(mod: _ModuleEntry) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for n in ast.walk(mod.tree):
        if isinstance(n, ast.Import):
            out.extend((n.lineno, f"forbidden import '{a.name}'") for a in n.names if a.name == "numpy" or a.name.startswith("numpy."))
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and (n.module == "numpy" or n.module.startswith("numpy.")):
            out.append((n.lineno, f"forbidden 'from {n.module} import ...'"))
    return out


def _vis_sasser(mod: _ModuleEntry) -> list[tuple[int, str]]:
    return [
        (n.lineno, "direct SasserProgram(...) call outside sm120_vreg_ir.py; migrate to VRegProgram")
        for n in ast.walk(mod.tree)
        if isinstance(n, ast.Call) and ((isinstance(n.func, ast.Name) and n.func.id == "SasserProgram") or (isinstance(n.func, ast.Attribute) and n.func.attr == "SasserProgram"))
    ]


def _vis_fx_lifter(mod: _ModuleEntry) -> list[tuple[int, str]]:
    _nop = lambda e: isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == "node" and e.attr == "op"
    return [
        (n.lineno, "duplicate FX lifter comparison node.op == 'call_function' outside fx_lower.py")
        for n in ast.walk(mod.tree)
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq) and len(n.comparators) == 1
        and ((_nop(n.left) and isinstance(n.comparators[0], ast.Constant) and n.comparators[0].value == "call_function")
             or (_nop(n.comparators[0]) and isinstance(n.left, ast.Constant) and n.left.value == "call_function"))
    ]


def _vis_sku_magic(mod: _ModuleEntry) -> list[tuple[int, str]]:
    _sku = lambda e: (isinstance(e, ast.Attribute) and e.attr == "sku_id") or (isinstance(e, ast.Name) and e.id == "sku_id")
    out: list[tuple[int, str]] = []
    for n in ast.walk(mod.tree):
        if isinstance(n, ast.Constant) and type(n.value) is float and n.value in SKU_MAGIC_FLOATS:
            out.append((n.lineno, f"hardcoded SKU peak-BW magic literal {n.value!r} outside hardware_model.py"))
        elif isinstance(n, ast.Compare):
            ops_n = [n.left, *n.comparators]
            for i, op in enumerate(n.ops):
                lhs, rhs = ops_n[i], ops_n[i + 1]
                if isinstance(op, (ast.Eq, ast.In)) and (_sku(lhs) or _sku(rhs)):
                    out.append((n.lineno, "imperative sku_id equality/membership check outside hardware_model.py"))
                    break
                if isinstance(op, (ast.Eq, ast.NotEq)):
                    for side in (lhs, rhs):
                        if isinstance(side, ast.Constant) and isinstance(side.value, str) and side.value in SKU_MAGIC_COMPARE_STRINGS:
                            out.append((n.lineno, f"hardcoded SKU comparison against {side.value!r} outside hardware_model.py"))
                            break
    return out


def _extract_sm_ints(expr: ast.expr, src: str) -> list[tuple[int, int]]:
    if isinstance(expr, ast.Constant) and type(expr.value) is int and expr.value in SM_COUNT_MAGIC_INTS:
        seg = ast.get_source_segment(src, expr)
        return [] if (seg is not None and seg.replace("_", "") not in {"170", "340"}) else [(expr.lineno, expr.value)]
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _extract_sm_ints(expr.operand, src)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div)):
        return _extract_sm_ints(expr.left, src) + _extract_sm_ints(expr.right, src)
    return []


def _vis_sm_count(mod: _ModuleEntry) -> list[tuple[int, str]]:
    seen, out = set(), []
    for n in ast.walk(mod.tree):
        pairs: list[tuple[ast.expr, str]] = []
        if isinstance(n, ast.Compare):
            ops_n = [n.left, *n.comparators]
            for i, op in enumerate(n.ops):
                if isinstance(op, (ast.GtE, ast.LtE, ast.Gt, ast.Lt, ast.Eq)):
                    pairs.extend(((ops_n[i], "numeric comparison"), (ops_n[i + 1], "numeric comparison")))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.FloorDiv, ast.Div)):
            pairs.extend(((n.left, "division/ceiling expression"), (n.right, "division/ceiling expression")))
        for side, ctx in pairs:
            for ln, val in _extract_sm_ints(side, mod.source):
                if (ln, val) not in seen:
                    seen.add((ln, val))
                    out.append((ln, f"hardcoded RTX 5090 SM-count literal {val} in {ctx} outside hardware_model.py"))
    return out


def _vis_direct_emitter(mod: _ModuleEntry) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for n in ast.walk(mod.tree):
        if isinstance(n, ast.Call):
            callee = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else None)
            if callee in DIRECT_EMITTER_FUNCTIONS:
                out.append((n.lineno, f"direct emitter bypass '{callee}(...)' outside solver_dispatch.py"))
    return out


def _vis_codec_unwrap(mod: _ModuleEntry) -> list[tuple[int, str]]:
    pair, out = frozenset({"DiagonalGauge", "OrthoWrap"}), []
    for n in ast.walk(mod.tree):
        if isinstance(n, ast.While):
            for s in ast.walk(n.test):
                if isinstance(s, ast.Call) and isinstance(s.func, ast.Name) and s.func.id == "isinstance" and len(s.args) >= 2:
                    if pair <= {x.id if isinstance(x, ast.Name) else x.attr for x in ast.walk(s.args[1]) if isinstance(x, (ast.Name, ast.Attribute))}:
                        out.append((n.lineno, "manual while isinstance(..., (DiagonalGauge, OrthoWrap)) unwrap loop outside codec core"))
                        break
    return out


def _vis_opt_in_flags(mod: _ModuleEntry) -> list[tuple[int, str]]:
    doc_ids, seen, out = mod.docstring_node_ids, set(), []
    for n in ast.walk(mod.tree):
        hit = (
            (n.arg, "parameter") if isinstance(n, ast.arg) and n.arg in FORBIDDEN_OPT_IN_SOLVER_FLAGS else
            (n.arg, "keyword argument") if isinstance(n, ast.keyword) and n.arg in FORBIDDEN_OPT_IN_SOLVER_FLAGS else
            (n.attr, "attribute") if isinstance(n, ast.Attribute) and n.attr in FORBIDDEN_OPT_IN_SOLVER_FLAGS else
            (n.id, "identifier") if isinstance(n, ast.Name) and n.id in FORBIDDEN_OPT_IN_SOLVER_FLAGS else
            (n.value, "string flag") if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc_ids and n.value in FORBIDDEN_OPT_IN_SOLVER_FLAGS else None
        )
        if hit:
            ln = int(getattr(n, "lineno", 0))
            if (ln, hit[0]) not in seen:
                seen.add((ln, hit[0]))
                out.append((ln, f"forbidden opt-in solver shadow flag {hit[1]} {hit[0]!r}; SolvedTileGraph and solver_dispatch must be unconditional"))
    return out


def _vis_sm120_eager(mod: _ModuleEntry) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for n in ast.walk(mod.tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in EAGER_TORCH_COMPUTE_OPS:
            if (ch := _dotted_chain(n.func)) and ch.startswith(("torch.", "F.", "nn.functional.")):
                out.append((n.lineno, f"Forbidden eager PyTorch compute call '{ch}' in SM120 module"))
    return out


def _vis_policy_env(mod: _ModuleEntry) -> list[tuple[int, str]]:
    _env = lambda n: _dotted_chain(n) in ("os.environ", "environ")
    _ckey = lambda c: (c.args[0].value if c.args and isinstance(c.args[0], ast.Constant) and isinstance(c.args[0].value, str) else next((kw.value.value for kw in c.keywords if kw.arg == "key" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)), None))
    out: list[tuple[int, str]] = []
    for n in ast.walk(mod.tree):
        key, kind = None, ""
        if isinstance(n, ast.Call):
            if (ch := _dotted_chain(n.func)) in ("os.getenv", "getenv"):
                key, kind = _ckey(n), f"{ch}(...)"
            elif isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "pop", "setdefault") and _env(n.func.value):
                key, kind = _ckey(n), f"os.environ.{n.func.attr}(...)"
        elif isinstance(n, ast.Subscript) and _env(n.value) and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
            key, kind = n.slice.value, "os.environ[...]"
        elif isinstance(n, ast.Compare) and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str) and any(isinstance(op, (ast.In, ast.NotIn)) and _env(c) for op, c in zip(n.ops, n.comparators)):
            key, kind = n.left.value, "'...' in os.environ"
        if key is not None and key not in ALLOWED_LOCATOR_ENV_VARS:
            out.append((int(getattr(n, "lineno", 0)), f"forbidden policy env var '{key}' read via {kind} (use explicit solver/API parameter)"))
    return out


def _vis_combinatorial_codec_tables(mod: _ModuleEntry) -> list[tuple[int, str]]:
    seen: set[tuple[int, str]] = set()
    out: list[tuple[int, str]] = []

    def _rec(ln: int, sym: str, kind: str) -> None:
        if sym in FORBIDDEN_COMBINATORIAL_CODEC_SYMBOLS and (ln, sym) not in seen:
            seen.add((ln, sym))
            out.append((ln, f"forbidden flat combinatorial codec {kind} '{sym}'; use compositional CodecExpr"))

    for n in ast.walk(mod.tree):
        ln = int(getattr(n, "lineno", 0))
        if isinstance(n, ast.ClassDef):
            _rec(ln, n.name, "class")
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _rec(ln, n.name, "function")
        elif isinstance(n, ast.Name):
            _rec(ln, n.id, "reference")
        elif isinstance(n, ast.Attribute):
            _rec(ln, n.attr, "attribute")
        elif isinstance(n, ast.alias):
            _rec(ln, n.name, "import")
            if n.asname:
                _rec(ln, n.asname, "import alias")
        elif isinstance(n, ast.arg):
            _rec(ln, n.arg, "parameter")
    return out


def _vis_host_sync_collectives(mod: _ModuleEntry) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    for fn in ast.walk(mod.tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        lname = fn.name.lower()
        if fn.name != "_compile_transfer_op" and not any(tok in lname for tok in _TRANSFER_DISPATCH_FN_TOKENS):
            continue
        for n in ast.walk(fn):
            if not isinstance(n, ast.Call):
                continue
            callee = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else None)
            if callee in FORBIDDEN_HOST_SYNC_CALLS:
                ln = int(getattr(n, "lineno", 0))
                if (ln, callee) not in seen:
                    seen.add((ln, callee))
                    out.append((ln, f"forbidden host-sync collective call '{callee}(...)' inside '{fn.name}'"))
    return out


def _check_no_tmp_paths(modules: Sequence[_ModuleEntry], repo_root: Path) -> RuleReport:
    rule, checked = "no_tmp_paths", 0
    viols: list[LintViolation] = []
    for mod in modules:
        if mod.name in TMP_PATH_ALLOWLIST:
            continue
        checked += 1
        if _TMP_ROOT in mod.source:
            dids = mod.docstring_node_ids
            viols.extend(
                _v(rule, mod.rel_path, n.lineno, f"hardcoded {_TMP_ROOT} string literal {n.value!r}")
                for n in ast.walk(mod.tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in dids and _has_tmp_segment(n.value)
            )
    for base, exts, rec in ((repo_root / "compiler" / "mesh_compiler" / "csrc", CSRC_SOURCE_EXTENSIONS, True), (repo_root / "rdma", RDMA_SOURCE_EXTENSIONS, False)):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*") if rec else base.iterdir()):
            if not (p.is_file() and p.suffix in exts):
                continue
            checked += 1
            text = p.read_text(encoding="utf-8", errors="ignore")
            if _TMP_ROOT in text and _TMP_ROOT in (cleaned := _strip_c_comments(text)):
                rel = _rel_posix(p, repo_root)
                viols.extend(_v(rule, rel, cleaned.count("\n", 0, m.start()) + 1, f"hardcoded {_TMP_ROOT} path literal {m.group(0)}") for m in _C_STRING_RE.finditer(cleaned) if _has_tmp_segment(m.group(0)[1:-1]))
    return _report(rule, checked, viols, f"0 hardcoded {_TMP_ROOT} literals across mesh_compiler/, csrc/, and rdma/")


def _extract_top_op_ints(mod: _ModuleEntry, prefixes: tuple[str, ...]) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    for st in mod.tree.body:
        if isinstance(st, ast.Assign) and (val := _raw_int(st.value)) is not None:
            out.extend((t.id, val, st.lineno) for t in st.targets if isinstance(t, ast.Name) and t.id.startswith(prefixes))
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id.startswith(prefixes) and (val := _raw_int(st.value)) is not None:
            out.append((st.target.id, val, st.lineno))
    return out


def _check_mg_op_abi_parity(modules: Sequence[_ModuleEntry], repo_root: Path) -> RuleReport:
    rule, by_name = "mg_op_c_python_abi_parity", {m.name: m for m in modules}
    viols: list[LintViolation] = []
    hdr = repo_root / "rdma" / "mesh-graph.h"
    c_ops = {m.group(1): int(m.group(2)) for m in _MG_OP_C_RE.finditer(_strip_c_comments(hdr.read_text(encoding="utf-8", errors="ignore")))} if hdr.is_file() else {}
    if not hdr.is_file():
        viols.append(_v(rule, "rdma/mesh-graph.h", 0, "missing C ABI header rdma/mesh-graph.h"))
    py_ops = {nm: (val, ln) for nm, val, ln in _extract_top_op_ints(by_name["abi_schema.py"], ("MG_OP_",))} if "abi_schema.py" in by_name else {}
    if "abi_schema.py" not in by_name:
        viols.append(_v(rule, "compiler/mesh_compiler/abi_schema.py", 0, "missing canonical ABI schema module abi_schema.py"))
    shared = sorted(set(c_ops) & set(py_ops))
    viols.extend(_v(rule, "compiler/mesh_compiler/abi_schema.py", py_ops[k][1], f"ABI mismatch for {k}: rdma/mesh-graph.h={c_ops[k]} vs abi_schema.py={py_ops[k][0]}") for k in shared if c_ops[k] != py_ops[k][0])
    checked = 0
    for mod in modules:
        if mod.name not in MG_OP_DEF_ALLOWLIST:
            checked += 1
            if "MG_OP_" in mod.source or "SM120_GRAPH_OP_" in mod.source:
                viols.extend(_v(rule, mod.rel_path, ln, f"raw top-level ABI opcode literal {nm} = {val} outside numerics_ir.py/abi_schema.py") for nm, val, ln in _extract_top_op_ints(mod, ("MG_OP_", "SM120_GRAPH_OP_")))
    return _report(rule, len(shared) + checked, viols, f"{len(shared)} shared MG_OP_* keys verified against rdma/mesh-graph.h ({len(c_ops)} C / {len(py_ops)} Py)")


def _check_core_ir_no_torch_or_subprocess(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule, viols, by_name, forb = "core_ir_no_torch_or_subprocess", [], {m.name: m for m in modules}, frozenset({"torch", "subprocess"})
    for fname in sorted(CORE_HW_FREE_MODULES):
        if (mod := by_name.get(fname)) is None:
            viols.append(_v(rule, f"compiler/mesh_compiler/{fname}", 0, "expected CORE_HW_FREE_MODULES file is missing"))
            continue
        if "torch" not in mod.source and "subprocess" not in mod.source:
            continue
        for n in ast.walk(mod.tree):
            if isinstance(n, ast.Import):
                viols.extend(_v(rule, mod.rel_path, n.lineno, f"forbidden '{a.name}' import in hardware-free core IR module") for a in n.names if a.name.split(".")[0] in forb)
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and n.module.split(".")[0] in forb:
                viols.append(_v(rule, mod.rel_path, n.lineno, f"forbidden 'from {n.module} import ...' in hardware-free core IR module"))
            elif isinstance(n, ast.Call):
                ch = _dotted_chain(n.func)
                if ch and ch.startswith("subprocess."):
                    viols.append(_v(rule, mod.rel_path, n.lineno, f"forbidden '{ch}(...)' call in hardware-free core IR module"))
                elif ch in {"__import__", "importlib.import_module"} and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str) and n.args[0].value.split(".")[0] in forb:
                    viols.append(_v(rule, mod.rel_path, n.lineno, f"forbidden dynamic import of {n.args[0].value!r} in hardware-free core IR module"))
    return _report(rule, len(CORE_HW_FREE_MODULES), viols, f"0 torch/subprocess imports across {len(CORE_HW_FREE_MODULES)} hardware-free core IR modules")


def _check_closed_lowering_isa_dispatch(modules: Sequence[_ModuleEntry], *, check_dispatch_closure: bool) -> RuleReport:
    rule, sd_p = "closed_lowering_isa_dispatch", "compiler/mesh_compiler/solver_dispatch.py"
    viols: list[LintViolation] = []
    if check_dispatch_closure:
        from .solver_dispatch import EMITTERS
        from .tile_monoid_ir import LoweringISA

        exp, act = set(LoweringISA), set(EMITTERS.keys())
        viols.extend(_v(rule, sd_p, 0, f"runtime EMITTERS missing {m!r}") for m in sorted(exp - act, key=lambda x: x.value))
        viols.extend(_v(rule, sd_p, 0, f"runtime EMITTERS has unexpected key {x!r}") for x in sorted(act - exp, key=str))
        viols.extend(_v(rule, sd_p, 0, f"EMITTERS[{k!r}] is not callable") for k, fn in EMITTERS.items() if not callable(fn))
        return _report(rule, len(exp), viols, f"{len(exp)}/{len(act)} LoweringISA emitters closed & callable")

    by_name = {m.name: m for m in modules}
    isa_m = {t.id for st in (by_name["tile_monoid_ir.py"].tree.body if "tile_monoid_ir.py" in by_name else ()) if isinstance(st, ast.ClassDef) and st.name == "LoweringISA" for b in st.body if isinstance(b, ast.Assign) for t in b.targets if isinstance(t, ast.Name) and t.id.isupper()}
    em_k: set[str] = set()
    for st in (by_name["solver_dispatch.py"].tree.body if "solver_dispatch.py" in by_name else ()):
        val = st.value if (isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EMITTERS" for t in st.targets)) else (st.value if (isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == "EMITTERS") else None)
        if isinstance(val, ast.Dict):
            em_k.update(k.attr for k in val.keys if isinstance(k, ast.Attribute) and isinstance(k.value, ast.Name) and k.value.id == "LoweringISA")
    viols.extend(_v(rule, sd_p, 0, f"static EMITTERS missing LoweringISA.{m}") for m in sorted(isa_m - em_k))
    viols.extend(_v(rule, sd_p, 0, f"static EMITTERS has unknown LoweringISA.{x}") for x in sorted(em_k - isa_m))
    return _report(rule, len(isa_m), viols, f"{len(isa_m)} LoweringISA entries statically verified")


def _broad_except_label(exc: ast.expr | None) -> str | None:
    if exc is None:
        return "bare except:"
    if isinstance(exc, ast.Name) and exc.id in BROAD_EXCEPTION_NAMES:
        return f"except {exc.id}"
    if isinstance(exc, ast.Attribute) and exc.attr in BROAD_EXCEPTION_NAMES:
        return f"except {exc.attr}"
    return next((lbl for e in exc.elts if (lbl := _broad_except_label(e)) is not None), None) if isinstance(exc, ast.Tuple) else None


def _block_flow(stmts: Sequence[ast.stmt], ld: int) -> tuple[bool, bool]:
    esc = False
    for st in stmts:
        ft, se = _stmt_flow(st, ld)
        esc = esc or se
        if not ft:
            return (False, esc)
    return (True, esc)


def _stmt_flow(st: ast.stmt, ld: int) -> tuple[bool, bool]:
    if isinstance(st, ast.Raise): return (False, False)
    if isinstance(st, ast.Return): return (False, True)
    if isinstance(st, (ast.Break, ast.Continue)): return (False, ld == 0)
    if isinstance(st, ast.If):
        a, b = _block_flow(st.body, ld)
        c, d = _block_flow(st.orelse, ld) if st.orelse else (True, False)
        return (a or c, b or d)
    if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
        return (True, _block_flow(st.body, ld + 1)[1] or _block_flow(st.orelse, ld)[1])
    if isinstance(st, (ast.With, ast.AsyncWith)): return _block_flow(st.body, ld)
    if isinstance(st, (ast.Try, ast.TryStar)):
        ft, esc = _block_flow(st.body, ld)
        if st.orelse:
            eft, eesc = _block_flow(st.orelse, ld)
            ft, esc = ft and eft, esc or (ft and eesc)
        for h in st.handlers:
            hft, hesc = _block_flow(h.body, ld)
            ft, esc = ft or hft, esc or hesc
        if st.finalbody:
            fft, fesc = _block_flow(st.finalbody, ld)
            return (False, fesc) if not fft else (ft, esc or fesc)
        return (ft, esc)
    if isinstance(st, ast.Match):
        wc = any(c.guard is None and isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern is None for c in st.cases)
        fl = [_block_flow(c.body, ld) for c in st.cases]
        return ((not wc) or any(x[0] for x in fl), any(x[1] for x in fl))
    return (True, False)


def _check_no_silent_except_in_solvers(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule, viols, by_name = "no_silent_except_in_solvers", [], {m.name: m for m in modules}

    def _walk(node: ast.AST, fn: str | None, hits: list[tuple[int, str]]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for s in node.body:
                _walk(s, node.name, hits)
            return
        if isinstance(node, ast.ExceptHandler):
            if (lbl := _broad_except_label(node.type)) is not None and fn != "__del__" and any(_block_flow(node.body, 0)):
                hits.append((node.lineno, lbl))
            for s in node.body:
                _walk(s, fn, hits)
            return
        for ch in ast.iter_child_nodes(node):
            _walk(ch, fn, hits)

    for fname in SOLVER_CORE_NO_SILENT_EXCEPT_MODULES:
        if (mod := by_name.get(fname)) is None:
            viols.append(_v(rule, f"compiler/mesh_compiler/{fname}", 0, "expected SOLVER_CORE_NO_SILENT_EXCEPT_MODULES file is missing"))
        elif "except" in mod.source:
            hits: list[tuple[int, str]] = []
            _walk(mod.tree, None, hits)
            viols.extend(_v(rule, mod.rel_path, ln, f"silent broad '{lbl}' handler in solver/transducer core (catch a specific exception or re-raise)") for ln, lbl in sorted(hits))
    return _report(rule, len(SOLVER_CORE_NO_SILENT_EXCEPT_MODULES), viols, f"0 silent broad except handlers across {len(SOLVER_CORE_NO_SILENT_EXCEPT_MODULES)} core solver/transducer modules")


def _check_zero_duplicate_core_class_names(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule, checked = "zero_duplicate_core_class_names", 0
    viols: list[LintViolation] = []
    defs: dict[str, list[tuple[str, int]]] = {}
    for mod in modules:
        if not _is_test_mod(mod.name):
            checked += 1
            for st in mod.tree.body:
                if isinstance(st, ast.ClassDef) and not st.name.startswith("_"):
                    defs.setdefault(st.name, []).append((mod.rel_path, st.lineno))
    for nm in sorted(defs):
        locs = sorted(defs[nm])
        if len({p for p, _ in locs}) > 1:
            p0, ln0 = locs[0]
            viols.extend(_v(rule, dp, dln, f"duplicate top-level public class '{nm}' (also defined at {p0}:{ln0})") for dp, dln in locs[1:] if dp != p0)
    return _report(rule, checked, viols, f"0 duplicate top-level public class names across {checked} modules ({len(defs)} unique classes)")


def _check_dtype_hygiene_in_solvers(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule, viols, by_name = "dtype_hygiene_in_solvers", [], {m.name: m for m in modules}
    for fname in SOLVER_CORE_NO_SILENT_EXCEPT_MODULES:
        if (mod := by_name.get(fname)) is None:
            viols.append(_v(rule, f"compiler/mesh_compiler/{fname}", 0, "expected SOLVER_CORE_NO_SILENT_EXCEPT_MODULES file is missing"))
        else:
            viols.extend(_v(rule, mod.rel_path, ln, f"[{kind}] {msg}") for ln, _c, kind, msg in _lint_dtype_hygiene(mod))
    return _report(rule, len(SOLVER_CORE_NO_SILENT_EXCEPT_MODULES), viols, f"0 hand-tuned dtype casts or uncertified f16 compute bypasses across {len(SOLVER_CORE_NO_SILENT_EXCEPT_MODULES)} core solver/transducer modules")


def _check_zero_core_ir_backend_imports(modules: Sequence[_ModuleEntry]) -> RuleReport:
    rule, by_name = "zero_core_ir_backend_imports", {m.name: m for m in modules}
    viols: list[LintViolation] = []
    targets = sorted(CORE_HW_FREE_MODULES - {"vreg_verifier.py"})
    for fname in targets:
        if (mod := by_name.get(fname)) is None or _BACKEND_IMPORT_RE.search(mod.source) is None:
            continue
        for n in ast.walk(mod.tree):
            if isinstance(n, ast.Import):
                viols.extend(_v(rule, mod.rel_path, n.lineno, f"forbidden backend import '{a.name}' in hardware-free core IR module") for a in n.names if _is_backend_mod(a.name))
            elif isinstance(n, ast.ImportFrom):
                mname = n.module or ""
                if mname and _is_backend_mod(mname):
                    viols.append(_v(rule, mod.rel_path, n.lineno, f"forbidden backend import '{mname}' in hardware-free core IR module"))
                elif not mname:
                    viols.extend(_v(rule, mod.rel_path, n.lineno, f"forbidden backend import '{a.name}' in hardware-free core IR module") for a in n.names if _is_backend_mod(a.name))
    viols.sort(key=lambda v: (v.path, v.lineno, v.message))
    return _report(rule, len(targets), viols, f"0 backend imports across {len(targets)} core IR modules (observed={len(viols)}, ceiling=0)")


RETIRED_RDMA_LEGACY_FILES: tuple[str, ...] = (
    "mesh-graph.mm", "mesh-wcodec.h", "mesh-kvcodec.h", "mesh-graphflow.h",
    "mesh-simdt.h", "mesh-simdt-bwd.h", "mesh-inkling2-bwd.h", "mesh-agcache.h",
    "mesh-port-stats.h", "mesh-opt.h", "mesh-fwht-traits.h", "mesh-phase.mm",
    "mesh-tile-transfer.mm", "mesh-weight-stream.c", "mesh-coreml.m",
)


def _check_zero_retired_legacy_modules(repo_root: Path) -> RuleReport:
    rule, mc, rd = "zero_retired_legacy_modules", repo_root / "compiler" / "mesh_compiler", repo_root / "rdma"
    viols = [_v(rule, f"compiler/mesh_compiler/{f}", 0, f"retired legacy module '{f}' must not reappear in compiler/mesh_compiler/") for f in RETIRED_LEGACY_MODULES if (mc / f).exists()]
    viols.extend(_v(rule, f"rdma/{f}", 0, f"retired legacy RDMA file '{f}' must not reappear in rdma/") for f in RETIRED_RDMA_LEGACY_FILES if (rd / f).exists())
    total = len(RETIRED_LEGACY_MODULES) + len(RETIRED_RDMA_LEGACY_FILES)
    return _report(rule, total, viols, f"0 retired legacy modules present ({total} locked)")


def _check_monolith_loc_ratchet(modules: Sequence[_ModuleEntry], *, strict_ratchets: bool) -> RuleReport:
    rule, viols, slack, max_loc, max_f = "monolith_loc_ratchet", [], [], 0, ""
    for mod in modules:
        loc = mod.line_count
        if loc > max_loc:
            max_loc, max_f = loc, mod.name
        ceil = MONOLITH_LOC_BASELINES.get(mod.name, MONOLITH_LOC_DEFAULT_CEILING)
        if loc > ceil:
            viols.append(_v(rule, mod.rel_path, loc, f"module grew to {loc} LoC, exceeding ceiling={ceil} LoC", TIER_RATCHET))
        elif mod.name in MONOLITH_LOC_BASELINES and (loc <= MONOLITH_LOC_DEFAULT_CEILING or loc < ceil - MONOLITH_LOC_SLACK_MARGIN):
            slack.append(f"{mod.name}: {loc}/{ceil} LoC (can tighten ceiling by {ceil - loc} LoC)")
            if strict_ratchets:
                viols.append(_v(rule, mod.rel_path, loc, f"monolith LoC slack under --strict-ratchets: {loc} LoC < ceiling {ceil} LoC", TIER_RATCHET))
    return _report(rule, len(modules), viols, f"default cap={MONOLITH_LOC_DEFAULT_CEILING} LoC, {len(MONOLITH_LOC_BASELINES)} capped monoliths (largest={max_f}:{max_loc} LoC)", TIER_RATCHET, slack)


# ============================================================================
# Table-Driven Entry Point & CLI
# ============================================================================


def run_architecture_lint(*, repo_root: Path | None = None, strict_ratchets: bool = False, check_dispatch_closure: bool = True) -> ArchitectureLintReport:
    """Run all 22 architectural regression rules (21 hard_zero + 1 ratchet)."""
    t0 = time.perf_counter()
    root = (repo_root or default_repo_root()).resolve()
    mc_dir = root / "compiler" / "mesh_compiler"
    modules = [_ModuleEntry(p, root) for p in sorted(mc_dir.glob("*.py"))] if mc_dir.is_dir() else []

    rules: tuple[RuleReport, ...] = (
        _scan_modules("zero_numpy_imports", modules, include=lambda m: True, prefilter=lambda s: "numpy" in s, collect=_vis_numpy, detail="0 numpy imports across compiler/mesh_compiler/*.py"),
        _scan_modules("zero_raw_sasser_cubins", modules, include=lambda m: m.name not in RAW_SASSER_ALLOWLIST, prefilter=lambda s: "SasserProgram" in s, collect=_vis_sasser, detail="0 raw SasserProgram(...) calls outside sm120_vreg_ir.py"),
        _scan_modules("single_fx_lifter", modules, include=lambda m: m.name not in SINGLE_FX_LIFTER_ALLOWLIST, prefilter=lambda s: "call_function" in s, collect=_vis_fx_lifter, detail="single FX lifter (node.op == 'call_function' only in fx_lower.py)"),
        _scan_modules("no_sku_magic_outside_hardware_model", modules, include=lambda m: m.name not in SKU_MAGIC_ALLOWLIST, prefilter=lambda s: any(t in s for t in ("1792.0", "546.0", "sku_id", "rtx_5090")), collect=_vis_sku_magic, detail="0 hardcoded SKU/BW magic checks outside hardware_model.py"),
        _scan_modules("no_sm_count_magic_outside_hardware_model", modules, include=lambda m: m.name not in SM_COUNT_MAGIC_ALLOWLIST and not _is_test_mod(m.name), prefilter=lambda s: ("170" in s or "340" in s) and _SM_COUNT_RE.search(s) is not None, collect=_vis_sm_count, detail="0 hardcoded RTX 5090 SM-count literals (170/340) outside hardware_model.py"),
        _check_no_tmp_paths(modules, root),
        _check_mg_op_abi_parity(modules, root),
        _check_core_ir_no_torch_or_subprocess(modules),
        _check_closed_lowering_isa_dispatch(modules, check_dispatch_closure=check_dispatch_closure),
        _scan_modules("zero_direct_emitter_bypasses", modules, include=lambda m: m.name not in DIRECT_EMITTER_ALLOWLIST, prefilter=lambda s: ("to_sm120_cuda" in s or "air_metallib" in s) and _DIRECT_EMITTER_RE.search(s) is not None, collect=_vis_direct_emitter, detail="0 direct emitter bypasses outside solver_dispatch.py"),
        _scan_modules("zero_codec_unwrap_loops", modules, include=lambda m: m.name not in CODEC_UNWRAP_ALLOWLIST, prefilter=lambda s: all(t in s for t in ("while ", "isinstance", "DiagonalGauge", "OrthoWrap")), collect=_vis_codec_unwrap, detail="0 manual DiagonalGauge/OrthoWrap unwrap loops outside codec core"),
        _scan_modules("no_opt_in_solver_flags", modules, include=lambda m: m.name not in OPT_IN_SOLVER_FLAG_ALLOWLIST, prefilter=lambda s: any(f in s for f in FORBIDDEN_OPT_IN_SOLVER_FLAGS), collect=_vis_opt_in_flags, detail=f"0 opt-in solver shadow flags ({', '.join(sorted(FORBIDDEN_OPT_IN_SOLVER_FLAGS))})"),
        _scan_modules("zero_sm120_eager_fallbacks", modules, include=lambda m: m.name.startswith("sm120_"), prefilter=lambda s: _EAGER_TORCH_RE.search(s) is not None, collect=_vis_sm120_eager, detail="0 eager PyTorch compute ops across all sm120_*.py modules"),
        _check_no_silent_except_in_solvers(modules),
        _check_zero_duplicate_core_class_names(modules),
        _check_dtype_hygiene_in_solvers(modules),
        _check_zero_core_ir_backend_imports(modules),
        _scan_modules("no_policy_env_var_overrides", modules, include=lambda m: m.name not in POLICY_ENV_VAR_EXCLUDED_MODULES and not _is_test_mod(m.name), prefilter=lambda s: "environ" in s or "getenv" in s, collect=_vis_policy_env, detail=f"0 policy env-var overrides ({len(ALLOWED_LOCATOR_ENV_VARS)} locator keys allowlisted)"),
        _scan_modules("zero_combinatorial_codec_tables", modules, include=lambda m: m.name not in COMBINATORIAL_CODEC_ALLOWLIST, prefilter=lambda s: any(sym in s for sym in FORBIDDEN_COMBINATORIAL_CODEC_SYMBOLS), collect=_vis_combinatorial_codec_tables, detail="0 flat combinatorial codec tables/enums across compiler/mesh_compiler/*.py"),
        _scan_modules("zero_host_sync_collectives", modules, include=lambda m: m.name in HOST_SYNC_COLLECTIVE_MODULES, prefilter=lambda s: any(c in s for c in FORBIDDEN_HOST_SYNC_CALLS), collect=_vis_host_sync_collectives, detail="0 commit_and_wait/memmove host drains inside collective/transfer dispatch paths"),
        _check_zero_retired_legacy_modules(root),
        _check_monolith_loc_ratchet(modules, strict_ratchets=strict_ratchets),
    )
    return ArchitectureLintReport(all(r.ok for r in rules), rules, (time.perf_counter() - t0) * 1000.0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mesh_compiler.architecture_lint", description="Architectural regression linter for mesh_compiler and rdma/.")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--json", action="store_true", dest="emit_json")
    parser.add_argument("--strict-ratchets", action="store_true")
    parser.add_argument("--no-dispatch-closure", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_architecture_lint(repo_root=args.repo_root, strict_ratchets=bool(args.strict_ratchets), check_dispatch_closure=not bool(args.no_dispatch_closure))
    print(json.dumps(report.to_dict(), indent=2) if args.emit_json else report.format_table())
    return 0 if report.ok else 1


__all__ = [
    "ALLOWED_LOCATOR_ENV_VARS", "ArchitectureLintReport", "BACKEND_MODULE_EXACT",
    "BACKEND_MODULE_PREFIXES", "BROAD_EXCEPTION_NAMES", "CODEC_UNWRAP_ALLOWLIST",
    "COMBINATORIAL_CODEC_ALLOWLIST", "CORE_HW_FREE_MODULES", "CSRC_SOURCE_EXTENSIONS",
    "DIRECT_EMITTER_ALLOWLIST", "DIRECT_EMITTER_FUNCTIONS", "EAGER_TORCH_COMPUTE_OPS",
    "FORBIDDEN_COMBINATORIAL_CODEC_SYMBOLS", "FORBIDDEN_HOST_SYNC_CALLS",
    "FORBIDDEN_OPT_IN_SOLVER_FLAGS", "HOST_SYNC_COLLECTIVE_MODULES", "LintViolation",
    "MG_OP_DEF_ALLOWLIST", "MONOLITH_LOC_BASELINES", "MONOLITH_LOC_DEFAULT_CEILING",
    "MONOLITH_LOC_SLACK_MARGIN", "OPT_IN_SOLVER_FLAG_ALLOWLIST",
    "POLICY_ENV_VAR_EXCLUDED_MODULES", "RAW_SASSER_ALLOWLIST", "RDMA_SOURCE_EXTENSIONS",
    "RETIRED_LEGACY_MODULES", "RuleReport", "SINGLE_FX_LIFTER_ALLOWLIST",
    "SKU_MAGIC_ALLOWLIST", "SKU_MAGIC_COMPARE_STRINGS", "SKU_MAGIC_FLOATS",
    "SM_COUNT_MAGIC_ALLOWLIST", "SM_COUNT_MAGIC_INTS", "SOLVER_CORE_NO_SILENT_EXCEPT_MODULES",
    "TIER_HARD_ZERO", "TIER_RATCHET", "TMP_PATH_ALLOWLIST",
    "default_repo_root", "main", "run_architecture_lint",
]


if __name__ == "__main__":
    raise SystemExit(main())
