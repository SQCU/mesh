# SPDX-License-Identifier: Apache-2.0
"""Canonical Multi-Dtype-Per-Tensor Type Authority & Hard-Crash Emission Gate.

Single non-bypassable enforcement boundary shared by ``numerics_ir``
(``PassSynthesizeBlockSplitDomains`` -> ``PassVerifyTypedDomains``),
``sm120_einsum_backend``, and ``fx_metal``. Any emitted naive PyTorch float
buffer/tensor or un-stratified ``BF16``/``FP16``/``FP32`` IR value hard-crashes
immediately with ``EmittedNaiveDtypeForbiddenError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import torch


class EmittedNaiveDtypeForbiddenError(RuntimeError):
    """Hard-crash error raised on any naive PyTorch float buffer/tensor declaration or emission."""


NAIVE_PYTORCH_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.bfloat16, torch.float16, torch.float32, torch.float64}  # mesh-dtype-allow: guard denylist definition
)

# Matches rdma/mesh-graph.h: MG_DTYPE_BF16=0, MG_DTYPE_F16=1, MG_DTYPE_F32=2
NAIVE_MG_FLOAT_DTYPES: frozenset[int] = frozenset({0, 1, 2})

STRUCTURAL_SAFE_ROLES: frozenset[str] = frozenset(
    {"scale", "lse", "loss_scalar", "index", "mask", "scratch_accum"}
)

_FORBIDDEN_ATOMS: frozenset[str] = frozenset(
    {"BF16", "BFLOAT16", "FP16", "F16", "FLOAT16", "HALF", "FP32", "F32", "FLOAT32", "FLOAT", "FP64", "F64", "FLOAT64", "DOUBLE"}
)
_FORBIDDEN_BF16_DECLS: frozenset[str] = frozenset(
    {"BF16", "BFLOAT16", "TORCH.BFLOAT16", "FP16", "F16", "FLOAT16", "HALF", "TORCH.FLOAT16", "TORCH.HALF"}
)
CERTIFIED_NON_BF16_ATOM_NAMES: frozenset[str] = frozenset(
    {
        "FP8_E4M3", "NVFP4_E2M1", "FP4_E2M1", "NVFP4", "MXFP8",
        "INT8_SYM", "INT6_SYM", "INT4_SYM", "INT4_ASYM_ZP", "INT8", "INT6", "INT4",
        "HAD_INT8", "HAD_INT6", "HAD_INT4", "SEL2_HAD_INT4", "SEL2_HAD_INT6",
        "LUT4_16", "RVQ_27B", "BS46", "TURBOQUANT_4B", "INT4_RHT_ZP",
        "ROUTER_SUBSPACE_4B", "ROUTER_SUBSPACE_6B", "QJL_1B",
    }
)
_TRAILER_KEY_TOKENS: tuple[str, ...] = (
    "scale", "scales", "lse", "loss_scalar", "loss", "index", "indices", "mask", "scratch_accum", "page_table",
)


def _norm_atom(atom: Any) -> str:
    return atom.name.upper() if isinstance(atom, Enum) else str(atom).strip().upper()


def _is_certified_atom_name(name: str) -> bool:
    u = name.upper()
    if u in _FORBIDDEN_ATOMS:
        return False
    if u in CERTIFIED_NON_BF16_ATOM_NAMES:
        return True
    return u.startswith(("HAD_INT", "SEL2_", "SEL_TOP", "NVFP4", "MXFP8", "LUT", "RVQ", "KEQV_", "ROUTER_SUBSPACE", "FP8_", "FP4_", "INT4", "INT6", "INT8", "I4_", "I8_"))


def assert_no_bf16_declaration(dtype: Any, *, site: str = "") -> None:
    """Hard-crash immediately if compiler internals declare BF16/FP16 storage."""
    loc = f" at {site}" if site else ""
    if dtype in (torch.bfloat16, torch.float16):  # mesh-dtype-allow: guard denylist check
        raise EmittedNaiveDtypeForbiddenError(f"Forbidden naive PyTorch dtype `{dtype}`{loc}: dense BF16/FP16 is prohibited.")
    if isinstance(dtype, Enum):
        if dtype.name.upper() in ("BF16", "FP16", "F16", "FLOAT16", "BFLOAT16"):
            raise EmittedNaiveDtypeForbiddenError(f"Forbidden naive dtype enum `{type(dtype).__name__}.{dtype.name}`{loc}.")
        return
    if isinstance(dtype, str):
        if dtype.strip().upper() in _FORBIDDEN_BF16_DECLS:
            raise EmittedNaiveDtypeForbiddenError(f"Forbidden naive dtype string `{dtype!r}`{loc}.")
        return
    if isinstance(dtype, int) and not isinstance(dtype, bool) and dtype in (0, 1):
        raise EmittedNaiveDtypeForbiddenError(f"Forbidden naive MG_DTYPE code `{dtype}`{loc}.")


def _reject_naive_float_tensor(obj: Any, *, label: str) -> None:
    if isinstance(obj, torch.Tensor) and obj.dtype in NAIVE_PYTORCH_FLOAT_DTYPES:
        raise EmittedNaiveDtypeForbiddenError(
            f"Forbidden naive PyTorch float tensor `{label}` (dtype={obj.dtype}, shape={tuple(obj.shape)}): "
            "emitted buffers must be packed non-BF16 multi-dtype bytes."
        )


@dataclass(frozen=True)
class StratumBufferSpec:
    """One packed non-BF16 stratum inside a ``MultiDtypePackedBuffer``."""

    name: str
    atom: str
    col_start: int
    col_extent: int
    data: Any
    scales: Any = None
    scale_group: int = 64
    basis: str = "fwht64"

    def __post_init__(self) -> None:
        norm = _norm_atom(self.atom)
        if not _is_certified_atom_name(norm):
            raise EmittedNaiveDtypeForbiddenError(f"StratumBufferSpec({self.name!r}) forbids naive/uncertified atom `{self.atom!r}`.")
        object.__setattr__(self, "atom", norm)
        if int(self.col_extent) <= 0:
            raise ValueError(f"StratumBufferSpec({self.name!r}) requires col_extent > 0")
        _reject_naive_float_tensor(self.data, label=f"stratum[{self.name}].data")
        if isinstance(self.scales, torch.Tensor) and self.scales.dtype == torch.bfloat16:
            raise EmittedNaiveDtypeForbiddenError(f"StratumBufferSpec({self.name!r}).scales forbids naive torch.bfloat16.")


@dataclass(frozen=True)
class MultiDtypePackedBuffer:
    """First-class emitted buffer descriptor for a multi-dtype-per-tensor representation."""

    name: str
    logical_shape: tuple[int, ...]
    strata: tuple[StratumBufferSpec, ...]
    scale_trailers: tuple[Any, ...] = ()
    perm_indices: Any = None
    codec_label: str = ""
    meta: Any = None

    def __post_init__(self) -> None:
        if isinstance(self.strata, torch.Tensor):
            _reject_naive_float_tensor(self.strata, label=f"MultiDtypePackedBuffer({self.name!r}).strata")
            raise EmittedNaiveDtypeForbiddenError(f"MultiDtypePackedBuffer({self.name!r}) requires StratumBufferSpec tuple.")
        if not self.strata:
            raise EmittedNaiveDtypeForbiddenError(f"MultiDtypePackedBuffer({self.name!r}) cannot have empty strata.")
        for st in self.strata:
            if not isinstance(st, StratumBufferSpec):
                _reject_naive_float_tensor(st, label=f"MultiDtypePackedBuffer({self.name!r}).stratum")
                raise EmittedNaiveDtypeForbiddenError(f"MultiDtypePackedBuffer({self.name!r}) got invalid stratum {type(st).__name__}.")
            _reject_naive_float_tensor(st.data, label=f"{self.name}.{st.name}.data")
        _reject_naive_float_tensor(self.perm_indices, label=f"{self.name}.perm_indices")
        _reject_naive_float_tensor(self.meta, label=f"{self.name}.meta")
        for idx, tr in enumerate(self.scale_trailers):
            if isinstance(tr, torch.Tensor) and tr.dtype == torch.bfloat16:
                raise EmittedNaiveDtypeForbiddenError(f"MultiDtypePackedBuffer({self.name!r}).scale_trailers[{idx}] forbids BF16.")

    @property
    def distinct_atoms(self) -> frozenset[str]:
        return frozenset(st.atom for st in self.strata)

    @property
    def is_multi_stratum(self) -> bool:
        return len(self.distinct_atoms) >= 2


def _is_certified_mixed_domain(domain: Any) -> bool:
    strata = getattr(domain, "strata", None)
    if not strata:
        return False
    for st in strata:
        atom = getattr(st, "atom", None)
        if atom is None:
            codec = getattr(st, "codec", None)
            if codec is None or not _is_certified_codec_expr(codec):
                return False
            continue
        if not _is_certified_atom_name(_norm_atom(atom)):
            return False
    return True


def _is_certified_codec_expr(expr: Any) -> bool:
    if expr is None:
        return False
    cls = type(expr).__name__
    if cls == "CodecAtom":
        return _is_certified_atom_name(_norm_atom(getattr(expr, "kind", "")))
    if cls in ("DiagonalGauge", "OrthoWrap"):
        return _is_certified_codec_expr(getattr(expr, "inner", None))
    if cls == "WireCodecExpr":
        return _is_certified_codec_expr(getattr(expr, "payload", None))
    if cls == "KVCacheCodec":
        return _is_certified_codec_expr(getattr(expr, "hot", None)) and _is_certified_codec_expr(getattr(expr, "cold", None))
    if cls == "SparseOutlierSplit":
        return _is_certified_codec_expr(getattr(expr, "outlier", None)) and _is_certified_codec_expr(getattr(expr, "bulk", None))
    if cls == "BlockSplitSum":
        strata = getattr(expr, "strata", ())
        return bool(strata) and all(_is_certified_codec_expr(getattr(s, "codec", None)) for s in strata)
    if cls == "ResidualCode":
        return _is_certified_codec_expr(getattr(expr, "base", None)) and _is_certified_codec_expr(getattr(expr, "residual", None))
    if cls == "RecurrentCarryCodec":
        return _is_certified_codec_expr(getattr(expr, "base", None)) and _is_certified_codec_expr(getattr(expr, "carry", None))
    if cls == "SubspaceSplitSum":
        return _is_certified_codec_expr(getattr(expr, "subspace", None)) and _is_certified_codec_expr(getattr(expr, "complement", None))
    return False


def _is_trailer_name(name: str) -> bool:
    low = name.strip().lower()
    if low in STRUCTURAL_SAFE_ROLES:
        return True
    parts = [p for p in low.replace("-", "_").replace(".", "_").split("_") if p]
    return any(tok in parts for tok in _TRAILER_KEY_TOKENS)


def is_certified_multi_dtype_value(val: Any) -> bool:
    """Return True ONLY if ``val`` is structural non-float metadata OR certified multi-dtype-per-tensor."""
    if isinstance(val, MultiDtypePackedBuffer):
        return bool(val.strata) and all(
            _is_certified_atom_name(st.atom)
            and not (isinstance(st.data, torch.Tensor) and st.data.dtype in NAIVE_PYTORCH_FLOAT_DTYPES)
            for st in val.strata
        )
    if isinstance(val, StratumBufferSpec):
        return _is_certified_atom_name(val.atom) and not (
            isinstance(val.data, torch.Tensor) and val.data.dtype in NAIVE_PYTORCH_FLOAT_DTYPES
        )
    if isinstance(val, torch.Tensor):
        return val.dtype not in NAIVE_PYTORCH_FLOAT_DTYPES
    if isinstance(val, dict):
        if str(val.get("role", "")).strip().lower() in STRUCTURAL_SAFE_ROLES:
            return True
        dt = val.get("dtype")
        if isinstance(dt, torch.dtype) and dt not in NAIVE_PYTORCH_FLOAT_DTYPES:
            return True
        if isinstance(dt, int) and not isinstance(dt, bool) and dt not in NAIVE_MG_FLOAT_DTYPES:
            return True
        if isinstance(dt, str) and dt.strip().lower() in ("uint8", "int8", "int32", "int64", "uint32", "i32", "u32", "bool"):
            return True
        if _is_certified_mixed_domain(val.get("block_split_domain") or val.get("mixed_domain")):
            return True
        if _is_certified_codec_expr(val.get("codec_expr")):
            return True
        strata = val.get("packed_strata") or val.get("strata")
        if strata and all(is_certified_multi_dtype_value(s) for s in strata):
            return True
        sc = val.get("storage_codec") or val.get("codec") or val.get("codec_id")
        return sc is not None and _is_certified_atom_name(_norm_atom(sc))

    if hasattr(val, "mg_dtype") and hasattr(val, "shape"):
        mg_dtype = int(getattr(val, "mg_dtype"))
        if mg_dtype not in NAIVE_MG_FLOAT_DTYPES or int(getattr(val, "buf_kind", -1)) == 5:
            return True
        if str(getattr(val, "role", "") or "").strip().lower() in STRUCTURAL_SAFE_ROLES:
            return True
        dims = tuple(int(d) for d in (getattr(val, "shape", ()) or ()))
        if len(dims) == 0 or math.prod(dims) <= 1:
            return True
        if len(dims) <= 1 and _is_trailer_name(str(getattr(val, "name", "") or "")) and mg_dtype != 0:
            return True
        if _is_certified_mixed_domain(getattr(val, "block_split_domain", None) or getattr(val, "mixed_domain", None)):
            return True
        packed_strata = getattr(val, "packed_strata", None)
        if packed_strata and all(is_certified_multi_dtype_value(s) for s in packed_strata):
            return True
        if _is_certified_codec_expr(getattr(val, "codec_expr", None)):
            return True
        sc = getattr(val, "storage_codec", None)
        if sc is not None and _is_certified_atom_name(_norm_atom(sc)):
            return True
        cid = getattr(val, "codec_id", None)
        return isinstance(cid, str) and bool(cid) and _is_certified_atom_name(cid)

    return _is_certified_mixed_domain(val) or _is_certified_codec_expr(val)


def _is_admitted_scalar_or_trailer_tensor(t: torch.Tensor, key: str) -> bool:
    if t.dtype not in NAIVE_PYTORCH_FLOAT_DTYPES:
        return True
    if t.dtype == torch.bfloat16:
        return False
    return t.ndim == 0 or (t.ndim == 1 and (t.numel() <= 1 or _is_trailer_name(key)))


def _iter_named_items(container: Any, prefix: str) -> list[tuple[str, Any]]:
    if container is None:
        return []
    if isinstance(container, dict):
        items: list[tuple[str, Any]] = []
        for k, v in container.items():
            key = str(k)
            if isinstance(v, dict) and any(
                f in v for f in ("role", "dtype", "storage_codec", "codec", "codec_id", "block_split_domain", "mixed_domain", "packed_strata", "strata")
            ):
                items.append((key, v))
            elif isinstance(v, (dict, list, tuple)) and not isinstance(v, MultiDtypePackedBuffer):
                items.extend(_iter_named_items(v, f"{prefix}.{key}"))
            else:
                items.append((key, v))
        return items
    if isinstance(container, (list, tuple)):
        out: list[tuple[str, Any]] = []
        for idx, v in enumerate(container):
            out.extend(_iter_named_items(v, f"{prefix}[{idx}]"))
        return out
    return [(prefix, container)]


def verify_no_naive_pytorch_dtype_emissions(
    *,
    ir_graph: Any = None,
    emitted_buffers: Any = None,
    emitted_outputs: Any = None,
    context: str = "compiled_program",
) -> dict[str, int]:
    """Non-bypassable hard-crash gate rejecting any naive PyTorch float dtype emission."""
    checked_values = checked_buffers = checked_outputs = multi_dtype_certified = 0
    violations: list[str] = []

    if ir_graph is not None:
        values = getattr(ir_graph, "values", None)
        for name, val in (values.items() if isinstance(values, dict) else ()):
            checked_values += 1
            if is_certified_multi_dtype_value(val):
                sc = getattr(val, "storage_codec", None)
                dom = getattr(val, "block_split_domain", None) or getattr(val, "mixed_domain", None)
                if _is_certified_mixed_domain(dom) or _is_certified_codec_expr(getattr(val, "codec_expr", None)) or (sc is not None and _is_certified_atom_name(_norm_atom(sc))):
                    multi_dtype_certified += 1
            else:
                violations.append(
                    f"IRValue({name!r}, shape={getattr(val, 'shape', None)}, mg_dtype={getattr(val, 'mg_dtype', None)}, storage_codec={getattr(val, 'storage_codec', None)})"
                )

    for bucket, container in (("buffer", emitted_buffers), ("output", emitted_outputs)):
        for key, item in _iter_named_items(container, bucket):
            if bucket == "buffer":
                checked_buffers += 1
            else:
                checked_outputs += 1
            if isinstance(item, MultiDtypePackedBuffer):
                if is_certified_multi_dtype_value(item):
                    multi_dtype_certified += 1
                else:
                    violations.append(f"{bucket}[{key}]: uncertified MultiDtypePackedBuffer({item.name!r})")
            elif isinstance(item, torch.Tensor):
                if item.dtype in NAIVE_PYTORCH_FLOAT_DTYPES:
                    if not _is_admitted_scalar_or_trailer_tensor(item, key):
                        violations.append(f"{bucket}[{key}]: naive PyTorch tensor dtype={item.dtype}, shape={tuple(item.shape)}")
                elif item.dtype in (torch.uint8, torch.int8, torch.uint32, getattr(torch, "float8_e4m3fn", torch.uint8)):
                    multi_dtype_certified += 1
            elif isinstance(item, dict) or (hasattr(item, "mg_dtype") and hasattr(item, "shape")):
                if is_certified_multi_dtype_value(item):
                    if not (isinstance(item, dict) and str(item.get("role", "")).strip().lower() in STRUCTURAL_SAFE_ROLES):
                        multi_dtype_certified += 1
                else:
                    violations.append(f"{bucket}[{key}]: uncertified {type(item).__name__}({getattr(item, 'name', key)!r})")

    if violations:
        detail = "; ".join(violations[:8])
        more = f" (+{len(violations) - 8} more)" if len(violations) > 8 else ""
        raise EmittedNaiveDtypeForbiddenError(
            f"[{context}] HARD-CRASH EMISSION GATE VIOLATION ({len(violations)} naive dtype emission(s)): {detail}{more}."
        )
    return {
        "checked_values": checked_values,
        "checked_buffers": checked_buffers,
        "checked_outputs": checked_outputs,
        "multi_dtype_certified": multi_dtype_certified,
    }


__all__ = [
    "CERTIFIED_NON_BF16_ATOM_NAMES",
    "EmittedNaiveDtypeForbiddenError",
    "MultiDtypePackedBuffer",
    "NAIVE_MG_FLOAT_DTYPES",
    "NAIVE_PYTORCH_FLOAT_DTYPES",
    "STRUCTURAL_SAFE_ROLES",
    "StratumBufferSpec",
    "assert_no_bf16_declaration",
    "is_certified_multi_dtype_value",
    "verify_no_naive_pytorch_dtype_emissions",
]
