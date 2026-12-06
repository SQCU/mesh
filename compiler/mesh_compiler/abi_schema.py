# SPDX-License-Identifier: Apache-2.0
"""Canonical Cross-Language ABI Schema & Generator (SM120 CUDA <-> Metal 4 <-> Python).

Single source of truth for Phase 0 of ``docs/compiler-plt-abi-sow.md``:
  - Shared wire-codec, index-mode, monoid-op, tile-flag, graph-op, and EW sub-op enums.
  - Non-overlapping 32-bit ``Sm120OpDesc.flags`` bitfield layouts with range-checked
    packers/unpackers and FWHT soundness enforcement.
  - LP64 POD FFI descriptor layouts (``sizeof`` + per-field ``offsetof``) driving both
    Python ``ctypes.Structure`` classes and generated C/C++ headers:
      * ``compiler/mesh_compiler/csrc/sm120_tile_abi.h``
      * ``rdma/mesh-tile-abi-check.h``
  - Sub-100ms cross-language drift verifier (``verify_cross_language_abi()``).

Pure Python stdlib only (zero ``torch`` / ``numpy`` imports).
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Any


# ============================================================================
# 1. Canonical Cross-Silicon Enums (SM120 CUDA <-> Apple Metal 4)
# ============================================================================


class TileWireCodec(IntEnum):
    """Canonical wire-codec IDs shared across SM120 CUDA and Metal 4."""

    RAW_U8 = 0
    BF16 = 1
    HAD8 = 2
    HAD6_PK = 3


class TileIndexMode(IntEnum):
    """Canonical row-indexing modes shared across SM120 CUDA and Metal 4."""

    CONTIG = 0
    GATHER = 1
    SCATTER = 2


class TileMonoidOp(IntEnum):
    """Canonical C0/C1/C2 tile-fold monoid ops (lockstep SM120 <-> Metal 4)."""

    OVERWRITE = 0
    C0_ADD = 1
    C1_ONLINE_SOFTMAX = 2
    C2_AFFINE_SCAN = 3
    C0_MAX = 4
    C0_MIN = 5
    C1_WELFORD = 6
    C1_ONLINE_LSE = 7


class TileFlags(IntFlag):
    """Canonical tile-transport flags.

    Bits ``[3:0]`` are lockstep across SM120 CUDA and Metal 4.
    Bits ``4`` and ``16`` are Metal 4 extensions with zero overlap.
    """

    NONE = 0
    LSE_BASE_E = 1 << 0
    SKIP_FWHT = 1 << 1
    C2_LOCAL_LEFT = 1 << 2
    C2_DIAG_GAIN = 1 << 3
    AUX_WELFORD3 = 1 << 4
    SPIN_WAIT = 1 << 16


SM120_TILE_FLAGS_MASK: int = 0xF
NON_FWHT_MONOID_OPS: frozenset[int] = frozenset(
    {int(TileMonoidOp.C0_MAX), int(TileMonoidOp.C0_MIN)}
)


class Sm120GraphOpKind(IntEnum):
    """Canonical native whole-graph executor op kinds (``sm120_graph_exec.cu``)."""

    LINEAR = 1
    CONTRACT = 2
    GATE_UP_ACT = 3
    RMS_NORM = 4
    CROSSING_SUM_NORM = 5
    HEAD_NORM_ROPE = 6
    ELEMENTWISE = 7
    EMBEDDING = 8
    GATHER_ROWS = 9
    CONCAT = 10
    TRANSPOSE = 11
    ZERO_F32 = 12
    FA4_BF16 = 13
    DRAFT_GATHER_GQA_FWD = 14
    LM_HEAD_TOPK_CE_BWD = 15
    OPT_ADAMW = 16
    OPT_MUON_NS = 17
    CONTRACT_FP8 = 18
    PACK_DOMAIN = 19
    FA4_TYPED = 20
    CONTRACT_MIXED_NVFP4 = 21
    TILE_PUBLISH = 22
    TILE_AWAIT_FOLD = 23
    STREAM_JOIN = 24
    NIC_PUBLISH = 25
    NIC_AWAIT_FOLD = 26
    CU_FUNCTION = 27


class Sm120EwSubOp(IntEnum):
    """Canonical native elementwise sub-ops (0..15 match MG_EW_*, 16..24 extended)."""

    ADD = 0
    MUL = 1
    SCALE = 2
    ADD_SCALE = 3
    GELU = 4
    SILU = 5
    RELU = 6
    COPY = 7
    MUL_SLICE = 8
    RES_SCALE = 9
    TANH = 10
    SOFTCAP = 11
    SIGMOID = 12
    SUB = 13
    ADD_CONST = 14
    RSUB_CONST = 15
    DIV = 16
    EXP = 17
    RSQRT = 18
    NEG = 19
    CLAMP = 20
    SILU_MUL = 21
    GELU_MUL = 22
    CAST_BF16_F32 = 23
    CAST_F32_BF16 = 24


# Flat backwards-compatible integer constants (SM120)
SM120_TILE_CODEC_RAW_U8 = int(TileWireCodec.RAW_U8)
SM120_TILE_CODEC_BF16 = int(TileWireCodec.BF16)
SM120_TILE_CODEC_HAD8 = int(TileWireCodec.HAD8)
SM120_TILE_CODEC_HAD6_PK = int(TileWireCodec.HAD6_PK)

SM120_TILE_IDX_CONTIG = int(TileIndexMode.CONTIG)
SM120_TILE_IDX_GATHER = int(TileIndexMode.GATHER)
SM120_TILE_IDX_SCATTER = int(TileIndexMode.SCATTER)

SM120_TILE_MONOID_OVERWRITE = int(TileMonoidOp.OVERWRITE)
SM120_TILE_MONOID_C0_ADD = int(TileMonoidOp.C0_ADD)
SM120_TILE_MONOID_C1_ONLINE_SOFTMAX = int(TileMonoidOp.C1_ONLINE_SOFTMAX)
SM120_TILE_MONOID_C2_AFFINE_SCAN = int(TileMonoidOp.C2_AFFINE_SCAN)
SM120_TILE_MONOID_C0_MAX = int(TileMonoidOp.C0_MAX)
SM120_TILE_MONOID_C0_MIN = int(TileMonoidOp.C0_MIN)
SM120_TILE_MONOID_C1_WELFORD = int(TileMonoidOp.C1_WELFORD)
SM120_TILE_MONOID_C1_ONLINE_LSE = int(TileMonoidOp.C1_ONLINE_LSE)

SM120_TILE_FLAG_LSE_BASE_E = int(TileFlags.LSE_BASE_E)
SM120_TILE_FLAG_SKIP_FWHT = int(TileFlags.SKIP_FWHT)
SM120_TILE_FLAG_C2_LOCAL_LEFT = int(TileFlags.C2_LOCAL_LEFT)
SM120_TILE_FLAG_C2_DIAG_GAIN = int(TileFlags.C2_DIAG_GAIN)

# Flat backwards-compatible integer constants (Metal 4 lockstep mirror)
MG_TILE_CODEC_BF16 = int(TileWireCodec.BF16)
MG_TILE_CODEC_HAD8 = int(TileWireCodec.HAD8)
MG_TILE_CODEC_HAD6_PK = int(TileWireCodec.HAD6_PK)

MG_TILE_IDX_CONTIG = int(TileIndexMode.CONTIG)
MG_TILE_IDX_GATHER = int(TileIndexMode.GATHER)
MG_TILE_IDX_SCATTER = int(TileIndexMode.SCATTER)

MG_TILE_MONOID_OVERWRITE = int(TileMonoidOp.OVERWRITE)
MG_TILE_MONOID_C0_ADD = int(TileMonoidOp.C0_ADD)
MG_TILE_MONOID_C1_ONLINE_SOFTMAX = int(TileMonoidOp.C1_ONLINE_SOFTMAX)
MG_TILE_MONOID_C2_AFFINE_SCAN = int(TileMonoidOp.C2_AFFINE_SCAN)
MG_TILE_MONOID_C0_MAX = int(TileMonoidOp.C0_MAX)
MG_TILE_MONOID_C0_MIN = int(TileMonoidOp.C0_MIN)
MG_TILE_MONOID_C1_WELFORD = int(TileMonoidOp.C1_WELFORD)
MG_TILE_MONOID_C1_ONLINE_LSE = int(TileMonoidOp.C1_ONLINE_LSE)

MG_TILE_FLAG_LSE_BASE_E = int(TileFlags.LSE_BASE_E)
MG_TILE_FLAG_SKIP_FWHT = int(TileFlags.SKIP_FWHT)
MG_TILE_FLAG_C2_LOCAL_LEFT = int(TileFlags.C2_LOCAL_LEFT)
MG_TILE_FLAG_C2_DIAG_GAIN = int(TileFlags.C2_DIAG_GAIN)
MG_TILE_FLAG_AUX_WELFORD3 = int(TileFlags.AUX_WELFORD3)
MG_TILE_FLAG_SPIN_WAIT = int(TileFlags.SPIN_WAIT)

# Flat SM120 graph op constants (1..27)
SM120_GRAPH_OP_LINEAR = int(Sm120GraphOpKind.LINEAR)
SM120_GRAPH_OP_CONTRACT = int(Sm120GraphOpKind.CONTRACT)
SM120_GRAPH_OP_GATE_UP_ACT = int(Sm120GraphOpKind.GATE_UP_ACT)
SM120_GRAPH_OP_RMS_NORM = int(Sm120GraphOpKind.RMS_NORM)
SM120_GRAPH_OP_CROSSING_SUM_NORM = int(Sm120GraphOpKind.CROSSING_SUM_NORM)
SM120_GRAPH_OP_HEAD_NORM_ROPE = int(Sm120GraphOpKind.HEAD_NORM_ROPE)
SM120_GRAPH_OP_ELEMENTWISE = int(Sm120GraphOpKind.ELEMENTWISE)
SM120_GRAPH_OP_EMBEDDING = int(Sm120GraphOpKind.EMBEDDING)
SM120_GRAPH_OP_GATHER_ROWS = int(Sm120GraphOpKind.GATHER_ROWS)
SM120_GRAPH_OP_CONCAT = int(Sm120GraphOpKind.CONCAT)
SM120_GRAPH_OP_TRANSPOSE = int(Sm120GraphOpKind.TRANSPOSE)
SM120_GRAPH_OP_ZERO_F32 = int(Sm120GraphOpKind.ZERO_F32)
SM120_GRAPH_OP_FA4_BF16 = int(Sm120GraphOpKind.FA4_BF16)
SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD = int(Sm120GraphOpKind.DRAFT_GATHER_GQA_FWD)
SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD = int(Sm120GraphOpKind.LM_HEAD_TOPK_CE_BWD)
SM120_GRAPH_OP_OPT_ADAMW = int(Sm120GraphOpKind.OPT_ADAMW)
SM120_GRAPH_OP_OPT_MUON_NS = int(Sm120GraphOpKind.OPT_MUON_NS)
SM120_GRAPH_OP_CONTRACT_FP8 = int(Sm120GraphOpKind.CONTRACT_FP8)
SM120_GRAPH_OP_PACK_DOMAIN = int(Sm120GraphOpKind.PACK_DOMAIN)
SM120_GRAPH_OP_FA4_TYPED = int(Sm120GraphOpKind.FA4_TYPED)
SM120_GRAPH_OP_CONTRACT_MIXED_NVFP4 = int(Sm120GraphOpKind.CONTRACT_MIXED_NVFP4)
SM120_GRAPH_OP_TILE_PUBLISH = int(Sm120GraphOpKind.TILE_PUBLISH)
SM120_GRAPH_OP_TILE_AWAIT_FOLD = int(Sm120GraphOpKind.TILE_AWAIT_FOLD)
SM120_GRAPH_OP_STREAM_JOIN = int(Sm120GraphOpKind.STREAM_JOIN)
SM120_GRAPH_OP_NIC_PUBLISH = int(Sm120GraphOpKind.NIC_PUBLISH)
SM120_GRAPH_OP_NIC_AWAIT_FOLD = int(Sm120GraphOpKind.NIC_AWAIT_FOLD)
SM120_GRAPH_OP_CU_FUNCTION = int(Sm120GraphOpKind.CU_FUNCTION)

# Flat SM120 EW sub-op constants (0..24)
SM120_EW_ADD = int(Sm120EwSubOp.ADD)
SM120_EW_MUL = int(Sm120EwSubOp.MUL)
SM120_EW_SCALE = int(Sm120EwSubOp.SCALE)
SM120_EW_ADD_SCALE = int(Sm120EwSubOp.ADD_SCALE)
SM120_EW_GELU = int(Sm120EwSubOp.GELU)
SM120_EW_SILU = int(Sm120EwSubOp.SILU)
SM120_EW_RELU = int(Sm120EwSubOp.RELU)
SM120_EW_COPY = int(Sm120EwSubOp.COPY)
SM120_EW_MUL_SLICE = int(Sm120EwSubOp.MUL_SLICE)
SM120_EW_RES_SCALE = int(Sm120EwSubOp.RES_SCALE)
SM120_EW_TANH = int(Sm120EwSubOp.TANH)
SM120_EW_SOFTCAP = int(Sm120EwSubOp.SOFTCAP)
SM120_EW_SIGMOID = int(Sm120EwSubOp.SIGMOID)
SM120_EW_SUB = int(Sm120EwSubOp.SUB)
SM120_EW_ADD_CONST = int(Sm120EwSubOp.ADD_CONST)
SM120_EW_RSUB_CONST = int(Sm120EwSubOp.RSUB_CONST)
SM120_EW_DIV = int(Sm120EwSubOp.DIV)
SM120_EW_EXP = int(Sm120EwSubOp.EXP)
SM120_EW_RSQRT = int(Sm120EwSubOp.RSQRT)
SM120_EW_NEG = int(Sm120EwSubOp.NEG)
SM120_EW_CLAMP = int(Sm120EwSubOp.CLAMP)
SM120_EW_SILU_MUL = int(Sm120EwSubOp.SILU_MUL)
SM120_EW_GELU_MUL = int(Sm120EwSubOp.GELU_MUL)
SM120_EW_CAST_BF16_F32 = int(Sm120EwSubOp.CAST_BF16_F32)
SM120_EW_CAST_F32_BF16 = int(Sm120EwSubOp.CAST_F32_BF16)

SM120_GRAPH_NON_TILE_JOIN_BIT: int = 30
SM120_GRAPH_MAX_AUX_STREAMS: int = 7
SM120_CU_FUNC_FLAG_BIND_SLOTS: int = 1 << 0
SM120_CU_FUNC_MAX_PARAMS: int = 64

# Canonical string -> enum resolvers (single source of truth)
_WIRE_CODEC_STR_MAP: dict[str, TileWireCodec] = {
    "raw_u8": TileWireCodec.RAW_U8,
    "bf16": TileWireCodec.BF16,
    "had8": TileWireCodec.HAD8,
    "had8_gather": TileWireCodec.HAD8,
    "had_int8": TileWireCodec.HAD8,
    "had_int8_wire_v1": TileWireCodec.HAD8,
    "had6_pk": TileWireCodec.HAD6_PK,
    "had_int6_pk": TileWireCodec.HAD6_PK,
    "had_int6_wire_v1": TileWireCodec.HAD6_PK,
}

_INDEX_MODE_STR_MAP: dict[str, TileIndexMode] = {
    "contig": TileIndexMode.CONTIG,
    "contiguous": TileIndexMode.CONTIG,
    "gather": TileIndexMode.GATHER,
    "scatter": TileIndexMode.SCATTER,
}

_MONOID_OP_STR_MAP: dict[str, TileMonoidOp] = {
    "overwrite": TileMonoidOp.OVERWRITE,
    "add": TileMonoidOp.C0_ADD,
    "sum": TileMonoidOp.C0_ADD,
    "c0_add": TileMonoidOp.C0_ADD,
    "c0_sum": TileMonoidOp.C0_ADD,
    "online_softmax": TileMonoidOp.C1_ONLINE_SOFTMAX,
    "c1_online_softmax": TileMonoidOp.C1_ONLINE_SOFTMAX,
    "affine_scan": TileMonoidOp.C2_AFFINE_SCAN,
    "c2_affine_scan": TileMonoidOp.C2_AFFINE_SCAN,
    "matrix_scan": TileMonoidOp.C2_AFFINE_SCAN,
    "c2_matrix_scan": TileMonoidOp.C2_AFFINE_SCAN,
    "max": TileMonoidOp.C0_MAX,
    "c0_max": TileMonoidOp.C0_MAX,
    "min": TileMonoidOp.C0_MIN,
    "c0_min": TileMonoidOp.C0_MIN,
    "welford": TileMonoidOp.C1_WELFORD,
    "c1_welford": TileMonoidOp.C1_WELFORD,
    "online_lse": TileMonoidOp.C1_ONLINE_LSE,
    "c1_online_lse": TileMonoidOp.C1_ONLINE_LSE,
}


def resolve_tile_wire_codec(
    codec: str | int,
    *,
    allow_raw_u8: bool = True,
    strict: bool = False,
) -> TileWireCodec:
    """Resolve a wire-codec name or int to ``TileWireCodec``."""
    if isinstance(codec, int) and not isinstance(codec, bool):
        val = TileWireCodec(int(codec))
        if not allow_raw_u8 and val == TileWireCodec.RAW_U8:
            raise ValueError("RAW_U8 wire codec is not valid for Metal 4 tile transfer")
        return val
    key = str(codec).strip().lower()
    if key in _WIRE_CODEC_STR_MAP:
        val = _WIRE_CODEC_STR_MAP[key]
        if not allow_raw_u8 and val == TileWireCodec.RAW_U8:
            raise ValueError("RAW_U8 wire codec is not valid for Metal 4 tile transfer")
        return val
    if strict:
        raise ValueError(f"Unsupported wire_codec={codec!r}")
    return TileWireCodec.BF16


def resolve_tile_index_mode(mode: str | int, *, strict: bool = False) -> TileIndexMode:
    """Resolve an index-mode name or int to ``TileIndexMode``."""
    if isinstance(mode, int) and not isinstance(mode, bool):
        return TileIndexMode(int(mode))
    key = str(mode).strip().lower()
    if key in _INDEX_MODE_STR_MAP:
        return _INDEX_MODE_STR_MAP[key]
    if strict:
        raise ValueError(f"Unsupported index_mode={mode!r}")
    return TileIndexMode.CONTIG


def resolve_tile_monoid_op(
    monoid: str | int,
    *,
    default: TileMonoidOp = TileMonoidOp.C0_ADD,
    strict: bool = False,
) -> TileMonoidOp:
    """Resolve a monoid-op name or int to ``TileMonoidOp``."""
    if isinstance(monoid, int) and not isinstance(monoid, bool):
        return TileMonoidOp(int(monoid))
    key = str(monoid).strip().lower()
    if key in _MONOID_OP_STR_MAP:
        return _MONOID_OP_STR_MAP[key]
    if strict:
        raise ValueError(f"Unsupported monoid_op={monoid!r}")
    return default


# ============================================================================
# 2. Non-Overlapping Bitfield Schema & Range-Checked Packers/Unpackers
# ============================================================================


@dataclass(frozen=True)
class BitFieldSpec:
    """Typed bitfield slice inside a 32-bit ABI control word."""

    name: str
    lsb: int
    width: int
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("BitFieldSpec.name must be non-empty")
        if self.lsb < 0 or self.width < 1 or (self.lsb + self.width) > 32:
            raise ValueError(
                f"BitFieldSpec {self.name!r} out of 32-bit bounds: "
                f"lsb={self.lsb}, width={self.width}"
            )

    @property
    def msb(self) -> int:
        return self.lsb + self.width - 1

    @property
    def mask(self) -> int:
        return (1 << self.width) - 1

    @property
    def shifted_mask(self) -> int:
        return self.mask << self.lsb

    @property
    def max_value(self) -> int:
        return self.mask


@dataclass(frozen=True)
class BitFieldLayout:
    """Compile-time verified non-overlapping 32-bit control-word layout."""

    name: str
    fields: tuple[BitFieldSpec, ...]
    total_bits: int = 32

    def __post_init__(self) -> None:
        if self.total_bits <= 0 or self.total_bits > 32:
            raise ValueError(f"Invalid total_bits={self.total_bits}")
        used_mask = 0
        seen: dict[str, BitFieldSpec] = {}
        for f in self.fields:
            if f.name in seen:
                raise ValueError(
                    f"Duplicate field {f.name!r} in BitFieldLayout {self.name!r}"
                )
            if f.msb >= self.total_bits:
                raise ValueError(
                    f"Field {f.name!r} [{f.msb}:{f.lsb}] exceeds {self.total_bits} bits "
                    f"in {self.name!r}"
                )
            overlap = used_mask & f.shifted_mask
            if overlap != 0:
                colliding = [
                    other.name
                    for other in seen.values()
                    if (other.shifted_mask & f.shifted_mask) != 0
                ]
                raise ValueError(
                    f"BitFieldLayout {self.name!r} bit overlap on field {f.name!r} "
                    f"[{f.msb}:{f.lsb}] with {colliding} (overlap_mask=0x{overlap:08X})"
                )
            used_mask |= f.shifted_mask
            seen[f.name] = f

    @property
    def used_mask(self) -> int:
        m = 0
        for f in self.fields:
            m |= f.shifted_mask
        return m

    def field(self, name: str) -> BitFieldSpec:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(f"Unknown field {name!r} in BitFieldLayout {self.name!r}")

    def pack(self, **values: int | bool) -> int:
        by_name = {f.name: f for f in self.fields}
        unknown = set(values) - set(by_name)
        if unknown:
            raise KeyError(
                f"Unknown fields {sorted(unknown)} for BitFieldLayout {self.name!r}"
            )
        word = 0
        for name, raw in values.items():
            spec = by_name[name]
            if isinstance(raw, bool):
                if spec.width != 1:
                    raise TypeError(
                        f"Field {self.name}.{name} has width={spec.width}, cannot pass bool"
                    )
                val = 1 if raw else 0
            else:
                val = int(raw)
            if val < 0 or val > spec.max_value:
                raise ValueError(
                    f"Field {self.name}.{name} value {val} out of range [0, {spec.max_value}]"
                )
            word |= (val & spec.mask) << spec.lsb
        return word

    def unpack(self, word: int) -> dict[str, int]:
        u = int(word) & 0xFFFFFFFF
        return {f.name: (u >> f.lsb) & f.mask for f in self.fields}


SM120_TILE_PUBLISH_FLAGS_LAYOUT = BitFieldLayout(
    name="Sm120TilePublishOpFlags",
    fields=(
        BitFieldSpec("wire_codec", 0, 4, "Sm120TileWireCodec"),
        BitFieldSpec("index_mode", 4, 4, "Sm120TileIndexMode"),
        BitFieldSpec("vc_id", 8, 8, "Virtual channel ID (0..255)"),
        BitFieldSpec("tile_flags", 16, 4, "Sm120TileFlags (bits 0..3)"),
        BitFieldSpec("stream_lane", 24, 3, "Aux CUDA stream lane (0=main, 1..7=aux)"),
        BitFieldSpec("explicit_join", 27, 1, "Join aux stream immediately after op"),
    ),
)

SM120_TILE_FOLD_FLAGS_LAYOUT = BitFieldLayout(
    name="Sm120TileFoldOpFlags",
    fields=(
        BitFieldSpec("wire_codec", 0, 4, "Sm120TileWireCodec"),
        BitFieldSpec("index_mode", 4, 4, "Sm120TileIndexMode"),
        BitFieldSpec("monoid_op", 8, 4, "Sm120TileMonoidOp"),
        BitFieldSpec("vc_id", 12, 8, "Virtual channel ID (0..255)"),
        BitFieldSpec("tile_flags", 20, 4, "Sm120TileFlags (bits 0..3)"),
        BitFieldSpec("stream_lane", 24, 3, "Aux CUDA stream lane (0=main, 1..7=aux)"),
        BitFieldSpec("explicit_join", 27, 1, "Join aux stream immediately after op"),
    ),
)


def sanitize_sm120_tile_flags(
    tile_flags: int,
    *,
    monoid_op: int = SM120_TILE_MONOID_OVERWRITE,
) -> int:
    """Enforce 4-bit ``Sm120TileFlags`` bounds and FWHT homomorphism soundness."""
    raw = int(tile_flags)
    if raw < 0 or (raw & ~SM120_TILE_FLAGS_MASK) != 0:
        raise ValueError(
            f"SM120 tile_flags=0x{raw:X} exceeds 4-bit wire mask 0x{SM120_TILE_FLAGS_MASK:X}"
        )
    if (raw & SM120_TILE_FLAG_C2_DIAG_GAIN) or int(monoid_op) in NON_FWHT_MONOID_OPS:
        raw &= ~SM120_TILE_FLAG_SKIP_FWHT
    return raw


def pack_sm120_tile_flags(
    *,
    lse_base_e: bool = False,
    skip_fwht: bool = False,
    c2_local_left: bool = False,
    c2_diag_gain: bool = False,
    monoid_op: int = SM120_TILE_MONOID_OVERWRITE,
) -> int:
    """Pack 4-bit ``Sm120TileFlags`` enforcing FWHT soundness on non-homomorphic ops."""
    flags = 0
    if lse_base_e:
        flags |= SM120_TILE_FLAG_LSE_BASE_E
    if c2_local_left:
        flags |= SM120_TILE_FLAG_C2_LOCAL_LEFT
    if c2_diag_gain:
        flags |= SM120_TILE_FLAG_C2_DIAG_GAIN
    if skip_fwht:
        flags |= SM120_TILE_FLAG_SKIP_FWHT
    return sanitize_sm120_tile_flags(flags, monoid_op=monoid_op)


def pack_sm120_tile_publish_op_flags(
    *,
    wire_codec: int = SM120_TILE_CODEC_BF16,
    index_mode: int = SM120_TILE_IDX_CONTIG,
    vc_id: int = 0,
    tile_flags: int = 0,
    stream_lane: int = 0,
    explicit_join: bool = False,
) -> int:
    """Pack ``Sm120OpDesc.flags`` for ``SM120_GRAPH_OP_TILE_PUBLISH``."""
    eff_flags = sanitize_sm120_tile_flags(tile_flags)
    return SM120_TILE_PUBLISH_FLAGS_LAYOUT.pack(
        wire_codec=int(wire_codec),
        index_mode=int(index_mode),
        vc_id=int(vc_id),
        tile_flags=eff_flags,
        stream_lane=int(stream_lane),
        explicit_join=bool(explicit_join),
    )


def pack_sm120_tile_fold_op_flags(
    *,
    wire_codec: int = SM120_TILE_CODEC_BF16,
    index_mode: int = SM120_TILE_IDX_CONTIG,
    monoid_op: int = SM120_TILE_MONOID_OVERWRITE,
    vc_id: int = 0,
    tile_flags: int = 0,
    stream_lane: int = 0,
    explicit_join: bool = False,
) -> int:
    """Pack ``Sm120OpDesc.flags`` for ``TILE_AWAIT_FOLD``, ``NIC_PUBLISH``, and ``NIC_AWAIT_FOLD``."""
    eff_flags = sanitize_sm120_tile_flags(tile_flags, monoid_op=int(monoid_op))
    return SM120_TILE_FOLD_FLAGS_LAYOUT.pack(
        wire_codec=int(wire_codec),
        index_mode=int(index_mode),
        monoid_op=int(monoid_op),
        vc_id=int(vc_id),
        tile_flags=eff_flags,
        stream_lane=int(stream_lane),
        explicit_join=bool(explicit_join),
    )


def unpack_sm120_tile_publish_op_flags(word: int) -> dict[str, int]:
    """Unpack ``Sm120OpDesc.flags`` for ``SM120_GRAPH_OP_TILE_PUBLISH``."""
    return SM120_TILE_PUBLISH_FLAGS_LAYOUT.unpack(word)


def unpack_sm120_tile_fold_op_flags(word: int) -> dict[str, int]:
    """Unpack ``Sm120OpDesc.flags`` for ``TILE_AWAIT_FOLD`` / ``NIC_*``."""
    return SM120_TILE_FOLD_FLAGS_LAYOUT.unpack(word)


# ============================================================================
# 2b. Canonical Byte-Layout, Tail-Scale & KV-Slot Tile-Quantum Contracts
# ============================================================================

EDGE_BUFFER_ALIGN_BYTES: int = 256
TAIL_SCALE_ALIGN_BYTES: int = 4
TAIL_SCALE_BLOCK_ELEMS: int = 64

MESH_TILE_QUANTUM: int = 64
_SUPPORTED_KV_BITS: tuple[int, ...] = (4, 6, 8, 16)

ROPE_LAYOUT_PROPORTIONAL_NEOX: str = "proportional_neox"
ROPE_LAYOUT_CONTIGUOUS_NEOX: str = "contiguous_neox"
ROPE_LAYOUT_INTERLEAVED: str = "interleaved"

ROPE_LAYOUT_TO_CODE: dict[str, int] = {
    ROPE_LAYOUT_PROPORTIONAL_NEOX: 0,
    ROPE_LAYOUT_CONTIGUOUS_NEOX: 1,
    ROPE_LAYOUT_INTERLEAVED: 2,
}
ROPE_CODE_TO_LAYOUT: dict[int, str] = {
    code: name for name, code in ROPE_LAYOUT_TO_CODE.items()
}
_ROPE_LAYOUT_ALIASES: dict[str, str] = {
    "proportional_neox": ROPE_LAYOUT_PROPORTIONAL_NEOX,
    "proportional": ROPE_LAYOUT_PROPORTIONAL_NEOX,
    "gemma4_neox": ROPE_LAYOUT_PROPORTIONAL_NEOX,
    "contiguous_neox": ROPE_LAYOUT_CONTIGUOUS_NEOX,
    "neox": ROPE_LAYOUT_CONTIGUOUS_NEOX,
    "interleaved": ROPE_LAYOUT_INTERLEAVED,
    "gptj": ROPE_LAYOUT_INTERLEAVED,
    "gpt_j": ROPE_LAYOUT_INTERLEAVED,
}


def align_up_bytes(nbytes: int, align: int = EDGE_BUFFER_ALIGN_BYTES) -> int:
    """Round byte size ``nbytes`` up to a multiple of ``align`` (default 256 B)."""
    if isinstance(align, bool) or not isinstance(align, int) or align <= 0:
        raise ValueError(f"align must be a positive integer, got {align!r}")
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
        raise ValueError(f"nbytes must be a non-negative integer, got {nbytes!r}")
    if nbytes == 0:
        return 0
    return ((nbytes + align - 1) // align) * align


def tail_scale_offset_bytes(
    total_elems: int,
    elem_bytes: int = 1,
    align: int = TAIL_SCALE_ALIGN_BYTES,
) -> int:
    """Return exact aligned byte offset to the FP32 tail-scale slab for I8/FP8 activations.

    Matches ``(total_elems * elem_bytes + 3) & ~3`` at the default 4-byte alignment.
    """
    if (
        isinstance(total_elems, bool)
        or not isinstance(total_elems, int)
        or total_elems < 0
    ):
        raise ValueError(
            f"total_elems must be a non-negative integer, got {total_elems!r}"
        )
    if (
        isinstance(elem_bytes, bool)
        or not isinstance(elem_bytes, int)
        or elem_bytes <= 0
    ):
        raise ValueError(
            f"elem_bytes must be a positive integer, got {elem_bytes!r}"
        )
    return align_up_bytes(total_elems * elem_bytes, align)


def tail_scaled_buffer_nbytes(
    rows: int,
    cols: int,
    elem_bytes: int = 1,
    edge_align: int = EDGE_BUFFER_ALIGN_BYTES,
) -> int:
    """Return total edge-aligned byte allocation for a tail-scaled ``[rows, cols]`` buffer.

    Exact contract:
    ``align_up_bytes(tail_scale_offset_bytes(rows * cols, elem_bytes) + rows * 4, edge_align)``.
    """
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError(f"rows must be a non-negative integer, got {rows!r}")
    if isinstance(cols, bool) or not isinstance(cols, int) or cols < 0:
        raise ValueError(f"cols must be a non-negative integer, got {cols!r}")
    return align_up_bytes(
        tail_scale_offset_bytes(rows * cols, elem_bytes) + rows * 4,
        edge_align,
    )


def emit_tail_scale_offset_c_expr(
    total_elems_expr: str,
    *,
    elem_bytes: int = 1,
    align: int = TAIL_SCALE_ALIGN_BYTES,
) -> str:
    """Emit canonical C++/CUDA ``int64_t`` byte-offset expression matching ``tail_scale_offset_bytes``."""
    _ = tail_scale_offset_bytes(1, elem_bytes=elem_bytes, align=align)
    nbytes_expr = (
        str(total_elems_expr)
        if elem_bytes == 1
        else f"(({total_elems_expr}) * {elem_bytes}LL)"
    )
    if (align & (align - 1)) == 0:
        mask = align - 1
        return f"(({nbytes_expr} + {mask}LL) & ~{mask}LL)"
    return f"((({nbytes_expr} + {align - 1}LL) / {align}LL) * {align}LL)"


def validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a positive (non-bool) ``int`` and return it."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


_WIRE_ROW_BLOCK_SPECS: dict[TileWireCodec, tuple[int, int]] = {
    TileWireCodec.RAW_U8: (1, 1),
    TileWireCodec.BF16: (1, 2),
    TileWireCodec.HAD8: (64, 68),
    TileWireCodec.HAD6_PK: (64, 52),
}
_NVFP4_WIRE_CODEC_ALIASES: frozenset[str] = frozenset(
    {"nvfp4_wire_v1", "nvfp4_pk", "nvfp4"}
)
_NVFP4_WIRE_BLOCK_SPEC: tuple[int, int] = (16, 9)


def wire_row_bytes(cols: int, wire_codec: str | int) -> int:
    """Return exact encoded wire byte length for one row of ``cols`` elements.

    Matches canonical cross-silicon row wire layouts:
      - ``raw_u8`` (``TileWireCodec.RAW_U8``): ``cols`` bytes
      - ``bf16`` (``TileWireCodec.BF16``): ``cols * 2`` bytes
      - ``had_int8`` / ``had8`` (``TileWireCodec.HAD8``): ``ceil(cols / 64) * 68`` bytes
      - ``had_int6_pk`` / ``had6_pk`` (``TileWireCodec.HAD6_PK``): ``ceil(cols / 64) * 52`` bytes
      - ``nvfp4_wire_v1`` / ``nvfp4_pk`` / ``nvfp4``: ``ceil(cols / 16) * 9`` bytes
    """
    if isinstance(cols, bool) or not isinstance(cols, int) or cols < 0:
        raise ValueError(f"cols must be a non-negative integer, got {cols!r}")
    if isinstance(wire_codec, bool):
        raise ValueError(f"Unsupported wire_codec={wire_codec!r}")
    block_elems: int
    block_bytes: int
    if isinstance(wire_codec, str):
        key = wire_codec.strip().lower()
        if key in _NVFP4_WIRE_CODEC_ALIASES:
            block_elems, block_bytes = _NVFP4_WIRE_BLOCK_SPEC
        else:
            codec_enum = resolve_tile_wire_codec(key, allow_raw_u8=True, strict=True)
            block_elems, block_bytes = _WIRE_ROW_BLOCK_SPECS[codec_enum]
    else:
        codec_enum = resolve_tile_wire_codec(wire_codec, allow_raw_u8=True, strict=True)
        block_elems, block_bytes = _WIRE_ROW_BLOCK_SPECS[codec_enum]
    if cols == 0:
        return 0
    if block_elems == 1:
        return cols * block_bytes
    return ((cols + block_elems - 1) // block_elems) * block_bytes


def normalize_rope_layout(layout: str | int | None) -> str:
    """Normalize a RoPE layout name or integer code to its canonical identifier."""
    if layout is None:
        return ROPE_LAYOUT_PROPORTIONAL_NEOX
    if isinstance(layout, bool):
        raise ValueError(f"Unsupported rope_layout={layout!r}")
    if isinstance(layout, int):
        if layout not in ROPE_CODE_TO_LAYOUT:
            raise ValueError(
                f"Unsupported rope_layout code={layout!r}; expected one of "
                f"{sorted(ROPE_CODE_TO_LAYOUT)}"
            )
        return ROPE_CODE_TO_LAYOUT[layout]
    key = layout.strip().lower().replace("-", "_")
    if key in _ROPE_LAYOUT_ALIASES:
        return _ROPE_LAYOUT_ALIASES[key]
    raise ValueError(
        f"Unsupported rope_layout={layout!r}; expected one of "
        f"{tuple(ROPE_LAYOUT_TO_CODE)}"
    )


def is_tile_multiple(dim: int, quantum: int = MESH_TILE_QUANTUM) -> bool:
    """Return True iff ``dim`` is a positive multiple of ``quantum``."""
    if (
        isinstance(dim, bool)
        or not isinstance(dim, int)
        or isinstance(quantum, bool)
        or not isinstance(quantum, int)
    ):
        return False
    return quantum > 0 and dim > 0 and (dim % quantum) == 0


def require_tile_multiple(
    dim: int,
    quantum: int = MESH_TILE_QUANTUM,
    *,
    name: str = "head_dim",
) -> int:
    """Validate that ``dim`` is a positive multiple of ``quantum`` and return ``dim // quantum``."""
    q = validate_positive_int(quantum, "quantum")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 or (dim % q) != 0:
        raise ValueError(f"{name}={dim!r} must be a positive multiple of {q}")
    return dim // q


def kv_half_data_bytes(
    head_dim: int,
    bits: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return packed payload bytes for one KV vector (K or V) of ``head_dim``."""
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if isinstance(bits, bool) or bits not in _SUPPORTED_KV_BITS:
        raise ValueError(
            f"Unsupported KV bits={bits!r}; supported={_SUPPORTED_KV_BITS}"
        )
    if (quantum * bits) % 8 != 0:
        raise ValueError(
            f"quantum={quantum} with bits={bits} is not byte-aligned per block"
        )
    return ((quantum * bits) // 8) * n_blocks


def kv_half_scale_bytes(
    head_dim: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return FP16 scale trailer bytes (one ``__half`` per block) for one KV vector."""
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    return 2 * n_blocks


def kv_half_bytes(
    head_dim: int,
    bits: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return total packed data + FP16 scale bytes for one KV vector."""
    return kv_half_data_bytes(head_dim, bits, quantum=quantum) + kv_half_scale_bytes(
        head_dim, quantum=quantum
    )


def sw_had_slot_bytes(
    head_dim: int,
    k_bits: int,
    v_bits: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return per-(token, kv_head) bytes for sliding-window Hadamard K+V slots."""
    return kv_half_bytes(head_dim, k_bits, quantum=quantum) + kv_half_bytes(
        head_dim, v_bits, quantum=quantum
    )


def keqv_had6_slot_bytes(
    head_dim: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return per-(token, kv_head) bytes for single-vector ``keqv_had6`` slots."""
    return kv_half_bytes(head_dim, 6, quantum=quantum)


@dataclass(frozen=True)
class FractionalRoPEGeometry:
    """Exact block-level rotary/NoPE tile geometry for fractional RoPE."""

    head_dim: int
    rotary_dim: int
    rope_layout: str
    rope_layout_code: int
    quantum: int
    n_blocks: int
    rotary_block_mask: int
    n_rotary_blocks: int
    n_nope_blocks: int
    rotary_block_indices: tuple[int, ...]
    nope_block_indices: tuple[int, ...]
    keqv_bs46_bytes: int
    keqv_had6_bytes: int

    def is_rotary_dim(self, d: int) -> bool:
        """Return True iff head dimension index ``d`` receives RoPE rotation."""
        if d < 0 or d >= self.head_dim or self.rotary_dim <= 0:
            return False
        if self.rope_layout == ROPE_LAYOUT_PROPORTIONAL_NEOX:
            half_rot = self.rotary_dim // 2
            half_hd = self.head_dim // 2
            return d < half_rot or (half_hd <= d < half_hd + half_rot)
        return d < self.rotary_dim


def fractional_rope_geometry(
    head_dim: int,
    rotary_dim: int,
    rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> FractionalRoPEGeometry:
    """Compute exact rotary/NoPE tile block geometry for fractional RoPE."""
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if (
        isinstance(rotary_dim, bool)
        or not isinstance(rotary_dim, int)
        or rotary_dim < 0
        or rotary_dim > head_dim
        or (rotary_dim % 2) != 0
    ):
        raise ValueError(
            f"rotary_dim={rotary_dim!r} must be an even integer in [0, {head_dim}]"
        )
    layout = normalize_rope_layout(rope_layout)
    layout_code = ROPE_LAYOUT_TO_CODE[layout]

    mask = 0
    if rotary_dim > 0:
        if layout == ROPE_LAYOUT_PROPORTIONAL_NEOX:
            half_rot = rotary_dim // 2
            half_hd = head_dim // 2
            for b in range(0, (half_rot - 1) // quantum + 1):
                mask |= 1 << b
            for b in range(
                half_hd // quantum, (half_hd + half_rot - 1) // quantum + 1
            ):
                mask |= 1 << b
        else:
            for b in range(0, (rotary_dim - 1) // quantum + 1):
                mask |= 1 << b

    rot_indices = tuple(b for b in range(n_blocks) if (mask >> b) & 1)
    nope_indices = tuple(b for b in range(n_blocks) if not ((mask >> b) & 1))
    n_rot = len(rot_indices)
    n_nope = len(nope_indices)
    block_6b = kv_half_bytes(quantum, 6, quantum=quantum)
    block_4b = kv_half_bytes(quantum, 4, quantum=quantum)
    return FractionalRoPEGeometry(
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        rope_layout=layout,
        rope_layout_code=layout_code,
        quantum=quantum,
        n_blocks=n_blocks,
        rotary_block_mask=mask,
        n_rotary_blocks=n_rot,
        n_nope_blocks=n_nope,
        rotary_block_indices=rot_indices,
        nope_block_indices=nope_indices,
        keqv_bs46_bytes=block_6b * n_rot + block_4b * n_nope,
        keqv_had6_bytes=block_6b * n_blocks,
    )


def keqv_bs46_slot_bytes(
    head_dim: int,
    rotary_dim: int,
    *,
    rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return per-(token, kv_head) bytes for block-split 4b/6b ``keqv_bs46`` slots."""
    return fractional_rope_geometry(
        head_dim, rotary_dim, rope_layout, quantum=quantum
    ).keqv_bs46_bytes


def kv_slot_bytes(
    codec_id: str,
    head_dim: int,
    *,
    rotary_dim: int | None = None,
    rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return exact per-(token, kv_head) slot bytes for any canonical KV codec."""
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if codec_id in ("sw_had4", "sw_had4_v1"):
        return sw_had_slot_bytes(head_dim, 4, 4, quantum=quantum)
    if codec_id in ("sw_had6", "sw_had6_v1"):
        return sw_had_slot_bytes(head_dim, 6, 6, quantum=quantum)
    if codec_id in ("sw_k6v4", "sw_k6v4_v1"):
        return sw_had_slot_bytes(head_dim, 6, 4, quantum=quantum)
    if codec_id in ("keqv_had6", "keqv_had6_v1"):
        return keqv_had6_slot_bytes(head_dim, quantum=quantum)
    if codec_id in ("keqv_bs46", "keqv_bs46_v1"):
        if rotary_dim is None:
            quarter = head_dim // 4
            eff_rot = (
                quarter if (quarter > 0 and (quarter % quantum) == 0) else quantum
            )
        else:
            eff_rot = rotary_dim
        return keqv_bs46_slot_bytes(
            head_dim, eff_rot, rope_layout=rope_layout, quantum=quantum
        )
    if codec_id in ("keqv_kalomaze", "keqv_kalomaze_v1"):
        return kv_half_data_bytes(head_dim, 4, quantum=quantum) + n_blocks
    if codec_id == "keqv_fp8":
        return head_dim
    if codec_id == "keqv_bf16":
        return 2 * head_dim
    if codec_id == "fp8":
        return 2 * head_dim
    if codec_id == "bf16":
        return 4 * head_dim
    raise ValueError(f"Unsupported KV codec_id={codec_id!r}")


@dataclass(frozen=True)
class MatmulTileFactorization:
    """Target-derived algebraic tile factorization for any matmul-flavored IR node."""

    target: str
    op_family: str
    m_valid: int | str
    n_valid: int | str
    k_valid: int | str
    tile_m: int
    tile_n: int
    tile_k: int
    n_aligned: int | str
    k_aligned: int | str
    n_tiles_n: int | None
    n_tiles_k: int | None
    pad_n: int
    pad_k: int
    is_exact_multiple: bool
    zero_pad_bisim_eps_kl: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize factorization for IR node attributes and ClusterPlan bundles."""
        return {
            "target": self.target,
            "op_family": self.op_family,
            "m_valid": self.m_valid,
            "n_valid": self.n_valid,
            "k_valid": self.k_valid,
            "tile_m": self.tile_m,
            "tile_n": self.tile_n,
            "tile_k": self.tile_k,
            "n_aligned": self.n_aligned,
            "k_aligned": self.k_aligned,
            "n_tiles_n": self.n_tiles_n,
            "n_tiles_k": self.n_tiles_k,
            "pad_n": self.pad_n,
            "pad_k": self.pad_k,
            "is_exact_multiple": self.is_exact_multiple,
            "zero_pad_bisim_eps_kl": self.zero_pad_bisim_eps_kl,
        }


# ============================================================================
# 3. LP64 POD Struct Layout Schema + Verified ctypes.Structure Builders
# ============================================================================

_LP64_TYPE_TABLE: dict[str, tuple[int, int, Any]] = {
    "const void*": (8, 8, ctypes.c_void_p),
    "void*": (8, 8, ctypes.c_void_p),
    "int32_t": (4, 4, ctypes.c_int32),
    "uint32_t": (4, 4, ctypes.c_uint32),
    "int64_t": (8, 8, ctypes.c_int64),
    "uint64_t": (8, 8, ctypes.c_uint64),
    "float": (4, 4, ctypes.c_float),
}


def _align_up_abi(val: int, align: int) -> int:
    return align_up_bytes(val, align)


@dataclass(frozen=True)
class PodFieldSpec:
    """One field in a C/C++ LP64 POD descriptor struct."""

    name: str
    c_type: str
    count: int = 1
    comment: str = ""

    def __post_init__(self) -> None:
        if self.c_type not in _LP64_TYPE_TABLE:
            raise ValueError(f"Unsupported POD C type {self.c_type!r}")
        if self.count < 1:
            raise ValueError(f"POD array count must be >= 1, got {self.count}")

    @property
    def elem_size(self) -> int:
        return _LP64_TYPE_TABLE[self.c_type][0]

    @property
    def align(self) -> int:
        return _LP64_TYPE_TABLE[self.c_type][1]

    @property
    def size_bytes(self) -> int:
        return self.elem_size * self.count

    @property
    def ctype(self) -> Any:
        base = _LP64_TYPE_TABLE[self.c_type][2]
        return base if self.count == 1 else (base * self.count)

    def render_c_decl(self) -> str:
        arr = f"[{self.count}]" if self.count > 1 else ""
        tail = f"  // {self.comment}" if self.comment else ""
        return f"    {self.c_type} {self.name}{arr};{tail}"


@dataclass(frozen=True)
class PodStructSpec:
    """LP64 POD descriptor struct with exact precomputed field offsets & total size."""

    name: str
    fields: tuple[PodFieldSpec, ...]
    doc: str = ""
    c_typedef: bool = False

    def layout(self) -> tuple[tuple[tuple[PodFieldSpec, int], ...], int, int]:
        cursor = 0
        max_align = 1
        out: list[tuple[PodFieldSpec, int]] = []
        for f in self.fields:
            cursor = _align_up_abi(cursor, f.align)
            out.append((f, cursor))
            cursor += f.size_bytes
            if f.align > max_align:
                max_align = f.align
        total = _align_up_abi(cursor, max_align)
        return tuple(out), total, max_align

    @property
    def field_offsets(self) -> dict[str, int]:
        items, _, _ = self.layout()
        return {f.name: off for f, off in items}

    @property
    def size_bytes(self) -> int:
        _, total, _ = self.layout()
        return total

    @property
    def align_bytes(self) -> int:
        _, _, align = self.layout()
        return align


def build_ctypes_structure(spec: PodStructSpec) -> type[ctypes.Structure]:
    """Materialize a ``ctypes.Structure`` from ``PodStructSpec`` and verify exact layout."""
    cls_dict: dict[str, Any] = {
        "__doc__": spec.doc or f"Canonical POD ctypes mirror of ``struct {spec.name}``.",
        "__module__": __name__,
        "_fields_": [(f.name, f.ctype) for f in spec.fields],
        "_abi_spec_": spec,
    }
    cls = type(spec.name, (ctypes.Structure,), cls_dict)
    actual_size = ctypes.sizeof(cls)
    if actual_size != spec.size_bytes:
        raise AssertionError(
            f"ABI sizeof mismatch for {spec.name}: ctypes={actual_size} != LP64={spec.size_bytes}"
        )
    for field_spec, expected_off in spec.layout()[0]:
        actual_off = getattr(cls, field_spec.name).offset
        if actual_off != expected_off:
            raise AssertionError(
                f"ABI offsetof mismatch for {spec.name}.{field_spec.name}: "
                f"ctypes={actual_off} != LP64={expected_off}"
            )
    return cls


SM120_TILE_PUBLISH_DESC_SPEC = PodStructSpec(
    name="Sm120TilePublishDesc",
    doc="POD descriptor for ``sm120_tile_publish`` (WireCodec x IndexMap x Aux x VirtualChannel).",
    fields=(
        PodFieldSpec("src", "const void*"),
        PodFieldSpec("local_dst", "void*"),
        PodFieldSpec("peer_dst", "void*"),
        PodFieldSpec("num_rows", "int64_t"),
        PodFieldSpec("row_elems", "int64_t"),
        PodFieldSpec("wire_codec", "int32_t"),
        PodFieldSpec("index_mode", "int32_t"),
        PodFieldSpec("row_indices", "const void*"),
        PodFieldSpec("dev_row_count", "const void*"),
        PodFieldSpec("peer_count_dst", "void*"),
        PodFieldSpec("src_row_limit", "int64_t"),
        PodFieldSpec("num_aux", "int32_t"),
        PodFieldSpec("aux_src", "const void*", 3),
        PodFieldSpec("aux_local_dst", "void*", 3),
        PodFieldSpec("aux_peer_dst", "void*", 3),
        PodFieldSpec("aux_row_bytes", "int64_t", 3),
        PodFieldSpec("vc_id", "int32_t"),
        PodFieldSpec("flags", "int32_t", comment="Sm120TileFlags bitmask"),
        PodFieldSpec("dev_seq", "const void*"),
        PodFieldSpec("dev_done", "void*"),
        PodFieldSpec("peer_flag", "void*"),
    ),
)

SM120_TILE_AWAIT_FOLD_DESC_SPEC = PodStructSpec(
    name="Sm120TileAwaitFoldDesc",
    doc="POD descriptor for ``sm120_tile_await_fold`` (VirtualChannel x WireCodec x IndexMap x MonoidOp).",
    fields=(
        PodFieldSpec("out", "void*"),
        PodFieldSpec("local_src", "const void*"),
        PodFieldSpec("peer_src", "const void*"),
        PodFieldSpec("local_aux", "const void*"),
        PodFieldSpec("peer_aux", "const void*"),
        PodFieldSpec("out_aux", "void*"),
        PodFieldSpec("row_indices", "const void*"),
        PodFieldSpec("num_rows", "int64_t"),
        PodFieldSpec("row_elems", "int64_t"),
        PodFieldSpec("wire_codec", "int32_t"),
        PodFieldSpec("index_mode", "int32_t"),
        PodFieldSpec("monoid_op", "int32_t"),
        PodFieldSpec("flags", "int32_t"),
        PodFieldSpec("vc_id", "int32_t"),
        PodFieldSpec("local_flag", "const void*"),
        PodFieldSpec("dev_seq", "void*"),
    ),
)

SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC = PodStructSpec(
    name="Sm120NicRailGraphOpDesc",
    doc="CUDA-Graph-capturable descriptor for cross-node pinned-ring NIC publish & await-fold.",
    fields=(
        PodFieldSpec("nic_handle", "void*"),
        PodFieldSpec("out", "void*"),
        PodFieldSpec("local_src", "const void*"),
        PodFieldSpec("local_aux", "const void*"),
        PodFieldSpec("out_aux", "void*"),
        PodFieldSpec("row_indices", "const void*"),
        PodFieldSpec("num_rows", "int64_t"),
        PodFieldSpec("row_elems", "int64_t"),
        PodFieldSpec("aux_row_bytes", "int64_t"),
        PodFieldSpec("wire_codec", "int32_t"),
        PodFieldSpec("index_mode", "int32_t"),
        PodFieldSpec("monoid_op", "int32_t"),
        PodFieldSpec("flags", "int32_t"),
        PodFieldSpec("vc_id", "int32_t"),
        PodFieldSpec("rail_idx", "int32_t"),
    ),
)

SM120_NIC_RAIL_VC_PTRS_SPEC = PodStructSpec(
    name="Sm120NicRailVcPtrs",
    doc="Device-accessible pinned-ring pointers for one cross-node NIC VirtualChannel.",
    fields=(
        PodFieldSpec("tx_buf", "void*"),
        PodFieldSpec("rx_buf", "void*"),
        PodFieldSpec("tx_doorbell_base", "void*"),
        PodFieldSpec("rx_doorbell_base", "void*"),
        PodFieldSpec("tx_seq_dev", "void*"),
        PodFieldSpec("tx_done_dev", "void*"),
        PodFieldSpec("rx_seq_dev", "void*"),
        PodFieldSpec("slot_bytes", "uint64_t"),
    ),
)

SM120_OP_DESC_SPEC = PodStructSpec(
    name="Sm120OpDesc",
    doc="Flat POD C++ descriptor matching ``struct Sm120OpDesc`` in ``csrc/sm120_tile_abi.h``.",
    fields=(
        PodFieldSpec("op_kind", "int32_t"),
        PodFieldSpec("flags", "int32_t"),
        PodFieldSpec("in_slots", "int32_t", 8),
        PodFieldSpec("out_slots", "int32_t", 4),
        PodFieldSpec("u", "int64_t", 8),
        PodFieldSpec("f", "float", 4),
    ),
)

SM120_CU_FUNC_LAUNCH_DESC_SPEC = PodStructSpec(
    name="Sm120CuFuncLaunchDesc",
    doc="POD launch descriptor for universal ``SM120_GRAPH_OP_CU_FUNCTION`` CUDA-Graph nodes.",
    fields=(
        PodFieldSpec("cu_func", "uint64_t", comment="CUfunction handle (pre-loaded at compile time)"),
        PodFieldSpec("kernel_params", "uint64_t", comment="void** array of packed arg pointers (persistent host memory)"),
        PodFieldSpec("grid_x", "uint32_t"),
        PodFieldSpec("grid_y", "uint32_t"),
        PodFieldSpec("grid_z", "uint32_t"),
        PodFieldSpec("block_x", "uint32_t"),
        PodFieldSpec("block_y", "uint32_t"),
        PodFieldSpec("block_z", "uint32_t"),
        PodFieldSpec("smem_bytes", "uint32_t"),
        PodFieldSpec("_pad", "uint32_t"),
    ),
)

SM120_FA4_FN_TABLE_SPEC = PodStructSpec(
    name="Sm120Fa4FnTable",
    doc="Function-pointer table handed to ``sm120_graph_create`` for FA4 and tile transport ops.",
    fields=(
        PodFieldSpec("fa4_bf16", "void*"),
        PodFieldSpec("fa4_fp8", "void*"),
        PodFieldSpec("fa4_fp8_full", "void*"),
        PodFieldSpec("fa4_i8", "void*"),
        PodFieldSpec("fa4_mixed_nvfp4", "void*"),
        PodFieldSpec("contract_mixed_nvfp4", "void*"),
        PodFieldSpec("tile_publish", "void*"),
        PodFieldSpec("tile_await_fold", "void*"),
    ),
)

MG_TILE_PUBLISH_DESC_SPEC = PodStructSpec(
    name="MgTilePublishDesc",
    doc="Exact ctypes mirror of ``MgTilePublishDesc`` in ``rdma/mesh-tile-transfer.h``.",
    c_typedef=True,
    fields=(
        PodFieldSpec("src", "const void*"),
        PodFieldSpec("peer_wire", "void*"),
        PodFieldSpec("aux_src", "const void*"),
        PodFieldSpec("aux_peer", "void*"),
        PodFieldSpec("row_indices", "const void*"),
        PodFieldSpec("num_rows", "uint32_t"),
        PodFieldSpec("row_elems", "uint32_t"),
        PodFieldSpec("wire_codec", "uint32_t"),
        PodFieldSpec("index_mode", "uint32_t"),
        PodFieldSpec("vc_id", "uint32_t"),
        PodFieldSpec("ring_slot", "uint32_t"),
        PodFieldSpec("seq_val", "uint32_t"),
        PodFieldSpec("flags", "uint32_t"),
    ),
)

MG_TILE_AWAIT_FOLD_DESC_SPEC = PodStructSpec(
    name="MgTileAwaitFoldDesc",
    doc="Exact ctypes mirror of ``MgTileAwaitFoldDesc`` in ``rdma/mesh-tile-transfer.h``.",
    c_typedef=True,
    fields=(
        PodFieldSpec("out", "void*"),
        PodFieldSpec("local_src", "const void*"),
        PodFieldSpec("peer_wire", "const void*"),
        PodFieldSpec("local_aux", "const void*"),
        PodFieldSpec("peer_aux", "const void*"),
        PodFieldSpec("out_aux", "void*"),
        PodFieldSpec("row_indices", "const void*"),
        PodFieldSpec("num_rows", "uint32_t"),
        PodFieldSpec("row_elems", "uint32_t"),
        PodFieldSpec("wire_codec", "uint32_t"),
        PodFieldSpec("index_mode", "uint32_t"),
        PodFieldSpec("monoid_op", "uint32_t"),
        PodFieldSpec("vc_id", "uint32_t"),
        PodFieldSpec("ring_slot", "uint32_t"),
        PodFieldSpec("seq_val", "uint32_t"),
        PodFieldSpec("flags", "uint32_t"),
    ),
)

ALL_POD_STRUCT_SPECS: tuple[PodStructSpec, ...] = (
    SM120_TILE_PUBLISH_DESC_SPEC,
    SM120_TILE_AWAIT_FOLD_DESC_SPEC,
    SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC,
    SM120_NIC_RAIL_VC_PTRS_SPEC,
    SM120_OP_DESC_SPEC,
    SM120_CU_FUNC_LAUNCH_DESC_SPEC,
    SM120_FA4_FN_TABLE_SPEC,
    MG_TILE_PUBLISH_DESC_SPEC,
    MG_TILE_AWAIT_FOLD_DESC_SPEC,
)

SM120_HEADER_STRUCT_SPECS: tuple[PodStructSpec, ...] = (
    SM120_TILE_PUBLISH_DESC_SPEC,
    SM120_TILE_AWAIT_FOLD_DESC_SPEC,
    SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC,
    SM120_NIC_RAIL_VC_PTRS_SPEC,
    SM120_OP_DESC_SPEC,
    SM120_CU_FUNC_LAUNCH_DESC_SPEC,
)

METAL_HEADER_STRUCT_SPECS: tuple[PodStructSpec, ...] = (
    MG_TILE_PUBLISH_DESC_SPEC,
    MG_TILE_AWAIT_FOLD_DESC_SPEC,
)

# Materialized & verified canonical ctypes.Structure classes
Sm120TilePublishDesc = build_ctypes_structure(SM120_TILE_PUBLISH_DESC_SPEC)
Sm120TileAwaitFoldDesc = build_ctypes_structure(SM120_TILE_AWAIT_FOLD_DESC_SPEC)
Sm120NicRailGraphOpDesc = build_ctypes_structure(SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC)
Sm120NicRailVcPtrs = build_ctypes_structure(SM120_NIC_RAIL_VC_PTRS_SPEC)
Sm120OpDesc = build_ctypes_structure(SM120_OP_DESC_SPEC)
Sm120CuFuncLaunchDesc = build_ctypes_structure(SM120_CU_FUNC_LAUNCH_DESC_SPEC)
Sm120Fa4FnTable = build_ctypes_structure(SM120_FA4_FN_TABLE_SPEC)
MgTilePublishDesc = build_ctypes_structure(MG_TILE_PUBLISH_DESC_SPEC)
MgTileAwaitFoldDesc = build_ctypes_structure(MG_TILE_AWAIT_FOLD_DESC_SPEC)

CANONICAL_CTYPES_MAP: dict[str, type[ctypes.Structure]] = {
    "Sm120TilePublishDesc": Sm120TilePublishDesc,
    "Sm120TileAwaitFoldDesc": Sm120TileAwaitFoldDesc,
    "Sm120NicRailGraphOpDesc": Sm120NicRailGraphOpDesc,
    "Sm120NicRailVcPtrs": Sm120NicRailVcPtrs,
    "Sm120OpDesc": Sm120OpDesc,
    "Sm120CuFuncLaunchDesc": Sm120CuFuncLaunchDesc,
    "Sm120Fa4FnTable": Sm120Fa4FnTable,
    "MgTilePublishDesc": MgTilePublishDesc,
    "MgTileAwaitFoldDesc": MgTileAwaitFoldDesc,
}


# ============================================================================
# 4. Deterministic C/C++ Header Renderers
# ============================================================================

_GENERATED_BANNER = (
    "// SPDX-License-Identifier: Apache-2.0\n"
    "// AUTO-GENERATED FILE — DO NOT EDIT BY HAND.\n"
    "// Canonical source of truth: compiler/mesh_compiler/abi_schema.py\n"
    "// Regenerate: python -m mesh_compiler.abi_schema --generate\n"
    "// Verify:     python -m mesh_compiler.abi_schema --verify\n"
)


def _render_enum_cpp(
    enum_name: str,
    prefix: str,
    members: Sequence[tuple[str, int]],
    *,
    underlying: str = "int32_t",
    as_hex_shifts: bool = False,
) -> list[str]:
    lines = [f"enum {enum_name} : {underlying} {{"]
    for member_name, val in members:
        if as_hex_shifts and val > 0 and (val & (val - 1)) == 0:
            shift = val.bit_length() - 1
            rhs = f"1 << {shift}"
        else:
            rhs = str(val)
        lines.append(f"    {prefix}{member_name} = {rhs},")
    lines.append("};")
    return lines


def _render_struct_cpp(spec: PodStructSpec) -> list[str]:
    lines = [f"struct {spec.name} {{"]
    for f in spec.fields:
        lines.append(f.render_c_decl())
    lines.append("};")
    items, total, _ = spec.layout()
    lines.append(
        f'static_assert(sizeof({spec.name}) == {total}, '
        f'"{spec.name} ABI sizeof mismatch");'
    )
    for f, off in items:
        lines.append(
            f'static_assert(offsetof({spec.name}, {f.name}) == {off}, '
            f'"{spec.name}.{f.name} ABI offsetof mismatch");'
        )
    return lines


def render_sm120_tile_abi_h() -> str:
    """Render ``compiler/mesh_compiler/csrc/sm120_tile_abi.h`` deterministically."""
    lines: list[str] = [
        _GENERATED_BANNER.rstrip("\n"),
        "#pragma once",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "// ============================================================================",
        "// Canonical SM120 Tile-Transport & Whole-Graph Executor Enums",
        "// ============================================================================",
        "",
    ]

    lines.extend(
        _render_enum_cpp(
            "Sm120TileWireCodec",
            "SM120_TILE_CODEC_",
            [(m.name, int(m)) for m in TileWireCodec],
        )
    )
    lines.append("")
    lines.extend(
        _render_enum_cpp(
            "Sm120TileIndexMode",
            "SM120_TILE_IDX_",
            [(m.name, int(m)) for m in TileIndexMode],
        )
    )
    lines.append("")
    lines.extend(
        _render_enum_cpp(
            "Sm120TileMonoidOp",
            "SM120_TILE_MONOID_",
            [(m.name, int(m)) for m in TileMonoidOp],
        )
    )
    lines.append("")
    sm120_flags = [
        ("LSE_BASE_E", int(TileFlags.LSE_BASE_E)),
        ("SKIP_FWHT", int(TileFlags.SKIP_FWHT)),
        ("C2_LOCAL_LEFT", int(TileFlags.C2_LOCAL_LEFT)),
        ("C2_DIAG_GAIN", int(TileFlags.C2_DIAG_GAIN)),
    ]
    lines.extend(
        _render_enum_cpp(
            "Sm120TileFlags",
            "SM120_TILE_FLAG_",
            sm120_flags,
            as_hex_shifts=True,
        )
    )
    lines.append("")
    lines.extend(
        _render_enum_cpp(
            "Sm120GraphOpKind",
            "SM120_GRAPH_OP_",
            [(m.name, int(m)) for m in Sm120GraphOpKind],
        )
    )
    lines.append("")
    lines.extend(
        _render_enum_cpp(
            "Sm120EwSubOp",
            "SM120_EW_",
            [(m.name, int(m)) for m in Sm120EwSubOp],
        )
    )
    lines.append("")

    # Bitfield shift/mask constants + inline C++ unpackers
    lines.extend(
        [
            "// ============================================================================",
            "// Verified Non-Overlapping Sm120OpDesc.flags Bitfield Layouts",
            "// ============================================================================",
            "",
        ]
    )
    for prefix, layout in (
        ("SM120_TILE_PUB_FLAG_", SM120_TILE_PUBLISH_FLAGS_LAYOUT),
        ("SM120_TILE_FOLD_FLAG_", SM120_TILE_FOLD_FLAGS_LAYOUT),
    ):
        for f in layout.fields:
            uname = f.name.upper()
            lines.append(
                f"constexpr int32_t {prefix}{uname}_SHIFT = {f.lsb};"
            )
            lines.append(
                f"constexpr int32_t {prefix}{uname}_MASK = 0x{f.mask:X};"
            )
        lines.append("")

    lines.extend(
        [
            f"constexpr int32_t SM120_GRAPH_NON_TILE_JOIN_BIT = {SM120_GRAPH_NON_TILE_JOIN_BIT};",
            f"constexpr int32_t SM120_GRAPH_MAX_AUX_STREAMS = {SM120_GRAPH_MAX_AUX_STREAMS};",
            f"constexpr int32_t SM120_CU_FUNC_FLAG_BIND_SLOTS = {SM120_CU_FUNC_FLAG_BIND_SLOTS};",
            f"constexpr int32_t SM120_CU_FUNC_MAX_PARAMS = {SM120_CU_FUNC_MAX_PARAMS};",
            "",
            "struct Sm120UnpackedTilePubFlags {",
            "    int32_t wire_codec;",
            "    int32_t index_mode;",
            "    int32_t vc_id;",
            "    int32_t tile_flags;",
            "    int32_t stream_lane;",
            "    bool explicit_join;",
            "};",
            "",
            "struct Sm120UnpackedTileFoldFlags {",
            "    int32_t wire_codec;",
            "    int32_t index_mode;",
            "    int32_t monoid_op;",
            "    int32_t vc_id;",
            "    int32_t tile_flags;",
            "    int32_t stream_lane;",
            "    bool explicit_join;",
            "};",
            "",
            "static inline int32_t sm120_unpack_tile_stream_lane(int32_t flags) {",
            "    return (flags >> SM120_TILE_PUB_FLAG_STREAM_LANE_SHIFT) & SM120_TILE_PUB_FLAG_STREAM_LANE_MASK;",
            "}",
            "",
            "static inline bool sm120_unpack_tile_explicit_join(int32_t flags) {",
            "    return ((flags >> SM120_TILE_PUB_FLAG_EXPLICIT_JOIN_SHIFT) & SM120_TILE_PUB_FLAG_EXPLICIT_JOIN_MASK) != 0;",
            "}",
            "",
            "static inline Sm120UnpackedTilePubFlags sm120_unpack_tile_pub_flags(int32_t flags) {",
            "    Sm120UnpackedTilePubFlags out{};",
            "    out.wire_codec = (flags >> SM120_TILE_PUB_FLAG_WIRE_CODEC_SHIFT) & SM120_TILE_PUB_FLAG_WIRE_CODEC_MASK;",
            "    out.index_mode = (flags >> SM120_TILE_PUB_FLAG_INDEX_MODE_SHIFT) & SM120_TILE_PUB_FLAG_INDEX_MODE_MASK;",
            "    out.vc_id = (flags >> SM120_TILE_PUB_FLAG_VC_ID_SHIFT) & SM120_TILE_PUB_FLAG_VC_ID_MASK;",
            "    out.tile_flags = (flags >> SM120_TILE_PUB_FLAG_TILE_FLAGS_SHIFT) & SM120_TILE_PUB_FLAG_TILE_FLAGS_MASK;",
            "    out.stream_lane = sm120_unpack_tile_stream_lane(flags);",
            "    out.explicit_join = sm120_unpack_tile_explicit_join(flags);",
            "    return out;",
            "}",
            "",
            "static inline Sm120UnpackedTileFoldFlags sm120_unpack_tile_fold_flags(int32_t flags) {",
            "    Sm120UnpackedTileFoldFlags out{};",
            "    out.wire_codec = (flags >> SM120_TILE_FOLD_FLAG_WIRE_CODEC_SHIFT) & SM120_TILE_FOLD_FLAG_WIRE_CODEC_MASK;",
            "    out.index_mode = (flags >> SM120_TILE_FOLD_FLAG_INDEX_MODE_SHIFT) & SM120_TILE_FOLD_FLAG_INDEX_MODE_MASK;",
            "    out.monoid_op = (flags >> SM120_TILE_FOLD_FLAG_MONOID_OP_SHIFT) & SM120_TILE_FOLD_FLAG_MONOID_OP_MASK;",
            "    out.vc_id = (flags >> SM120_TILE_FOLD_FLAG_VC_ID_SHIFT) & SM120_TILE_FOLD_FLAG_VC_ID_MASK;",
            "    out.tile_flags = (flags >> SM120_TILE_FOLD_FLAG_TILE_FLAGS_SHIFT) & SM120_TILE_FOLD_FLAG_TILE_FLAGS_MASK;",
            "    out.stream_lane = sm120_unpack_tile_stream_lane(flags);",
            "    out.explicit_join = sm120_unpack_tile_explicit_join(flags);",
            "    return out;",
            "}",
            "",
            "// ============================================================================",
            "// Canonical LP64 POD FFI Descriptor Structs + Static Layout Proofs",
            "// ============================================================================",
            "",
        ]
    )

    for spec in SM120_HEADER_STRUCT_SPECS:
        lines.extend(_render_struct_cpp(spec))
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def render_metal_tile_abi_check_h() -> str:
    """Render ``rdma/mesh-tile-abi-check.h`` lockstep SM120 <-> Metal 4 static assertions."""
    lines: list[str] = [
        _GENERATED_BANNER.rstrip("\n"),
        "#pragma once",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#if defined(__cplusplus)",
        "#define MG_ABI_STATIC_ASSERT(cond, msg) static_assert((cond), msg)",
        "#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)",
        "#define MG_ABI_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)",
        "#else",
        "#define MG_ABI_STATIC_ASSERT(cond, msg) /* pre-C11 fallback */",
        "#endif",
        "",
        "// Lockstep SM120 <-> Metal 4 wire-codec, index-mode, monoid, and flag parity",
    ]

    for codec_m in (TileWireCodec.BF16, TileWireCodec.HAD8, TileWireCodec.HAD6_PK):
        lines.append(
            f'MG_ABI_STATIC_ASSERT(MG_TILE_CODEC_{codec_m.name} == {int(codec_m)}u, '
            f'"MG_TILE_CODEC_{codec_m.name} drifted from abi_schema.py");'
        )
    for idx_m in TileIndexMode:
        lines.append(
            f'MG_ABI_STATIC_ASSERT(MG_TILE_IDX_{idx_m.name} == {int(idx_m)}u, '
            f'"MG_TILE_IDX_{idx_m.name} drifted from abi_schema.py");'
        )
    for mon_m in TileMonoidOp:
        lines.append(
            f'MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_{mon_m.name} == {int(mon_m)}u, '
            f'"MG_TILE_MONOID_{mon_m.name} drifted from abi_schema.py");'
        )
    for flag_name in (
        "LSE_BASE_E",
        "SKIP_FWHT",
        "C2_LOCAL_LEFT",
        "C2_DIAG_GAIN",
        "AUX_WELFORD3",
        "SPIN_WAIT",
    ):
        val = int(TileFlags[flag_name])
        shift = val.bit_length() - 1
        lines.append(
            f'MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_{flag_name} == (1u << {shift}), '
            f'"MG_TILE_FLAG_{flag_name} drifted from abi_schema.py");'
        )

    lines.append("")
    lines.append("// Exact LP64 sizeof and per-field offsetof proofs for Metal 4 POD descriptors")
    for spec in METAL_HEADER_STRUCT_SPECS:
        items, total, _ = spec.layout()
        lines.append(
            f'MG_ABI_STATIC_ASSERT(sizeof({spec.name}) == {total}, '
            f'"{spec.name} ABI sizeof mismatch");'
        )
        for f, off in items:
            lines.append(
                f'MG_ABI_STATIC_ASSERT(offsetof({spec.name}, {f.name}) == {off}, '
                f'"{spec.name}.{f.name} ABI offsetof mismatch");'
            )
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def generate_abi_headers(*, repo_root: str | Path | None = None) -> dict[str, Path]:
    """Write all generated C/C++ ABI headers from canonical ``abi_schema.py``."""
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    sm120_h = root / "compiler" / "mesh_compiler" / "csrc" / "sm120_tile_abi.h"
    metal_h = root / "rdma" / "mesh-tile-abi-check.h"
    sm120_h.write_text(render_sm120_tile_abi_h(), encoding="utf-8")
    metal_h.write_text(render_metal_tile_abi_check_h(), encoding="utf-8")
    return {"sm120_tile_abi.h": sm120_h, "mesh-tile-abi-check.h": metal_h}


# ============================================================================
# 4b. Canonical MG_OP_* C/Python Parity Registry & Header Generator (#15, #28)
# ============================================================================

MG_OP_MACRO_DOMAINS: tuple[str, ...] = (
    "cgt",
    "flow_jet",
    "dpp",
    "mhc",
    "mp",
    "nav",
    "plan",
    "simdt",
    "opt",
    "codec",
)

_MG_OP_IDENT_RE: re.Pattern[str] = re.compile(r"^MG_OP_[A-Z0-9_]+$")
_MG_OP_C_ENUM_RE: re.Pattern[str] = re.compile(r"\b(MG_OP_[A-Z0-9_]+)\s*=\s*(\d+)\b")
_MG_OP_C_DEFINE_RE: re.Pattern[str] = re.compile(
    r"^\s*#\s*define\s+(MG_OP_[A-Z0-9_]+)\s+(\d+)[uUlL]*\b",
    re.MULTILINE,
)


def _strip_c_comments(text: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def _parse_c_mg_ops(header_text: str) -> dict[str, int]:
    cleaned = _strip_c_comments(header_text)
    ops: dict[str, int] = {}
    for pat in (_MG_OP_C_ENUM_RE, _MG_OP_C_DEFINE_RE):
        for match in pat.finditer(cleaned):
            name = match.group(1)
            val = int(match.group(2))
            prev = ops.get(name)
            if prev is not None and prev != val:
                raise ValueError(
                    f"Conflicting C definitions for {name}: {prev} vs {val}"
                )
            ops[name] = val
    return ops


def _parse_py_mg_ops(py_text: str) -> dict[str, int]:
    tree = ast.parse(py_text)
    ops: dict[str, int] = {}
    for stmt in tree.body:
        target_name: str | None = None
        val_node: ast.expr | None = None
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            target_name = stmt.targets[0].id
            val_node = stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            target_name = stmt.target.id
            val_node = stmt.value
        if (
            target_name is not None
            and target_name.startswith("MG_OP_")
            and isinstance(val_node, ast.Constant)
            and isinstance(val_node.value, int)
            and not isinstance(val_node.value, bool)
        ):
            ops[target_name] = int(val_node.value)
    return ops


def _classify_mg_op_domain(op_name: str) -> str:
    if op_name.startswith("MG_OP_CGT_"):
        return "cgt"
    if op_name.startswith("MG_OP_FLOW_"):
        return "flow_jet"
    if op_name.startswith("MG_OP_DPP_"):
        return "dpp"
    if op_name.startswith("MG_OP_MHC_"):
        return "mhc"
    if op_name.startswith("MG_OP_MP_"):
        return "mp"
    if op_name.startswith(
        (
            "MG_OP_NAV_",
            "MG_OP_GRAPH_PRENORM",
            "MG_OP_GRAPH_EMBED_",
            "MG_OP_GRAPH_SLICE_",
        )
    ):
        return "nav"
    if op_name.startswith(("MG_OP_PLAN_", "MG_OP_BILINEAR_")):
        return "plan"
    if op_name.startswith("MG_OP_SIMDT_"):
        return "simdt"
    if op_name.startswith("MG_OP_OPT_") or op_name == "MG_OP_UNIT_W_BWD":
        return "opt"
    if op_name.startswith(
        (
            "MG_OP_FWHT_",
            "MG_OP_LINEAR_I8",
            "MG_OP_WCODEC_",
            "MG_OP_BLOCK_SPLIT_",
            "MG_OP_ACT_WIRE_",
            "MG_OP_WIRE_TO_",
            "MG_OP_KV_COMPRESSED_",
            "MG_OP_QUANT_",
        )
    ):
        return "codec"
    return "other"


@dataclass(frozen=True)
class MgOpParityReport:
    """Machine-readable C (``rdma/mesh-graph.h``) vs Python (``numerics_ir.py``) ``MG_OP_*`` parity audit."""

    c_op_count: int
    py_op_count: int
    shared_ops: dict[str, int]
    value_mismatches: dict[str, tuple[int, int]]
    c_only_macro_ops: dict[str, tuple[tuple[str, int], ...]]
    py_only_ops: dict[str, int]

    @property
    def c_only_count(self) -> int:
        return sum(len(items) for items in self.c_only_macro_ops.values())

    @property
    def py_only_count(self) -> int:
        return len(self.py_only_ops)

    @property
    def is_value_consistent(self) -> bool:
        return len(self.value_mismatches) == 0

    @property
    def is_fully_converged(self) -> bool:
        return (
            len(self.value_mismatches) == 0
            and self.c_only_count == 0
            and self.py_only_count == 0
        )

    def family_counts(self) -> dict[str, int]:
        return {fam: len(items) for fam, items in self.c_only_macro_ops.items()}

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "c_op_count": self.c_op_count,
            "py_op_count": self.py_op_count,
            "shared_count": len(self.shared_ops),
            "value_mismatch_count": len(self.value_mismatches),
            "c_only_count": self.c_only_count,
            "py_only_count": self.py_only_count,
            "c_only_by_family": self.family_counts(),
            "py_only_ops": dict(self.py_only_ops),
            "is_value_consistent": self.is_value_consistent,
            "is_fully_converged": self.is_fully_converged,
        }


def audit_mg_op_c_python_parity(
    repo_root: str | Path | None = None,
) -> MgOpParityReport:
    """Audit ``MG_OP_*`` opcode parity between ``rdma/mesh-graph.h`` and ``numerics_ir.py``."""
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    header_path = root / "rdma" / "mesh-graph.h"
    numerics_path = root / "compiler" / "mesh_compiler" / "numerics_ir.py"
    if not header_path.is_file():
        raise FileNotFoundError(f"Missing C opcode header: {header_path}")
    if not numerics_path.is_file():
        raise FileNotFoundError(f"Missing Python opcode module: {numerics_path}")

    c_ops = _parse_c_mg_ops(header_path.read_text(encoding="utf-8"))
    py_ops = _parse_py_mg_ops(numerics_path.read_text(encoding="utf-8"))

    shared_keys = sorted(set(c_ops) & set(py_ops))
    shared_ops: dict[str, int] = {}
    value_mismatches: dict[str, tuple[int, int]] = {}
    for key in shared_keys:
        c_val = c_ops[key]
        py_val = py_ops[key]
        if c_val == py_val:
            shared_ops[key] = c_val
        else:
            value_mismatches[key] = (c_val, py_val)

    c_only_buckets: dict[str, list[tuple[str, int]]] = {
        fam: [] for fam in MG_OP_MACRO_DOMAINS
    }
    other_bucket: list[tuple[str, int]] = []
    for key in sorted(set(c_ops) - set(py_ops), key=lambda k: (c_ops[k], k)):
        fam = _classify_mg_op_domain(key)
        if fam in c_only_buckets:
            c_only_buckets[fam].append((key, c_ops[key]))
        else:
            other_bucket.append((key, c_ops[key]))

    c_only_macro_ops: dict[str, tuple[tuple[str, int], ...]] = {
        fam: tuple(items) for fam, items in c_only_buckets.items() if items
    }
    if other_bucket:
        c_only_macro_ops["other"] = tuple(other_bucket)

    py_only_ops: dict[str, int] = {
        key: py_ops[key]
        for key in sorted(set(py_ops) - set(c_ops), key=lambda k: (py_ops[k], k))
    }

    return MgOpParityReport(
        c_op_count=len(c_ops),
        py_op_count=len(py_ops),
        shared_ops=shared_ops,
        value_mismatches=value_mismatches,
        c_only_macro_ops=c_only_macro_ops,
        py_only_ops=py_only_ops,
    )


def emit_mg_op_enum_c_header(
    ops: Mapping[str, int],
    *,
    enum_name: str = "mesh_graph_op_kind",
) -> str:
    """Deterministically render a C/C++ ``enum`` header for canonical ``MG_OP_*`` opcodes."""
    if not enum_name or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", enum_name):
        raise ValueError(f"Invalid C enum name: {enum_name!r}")

    seen_values: dict[int, str] = {}
    validated: list[tuple[str, int]] = []
    for raw_name, raw_val in ops.items():
        if not isinstance(raw_name, str) or _MG_OP_IDENT_RE.fullmatch(raw_name) is None:
            raise ValueError(f"Invalid MG_OP_* identifier: {raw_name!r}")
        if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 0:
            raise ValueError(
                f"Opcode {raw_name!r} must have a non-negative int value, got {raw_val!r}"
            )
        prev = seen_values.get(raw_val)
        if prev is not None and prev != raw_name:
            raise ValueError(
                f"Duplicate MG_OP_* value {raw_val}: {prev!r} vs {raw_name!r}"
            )
        seen_values[raw_val] = raw_name
        validated.append((raw_name, raw_val))

    ordered = sorted(validated, key=lambda item: (item[1], item[0]))
    pad = max((len(name) for name, _ in ordered), default=0)
    lines: list[str] = [
        _GENERATED_BANNER.rstrip("\n"),
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        f"enum {enum_name} {{",
    ]
    for idx, (name, val) in enumerate(ordered):
        comma = "," if idx + 1 < len(ordered) else ""
        lines.append(f"    {name.ljust(pad)} = {val}{comma}")
    lines.append("};")
    return "\n".join(lines) + "\n"


# ============================================================================
# 5. Sub-100ms Cross-Language ABI Drift Verifier
# ============================================================================


@dataclass(frozen=True)
class AbiVerificationReport:
    """Structured result of ``verify_cross_language_abi``."""

    ok: bool
    checked_items: tuple[str, ...]
    errors: tuple[str, ...]
    elapsed_ms: float

    def raise_if_failed(self) -> None:
        if not self.ok:
            joined = "\n  - ".join(self.errors)
            raise AssertionError(
                f"Cross-language ABI verification failed ({len(self.errors)} errors):\n  - {joined}"
            )


def _check_msl_constants(mm_text: str, errors: list[str], checked: list[str]) -> None:
    expected: dict[str, int] = {
        "CODEC_BF16": int(TileWireCodec.BF16),
        "CODEC_HAD8": int(TileWireCodec.HAD8),
        "CODEC_HAD6_PK": int(TileWireCodec.HAD6_PK),
        "IDX_CONTIG": int(TileIndexMode.CONTIG),
        "IDX_GATHER": int(TileIndexMode.GATHER),
        "IDX_SCATTER": int(TileIndexMode.SCATTER),
        "MONOID_OVERWRITE": int(TileMonoidOp.OVERWRITE),
        "MONOID_C0_ADD": int(TileMonoidOp.C0_ADD),
        "MONOID_C1_ONLINE_SOFTMAX": int(TileMonoidOp.C1_ONLINE_SOFTMAX),
        "MONOID_C2_AFFINE_SCAN": int(TileMonoidOp.C2_AFFINE_SCAN),
        "MONOID_C0_MAX": int(TileMonoidOp.C0_MAX),
        "MONOID_C0_MIN": int(TileMonoidOp.C0_MIN),
        "MONOID_C1_WELFORD": int(TileMonoidOp.C1_WELFORD),
        "MONOID_C1_ONLINE_LSE": int(TileMonoidOp.C1_ONLINE_LSE),
        "FLAG_LSE_BASE_E": int(TileFlags.LSE_BASE_E),
        "FLAG_SKIP_FWHT": int(TileFlags.SKIP_FWHT),
        "FLAG_C2_LOCAL_LEFT": int(TileFlags.C2_LOCAL_LEFT),
        "FLAG_C2_DIAG_GAIN": int(TileFlags.C2_DIAG_GAIN),
        "FLAG_SPIN_WAIT": int(TileFlags.SPIN_WAIT),
    }
    pat = re.compile(
        r"constant\s+uint\s+([A-Z0-9_]+)\s*=\s*(?:(1u?\s*<<\s*\d+)|(\d+)u?)\s*;"
    )
    found: dict[str, int] = {}
    for m in pat.finditer(mm_text):
        name = m.group(1)
        if m.group(2) is not None:
            shift = int(m.group(2).split("<<")[1].strip())
            found[name] = 1 << shift
        else:
            found[name] = int(m.group(3))
    for name, exp in expected.items():
        if name not in found:
            errors.append(f"rdma/mesh-tile-transfer.mm missing MSL constant {name}")
        elif found[name] != exp:
            errors.append(
                f"rdma/mesh-tile-transfer.mm MSL constant {name}={found[name]} != schema {exp}"
            )
    checked.append(f"rdma/mesh-tile-transfer.mm MSL constants ({len(expected)} checked)")


def verify_cross_language_abi(
    *,
    repo_root: str | Path | None = None,
) -> AbiVerificationReport:
    """Verify zero ABI drift across Python, CUDA C++, Metal ObjC++/MSL, and headers."""
    t0 = time.perf_counter()
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    checked: list[str] = []
    errors: list[str] = []

    # 1. Bitfield non-overlap & pack/unpack round-trip
    pub_sample = pack_sm120_tile_publish_op_flags(
        wire_codec=TileWireCodec.HAD6_PK,
        index_mode=TileIndexMode.GATHER,
        vc_id=0xA5,
        tile_flags=TileFlags.SKIP_FWHT | TileFlags.C2_LOCAL_LEFT,
        stream_lane=5,
        explicit_join=True,
    )
    pub_unpacked = unpack_sm120_tile_publish_op_flags(pub_sample)
    if pub_unpacked != {
        "wire_codec": 3,
        "index_mode": 1,
        "vc_id": 0xA5,
        "tile_flags": int(TileFlags.SKIP_FWHT | TileFlags.C2_LOCAL_LEFT),
        "stream_lane": 5,
        "explicit_join": 1,
    }:
        errors.append(f"Publish flag round-trip mismatch: {pub_unpacked}")

    fold_sample = pack_sm120_tile_fold_op_flags(
        wire_codec=TileWireCodec.HAD8,
        index_mode=TileIndexMode.SCATTER,
        monoid_op=TileMonoidOp.C1_WELFORD,
        vc_id=0x5A,
        tile_flags=TileFlags.LSE_BASE_E | TileFlags.SKIP_FWHT,
        stream_lane=7,
        explicit_join=True,
    )
    fold_unpacked = unpack_sm120_tile_fold_op_flags(fold_sample)
    if fold_unpacked != {
        "wire_codec": 2,
        "index_mode": 2,
        "monoid_op": 6,
        "vc_id": 0x5A,
        "tile_flags": int(TileFlags.LSE_BASE_E | TileFlags.SKIP_FWHT),
        "stream_lane": 7,
        "explicit_join": 1,
    }:
        errors.append(f"Fold flag round-trip mismatch: {fold_unpacked}")

    # Verify FWHT soundness stripping for non-linear monoids and C2_DIAG_GAIN
    stripped_max = pack_sm120_tile_flags(skip_fwht=True, monoid_op=TileMonoidOp.C0_MAX)
    if stripped_max & SM120_TILE_FLAG_SKIP_FWHT:
        errors.append("pack_sm120_tile_flags failed to strip SKIP_FWHT on C0_MAX")
    stripped_diag = pack_sm120_tile_flags(
        skip_fwht=True, c2_diag_gain=True, monoid_op=TileMonoidOp.C2_AFFINE_SCAN
    )
    if stripped_diag & SM120_TILE_FLAG_SKIP_FWHT:
        errors.append("pack_sm120_tile_flags failed to strip SKIP_FWHT on C2_DIAG_GAIN")
    # Verify canonical byte-layout & tail-scale alignment contracts
    for probe_n in (0, 1, 3, 4, 5, 64, 127, 128, 4097):
        if tail_scale_offset_bytes(probe_n) != ((probe_n + 3) & ~3):
            errors.append(
                f"tail_scale_offset_bytes({probe_n}) drifted from 4B mask contract"
            )
    if tail_scaled_buffer_nbytes(17, 64) != align_up_bytes(
        tail_scale_offset_bytes(17 * 64) + 17 * 4, 256
    ):
        errors.append("tail_scaled_buffer_nbytes(17, 64) contract mismatch")
    if emit_tail_scale_offset_c_expr("total_elems") != "((total_elems + 3LL) & ~3LL)":
        errors.append("emit_tail_scale_offset_c_expr drifted from 4B CUDA contract")
    if kv_slot_bytes("keqv_bs46", 512, rotary_dim=128) != 304:
        errors.append("kv_slot_bytes('keqv_bs46', 512, rotary_dim=128) != 304")
    checked.append("BitFieldLayout non-overlap, pack/unpack round-trip, & FWHT soundness")

    # 2. Python ctypes.Structure sizeof & offsetof checks
    for spec in ALL_POD_STRUCT_SPECS:
        cls = CANONICAL_CTYPES_MAP[spec.name]
        if ctypes.sizeof(cls) != spec.size_bytes:
            errors.append(
                f"{spec.name} ctypes.sizeof={ctypes.sizeof(cls)} != {spec.size_bytes}"
            )
        for f, off in spec.layout()[0]:
            actual = getattr(cls, f.name).offset
            if actual != off:
                errors.append(f"{spec.name}.{f.name} offset={actual} != {off}")
    checked.append(f"Python ctypes POD layouts ({len(ALL_POD_STRUCT_SPECS)} structs)")

    # 3. Generated header byte-for-byte freshness checks
    sm120_h_path = root / "compiler" / "mesh_compiler" / "csrc" / "sm120_tile_abi.h"
    if not sm120_h_path.is_file():
        errors.append(f"Missing generated header: {sm120_h_path}")
    elif sm120_h_path.read_text(encoding="utf-8") != render_sm120_tile_abi_h():
        errors.append(
            "Stale generated header: compiler/mesh_compiler/csrc/sm120_tile_abi.h "
            "(run `python -m mesh_compiler.abi_schema --generate`)"
        )
    else:
        checked.append("csrc/sm120_tile_abi.h matches canonical schema byte-for-byte")

    metal_h_path = root / "rdma" / "mesh-tile-abi-check.h"
    if not metal_h_path.is_file():
        errors.append(f"Missing generated header: {metal_h_path}")
    elif metal_h_path.read_text(encoding="utf-8") != render_metal_tile_abi_check_h():
        errors.append(
            "Stale generated header: rdma/mesh-tile-abi-check.h "
            "(run `python -m mesh_compiler.abi_schema --generate`)"
        )
    else:
        checked.append("rdma/mesh-tile-abi-check.h matches canonical schema byte-for-byte")

    # 4. CUDA .cu single-source inclusion & zero-duplicate-definition checks
    forbidden_cu_defs = (
        "struct Sm120TilePublishDesc {",
        "struct Sm120TileAwaitFoldDesc {",
        "struct Sm120NicRailGraphOpDesc {",
        "struct Sm120NicRailVcPtrs {",
        "struct Sm120OpDesc {",
        "struct Sm120CuFuncLaunchDesc {",
        "enum Sm120TileWireCodec",
        "enum Sm120TileIndexMode",
        "enum Sm120TileMonoidOp",
        "enum Sm120TileFlags",
        "enum Sm120GraphOpKind",
        "enum Sm120EwSubOp",
    )
    for rel_cu in (
        "compiler/mesh_compiler/csrc/sm120_ep_ipc.cu",
        "compiler/mesh_compiler/csrc/sm120_graph_exec.cu",
    ):
        cu_path = root / rel_cu
        if not cu_path.is_file():
            errors.append(f"Missing CUDA source: {rel_cu}")
            continue
        txt = cu_path.read_text(encoding="utf-8")
        if '#include "sm120_tile_abi.h"' not in txt:
            errors.append(f'{rel_cu} does not #include "sm120_tile_abi.h"')
        for pat_s in forbidden_cu_defs:
            if pat_s in txt:
                errors.append(
                    f"{rel_cu} contains duplicate ABI definition `{pat_s}` "
                    f"(must come solely from sm120_tile_abi.h)"
                )
        checked.append(f"{rel_cu} includes sm120_tile_abi.h with 0 duplicate ABI defs")

    # 5. Metal header include & MSL constant lockstep checks
    metal_transfer_h = root / "rdma" / "mesh-tile-transfer.h"
    if not metal_transfer_h.is_file():
        errors.append("Missing rdma/mesh-tile-transfer.h")
    else:
        h_txt = metal_transfer_h.read_text(encoding="utf-8")
        if '#include "mesh-tile-abi-check.h"' not in h_txt:
            errors.append(
                'rdma/mesh-tile-transfer.h does not #include "mesh-tile-abi-check.h"'
            )
        else:
            checked.append("rdma/mesh-tile-transfer.h includes mesh-tile-abi-check.h")

    metal_transfer_mm = root / "rdma" / "mesh-tile-transfer.mm"
    if not metal_transfer_mm.is_file():
        errors.append("Missing rdma/mesh-tile-transfer.mm")
    else:
        _check_msl_constants(
            metal_transfer_mm.read_text(encoding="utf-8"), errors, checked
        )

    # 6. Python consumer single-source checks (zero duplicated ctypes.Structure defs)
    py_consumer_rules: Mapping[str, tuple[str, ...]] = {
        "compiler/mesh_compiler/sm120_ep_ipc.py": (
            "class Sm120TilePublishDesc(",
            "class Sm120TileAwaitFoldDesc(",
            "class Sm120NicRailVcPtrs(",
        ),
        "compiler/mesh_compiler/sm120_backend.py": (
            "class Sm120OpDesc(",
            "class Sm120CuFuncLaunchDesc(",
            "class Sm120Fa4FnTable(",
        ),
        "compiler/mesh_compiler/fx_cuda_sass.py": (
            "SM120_GRAPH_OP_TILE_PUBLISH = 22",
            "SM120_TILE_MONOID_C1_WELFORD = 6",
        ),
        "compiler/mesh_compiler/metal_ep_rdma.py": (
            "class MgTilePublishDesc(",
            "class MgTileAwaitFoldDesc(",
        ),
    }
    for rel_py, forbidden in py_consumer_rules.items():
        py_path = root / rel_py
        if not py_path.is_file():
            errors.append(f"Missing Python consumer: {rel_py}")
            continue
        txt = py_path.read_text(encoding="utf-8")
        if "from .abi_schema import" not in txt:
            errors.append(f"{rel_py} does not import from `.abi_schema`")
        for pat_s in forbidden:
            if pat_s in txt:
                errors.append(
                    f"{rel_py} still defines duplicated ABI item `{pat_s}` "
                    f"(must import from .abi_schema)"
                )
        checked.append(f"{rel_py} delegates ABI definitions to .abi_schema")

    # 7. MG_OP_* C/Python parity & value-mismatch verification (#15, #28)
    try:
        mg_report = audit_mg_op_c_python_parity(root)
    except (FileNotFoundError, ValueError) as exc:
        errors.append(f"MG_OP_* parity audit failed: {exc}")
    else:
        for op_name, (c_val, py_val) in mg_report.value_mismatches.items():
            errors.append(
                f"MG_OP_* value mismatch for {op_name}: "
                f"rdma/mesh-graph.h={c_val} != numerics_ir.py={py_val}"
            )
        if mg_report.shared_ops:
            rendered_enum = emit_mg_op_enum_c_header(mg_report.shared_ops)
            for op_name in mg_report.shared_ops:
                if op_name not in rendered_enum:
                    errors.append(
                        f"emit_mg_op_enum_c_header omitted shared opcode {op_name}"
                    )
                    break
        checked.append(
            f"MG_OP_* C/Python parity ({len(mg_report.shared_ops)} shared exact, "
            f"{len(mg_report.value_mismatches)} mismatches; burn-down: "
            f"{mg_report.c_only_count} C-only/{len(mg_report.c_only_macro_ops)} families, "
            f"{mg_report.py_only_count} Py-only)"
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AbiVerificationReport(
        ok=(len(errors) == 0),
        checked_items=tuple(checked),
        errors=tuple(errors),
        elapsed_ms=elapsed_ms,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Canonical Cross-Language ABI Schema generator & verifier."
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Regenerate sm120_tile_abi.h and rdma/mesh-tile-abi-check.h.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify zero ABI drift across Python, CUDA C++, and Metal 4.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Override repository root path.",
    )
    args = parser.parse_args(argv)
    if not args.generate and not args.verify:
        args.verify = True

    if args.generate:
        paths = generate_abi_headers(repo_root=args.repo_root)
        for name, p in paths.items():
            print(f"[abi_schema] generated {name} -> {p}")

    if args.verify:
        report = verify_cross_language_abi(repo_root=args.repo_root)
        for item in report.checked_items:
            print(f"[abi_schema] OK: {item}")
        if not report.ok:
            for err in report.errors:
                print(f"[abi_schema] FAIL: {err}", file=sys.stderr)
            print(
                f"[abi_schema] FAILED ({len(report.errors)} errors, "
                f"{report.elapsed_ms:.2f} ms)",
                file=sys.stderr,
            )
            return 1
        print(
            f"[abi_schema] ALL CHECKS PASSED ({len(report.checked_items)} suites, "
            f"{report.elapsed_ms:.2f} ms)"
        )
    return 0


__all__ = [
    "ALL_POD_STRUCT_SPECS",
    "AbiVerificationReport",
    "BitFieldLayout",
    "BitFieldSpec",
    "CANONICAL_CTYPES_MAP",
    "EDGE_BUFFER_ALIGN_BYTES",
    "FractionalRoPEGeometry",
    "MESH_TILE_QUANTUM",
    "METAL_HEADER_STRUCT_SPECS",
    "MG_OP_MACRO_DOMAINS",
    "MG_TILE_AWAIT_FOLD_DESC_SPEC",
    "MG_TILE_CODEC_BF16",
    "MG_TILE_CODEC_HAD6_PK",
    "MG_TILE_CODEC_HAD8",
    "MG_TILE_FLAG_AUX_WELFORD3",
    "MG_TILE_FLAG_C2_DIAG_GAIN",
    "MG_TILE_FLAG_C2_LOCAL_LEFT",
    "MG_TILE_FLAG_LSE_BASE_E",
    "MG_TILE_FLAG_SKIP_FWHT",
    "MG_TILE_FLAG_SPIN_WAIT",
    "MG_TILE_IDX_CONTIG",
    "MG_TILE_IDX_GATHER",
    "MG_TILE_IDX_SCATTER",
    "MG_TILE_MONOID_C0_ADD",
    "MG_TILE_MONOID_C0_MAX",
    "MG_TILE_MONOID_C0_MIN",
    "MG_TILE_MONOID_C1_ONLINE_LSE",
    "MG_TILE_MONOID_C1_ONLINE_SOFTMAX",
    "MG_TILE_MONOID_C1_WELFORD",
    "MG_TILE_MONOID_C2_AFFINE_SCAN",
    "MG_TILE_MONOID_OVERWRITE",
    "MG_TILE_PUBLISH_DESC_SPEC",
    "MatmulTileFactorization",
    "MgOpParityReport",
    "MgTileAwaitFoldDesc",
    "MgTilePublishDesc",
    "NON_FWHT_MONOID_OPS",
    "PodFieldSpec",
    "PodStructSpec",
    "ROPE_CODE_TO_LAYOUT",
    "ROPE_LAYOUT_CONTIGUOUS_NEOX",
    "ROPE_LAYOUT_INTERLEAVED",
    "ROPE_LAYOUT_PROPORTIONAL_NEOX",
    "ROPE_LAYOUT_TO_CODE",
    "SM120_CU_FUNC_FLAG_BIND_SLOTS",
    "SM120_CU_FUNC_LAUNCH_DESC_SPEC",
    "SM120_CU_FUNC_MAX_PARAMS",
    "SM120_EW_ADD",
    "SM120_EW_ADD_CONST",
    "SM120_EW_ADD_SCALE",
    "SM120_EW_CAST_BF16_F32",
    "SM120_EW_CAST_F32_BF16",
    "SM120_EW_CLAMP",
    "SM120_EW_COPY",
    "SM120_EW_DIV",
    "SM120_EW_EXP",
    "SM120_EW_GELU",
    "SM120_EW_GELU_MUL",
    "SM120_EW_MUL",
    "SM120_EW_MUL_SLICE",
    "SM120_EW_NEG",
    "SM120_EW_RELU",
    "SM120_EW_RES_SCALE",
    "SM120_EW_RSQRT",
    "SM120_EW_RSUB_CONST",
    "SM120_EW_SCALE",
    "SM120_EW_SIGMOID",
    "SM120_EW_SILU",
    "SM120_EW_SILU_MUL",
    "SM120_EW_SOFTCAP",
    "SM120_EW_SUB",
    "SM120_EW_TANH",
    "SM120_FA4_FN_TABLE_SPEC",
    "SM120_GRAPH_MAX_AUX_STREAMS",
    "SM120_GRAPH_NON_TILE_JOIN_BIT",
    "SM120_GRAPH_OP_CONCAT",
    "SM120_GRAPH_OP_CONTRACT",
    "SM120_GRAPH_OP_CONTRACT_FP8",
    "SM120_GRAPH_OP_CONTRACT_MIXED_NVFP4",
    "SM120_GRAPH_OP_CROSSING_SUM_NORM",
    "SM120_GRAPH_OP_CU_FUNCTION",
    "SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD",
    "SM120_GRAPH_OP_ELEMENTWISE",
    "SM120_GRAPH_OP_EMBEDDING",
    "SM120_GRAPH_OP_FA4_BF16",
    "SM120_GRAPH_OP_FA4_TYPED",
    "SM120_GRAPH_OP_GATE_UP_ACT",
    "SM120_GRAPH_OP_GATHER_ROWS",
    "SM120_GRAPH_OP_HEAD_NORM_ROPE",
    "SM120_GRAPH_OP_LINEAR",
    "SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD",
    "SM120_GRAPH_OP_NIC_AWAIT_FOLD",
    "SM120_GRAPH_OP_NIC_PUBLISH",
    "SM120_GRAPH_OP_OPT_ADAMW",
    "SM120_GRAPH_OP_OPT_MUON_NS",
    "SM120_GRAPH_OP_PACK_DOMAIN",
    "SM120_GRAPH_OP_RMS_NORM",
    "SM120_GRAPH_OP_STREAM_JOIN",
    "SM120_GRAPH_OP_TILE_AWAIT_FOLD",
    "SM120_GRAPH_OP_TILE_PUBLISH",
    "SM120_GRAPH_OP_TRANSPOSE",
    "SM120_GRAPH_OP_ZERO_F32",
    "SM120_HEADER_STRUCT_SPECS",
    "SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC",
    "SM120_NIC_RAIL_VC_PTRS_SPEC",
    "SM120_OP_DESC_SPEC",
    "SM120_TILE_AWAIT_FOLD_DESC_SPEC",
    "SM120_TILE_CODEC_BF16",
    "SM120_TILE_CODEC_HAD6_PK",
    "SM120_TILE_CODEC_HAD8",
    "SM120_TILE_CODEC_RAW_U8",
    "SM120_TILE_FLAGS_MASK",
    "SM120_TILE_FLAG_C2_DIAG_GAIN",
    "SM120_TILE_FLAG_C2_LOCAL_LEFT",
    "SM120_TILE_FLAG_LSE_BASE_E",
    "SM120_TILE_FLAG_SKIP_FWHT",
    "SM120_TILE_FOLD_FLAGS_LAYOUT",
    "SM120_TILE_IDX_CONTIG",
    "SM120_TILE_IDX_GATHER",
    "SM120_TILE_IDX_SCATTER",
    "SM120_TILE_MONOID_C0_ADD",
    "SM120_TILE_MONOID_C0_MAX",
    "SM120_TILE_MONOID_C0_MIN",
    "SM120_TILE_MONOID_C1_ONLINE_LSE",
    "SM120_TILE_MONOID_C1_ONLINE_SOFTMAX",
    "SM120_TILE_MONOID_C1_WELFORD",
    "SM120_TILE_MONOID_C2_AFFINE_SCAN",
    "SM120_TILE_MONOID_OVERWRITE",
    "SM120_TILE_PUBLISH_DESC_SPEC",
    "SM120_TILE_PUBLISH_FLAGS_LAYOUT",
    "Sm120CuFuncLaunchDesc",
    "Sm120EwSubOp",
    "Sm120Fa4FnTable",
    "Sm120GraphOpKind",
    "Sm120NicRailGraphOpDesc",
    "Sm120NicRailVcPtrs",
    "Sm120OpDesc",
    "Sm120TileAwaitFoldDesc",
    "Sm120TilePublishDesc",
    "TAIL_SCALE_ALIGN_BYTES",
    "TAIL_SCALE_BLOCK_ELEMS",
    "TileFlags",
    "TileIndexMode",
    "TileMonoidOp",
    "TileWireCodec",
    "align_up_bytes",
    "audit_mg_op_c_python_parity",
    "build_ctypes_structure",
    "emit_mg_op_enum_c_header",
    "emit_tail_scale_offset_c_expr",
    "fractional_rope_geometry",
    "generate_abi_headers",
    "is_tile_multiple",
    "keqv_bs46_slot_bytes",
    "keqv_had6_slot_bytes",
    "kv_half_bytes",
    "kv_half_data_bytes",
    "kv_half_scale_bytes",
    "kv_slot_bytes",
    "normalize_rope_layout",
    "pack_sm120_tile_flags",
    "pack_sm120_tile_fold_op_flags",
    "pack_sm120_tile_publish_op_flags",
    "render_metal_tile_abi_check_h",
    "render_sm120_tile_abi_h",
    "require_tile_multiple",
    "resolve_tile_index_mode",
    "resolve_tile_monoid_op",
    "resolve_tile_wire_codec",
    "sanitize_sm120_tile_flags",
    "sw_had_slot_bytes",
    "tail_scale_offset_bytes",
    "tail_scaled_buffer_nbytes",
    "unpack_sm120_tile_fold_op_flags",
    "unpack_sm120_tile_publish_op_flags",
    "validate_positive_int",
    "verify_cross_language_abi",
    "wire_row_bytes",
]


if __name__ == "__main__":
    raise SystemExit(main())
