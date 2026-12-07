# SPDX-License-Identifier: Apache-2.0
"""Canonical Cross-Language ABI Schema, Opcodes, CodecDescriptor, and POD Layouts.

Single source of truth for:
  - ``MG_OP_*``, ``MG_DTYPE_*``, ``MG_BUF_*``, ``MG_WIRE_*``, ``MG_EW_*`` constants.
  - Factorized 32-bit ``CodecDescriptor`` (``AtomId x ScaleFmt x BasisKind x SparseK x LutKind``).
  - Shared SM120 CUDA <-> Metal 4 tile-transport enums, bitfields, and LP64 POD structs.
  - Canonical byte-layout, tail-scale, RoPE-geometry, and KV-slot contracts.

Pure Python stdlib only.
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

def _parse_c_uint_defines(path: Path) -> dict[str, int]:
    """Parse ``#define NAME <uint>u`` constants directly from a canonical C header."""
    text = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.DOTALL))
    out: dict[str, int] = {}
    for m in re.finditer(r"^\s*#\s*define\s+([A-Z][A-Z0-9_]*)\s+(0x[0-9a-fA-F]+|\d+)[uUlL]*\b", text, re.MULTILINE):
        out[m.group(1)] = int(m.group(2), 0)
    return out


_MESH_CODEC_H_PATH = Path(__file__).resolve().parents[2] / "rdma" / "mesh-codec.h"
_MESH_CODEC_DEFS = _parse_c_uint_defines(_MESH_CODEC_H_PATH) if _MESH_CODEC_H_PATH.is_file() else {}
MESH_PAGE_BYTES: int = 4096
MESH_HAD_I8_BLK_ELEMS: int = _MESH_CODEC_DEFS.get("MESH_HAD_I8_BLK_ELEMS", 64)
MESH_HAD_I8_BLK_BYTES: int = _MESH_CODEC_DEFS.get("MESH_HAD_I8_BLK_BYTES", 68)
MESH_HAD_I8_BLKS_PAGE: int = _MESH_CODEC_DEFS.get("MESH_HAD_I8_BLKS_PAGE", 60)
MESH_HAD_I6_BLK_ELEMS: int = _MESH_CODEC_DEFS.get("MESH_HAD_I6_BLK_ELEMS", 64)
MESH_HAD_I6_BLK_BYTES: int = _MESH_CODEC_DEFS.get("MESH_HAD_I6_BLK_BYTES", 52)
MESH_HAD_I6_BLKS_PAGE: int = _MESH_CODEC_DEFS.get("MESH_HAD_I6_BLKS_PAGE", 78)

# Page-self-contained wire codec layout derived from rdma/mesh-codec.h:
# (blocks_per_page, blk_payload_bytes, scale_off_bytes, eff_bpe)
WIRE_CODEC_PAGE_SPEC: dict[str, tuple[int, int, int, float]] = {
    "bf16": (32, 128, 0, 16.0),
    "fp32": (16, 256, 0, 32.0),
    "had8": (
        MESH_HAD_I8_BLKS_PAGE,
        MESH_HAD_I8_BLK_ELEMS,
        MESH_HAD_I8_BLKS_PAGE * MESH_HAD_I8_BLK_ELEMS,
        round((MESH_PAGE_BYTES * 8.0) / float(MESH_HAD_I8_BLKS_PAGE * MESH_HAD_I8_BLK_ELEMS), 4),
    ),
    "had6_pk": (
        MESH_HAD_I6_BLKS_PAGE,
        (MESH_HAD_I6_BLK_ELEMS * 6) // 8,
        MESH_HAD_I6_BLKS_PAGE * ((MESH_HAD_I6_BLK_ELEMS * 6) // 8),
        round((MESH_PAGE_BYTES * 8.0) / float(MESH_HAD_I6_BLKS_PAGE * MESH_HAD_I6_BLK_ELEMS), 4),
    ),
}


# ============================================================================
# 1. Canonical MeshIR Buffer / Dtype / Wire / Elementwise / Op ABI Constants
# ============================================================================

MG_BUF_WEIGHT = 0
MG_BUF_ARENA = 1
MG_BUF_STATE = 2
MG_BUF_VIEW = 3
MG_BUF_TRANSIENT = 4
MG_BUF_PAGETABLE = 5

MG_DTYPE_BF16 = 0
MG_DTYPE_F16 = 1
MG_DTYPE_F32 = 2
MG_DTYPE_I32 = 3
MG_DTYPE_U32 = 4

MG_WIRE_BF16 = 0
MG_WIRE_F32 = 1
MG_WIRE_GATHER = 2
MG_WIRE_HAD8 = 3
MG_WIRE_HAD8_GATHER = 4
MG_WIRE_AUTO = 5
MG_WIRE_HAD6_PK = 6

MG_WIRE_F32_SCALE = 1 << 0
MG_WIRE_WRITE_F16 = 1 << 1
MG_WIRE_USE_PAGE_TABLE = 1 << 2
MG_WIRE_TRAILER_SCALE = 1 << 3

MG_DRAFT_MASK_PARALLEL = 0
MG_DRAFT_MASK_CAUSAL = 1
MG_DRAFT_MASK_BLOCK_RECURRENT = 2

MG_EW_ADD = 0
MG_EW_MUL = 1
MG_EW_SCALE = 2
MG_EW_ADD_SCALE = 3
MG_EW_GELU = 4
MG_EW_SILU = 5
MG_EW_RELU = 6
MG_EW_COPY = 7
MG_EW_MUL_SLICE = 8
MG_EW_RES_SCALE = 9
MG_EW_TANH = 10
MG_EW_SOFTCAP = 11
MG_EW_SIGMOID = 12
MG_EW_SUB = 13
MG_EW_ADD_CONST = 14
MG_EW_RSUB_CONST = 15

MG_OP_EMBEDDING = 1
MG_OP_LINEAR = 2
MG_OP_LINEAR_PUBLISH = 3
MG_OP_CROSSING_SUM_NORM = 4
MG_OP_RMS_NORM = 5
MG_OP_HEAD_NORM_ROPE = 6
MG_OP_KV_SDPA_DECODE = 7
MG_OP_GATE_UP_ACT = 8
MG_OP_PLE_GATE = 9
MG_OP_ELEMENTWISE = 10
MG_OP_VOCAB_ARGMAX = 11
MG_OP_ALLREDUCE = 12
MG_OP_CONCAT = 13
MG_OP_SPEC_VERIFY_COMMIT = 14
MG_OP_WRITE_TOK_SLOT = 15
MG_OP_MP_NORM = 18
MG_OP_LINEAR_DX = 29
MG_OP_LINEAR_DW = 30
MG_OP_ZERO_F32 = 42
MG_OP_WCODEC_LINEAR = 67
MG_OP_WCODEC_LINEAR_PUBLISH = 68
MG_OP_BLOCK_SPLIT_PACK = 69
MG_OP_MOE_GROUPED_WCODEC = 70
MG_OP_ACT_WIRE_CODEC = 71
MG_OP_WIRE_TO_WCODEC_ACT = 72
MG_OP_KV_COMPRESSED_STORE = 73
MG_OP_PAGED_MIXED_ATTENTION = 74
MG_OP_SCONV_UPDATE = 75
MG_OP_ATTN_RES_MIX = 76
MG_OP_ROUTER_SUBSPACE_ALLREDUCE = 77
MG_OP_STOCHASTIC_SAMPLE_VERIFY = 78
MG_OP_INKLING2_QKVR_PREP = 82
MG_OP_LOOP_GATE_NORM = 83
MG_OP_MP_NORM_PAIR_CAT = 84
MG_OP_MOE_GROUPED_WCODEC_PUBLISH = 85
MG_OP_CROSSING_SUM_SCONV = 86
MG_OP_PARALLEL_FORK = 87
MG_OP_PARALLEL_JOIN = 88
MG_OP_DUAL_CROSSING_NORM = 89
MG_OP_ATTN_SPLIT_MERGE = 90
MG_OP_MOE_ROUTE_BUCKET = 91
MG_OP_QUANT_MATERIALIZE = 92
MG_OP_CTRL_PAIR_DOWN = 93
MG_OP_CTRL_UP_GATE_NORM = 94
MG_OP_EP_RDMA_DISPATCH = 95
MG_OP_EP_RDMA_COMBINE = 96
MG_OP_MARKOV_CHAIN = 97
MG_OP_HIER_SOFTMAX_REDUCE = 98
MG_OP_SCONV_COMMIT = 99
MG_OP_TRANSPOSE = 100
MG_OP_GATHER_ROWS = 101
MG_OP_WEIGHT_RING_FETCH = 102
MG_OP_RECURRENT_CARRY_STEP = 103
MG_OP_RMS_NORM_BWD = 104
MG_OP_ATTN_RES_MIX_BWD = 105
MG_OP_LOOP_GATE_NORM_BWD = 106
MG_OP_SCONV_BWD = 107
MG_OP_INKLING2_QKVR_PREP_BWD = 108
MG_OP_INKLING2_DENSE_ATTN_FWD = 109
MG_OP_INKLING2_DENSE_ATTN_BWD_Q = 110
MG_OP_INKLING2_DENSE_ATTN_BWD_KV = 111
MG_OP_MOE_GROUPED_WCODEC_BWD = 112
MG_OP_LM_HEAD_CE_BWD = 113
MG_OP_VOCAB_GRAD_TOP1 = 114
MG_OP_DRAFT_GATHER_GQA_FWD = 115
MG_OP_DRAFT_GATHER_GQA_BWD = 116
MG_OP_LM_HEAD_TOPK_CE_BWD = 117
MG_OP_DRAFT_GATHER_GQA_BWD_CTX = 118
MG_OP_OPT_ADAMW = 119
MG_OP_INKLING2_SPLIT_ATTN_FWD = 120
MG_OP_INKLING2_SPLIT_ATTN_BWD_Q = 121
MG_OP_INKLING2_SPLIT_ATTN_BWD_KV = 122
MG_OP_VOCAB_BOLTZMANN_SAMPLE = 123
MG_OP_LOGITS_STATS_SAMPLE = 124
MG_OP_OPT_MUON_NS = 125
MG_OP_PAGED_TOPP_AGCACHE = 126
MG_OP_GRAPH_SINKHORN_COMPARE = 127
MG_OP_AIR_KERNEL = 128
MG_OP_UNIFORM_PORT_STATS = 129


# ============================================================================
# 2. Factorized 32-bit CodecDescriptor (Zero Composite Enum Cross-Products)
# ============================================================================

CODEC_DESC_MAGIC: int = 1 << 31


class AtomId(IntEnum):
    """Primitive terminal numeric data atoms."""

    BF16 = 0
    INT4_SYM = 1
    INT6_SYM = 2
    INT8_SYM = 3
    LUT4_16 = 4
    FP4_E2M1 = 5
    FP8_E4M3 = 6
    INT4_ASYM_ZP = 7
    RVQ_27B = 8
    QJL_1B = 9
    FP16 = 10
    FP32 = 11
    ZERO = 12
    STREAM_LUT_I8 = 13


class ScaleFmt(IntEnum):
    """Per-block or per-row scale format orthogonal to terminal atom."""

    NONE = 0
    BLK64_FP16 = 1
    BLK16_FP8_E4M3 = 2
    BLK32_E8M0 = 3
    BLK64_FP16_ZP = 4
    PER_ROW_FP32 = 5


class BasisKind(IntEnum):
    """Orthogonal input/weight whitening basis."""

    IDENTITY = 0
    FWHT64 = 1
    RHT64 = 2


class SparseDtype(IntEnum):
    """Value storage format for per-block top-k sparse outlier overlay."""

    BF16 = 0
    FP16 = 1
    FP32 = 2
    INT8 = 3


class LutKind(IntEnum):
    """Fixed header prefix at byte 0 of w_meta before sparse outlier records."""

    NONE = 0
    LUT16_F32 = 1
    NVFP4_GSCALE = 2
    LUT_I8_SRAM = 3


_ATOM_BLOCK64_DATA_BYTES: dict[AtomId, int] = {
    AtomId.BF16: 128, AtomId.FP16: 128, AtomId.FP32: 256,
    AtomId.INT4_SYM: 32, AtomId.INT4_ASYM_ZP: 32, AtomId.LUT4_16: 32, AtomId.FP4_E2M1: 32,
    AtomId.INT6_SYM: 48, AtomId.INT8_SYM: 64, AtomId.FP8_E4M3: 64,
    AtomId.RVQ_27B: 27, AtomId.QJL_1B: 8, AtomId.ZERO: 0, AtomId.STREAM_LUT_I8: 16,
}

_SCALE_BLOCK64_BYTES: dict[ScaleFmt, int] = {
    ScaleFmt.NONE: 0, ScaleFmt.BLK64_FP16: 2, ScaleFmt.BLK16_FP8_E4M3: 4,
    ScaleFmt.BLK32_E8M0: 2, ScaleFmt.BLK64_FP16_ZP: 4, ScaleFmt.PER_ROW_FP32: 0,
}

_LUT_HEADER_BYTES: dict[LutKind, int] = {
    LutKind.NONE: 0, LutKind.LUT16_F32: 64, LutKind.NVFP4_GSCALE: 16, LutKind.LUT_I8_SRAM: 64,
}


@dataclass(frozen=True)
class CodecDescriptor:
    """Factorized 32-bit ABI descriptor: ``Atom x ScaleFmt x Basis(walsh) x SparseK(dt) x Lut``."""

    atom: AtomId
    scale_fmt: ScaleFmt = ScaleFmt.BLK64_FP16
    basis: BasisKind = BasisKind.IDENTITY
    walsh_row: int = 0
    sparse_k: int = 0
    sparse_dt: SparseDtype = SparseDtype.BF16
    lut_kind: LutKind = LutKind.NONE

    def pack_u32(self) -> int:
        return (
            CODEC_DESC_MAGIC
            | (int(self.atom) & 0xF)
            | ((int(self.scale_fmt) & 0x7) << 4)
            | ((int(self.basis) & 0x7) << 7)
            | ((int(self.walsh_row) & 0x3F) << 10)
            | ((int(self.sparse_k) & 0x7) << 16)
            | ((int(self.sparse_dt) & 0x3) << 19)
            | ((int(self.lut_kind) & 0x3) << 21)
        )

    @classmethod
    def from_u32(cls, val: CodecDescriptor | int, *, depth_idx: int = 0) -> CodecDescriptor:
        if isinstance(val, CodecDescriptor):
            return val
        w = int(val)
        if not (w & CODEC_DESC_MAGIC):
            raise ValueError(
                f"Expected packed CodecDescriptor u32 with CODEC_DESC_MAGIC set, got {w:#x}"
            )
        return cls(
            atom=AtomId(w & 0xF),
            scale_fmt=ScaleFmt((w >> 4) & 0x7),
            basis=BasisKind((w >> 7) & 0x7),
            walsh_row=(w >> 10) & 0x3F,
            sparse_k=(w >> 16) & 0x7,
            sparse_dt=SparseDtype((w >> 19) & 0x3),
            lut_kind=LutKind((w >> 21) & 0x3),
        )

    @classmethod
    def unpack_u32(cls, word: int) -> CodecDescriptor:
        return cls.from_u32(word)

    def to_codec_expr(self) -> Any:
        from .codec_algebra import descriptor_to_codec_expr

        return descriptor_to_codec_expr(self)

    @property
    def is_rotated(self) -> bool:
        return self.basis != BasisKind.IDENTITY

    @property
    def sparse_val_bytes(self) -> int:
        return 4 if self.sparse_dt == SparseDtype.FP32 else (1 if self.sparse_dt == SparseDtype.INT8 else 2)

    def block64_data_bytes(self) -> int:
        return _ATOM_BLOCK64_DATA_BYTES[self.atom]

    def block64_scale_bytes(self) -> int:
        return _SCALE_BLOCK64_BYTES[self.scale_fmt]

    def meta_header_bytes(self) -> int:
        return _LUT_HEADER_BYTES[self.lut_kind]

    def block64_sparse_bytes(self) -> int:
        return int(self.sparse_k) * (1 + self.sparse_val_bytes) if self.sparse_k > 0 else 0

    def meta_total_bytes(self, n_out: int, k_in: int) -> int:
        n_blks = max(1, (int(n_out) * int(k_in)) // 64)
        total = self.meta_header_bytes() + n_blks * self.block64_sparse_bytes()
        return max(64, total) if total > 0 else 64

    def bpe(self) -> float:
        return (self.block64_data_bytes() + self.block64_scale_bytes() + self.block64_sparse_bytes()) / 8.0

    def label(self) -> str:
        parts: list[str] = []
        if self.sparse_k > 0:
            parts.append(f"sel{self.sparse_k}({self.sparse_dt.name.lower()})")
        if self.basis != BasisKind.IDENTITY:
            parts.append(f"{self.basis.name.lower()}{f'w{self.walsh_row}' if self.walsh_row else ''}")
        if self.scale_fmt == ScaleFmt.PER_ROW_FP32:
            parts.append("rowf32")
        parts.append(self.atom.name.lower())
        return "+".join(parts)


# ============================================================================
# 3. Canonical Cross-Silicon Tile-Transport & SM120 Graph Enums
# ============================================================================


class TileWireCodec(IntEnum):
    RAW_U8 = 0
    BF16 = 1
    HAD8 = 2
    HAD6_PK = 3


class TileIndexMode(IntEnum):
    CONTIG = 0
    GATHER = 1
    SCATTER = 2


class TileMonoidOp(IntEnum):
    OVERWRITE = 0
    C0_ADD = 1
    C1_ONLINE_SOFTMAX = 2
    C2_AFFINE_SCAN = 3
    C0_MAX = 4
    C0_MIN = 5
    C1_WELFORD = 6
    C1_ONLINE_LSE = 7


class TileFlags(IntFlag):
    NONE = 0
    LSE_BASE_E = 1 << 0
    SKIP_FWHT = 1 << 1
    C2_LOCAL_LEFT = 1 << 2
    C2_DIAG_GAIN = 1 << 3
    AUX_WELFORD3 = 1 << 4
    SPIN_WAIT = 1 << 16


SM120_TILE_FLAGS_MASK: int = 0xF
NON_FWHT_MONOID_OPS: frozenset[int] = frozenset({int(TileMonoidOp.C0_MAX), int(TileMonoidOp.C0_MIN)})


class Sm120GraphOpKind(IntEnum):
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


SM120_GRAPH_NON_TILE_JOIN_BIT: int = 30
SM120_GRAPH_MAX_AUX_STREAMS: int = 7
SM120_CU_FUNC_FLAG_BIND_SLOTS: int = 1 << 0
SM120_CU_FUNC_MAX_PARAMS: int = 64

# Export flat SM120_* and MG_TILE_* constants programmatically from the canonical enums.
_EXPORTED_FLAT_NAMES: list[str] = []
for _prefix, _enum in (
    ("SM120_TILE_CODEC_", TileWireCodec),
    ("SM120_TILE_IDX_", TileIndexMode),
    ("SM120_TILE_MONOID_", TileMonoidOp),
    ("SM120_GRAPH_OP_", Sm120GraphOpKind),
    ("SM120_EW_", Sm120EwSubOp),
    ("MG_TILE_IDX_", TileIndexMode),
    ("MG_TILE_MONOID_", TileMonoidOp),
):
    for _m in _enum:
        _name = f"{_prefix}{_m.name}"
        globals()[_name] = int(_m)
        _EXPORTED_FLAT_NAMES.append(_name)

for _m in (TileWireCodec.BF16, TileWireCodec.HAD8, TileWireCodec.HAD6_PK):
    _name = f"MG_TILE_CODEC_{_m.name}"
    globals()[_name] = int(_m)
    _EXPORTED_FLAT_NAMES.append(_name)

for _fn in ("LSE_BASE_E", "SKIP_FWHT", "C2_LOCAL_LEFT", "C2_DIAG_GAIN"):
    _v = int(TileFlags[_fn])
    globals()[f"SM120_TILE_FLAG_{_fn}"] = _v
    globals()[f"MG_TILE_FLAG_{_fn}"] = _v
    _EXPORTED_FLAT_NAMES.extend((f"SM120_TILE_FLAG_{_fn}", f"MG_TILE_FLAG_{_fn}"))

MG_TILE_FLAG_AUX_WELFORD3 = int(TileFlags.AUX_WELFORD3)
MG_TILE_FLAG_SPIN_WAIT = int(TileFlags.SPIN_WAIT)

_WIRE_CODEC_STR_MAP: dict[str, TileWireCodec] = {
    "raw_u8": TileWireCodec.RAW_U8, "bf16": TileWireCodec.BF16,
    "had8": TileWireCodec.HAD8, "had8_gather": TileWireCodec.HAD8,
    "had_int8": TileWireCodec.HAD8, "had_int8_wire_v1": TileWireCodec.HAD8,
    "had6_pk": TileWireCodec.HAD6_PK, "had_int6_pk": TileWireCodec.HAD6_PK,
    "had_int6_wire_v1": TileWireCodec.HAD6_PK,
}
_INDEX_MODE_STR_MAP: dict[str, TileIndexMode] = {
    "contig": TileIndexMode.CONTIG, "contiguous": TileIndexMode.CONTIG,
    "gather": TileIndexMode.GATHER, "scatter": TileIndexMode.SCATTER,
}
_MONOID_OP_STR_MAP: dict[str, TileMonoidOp] = {
    "overwrite": TileMonoidOp.OVERWRITE,
    "add": TileMonoidOp.C0_ADD, "sum": TileMonoidOp.C0_ADD,
    "c0_add": TileMonoidOp.C0_ADD, "c0_sum": TileMonoidOp.C0_ADD,
    "online_softmax": TileMonoidOp.C1_ONLINE_SOFTMAX, "c1_online_softmax": TileMonoidOp.C1_ONLINE_SOFTMAX,
    "affine_scan": TileMonoidOp.C2_AFFINE_SCAN, "c2_affine_scan": TileMonoidOp.C2_AFFINE_SCAN,
    "matrix_scan": TileMonoidOp.C2_AFFINE_SCAN, "c2_matrix_scan": TileMonoidOp.C2_AFFINE_SCAN,
    "max": TileMonoidOp.C0_MAX, "c0_max": TileMonoidOp.C0_MAX,
    "min": TileMonoidOp.C0_MIN, "c0_min": TileMonoidOp.C0_MIN,
    "welford": TileMonoidOp.C1_WELFORD, "c1_welford": TileMonoidOp.C1_WELFORD,
    "online_lse": TileMonoidOp.C1_ONLINE_LSE, "c1_online_lse": TileMonoidOp.C1_ONLINE_LSE,
}


def resolve_tile_wire_codec(codec: str | int, *, allow_raw_u8: bool = True, strict: bool = False) -> TileWireCodec:
    if isinstance(codec, int) and not isinstance(codec, bool):
        val = TileWireCodec(int(codec))
    else:
        key = str(codec).strip().lower()
        if key in _WIRE_CODEC_STR_MAP:
            val = _WIRE_CODEC_STR_MAP[key]
        elif strict:
            raise ValueError(f"Unsupported wire_codec={codec!r}")
        else:
            return TileWireCodec.BF16
    if not allow_raw_u8 and val == TileWireCodec.RAW_U8:
        raise ValueError("RAW_U8 wire codec is not valid for Metal 4 tile transfer")
    return val


def resolve_tile_index_mode(mode: str | int, *, strict: bool = False) -> TileIndexMode:
    if isinstance(mode, int) and not isinstance(mode, bool):
        return TileIndexMode(int(mode))
    key = str(mode).strip().lower()
    if key in _INDEX_MODE_STR_MAP:
        return _INDEX_MODE_STR_MAP[key]
    if strict:
        raise ValueError(f"Unsupported index_mode={mode!r}")
    return TileIndexMode.CONTIG


def resolve_tile_monoid_op(
    monoid: str | int, *, default: TileMonoidOp = TileMonoidOp.C0_ADD, strict: bool = False
) -> TileMonoidOp:
    if isinstance(monoid, int) and not isinstance(monoid, bool):
        return TileMonoidOp(int(monoid))
    key = str(monoid).strip().lower()
    if key in _MONOID_OP_STR_MAP:
        return _MONOID_OP_STR_MAP[key]
    if strict:
        raise ValueError(f"Unsupported monoid_op={monoid!r}")
    return default


# ============================================================================
# 4. Non-Overlapping Bitfield Schema & Range-Checked Packers/Unpackers
# ============================================================================


@dataclass(frozen=True)
class BitFieldSpec:
    name: str
    lsb: int
    width: int
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or self.lsb < 0 or self.width < 1 or (self.lsb + self.width) > 32:
            raise ValueError(f"Invalid BitFieldSpec({self.name!r}, lsb={self.lsb}, width={self.width})")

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
    name: str
    fields: tuple[BitFieldSpec, ...]
    total_bits: int = 32

    def __post_init__(self) -> None:
        if self.total_bits <= 0 or self.total_bits > 32:
            raise ValueError(f"Invalid total_bits={self.total_bits}")
        used, seen = 0, set()
        for f in self.fields:
            if f.name in seen or f.msb >= self.total_bits or (used & f.shifted_mask) != 0:
                raise ValueError(f"Invalid/overlapping field {f.name!r} in BitFieldLayout {self.name!r}")
            used |= f.shifted_mask
            seen.add(f.name)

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
        if unknown := (set(values) - set(by_name)):
            raise KeyError(f"Unknown fields {sorted(unknown)} for {self.name!r}")
        word = 0
        for name, raw in values.items():
            spec = by_name[name]
            if isinstance(raw, bool):
                if spec.width != 1:
                    raise TypeError(f"{self.name}.{name} has width={spec.width}, cannot pass bool")
                val = 1 if raw else 0
            else:
                val = int(raw)
            if val < 0 or val > spec.max_value:
                raise ValueError(f"{self.name}.{name} value {val} out of range [0, {spec.max_value}]")
            word |= (val & spec.mask) << spec.lsb
        return word

    def unpack(self, word: int) -> dict[str, int]:
        u = int(word) & 0xFFFFFFFF
        return {f.name: (u >> f.lsb) & f.mask for f in self.fields}


SM120_TILE_PUBLISH_FLAGS_LAYOUT = BitFieldLayout(
    name="Sm120TilePublishOpFlags",
    fields=(
        BitFieldSpec("wire_codec", 0, 4),
        BitFieldSpec("index_mode", 4, 4),
        BitFieldSpec("vc_id", 8, 8),
        BitFieldSpec("tile_flags", 16, 4),
        BitFieldSpec("stream_lane", 24, 3),
        BitFieldSpec("explicit_join", 27, 1),
    ),
)

SM120_TILE_FOLD_FLAGS_LAYOUT = BitFieldLayout(
    name="Sm120TileFoldOpFlags",
    fields=(
        BitFieldSpec("wire_codec", 0, 4),
        BitFieldSpec("index_mode", 4, 4),
        BitFieldSpec("monoid_op", 8, 4),
        BitFieldSpec("vc_id", 12, 8),
        BitFieldSpec("tile_flags", 20, 4),
        BitFieldSpec("stream_lane", 24, 3),
        BitFieldSpec("explicit_join", 27, 1),
    ),
)


def sanitize_sm120_tile_flags(tile_flags: int, *, monoid_op: int = int(TileMonoidOp.OVERWRITE)) -> int:
    raw = int(tile_flags)
    if raw < 0 or (raw & ~SM120_TILE_FLAGS_MASK) != 0:
        raise ValueError(f"SM120 tile_flags=0x{raw:X} exceeds 4-bit mask")
    if (raw & int(TileFlags.C2_DIAG_GAIN)) or int(monoid_op) in NON_FWHT_MONOID_OPS:
        raw &= ~int(TileFlags.SKIP_FWHT)
    return raw


def pack_sm120_tile_flags(
    *, lse_base_e: bool = False, skip_fwht: bool = False,
    c2_local_left: bool = False, c2_diag_gain: bool = False,
    monoid_op: int = int(TileMonoidOp.OVERWRITE),
) -> int:
    flags = (
        (int(TileFlags.LSE_BASE_E) if lse_base_e else 0)
        | (int(TileFlags.C2_LOCAL_LEFT) if c2_local_left else 0)
        | (int(TileFlags.C2_DIAG_GAIN) if c2_diag_gain else 0)
        | (int(TileFlags.SKIP_FWHT) if skip_fwht else 0)
    )
    return sanitize_sm120_tile_flags(flags, monoid_op=monoid_op)


def pack_sm120_tile_publish_op_flags(
    *, wire_codec: int = int(TileWireCodec.BF16), index_mode: int = int(TileIndexMode.CONTIG),
    vc_id: int = 0, tile_flags: int = 0, stream_lane: int = 0, explicit_join: bool = False,
) -> int:
    return SM120_TILE_PUBLISH_FLAGS_LAYOUT.pack(
        wire_codec=int(wire_codec), index_mode=int(index_mode), vc_id=int(vc_id),
        tile_flags=sanitize_sm120_tile_flags(tile_flags),
        stream_lane=int(stream_lane), explicit_join=bool(explicit_join),
    )


def pack_sm120_tile_fold_op_flags(
    *, wire_codec: int = int(TileWireCodec.BF16), index_mode: int = int(TileIndexMode.CONTIG),
    monoid_op: int = int(TileMonoidOp.OVERWRITE), vc_id: int = 0,
    tile_flags: int = 0, stream_lane: int = 0, explicit_join: bool = False,
) -> int:
    return SM120_TILE_FOLD_FLAGS_LAYOUT.pack(
        wire_codec=int(wire_codec), index_mode=int(index_mode), monoid_op=int(monoid_op),
        vc_id=int(vc_id), tile_flags=sanitize_sm120_tile_flags(tile_flags, monoid_op=int(monoid_op)),
        stream_lane=int(stream_lane), explicit_join=bool(explicit_join),
    )


def unpack_sm120_tile_publish_op_flags(word: int) -> dict[str, int]:
    return SM120_TILE_PUBLISH_FLAGS_LAYOUT.unpack(word)


def unpack_sm120_tile_fold_op_flags(word: int) -> dict[str, int]:
    return SM120_TILE_FOLD_FLAGS_LAYOUT.unpack(word)


# ============================================================================
# 5. Canonical Byte-Layout, Tail-Scale, RoPE & KV-Slot Contracts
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
    ROPE_LAYOUT_PROPORTIONAL_NEOX: 0, ROPE_LAYOUT_CONTIGUOUS_NEOX: 1, ROPE_LAYOUT_INTERLEAVED: 2,
}
ROPE_CODE_TO_LAYOUT: dict[int, str] = {v: k for k, v in ROPE_LAYOUT_TO_CODE.items()}
_ROPE_LAYOUT_ALIASES: dict[str, str] = {
    "proportional_neox": ROPE_LAYOUT_PROPORTIONAL_NEOX, "proportional": ROPE_LAYOUT_PROPORTIONAL_NEOX,
    "gemma4_neox": ROPE_LAYOUT_PROPORTIONAL_NEOX, "contiguous_neox": ROPE_LAYOUT_CONTIGUOUS_NEOX,
    "neox": ROPE_LAYOUT_CONTIGUOUS_NEOX, "interleaved": ROPE_LAYOUT_INTERLEAVED,
    "gptj": ROPE_LAYOUT_INTERLEAVED, "gpt_j": ROPE_LAYOUT_INTERLEAVED,
}


def validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def align_up_bytes(nbytes: int, align: int = EDGE_BUFFER_ALIGN_BYTES) -> int:
    validate_positive_int(align, "align")
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
        raise ValueError(f"nbytes must be a non-negative integer, got {nbytes!r}")
    return 0 if nbytes == 0 else ((nbytes + align - 1) // align) * align


def tail_scale_offset_bytes(total_elems: int, elem_bytes: int = 1, align: int = TAIL_SCALE_ALIGN_BYTES) -> int:
    if isinstance(total_elems, bool) or not isinstance(total_elems, int) or total_elems < 0:
        raise ValueError(f"total_elems must be a non-negative integer, got {total_elems!r}")
    validate_positive_int(elem_bytes, "elem_bytes")
    return align_up_bytes(total_elems * elem_bytes, align)


def tail_scaled_buffer_nbytes(
    rows: int, cols: int, elem_bytes: int = 1, edge_align: int = EDGE_BUFFER_ALIGN_BYTES
) -> int:
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError(f"rows must be non-negative, got {rows!r}")
    if isinstance(cols, bool) or not isinstance(cols, int) or cols < 0:
        raise ValueError(f"cols must be non-negative, got {cols!r}")
    return align_up_bytes(tail_scale_offset_bytes(rows * cols, elem_bytes) + rows * 4, edge_align)


def emit_tail_scale_offset_c_expr(
    total_elems_expr: str, *, elem_bytes: int = 1, align: int = TAIL_SCALE_ALIGN_BYTES
) -> str:
    tail_scale_offset_bytes(1, elem_bytes=elem_bytes, align=align)
    nbytes = str(total_elems_expr) if elem_bytes == 1 else f"(({total_elems_expr}) * {elem_bytes}LL)"
    if (align & (align - 1)) == 0:
        return f"(({nbytes} + {align - 1}LL) & ~{align - 1}LL)"
    return f"((({nbytes} + {align - 1}LL) / {align}LL) * {align}LL)"


_WIRE_ROW_BLOCK_SPECS: dict[TileWireCodec, tuple[int, int]] = {
    TileWireCodec.RAW_U8: (1, 1), TileWireCodec.BF16: (1, 2),
    TileWireCodec.HAD8: (64, 68), TileWireCodec.HAD6_PK: (64, 52),
}
_NVFP4_WIRE_ALIASES: frozenset[str] = frozenset({"nvfp4_wire_v1", "nvfp4_pk", "nvfp4"})


def wire_row_bytes(cols: int, wire_codec: str | int) -> int:
    if isinstance(cols, bool) or not isinstance(cols, int) or cols < 0:
        raise ValueError(f"cols must be a non-negative integer, got {cols!r}")
    if isinstance(wire_codec, bool):
        raise ValueError(f"Unsupported wire_codec={wire_codec!r}")
    if isinstance(wire_codec, str) and wire_codec.strip().lower() in _NVFP4_WIRE_ALIASES:
        blk_e, blk_b = 16, 9
    else:
        blk_e, blk_b = _WIRE_ROW_BLOCK_SPECS[resolve_tile_wire_codec(wire_codec, allow_raw_u8=True, strict=True)]
    if cols == 0:
        return 0
    return cols * blk_b if blk_e == 1 else ((cols + blk_e - 1) // blk_e) * blk_b


def normalize_rope_layout(layout: str | int | None) -> str:
    if layout is None:
        return ROPE_LAYOUT_PROPORTIONAL_NEOX
    if isinstance(layout, bool):
        raise ValueError(f"Unsupported rope_layout={layout!r}")
    if isinstance(layout, int):
        if layout not in ROPE_CODE_TO_LAYOUT:
            raise ValueError(f"Unsupported rope_layout code={layout!r}")
        return ROPE_CODE_TO_LAYOUT[layout]
    key = layout.strip().lower().replace("-", "_")
    if key in _ROPE_LAYOUT_ALIASES:
        return _ROPE_LAYOUT_ALIASES[key]
    raise ValueError(f"Unsupported rope_layout={layout!r}")


def is_tile_multiple(dim: int, quantum: int = MESH_TILE_QUANTUM) -> bool:
    if isinstance(dim, bool) or not isinstance(dim, int) or isinstance(quantum, bool) or not isinstance(quantum, int):
        return False
    return quantum > 0 and dim > 0 and (dim % quantum) == 0


def require_tile_multiple(dim: int, quantum: int = MESH_TILE_QUANTUM, *, name: str = "head_dim") -> int:
    q = validate_positive_int(quantum, "quantum")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 or (dim % q) != 0:
        raise ValueError(f"{name}={dim!r} must be a positive multiple of {q}")
    return dim // q


def kv_half_data_bytes(head_dim: int, bits: int, *, quantum: int = MESH_TILE_QUANTUM) -> int:
    n_blks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if isinstance(bits, bool) or bits not in _SUPPORTED_KV_BITS or (quantum * bits) % 8 != 0:
        raise ValueError(f"Unsupported KV bits={bits!r} for quantum={quantum}")
    return ((quantum * bits) // 8) * n_blks


def kv_half_scale_bytes(head_dim: int, *, quantum: int = MESH_TILE_QUANTUM) -> int:
    return 2 * require_tile_multiple(head_dim, quantum, name="head_dim")


def kv_half_bytes(head_dim: int, bits: int, *, quantum: int = MESH_TILE_QUANTUM) -> int:
    return kv_half_data_bytes(head_dim, bits, quantum=quantum) + kv_half_scale_bytes(head_dim, quantum=quantum)


def sw_had_slot_bytes(head_dim: int, k_bits: int, v_bits: int, *, quantum: int = MESH_TILE_QUANTUM) -> int:
    return kv_half_bytes(head_dim, k_bits, quantum=quantum) + kv_half_bytes(head_dim, v_bits, quantum=quantum)


def keqv_had6_slot_bytes(head_dim: int, *, quantum: int = MESH_TILE_QUANTUM) -> int:
    return kv_half_bytes(head_dim, 6, quantum=quantum)


@dataclass(frozen=True)
class FractionalRoPEGeometry:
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
        if d < 0 or d >= self.head_dim or self.rotary_dim <= 0:
            return False
        if self.rope_layout == ROPE_LAYOUT_PROPORTIONAL_NEOX:
            hr, hh = self.rotary_dim // 2, self.head_dim // 2
            return d < hr or (hh <= d < hh + hr)
        return d < self.rotary_dim


def fractional_rope_geometry(
    head_dim: int, rotary_dim: int, rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    *, quantum: int = MESH_TILE_QUANTUM,
) -> FractionalRoPEGeometry:
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if isinstance(rotary_dim, bool) or not isinstance(rotary_dim, int) or rotary_dim < 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0:
        raise ValueError(f"rotary_dim={rotary_dim!r} must be an even integer in [0, {head_dim}]")
    layout = normalize_rope_layout(rope_layout)
    mask = 0
    if rotary_dim > 0:
        if layout == ROPE_LAYOUT_PROPORTIONAL_NEOX:
            hr, hh = rotary_dim // 2, head_dim // 2
            for b in range(0, (hr - 1) // quantum + 1):
                mask |= 1 << b
            for b in range(hh // quantum, (hh + hr - 1) // quantum + 1):
                mask |= 1 << b
        else:
            for b in range(0, (rotary_dim - 1) // quantum + 1):
                mask |= 1 << b
    rot_idx = tuple(b for b in range(n_blocks) if (mask >> b) & 1)
    nope_idx = tuple(b for b in range(n_blocks) if not ((mask >> b) & 1))
    b6, b4 = kv_half_bytes(quantum, 6, quantum=quantum), kv_half_bytes(quantum, 4, quantum=quantum)
    return FractionalRoPEGeometry(
        head_dim=head_dim, rotary_dim=rotary_dim, rope_layout=layout,
        rope_layout_code=ROPE_LAYOUT_TO_CODE[layout], quantum=quantum, n_blocks=n_blocks,
        rotary_block_mask=mask, n_rotary_blocks=len(rot_idx), n_nope_blocks=len(nope_idx),
        rotary_block_indices=rot_idx, nope_block_indices=nope_idx,
        keqv_bs46_bytes=b6 * len(rot_idx) + b4 * len(nope_idx), keqv_had6_bytes=b6 * n_blocks,
    )


def keqv_bs46_slot_bytes(
    head_dim: int, rotary_dim: int, *, rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    return fractional_rope_geometry(head_dim, rotary_dim, rope_layout, quantum=quantum).keqv_bs46_bytes


def kv_slot_bytes(
    codec_id: str, head_dim: int, *, rotary_dim: int | None = None,
    rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX, quantum: int = MESH_TILE_QUANTUM,
) -> int:
    n_blks = require_tile_multiple(head_dim, quantum, name="head_dim")
    _sw_bits = {
        "sw_had4": (4, 4), "sw_had4_v1": (4, 4),
        "sw_had6": (6, 6), "sw_had6_v1": (6, 6),
        "sw_k6v4": (6, 4), "sw_k6v4_v1": (6, 4),
    }
    if codec_id in _sw_bits:
        kb, vb = _sw_bits[codec_id]
        return sw_had_slot_bytes(head_dim, kb, vb, quantum=quantum)
    if codec_id in ("keqv_had6", "keqv_had6_v1"):
        return keqv_had6_slot_bytes(head_dim, quantum=quantum)
    if codec_id in ("keqv_bs46", "keqv_bs46_v1"):
        quarter = head_dim // 4
        eff_rot = rotary_dim if rotary_dim is not None else (quarter if (quarter > 0 and (quarter % quantum) == 0) else quantum)
        return keqv_bs46_slot_bytes(head_dim, eff_rot, rope_layout=rope_layout, quantum=quantum)
    if codec_id in ("keqv_kalomaze", "keqv_kalomaze_v1"):
        return kv_half_data_bytes(head_dim, 4, quantum=quantum) + n_blks
    _dense = {"keqv_fp8": 1, "keqv_bf16": 2, "fp8": 2, "bf16": 4}
    if codec_id in _dense:
        return _dense[codec_id] * head_dim
    raise ValueError(f"Unsupported KV codec_id={codec_id!r}")


@dataclass(frozen=True)
class MatmulTileFactorization:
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
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# ============================================================================
# 6. LP64 POD Struct Layout Schema + Verified ctypes.Structure Builders
# ============================================================================

_LP64_TYPE_TABLE: dict[str, tuple[int, int, Any]] = {
    "const void*": (8, 8, ctypes.c_void_p), "void*": (8, 8, ctypes.c_void_p),
    "int32_t": (4, 4, ctypes.c_int32), "uint32_t": (4, 4, ctypes.c_uint32),
    "int64_t": (8, 8, ctypes.c_int64), "uint64_t": (8, 8, ctypes.c_uint64),
    "float": (4, 4, ctypes.c_float),
}


@dataclass(frozen=True)
class PodFieldSpec:
    name: str
    c_type: str
    count: int = 1
    comment: str = ""

    def __post_init__(self) -> None:
        if self.c_type not in _LP64_TYPE_TABLE or self.count < 1:
            raise ValueError(f"Invalid PodFieldSpec({self.name!r}, {self.c_type!r}, count={self.count})")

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
    name: str
    fields: tuple[PodFieldSpec, ...]
    doc: str = ""
    c_typedef: bool = False

    def layout(self) -> tuple[tuple[tuple[PodFieldSpec, int], ...], int, int]:
        cursor, max_align, out = 0, 1, []
        for f in self.fields:
            cursor = align_up_bytes(cursor, f.align)
            out.append((f, cursor))
            cursor += f.size_bytes
            max_align = max(max_align, f.align)
        return tuple(out), align_up_bytes(cursor, max_align), max_align

    @property
    def field_offsets(self) -> dict[str, int]:
        return {f.name: off for f, off in self.layout()[0]}

    @property
    def size_bytes(self) -> int:
        return self.layout()[1]

    @property
    def align_bytes(self) -> int:
        return self.layout()[2]


def build_ctypes_structure(spec: PodStructSpec) -> type[ctypes.Structure]:
    cls = type(
        spec.name,
        (ctypes.Structure,),
        {
            "__doc__": spec.doc or f"Canonical POD ctypes mirror of struct {spec.name}.",
            "__module__": __name__,
            "_fields_": [(f.name, f.ctype) for f in spec.fields],
            "_abi_spec_": spec,
        },
    )
    if ctypes.sizeof(cls) != spec.size_bytes:
        raise AssertionError(f"ABI sizeof mismatch for {spec.name}: {ctypes.sizeof(cls)} != {spec.size_bytes}")
    for f, expected_off in spec.layout()[0]:
        if getattr(cls, f.name).offset != expected_off:
            raise AssertionError(f"ABI offsetof mismatch for {spec.name}.{f.name}")
    return cls


def _pod(name: str, fields: Sequence[tuple[str, str] | tuple[str, str, int]], *, c_typedef: bool = False) -> PodStructSpec:
    return PodStructSpec(
        name=name,
        c_typedef=c_typedef,
        fields=tuple(PodFieldSpec(*f) for f in fields),
    )


SM120_TILE_PUBLISH_DESC_SPEC = _pod("Sm120TilePublishDesc", (
    ("src", "const void*"), ("local_dst", "void*"), ("peer_dst", "void*"),
    ("num_rows", "int64_t"), ("row_elems", "int64_t"), ("wire_codec", "int32_t"),
    ("index_mode", "int32_t"), ("row_indices", "const void*"), ("dev_row_count", "const void*"),
    ("peer_count_dst", "void*"), ("src_row_limit", "int64_t"), ("num_aux", "int32_t"),
    ("aux_src", "const void*", 3), ("aux_local_dst", "void*", 3), ("aux_peer_dst", "void*", 3),
    ("aux_row_bytes", "int64_t", 3), ("vc_id", "int32_t"), ("flags", "int32_t"),
    ("dev_seq", "const void*"), ("dev_done", "void*"), ("peer_flag", "void*"),
))
SM120_TILE_AWAIT_FOLD_DESC_SPEC = _pod("Sm120TileAwaitFoldDesc", (
    ("out", "void*"), ("local_src", "const void*"), ("peer_src", "const void*"),
    ("local_aux", "const void*"), ("peer_aux", "const void*"), ("out_aux", "void*"),
    ("row_indices", "const void*"), ("num_rows", "int64_t"), ("row_elems", "int64_t"),
    ("wire_codec", "int32_t"), ("index_mode", "int32_t"), ("monoid_op", "int32_t"),
    ("flags", "int32_t"), ("vc_id", "int32_t"), ("local_flag", "const void*"), ("dev_seq", "void*"),
))
SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC = _pod("Sm120NicRailGraphOpDesc", (
    ("nic_handle", "void*"), ("out", "void*"), ("local_src", "const void*"),
    ("local_aux", "const void*"), ("out_aux", "void*"), ("row_indices", "const void*"),
    ("num_rows", "int64_t"), ("row_elems", "int64_t"), ("aux_row_bytes", "int64_t"),
    ("wire_codec", "int32_t"), ("index_mode", "int32_t"), ("monoid_op", "int32_t"),
    ("flags", "int32_t"), ("vc_id", "int32_t"), ("rail_idx", "int32_t"),
))
SM120_NIC_RAIL_VC_PTRS_SPEC = _pod("Sm120NicRailVcPtrs", (
    ("tx_buf", "void*"), ("rx_buf", "void*"), ("tx_doorbell_base", "void*"),
    ("rx_doorbell_base", "void*"), ("tx_seq_dev", "void*"), ("tx_done_dev", "void*"),
    ("rx_seq_dev", "void*"), ("slot_bytes", "uint64_t"),
))
SM120_OP_DESC_SPEC = _pod("Sm120OpDesc", (
    ("op_kind", "int32_t"), ("flags", "int32_t"), ("in_slots", "int32_t", 8),
    ("out_slots", "int32_t", 4), ("u", "int64_t", 8), ("f", "float", 4),
))
SM120_CU_FUNC_LAUNCH_DESC_SPEC = _pod("Sm120CuFuncLaunchDesc", (
    ("cu_func", "uint64_t"), ("kernel_params", "uint64_t"),
    ("grid_x", "uint32_t"), ("grid_y", "uint32_t"), ("grid_z", "uint32_t"),
    ("block_x", "uint32_t"), ("block_y", "uint32_t"), ("block_z", "uint32_t"),
    ("smem_bytes", "uint32_t"), ("_pad", "uint32_t"),
))
SM120_FA4_FN_TABLE_SPEC = _pod("Sm120Fa4FnTable", (
    ("fa4_bf16", "void*"), ("fa4_fp8", "void*"), ("fa4_fp8_full", "void*"),
    ("fa4_i8", "void*"), ("fa4_mixed_nvfp4", "void*"), ("contract_mixed_nvfp4", "void*"),
    ("tile_publish", "void*"), ("tile_await_fold", "void*"),
))
MG_TILE_PUBLISH_DESC_SPEC = _pod("MgTilePublishDesc", (
    ("src", "const void*"), ("peer_wire", "void*"), ("aux_src", "const void*"),
    ("aux_peer", "void*"), ("row_indices", "const void*"), ("num_rows", "uint32_t"),
    ("row_elems", "uint32_t"), ("wire_codec", "uint32_t"), ("index_mode", "uint32_t"),
    ("vc_id", "uint32_t"), ("ring_slot", "uint32_t"), ("seq_val", "uint32_t"), ("flags", "uint32_t"),
), c_typedef=True)
MG_TILE_AWAIT_FOLD_DESC_SPEC = _pod("MgTileAwaitFoldDesc", (
    ("out", "void*"), ("local_src", "const void*"), ("peer_wire", "const void*"),
    ("local_aux", "const void*"), ("peer_aux", "const void*"), ("out_aux", "void*"),
    ("row_indices", "const void*"), ("num_rows", "uint32_t"), ("row_elems", "uint32_t"),
    ("wire_codec", "uint32_t"), ("index_mode", "uint32_t"), ("monoid_op", "uint32_t"),
    ("vc_id", "uint32_t"), ("ring_slot", "uint32_t"), ("seq_val", "uint32_t"), ("flags", "uint32_t"),
), c_typedef=True)

ALL_POD_STRUCT_SPECS: tuple[PodStructSpec, ...] = (
    SM120_TILE_PUBLISH_DESC_SPEC, SM120_TILE_AWAIT_FOLD_DESC_SPEC,
    SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC, SM120_NIC_RAIL_VC_PTRS_SPEC,
    SM120_OP_DESC_SPEC, SM120_CU_FUNC_LAUNCH_DESC_SPEC, SM120_FA4_FN_TABLE_SPEC,
    MG_TILE_PUBLISH_DESC_SPEC, MG_TILE_AWAIT_FOLD_DESC_SPEC,
)
SM120_HEADER_STRUCT_SPECS: tuple[PodStructSpec, ...] = ALL_POD_STRUCT_SPECS[:6]
METAL_HEADER_STRUCT_SPECS: tuple[PodStructSpec, ...] = ALL_POD_STRUCT_SPECS[7:]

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
    s.name: globals()[s.name] for s in ALL_POD_STRUCT_SPECS
}


# ============================================================================
# 7. C/C++ Header Renderers & Cross-Language ABI Verifier
# ============================================================================

_GENERATED_BANNER = (
    "// SPDX-License-Identifier: Apache-2.0\n"
    "// AUTO-GENERATED FILE — DO NOT EDIT BY HAND.\n"
    "// Canonical source of truth: compiler/mesh_compiler/abi_schema.py\n"
)


def _render_enum_cpp(
    enum_name: str, prefix: str, members: Sequence[tuple[str, int]],
    *, underlying: str = "int32_t", as_hex_shifts: bool = False,
) -> list[str]:
    lines = [f"enum {enum_name} : {underlying} {{"]
    for member_name, val in members:
        rhs = f"1 << {val.bit_length() - 1}" if (as_hex_shifts and val > 0 and (val & (val - 1)) == 0) else str(val)
        lines.append(f"    {prefix}{member_name} = {rhs},")
    lines.append("};")
    return lines


def _render_struct_cpp(spec: PodStructSpec) -> list[str]:
    lines = [f"struct {spec.name} {{", *(f.render_c_decl() for f in spec.fields), "};"]
    items, total, _ = spec.layout()
    lines.append(f'static_assert(sizeof({spec.name}) == {total}, "{spec.name} ABI sizeof mismatch");')
    for f, off in items:
        lines.append(f'static_assert(offsetof({spec.name}, {f.name}) == {off}, "{spec.name}.{f.name} ABI offsetof mismatch");')
    return lines


def render_sm120_tile_abi_h() -> str:
    lines = [_GENERATED_BANNER.rstrip("\n"), "#pragma once", "", "#include <stddef.h>", "#include <stdint.h>", ""]
    for ename, pfx, members, shifts in (
        ("Sm120TileWireCodec", "SM120_TILE_CODEC_", [(m.name, int(m)) for m in TileWireCodec], False),
        ("Sm120TileIndexMode", "SM120_TILE_IDX_", [(m.name, int(m)) for m in TileIndexMode], False),
        ("Sm120TileMonoidOp", "SM120_TILE_MONOID_", [(m.name, int(m)) for m in TileMonoidOp], False),
        ("Sm120TileFlags", "SM120_TILE_FLAG_", [(k, int(TileFlags[k])) for k in ("LSE_BASE_E", "SKIP_FWHT", "C2_LOCAL_LEFT", "C2_DIAG_GAIN")], True),
        ("Sm120GraphOpKind", "SM120_GRAPH_OP_", [(m.name, int(m)) for m in Sm120GraphOpKind], False),
        ("Sm120EwSubOp", "SM120_EW_", [(m.name, int(m)) for m in Sm120EwSubOp], False),
    ):
        lines.extend(_render_enum_cpp(ename, pfx, members, as_hex_shifts=shifts))
        lines.append("")
    for pfx, lay in (("SM120_TILE_PUB_FLAG_", SM120_TILE_PUBLISH_FLAGS_LAYOUT), ("SM120_TILE_FOLD_FLAG_", SM120_TILE_FOLD_FLAGS_LAYOUT)):
        for f in lay.fields:
            u = f.name.upper()
            lines.extend((f"constexpr int32_t {pfx}{u}_SHIFT = {f.lsb};", f"constexpr int32_t {pfx}{u}_MASK = 0x{f.mask:X};"))
        lines.append("")
    lines.extend((
        f"constexpr int32_t SM120_GRAPH_NON_TILE_JOIN_BIT = {SM120_GRAPH_NON_TILE_JOIN_BIT};",
        f"constexpr int32_t SM120_GRAPH_MAX_AUX_STREAMS = {SM120_GRAPH_MAX_AUX_STREAMS};",
        f"constexpr int32_t SM120_CU_FUNC_FLAG_BIND_SLOTS = {SM120_CU_FUNC_FLAG_BIND_SLOTS};",
        f"constexpr int32_t SM120_CU_FUNC_MAX_PARAMS = {SM120_CU_FUNC_MAX_PARAMS};", "",
    ))
    for spec in SM120_HEADER_STRUCT_SPECS:
        lines.extend(_render_struct_cpp(spec))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def render_metal_tile_abi_check_h() -> str:
    lines = [
        _GENERATED_BANNER.rstrip("\n"), "#pragma once", "", "#include <stddef.h>", "#include <stdint.h>", "",
        "#if defined(__cplusplus)", "#define MG_ABI_STATIC_ASSERT(cond, msg) static_assert((cond), msg)",
        "#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)",
        "#define MG_ABI_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)",
        "#else", "#define MG_ABI_STATIC_ASSERT(cond, msg)", "#endif", "",
    ]
    for wc in (TileWireCodec.BF16, TileWireCodec.HAD8, TileWireCodec.HAD6_PK):
        lines.append(f'MG_ABI_STATIC_ASSERT(MG_TILE_CODEC_{wc.name} == {int(wc)}u, "MG_TILE_CODEC_{wc.name} drift");')
    for im in TileIndexMode:
        lines.append(f'MG_ABI_STATIC_ASSERT(MG_TILE_IDX_{im.name} == {int(im)}u, "MG_TILE_IDX_{im.name} drift");')
    for mo in TileMonoidOp:
        lines.append(f'MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_{mo.name} == {int(mo)}u, "MG_TILE_MONOID_{mo.name} drift");')
    for fn in ("LSE_BASE_E", "SKIP_FWHT", "C2_LOCAL_LEFT", "C2_DIAG_GAIN", "AUX_WELFORD3", "SPIN_WAIT"):
        sh = int(TileFlags[fn]).bit_length() - 1
        lines.append(f'MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_{fn} == (1u << {sh}), "MG_TILE_FLAG_{fn} drift");')
    lines.append("")
    for spec in METAL_HEADER_STRUCT_SPECS:
        items, total, _ = spec.layout()
        lines.append(f'MG_ABI_STATIC_ASSERT(sizeof({spec.name}) == {total}, "{spec.name} sizeof mismatch");')
        for f, off in items:
            lines.append(f'MG_ABI_STATIC_ASSERT(offsetof({spec.name}, {f.name}) == {off}, "{spec.name}.{f.name} offsetof mismatch");')
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def generate_abi_headers(*, repo_root: str | Path | None = None) -> dict[str, Path]:
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    sm120_h = root / "compiler" / "mesh_compiler" / "csrc" / "sm120_tile_abi.h"
    metal_h = root / "rdma" / "mesh-tile-abi-check.h"
    sm120_h.write_text(render_sm120_tile_abi_h(), encoding="utf-8")
    metal_h.write_text(render_metal_tile_abi_check_h(), encoding="utf-8")
    return {"sm120_tile_abi.h": sm120_h, "mesh-tile-abi-check.h": metal_h}


MG_OP_MACRO_DOMAINS: tuple[str, ...] = ("cgt", "flow_jet", "dpp", "mhc", "mp", "nav", "plan", "simdt", "opt", "codec")
_MG_OP_IDENT_RE = re.compile(r"^MG_OP_[A-Z0-9_]+$")
_MG_OP_C_ENUM_RE = re.compile(r"\b(MG_OP_[A-Z0-9_]+)\s*=\s*(\d+)\b")
_MG_OP_C_DEFINE_RE = re.compile(r"^\s*#\s*define\s+(MG_OP_[A-Z0-9_]+)\s+(\d+)[uUlL]*\b", re.MULTILINE)


def _parse_c_mg_ops(header_text: str) -> dict[str, int]:
    cleaned = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", header_text, flags=re.DOTALL))
    ops: dict[str, int] = {}
    for pat in (_MG_OP_C_ENUM_RE, _MG_OP_C_DEFINE_RE):
        for m in pat.finditer(cleaned):
            name, val = m.group(1), int(m.group(2))
            if name in ops and ops[name] != val:
                raise ValueError(f"Conflicting C definitions for {name}: {ops[name]} vs {val}")
            ops[name] = val
    return ops


def _parse_py_mg_ops(py_text: str) -> dict[str, int]:
    ops: dict[str, int] = {}
    for stmt in ast.parse(py_text).body:
        target = stmt.targets[0].id if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)) else (
            stmt.target.id if (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)) else None
        )
        val = getattr(stmt, "value", None)
        if target and target.startswith("MG_OP_") and isinstance(val, ast.Constant) and isinstance(val.value, int) and not isinstance(val.value, bool):
            ops[target] = int(val.value)
    return ops


@dataclass(frozen=True)
class MgOpParityReport:
    c_op_count: int
    py_op_count: int
    shared_ops: dict[str, int]
    value_mismatches: dict[str, tuple[int, int]]
    c_only_macro_ops: dict[str, tuple[tuple[str, int], ...]]
    py_only_ops: dict[str, int]

    @property
    def is_value_consistent(self) -> bool:
        return not self.value_mismatches


def audit_mg_op_c_python_parity(repo_root: str | Path | None = None) -> MgOpParityReport:
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    c_ops = _parse_c_mg_ops((root / "rdma" / "mesh-graph.h").read_text(encoding="utf-8"))
    py_ops = _parse_py_mg_ops((root / "compiler" / "mesh_compiler" / "abi_schema.py").read_text(encoding="utf-8"))
    shared, mismatches = {}, {}
    for k in sorted(set(c_ops) & set(py_ops)):
        if c_ops[k] == py_ops[k]:
            shared[k] = c_ops[k]
        else:
            mismatches[k] = (c_ops[k], py_ops[k])
    c_only = tuple((k, c_ops[k]) for k in sorted(set(c_ops) - set(py_ops), key=lambda x: (c_ops[x], x)))
    py_only = {k: py_ops[k] for k in sorted(set(py_ops) - set(c_ops), key=lambda x: (py_ops[x], x))}
    return MgOpParityReport(len(c_ops), len(py_ops), shared, mismatches, {"other": c_only} if c_only else {}, py_only)


def emit_mg_op_enum_c_header(ops: Mapping[str, int], *, enum_name: str = "mesh_graph_op_kind") -> str:
    ordered = sorted(((str(k), int(v)) for k, v in ops.items()), key=lambda x: (x[1], x[0]))
    pad = max((len(n) for n, _ in ordered), default=0)
    body = [f"    {n.ljust(pad)} = {v}{',' if i + 1 < len(ordered) else ''}" for i, (n, v) in enumerate(ordered)]
    return "\n".join([_GENERATED_BANNER.rstrip("\n"), "#pragma once", "", "#include <stdint.h>", "", f"enum {enum_name} {{", *body, "};"]) + "\n"


@dataclass(frozen=True)
class AbiVerificationReport:
    ok: bool
    checked_items: tuple[str, ...]
    errors: tuple[str, ...]
    elapsed_ms: float

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise AssertionError("Cross-language ABI verification failed:\n  - " + "\n  - ".join(self.errors))


def verify_cross_language_abi(*, repo_root: str | Path | None = None) -> AbiVerificationReport:
    t0 = time.perf_counter()
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    checked: list[str] = []
    errors: list[str] = []
    if pack_sm120_tile_flags(skip_fwht=True, monoid_op=TileMonoidOp.C0_MAX) & int(TileFlags.SKIP_FWHT):
        errors.append("pack_sm120_tile_flags failed to strip SKIP_FWHT on C0_MAX")
    for spec in ALL_POD_STRUCT_SPECS:
        cls = CANONICAL_CTYPES_MAP[spec.name]
        if ctypes.sizeof(cls) != spec.size_bytes:
            errors.append(f"{spec.name} sizeof mismatch")
    checked.append(f"POD structs ({len(ALL_POD_STRUCT_SPECS)}) & bitfield soundness")
    try:
        c_codec = _parse_c_uint_defines(root / "rdma" / "mesh-codec.h")
        for cname, pyv in (
            ("MESH_HAD_I8_BLKS_PAGE", MESH_HAD_I8_BLKS_PAGE),
            ("MESH_HAD_I8_BLK_BYTES", MESH_HAD_I8_BLK_BYTES),
            ("MESH_HAD_I6_BLKS_PAGE", MESH_HAD_I6_BLKS_PAGE),
            ("MESH_HAD_I6_BLK_BYTES", MESH_HAD_I6_BLK_BYTES),
        ):
            if c_codec.get(cname) != pyv:
                errors.append(f"mesh-codec.h mismatch {cname}: C={c_codec.get(cname)} != Py={pyv}")
        for cname, (bpp, pay_b, sc_off, _) in WIRE_CODEC_PAGE_SPEC.items():
            if cname in ("had8", "had6_pk") and (sc_off + bpp * 4 > MESH_PAGE_BYTES or sc_off != bpp * pay_b):
                errors.append(f"WIRE_CODEC_PAGE_SPEC[{cname!r}] overflows 4096B page: sc_off={sc_off}, bpp={bpp}")
        checked.append(f"mesh-codec.h wire page specs (had8={MESH_HAD_I8_BLKS_PAGE}, had6_pk={MESH_HAD_I6_BLKS_PAGE})")
    except (FileNotFoundError, ValueError) as exc:
        errors.append(str(exc))
    try:
        rep = audit_mg_op_c_python_parity(root)
        for op_name, (cv, pv) in rep.value_mismatches.items():
            errors.append(f"MG_OP mismatch {op_name}: C={cv} != Py={pv}")
        checked.append(f"MG_OP parity ({len(rep.shared_ops)} shared)")
    except (FileNotFoundError, ValueError) as exc:
        errors.append(str(exc))
    return AbiVerificationReport(not errors, tuple(checked), tuple(errors), (time.perf_counter() - t0) * 1000.0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canonical Cross-Language ABI Schema generator & verifier.")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.generate:
        generate_abi_headers(repo_root=args.repo_root)
    if args.verify or not args.generate:
        rep = verify_cross_language_abi(repo_root=args.repo_root)
        if not rep.ok:
            print("\n".join(rep.errors), file=sys.stderr)
            return 1
        print(f"ABI verification PASSED ({rep.elapsed_ms:.1f} ms): " + "; ".join(rep.checked_items))
    return 0


__all__ = sorted({
    *_EXPORTED_FLAT_NAMES,
    *[k for k in globals() if k.startswith(("MG_OP_", "MG_BUF_", "MG_DTYPE_", "MG_WIRE_", "MG_EW_", "MG_DRAFT_MASK_"))],
    "ALL_POD_STRUCT_SPECS", "AbiVerificationReport", "AtomId", "BasisKind", "BitFieldLayout", "BitFieldSpec",
    "CANONICAL_CTYPES_MAP", "CODEC_DESC_MAGIC", "CodecDescriptor", "EDGE_BUFFER_ALIGN_BYTES",
    "FractionalRoPEGeometry", "LutKind", "MESH_HAD_I6_BLK_BYTES", "MESH_HAD_I6_BLK_ELEMS",
    "MESH_HAD_I6_BLKS_PAGE", "MESH_HAD_I8_BLK_BYTES", "MESH_HAD_I8_BLK_ELEMS",
    "MESH_HAD_I8_BLKS_PAGE", "MESH_PAGE_BYTES", "MESH_TILE_QUANTUM", "METAL_HEADER_STRUCT_SPECS",
    "WIRE_CODEC_PAGE_SPEC",
    "MG_OP_MACRO_DOMAINS", "MG_TILE_AWAIT_FOLD_DESC_SPEC", "MG_TILE_FLAG_AUX_WELFORD3",
    "MG_TILE_FLAG_SPIN_WAIT", "MG_TILE_PUBLISH_DESC_SPEC", "MatmulTileFactorization", "MgOpParityReport",
    "MgTileAwaitFoldDesc", "MgTilePublishDesc", "NON_FWHT_MONOID_OPS", "PodFieldSpec", "PodStructSpec",
    "ROPE_CODE_TO_LAYOUT", "ROPE_LAYOUT_CONTIGUOUS_NEOX", "ROPE_LAYOUT_INTERLEAVED",
    "ROPE_LAYOUT_PROPORTIONAL_NEOX", "ROPE_LAYOUT_TO_CODE", "SM120_CU_FUNC_FLAG_BIND_SLOTS",
    "SM120_CU_FUNC_LAUNCH_DESC_SPEC", "SM120_CU_FUNC_MAX_PARAMS", "SM120_FA4_FN_TABLE_SPEC",
    "SM120_GRAPH_MAX_AUX_STREAMS", "SM120_GRAPH_NON_TILE_JOIN_BIT", "SM120_HEADER_STRUCT_SPECS",
    "SM120_NIC_RAIL_GRAPH_OP_DESC_SPEC", "SM120_NIC_RAIL_VC_PTRS_SPEC", "SM120_OP_DESC_SPEC",
    "SM120_TILE_AWAIT_FOLD_DESC_SPEC", "SM120_TILE_FLAGS_MASK", "SM120_TILE_FOLD_FLAGS_LAYOUT",
    "SM120_TILE_PUBLISH_DESC_SPEC", "SM120_TILE_PUBLISH_FLAGS_LAYOUT", "ScaleFmt", "Sm120CuFuncLaunchDesc",
    "Sm120EwSubOp", "Sm120Fa4FnTable", "Sm120GraphOpKind", "Sm120NicRailGraphOpDesc", "Sm120NicRailVcPtrs",
    "Sm120OpDesc", "Sm120TileAwaitFoldDesc", "Sm120TilePublishDesc", "SparseDtype", "TAIL_SCALE_ALIGN_BYTES",
    "TAIL_SCALE_BLOCK_ELEMS", "TileFlags", "TileIndexMode", "TileMonoidOp", "TileWireCodec",
    "align_up_bytes", "audit_mg_op_c_python_parity", "build_ctypes_structure", "emit_mg_op_enum_c_header",
    "emit_tail_scale_offset_c_expr", "fractional_rope_geometry", "generate_abi_headers", "is_tile_multiple",
    "keqv_bs46_slot_bytes", "keqv_had6_slot_bytes", "kv_half_bytes", "kv_half_data_bytes",
    "kv_half_scale_bytes", "kv_slot_bytes", "main", "normalize_rope_layout", "pack_sm120_tile_flags",
    "pack_sm120_tile_fold_op_flags", "pack_sm120_tile_publish_op_flags", "render_metal_tile_abi_check_h",
    "render_sm120_tile_abi_h", "require_tile_multiple", "resolve_tile_index_mode", "resolve_tile_monoid_op",
    "resolve_tile_wire_codec", "sanitize_sm120_tile_flags", "sw_had_slot_bytes", "tail_scale_offset_bytes",
    "tail_scaled_buffer_nbytes", "unpack_sm120_tile_fold_op_flags", "unpack_sm120_tile_publish_op_flags",
    "validate_positive_int", "verify_cross_language_abi", "wire_row_bytes",
})

if __name__ == "__main__":
    raise SystemExit(main())
