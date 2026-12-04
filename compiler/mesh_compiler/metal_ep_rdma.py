# SPDX-License-Identifier: Apache-2.0
"""Compiler-owned Metal 4 /mesh0 RDMA EP lowering & fail-closed bundle attestation.

Provides Apple Silicon M5 Ultra / Studio cluster (EP=2 and EP=4) support for:
  1. Constants, wire codec specs (``bf16``, ``had_int8``, ``had_int6_pk``), and
     fail-closed ``MetalEpRdmaError``.
  2. Entry-B ``CompiledOpPlan`` builder (``build_metal_ep_rdma_compiled_plan``)
     with 16 KiB-page-aligned 2-slot ping-pong ``ScopedWorkspacePlan`` in unified
     ``P2P_VISIBLE`` memory and ``MTLSharedEvent`` + ``/mesh0`` doorbell certs.
  3. Metal 4 graph & ``MTLSharedEvent`` lowering emitter
     (``emit_metal_ep_rdma_ops``) with ``TopologyGraph``-derived ring schedule
     and concurrent-branch fork/join edges.
  4. Fail-closed ``mesh_cluster_plan_bundle_v1`` attestation for ``fx_metal.py``
     (``verify_metal_bundle_attestation``).
  5. Multi-rank orthonormal FWHT-64 wire codec & 2-slot ping-pong simulator
     (``MetalRdmaEpSimulator``) for EP=2 and EP=4 with ``expert_map`` masking.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .algebra import ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32
from .codec import CODEC_BF16, CODEC_HAD_INT6_PK, CODEC_HAD_INT8
from .codec_registry import (
    ALG_C0_COMM,
    IMPLEMENTATION_PROFILES,
    CollectiveEffect,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    KernelScope,
    LoweringCertificate,
    MemScope,
    NoFeasiblePlanError,
    NumericsContract,
    StorageCodec,
    WorkloadContract,
    admit_codec_pair,
)
from .compiled_plan import (
    CompiledOpPlan,
    ScopedWorkspacePlan,
    WorkspaceSlotSpec,
    build_compiled_op_plan,
)
from .numerics_ir import (
    MG_BUF_STATE,
    MG_BUF_TRANSIENT,
    MG_DTYPE_BF16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_DTYPE_U32,
    MG_OP_ACT_WIRE_CODEC,
    MG_OP_ALLREDUCE,
    MG_OP_EP_RDMA_DISPATCH,
    MG_WIRE_BF16,
    MG_WIRE_GATHER,
    MG_WIRE_HAD6_PK,
    MG_WIRE_HAD8,
    MG_WIRE_HAD8_GATHER,
    IRNode,
    IRValue,
    MeshIRGraph,
)
from .topology import TopologyGraph, graph_locality_order

METAL_RDMA_PAGE_BYTES = 16384
METAL_EP_BACKEND = "metal_rdma_ep"
METAL_EP_TRANSPORT = "/mesh0"
METAL_EP_GROUP_NAME = "metal_rdma_ep"
METAL_EP_OP_KIND = "metal_rdma_ep_all2all"
METAL_CP_OP_KIND = "hier_softmax_reduce"
METAL_CP_GROUP_NAME = "metal_rdma_cp_softmax"
METAL_EP_DEFAULT_TARGET = "m5_ultra"
METAL_EP_DEFAULT_PROFILE_ID = "m5_ultra_metal_msl_v1"
SUPPORTED_EP_SIZES: tuple[int, ...] = (2, 4)

MG_WIRE_NVFP4_PK = 7
MG_OP_HIER_SOFTMAX_REDUCE = 98
CODEC_NVFP4_PK = 11

_NVFP4_E2M1_LUT: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[Path, ctypes.CDLL] = {}

_PING_PONG_SLOTS = 2
_SIM_WAIT_TIMEOUT_S = 10.0
_PING_PONG_INVARIANT = (
    "dispatch_wait(L)->MoE(L)->combine_wait(L)->dispatch_push(L+1)"
)
_SYNC_MODE = "mtl_shared_event_mesh0_doorbell"
_REQUIRED_BUNDLE_KEYS = (
    "bundle_version",
    "bundle_digest",
    "plan_digest",
    "model_id",
    "label",
    "mesh",
    "parallelism",
    "codecs",
    "quality",
    "strata",
)


class MetalEpRdmaError(NoFeasiblePlanError, ValueError):
    """Fail-closed exception compatible with NoFeasiblePlanError and ValueError."""


MetalEpRdmaPlanError = MetalEpRdmaError


class MeshGraphOpStruct(ctypes.Structure):
    """Exact ctypes mirror of ``struct mesh_graph_op`` in ``rdma/mesh-graph.h``."""

    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("in_buf", ctypes.c_int32 * 12),
        ("out_buf", ctypes.c_int32 * 4),
        ("u", ctypes.c_uint32 * 8),
        ("f", ctypes.c_float * 4),
    ]


def _candidate_metal_graph_lib_paths(
    lib_path: str | Path | None = None,
) -> list[Path]:
    if lib_path is not None:
        return [Path(lib_path)]
    cands: list[Path] = []
    env_path = os.environ.get("MESH_GRAPH_LIB")
    if env_path:
        cands.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[2]
    cands.append(repo_root / "rdma" / ".build" / "libmesh-graph.dylib")
    cands.append(repo_root / "rdma" / "libmesh-graph.dylib")
    return cands


def _bind_metal_graph_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_dbl = ctypes.c_double
    p_op = ctypes.POINTER(MeshGraphOpStruct)

    c_int = ctypes.c_int
    specs: tuple[tuple[str, list[Any], Any], ...] = (
        ("mesh_graph_create", [c_int, c_int, ctypes.c_char_p, c_int], c_vp),
        ("mesh_graph_destroy", [c_vp], None),
        ("mesh_graph_add_buffer", [c_vp, c_u64, c_int, c_vp, c_int, c_u64], c_int),
        ("mesh_graph_import_buffer", [c_vp, c_vp, c_int], c_int),
        ("mesh_graph_set_page_table_pool", [c_vp, c_u64, c_u32], c_int),
        ("mesh_graph_import_page_table_pool", [c_vp, c_vp], c_int),
        ("mesh_graph_page_table_bytes", [c_vp], c_u64),
        ("mesh_graph_page_table_is_mesh0", [c_vp], c_int),
        ("mesh_graph_buffer_ptr", [c_vp, c_int], c_vp),
        ("mesh_graph_add_crossing", [c_vp, c_u32, c_u32, c_int, c_int], c_int),
        ("mesh_graph_set_crossing_route", [c_vp, c_int, c_u32, c_vp, c_vp, c_vp, c_vp, c_u32], c_int),
        ("mesh_graph_set_crossing_qos", [c_vp, c_int, c_u32, c_u32, c_u32], c_int),
        ("mesh_graph_add_ring_weight_slot", [c_vp, c_u32, c_u32, c_u32], c_int),
        ("mesh_graph_set_ring_weight_qos", [c_vp, c_int, c_u32, c_u32, c_u32], c_int),
        ("mesh_graph_crossing_pages", [c_vp, ctypes.POINTER(c_u32)], c_u32),
        ("mesh_graph_is_supported_op", [c_u32], c_int),
        ("mesh_graph_validate_op", [p_op], c_int),
        ("mesh_graph_add_op", [c_vp, p_op], c_int),
        (
            "mesh_graph_add_ep_rdma_dispatch",
            [c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32] + [c_i32] * 9,
            ctypes.c_int,
        ),
        (
            "mesh_graph_add_ep_rdma_combine",
            [c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32] + [c_i32] * 5,
            ctypes.c_int,
        ),
        (
            "mesh_graph_add_hier_softmax_reduce",
            [c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32] + [c_i32] * 8,
            ctypes.c_int,
        ),
        (
            "mg_graph_add_ep_rdma_dispatch",
            [c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32] + [c_i32] * 9,
            ctypes.c_int,
        ),
        (
            "mg_graph_add_ep_rdma_combine",
            [c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32] + [c_i32] * 5,
            ctypes.c_int,
        ),
        (
            "mg_graph_add_hier_softmax_reduce",
            [c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32] + [c_i32] * 8,
            ctypes.c_int,
        ),
        (
            "mg_cp_softmax_merge_local",
            [
                c_vp,
                c_u32,
                c_u32,
                c_u32,
                c_u32,
                c_vp,
                ctypes.POINTER(ctypes.c_float),
                c_vp,
                ctypes.POINTER(ctypes.c_float),
                c_vp,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(c_dbl),
            ],
            ctypes.c_int,
        ),
        (
            "mg_wire_codec_roundtrip_local",
            [
                c_vp,
                c_u32,
                c_u32,
                c_u32,
                c_vp,
                c_vp,
                c_u64,
                c_vp,
                ctypes.POINTER(c_u64),
                ctypes.POINTER(c_dbl),
            ],
            ctypes.c_int,
        ),
        ("mesh_graph_compile", [c_vp], ctypes.c_int),
        ("mesh_graph_load_air_metallib", [c_vp, ctypes.c_char_p, ctypes.c_size_t], ctypes.c_int),
        (
            "mesh_graph_set_op_air_plan",
            [
                c_vp, c_u32, ctypes.c_char_p,
                c_u32, c_u32, c_u32,
                c_u32, c_u32, c_u32,
                c_u32, c_u32,
                ctypes.c_char_p,
                c_u32, c_u32, c_u32,
                c_u32, c_u32, c_u32,
                c_u32,
            ],
            ctypes.c_int,
        ),
        (
            "mesh_graph_set_op_as4_hetero",
            [c_vp, c_u32, c_u32, c_u32, c_u32, c_u32],
            ctypes.c_int,
        ),
        (
            "mesh_graph_set_as4_fused_reducer",
            [c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_i32],
            ctypes.c_int,
        ),
        (
            "mesh_graph_run",
            [c_vp, c_u32, c_u32, ctypes.POINTER(c_i32), c_u32, ctypes.POINTER(c_dbl)],
            c_dbl,
        ),
        ("mesh_graph_run_fused", [c_vp, c_u32, c_u32, ctypes.POINTER(c_dbl)], c_dbl),
        ("mesh_graph_submit_step", [c_vp, c_u32], c_vp),
        ("mesh_graph_wait_step", [c_vp], None),
        ("mesh_graph_barrier", [c_vp], ctypes.c_int),
        ("mesh_graph_node_id", [c_vp], c_u32),
        ("mesh_graph_transient_bytes", [c_vp, ctypes.POINTER(c_u64)], c_u64),
        ("mesh_graph_secondary_scratch_bytes", [c_vp], c_u64),
        (
            "mesh_graph_stats",
            [c_vp, ctypes.POINTER(c_u32), ctypes.POINTER(c_u32), ctypes.POINTER(c_u32)],
            c_u32,
        ),
        ("mesh_graph_run_fast", [c_vp, c_u32, ctypes.POINTER(ctypes.c_double)], ctypes.c_int),
        ("mesh_graph_encode_step", [c_vp, c_vp, c_vp, c_u32], ctypes.c_int),
        ("mesh_graph_finish_step", [c_vp], None),
        ("mesh_graph_metal_handles", [c_vp, ctypes.POINTER(c_vp), ctypes.POINTER(c_vp), ctypes.POINTER(c_u32)], ctypes.c_int),
        ("mesh_graph_rank_info", [c_vp, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
        ("mesh_graph_buf_info", [c_vp, c_i32, ctypes.POINTER(c_vp), ctypes.POINTER(c_u64), ctypes.POINTER(c_u64), ctypes.POINTER(c_vp)], ctypes.c_int),
        ("mesh_ctrl_bcast_create", [c_vp, c_u32], c_vp),
        ("mesh_ctrl_bcast_step", [c_vp, c_vp, c_u32], ctypes.c_int),
        ("mesh_ctrl_bcast_destroy", [c_vp], None),
    )

    missing: list[str] = []
    for sym, argtypes, restype in specs:
        fn = getattr(lib, sym, None)
        if fn is None:
            missing.append(sym)
            continue
        fn.argtypes = argtypes
        fn.restype = restype
    if missing:
        raise MetalEpRdmaPlanError(
            f"libmesh-graph.dylib is missing required C-ABI symbols: {missing}"
        )
    return lib


def load_metal_graph_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Locate, load, and bind ``libmesh-graph.dylib``, failing closed if absent."""
    candidates = _candidate_metal_graph_lib_paths(lib_path)
    chosen = next((p.resolve() for p in candidates if p.is_file()), None)
    if chosen is None:
        searched = ", ".join(str(p) for p in candidates)
        raise MetalEpRdmaPlanError(
            "Missing compiled Metal 4 graph library libmesh-graph.dylib; "
            f"searched [{searched}]. Build with "
            "`make -C rdma .build/libmesh-graph.dylib`."
        )
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(chosen)
        if cached is None:
            try:
                raw_lib = ctypes.CDLL(str(chosen))
            except OSError as exc:
                raise MetalEpRdmaPlanError(
                    f"Failed to load Metal 4 graph library {chosen}: {exc}"
                ) from exc
            cached = _bind_metal_graph_symbols(raw_lib)
            _LIB_CACHE[chosen] = cached
        return cached


@dataclass(frozen=True)
class MetalWireCodecSpec:
    """Physical layout, ABI IDs, and quality specs for a Metal /mesh0 wire codec."""

    name: str
    canonical_id: str
    storage_codec: StorageCodec
    wire_codec_id: int
    wire_mode: int
    bpe: float
    block_elems: int
    block_bytes: int
    kl_ref: float
    snr_db: float
    lossless: bool

    @property
    def compression_ratio(self) -> float:
        return 16.0 / self.bpe

    @property
    def bytes_per_elem(self) -> float:
        return self.bpe / 8.0


METAL_WIRE_CODEC_SPECS: dict[str, MetalWireCodecSpec] = {
    "bf16": MetalWireCodecSpec(
        name="bf16",
        canonical_id="bf16",
        storage_codec=StorageCodec.BF16,
        wire_codec_id=CODEC_BF16,
        wire_mode=MG_WIRE_GATHER,
        bpe=16.0,
        block_elems=1,
        block_bytes=2,
        kl_ref=0.0,
        snr_db=52.0,
        lossless=True,
    ),
    "had_int8": MetalWireCodecSpec(
        name="had_int8",
        canonical_id="had_int8_wire_v1",
        storage_codec=StorageCodec.HAD_INT8,
        wire_codec_id=CODEC_HAD_INT8,
        wire_mode=MG_WIRE_HAD8_GATHER,
        bpe=8.5,
        block_elems=64,
        block_bytes=68,
        kl_ref=0.00103,
        snr_db=38.0,
        lossless=False,
    ),
    "had_int6_pk": MetalWireCodecSpec(
        name="had_int6_pk",
        canonical_id="had_int6_wire_v1",
        storage_codec=StorageCodec.HAD_INT6,
        wire_codec_id=CODEC_HAD_INT6_PK,
        wire_mode=MG_WIRE_GATHER,
        bpe=6.5,
        block_elems=64,
        block_bytes=52,
        kl_ref=0.00420,
        snr_db=32.5,
        lossless=False,
    ),
    "nvfp4_wire_v1": MetalWireCodecSpec(
        name="nvfp4_wire_v1",
        canonical_id="nvfp4_wire_v1",
        storage_codec=StorageCodec.NVFP4,
        wire_codec_id=CODEC_NVFP4_PK,
        wire_mode=MG_WIRE_NVFP4_PK,
        bpe=4.5,
        block_elems=16,
        block_bytes=9,
        kl_ref=0.00850,
        snr_db=19.5,
        lossless=False,
    ),
}

SUPPORTED_WIRE_CODECS: frozenset[str] = frozenset(METAL_WIRE_CODEC_SPECS.keys())

_CANONICAL_TO_WIRE_NAME: dict[str, str] = {
    "bf16": "bf16",
    "had_int8": "had_int8",
    "had_int8_wire_v1": "had_int8",
    "had_int6_pk": "had_int6_pk",
    "had_int6_wire_v1": "had_int6_pk",
    "nvfp4_wire_v1": "nvfp4_wire_v1",
    "nvfp4_pk": "nvfp4_wire_v1",
    "nvfp4": "nvfp4_wire_v1",
}

_RUNTIME_WIRE_MODE_ALIASES: dict[str, frozenset[str | int]] = {
    "bf16": frozenset({"bf16", "gather", MG_WIRE_BF16, MG_WIRE_GATHER}),
    "had_int8": frozenset(
        {
            "had_int8",
            "had_int8_wire_v1",
            "had8",
            "had8g",
            MG_WIRE_HAD8,
            MG_WIRE_HAD8_GATHER,
        }
    ),
    "had_int6_pk": frozenset(
        {"had_int6_pk", "had_int6_wire_v1", "had6", "had6g", MG_WIRE_HAD6_PK}
    ),
    "nvfp4_wire_v1": frozenset(
        {"nvfp4_wire_v1", "nvfp4_pk", "nvfp4", MG_WIRE_NVFP4_PK}
    ),
}


def _align_up(value: int, align: int = METAL_RDMA_PAGE_BYTES) -> int:
    if value <= 0:
        return 0
    return ((value + align - 1) // align) * align


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MetalEpRdmaError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def get_metal_wire_codec_spec(wire_codec: str) -> MetalWireCodecSpec:
    """Return the ``MetalWireCodecSpec`` for ``wire_codec`` or fail closed."""
    if not isinstance(wire_codec, str) or wire_codec not in METAL_WIRE_CODEC_SPECS:
        raise MetalEpRdmaError(
            f"Unsupported wire_codec={wire_codec!r} for metal_ep_rdma; "
            f"expected one of {sorted(SUPPORTED_WIRE_CODECS)}"
        )
    return METAL_WIRE_CODEC_SPECS[wire_codec]


def _validate_metal_ep_options(
    *,
    ep_size: int,
    wire_codec: str,
    max_tokens: int,
    hidden_dim: int,
    topk: int,
) -> MetalWireCodecSpec:
    if isinstance(ep_size, bool) or not isinstance(ep_size, int) or (
        ep_size not in SUPPORTED_EP_SIZES
    ):
        raise MetalEpRdmaError(
            f"metal_ep_rdma only supports ep_size in {SUPPORTED_EP_SIZES}, "
            f"got {ep_size!r}"
        )
    spec = get_metal_wire_codec_spec(wire_codec)
    _validate_positive_int(max_tokens, "max_tokens")
    _validate_positive_int(hidden_dim, "hidden_dim")
    _validate_positive_int(topk, "topk")
    return spec


def _wire_row_bytes(hidden_dim: int, spec: MetalWireCodecSpec) -> int:
    if spec.name == "bf16":
        return hidden_dim * 2
    n_blocks = (_align_up(hidden_dim, spec.block_elems)) // spec.block_elems
    return n_blocks * spec.block_bytes


def _default_profile_for_target(target: str) -> str:
    for pid, prof in IMPLEMENTATION_PROFILES.items():
        if prof.target == target and prof.scope == KernelScope.ACT_COMM:
            return pid
    for pid, prof in IMPLEMENTATION_PROFILES.items():
        if prof.target == target:
            return pid
    return METAL_EP_DEFAULT_PROFILE_ID


def _resolve_admitted_node_codec(
    spec: MetalWireCodecSpec, target: str
) -> tuple[str, ExecCodomain]:
    if spec.name == "bf16":
        cands = (("bf16", ExecCodomain.MPP_F16), ("bf16", ExecCodomain.SIMD_GEMV))
    elif spec.name == "had_int8":
        cands = (
            ("had_int8_wire_v1", ExecCodomain.MPP_I8),
            ("had_int8_w66b64_v1", ExecCodomain.MPP_I8),
            ("had_int8_w66b64_v1", ExecCodomain.SIMD_GEMV),
        )
    elif spec.name == "nvfp4_wire_v1":
        cands = (
            ("nvfp4_w_v1", ExecCodomain.SIMD_GEMV),
            ("nvfp4_w_v1", ExecCodomain.MPP_F16),
        )
    else:
        cands = (
            ("had_int6_wire_v1", ExecCodomain.MPP_I8),
            ("had_int6_w50b64_v1", ExecCodomain.MPP_I8),
            ("had_int6_w50b64_v1", ExecCodomain.SIMD_GEMV),
        )
    for cid, ec in cands:
        try:
            admit_codec_pair(cid, ec, target=target)
            return cid, ec
        except NoFeasiblePlanError:
            continue
    return spec.canonical_id, ExecCodomain.AUTO


@dataclass(frozen=True)
class _MetalArenaLayout:
    dispatch_offset: int
    dispatch_bytes: int
    dispatch_slot_bytes: int
    combine_offset: int
    combine_bytes: int
    combine_slot_bytes: int
    doorbell_offset: int
    doorbell_bytes: int
    total_bytes: int


def _compute_metal_arena_layout(
    *,
    max_tokens: int,
    hidden_dim: int,
    topk: int,
    ep_size: int,
    spec: MetalWireCodecSpec,
) -> _MetalArenaLayout:
    act_row_bytes = _wire_row_bytes(hidden_dim, spec)
    if spec.name == "nvfp4_wire_v1":
        act_row_bytes = max(act_row_bytes, (_align_up(hidden_dim, 64) // 64) * 36)
    # Routing metadata per token: topk f32 weights + topk i64 ids + u32 token header
    meta_row_bytes = topk * 4 + topk * 8 + 4
    dispatch_slot_raw = max_tokens * (act_row_bytes + meta_row_bytes)
    dispatch_slot_bytes = _align_up(dispatch_slot_raw, METAL_RDMA_PAGE_BYTES)
    dispatch_bytes = _PING_PONG_SLOTS * dispatch_slot_bytes

    # Each rank keeps non-overlapping per-sender slices for the (ep_size - 1) peers.
    combine_slot_raw = max_tokens * act_row_bytes * max(1, ep_size - 1)
    combine_slot_bytes = _align_up(combine_slot_raw, METAL_RDMA_PAGE_BYTES)
    combine_bytes = _PING_PONG_SLOTS * combine_slot_bytes

    doorbell_bytes = METAL_RDMA_PAGE_BYTES
    dispatch_offset = 0
    combine_offset = dispatch_bytes
    doorbell_offset = combine_offset + combine_bytes
    total_bytes = doorbell_offset + doorbell_bytes
    return _MetalArenaLayout(
        dispatch_offset=dispatch_offset,
        dispatch_bytes=dispatch_bytes,
        dispatch_slot_bytes=dispatch_slot_bytes,
        combine_offset=combine_offset,
        combine_bytes=combine_bytes,
        combine_slot_bytes=combine_slot_bytes,
        doorbell_offset=doorbell_offset,
        doorbell_bytes=doorbell_bytes,
        total_bytes=total_bytes,
    )


def build_metal_ep_rdma_compiled_plan(
    *,
    max_tokens: int = 8192,
    hidden_dim: int = 2816,
    topk: int = 8,
    ep_size: int = 2,
    wire_codec: str = "bf16",
    scope_id: str = METAL_EP_GROUP_NAME,
    stream_key: str = "moe_tb5_rdma",
    target: str = METAL_EP_DEFAULT_TARGET,
    profile_id: str | None = None,
    digest: str = "",
) -> CompiledOpPlan:
    """Build and fail-closed verify an Entry-B ``CompiledOpPlan`` for Metal 4 EP.

    Args:
        max_tokens: Maximum cross-rank combined token capacity in the arena.
        hidden_dim: Model hidden dimension per token.
        topk: Number of routed experts per token.
        ep_size: Expert-parallel group size (must be ``2`` or ``4``).
        wire_codec: Wire codec ID (``"bf16"``, ``"had_int8"``, or
            ``"had_int6_pk"``).
        scope_id: Scoped workspace identifier.
        stream_key: Stream/engine ownership key for workspace isolation.
        target: Target Apple Silicon hardware profile identifier.
        profile_id: Optional explicit ``ImplementationProfile`` key.
        digest: Optional external digest label.

    Returns:
        Verified Entry-B ``CompiledOpPlan`` with 16 KiB-aligned
        ``ScopedWorkspacePlan`` (2-slot ping-pong ``dispatch_buf``,
        ``combine_buf``, ``doorbell_buf``), ``CollectiveEffect``,
        ``LoweringCertificate`` for ``MTLSharedEvent`` + ``/mesh0`` RDMA
        doorbell sync, and ``wire_compression_ratio`` metadata.
    """
    spec = _validate_metal_ep_options(
        ep_size=ep_size,
        wire_codec=wire_codec,
        max_tokens=max_tokens,
        hidden_dim=hidden_dim,
        topk=topk,
    )
    eff_profile = (
        profile_id if profile_id is not None else _default_profile_for_target(target)
    )
    layout = _compute_metal_arena_layout(
        max_tokens=max_tokens,
        hidden_dim=hidden_dim,
        topk=topk,
        ep_size=ep_size,
        spec=spec,
    )

    slots = (
        WorkspaceSlotSpec(
            slot_id=0,
            byte_offset=layout.dispatch_offset,
            nbytes=layout.dispatch_bytes,
            align=METAL_RDMA_PAGE_BYTES,
            value_names=("dispatch_buf",),
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        WorkspaceSlotSpec(
            slot_id=1,
            byte_offset=layout.combine_offset,
            nbytes=layout.combine_bytes,
            align=METAL_RDMA_PAGE_BYTES,
            value_names=("combine_buf",),
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        WorkspaceSlotSpec(
            slot_id=2,
            byte_offset=layout.doorbell_offset,
            nbytes=layout.doorbell_bytes,
            align=METAL_RDMA_PAGE_BYTES,
            value_names=("doorbell_buf",),
            mem_scope=MemScope.P2P_VISIBLE,
        ),
    )

    escaped = (
        "a1q",
        "topk_weights",
        "topk_ids",
        "dispatched_a1q",
        "dispatched_topk_weights",
        "dispatched_topk_ids",
        "partial_out",
        "combined_out",
    )
    workspace_plan = ScopedWorkspacePlan(
        scope_id=scope_id,
        stream_key=stream_key,
        capture_safe=False,
        total_bytes=layout.total_bytes,
        slots=slots,
        escaped_values=escaped,
    )

    act_row_bytes = _wire_row_bytes(hidden_dim, spec)
    weights_row_bytes = topk * 4
    ids_row_bytes = topk * 8
    group_ranks = tuple(range(ep_size))

    values: dict[str, IRValue] = {
        "a1q": IRValue(
            "a1q",
            (max_tokens, hidden_dim),
            MG_DTYPE_BF16,
            max_tokens * hidden_dim * 2,
            is_persistent=True,
            domain=DataDomain.WIRE_COMM,
            storage_codec=spec.storage_codec,
            mem_scope=MemScope.LOCAL_HBM,
            codec_id=spec.canonical_id,
        ),
        "topk_weights": IRValue(
            "topk_weights",
            (max_tokens, topk),
            MG_DTYPE_F32,
            max_tokens * weights_row_bytes,
            is_persistent=True,
            domain=DataDomain.ROUTER_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "topk_ids": IRValue(
            "topk_ids",
            (max_tokens, topk),
            MG_DTYPE_I32,
            max_tokens * ids_row_bytes,
            is_persistent=True,
            domain=DataDomain.ROUTER_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "dispatch_buf": IRValue(
            "dispatch_buf",
            (layout.dispatch_bytes,),
            MG_DTYPE_U32,
            layout.dispatch_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            storage_codec=spec.storage_codec,
            mem_scope=MemScope.P2P_VISIBLE,
            codec_id=spec.canonical_id,
        ),
        "combine_buf": IRValue(
            "combine_buf",
            (layout.combine_bytes,),
            MG_DTYPE_U32,
            layout.combine_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            storage_codec=spec.storage_codec,
            mem_scope=MemScope.P2P_VISIBLE,
            codec_id=spec.canonical_id,
        ),
        "doorbell_buf": IRValue(
            "doorbell_buf",
            (layout.doorbell_bytes // 4,),
            MG_DTYPE_U32,
            layout.doorbell_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        "dispatched_a1q": IRValue(
            "dispatched_a1q",
            (max_tokens, hidden_dim),
            MG_DTYPE_BF16,
            max_tokens * act_row_bytes,
            is_persistent=True,
            domain=DataDomain.WIRE_COMM,
            storage_codec=spec.storage_codec,
            mem_scope=MemScope.LOCAL_HBM,
            codec_id=spec.canonical_id,
        ),
        "dispatched_topk_weights": IRValue(
            "dispatched_topk_weights",
            (max_tokens, topk),
            MG_DTYPE_F32,
            max_tokens * weights_row_bytes,
            is_persistent=True,
            domain=DataDomain.ROUTER_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "dispatched_topk_ids": IRValue(
            "dispatched_topk_ids",
            (max_tokens, topk),
            MG_DTYPE_I32,
            max_tokens * ids_row_bytes,
            is_persistent=True,
            domain=DataDomain.ROUTER_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "partial_out": IRValue(
            "partial_out",
            (max_tokens, hidden_dim),
            MG_DTYPE_BF16,
            max_tokens * hidden_dim * 2,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "combined_out": IRValue(
            "combined_out",
            (max_tokens, hidden_dim),
            MG_DTYPE_BF16,
            max_tokens * hidden_dim * 2,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
    }

    node_numerics = (
        NumericsContract.BIT_EXACT
        if spec.lossless
        else NumericsContract.APPROX_VARIANT
    )
    witness = EquivalenceWitness(
        kind="weak_bisim" if spec.lossless else "approx_variant",
        rule=f"metal_rdma_ep_{spec.name}",
        achieved_snr_db=spec.snr_db,
        eps_kl=spec.kl_ref,
        avg_bpe=spec.bpe,
    )
    sync_cert = {
        "uniform_barrier_ok": True,
        "rank_pairing_ok": True,
        "sync_mode": _SYNC_MODE,
        "retire_verified": True,
        "comm_group": METAL_EP_GROUP_NAME,
        "transport": METAL_EP_TRANSPORT,
        "scope": "mtl_shared_event_mesh0_doorbell",
        "ping_pong_slots": _PING_PONG_SLOTS,
        "ping_pong_invariant": _PING_PONG_INVARIANT,
        "page_align_bytes": METAL_RDMA_PAGE_BYTES,
    }

    admitted_cid, admitted_ec = _resolve_admitted_node_codec(spec, target)
    common_attrs: dict[str, Any] = {
        "codec_id": admitted_cid,
        "exec_codomain": int(admitted_ec),
        "wire_codec": spec.name,
        "canonical_wire_codec": spec.canonical_id,
        "wire_codec_id": spec.wire_codec_id,
        "storage_codec_id": int(spec.storage_codec),
        "wire_mode": spec.wire_mode,
        "wire_bpe": spec.bpe,
        "wire_compression_ratio": spec.compression_ratio,
        "comm_group": METAL_EP_GROUP_NAME,
        "transport": METAL_EP_TRANSPORT,
        "ep_size": ep_size,
        "max_tokens": max_tokens,
        "hidden_dim": hidden_dim,
        "topk": topk,
        "ping_pong_slots": _PING_PONG_SLOTS,
        "page_align_bytes": METAL_RDMA_PAGE_BYTES,
        "dispatch_slot_bytes": layout.dispatch_slot_bytes,
        "combine_slot_bytes": layout.combine_slot_bytes,
        "features": ("metal_4", "mesh0_rdma", "mtl_shared_event"),
    }

    eff_kw = {"engine": "tb5_rdma"} if hasattr(EffectSpec(), "engine") else {}
    dispatch_node = IRNode(
        kind=MG_OP_ACT_WIRE_CODEC,
        mg_dtype=MG_DTYPE_BF16,
        inputs=["a1q", "topk_weights", "topk_ids"],
        outputs=[
            "dispatched_a1q",
            "dispatched_topk_weights",
            "dispatched_topk_ids",
        ],
        u=[
            max_tokens,
            hidden_dim,
            topk,
            ep_size,
            spec.wire_mode,
            spec.wire_codec_id,
            int(spec.storage_codec),
            0,
        ],
        effects=EffectSpec(
            reads=("a1q", "topk_weights", "topk_ids"),
            writes=(
                "dispatched_a1q",
                "dispatched_topk_weights",
                "dispatched_topk_ids",
            ),
            mutates=("dispatch_buf", "doorbell_buf"),
            collective=CollectiveEffect(
                kind="metal_rdma_ep_dispatch",
                alg_class=ALG_C0_COMM,
                red_op=0,
                group_ranks=group_ranks,
                group_name=METAL_EP_GROUP_NAME,
                payload_count=3,
                sync_mode=_SYNC_MODE,
            ),
            **eff_kw,
        ),
        numerics=node_numerics,
        attrs=dict(common_attrs),
    )

    combine_node = IRNode(
        kind=MG_OP_ALLREDUCE,
        mg_dtype=MG_DTYPE_BF16,
        inputs=["partial_out"],
        outputs=["combined_out"],
        u=[
            max_tokens,
            hidden_dim,
            ep_size,
            spec.wire_mode,
            spec.wire_codec_id,
            int(spec.storage_codec),
            0,
            0,
        ],
        effects=EffectSpec(
            reads=("partial_out",),
            writes=("combined_out",),
            mutates=("combine_buf", "doorbell_buf"),
            collective=CollectiveEffect(
                kind="metal_rdma_ep_combine",
                alg_class=ALG_C0_COMM,
                red_op=0,
                group_ranks=group_ranks,
                group_name=METAL_EP_GROUP_NAME,
                payload_count=1,
                sync_mode=_SYNC_MODE,
            ),
            **eff_kw,
        ),
        numerics=node_numerics,
        attrs=dict(common_attrs),
    )

    certs = (
        LoweringCertificate(
            node_idx=0,
            witnesses=(witness,),
            uniform_barrier_ok=True,
            p2p_sync_cert=dict(sync_cert),
            alignment_ok=True,
            workspace_scope_id=scope_id,
        ),
        LoweringCertificate(
            node_idx=1,
            witnesses=(witness,),
            uniform_barrier_ok=True,
            p2p_sync_cert=dict(sync_cert),
            alignment_ok=True,
            workspace_scope_id=scope_id,
        ),
    )

    ir_graph = MeshIRGraph(nodes=[dispatch_node, combine_node], values=values)
    contract = WorkloadContract(numerics=node_numerics)
    eff_digest = (
        digest
        or f"metal_ep{ep_size}_{spec.name}_m{max_tokens}_h{hidden_dim}_k{topk}"
    )
    return build_compiled_op_plan(
        op_kind=METAL_EP_OP_KIND,
        target=target,
        contract=contract,
        profile_id=eff_profile,
        ir_graph=ir_graph,
        workspace_plan=workspace_plan,
        witnesses=(witness,),
        digest=eff_digest,
        certificates=certs,
    )


@dataclass(frozen=True)
class MetalRdmaBufferSpec:
    """Descriptor matching ``mesh_graph_add_buffer`` for /mesh0 RDMA buffers."""

    name: str
    slot_id: int
    byte_offset: int
    nbytes: int
    align: int = METAL_RDMA_PAGE_BYTES
    buf_kind: int = MG_BUF_STATE
    storage_mode: str = "shared_rdma_pinned"
    mem_scope: str = MemScope.P2P_VISIBLE.value
    ping_pong_slots: int = _PING_PONG_SLOTS

    def as_mesh_graph_add_buffer_args(self) -> tuple[int, int, None, int, int]:
        return (self.nbytes, self.buf_kind, None, -1, 0)


@dataclass(frozen=True)
class MetalRdmaCrossingSpec:
    """Descriptor matching ``mesh_graph_add_crossing`` plus wire codec IDs."""

    phase: str
    n_elems: int
    esize: int
    wire_mode: int
    is_argmax: int
    wire_codec: str
    wire_codec_id: int
    storage_codec_id: int
    bpe: float
    compression_ratio: float

    @property
    def crossing_tuple(self) -> tuple[int, int, int, int]:
        return (self.n_elems, self.esize, self.wire_mode, self.is_argmax)

    def as_mesh_graph_add_crossing_args(self) -> tuple[int, int, int, int]:
        return self.crossing_tuple


@dataclass(frozen=True)
class MetalSharedEventEdge:
    """Explicit ``MTLSharedEvent`` / ``/mesh0`` RDMA doorbell synchronization edge."""

    name: str
    kind: str
    producer_op: str
    consumer_op: str
    producer_engine: str
    consumer_engine: str
    signal_value_expr: str
    ping_pong_slot_rule: str
    mtl_event_type: str = "MTLSharedEvent"
    doorbell_kind: str = "/mesh0_rdma_doorbell"
    branches: tuple[str, ...] = ()
    engines: tuple[str, ...] = ()


@dataclass(frozen=True)
class MetalRdmaRingEdge:
    """Directed neighbor send/recv link in the topological RDMA ring."""

    step_idx: int
    src_rank: int
    dst_rank: int
    src_node: Any
    dst_node: Any
    hop_distance: int
    link_rate_gbs: float
    cables: int


@dataclass(frozen=True)
class MetalRdmaRingSchedule:
    """TopologyGraph-derived neighbor send/recv ring order and bottleneck rate."""

    order: tuple[Any, ...]
    edges: tuple[MetalRdmaRingEdge, ...]
    bottleneck_rate_gbs: float
    total_hops: int
    direct_ring: bool


@dataclass(frozen=True)
class MetalRdmaEpLoweringSpec:
    """Complete Metal 4 + /mesh0 RDMA EP lowering specification."""

    ep_size: int
    wire_codec: str
    wire_compression_ratio: float
    transport: str
    page_align_bytes: int
    ping_pong_slots: int
    ping_pong_invariant: str
    buffers: tuple[MetalRdmaBufferSpec, ...]
    dispatch_crossing: MetalRdmaCrossingSpec
    combine_crossing: MetalRdmaCrossingSpec
    shared_events: tuple[MetalSharedEventEdge, ...]
    ring_schedule: MetalRdmaRingSchedule
    plan_digest: str


@dataclass(frozen=True)
class MetalHierSoftmaxDescriptor:
    """Compiler lowering descriptor for ``MG_OP_HIER_SOFTMAX_REDUCE`` on Metal 4."""

    rows: int
    head_dim: int
    wire_codec: str
    wire_mode: int
    is_lse_base_on_e: bool
    cp_size: int
    concurrent: bool
    peer_row_bytes: int
    wire_compression_ratio: float
    transport: str
    page_align_bytes: int
    ping_pong_slots: int
    buffers: tuple[MetalRdmaBufferSpec, ...]
    crossing: MetalRdmaCrossingSpec
    shared_events: tuple[MetalSharedEventEdge, ...]
    ring_schedule: MetalRdmaRingSchedule
    plan_digest: str
    op_kind: str = METAL_CP_OP_KIND
    opcode: int = MG_OP_HIER_SOFTMAX_REDUCE


@dataclass(frozen=True)
class MetalEpRdmaDescriptor:
    """Unified Metal 4 /mesh0 RDMA compiler descriptor (EP dispatch/combine & CP)."""

    op_kind: str
    opcode: int
    wire_codec: str
    wire_mode: int
    bytes_per_elem: float
    wire_compression_ratio: float
    transport: str
    shared_events: tuple[MetalSharedEventEdge, ...]
    plan_digest: str
    ep_lowering: MetalRdmaEpLoweringSpec | None = None
    hier_softmax: MetalHierSoftmaxDescriptor | None = None


def _select_topology_nodes(
    topology: TopologyGraph, ep_size: int, ranks: Sequence[Any] | None
) -> tuple[Any, ...]:
    if ranks is not None:
        selected = tuple(ranks)
        if len(selected) != ep_size or len(set(selected)) != ep_size:
            raise MetalEpRdmaError(
                f"Expected {ep_size} distinct topology ranks, got {selected!r}"
            )
        missing = [r for r in selected if r not in topology.nodes]
        if missing:
            raise MetalEpRdmaError(
                f"Ranks {missing!r} not present in topology.nodes={topology.nodes!r}"
            )
        return selected

    if len(topology.nodes) < ep_size:
        raise MetalEpRdmaError(
            f"Topology has {len(topology.nodes)} nodes, need >= ep_size={ep_size}"
        )
    if len(topology.nodes) == ep_size:
        return tuple(topology.nodes)

    studio_default = ("A", "B", "C", "D")[:ep_size]
    if all(n in topology.nodes for n in studio_default):
        return studio_default

    ranked = sorted(
        topology.nodes,
        key=lambda u: (-topology.egress_capacity(u), str(u)),
    )
    return tuple(ranked[:ep_size])


def _build_ring_schedule(
    ep_size: int,
    topology: TopologyGraph | None,
    ranks: Sequence[Any] | None,
) -> MetalRdmaRingSchedule:
    if topology is None:
        order: tuple[Any, ...] = tuple(range(ep_size))
        edges = tuple(
            MetalRdmaRingEdge(
                step_idx=i,
                src_rank=i,
                dst_rank=(i + 1) % ep_size,
                src_node=order[i],
                dst_node=order[(i + 1) % ep_size],
                hop_distance=1,
                link_rate_gbs=10.0,
                cables=1,
            )
            for i in range(ep_size)
        )
        return MetalRdmaRingSchedule(
            order=order,
            edges=edges,
            bottleneck_rate_gbs=10.0,
            total_hops=ep_size,
            direct_ring=True,
        )

    selected = _select_topology_nodes(topology, ep_size, ranks)
    order = tuple(graph_locality_order(topology, selected))
    dists = topology.hop_distances()
    bottleneck = float(topology.bottleneck_rate_gbs(order))

    edge_list: list[MetalRdmaRingEdge] = []
    total_hops = 0
    direct_ring = True
    for i in range(ep_size):
        j = (i + 1) % ep_size
        u, v = order[i], order[j]
        hops = int(dists.get((u, v), 999))
        if hops != 1:
            direct_ring = False
        total_hops += hops
        link = topology.adj.get(u, {}).get(v)
        if link is not None:
            rate = float(link.rate_gbs)
            cables = int(link.cables)
        else:
            rate = float(
                min(
                    topology.egress_capacity(u) or bottleneck,
                    topology.ingress_capacity(v) or bottleneck,
                )
            )
            cables = 0
        edge_list.append(
            MetalRdmaRingEdge(
                step_idx=i,
                src_rank=i,
                dst_rank=j,
                src_node=u,
                dst_node=v,
                hop_distance=hops,
                link_rate_gbs=rate,
                cables=cables,
            )
        )

    return MetalRdmaRingSchedule(
        order=order,
        edges=tuple(edge_list),
        bottleneck_rate_gbs=bottleneck,
        total_hops=total_hops,
        direct_ring=direct_ring,
    )


def _build_crossing_spec(
    phase: str,
    max_tokens: int,
    hidden_dim: int,
    spec: MetalWireCodecSpec,
) -> MetalRdmaCrossingSpec:
    if spec.name == "bf16":
        n_elems = max_tokens * hidden_dim
        esize = 2
    elif spec.name == "had_int8":
        n_elems = max_tokens * _align_up(hidden_dim, spec.block_elems)
        esize = 2
    else:
        n_blocks = max_tokens * (
            _align_up(hidden_dim, spec.block_elems) // spec.block_elems
        )
        n_elems = n_blocks * spec.block_bytes
        esize = 1

    return MetalRdmaCrossingSpec(
        phase=phase,
        n_elems=n_elems,
        esize=esize,
        wire_mode=spec.wire_mode,
        is_argmax=0,
        wire_codec=spec.name,
        wire_codec_id=spec.wire_codec_id,
        storage_codec_id=int(spec.storage_codec),
        bpe=spec.bpe,
        compression_ratio=spec.compression_ratio,
    )


def emit_metal_ep_rdma_ops(
    plan: CompiledOpPlan,
    *,
    concurrent_groups: tuple[tuple[str, ...], ...] = (),
    topology: TopologyGraph | None = None,
    ranks: Sequence[Any] | None = None,
) -> MetalRdmaEpLoweringSpec:
    """Emit Metal 4 buffers, crossings, ``MTLSharedEvent``s, and ring schedule.

    Args:
        plan: Verified Entry-B ``CompiledOpPlan`` produced by
            ``build_metal_ep_rdma_compiled_plan``.
        concurrent_groups: Optional concurrent execution groups (e.g.
            ``(("mlp_down", "moe"),)``) for emitting ``MTLSharedEvent``
            fork/join edges across ``gpu_nax || tb5_rdma``.
        topology: Optional ``TopologyGraph`` for physical ring ordering and
            ``bottleneck_rate_gbs()`` computation.
        ranks: Optional subset/ordering of node labels in ``topology``.

    Returns:
        Typed ``MetalRdmaEpLoweringSpec`` ready for Metal 4 / ``libmesh-graph``.
    """
    plan.verify()
    if plan.op_kind != METAL_EP_OP_KIND:
        raise MetalEpRdmaError(
            f"Expected op_kind={METAL_EP_OP_KIND!r}, got {plan.op_kind!r}"
        )
    if len(plan.ir_graph.nodes) < 2:
        raise MetalEpRdmaError(
            "Metal EP RDMA CompiledOpPlan must contain dispatch and combine nodes"
        )

    dispatch_node = plan.ir_graph.nodes[0]
    ep_size = int(dispatch_node.attrs.get("ep_size", 0))
    wire_codec = str(dispatch_node.attrs.get("wire_codec", ""))
    max_tokens = int(dispatch_node.attrs.get("max_tokens", 0))
    hidden_dim = int(dispatch_node.attrs.get("hidden_dim", 0))
    topk = int(dispatch_node.attrs.get("topk", 0))
    spec = _validate_metal_ep_options(
        ep_size=ep_size,
        wire_codec=wire_codec,
        max_tokens=max_tokens,
        hidden_dim=hidden_dim,
        topk=topk,
    )

    buffers: list[MetalRdmaBufferSpec] = []
    for slot in plan.workspace_plan.slots:
        if (
            slot.align != METAL_RDMA_PAGE_BYTES
            or (slot.byte_offset % METAL_RDMA_PAGE_BYTES) != 0
            or (slot.nbytes % METAL_RDMA_PAGE_BYTES) != 0
        ):
            raise MetalEpRdmaError(
                f"Workspace slot {slot.value_names} must be 16 KiB-aligned, "
                f"got offset={slot.byte_offset}, nbytes={slot.nbytes}, "
                f"align={slot.align}"
            )
        name = slot.value_names[0] if slot.value_names else f"slot_{slot.slot_id}"
        pp_slots = 1 if name == "doorbell_buf" else _PING_PONG_SLOTS
        buffers.append(
            MetalRdmaBufferSpec(
                name=name,
                slot_id=slot.slot_id,
                byte_offset=slot.byte_offset,
                nbytes=slot.nbytes,
                align=METAL_RDMA_PAGE_BYTES,
                buf_kind=MG_BUF_STATE,
                storage_mode="shared_rdma_pinned",
                mem_scope=slot.mem_scope.value,
                ping_pong_slots=pp_slots,
            )
        )

    dispatch_crossing = _build_crossing_spec(
        "dispatch", max_tokens, hidden_dim, spec
    )
    combine_crossing = _build_crossing_spec(
        "combine", max_tokens, hidden_dim, spec
    )

    shared_events: list[MetalSharedEventEdge] = [
        MetalSharedEventEdge(
            name="dispatch_ready_event",
            kind="rdma_ready",
            producer_op="ep_dispatch_rdma",
            consumer_op="moe_local_compute",
            producer_engine="tb5_rdma",
            consumer_engine="gpu_nax",
            signal_value_expr="layer_idx + 1",
            ping_pong_slot_rule="layer_idx & 1",
            branches=("ep_dispatch_rdma",),
            engines=("tb5_rdma", "gpu_nax"),
        ),
        MetalSharedEventEdge(
            name="combine_ready_event",
            kind="rdma_ready",
            producer_op="ep_combine_rdma",
            consumer_op="moe_combine_add",
            producer_engine="tb5_rdma",
            consumer_engine="gpu_nax",
            signal_value_expr="layer_idx + 1",
            ping_pong_slot_rule="layer_idx & 1",
            branches=("ep_combine_rdma",),
            engines=("tb5_rdma", "gpu_nax"),
        ),
    ]

    for idx, grp in enumerate(concurrent_groups):
        clean_grp = tuple(str(op) for op in grp if op)
        if len(clean_grp) < 2:
            continue
        moe_ops = tuple(
            op for op in clean_grp if "moe" in op.lower() or "ep" in op.lower()
        )
        compute_ops = tuple(op for op in clean_grp if op not in moe_ops)
        engines = ("gpu_nax", "tb5_rdma")
        if moe_ops and compute_ops:
            branch_summary = f"{'+'.join(compute_ops)} || {'+'.join(moe_ops)}"
            prod_op = f"fork({branch_summary})"
            join_src = branch_summary
        else:
            branch_summary = " || ".join(clean_grp)
            prod_op = f"fork({branch_summary})"
            join_src = branch_summary

        shared_events.append(
            MetalSharedEventEdge(
                name=f"concurrent_fork_event_{idx}",
                kind="concurrent_fork",
                producer_op="pre_moe_barrier",
                consumer_op=prod_op,
                producer_engine="gpu_nax",
                consumer_engine="gpu_nax || tb5_rdma",
                signal_value_expr=f"fork_epoch_{idx}(layer_idx)",
                ping_pong_slot_rule="layer_idx & 1",
                branches=clean_grp,
                engines=engines,
            )
        )
        shared_events.append(
            MetalSharedEventEdge(
                name=f"concurrent_join_event_{idx}",
                kind="concurrent_join",
                producer_op=join_src,
                consumer_op="post_moe_residual_join",
                producer_engine="gpu_nax || tb5_rdma",
                consumer_engine="gpu_nax",
                signal_value_expr=f"join_epoch_{idx}(layer_idx)",
                ping_pong_slot_rule="layer_idx & 1",
                branches=clean_grp,
                engines=engines,
            )
        )

    ring_schedule = _build_ring_schedule(ep_size, topology, ranks)
    return MetalRdmaEpLoweringSpec(
        ep_size=ep_size,
        wire_codec=spec.name,
        wire_compression_ratio=spec.compression_ratio,
        transport=METAL_EP_TRANSPORT,
        page_align_bytes=METAL_RDMA_PAGE_BYTES,
        ping_pong_slots=_PING_PONG_SLOTS,
        ping_pong_invariant=_PING_PONG_INVARIANT,
        buffers=tuple(buffers),
        dispatch_crossing=dispatch_crossing,
        combine_crossing=combine_crossing,
        shared_events=tuple(shared_events),
        ring_schedule=ring_schedule,
        plan_digest=plan.plan_digest(),
    )


def _native_wire_mode_for_spec(spec: MetalWireCodecSpec) -> int:
    if spec.name == "bf16":
        return MG_WIRE_GATHER
    if spec.name == "had_int8":
        return MG_WIRE_HAD8_GATHER
    if spec.name == "had_int6_pk":
        return MG_WIRE_HAD6_PK
    return MG_WIRE_NVFP4_PK


def _native_peer_row_bytes(head_dim: int, spec: MetalWireCodecSpec) -> int:
    if spec.name == "bf16":
        return head_dim * 2
    blocks64 = _align_up(head_dim, 64) // 64
    if spec.name == "had_int8":
        return blocks64 * 68
    if spec.name == "had_int6_pk":
        return blocks64 * 52
    return blocks64 * 36


def build_metal_hier_softmax_compiled_plan(
    *,
    rows: int = 256,
    head_dim: int = 128,
    cp_size: int = 2,
    wire_codec: str = "bf16",
    is_lse_base_on_e: bool = True,
    concurrent: bool = True,
    scope_id: str = METAL_CP_GROUP_NAME,
    stream_key: str = "cp_tb5_rdma",
    target: str = METAL_EP_DEFAULT_TARGET,
    profile_id: str | None = None,
    digest: str = "",
) -> CompiledOpPlan:
    """Build and verify an Entry-B ``CompiledOpPlan`` for ``hier_softmax_reduce``.

    Encodes empty-partition-safe ``ALG_C1_LIFTED`` (``RED_ONLINE_SOFTMAX_F32``)
    online-softmax merge on Metal 4 ``/mesh0`` with 16 KiB-aligned 2-slot
    ping-pong ``P2P_VISIBLE`` staging and ``MTLSharedEvent`` overlap certs.
    """
    _validate_positive_int(rows, "rows")
    _validate_positive_int(head_dim, "head_dim")
    _validate_positive_int(cp_size, "cp_size")
    if isinstance(is_lse_base_on_e, int) and not isinstance(is_lse_base_on_e, bool):
        is_lse_base_on_e = bool(is_lse_base_on_e)
    spec = get_metal_wire_codec_spec(wire_codec)
    eff_profile = (
        profile_id if profile_id is not None else _default_profile_for_target(target)
    )
    native_wm = _native_wire_mode_for_spec(spec)
    peer_row_b = _native_peer_row_bytes(head_dim, spec)
    o_slot_bytes = _align_up(rows * peer_row_b, METAL_RDMA_PAGE_BYTES)
    lse_slot_bytes = _align_up(rows * 4, METAL_RDMA_PAGE_BYTES)
    cp_o_bytes = _PING_PONG_SLOTS * o_slot_bytes
    cp_lse_bytes = _PING_PONG_SLOTS * lse_slot_bytes
    doorbell_bytes = METAL_RDMA_PAGE_BYTES
    total_bytes = cp_o_bytes + cp_lse_bytes + doorbell_bytes

    slots = (
        WorkspaceSlotSpec(
            slot_id=0,
            byte_offset=0,
            nbytes=cp_o_bytes,
            align=METAL_RDMA_PAGE_BYTES,
            value_names=("cp_o_buf",),
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        WorkspaceSlotSpec(
            slot_id=1,
            byte_offset=cp_o_bytes,
            nbytes=cp_lse_bytes,
            align=METAL_RDMA_PAGE_BYTES,
            value_names=("cp_lse_buf",),
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        WorkspaceSlotSpec(
            slot_id=2,
            byte_offset=cp_o_bytes + cp_lse_bytes,
            nbytes=doorbell_bytes,
            align=METAL_RDMA_PAGE_BYTES,
            value_names=("doorbell_buf",),
            mem_scope=MemScope.P2P_VISIBLE,
        ),
    )
    escaped = ("local_o", "local_lse", "peer_o", "peer_lse", "out_o", "out_lse")
    workspace_plan = ScopedWorkspacePlan(
        scope_id=scope_id,
        stream_key=stream_key,
        capture_safe=False,
        total_bytes=total_bytes,
        slots=slots,
        escaped_values=escaped,
    )

    o_bytes = rows * head_dim * 2
    lse_bytes = rows * 4
    values: dict[str, IRValue] = {
        "local_o": IRValue(
            "local_o",
            (rows, head_dim),
            MG_DTYPE_BF16,
            o_bytes,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "local_lse": IRValue(
            "local_lse",
            (rows,),
            MG_DTYPE_F32,
            lse_bytes,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "peer_o": IRValue(
            "peer_o",
            (rows, peer_row_b),
            MG_DTYPE_U32,
            rows * peer_row_b,
            is_persistent=True,
            domain=DataDomain.WIRE_COMM,
            storage_codec=spec.storage_codec,
            mem_scope=MemScope.LOCAL_HBM,
            codec_id=spec.canonical_id,
        ),
        "peer_lse": IRValue(
            "peer_lse",
            (rows,),
            MG_DTYPE_F32,
            lse_bytes,
            is_persistent=True,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "cp_o_buf": IRValue(
            "cp_o_buf",
            (cp_o_bytes,),
            MG_DTYPE_U32,
            cp_o_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            storage_codec=spec.storage_codec,
            mem_scope=MemScope.P2P_VISIBLE,
            codec_id=spec.canonical_id,
        ),
        "cp_lse_buf": IRValue(
            "cp_lse_buf",
            (cp_lse_bytes // 4,),
            MG_DTYPE_F32,
            cp_lse_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        "doorbell_buf": IRValue(
            "doorbell_buf",
            (doorbell_bytes // 4,),
            MG_DTYPE_U32,
            doorbell_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        "out_o": IRValue(
            "out_o",
            (rows, head_dim),
            MG_DTYPE_BF16,
            o_bytes,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "out_lse": IRValue(
            "out_lse",
            (rows,),
            MG_DTYPE_F32,
            lse_bytes,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
    }

    node_numerics = (
        NumericsContract.BIT_EXACT
        if spec.lossless
        else NumericsContract.APPROX_VARIANT
    )
    witness = EquivalenceWitness(
        kind="weak_bisim" if spec.lossless else "approx_variant",
        rule="unify_c1_lifted_softmax_tree",
        achieved_snr_db=spec.snr_db,
        eps_kl=spec.kl_ref,
        avg_bpe=spec.bpe,
    )
    admitted_cid, admitted_ec = _resolve_admitted_node_codec(spec, target)
    sync_cert = {
        "uniform_barrier_ok": True,
        "rank_pairing_ok": True,
        "sync_mode": _SYNC_MODE,
        "retire_verified": True,
        "comm_group": METAL_CP_GROUP_NAME,
        "transport": METAL_EP_TRANSPORT,
        "scope": "mtl_shared_event_mesh0_doorbell",
        "ping_pong_slots": _PING_PONG_SLOTS,
        "page_align_bytes": METAL_RDMA_PAGE_BYTES,
    }
    eff_kw = {"engine": "tb5_rdma"} if hasattr(EffectSpec(), "engine") else {}
    node = IRNode(
        kind=MG_OP_HIER_SOFTMAX_REDUCE,
        mg_dtype=MG_DTYPE_BF16,
        inputs=["local_o", "local_lse", "peer_o", "peer_lse"],
        outputs=["out_o", "out_lse"],
        u=[
            rows,
            head_dim,
            native_wm,
            1 if is_lse_base_on_e else 0,
            1 if concurrent else 0,
            0xFFFFFFFF,
            cp_size,
            0,
        ],
        effects=EffectSpec(
            reads=("local_o", "local_lse", "peer_o", "peer_lse"),
            writes=("out_o", "out_lse"),
            mutates=("cp_o_buf", "cp_lse_buf", "doorbell_buf"),
            collective=CollectiveEffect(
                kind=METAL_CP_OP_KIND,
                alg_class=ALG_C1_LIFTED,
                red_op=RED_ONLINE_SOFTMAX_F32,
                group_ranks=tuple(range(cp_size)),
                group_name=f"{METAL_CP_GROUP_NAME}_{cp_size}",
                payload_count=2,
                sync_mode=_SYNC_MODE,
            ),
            **eff_kw,
        ),
        numerics=node_numerics,
        attrs={
            "codec_id": admitted_cid,
            "exec_codomain": int(admitted_ec),
            "wire_codec": spec.name,
            "canonical_wire_codec": spec.canonical_id,
            "wire_codec_id": spec.wire_codec_id,
            "storage_codec_id": int(spec.storage_codec),
            "wire_mode": native_wm,
            "wire_bpe": spec.bpe,
            "wire_compression_ratio": spec.compression_ratio,
            "transport": METAL_EP_TRANSPORT,
            "rows": rows,
            "head_dim": head_dim,
            "cp_size": cp_size,
            "is_lse_base_on_e": bool(is_lse_base_on_e),
            "concurrent": bool(concurrent),
            "peer_row_bytes": peer_row_b,
            "page_align_bytes": METAL_RDMA_PAGE_BYTES,
            "features": ("metal_4", "mesh0_rdma", "mtl_shared_event", "alg_c1_lifted"),
        },
    )
    cert = LoweringCertificate(
        node_idx=0,
        witnesses=(witness,),
        uniform_barrier_ok=True,
        p2p_sync_cert=dict(sync_cert),
        alignment_ok=True,
        workspace_scope_id=scope_id,
    )
    ir_graph = MeshIRGraph(nodes=[node], values=values)
    contract = WorkloadContract(numerics=node_numerics)
    base_tag = "ln" if is_lse_base_on_e else "log2"
    eff_digest = (
        digest
        or f"metal_cp{cp_size}_{spec.name}_r{rows}_d{head_dim}_{base_tag}"
    )
    return build_compiled_op_plan(
        op_kind=METAL_CP_OP_KIND,
        target=target,
        contract=contract,
        profile_id=eff_profile,
        ir_graph=ir_graph,
        workspace_plan=workspace_plan,
        witnesses=(witness,),
        digest=eff_digest,
        certificates=(cert,),
    )


def emit_metal_hier_softmax_descriptor(
    plan: CompiledOpPlan,
    *,
    concurrent_groups: tuple[tuple[str, ...], ...] = (),
    topology: TopologyGraph | None = None,
    ranks: Sequence[Any] | None = None,
) -> MetalHierSoftmaxDescriptor:
    """Emit a ``MetalHierSoftmaxDescriptor`` from a verified CP softmax plan."""
    plan.verify()
    if plan.op_kind != METAL_CP_OP_KIND:
        raise MetalEpRdmaPlanError(
            f"Expected op_kind={METAL_CP_OP_KIND!r}, got {plan.op_kind!r}"
        )
    node = plan.ir_graph.nodes[0]
    rows = _validate_positive_int(int(node.attrs.get("rows", 0)), "rows")
    head_dim = _validate_positive_int(int(node.attrs.get("head_dim", 0)), "head_dim")
    cp_size = _validate_positive_int(int(node.attrs.get("cp_size", 0)), "cp_size")
    wire_codec = str(node.attrs.get("wire_codec", ""))
    spec = get_metal_wire_codec_spec(wire_codec)
    is_lse_base_on_e = bool(node.attrs.get("is_lse_base_on_e", True))
    concurrent = bool(node.attrs.get("concurrent", True))
    native_wm = _native_wire_mode_for_spec(spec)
    peer_row_b = _native_peer_row_bytes(head_dim, spec)

    buffers: list[MetalRdmaBufferSpec] = []
    for slot in plan.workspace_plan.slots:
        name = slot.value_names[0] if slot.value_names else f"slot_{slot.slot_id}"
        pp_slots = 1 if name == "doorbell_buf" else _PING_PONG_SLOTS
        buffers.append(
            MetalRdmaBufferSpec(
                name=name,
                slot_id=slot.slot_id,
                byte_offset=slot.byte_offset,
                nbytes=slot.nbytes,
                align=METAL_RDMA_PAGE_BYTES,
                buf_kind=MG_BUF_STATE,
                storage_mode="shared_rdma_pinned",
                mem_scope=slot.mem_scope.value,
                ping_pong_slots=pp_slots,
            )
        )

    crossing = _build_crossing_spec("hier_softmax", rows, head_dim, spec)
    shared_events: list[MetalSharedEventEdge] = [
        MetalSharedEventEdge(
            name="cp_softmax_ready_event",
            kind="rdma_ready",
            producer_op="cp_ring_peer_transfer",
            consumer_op="hier_softmax_reduce",
            producer_engine="tb5_rdma",
            consumer_engine="gpu_nax",
            signal_value_expr="cp_step + 1",
            ping_pong_slot_rule="cp_step & 1",
            branches=("hier_softmax_reduce",),
            engines=("tb5_rdma", "gpu_nax"),
        ),
    ]
    for idx, grp in enumerate(concurrent_groups):
        clean_grp = tuple(str(op) for op in grp if op)
        if len(clean_grp) < 2:
            continue
        summary = " || ".join(clean_grp)
        shared_events.append(
            MetalSharedEventEdge(
                name=f"cp_concurrent_fork_event_{idx}",
                kind="concurrent_fork",
                producer_op="pre_cp_barrier",
                consumer_op=f"fork({summary})",
                producer_engine="gpu_nax",
                consumer_engine="gpu_nax || tb5_rdma",
                signal_value_expr=f"cp_fork_epoch_{idx}",
                ping_pong_slot_rule="cp_step & 1",
                branches=clean_grp,
                engines=("gpu_nax", "tb5_rdma"),
            )
        )
        shared_events.append(
            MetalSharedEventEdge(
                name=f"cp_concurrent_join_event_{idx}",
                kind="concurrent_join",
                producer_op=summary,
                consumer_op="post_cp_softmax_join",
                producer_engine="gpu_nax || tb5_rdma",
                consumer_engine="gpu_nax",
                signal_value_expr=f"cp_join_epoch_{idx}",
                ping_pong_slot_rule="cp_step & 1",
                branches=clean_grp,
                engines=("gpu_nax", "tb5_rdma"),
            )
        )

    ring_schedule = _build_ring_schedule(cp_size, topology, ranks)
    has_fork = any(e.kind == "concurrent_fork" for e in shared_events)
    return MetalHierSoftmaxDescriptor(
        rows=rows,
        head_dim=head_dim,
        wire_codec=spec.name,
        wire_mode=native_wm,
        is_lse_base_on_e=is_lse_base_on_e,
        cp_size=cp_size,
        concurrent=concurrent or has_fork,
        peer_row_bytes=peer_row_b,
        wire_compression_ratio=spec.compression_ratio,
        transport=METAL_EP_TRANSPORT,
        page_align_bytes=METAL_RDMA_PAGE_BYTES,
        ping_pong_slots=_PING_PONG_SLOTS,
        buffers=tuple(buffers),
        crossing=crossing,
        shared_events=tuple(shared_events),
        ring_schedule=ring_schedule,
        plan_digest=plan.plan_digest(),
    )


def build_metal_ep_rdma_descriptor(
    plan: CompiledOpPlan,
    *,
    concurrent_groups: tuple[tuple[str, ...], ...] = (),
    topology: TopologyGraph | None = None,
    ranks: Sequence[Any] | None = None,
) -> MetalEpRdmaDescriptor:
    """Build a unified ``MetalEpRdmaDescriptor`` for EP or CP softmax plans."""
    plan.verify()
    if plan.op_kind == METAL_CP_OP_KIND:
        hs = emit_metal_hier_softmax_descriptor(
            plan,
            concurrent_groups=concurrent_groups,
            topology=topology,
            ranks=ranks,
        )
        spec = get_metal_wire_codec_spec(hs.wire_codec)
        return MetalEpRdmaDescriptor(
            op_kind=METAL_CP_OP_KIND,
            opcode=MG_OP_HIER_SOFTMAX_REDUCE,
            wire_codec=spec.name,
            wire_mode=hs.wire_mode,
            bytes_per_elem=spec.bytes_per_elem,
            wire_compression_ratio=spec.compression_ratio,
            transport=hs.transport,
            shared_events=hs.shared_events,
            plan_digest=hs.plan_digest,
            ep_lowering=None,
            hier_softmax=hs,
        )
    ep = emit_metal_ep_rdma_ops(
        plan,
        concurrent_groups=concurrent_groups,
        topology=topology,
        ranks=ranks,
    )
    spec = get_metal_wire_codec_spec(ep.wire_codec)
    return MetalEpRdmaDescriptor(
        op_kind=METAL_EP_OP_KIND,
        opcode=MG_OP_EP_RDMA_DISPATCH,
        wire_codec=spec.name,
        wire_mode=_native_wire_mode_for_spec(spec),
        bytes_per_elem=spec.bytes_per_elem,
        wire_compression_ratio=spec.compression_ratio,
        transport=ep.transport,
        shared_events=ep.shared_events,
        plan_digest=ep.plan_digest,
        ep_lowering=ep,
        hier_softmax=None,
    )


def compute_bundle_digest(bundle: Mapping[str, Any]) -> str:
    """Compute canonical ``mesh_cluster_plan_bundle_v1`` SHA-256[:16] digest."""
    without_digest = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    raw = json.dumps(without_digest, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()[:16]


def _normalize_admitted_codecs(
    admitted_wire_codecs: Sequence[str] | set[str] | frozenset[str] | None,
) -> dict[str, str]:
    if admitted_wire_codecs is None:
        return dict(_CANONICAL_TO_WIRE_NAME)
    mapping: dict[str, str] = {}
    for entry in admitted_wire_codecs:
        if entry in _CANONICAL_TO_WIRE_NAME:
            mapping[entry] = _CANONICAL_TO_WIRE_NAME[entry]
        else:
            raise MetalEpRdmaError(
                f"Unknown wire codec {entry!r} in admitted_wire_codecs"
            )
    return mapping


def _check_runtime_wire_mode(
    normalized_wire: str, wire_mode: str | int
) -> None:
    if isinstance(wire_mode, bool):
        raise MetalEpRdmaError(f"Invalid boolean wire_mode={wire_mode!r}")
    allowed = _RUNTIME_WIRE_MODE_ALIASES.get(normalized_wire, frozenset())
    norm_val: str | int = (
        wire_mode.strip().lower() if isinstance(wire_mode, str) else int(wire_mode)
    )
    if norm_val not in allowed:
        raise MetalEpRdmaError(
            f"Bundle wire_codec={normalized_wire!r} mismatches runtime "
            f"wire_mode={wire_mode!r}"
        )


def verify_metal_bundle_attestation(
    bundle_or_path: Mapping[str, Any] | str | Path,
    *,
    expected_file_sha256: str | None = None,
    transport: str = METAL_EP_TRANSPORT,
    world_size: int | None = None,
    wire_mode: str | int | None = None,
    require_ep_backend: str | None = METAL_EP_BACKEND,
    admitted_wire_codecs: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed attestation of a ``mesh_cluster_plan_bundle_v1`` for Metal EP.

    Recomputes the canonical ``bundle_digest`` (and optional file SHA-256), and
    raises ``MetalEpRdmaError`` on any digest tampering, failed quality gate,
    non-``/mesh0`` transport fallback (e.g. TCP/Socket), unadmitted or
    mismatched wire codec, or world-size mismatch.
    """
    if isinstance(bundle_or_path, (str, Path)):
        bundle_path = Path(bundle_or_path)
        if not bundle_path.is_file():
            raise MetalEpRdmaError(
                f"ClusterPlan bundle file not found: {bundle_path}"
            )
        try:
            raw_bytes = bundle_path.read_bytes()
        except OSError as exc:
            raise MetalEpRdmaError(
                f"Failed to read ClusterPlan bundle {bundle_path}: {exc}"
            ) from exc
        if expected_file_sha256 is not None:
            full_hex = hashlib.sha256(raw_bytes).hexdigest()
            exp = str(expected_file_sha256).strip().lower()
            actual = full_hex[:16] if len(exp) == 16 else full_hex
            if len(exp) not in (16, 64) or actual != exp:
                raise MetalEpRdmaError(
                    f"ClusterPlan bundle file SHA-256 mismatch at {bundle_path}: "
                    f"actual={actual!r} != expected={exp!r}"
                )
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise MetalEpRdmaError(
                f"Malformed ClusterPlan JSON at {bundle_path}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise MetalEpRdmaError("ClusterPlan bundle root must be a JSON object")
        bundle = parsed
    elif isinstance(bundle_or_path, Mapping):
        if expected_file_sha256 is not None:
            raise MetalEpRdmaError(
                "expected_file_sha256 requires a bundle file path, got in-memory dict"
            )
        bundle = dict(bundle_or_path)
    else:
        raise MetalEpRdmaError(
            f"Unsupported bundle_or_path type: {type(bundle_or_path).__name__}"
        )

    missing = [k for k in _REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise MetalEpRdmaError(
            f"ClusterPlan bundle missing required keys: {missing}"
        )

    if bundle.get("bundle_version") != "mesh_cluster_plan_bundle_v1":
        raise MetalEpRdmaError(
            f"Unsupported bundle_version={bundle.get('bundle_version')!r}; "
            "expected 'mesh_cluster_plan_bundle_v1'"
        )

    recorded_digest = bundle.get("bundle_digest")
    computed_digest = compute_bundle_digest(bundle)
    if not isinstance(recorded_digest, str) or recorded_digest != computed_digest:
        raise MetalEpRdmaError(
            f"ClusterPlan bundle_digest mismatch (tampered bundle): "
            f"recorded={recorded_digest!r} != computed={computed_digest!r}"
        )

    quality = bundle.get("quality")
    if not isinstance(quality, Mapping) or quality.get("passes") is not True:
        raise MetalEpRdmaError(
            f"ClusterPlan bundle failed quality gate: quality={quality!r}"
        )

    mesh = bundle.get("mesh")
    if not isinstance(mesh, Mapping) or "world_size" not in mesh:
        raise MetalEpRdmaError(f"Malformed bundle mesh section: {mesh!r}")
    bundle_world = _validate_positive_int(mesh["world_size"], "mesh.world_size")
    if world_size is not None:
        rt_world = _validate_positive_int(world_size, "runtime world_size")
        if rt_world != bundle_world:
            raise MetalEpRdmaError(
                f"ClusterPlan mesh.world_size={bundle_world} mismatches "
                f"runtime world_size={rt_world}"
            )

    par = bundle.get("parallelism")
    if not isinstance(par, Mapping):
        raise MetalEpRdmaError(f"Malformed bundle parallelism section: {par!r}")
    ep_backend = par.get("ep_backend")
    ep_size = _validate_positive_int(par.get("ep_size"), "parallelism.ep_size")
    enable_ep = par.get("enable_expert_parallel")
    if not isinstance(enable_ep, bool):
        raise MetalEpRdmaError(
            f"parallelism.enable_expert_parallel must be bool, got {enable_ep!r}"
        )

    if require_ep_backend is not None and ep_backend != require_ep_backend:
        raise MetalEpRdmaError(
            f"ClusterPlan parallelism.ep_backend={ep_backend!r} != "
            f"required {require_ep_backend!r}"
        )

    if ep_backend == METAL_EP_BACKEND:
        if transport != METAL_EP_TRANSPORT:
            raise MetalEpRdmaError(
                f"ep_backend={METAL_EP_BACKEND!r} requires "
                f"transport={METAL_EP_TRANSPORT!r} RDMA; "
                f"refusing fallback to transport={transport!r}"
            )
        if not enable_ep or ep_size not in SUPPORTED_EP_SIZES:
            raise MetalEpRdmaError(
                f"ep_backend={METAL_EP_BACKEND!r} requires enable_expert_parallel=True "
                f"and ep_size in {SUPPORTED_EP_SIZES}, got "
                f"enable_expert_parallel={enable_ep}, ep_size={ep_size}"
            )
        if bundle_world < ep_size:
            raise MetalEpRdmaError(
                f"mesh.world_size={bundle_world} < parallelism.ep_size={ep_size}"
            )

    cp_size_raw = par.get("cp_size", 1)
    cp_size = _validate_positive_int(cp_size_raw, "parallelism.cp_size")
    if cp_size > 1 and transport != METAL_EP_TRANSPORT:
        raise MetalEpRdmaError(
            f"cp_size={cp_size} hier_softmax_reduce requires "
            f"transport={METAL_EP_TRANSPORT!r}; refusing {transport!r}"
        )

    codecs = bundle.get("codecs")
    if not isinstance(codecs, Mapping) or "wire_codec" not in codecs:
        raise MetalEpRdmaError(f"Malformed bundle codecs section: {codecs!r}")
    wire_codec = codecs.get("wire_codec")
    admitted_map = _normalize_admitted_codecs(admitted_wire_codecs)
    if not isinstance(wire_codec, str) or wire_codec not in admitted_map:
        raise MetalEpRdmaError(
            f"wire_codec={wire_codec!r} is not in admitted Metal RDMA codecs "
            f"{sorted(admitted_map.keys())}"
        )
    normalized_wire = admitted_map[wire_codec]
    if wire_mode is not None:
        _check_runtime_wire_mode(normalized_wire, wire_mode)

    return {
        "bundle_digest": recorded_digest,
        "plan_digest": bundle.get("plan_digest"),
        "model_id": bundle.get("model_id"),
        "label": bundle.get("label"),
        "world_size": bundle_world,
        "ep_size": ep_size,
        "cp_size": cp_size,
        "ep_backend": ep_backend,
        "transport": transport,
        "wire_codec": wire_codec,
        "normalized_wire_codec": normalized_wire,
        "quality_passes": True,
    }


def fwht64(x: torch.Tensor) -> torch.Tensor:
    """Apply exact orthonormal block-64 Walsh-Hadamard transform (H_64 / 8)."""
    if x.ndim < 1:
        raise MetalEpRdmaError("fwht64 requires at least 1 dimension")
    cols = int(x.shape[-1])
    if cols <= 0:
        raise MetalEpRdmaError(f"fwht64 requires positive last dim, got {cols}")
    k_pad = _align_up(cols, 64)
    xf = x.float()
    if k_pad != cols:
        xf = torch.nn.functional.pad(xf, (0, k_pad - cols))
    leading = xf.shape[:-1]
    n_blocks = k_pad // 64
    y = xf.reshape(*leading, n_blocks, 64)
    h = 1
    while h < 64:
        y = y.reshape(*leading, n_blocks, 64 // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*leading, n_blocks, 64)
        h *= 2
    return (y * (1.0 / 8.0)).reshape(*leading, k_pad)


def encode_wire_packet(x: torch.Tensor, wire_codec: str) -> torch.Tensor:
    """Encode ``[rows, cols]`` activations into a flat 1D ``uint8`` wire packet."""
    spec = get_metal_wire_codec_spec(wire_codec)
    if x.ndim != 2:
        raise MetalEpRdmaError(
            f"encode_wire_packet expects 2D tensor [rows, cols], got {tuple(x.shape)}"
        )
    rows, cols = int(x.shape[0]), int(x.shape[1])
    if cols <= 0:
        raise MetalEpRdmaError(f"cols must be positive, got {cols}")
    if rows == 0:
        return torch.empty((0,), dtype=torch.uint8, device=x.device)

    if spec.name == "bf16":
        return x.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(-1)

    if spec.name == "nvfp4_wire_v1":
        k_pad = _align_up(cols, 16)
        xf = x.float()
        if k_pad != cols:
            xf = torch.nn.functional.pad(xf, (0, k_pad - cols))
        n_sb = k_pad // 16
        blocks = xf.reshape(rows, n_sb, 16)
        sb_amax = blocks.abs().amax(dim=-1)
        sf_e4m3 = (sb_amax * (1.0 / 6.0)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
        sf_u8 = sf_e4m3.view(torch.uint8).unsqueeze(-1)
        sf_val = sf_e4m3.float()
        inv_q = torch.where(
            sf_val > 0.0, 1.0 / sf_val.clamp_min(1e-38), torch.zeros_like(sf_val)
        ).unsqueeze(-1)
        q_in = blocks * inv_q
        av = q_in.abs()
        sign = (q_in < 0).to(torch.uint8) << 3
        mag = (
            (av > 0.25).to(torch.uint8)
            + (av >= 0.75).to(torch.uint8)
            + (av > 1.25).to(torch.uint8)
            + (av >= 1.75).to(torch.uint8)
            + (av > 2.5).to(torch.uint8)
            + (av >= 3.5).to(torch.uint8)
            + (av > 5.0).to(torch.uint8)
        )
        nib = (sign | mag).reshape(rows, n_sb, 8, 2)
        data_u8 = nib[..., 0] | (nib[..., 1] << 4)
        return torch.cat((data_u8, sf_u8), dim=-1).contiguous().reshape(-1)

    rot = fwht64(x)
    n_blocks = rot.shape[-1] // 64
    blocks = rot.reshape(rows, n_blocks, 64)
    amax = blocks.abs().amax(dim=-1, keepdim=True)

    if spec.name == "had_int8":
        scales = (amax / 127.0).to(torch.float32)
        safe_scales = scales.clamp_min(1e-12)
        q = torch.round(blocks / safe_scales).clamp(-127, 127).to(torch.int8)
        return (
            torch.cat((q.view(torch.uint8), scales.view(torch.uint8)), dim=-1)
            .contiguous()
            .reshape(-1)
        )

    # had_int6_pk: 6 bits/elem (levels [-31, 31]) + fp16 scale + 2B align trailer = 52B
    scales_f16 = (amax / 31.0).clamp_max(65504.0).to(torch.float16)
    safe_scales = scales_f16.float().clamp_min(1e-12)
    q = torch.round(blocks / safe_scales).clamp(-31, 31).to(torch.int32)
    u = (q + 31).reshape(rows, n_blocks, 16, 4)
    b0 = (u[..., 0] | ((u[..., 1] & 0x03) << 6)).to(torch.uint8)
    b1 = (((u[..., 1] >> 2) & 0x0F) | ((u[..., 2] & 0x0F) << 4)).to(torch.uint8)
    b2 = (((u[..., 2] >> 4) & 0x03) | (u[..., 3] << 2)).to(torch.uint8)
    q_pk = torch.stack((b0, b1, b2), dim=-1).reshape(rows, n_blocks, 48)
    s_u8 = scales_f16.view(torch.uint8)
    pad = torch.zeros((rows, n_blocks, 2), dtype=torch.uint8, device=x.device)
    return torch.cat((q_pk, s_u8, pad), dim=-1).contiguous().reshape(-1)


def decode_wire_packet(
    packet: torch.Tensor,
    wire_codec: str,
    rows: int,
    cols: int,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode a flat 1D ``uint8`` wire packet back into ``[rows, cols]``."""
    spec = get_metal_wire_codec_spec(wire_codec)
    if rows < 0 or cols <= 0:
        raise MetalEpRdmaError(
            f"Invalid decode shape rows={rows}, cols={cols}"
        )
    if rows == 0:
        return torch.empty((0, cols), dtype=out_dtype, device=packet.device)

    if spec.name == "bf16":
        need = rows * cols * 2
        if int(packet.numel()) < need:
            raise MetalEpRdmaError(
                f"Truncated bf16 wire packet: {int(packet.numel())} < {need}"
            )
        return (
            packet[:need]
            .contiguous()
            .view(torch.bfloat16)
            .reshape(rows, cols)
            .to(out_dtype)
        )

    if spec.name == "nvfp4_wire_v1":
        k_pad = _align_up(cols, 16)
        n_sb = k_pad // 16
        need = rows * n_sb * 9
        if int(packet.numel()) < need:
            raise MetalEpRdmaError(
                f"Truncated nvfp4_wire_v1 wire packet: {int(packet.numel())} < {need}"
            )
        blk = packet[:need].contiguous().reshape(rows, n_sb, 9)
        data = blk[..., :8]
        sf_f = blk[..., 8:9].contiguous().view(torch.float8_e4m3fn).float()
        sf_f = torch.where(torch.isnan(sf_f), torch.zeros_like(sf_f), sf_f)
        lut = torch.tensor(
            _NVFP4_E2M1_LUT, device=packet.device, dtype=torch.float32
        )
        lo = lut[(data & 0x0F).long()]
        hi = lut[((data >> 4) & 0x0F).long()]
        vals = torch.stack((lo, hi), dim=-1).reshape(rows, n_sb, 16) * sf_f
        return vals.reshape(rows, k_pad)[..., :cols].to(out_dtype)

    k_pad = _align_up(cols, 64)
    n_blocks = k_pad // 64
    need = rows * n_blocks * spec.block_bytes
    if int(packet.numel()) < need:
        raise MetalEpRdmaError(
            f"Truncated {spec.name} wire packet: {int(packet.numel())} < {need}"
        )
    blk = packet[:need].contiguous().reshape(rows, n_blocks, spec.block_bytes)

    if spec.name == "had_int8":
        q = blk[..., :64].contiguous().view(torch.int8).float()
        scales = blk[..., 64:68].contiguous().view(torch.float32)
        rot_hat = q * scales
    else:
        g = blk[..., :48].reshape(rows, n_blocks, 16, 3).to(torch.int32)
        v0 = g[..., 0] & 0x3F
        v1 = ((g[..., 0] >> 6) & 0x03) | ((g[..., 1] & 0x0F) << 2)
        v2 = ((g[..., 1] >> 4) & 0x0F) | ((g[..., 2] & 0x03) << 4)
        v3 = (g[..., 2] >> 2) & 0x3F
        q = torch.stack((v0, v1, v2, v3), dim=-1).reshape(rows, n_blocks, 64) - 31
        scales = blk[..., 48:50].contiguous().view(torch.float16).float()
        rot_hat = q.float() * scales

    x_hat = fwht64(rot_hat.reshape(rows, k_pad))[..., :cols]
    return x_hat.to(out_dtype)


def compute_snr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    """Compute signal-to-noise ratio in dB between ``ref`` and ``approx``."""
    rf = ref.float()
    af = approx.float()
    sig_pow = float(rf.pow(2).sum().item())
    err_pow = float((rf - af).pow(2).sum().item())
    if err_pow == 0.0:
        return math.inf
    if sig_pow == 0.0:
        return -math.inf
    return 10.0 * math.log10(sig_pow / err_pow)


@dataclass(frozen=True)
class WireByteAccounting:
    """Exact wire byte & compression ratio accounting for simulated EP transfers."""

    wire_bytes_sent: int
    bf16_baseline_bytes: int
    meta_bytes_sent: int

    @property
    def compression_ratio(self) -> float:
        if self.wire_bytes_sent <= 0:
            return 1.0
        return float(self.bf16_baseline_bytes) / float(self.wire_bytes_sent)


@dataclass(frozen=True)
class MetalRdmaEpLayerResult:
    """Per-layer execution result from ``MetalRdmaEpSimulator``."""

    layer_idx: int
    slot: int
    outputs_per_rank: tuple[torch.Tensor, ...]
    dispatched_per_rank: tuple[torch.Tensor, ...]
    reference_per_rank: tuple[torch.Tensor, ...]
    accounting: WireByteAccounting
    snr_db: float


def _build_default_expert_maps(
    ep_size: int, num_experts: int
) -> tuple[torch.Tensor, ...]:
    if num_experts < ep_size or (num_experts % ep_size) != 0:
        raise MetalEpRdmaError(
            f"num_experts={num_experts} must be a positive multiple of "
            f"ep_size={ep_size}"
        )
    per_rank = num_experts // ep_size
    maps: list[torch.Tensor] = []
    for r in range(ep_size):
        m = torch.full((num_experts,), -1, dtype=torch.int32)
        start = r * per_rank
        m[start : start + per_rank] = torch.arange(per_rank, dtype=torch.int32)
        maps.append(m)
    return tuple(maps)


def _validate_expert_maps(
    ep_size: int, expert_maps: Sequence[torch.Tensor]
) -> tuple[tuple[torch.Tensor, ...], int]:
    if len(expert_maps) != ep_size:
        raise MetalEpRdmaError(
            f"Expected {ep_size} expert_map tensors, got {len(expert_maps)}"
        )
    num_experts = int(expert_maps[0].numel())
    if num_experts <= 0:
        raise MetalEpRdmaError("expert_map must be non-empty")
    owners = [-1] * num_experts
    out: list[torch.Tensor] = []
    for r, emap in enumerate(expert_maps):
        flat = emap.to(torch.int32).reshape(-1).cpu()
        if int(flat.numel()) != num_experts:
            raise MetalEpRdmaError(
                f"Rank {r} expert_map length {int(flat.numel())} != {num_experts}"
            )
        for eid in range(num_experts):
            val = int(flat[eid].item())
            if val >= 0:
                if owners[eid] != -1:
                    raise MetalEpRdmaError(
                        f"Expert {eid} owned by multiple ranks: "
                        f"{owners[eid]} and {r}"
                    )
                owners[eid] = r
        out.append(flat)
    unowned = [eid for eid, owner in enumerate(owners) if owner == -1]
    if unowned:
        raise MetalEpRdmaError(
            f"Experts {unowned} have no owner in expert_maps"
        )
    return tuple(out), num_experts


class MetalRdmaEpSimulator:
    """Multi-rank (EP=2 / EP=4) FWHT-64 + 2-slot ping-pong /mesh0 RDMA simulator."""

    def __init__(
        self,
        ep_size: int = 2,
        wire_codec: str = "bf16",
        *,
        max_tokens: int = 256,
        hidden_dim: int = 256,
        topk: int = 2,
        num_experts: int = 8,
        expert_maps: Sequence[torch.Tensor] | None = None,
        seed: int = 42,
    ) -> None:
        self.spec = _validate_metal_ep_options(
            ep_size=ep_size,
            wire_codec=wire_codec,
            max_tokens=max_tokens,
            hidden_dim=hidden_dim,
            topk=topk,
        )
        self.ep_size = int(ep_size)
        self.wire_codec = self.spec.name
        self.max_tokens = int(max_tokens)
        self.hidden_dim = int(hidden_dim)
        self.topk = int(topk)
        self.seed = int(seed)

        if expert_maps is None:
            self.expert_maps = _build_default_expert_maps(
                self.ep_size, int(num_experts)
            )
            self.num_experts = int(num_experts)
        else:
            self.expert_maps, self.num_experts = _validate_expert_maps(
                self.ep_size, expert_maps
            )

        self._layout = _compute_metal_arena_layout(
            max_tokens=self.max_tokens,
            hidden_dim=self.hidden_dim,
            topk=self.topk,
            ep_size=self.ep_size,
            spec=self.spec,
        )
        self.dispatch_slot_bytes = self._layout.dispatch_slot_bytes
        self.combine_slot_bytes = self._layout.combine_slot_bytes
        self.total_arena_bytes = self._layout.total_bytes

        # Per-rank 16 KiB-aligned P2P_VISIBLE arenas with 2 ping-pong slots.
        self.arenas: tuple[torch.Tensor, ...] = tuple(
            torch.zeros((self.total_arena_bytes,), dtype=torch.uint8)
            for _ in range(self.ep_size)
        )
        self._dispatch_slots: tuple[tuple[torch.Tensor, torch.Tensor], ...] = tuple(
            (
                arena[
                    self._layout.dispatch_offset : self._layout.dispatch_offset
                    + self.dispatch_slot_bytes
                ],
                arena[
                    self._layout.dispatch_offset
                    + self.dispatch_slot_bytes : self._layout.dispatch_offset
                    + self._layout.dispatch_bytes
                ],
            )
            for arena in self.arenas
        )
        self._combine_slots: tuple[tuple[torch.Tensor, torch.Tensor], ...] = tuple(
            (
                arena[
                    self._layout.combine_offset : self._layout.combine_offset
                    + self.combine_slot_bytes
                ],
                arena[
                    self._layout.combine_offset
                    + self.combine_slot_bytes : self._layout.combine_offset
                    + self._layout.combine_bytes
                ],
            )
            for arena in self.arenas
        )

        # Monotonic MTLSharedEvent / /mesh0 doorbell counters per rank.
        self._cond = threading.Condition()
        self._dispatch_ready = [0] * self.ep_size
        self._dispatch_consumed = [0] * self.ep_size
        self._combine_ready = [0] * self.ep_size
        self._combine_consumed = [0] * self.ep_size
        self._trace_lock = threading.Lock()
        self.ping_pong_trace: list[tuple[int, int, int, str]] = []

        # Deterministic per-expert projection bank (bf16-safe O(1) variance).
        gen = torch.Generator().manual_seed(self.seed)
        scale = 1.0 / math.sqrt(float(self.hidden_dim))
        self._expert_weights = torch.randn(
            (self.num_experts, self.hidden_dim, self.hidden_dim),
            dtype=torch.float32,
            generator=gen,
        ) * scale

    def _default_expert_fn(
        self, tokens: torch.Tensor, global_expert_id: int
    ) -> torch.Tensor:
        w = self._expert_weights[global_expert_id].to(torch.float32)
        return (tokens.float() @ w.t()).to(torch.bfloat16)

    def _record_trace(
        self, layer_idx: int, slot: int, rank: int, event: str
    ) -> None:
        with self._trace_lock:
            self.ping_pong_trace.append((layer_idx, slot, rank, event))

    def _wait_epoch(
        self, epochs: list[int], target: int, rank: int, label: str
    ) -> None:
        if target <= 0:
            return
        with self._cond:
            ok = self._cond.wait_for(
                lambda: all(e >= target for e in epochs),
                timeout=_SIM_WAIT_TIMEOUT_S,
            )
            if not ok:
                raise TimeoutError(
                    f"Rank {rank} timed out waiting on {label}>={target}: {epochs}"
                )

    def _signal_epoch(self, epochs: list[int], rank: int, value: int) -> None:
        with self._cond:
            epochs[rank] = value
            self._cond.notify_all()

    def _local_moe(
        self,
        rank: int,
        x_all: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_fn: Callable[[torch.Tensor, int], torch.Tensor],
    ) -> torch.Tensor:
        total_m = int(x_all.shape[0])
        emap = self.expert_maps[rank]
        acc = torch.zeros(
            (total_m, self.hidden_dim), dtype=torch.float32, device=x_all.device
        )
        if total_m == 0:
            return acc.to(torch.bfloat16)

        ids_i64 = topk_ids.to(torch.int64)
        w_f32 = topk_weights.to(torch.float32)
        for eid in range(self.num_experts):
            if int(emap[eid].item()) < 0:
                continue
            mask = ids_i64 == eid
            if not bool(mask.any().item()):
                continue
            tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
            y_e = expert_fn(x_all[tok_idx], eid).float()
            y_w = y_e * w_f32[tok_idx, slot_idx].unsqueeze(-1)
            acc.index_add_(0, tok_idx, y_w)
        return acc.to(torch.bfloat16)

    def _run_rank_layer(
        self,
        *,
        rank: int,
        layer_idx: int,
        epoch: int,
        x_local: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        sizes: list[int],
        expert_fn: Callable[[torch.Tensor, int], torch.Tensor],
        rank_delay_s: float,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
        slot = (epoch - 1) & 1
        total_m = sum(sizes)
        row_wire_bytes = _wire_row_bytes(self.hidden_dim, self.spec)
        act_slot_bytes = total_m * row_wire_bytes
        w_slot_bytes = total_m * self.topk * 4
        i_slot_bytes = total_m * self.topk * 8

        w_off = _align_up(act_slot_bytes, 64)
        i_off = _align_up(w_off + w_slot_bytes, 64)
        need_dispatch = i_off + i_slot_bytes
        if need_dispatch > self.dispatch_slot_bytes:
            raise MetalEpRdmaError(
                f"Dispatch slot {need_dispatch} B > "
                f"capacity {self.dispatch_slot_bytes} B"
            )

        offsets = [0]
        for sz in sizes[:-1]:
            offsets.append(offsets[-1] + sz)
        my_off = offsets[rank]
        m_local = sizes[rank]

        # 1. Wait until slot = (L & 1) has retired from layer (L - 2) before push!
        self._wait_epoch(
            self._dispatch_consumed, max(0, epoch - 2), rank, "dispatch_consumed"
        )
        if rank_delay_s > 0.0:
            time.sleep(rank_delay_s)

        # 2. dispatch_push(L): encode and RDMA-write into all peers' slot = L & 1.
        self._record_trace(layer_idx, slot, rank, "dispatch_push")
        pkt_act = encode_wire_packet(x_local, self.wire_codec)
        w_u8 = topk_weights.to(torch.float32).contiguous().view(torch.uint8).reshape(-1)
        i_u8 = topk_ids.to(torch.int64).contiguous().view(torch.uint8).reshape(-1)

        wire_bytes_sent = 0
        bf16_baseline_bytes = 0
        meta_bytes_sent = 0
        act_byte_off = my_off * row_wire_bytes
        w_byte_off = w_off + my_off * self.topk * 4
        i_byte_off = i_off + my_off * self.topk * 8

        for dst in range(self.ep_size):
            dst_buf = self._dispatch_slots[dst][slot]
            if m_local > 0:
                dst_buf[act_byte_off : act_byte_off + int(pkt_act.numel())].copy_(
                    pkt_act
                )
                dst_buf[w_byte_off : w_byte_off + int(w_u8.numel())].copy_(w_u8)
                dst_buf[i_byte_off : i_byte_off + int(i_u8.numel())].copy_(i_u8)
            if dst != rank:
                wire_bytes_sent += int(pkt_act.numel())
                bf16_baseline_bytes += m_local * self.hidden_dim * 2
                meta_bytes_sent += int(w_u8.numel()) + int(i_u8.numel())

        self._signal_epoch(self._dispatch_ready, rank, epoch)

        # 3. dispatch_wait(L): await all peers, decode gathered payload, mark consumed.
        self._wait_epoch(self._dispatch_ready, epoch, rank, "dispatch_ready")
        self._record_trace(layer_idx, slot, rank, "dispatch_wait")
        local_disp = self._dispatch_slots[rank][slot]
        disp_chunks: list[torch.Tensor] = []
        for src in range(self.ep_size):
            m_src = sizes[src]
            s_off = offsets[src] * row_wire_bytes
            s_len = m_src * row_wire_bytes
            disp_chunks.append(
                decode_wire_packet(
                    local_disp[s_off : s_off + s_len],
                    self.wire_codec,
                    m_src,
                    self.hidden_dim,
                    out_dtype=torch.bfloat16,
                )
            )
        dispatched_x = torch.cat(disp_chunks, dim=0)
        dispatched_w = (
            local_disp[w_off : w_off + w_slot_bytes]
            .contiguous()
            .view(torch.float32)
            .reshape(total_m, self.topk)
        )
        dispatched_i = (
            local_disp[i_off : i_off + i_slot_bytes]
            .contiguous()
            .view(torch.int64)
            .reshape(total_m, self.topk)
        )
        self._signal_epoch(self._dispatch_consumed, rank, epoch)

        # 4. MoE(L): local expert execution masked by expert_map.
        self._record_trace(layer_idx, slot, rank, "moe")
        partial_out = self._local_moe(
            rank, dispatched_x, dispatched_w, dispatched_i, expert_fn
        )

        # 5. Wait until combine slot = (L & 1) retired from layer (L - 2), then push.
        self._wait_epoch(
            self._combine_consumed, max(0, epoch - 2), rank, "combine_consumed"
        )
        per_peer_cap = self.combine_slot_bytes // max(1, self.ep_size - 1)
        local_self_slice = partial_out[my_off : my_off + m_local]

        for dst in range(self.ep_size):
            if dst == rank:
                continue
            m_dst = sizes[dst]
            d_off = offsets[dst]
            slice_dst = partial_out[d_off : d_off + m_dst]
            pkt_c = encode_wire_packet(slice_dst, self.wire_codec)
            need_c = int(pkt_c.numel())
            if need_c > per_peer_cap:
                raise MetalEpRdmaError(
                    f"Combine slice {need_c} B > per-peer slot {per_peer_cap} B"
                )
            sender_slot = rank if rank < dst else rank - 1
            win_off = sender_slot * per_peer_cap
            if need_c > 0:
                self._combine_slots[dst][slot][win_off : win_off + need_c].copy_(
                    pkt_c
                )
            wire_bytes_sent += need_c
            bf16_baseline_bytes += m_dst * self.hidden_dim * 2

        self._signal_epoch(self._combine_ready, rank, epoch)

        # 6. combine_wait(L): await peers and sum in canonical rank order (0..P-1).
        self._wait_epoch(self._combine_ready, epoch, rank, "combine_ready")
        self._record_trace(layer_idx, slot, rank, "combine_wait")
        local_comb = self._combine_slots[rank][slot]
        acc = torch.zeros(
            (m_local, self.hidden_dim), dtype=torch.float32, device=x_local.device
        )
        for src in range(self.ep_size):
            if src == rank:
                term = local_self_slice
            else:
                sender_slot = src if src < rank else src - 1
                win_off = sender_slot * per_peer_cap
                need_c = m_local * row_wire_bytes
                term = decode_wire_packet(
                    local_comb[win_off : win_off + need_c],
                    self.wire_codec,
                    m_local,
                    self.hidden_dim,
                    out_dtype=torch.bfloat16,
                )
            acc = acc + term.float()
        combined_out = acc.to(torch.bfloat16)
        self._signal_epoch(self._combine_consumed, rank, epoch)
        return (
            combined_out,
            dispatched_x,
            wire_bytes_sent,
            bf16_baseline_bytes,
            meta_bytes_sent,
        )

    def _canonical_reference_layer(
        self,
        *,
        x_per_rank: Sequence[torch.Tensor],
        w_per_rank: Sequence[torch.Tensor],
        i_per_rank: Sequence[torch.Tensor],
        sizes: list[int],
        expert_fn: Callable[[torch.Tensor, int], torch.Tensor],
    ) -> tuple[torch.Tensor, ...]:
        x_all = torch.cat([t.to(torch.bfloat16) for t in x_per_rank], dim=0)
        w_all = torch.cat([t.to(torch.float32) for t in w_per_rank], dim=0)
        i_all = torch.cat([t.to(torch.int64) for t in i_per_rank], dim=0)
        total_m = int(x_all.shape[0])
        acc = torch.zeros((total_m, self.hidden_dim), dtype=torch.float32)
        for r in range(self.ep_size):
            partial = self._local_moe(r, x_all, w_all, i_all, expert_fn)
            acc = acc + partial.float()
        full_out = acc.to(torch.bfloat16)
        outs: list[torch.Tensor] = []
        off = 0
        for sz in sizes:
            outs.append(full_out[off : off + sz])
            off += sz
        return tuple(outs)

    def run_layers(
        self,
        x_per_rank: Sequence[torch.Tensor],
        topk_weights_per_rank: Sequence[torch.Tensor],
        topk_ids_per_rank: Sequence[torch.Tensor],
        *,
        num_layers: int = 4,
        expert_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        residual: bool = True,
        per_rank_delay_s: Sequence[float] | None = None,
    ) -> tuple[MetalRdmaEpLayerResult, ...]:
        """Run ``num_layers`` consecutive EP layers concurrently across all ranks."""
        if len(x_per_rank) != self.ep_size:
            raise MetalEpRdmaError(
                f"Expected {self.ep_size} input tensors, got {len(x_per_rank)}"
            )
        if len(topk_weights_per_rank) != self.ep_size or (
            len(topk_ids_per_rank) != self.ep_size
        ):
            raise MetalEpRdmaError("topk_weights/topk_ids rank count mismatch")
        if num_layers <= 0:
            raise MetalEpRdmaError(f"num_layers must be > 0, got {num_layers}")

        sizes = [int(t.shape[0]) for t in x_per_rank]
        if any(s < 0 for s in sizes):
            raise MetalEpRdmaError(f"Negative rank token count in {sizes!r}")
        total_m = sum(sizes)
        if total_m > self.max_tokens:
            raise MetalEpRdmaError(
                f"M_total={total_m} exceeds max_tokens={self.max_tokens}"
            )
        for r in range(self.ep_size):
            if tuple(x_per_rank[r].shape) != (sizes[r], self.hidden_dim):
                raise MetalEpRdmaError(
                    f"Rank {r} x shape {tuple(x_per_rank[r].shape)} != "
                    f"({sizes[r]}, {self.hidden_dim})"
                )
            if tuple(topk_weights_per_rank[r].shape) != (sizes[r], self.topk):
                raise MetalEpRdmaError(
                    f"Rank {r} topk_weights shape "
                    f"{tuple(topk_weights_per_rank[r].shape)} != "
                    f"({sizes[r]}, {self.topk})"
                )
            if tuple(topk_ids_per_rank[r].shape) != (sizes[r], self.topk):
                raise MetalEpRdmaError(
                    f"Rank {r} topk_ids shape "
                    f"{tuple(topk_ids_per_rank[r].shape)} != "
                    f"({sizes[r]}, {self.topk})"
                )
            if sizes[r] > 0:
                min_id = int(topk_ids_per_rank[r].min().item())
                max_id = int(topk_ids_per_rank[r].max().item())
                if min_id < 0 or max_id >= self.num_experts:
                    raise MetalEpRdmaError(
                        f"Rank {r} expert id out of range [0, {self.num_experts})"
                    )

        delays = (
            list(per_rank_delay_s)
            if per_rank_delay_s is not None
            else [0.0] * self.ep_size
        )
        eff_fn = expert_fn or self._default_expert_fn

        cur_x = [t.to(torch.bfloat16).contiguous() for t in x_per_rank]
        ref_x = [t.clone() for t in cur_x]

        base_epoch = max(self._combine_consumed)
        results: list[MetalRdmaEpLayerResult] = []

        def _rank_worker(
            r: int,
        ) -> list[tuple[torch.Tensor, torch.Tensor, int, int, int]]:
            per_layer_out: list[tuple[torch.Tensor, torch.Tensor, int, int, int]] = []
            x_cur_r = cur_x[r]
            w_r = topk_weights_per_rank[r]
            i_r = topk_ids_per_rank[r]
            for l_idx in range(num_layers):
                ep = base_epoch + l_idx + 1
                comb_r, disp_r, wb, bb, mb = self._run_rank_layer(
                    rank=r,
                    layer_idx=l_idx,
                    epoch=ep,
                    x_local=x_cur_r,
                    topk_weights=w_r,
                    topk_ids=i_r,
                    sizes=sizes,
                    expert_fn=eff_fn,
                    rank_delay_s=delays[r] if (l_idx % 2 == 0) else 0.0,
                )
                out_r = (
                    (x_cur_r.float() + comb_r.float()).to(torch.bfloat16)
                    if residual
                    else comb_r
                )
                per_layer_out.append((out_r, disp_r, wb, bb, mb))
                x_cur_r = out_r
            return per_layer_out

        with ThreadPoolExecutor(max_workers=self.ep_size) as pool:
            futs = [pool.submit(_rank_worker, r) for r in range(self.ep_size)]
            rank_outputs = [f.result() for f in futs]

        for l_idx in range(num_layers):
            ref_comb = self._canonical_reference_layer(
                x_per_rank=ref_x,
                w_per_rank=topk_weights_per_rank,
                i_per_rank=topk_ids_per_rank,
                sizes=sizes,
                expert_fn=eff_fn,
            )
            ref_outs = tuple(
                (rx.float() + rc.float()).to(torch.bfloat16)
                if residual
                else rc
                for rx, rc in zip(ref_x, ref_comb)
            )
            outs_r = tuple(rank_outputs[r][l_idx][0] for r in range(self.ep_size))
            disps_r = tuple(rank_outputs[r][l_idx][1] for r in range(self.ep_size))
            wb_tot = sum(rank_outputs[r][l_idx][2] for r in range(self.ep_size))
            bb_tot = sum(rank_outputs[r][l_idx][3] for r in range(self.ep_size))
            mb_tot = sum(rank_outputs[r][l_idx][4] for r in range(self.ep_size))
            snr = compute_snr_db(
                torch.cat(ref_outs, dim=0),
                torch.cat(outs_r, dim=0),
            )
            results.append(
                MetalRdmaEpLayerResult(
                    layer_idx=l_idx,
                    slot=(base_epoch + l_idx) & 1,
                    outputs_per_rank=outs_r,
                    dispatched_per_rank=disps_r,
                    reference_per_rank=ref_outs,
                    accounting=WireByteAccounting(
                        wire_bytes_sent=wb_tot,
                        bf16_baseline_bytes=bb_tot,
                        meta_bytes_sent=mb_tot,
                    ),
                    snr_db=snr,
                )
            )
            ref_x = list(ref_outs)

        return tuple(results)


@dataclass(frozen=True)
class MetalTileVcSlot:
    """Per-VC Metal 4 /mesh0 RDMA descriptor lowered from ``TileTransferEdge``."""

    edge_id: str
    vc_id: int
    ring_slots: int
    src_node: int
    dst_node: int
    wire_codec: str
    wire_bytes: int
    monoid_kind: str
    src_index_mode: str
    dst_index_mode: str
    sync_mode: str
    mtl_event_channel: int


@dataclass(frozen=True)
class MetalTileTransferSchedule:
    """Concurrent multi-VC ``TileTransferEdge`` schedule bound to ``/mesh0`` TB5 RDMA."""

    transport: str
    world_size: int
    slots: tuple[MetalTileVcSlot, ...]
    max_concurrent_vcs: int
    est_makespan_us: float
    est_exposed_comm_us: float
    verified_deadlock_free: bool


def schedule_metal_tile_transfers(
    edges: Sequence[Any],
    *,
    world_size: int = 2,
    link: Any | None = None,
    ring_slots: int = 2,
) -> MetalTileTransferSchedule:
    """Lower concurrent ``TileTransferEdge``s to isolated ``/mesh0`` TB5 RDMA VCs.

    Invokes ``pass_schedule_concurrent_tile_transfers`` + ``verify_concurrent_tile_transfers``
    from ``tile_monoid_ir`` so heterogeneous collectives (e.g. EP Dispatch + CP Softmax +
    TP AllReduce + SSM Affine Scan) share Thunderbolt 5 ``/mesh0`` without VC aliasing.
    """
    from .tile_monoid_ir import (
        TB5_MESH0_RDMA_LINK,
        pass_schedule_concurrent_tile_transfers,
        verify_concurrent_tile_transfers,
    )

    eff_link = TB5_MESH0_RDMA_LINK if link is None else link
    sched = pass_schedule_concurrent_tile_transfers(
        tuple(edges), eff_link, ring_slots=int(ring_slots)
    )
    verify_concurrent_tile_transfers(sched)
    vc_map = dict(sched.vc_assignments)

    slots: list[MetalTileVcSlot] = []
    used_vcs: set[int] = set()
    for e in edges:
        vc = vc_map[e.edge_id]
        vc_id = int(vc.vc_id)
        used_vcs.add(vc_id)
        slots.append(
            MetalTileVcSlot(
                edge_id=e.edge_id,
                vc_id=vc_id,
                ring_slots=int(vc.ring_slots),
                src_node=int(e.src.node_id),
                dst_node=int(e.dst.node_id),
                wire_codec=str(e.wire_codec.name),
                wire_bytes=int(e.wire_bytes),
                monoid_kind=str(e.monoid_kind),
                src_index_mode=str(e.src_index_map.kind.value),
                dst_index_mode=str(e.dst_index_map.kind.value),
                sync_mode=_SYNC_MODE,
                mtl_event_channel=vc_id,
            )
        )
    return MetalTileTransferSchedule(
        transport=METAL_EP_TRANSPORT,
        world_size=int(world_size),
        slots=tuple(slots),
        max_concurrent_vcs=len(used_vcs),
        est_makespan_us=float(sched.est_makespan_us),
        est_exposed_comm_us=float(sched.est_exposed_comm_us),
        verified_deadlock_free=True,
    )


class MgTilePublishDesc(ctypes.Structure):
    """Exact ctypes mirror of ``MgTilePublishDesc`` in ``rdma/mesh-tile-transfer.h``."""

    _fields_ = [
        ("src", ctypes.c_void_p),
        ("peer_wire", ctypes.c_void_p),
        ("aux_src", ctypes.c_void_p),
        ("aux_peer", ctypes.c_void_p),
        ("row_indices", ctypes.c_void_p),
        ("num_rows", ctypes.c_uint32),
        ("row_elems", ctypes.c_uint32),
        ("wire_codec", ctypes.c_uint32),
        ("index_mode", ctypes.c_uint32),
        ("vc_id", ctypes.c_uint32),
        ("ring_slot", ctypes.c_uint32),
        ("seq_val", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class MgTileAwaitFoldDesc(ctypes.Structure):
    """Exact ctypes mirror of ``MgTileAwaitFoldDesc`` in ``rdma/mesh-tile-transfer.h``."""

    _fields_ = [
        ("out", ctypes.c_void_p),
        ("local_src", ctypes.c_void_p),
        ("peer_wire", ctypes.c_void_p),
        ("local_aux", ctypes.c_void_p),
        ("peer_aux", ctypes.c_void_p),
        ("out_aux", ctypes.c_void_p),
        ("row_indices", ctypes.c_void_p),
        ("num_rows", ctypes.c_uint32),
        ("row_elems", ctypes.c_uint32),
        ("wire_codec", ctypes.c_uint32),
        ("index_mode", ctypes.c_uint32),
        ("monoid_op", ctypes.c_uint32),
        ("vc_id", ctypes.c_uint32),
        ("ring_slot", ctypes.c_uint32),
        ("seq_val", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


MG_TILE_CODEC_BF16, MG_TILE_CODEC_HAD8, MG_TILE_CODEC_HAD6_PK = 1, 2, 3
MG_TILE_IDX_CONTIG, MG_TILE_IDX_GATHER, MG_TILE_IDX_SCATTER = 0, 1, 2
MG_TILE_MONOID_OVERWRITE = 0
MG_TILE_MONOID_C0_ADD = 1
MG_TILE_MONOID_C1_ONLINE_SOFTMAX = 2
MG_TILE_MONOID_C2_AFFINE_SCAN = 3
MG_TILE_MONOID_C0_MAX = 4
MG_TILE_MONOID_C0_MIN = 5
MG_TILE_MONOID_C1_WELFORD = 6
MG_TILE_MONOID_C1_ONLINE_LSE = 7

MG_TILE_FLAG_LSE_BASE_E = 1 << 0
MG_TILE_FLAG_SKIP_FWHT = 1 << 1
MG_TILE_FLAG_C2_LOCAL_LEFT = 1 << 2
MG_TILE_FLAG_C2_DIAG_GAIN = 1 << 3
MG_TILE_FLAG_AUX_WELFORD3 = 1 << 4
MG_TILE_FLAG_SPIN_WAIT = 1 << 16

_METAL_TILE_CODEC_MAP: dict[str | int, int] = {
    "bf16": MG_TILE_CODEC_BF16,
    "had_int8": MG_TILE_CODEC_HAD8,
    "had_int8_wire_v1": MG_TILE_CODEC_HAD8,
    "had_int6_pk": MG_TILE_CODEC_HAD6_PK,
    "had_int6_wire_v1": MG_TILE_CODEC_HAD6_PK,
    MG_TILE_CODEC_BF16: MG_TILE_CODEC_BF16,
    MG_TILE_CODEC_HAD8: MG_TILE_CODEC_HAD8,
    MG_TILE_CODEC_HAD6_PK: MG_TILE_CODEC_HAD6_PK,
}


def _resolve_metal_tile_codec(wire_codec: str | int) -> int:
    if wire_codec not in _METAL_TILE_CODEC_MAP:
        raise MetalEpRdmaPlanError(f"Unsupported Metal tile wire_codec={wire_codec!r}")
    return _METAL_TILE_CODEC_MAP[wire_codec]


def metal_tile_wire_bytes(num_rows: int, row_elems: int, wire_codec: str | int) -> int:
    """Return encoded wire buffer byte size for Metal tile publish/fold."""
    codec_id = _resolve_metal_tile_codec(wire_codec)
    if codec_id == MG_TILE_CODEC_BF16:
        return int(num_rows) * int(row_elems) * 2
    n_blks = int(num_rows) * ((int(row_elems) + 63) // 64)
    return n_blks * (68 if codec_id == MG_TILE_CODEC_HAD8 else 52)


def make_metal_tile_publish_desc(
    src: torch.Tensor,
    peer_wire: torch.Tensor,
    *,
    wire_codec: str | int = MG_TILE_CODEC_BF16,
    index_mode: int = MG_TILE_IDX_CONTIG,
    aux_src: torch.Tensor | None = None,
    aux_peer: torch.Tensor | None = None,
    row_indices: torch.Tensor | None = None,
    num_rows: int | None = None,
    vc_id: int = 0,
    ring_slot: int = 0,
    seq_val: int = 1,
    skip_fwht: bool = False,
    c2_diag_gain: bool = False,
    welford_aux: bool = False,
    flags: int = 0,
) -> MgTilePublishDesc:
    """Build an ``MgTilePublishDesc`` for ``MetalTileTransferRuntime.run_batch``.

    Aux FP32 layouts (lockstep with SM120 CUDA):
      - Scalar C1/C2: ``[num_rows]`` (1 float/row)
      - ``C1_WELFORD``: ``[num_rows, 3]`` (3 floats/row: ``[count, mean, m2]``; pass ``welford_aux=True``)
      - ``C2_AFFINE_SCAN`` with ``c2_diag_gain=True``: ``[num_rows, row_elems]`` (forces ``skip_fwht=False``)
    """
    eff_rows = int(src.shape[0]) if num_rows is None else int(num_rows)
    row_elems = int(src.shape[-1]) if src.ndim >= 2 else int(src.numel() // max(1, eff_rows))
    eff_flags = int(flags)
    if c2_diag_gain:
        eff_flags |= MG_TILE_FLAG_C2_DIAG_GAIN
    if welford_aux:
        eff_flags |= MG_TILE_FLAG_AUX_WELFORD3
    if skip_fwht and not (eff_flags & MG_TILE_FLAG_C2_DIAG_GAIN):
        eff_flags |= MG_TILE_FLAG_SKIP_FWHT
    elif eff_flags & MG_TILE_FLAG_C2_DIAG_GAIN:
        eff_flags &= ~MG_TILE_FLAG_SKIP_FWHT

    return MgTilePublishDesc(
        src=ctypes.c_void_p(int(src.data_ptr())),
        peer_wire=ctypes.c_void_p(int(peer_wire.data_ptr())),
        aux_src=ctypes.c_void_p(int(aux_src.data_ptr())) if aux_src is not None else ctypes.c_void_p(0),
        aux_peer=ctypes.c_void_p(int(aux_peer.data_ptr())) if aux_peer is not None else ctypes.c_void_p(0),
        row_indices=ctypes.c_void_p(int(row_indices.data_ptr())) if row_indices is not None else ctypes.c_void_p(0),
        num_rows=eff_rows,
        row_elems=row_elems,
        wire_codec=_resolve_metal_tile_codec(wire_codec),
        index_mode=int(index_mode),
        vc_id=int(vc_id),
        ring_slot=int(ring_slot),
        seq_val=int(seq_val),
        flags=eff_flags,
    )


def make_metal_tile_await_fold_desc(
    out: torch.Tensor,
    peer_wire: torch.Tensor,
    *,
    local_src: torch.Tensor | None = None,
    local_aux: torch.Tensor | None = None,
    peer_aux: torch.Tensor | None = None,
    out_aux: torch.Tensor | None = None,
    row_indices: torch.Tensor | None = None,
    num_rows: int | None = None,
    row_elems: int | None = None,
    wire_codec: str | int = MG_TILE_CODEC_BF16,
    index_mode: int = MG_TILE_IDX_CONTIG,
    monoid_op: int = MG_TILE_MONOID_C0_ADD,
    vc_id: int = 0,
    ring_slot: int = 0,
    seq_val: int = 1,
    lse_base_e: bool = False,
    skip_fwht: bool = False,
    c2_local_left: bool = False,
    c2_diag_gain: bool = False,
    flags: int = 0,
) -> MgTileAwaitFoldDesc:
    """Build an ``MgTileAwaitFoldDesc`` supporting all 8 monoid ops & ordered/diag C2 flags.

    Monoid ops & aux layouts (lockstep with SM120 CUDA):
      - ``0 OVERWRITE``, ``1 C0_ADD``, ``4 C0_MAX``, ``5 C0_MIN``: no aux required
      - ``2 C1_ONLINE_SOFTMAX``: FP32 ``aux[row]`` (LSE in log2 or ln via ``lse_base_e``)
      - ``3 C2_AFFINE_SCAN``: FP32 scalar ``aux[row]`` or diagonal ``aux[row, col]``
        (``c2_diag_gain=True``; forces ``skip_fwht=False``). ``c2_local_left=False`` computes
        ``peer (+) local = (a_p*a_l, a_p*b_l + b_p)``; ``True`` computes
        ``local (+) peer = (a_l*a_p, a_l*b_p + b_l)``.
      - ``6 C1_WELFORD``: FP32 ``aux[row, 3] = [count, mean, m2]`` (Chan parallel combine);
        payload merges via ``(n_a/n)*local + (n_b/n)*peer`` when ``local_src`` is provided.
      - ``7 C1_ONLINE_LSE``: FP32 ``aux[row]`` merged via ``max(la,lb) + log(1 + exp(-|la-lb|))``
        (natural-log or log2 via ``lse_base_e``); payload selects argmax side if ``local_src`` is provided.
    """
    ref = local_src if local_src is not None else out
    eff_rows = int(ref.shape[0]) if num_rows is None else int(num_rows)
    eff_cols = (
        int(ref.shape[-1]) if ref.ndim >= 2 else int(ref.numel() // max(1, eff_rows))
    ) if row_elems is None else int(row_elems)
    eff_flags = int(flags)
    if lse_base_e:
        eff_flags |= MG_TILE_FLAG_LSE_BASE_E
    if skip_fwht:
        eff_flags |= MG_TILE_FLAG_SKIP_FWHT
    if c2_local_left:
        eff_flags |= MG_TILE_FLAG_C2_LOCAL_LEFT
    if c2_diag_gain:
        eff_flags |= MG_TILE_FLAG_C2_DIAG_GAIN
    if (eff_flags & MG_TILE_FLAG_C2_DIAG_GAIN) or int(monoid_op) in (
        MG_TILE_MONOID_C0_MAX,
        MG_TILE_MONOID_C0_MIN,
    ):
        eff_flags &= ~MG_TILE_FLAG_SKIP_FWHT

    return MgTileAwaitFoldDesc(
        out=ctypes.c_void_p(int(out.data_ptr())),
        local_src=ctypes.c_void_p(int(local_src.data_ptr())) if local_src is not None else ctypes.c_void_p(0),
        peer_wire=ctypes.c_void_p(int(peer_wire.data_ptr())),
        local_aux=ctypes.c_void_p(int(local_aux.data_ptr())) if local_aux is not None else ctypes.c_void_p(0),
        peer_aux=ctypes.c_void_p(int(peer_aux.data_ptr())) if peer_aux is not None else ctypes.c_void_p(0),
        out_aux=ctypes.c_void_p(int(out_aux.data_ptr())) if out_aux is not None else ctypes.c_void_p(0),
        row_indices=ctypes.c_void_p(int(row_indices.data_ptr())) if row_indices is not None else ctypes.c_void_p(0),
        num_rows=eff_rows,
        row_elems=eff_cols,
        wire_codec=_resolve_metal_tile_codec(wire_codec),
        index_mode=int(index_mode),
        monoid_op=int(monoid_op),
        vc_id=int(vc_id),
        ring_slot=int(ring_slot),
        seq_val=int(seq_val),
        flags=eff_flags,
    )


def load_metal_tile_transfer_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Load and bind ``libmesh-tile-transfer.dylib`` (unified 2-primitive Metal 4 runtime)."""
    repo_root = Path(__file__).resolve().parents[2]
    cands = (
        [Path(lib_path)]
        if lib_path is not None
        else [
            repo_root / "rdma" / ".build" / "libmesh-tile-transfer.dylib",
            repo_root / "rdma" / "libmesh-tile-transfer.dylib",
        ]
    )
    chosen = next((p.resolve() for p in cands if p.is_file()), None)
    if chosen is None:
        raise MetalEpRdmaPlanError(
            "Missing libmesh-tile-transfer.dylib; build with `make -C rdma .build/libmesh-tile-transfer.dylib`."
        )
    lib = ctypes.CDLL(str(chosen))
    lib.mg_tile_ctx_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.mg_tile_ctx_create.restype = ctypes.c_void_p
    lib.mg_tile_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.mg_tile_ctx_destroy.restype = None
    lib.mg_tile_run_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(MgTilePublishDesc),
        ctypes.c_uint32,
        ctypes.POINTER(MgTileAwaitFoldDesc),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mg_tile_run_batch.restype = ctypes.c_int
    return lib


class MetalTileTransferRuntime:
    """Single-command-buffer concurrent multi-VC Metal 4 tile-transfer executor (M5 parity with SM120)."""

    def __init__(self, *, max_vcs: int = 8, ring_slots: int = 2, lib_path: str | Path | None = None) -> None:
        self._lib = load_metal_tile_transfer_lib(lib_path)
        self._ctx = self._lib.mg_tile_ctx_create(int(max_vcs), int(ring_slots))
        if not self._ctx:
            raise MetalEpRdmaPlanError("mg_tile_ctx_create failed")

    def run_batch(
        self,
        pubs: Sequence[MgTilePublishDesc],
        folds: Sequence[MgTileAwaitFoldDesc],
    ) -> float:
        p_arr = (MgTilePublishDesc * len(pubs))(*pubs) if pubs else None
        f_arr = (MgTileAwaitFoldDesc * len(folds))(*folds) if folds else None
        us = ctypes.c_double(0.0)
        rc = self._lib.mg_tile_run_batch(
            self._ctx,
            p_arr,
            len(pubs),
            f_arr,
            len(folds),
            ctypes.byref(us),
        )
        if rc != 0:
            raise MetalEpRdmaPlanError(f"mg_tile_run_batch failed with rc={rc}")
        return float(us.value)

    def publish_and_fold(
        self,
        peer_src: torch.Tensor,
        out: torch.Tensor,
        *,
        local_src: torch.Tensor | None = None,
        local_aux: torch.Tensor | None = None,
        peer_aux_src: torch.Tensor | None = None,
        out_aux: torch.Tensor | None = None,
        wire_codec: str | int = MG_TILE_CODEC_BF16,
        monoid_op: int = MG_TILE_MONOID_C0_ADD,
        lse_base_e: bool = False,
        skip_fwht: bool = False,
        c2_local_left: bool = False,
        c2_diag_gain: bool = False,
        vc_id: int = 0,
        ring_slot: int = 0,
        seq_val: int = 1,
    ) -> float:
        """Convenience single-batch publish(peer_src) -> await_fold(local, peer) on CPU/unified tensors."""
        peer_src_c = peer_src.to(torch.bfloat16).contiguous()
        num_rows = int(peer_src_c.shape[0])
        row_elems = int(peer_src_c.shape[-1])
        wire_buf = torch.empty(
            (metal_tile_wire_bytes(num_rows, row_elems, wire_codec),),
            dtype=torch.uint8,
        )
        peer_aux_wire = (
            torch.empty_like(peer_aux_src.contiguous())
            if peer_aux_src is not None
            else None
        )
        pub = make_metal_tile_publish_desc(
            peer_src_c,
            wire_buf,
            wire_codec=wire_codec,
            aux_src=peer_aux_src.contiguous() if peer_aux_src is not None else None,
            aux_peer=peer_aux_wire,
            vc_id=vc_id,
            ring_slot=ring_slot,
            seq_val=seq_val,
            skip_fwht=skip_fwht,
            c2_diag_gain=c2_diag_gain,
            welford_aux=(int(monoid_op) == MG_TILE_MONOID_C1_WELFORD),
        )
        fold = make_metal_tile_await_fold_desc(
            out,
            wire_buf,
            local_src=local_src.contiguous() if local_src is not None else None,
            local_aux=local_aux.contiguous() if local_aux is not None else None,
            peer_aux=peer_aux_wire,
            out_aux=out_aux,
            num_rows=num_rows,
            row_elems=row_elems,
            wire_codec=wire_codec,
            monoid_op=monoid_op,
            vc_id=vc_id,
            ring_slot=ring_slot,
            seq_val=seq_val,
            lse_base_e=lse_base_e,
            skip_fwht=skip_fwht,
            c2_local_left=c2_local_left,
            c2_diag_gain=c2_diag_gain,
        )
        return self.run_batch([pub], [fold])

    def destroy(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.mg_tile_ctx_destroy(self._ctx)
            self._ctx = None


def schedule_metal_fabric_transfers(
    edges: Sequence[Any],
    fabric: Any,
    *,
    world_size: int = 4,
    ring_slots: int = 2,
) -> MetalTileTransferSchedule:
    """Lower concurrent multi-hop / asymmetric ``m5ult1..4`` ``TileTransferEdge``s onto TB5 ``/mesh0``."""
    from .tile_monoid_ir import pass_schedule_fabric_tile_transfers

    sched = pass_schedule_fabric_tile_transfers(tuple(edges), fabric, ring_slots=int(ring_slots))
    vc_map = dict(sched.vc_assignments)
    slots: list[MetalTileVcSlot] = []
    used_vcs: set[tuple[str, int]] = set()
    for e in edges:
        if e.edge_id not in vc_map:
            continue
        vc = vc_map[e.edge_id]
        used_vcs.add((vc.link_id, int(vc.vc_id)))
        slots.append(
            MetalTileVcSlot(
                edge_id=e.edge_id,
                vc_id=int(vc.vc_id),
                ring_slots=int(vc.ring_slots),
                src_node=int(e.src.node_id),
                dst_node=int(e.dst.node_id),
                wire_codec=str(e.wire_codec.name),
                wire_bytes=int(e.wire_bytes),
                monoid_kind=str(e.monoid_kind),
                src_index_mode=str(e.src_index_map.kind.value),
                dst_index_mode=str(e.dst_index_map.kind.value),
                sync_mode=_SYNC_MODE,
                mtl_event_channel=int(vc.vc_id),
            )
        )
    return MetalTileTransferSchedule(
        transport=METAL_EP_TRANSPORT,
        world_size=int(world_size),
        slots=tuple(slots),
        max_concurrent_vcs=len(used_vcs),
        est_makespan_us=float(sched.est_makespan_us),
        est_exposed_comm_us=float(sched.est_exposed_comm_us),
        verified_deadlock_free=True,
    )


__all__ = [
    "CODEC_NVFP4_PK",
    "METAL_CP_GROUP_NAME",
    "METAL_CP_OP_KIND",
    "METAL_EP_BACKEND",
    "METAL_EP_DEFAULT_PROFILE_ID",
    "METAL_EP_DEFAULT_TARGET",
    "METAL_EP_GROUP_NAME",
    "METAL_EP_OP_KIND",
    "METAL_EP_TRANSPORT",
    "METAL_RDMA_PAGE_BYTES",
    "METAL_WIRE_CODEC_SPECS",
    "MG_OP_HIER_SOFTMAX_REDUCE",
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
    "MG_WIRE_NVFP4_PK",
    "SUPPORTED_EP_SIZES",
    "SUPPORTED_WIRE_CODECS",
    "MeshGraphOpStruct",
    "MetalEpRdmaDescriptor",
    "MetalEpRdmaError",
    "MetalEpRdmaPlanError",
    "MetalHierSoftmaxDescriptor",
    "MetalRdmaBufferSpec",
    "MetalRdmaCrossingSpec",
    "MetalRdmaEpLayerResult",
    "MetalRdmaEpLoweringSpec",
    "MetalRdmaEpSimulator",
    "MetalRdmaRingEdge",
    "MetalRdmaRingSchedule",
    "MetalSharedEventEdge",
    "MetalTileTransferRuntime",
    "MetalTileTransferSchedule",
    "MetalTileVcSlot",
    "MetalWireCodecSpec",
    "MgTileAwaitFoldDesc",
    "MgTilePublishDesc",
    "WireByteAccounting",
    "build_metal_ep_rdma_compiled_plan",
    "build_metal_ep_rdma_descriptor",
    "build_metal_hier_softmax_compiled_plan",
    "compute_bundle_digest",
    "compute_snr_db",
    "decode_wire_packet",
    "emit_metal_ep_rdma_ops",
    "emit_metal_hier_softmax_descriptor",
    "encode_wire_packet",
    "fwht64",
    "get_metal_wire_codec_spec",
    "load_metal_graph_lib",
    "load_metal_tile_transfer_lib",
    "make_metal_tile_await_fold_desc",
    "make_metal_tile_publish_desc",
    "metal_tile_wire_bytes",
    "schedule_metal_fabric_transfers",
    "schedule_metal_tile_transfers",
    "verify_metal_bundle_attestation",
]
