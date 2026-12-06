# SPDX-License-Identifier: Apache-2.0
"""Declarative sparse CSR attention-graph cache (AgCache) ``IndirectGridSpec`` + ``SolvedTileGraph`` adapter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math, platform
from typing import TYPE_CHECKING, Any

from .basis_gauge_types import IndirectMode
from .codec_algebra import ATOM_WIRE_BF16
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import M5_MAX_NODE, NodeArch
from .numerics_ir import IRNode, IRValue, MG_BUF_ARENA, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_DTYPE_F32, MG_DTYPE_I32, MG_OP_ELEMENTWISE, MG_OP_LINEAR, MeshIRGraph
from .solver_dispatch import IndirectGridSpec
from .tile_monoid_ir import IndirectTileDomain, RaggedExtent

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class AgcacheConfig:
    num_channels: int = 8
    num_queries: int = 64
    num_keys: int = 1024
    head_dim: int = 128
    top_p: float = 0.9
    page_size: int = 16
    max_edges: int = 4096


def validate_agcache_top_p(raw: Any) -> float:
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(f"agcache top_p must lie in (0.0, 1.0], got {raw!r}")
    return val


def validate_csr_invariants(
    row_ptr: torch.Tensor, key_idx: torch.Tensor, edge_mass: torch.Tensor, *, expected_c: int | None = None, expected_nq: int | None = None,
) -> int:
    """Strictly validate canonical monotone CSR invariants before GPU dispatch."""
    import torch
    if row_ptr.ndim != 2 or row_ptr.dtype != torch.int32:
        raise ValueError(f"ag_row_ptr must be int32 [C, N_q+1], got shape={tuple(row_ptr.shape)} dtype={row_ptr.dtype}")
    if key_idx.ndim != 1 or key_idx.dtype != torch.int32 or edge_mass.ndim != 1 or edge_mass.dtype != torch.float32:
        raise ValueError("ag_key_idx must be int32 [E] and ag_mass must be float32 [E]")
    e_len = int(key_idx.shape[0])
    if int(edge_mass.shape[0]) != e_len:
        raise ValueError(f"ag_key_idx length ({e_len}) != ag_mass length ({int(edge_mass.shape[0])})")
    c_ch, np1 = int(row_ptr.shape[0]), int(row_ptr.shape[1])
    if np1 < 1 or (expected_c is not None and c_ch != int(expected_c)) or (expected_nq is not None and (np1 - 1) != int(expected_nq)):
        raise ValueError(f"Invalid ag_row_ptr shape {(c_ch, np1)}")
    prev = 0
    for c_idx, row in enumerate(row_ptr.tolist()):
        if int(row[0]) != prev:
            raise ValueError(f"ag_row_ptr[{c_idx}, 0]={row[0]} != previous offset {prev}")
        for raw_off in row:
            off = int(raw_off)
            if off < prev or off < 0 or off > e_len:
                raise ValueError(f"ag_row_ptr non-monotone at channel {c_idx}: prev={prev}, cur={off}, E={e_len}")
            prev = off
    if prev != e_len:
        raise ValueError(f"ag_row_ptr final offset ({prev}) != edge array length ({e_len})")
    return e_len


def build_agcache_indirect_grid_spec(
    cfg: AgcacheConfig, *, indirect_edge: str = "agcache_csr_dispatch_args",
    predicate_edge: str | None = "agcache_active_pred", ragged_offsets_edge: str | None = "agcache_row_ptr", offset_bytes: int = 0,
) -> IndirectGridSpec:
    return IndirectGridSpec(indirect_edge=indirect_edge, offset_bytes=int(offset_bytes), max_grid=(max(1, int(cfg.num_queries)), max(1, int(cfg.num_channels)), 1), predicate_edge=predicate_edge, ragged_offsets_edge=ragged_offsets_edge)


def build_agcache_topp_mesh_ir(cfg: AgcacheConfig, *, indirect_edge: str = "agcache_csr_dispatch_args", ragged_offsets_edge: str = "agcache_row_ptr") -> MeshIRGraph:
    top_p = validate_agcache_top_p(cfg.top_p)
    c, nq, nk, d = max(1, int(cfg.num_channels)), max(1, int(cfg.num_queries)), max(1, int(cfg.num_keys)), max(16, int(cfg.head_dim))
    ind_spec = build_agcache_indirect_grid_spec(cfg, indirect_edge=indirect_edge, ragged_offsets_edge=ragged_offsets_edge)
    ind_domain = IndirectTileDomain(mode=IndirectMode.PAGED_KV, group_count=c, ragged_extent=RaggedExtent(offsets_buf=ragged_offsets_edge, counts_buf=indirect_edge, max_extent=nq, total_extent=c * nq), page_size=max(1, int(cfg.page_size)))
    values = {
        "q": IRValue("q", (c * nq, d), MG_DTYPE_BF16, c * nq * d * 2, buf_kind=MG_BUF_ARENA, codec_expr=ATOM_WIRE_BF16),
        "k": IRValue("k", (nk, d), MG_DTYPE_BF16, nk * d * 2, buf_kind=MG_BUF_WEIGHT, is_persistent=True, codec_expr=ATOM_WIRE_BF16),
        "scores": IRValue("scores", (c * nq, nk), MG_DTYPE_BF16, c * nq * nk * 2, buf_kind=MG_BUF_ARENA, codec_expr=ATOM_WIRE_BF16),
        "edge_mass": IRValue("edge_mass", (cfg.max_edges,), MG_DTYPE_F32, cfg.max_edges * 4, buf_kind=MG_BUF_ARENA),
        ragged_offsets_edge: IRValue(ragged_offsets_edge, (c, nq + 1), MG_DTYPE_I32, c * (nq + 1) * 4, buf_kind=MG_BUF_ARENA, is_persistent=True),
        indirect_edge: IRValue(indirect_edge, (3,), MG_DTYPE_I32, 12, buf_kind=MG_BUF_ARENA, is_persistent=True),
    }
    common = {"indirect_grid_spec": ind_spec, "indirect_domain": ind_domain, "indirect_mode": IndirectMode.PAGED_KV.value, "top_p": top_p}
    nodes = [
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["q", "k"], ["scores"], u=[c * nq, nk, d, 0, 0, 0, 0, 0], attrs={"node_id": "agcache_qk_scores", **common}),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_F32, ["scores", ragged_offsets_edge], ["edge_mass"], u=[cfg.max_edges, 0, 0, 0, 0, 0, 0, 0], f=[top_p, 0.0, 0.0, 0.0], attrs={"node_id": "agcache_csr_top_p", "op_kind": "csr_top_p", **common}),
    ]
    return MeshIRGraph(nodes=nodes, values=values, pass_log=["agcache_compiled:build_topp_mesh_ir"], metadata={"num_channels": c, "num_queries": nq, "num_keys": nk, "top_p": top_p, "max_grid": ind_spec.max_grid})


def compile_agcache_solved_graph(cfg: AgcacheConfig, *, node_arch: NodeArch | None = None, memory_budget_bytes: int | None = None) -> SolvedTileGraph:
    return compile_to_solved_tile_graph(build_agcache_topp_mesh_ir(cfg), M5_MAX_NODE if node_arch is None else node_arch, output_names=["edge_mass"], memory_budget_bytes=memory_budget_bytes)


def compile_agcache_executor(cfg: AgcacheConfig, *, backend: str = "auto", node_arch: NodeArch | None = None, param_tensors: Mapping[str, torch.Tensor] | None = None, materialize_executor: bool = False) -> SolvedTileGraph | Any:
    req = ("metal" if platform.system() == "Darwin" else "cuda") if backend == "auto" else str(backend).strip().lower()
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE
        eff_arch: NodeArch = RTX_5090_NODE if req in ("cuda", "sm120", "sass") else M5_MAX_NODE
    else:
        eff_arch = node_arch
    solved = compile_agcache_solved_graph(cfg, node_arch=eff_arch)
    if not materialize_executor:
        return solved
    if req in ("metal", "mps", "air"):
        from .metal_solved_exec import CompiledMetalSolvedGraph
        return CompiledMetalSolvedGraph(solved, node_arch=eff_arch, param_tensors=param_tensors)
    if req in ("cuda", "sm120", "sass"):
        from .sm120_backend import CompiledSM120MeshGraph
        return CompiledSM120MeshGraph(solved, param_tensors=dict(param_tensors or {}))
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'metal', or 'cuda'")


class CompiledPagedToppAgcache:
    def __init__(self, cfg: AgcacheConfig | None = None, *, node_arch: NodeArch | None = None) -> None:
        self.cfg = AgcacheConfig() if cfg is None else cfg
        self.node_arch = node_arch
        self.solved = compile_agcache_solved_graph(self.cfg, node_arch=node_arch)


class CompiledLogitsStatsSampler:
    def __init__(self, vocab_size: int = 200058, top_k: int = 8, *, node_arch: NodeArch | None = None) -> None:
        self.vocab_size, self.top_k, self.node_arch = int(vocab_size), max(1, int(top_k)), node_arch


class CompiledTensorParity:
    def __init__(self, *, node_arch: NodeArch | None = None) -> None:
        self.node_arch = node_arch


class CompiledGraphComparator:
    def __init__(self, *, num_iters: int = 3, node_arch: NodeArch | None = None) -> None:
        self.num_iters, self.node_arch = max(1, int(num_iters)), node_arch


__all__ = [
    "AgcacheConfig", "CompiledGraphComparator", "CompiledLogitsStatsSampler", "CompiledPagedToppAgcache",
    "CompiledTensorParity", "build_agcache_indirect_grid_spec", "build_agcache_topp_mesh_ir",
    "compile_agcache_executor", "compile_agcache_solved_graph", "validate_agcache_top_p", "validate_csr_invariants",
]
