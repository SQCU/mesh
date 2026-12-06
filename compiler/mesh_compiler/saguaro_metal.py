# SPDX-License-Identifier: Apache-2.0
"""Saguaro speculative-tree verification ``IndirectGridSpec`` + ``SolvedTileGraph`` adapter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math, platform
from typing import TYPE_CHECKING, Any

from .basis_gauge_types import IndirectMode
from .codec_algebra import ATOM_WIRE_BF16
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import M5_MAX_NODE, NodeArch
from .numerics_ir import IRNode, IRValue, MG_BUF_ARENA, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_DTYPE_I32, MG_OP_LINEAR, MG_OP_RMS_NORM, MeshIRGraph
from .solver_dispatch import IndirectGridSpec
from .tile_monoid_ir import IndirectTileDomain, RaggedExtent

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class SaguaroConfig:
    K: int = 5
    budget: int = 4
    temperature: float = 0.0
    sigma_f: float = 1.0
    sigma_c: float = 1.0
    alpha_prior: float = 0.65
    fanout_decay: float = 0.85


@dataclass(frozen=True)
class SaguaroChain:
    tokens: tuple[int, ...]
    probs: tuple[float, ...] = ()


@dataclass
class SaguaroRoundStats:
    rounds: int = 0
    accepted_tokens: int = 0
    proposed_tokens: int = 0
    cache_hits: int = 0
    total_verify_ms: float = 0.0

    @property
    def mean_accepted(self) -> float:
        return self.accepted_tokens / max(1, self.rounds)


def saguaro_fanout_allocation(budget: int, k: int, a_p: float = 0.65, r: float = 0.85) -> tuple[int, ...]:
    n_pos, b = max(1, int(k) + 1), max(0, int(budget))
    if b == 0:
        return (0,) * n_pos
    weights = [(max(0.01, float(a_p)) ** i) * (max(0.01, float(r)) ** i) for i in range(n_pos)]
    total_w = sum(weights) or 1.0
    raw = [b * w / total_w for w in weights]
    counts = [int(math.floor(x)) for x in raw]
    for i in sorted(range(n_pos), key=lambda idx: (-(raw[idx] - counts[idx]), idx))[: b - sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def apply_sigma_temp(raw_logits: torch.Tensor, sigma_f: float = 1.0, sigma_c: float = 1.0, temperature: float = 1.0) -> torch.Tensor:
    return raw_logits * (float(sigma_f) * float(sigma_c) / max(float(temperature), 1e-6))


def build_saguaro_verify_indirect_grid_spec(
    cfg: SaguaroConfig, *, indirect_edge: str = "saguaro_verify_dispatch_args",
    predicate_edge: str | None = "saguaro_hit_pred", ragged_offsets_edge: str | None = "saguaro_fanout_offsets", offset_bytes: int = 0,
) -> IndirectGridSpec:
    return IndirectGridSpec(indirect_edge=indirect_edge, offset_bytes=int(offset_bytes), max_grid=(max(1, int(cfg.K) + 1), max(1, int(cfg.budget)), 1), predicate_edge=predicate_edge, ragged_offsets_edge=ragged_offsets_edge)


def build_saguaro_verify_mesh_ir(
    cfg: SaguaroConfig, *, hidden_size: int = 2304, vocab_size: int = 200058,
    indirect_edge: str = "saguaro_verify_dispatch_args", predicate_edge: str | None = "saguaro_hit_pred",
    ragged_offsets_edge: str | None = "saguaro_fanout_offsets",
) -> MeshIRGraph:
    m_ver, d, v, eps = max(1, int(cfg.K) + 1), max(64, int(hidden_size)), max(64, int(vocab_size)), 1e-6
    ind_spec = build_saguaro_verify_indirect_grid_spec(cfg, indirect_edge=indirect_edge, predicate_edge=predicate_edge, ragged_offsets_edge=ragged_offsets_edge)
    ind_domain = IndirectTileDomain(mode=IndirectMode.RAGGED_EP, group_count=max(1, int(cfg.budget)), ragged_extent=RaggedExtent(offsets_buf=ragged_offsets_edge or "saguaro_fanout_offsets", counts_buf=indirect_edge, max_extent=m_ver, total_extent=m_ver * max(1, int(cfg.budget))))

    def _val(name: str, shape: tuple[int, ...], wgt: bool = False) -> IRValue:
        return IRValue(name, shape, MG_DTYPE_BF16, math.prod(shape) * 2, buf_kind=MG_BUF_WEIGHT if wgt else MG_BUF_ARENA, is_persistent=wgt, codec_expr=ATOM_WIRE_BF16)

    values = {"x": _val("x", (m_ver, d)), "final_norm_w": _val("final_norm_w", (d,), True), "h_norm": _val("h_norm", (m_ver, d)), "lm_head_w": _val("lm_head_w", (v, d), True), "logits": _val("logits", (m_ver, v)), indirect_edge: IRValue(indirect_edge, (3,), MG_DTYPE_I32, 12, buf_kind=MG_BUF_ARENA, is_persistent=True)}
    common = {"indirect_grid_spec": ind_spec, "indirect_domain": ind_domain, "indirect_mode": IndirectMode.RAGGED_EP.value}
    nodes = [
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["x", None, "final_norm_w"], ["h_norm"], u=[m_ver, d, 0, 0, 0, 0, 0, 0], f=[eps, 0.0, 0.0, 0.0], attrs={"node_id": "saguaro_verify_norm", "eps": eps, **common}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h_norm", "lm_head_w"], ["logits"], u=[m_ver, v, d, 0, 0, 0, 0, 0], attrs={"node_id": "saguaro_verify_lm_head", "K": int(cfg.K), "budget": int(cfg.budget), **common}),
    ]
    return MeshIRGraph(nodes=nodes, values=values, pass_log=["saguaro_metal:build_verify_mesh_ir"], metadata={"K": int(cfg.K), "budget": int(cfg.budget), "max_grid": ind_spec.max_grid})


def compile_saguaro_verify_solved_graph(
    cfg: SaguaroConfig, *, hidden_size: int = 2304, vocab_size: int = 200058, node_arch: NodeArch | None = None,
    memory_budget_bytes: int | None = None, indirect_edge: str = "saguaro_verify_dispatch_args",
    predicate_edge: str | None = "saguaro_hit_pred", ragged_offsets_edge: str | None = "saguaro_fanout_offsets",
) -> SolvedTileGraph:
    ir = build_saguaro_verify_mesh_ir(cfg, hidden_size=hidden_size, vocab_size=vocab_size, indirect_edge=indirect_edge, predicate_edge=predicate_edge, ragged_offsets_edge=ragged_offsets_edge)
    return compile_to_solved_tile_graph(ir, M5_MAX_NODE if node_arch is None else node_arch, output_names=["logits"], memory_budget_bytes=memory_budget_bytes)


def compile_saguaro_verify_executor(
    cfg: SaguaroConfig, *, backend: str = "auto", hidden_size: int = 2304, vocab_size: int = 200058,
    node_arch: NodeArch | None = None, world_size: int = 1, rank: int = 0, memory_budget_bytes: int | None = None,
    param_tensors: Mapping[str, torch.Tensor] | None = None, materialize_executor: bool = False,
) -> SolvedTileGraph | Any:
    req = ("metal" if platform.system() == "Darwin" else "cuda") if backend == "auto" else str(backend).strip().lower()
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE
        eff_arch: NodeArch = RTX_5090_NODE if req in ("cuda", "sm120", "sass") else M5_MAX_NODE
    else:
        eff_arch = node_arch
    solved = compile_saguaro_verify_solved_graph(cfg, hidden_size=hidden_size, vocab_size=vocab_size, node_arch=eff_arch, memory_budget_bytes=memory_budget_bytes)
    if not materialize_executor:
        return solved
    if req in ("metal", "mps", "air"):
        from .metal_solved_exec import CompiledMetalSolvedGraph
        return CompiledMetalSolvedGraph(solved, node_arch=eff_arch, param_tensors=param_tensors, world_size=world_size, rank=rank)
    if req in ("cuda", "sm120", "sass"):
        from .sm120_backend import CompiledSM120MeshGraph
        return CompiledSM120MeshGraph(solved, param_tensors=dict(param_tensors or {}), world_size=world_size, rank=rank)
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'metal', or 'cuda'")


class SolvedGraphMetalVerifier:
    def __init__(self, solved: SolvedTileGraph, executor: Any | None = None) -> None:
        self.solved, self.executor, self.cursor = solved, executor, 0

    def reset(self) -> None:
        self.cursor = 0

    def verify(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.executor is None:
            raise RuntimeError("SolvedGraphMetalVerifier requires a materialized executor")
        return self.executor.run(inputs)


class SaguaroMetalSession:
    def __init__(self, cfg: SaguaroConfig, *, verifier: SolvedGraphMetalVerifier | None = None) -> None:
        self.cfg, self.verifier, self.stats = cfg, verifier, SaguaroRoundStats()

    def compile_verify_solved_graph(self, *, hidden_size: int = 2304, vocab_size: int = 200058, node_arch: NodeArch | None = None) -> SolvedTileGraph:
        return compile_saguaro_verify_solved_graph(self.cfg, hidden_size=hidden_size, vocab_size=vocab_size, node_arch=node_arch)

    def fanout_plan(self) -> tuple[int, ...]:
        return saguaro_fanout_allocation(self.cfg.budget, self.cfg.K, self.cfg.alpha_prior, self.cfg.fanout_decay)

    def record_round(self, draft_tokens: Sequence[int], accepted_count: int, verify_ms: float = 0.0) -> None:
        self.stats.rounds += 1
        self.stats.proposed_tokens += len(draft_tokens)
        self.stats.accepted_tokens += max(0, int(accepted_count))
        self.stats.total_verify_ms += max(0.0, float(verify_ms))


__all__ = [
    "SaguaroChain", "SaguaroConfig", "SaguaroMetalSession", "SaguaroRoundStats", "SolvedGraphMetalVerifier",
    "apply_sigma_temp", "build_saguaro_verify_indirect_grid_spec", "build_saguaro_verify_mesh_ir",
    "compile_saguaro_verify_executor", "compile_saguaro_verify_solved_graph", "saguaro_fanout_allocation",
]
