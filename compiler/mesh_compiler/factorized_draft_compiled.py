# SPDX-License-Identifier: Apache-2.0
"""Declarative Factorized Draft graph differentiated via ``tile_graph_ad`` and compiled to ``SolvedTileGraph``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math, platform
from typing import TYPE_CHECKING, Any

from .codec_algebra import ATOM_WIRE_BF16
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import M5_MAX_NODE, NodeArch
from .numerics_ir import (
    IRNode, IRValue, MG_BUF_ARENA, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_EW_ADD,
    MG_OP_ALLREDUCE, MG_OP_ELEMENTWISE, MG_OP_GATE_UP_ACT, MG_OP_LINEAR, MG_OP_RMS_NORM, MeshIRGraph,
)
from .tile_graph_ad import DifferentiatedGraphResult, differentiate_mesh_ir_graph

if TYPE_CHECKING:
    import torch

MG_DRAFT_MASK_PARALLEL, MG_DRAFT_MASK_CAUSAL, MG_DRAFT_MASK_BLOCK_RECURRENT = 0, 1, 2
VALID_TOPOLOGIES: frozenset[str] = frozenset({"parallel_block", "parallel_block_markov", "short_recurrence", "block_recurrent"})
VALID_KV_SOURCES: frozenset[str] = frozenset({"target_shared", "own_draft", "hybrid"})


def topology_mask_mode(topology: str) -> int:
    modes = {"parallel_block": 0, "parallel_block_markov": 0, "short_recurrence": 1, "block_recurrent": 2}
    if topology not in modes:
        raise ValueError(f"Unsupported factorized draft topology {topology!r}; expected one of {sorted(VALID_TOPOLOGIES)}")
    return modes[topology]


@dataclass(frozen=True)
class FactorizedDraftConfig:
    topology: str = "parallel_block"
    kv_source: str = "target_shared"
    hidden_size: int = 512
    intermediate_size: int = 1024
    vocab_size: int = 16384
    num_heads: int = 8
    num_kv_heads: int = 4
    head_dim: int = 64
    block_size: int = 8
    sub_block_size: int = 2
    num_layers: int = 2
    softcap: float = 30.0
    markov_rank: int = 128
    rms_norm_eps: float = 1e-6
    use_far_bias: bool = False
    far_bias_f32: bool = False
    num_blocks: int = 2
    k_ctx: int = 32
    ctx_len: int = 64
    topk: int = 8
    compute_weight_grads: bool = False

    def __post_init__(self) -> None:
        if self.topology not in VALID_TOPOLOGIES or self.kv_source not in VALID_KV_SOURCES:
            raise ValueError(f"Invalid topology={self.topology!r} or kv_source={self.kv_source!r}")
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or (self.num_heads % self.num_kv_heads) != 0:
            raise ValueError("num_heads must be a positive multiple of num_kv_heads")
        if self.block_size <= 0 or self.num_blocks <= 0 or self.num_layers <= 0 or self.sub_block_size <= 0:
            raise ValueError("block_size, sub_block_size, num_blocks, and num_layers must be positive")

    @property
    def total_tokens(self) -> int:
        return int(self.num_blocks) * int(self.block_size)

    @property
    def mask_mode(self) -> int:
        return topology_mask_mode(self.topology)

    @property
    def attn_scale(self) -> float:
        return 1.0 / math.sqrt(float(self.head_dim))

    @property
    def need_ctx_grad(self) -> bool:
        return self.kv_source in ("own_draft", "hybrid")


@dataclass(frozen=True)
class FactorizedDraftTileGraphADResult:
    forward_ir: MeshIRGraph
    ad_result: DifferentiatedGraphResult
    solved_graph: SolvedTileGraph | None


def build_factorized_draft_residual_mesh_ir(cfg: FactorizedDraftConfig, *, use_fwht64: bool | None = None, world_size: int = 1, wire_codec: str = "had6_pk") -> MeshIRGraph:
    ws, m, d = max(1, int(world_size)), cfg.total_tokens, int(cfg.hidden_size)
    q_dim, inter = max(64, (int(cfg.num_heads) * int(cfg.head_dim)) // ws), max(64, int(cfg.intermediate_size) // ws)
    eps, fwht = float(cfg.rms_norm_eps), (bool(d % 64 == 0) if use_fwht64 is None else bool(use_fwht64))
    values: dict[str, IRValue] = {}
    nodes: list[IRNode] = []

    def _val(name: str, shape: tuple[int, ...], wgt: bool = False) -> str:
        values[name] = IRValue(name, shape, MG_DTYPE_BF16, math.prod(shape) * 2, buf_kind=MG_BUF_WEIGHT if wgt else MG_BUF_ARENA, is_persistent=wgt, codec_expr=ATOM_WIRE_BF16)
        return name

    cur = _val("x_in", (m, d))
    for lid in range(int(cfg.num_layers)):
        p = f"l{lid}"
        an_w, wq, wo = _val(f"{p}_an_w", (d,), True), _val(f"{p}_wq", (q_dim, d), True), _val(f"{p}_wo", (d, q_dim), True)
        h_n, q_o, a_o = _val(f"{p}_hn", (m, d)), _val(f"{p}_q", (m, q_dim)), _val(f"{p}_ao", (m, d))
        nodes.extend([
            IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, [cur, None, an_w], [h_n], u=[m, d, 0, 0, 0, 0, 0, 0], f=[eps, 0.0, 0.0, 0.0], attrs={"node_id": f"{p}_attn_norm", "eps": eps, "use_fwht64": fwht}),
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [h_n, wq], [q_o], u=[m, q_dim, d, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_wq"}),
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [q_o, wo], [a_o], u=[m, d, q_dim, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_wo"}),
        ])
        a_br = a_o
        if ws > 1:
            a_ar = _val(f"{p}_ar", (m, d))
            nodes.append(IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, [a_br], [a_ar], u=[m * d, m, d, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_allreduce", "collective": True, "collective_kind": "all_reduce", "world_size": ws, "wire_codec": wire_codec}))
            a_br = a_ar
        x_mid, mn_w = _val(f"{p}_xmid", (m, d)), _val(f"{p}_mn_w", (d,), True)
        wg, wu, wd = _val(f"{p}_wg", (inter, d), True), _val(f"{p}_wu", (inter, d), True), _val(f"{p}_wd", (d, inter), True)
        mn, mid, mo, x_next = _val(f"{p}_mn", (m, d)), _val(f"{p}_mid", (m, inter)), _val(f"{p}_mo", (m, d)), _val(f"{p}_out", (m, d))
        nodes.extend([
            IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [cur, a_br], [x_mid], u=[m * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_attn_res", "op_kind": "add"}),
            IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, [x_mid, None, mn_w], [mn], u=[m, d, 0, 0, 0, 0, 0, 0], f=[eps, 0.0, 0.0, 0.0], attrs={"node_id": f"{p}_mlp_norm", "eps": eps, "use_fwht64": fwht}),
            IRNode(MG_OP_GATE_UP_ACT, MG_DTYPE_BF16, [mn, wg, wu], [mid], u=[m, inter, d, 1, 0, 0, 0, 0], attrs={"node_id": f"{p}_swiglu", "act_kind": "silu"}),
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [mid, wd], [mo], u=[m, d, inter, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_wdown"}),
            IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [x_mid, mo], [x_next], u=[m * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_mlp_res", "op_kind": "add"}),
        ])
        cur = x_next

    return MeshIRGraph(nodes=nodes, values=values, pass_log=["factorized_draft:build_residual_mesh_ir"], metadata={"topology": cfg.topology, "kv_source": cfg.kv_source, "mask_mode": cfg.mask_mode, "output_edge": cur, "world_size": ws})


def compile_via_tile_graph_ad(cfg: FactorizedDraftConfig, *, use_fwht64: bool | None = None, node_arch: NodeArch | None = None, memory_budget_bytes: int | None = None, world_size: int = 1, wire_codec: str = "had6_pk", compile_solved: bool = True) -> FactorizedDraftTileGraphADResult:
    fwd_ir = build_factorized_draft_residual_mesh_ir(cfg, use_fwht64=use_fwht64, world_size=world_size, wire_codec=wire_codec)
    wrt = [n for n, v in fwd_ir.values.items() if v.is_persistent] if cfg.compute_weight_grads else ["x_in"]
    ad_res = differentiate_mesh_ir_graph(fwd_ir, loss_output=str(fwd_ir.metadata["output_edge"]), wrt_inputs=wrt, memory_budget_bytes=memory_budget_bytes)
    solved = compile_to_solved_tile_graph(ad_res.graph, M5_MAX_NODE if node_arch is None else node_arch, memory_budget_bytes=memory_budget_bytes) if compile_solved else None
    return FactorizedDraftTileGraphADResult(forward_ir=fwd_ir, ad_result=ad_res, solved_graph=solved)


class CompiledFactorizedDraft:
    def __init__(self, cfg: FactorizedDraftConfig, solved: SolvedTileGraph, executor: Any | None = None) -> None:
        self.cfg, self.solved, self.executor = cfg, solved, executor

    def run(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.executor is None:
            raise RuntimeError("CompiledFactorizedDraft has no materialized backend executor")
        return self.executor.run(inputs)


def compile_factorized_draft_solved_graph(
    cfg: FactorizedDraftConfig, *, backend: str = "auto", compile_bwd: bool = True, use_fwht64: bool | None = None,
    node_arch: NodeArch | None = None, memory_budget_bytes: int | None = None, world_size: int = 1, rank: int = 0,
    wire_codec: str = "had6_pk", param_tensors: Mapping[str, torch.Tensor] | None = None, materialize_executor: bool = False,
) -> SolvedTileGraph | Any:
    req = ("metal" if platform.system() == "Darwin" else "cuda") if backend == "auto" else str(backend).strip().lower()
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE
        eff_arch: NodeArch = RTX_5090_NODE if req in ("cuda", "sm120", "sass") else M5_MAX_NODE
    else:
        eff_arch = node_arch
    if compile_bwd:
        res = compile_via_tile_graph_ad(cfg, use_fwht64=use_fwht64, node_arch=eff_arch, memory_budget_bytes=memory_budget_bytes, world_size=world_size, wire_codec=wire_codec)
        assert res.solved_graph is not None
        solved = res.solved_graph
    else:
        fwd_ir = build_factorized_draft_residual_mesh_ir(cfg, use_fwht64=use_fwht64, world_size=world_size, wire_codec=wire_codec)
        solved = compile_to_solved_tile_graph(fwd_ir, eff_arch, output_names=[str(fwd_ir.metadata["output_edge"])], memory_budget_bytes=memory_budget_bytes)
    if not materialize_executor:
        return solved
    if req in ("metal", "mps", "air"):
        from .metal_solved_exec import CompiledMetalSolvedGraph
        return CompiledMetalSolvedGraph(solved, node_arch=eff_arch, param_tensors=param_tensors, world_size=world_size, rank=rank)
    if req in ("cuda", "sm120", "sass"):
        from .sm120_backend import CompiledSM120MeshGraph
        return CompiledSM120MeshGraph(solved, param_tensors=dict(param_tensors or {}), world_size=world_size, rank=rank, wire_codec=wire_codec)
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'metal', or 'cuda'")


def compile_factorized_draft(cfg: FactorizedDraftConfig, *, backend: str = "auto", compile_bwd: bool = True, node_arch: NodeArch | None = None, param_tensors: Mapping[str, torch.Tensor] | None = None, materialize_executor: bool = False) -> CompiledFactorizedDraft:
    out = compile_factorized_draft_solved_graph(cfg, backend=backend, compile_bwd=compile_bwd, node_arch=node_arch, param_tensors=param_tensors, materialize_executor=materialize_executor)
    return CompiledFactorizedDraft(cfg, out, None) if isinstance(out, SolvedTileGraph) else CompiledFactorizedDraft(cfg, out.solved_graph, out)


__all__ = [
    "CompiledFactorizedDraft", "FactorizedDraftConfig", "FactorizedDraftTileGraphADResult",
    "MG_DRAFT_MASK_BLOCK_RECURRENT", "MG_DRAFT_MASK_CAUSAL", "MG_DRAFT_MASK_PARALLEL",
    "VALID_KV_SOURCES", "VALID_TOPOLOGIES", "build_factorized_draft_residual_mesh_ir",
    "compile_factorized_draft", "compile_factorized_draft_solved_graph", "compile_via_tile_graph_ad", "topology_mask_mode",
]
