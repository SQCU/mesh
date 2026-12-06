# SPDX-License-Identifier: Apache-2.0
"""Declarative multi-rank ``TransferEdge`` wrapper over ``inkling2_compiled`` + ``SolvedTileGraph``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import platform
from typing import TYPE_CHECKING, Any

from .bridge import MeshTransportClient
from .codec_algebra import ATOM_WIRE_BF16
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import M5_MAX_NODE, NodeArch
from .inkling2_compiled import Inkling2CompiledConfig, build_inkling2_visit_mesh_ir
from .numerics_ir import IRNode, IRValue, MG_BUF_ARENA, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_OP_ALLREDUCE, MG_OP_LINEAR, MeshIRGraph
from .topology import DirectedLink, TopologyGraph

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Inkling2MeshSpec:
    name: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    d_rel: int
    n_routed_experts: int
    num_experts_per_tok: int
    intermediate_size: int
    local_layer_ids: tuple[int, ...]
    sliding_window_size: int = 1024
    rms_norm_eps: float = 1e-6
    loop_core_start: int = 0
    loop_core_end: int = 0
    loop_num_passes: int = 1
    weight_gb_est: float = 20.0

    @property
    def is_looped(self) -> bool:
        return self.loop_num_passes > 1 and self.loop_core_end > self.loop_core_start

    @property
    def visits(self) -> list[tuple[int, int]]:
        if not self.is_looped:
            return [(i, 0) for i in range(self.num_hidden_layers)]
        core = range(self.loop_core_start, self.loop_core_end)
        return [(i, 0) for i in range(core.start)] + [(i, p) for p in range(self.loop_num_passes) for i in core] + [(i, 0) for i in range(core.stop, self.num_hidden_layers)]

    @property
    def num_layer_visits(self) -> int:
        return len(self.visits)

    def to_compiled_config(self) -> Inkling2CompiledConfig:
        return Inkling2CompiledConfig(
            model_type="inkling2_loop" if self.is_looped else "inkling2", vocab_size=self.vocab_size,
            padded_vocab_size=self.vocab_size, hidden_size=self.hidden_size, num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads, num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim, d_rel=self.d_rel, local_layer_ids=self.local_layer_ids,
            sliding_window_size=self.sliding_window_size, rms_norm_eps=self.rms_norm_eps,
            n_routed_experts=self.n_routed_experts, num_experts_per_tok=self.num_experts_per_tok,
            intermediate_size=self.intermediate_size, loop_core_start=self.loop_core_start,
            loop_core_end=self.loop_core_end, loop_num_passes=self.loop_num_passes,
        )

    @classmethod
    def mini(cls) -> Inkling2MeshSpec:
        return cls("inkling2-mini", 200058, 2304, 24, 24, 8, 128, 16, 128, 8, 1152, tuple(i for i in range(24) if (i % 6) != 5), loop_core_start=6, loop_core_end=18, loop_num_passes=3, weight_gb_est=21.0)

    @classmethod
    def small(cls) -> Inkling2MeshSpec:
        return cls("inkling2-small", 200058, 4608, 48, 48, 8, 128, 16, 384, 8, 2304, tuple(i for i in range(48) if (i % 6) != 5), weight_gb_est=180.0)


@dataclass(frozen=True)
class ClusterNode:
    name: str
    chip: str
    mem_gib: int
    role: str = "compute"


def default_cluster_topology(n_nodes: int = 4, link_gbs: float = 10.0) -> TopologyGraph:
    nodes = tuple(range(max(1, int(n_nodes))))
    return TopologyGraph(nodes=nodes, links=tuple(DirectedLink(src=i, dst=j, cables=1, rate_gbs=float(link_gbs), latency_us=1.8) for i in nodes for j in nodes if i != j))


def plan_cluster_placement(spec: Inkling2MeshSpec, nodes: Sequence[ClusterNode], *, kv_budget_gib_per_node: float = 24.0) -> dict[str, Any]:
    usable = [n for n in nodes if n.role == "compute"] or list(nodes)
    selected, usable_mem = [], 0.0
    for n in usable:
        selected.append(n)
        usable_mem += max(0.0, float(n.mem_gib) - float(kv_budget_gib_per_node))
        if usable_mem >= spec.weight_gb_est:
            break
    tp = max(1, len(selected))
    while tp > 1 and (spec.num_key_value_heads % tp != 0 or spec.n_routed_experts % tp != 0):
        tp -= 1
    return {"model": spec.name, "world_size": tp, "tp_size": tp, "ep_size": tp, "nodes": tuple(n.name for n in selected[:tp]), "experts_per_rank": spec.n_routed_experts // tp, "kv_heads_per_rank": spec.num_key_value_heads // tp, "shard_gb_est": spec.weight_gb_est / tp}


def build_inkling2_step_mesh_ir(spec: Inkling2MeshSpec, *, batch_tokens: int = 8, world_size: int = 1, include_dfly2_draft: bool = True, wire_codec: str = "had6_pk") -> MeshIRGraph:
    ws, m, d = max(1, int(world_size)), max(1, int(batch_tokens)), int(spec.hidden_size)
    ir = build_inkling2_visit_mesh_ir(spec.to_compiled_config(), seq_len=m, world_size=ws, wire_codec=wire_codec)
    out_edge = "y"
    if include_dfly2_draft:
        ir.values["dfly2_proj_w"] = IRValue("dfly2_proj_w", (d, d), MG_DTYPE_BF16, d * d * 2, buf_kind=MG_BUF_WEIGHT, is_persistent=True, codec_expr=ATOM_WIRE_BF16)
        ir.values["dfly2_h"] = IRValue("dfly2_h", (m, d), MG_DTYPE_BF16, m * d * 2, buf_kind=MG_BUF_ARENA, codec_expr=ATOM_WIRE_BF16)
        ir.nodes.append(IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [out_edge, "dfly2_proj_w"], ["dfly2_h"], u=[m, d, d, 0, 0, 0, 0, 0], attrs={"node_id": "dfly2_draft_proj"}))
        out_edge = "dfly2_h"
        if ws > 1:
            ir.values["dfly2_ar"] = IRValue("dfly2_ar", (m, d), MG_DTYPE_BF16, m * d * 2, buf_kind=MG_BUF_ARENA, codec_expr=ATOM_WIRE_BF16)
            ir.nodes.append(IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, [out_edge], ["dfly2_ar"], u=[m * d, m, d, 0, 0, 0, 0, 0], attrs={"node_id": "dfly2_allreduce", "collective": True, "collective_kind": "all_reduce", "world_size": ws, "wire_codec": wire_codec}))
            out_edge = "dfly2_ar"
    ir.metadata["output_edge"] = out_edge
    return ir


def compile_inkling2_mesh_to_solved_tile_graph(spec: Inkling2MeshSpec, *, node_arch: NodeArch | None = None, batch_tokens: int = 8, world_size: int = 1, include_dfly2_draft: bool = True, wire_codec: str = "had6_pk", memory_budget_bytes: int | None = None) -> SolvedTileGraph:
    ir = build_inkling2_step_mesh_ir(spec, batch_tokens=batch_tokens, world_size=world_size, include_dfly2_draft=include_dfly2_draft, wire_codec=wire_codec)
    return compile_to_solved_tile_graph(ir, M5_MAX_NODE if node_arch is None else node_arch, output_names=[str(ir.metadata.get("output_edge", "y"))], memory_budget_bytes=memory_budget_bytes)


def compile_inkling2_mesh_executor(
    spec: Inkling2MeshSpec, *, backend: str = "auto", node_arch: NodeArch | None = None, batch_tokens: int = 8,
    world_size: int = 1, rank: int = 0, include_dfly2_draft: bool = True, wire_codec: str = "had6_pk",
    memory_budget_bytes: int | None = None, param_tensors: Mapping[str, torch.Tensor] | None = None, materialize_executor: bool = False,
) -> SolvedTileGraph | Any:
    req = ("metal" if platform.system() == "Darwin" else "cuda") if backend == "auto" else str(backend).strip().lower()
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE
        eff_arch: NodeArch = RTX_5090_NODE if req in ("cuda", "sm120", "sass") else M5_MAX_NODE
    else:
        eff_arch = node_arch
    solved = compile_inkling2_mesh_to_solved_tile_graph(spec, node_arch=eff_arch, batch_tokens=batch_tokens, world_size=world_size, include_dfly2_draft=include_dfly2_draft, wire_codec=wire_codec, memory_budget_bytes=memory_budget_bytes)
    if not materialize_executor:
        return solved
    if req in ("metal", "mps", "air"):
        from .metal_solved_exec import CompiledMetalSolvedGraph
        return CompiledMetalSolvedGraph(solved, node_arch=eff_arch, param_tensors=param_tensors, world_size=world_size, rank=rank)
    if req in ("cuda", "sm120", "sass"):
        from .sm120_backend import CompiledSM120MeshGraph
        return CompiledSM120MeshGraph(solved, param_tensors=dict(param_tensors or {}), world_size=world_size, rank=rank, wire_codec=wire_codec)
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'metal', or 'cuda'")


class MetalInkling2Runtime:
    """Thin multi-rank runtime facade binding ``SolvedTileGraph`` + ``MeshTransportClient``."""

    def __init__(self, spec: Inkling2MeshSpec, *, world_size: int = 1, rank: int = 0, wire_codec: str = "had6_pk") -> None:
        self.spec, self.world_size, self.rank, self.wire_codec = spec, max(1, int(world_size)), int(rank), str(wire_codec)
        self.transport = MeshTransportClient()

    def compile_to_solved_tile_graph(self, *, batch_tokens: int = 8, node_arch: NodeArch | None = None) -> SolvedTileGraph:
        return compile_inkling2_mesh_to_solved_tile_graph(self.spec, node_arch=node_arch, batch_tokens=batch_tokens, world_size=self.world_size, wire_codec=self.wire_codec)

    def describe(self) -> dict[str, Any]:
        return {"model": self.spec.name, "wire_codec": self.wire_codec, "transport": self.transport.describe_rank(self.rank, self.world_size)}


__all__ = [
    "ClusterNode", "Inkling2MeshSpec", "MetalInkling2Runtime", "build_inkling2_step_mesh_ir",
    "compile_inkling2_mesh_executor", "compile_inkling2_mesh_to_solved_tile_graph", "default_cluster_topology", "plan_cluster_placement",
]
